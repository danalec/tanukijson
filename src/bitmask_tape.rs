// SPDX-License-Identifier: AGPL-3.0-only

//! Zero-allocation-eval hash-consed Fredkin bitmask predicate register-tape compiler,
//! 3-valued Kleene dual-rail `(may_true, may_false)` ZoneMap/Bloom pruner, and
//! `#![no_std]` `PROVEN UNSAT` / CEC equivalence engine.
//!
//! Compiles arbitrary compound Boolean predicates (`Var`, `Const`, `Not`, `And`, `Or`, `Xor`,
//! `Ite`/`Mux` over atom bitmask slots) through a hash-consed [`IteDag`] into a minimal linear
//! register tape ([`BitmaskPredicateTape`]) of [`Op`] (`And`, `Xor`, `Mux`) with:
//! - **Free polarity inversion** ([`Val`] `{ reg, neg }`, constant-0 sentinel `reg == u32::MAX`),
//! - **Gate-table algebraic simplification** (`ite` collapses to `And`, De Morgan `Or`, or `Xor`
//!   whenever operands are related or constant, and `Mux` factors negation out of `c` and `t` to
//!   double CSE sharing across complementary branches),
//! - **Dead-code elimination** (reverse liveness sweep [`BitmaskPredicateTape::remove_dead`]),
//! - **Zero-allocation branchless evaluation** over `u64` (64 rows), `[u64; 8]` (512 rows /
//!   `JsonSig512`), and `&[[u64; N]]` SIMD-width batches,
//! - **100% sound Kleene 3-valued dual-rail `(may_true, may_false)` pruning** over coarse
//!   over-approximate `ZoneMap` stripes and `.tvj` `JsonSig512` Bloom blocks (eliminating false
//!   negatives under arbitrary nested `NOT`, `XOR`, and `ITE/MUX`), and
//! - **Microsecond `PROVEN UNSAT` / CEC Miter certification** (`is_unsatisfiable`,
//!   `is_unsat_with_constraints`, `is_equivalent`) short-circuiting contradictory queries before
//!   touching a single byte of NDJSON or stripe/pack I/O.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

/// Node identifier inside an [`IteDag`].
pub type TermId = u32;

/// Single node in a hash-consed `ite(c, t, e)` Boolean DAG.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IteNode {
    /// Constant Boolean (`false` or `true`).
    Const(bool),
    /// Atom bitmask slot index (`0..vars`).
    Var(u32),
    /// Controlled choice `if c then t else e`.
    Ite(TermId, TermId, TermId),
}

const EMPTY_SLOT: u32 = u32::MAX;

#[inline]
fn hash_ite_node(node: IteNode) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u32| {
        for b in v.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    match node {
        IteNode::Const(b) => {
            mix(0);
            mix(u32::from(b));
        }
        IteNode::Var(v) => {
            mix(1);
            mix(v);
        }
        IteNode::Ite(c, t, e) => {
            mix(2);
            mix(c);
            mix(t);
            mix(e);
        }
    }
    h ^ (h >> 32)
}

/// `#![no_std]` hash-consed `ite` DAG arena for Boolean query lowering.
#[derive(Clone, Debug)]
pub struct IteDag {
    nodes: Vec<IteNode>,
    buckets: Vec<u32>,
}

impl Default for IteDag {
    fn default() -> Self {
        Self::new()
    }
}

impl IteDag {
    /// Create a fresh arena pre-populated with `Const(false)` (`0`) and `Const(true)` (`1`).
    #[must_use]
    pub fn new() -> Self {
        let mut dag = Self {
            nodes: Vec::with_capacity(32),
            buckets: vec![EMPTY_SLOT; 64],
        };
        let f = dag.intern(IteNode::Const(false));
        let t = dag.intern(IteNode::Const(true));
        debug_assert_eq!(f, 0);
        debug_assert_eq!(t, 1);
        dag
    }

    fn grow(&mut self) {
        let cap = (self.buckets.len() * 2).max(64);
        let mut next = vec![EMPTY_SLOT; cap];
        let mask = cap - 1;
        for (idx, &node) in self.nodes.iter().enumerate() {
            let mut slot = (hash_ite_node(node) as usize) & mask;
            while next[slot] != EMPTY_SLOT {
                slot = (slot + 1) & mask;
            }
            next[slot] = idx as u32;
        }
        self.buckets = next;
    }

    /// Intern `node`, returning its unique [`TermId`].
    pub fn intern(&mut self, node: IteNode) -> TermId {
        if (self.nodes.len() + 1) * 10 >= self.buckets.len() * 7 {
            self.grow();
        }
        let mask = self.buckets.len() - 1;
        let mut slot = (hash_ite_node(node) as usize) & mask;
        loop {
            let cur = self.buckets[slot];
            if cur == EMPTY_SLOT {
                let id = self.nodes.len() as TermId;
                self.nodes.push(node);
                self.buckets[slot] = id;
                return id;
            }
            if self.nodes[cur as usize] == node {
                return cur;
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    pub fn konst(&mut self, b: bool) -> TermId {
        u32::from(b)
    }

    #[inline]
    pub fn var(&mut self, slot: u32) -> TermId {
        self.intern(IteNode::Var(slot))
    }

    #[inline]
    pub fn ite(&mut self, c: TermId, t: TermId, e: TermId) -> TermId {
        self.intern(IteNode::Ite(c, t, e))
    }

    #[inline]
    pub fn not(&mut self, a: TermId) -> TermId {
        self.ite(a, 0, 1)
    }

    #[inline]
    pub fn and(&mut self, a: TermId, b: TermId) -> TermId {
        self.ite(a, b, 0)
    }

    #[inline]
    pub fn or(&mut self, a: TermId, b: TermId) -> TermId {
        self.ite(a, 1, b)
    }

    #[inline]
    pub fn xor(&mut self, a: TermId, b: TermId) -> TermId {
        let nb = self.not(b);
        self.ite(a, nb, b)
    }

    #[inline]
    #[must_use]
    pub fn get(&self, id: TermId) -> IteNode {
        self.nodes[id as usize]
    }

    /// Post-order topological listing of distinct subterms reachable from `root`.
    #[must_use]
    pub fn subterms(&self, root: TermId) -> Vec<TermId> {
        let mut seen = vec![false; self.nodes.len()];
        let mut order = Vec::new();
        let mut stack = vec![(root, false)];
        while let Some((id, expanded)) = stack.pop() {
            if expanded {
                order.push(id);
            } else if !seen[id as usize] {
                seen[id as usize] = true;
                stack.push((id, true));
                if let IteNode::Ite(c, t, e) = self.get(id) {
                    stack.push((e, false));
                    stack.push((t, false));
                    stack.push((c, false));
                }
            }
        }
        order
    }

    #[inline]
    #[must_use]
    pub fn dsize(&self, root: TermId) -> usize {
        self.subterms(root).len()
    }

    /// Evaluate `root` directly on scalar Boolean inputs.
    #[must_use]
    pub fn eval_bool(&self, root: TermId, atoms: &[bool]) -> bool {
        let subs = self.subterms(root);
        let mut vals: BTreeMap<TermId, bool> = BTreeMap::new();
        for id in subs {
            let v = match self.get(id) {
                IteNode::Const(b) => b,
                IteNode::Var(i) => atoms.get(i as usize).copied().unwrap_or(false),
                IteNode::Ite(c, t, e) => {
                    if vals[&c] {
                        vals[&t]
                    } else {
                        vals[&e]
                    }
                }
            };
            vals.insert(id, v);
        }
        vals[&root]
    }
}

/// Compound Boolean query AST over atom bitmask slots (`0..vars`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BitmaskPredicate {
    Const(bool),
    Var(u32),
    Not(Box<BitmaskPredicate>),
    And(Box<BitmaskPredicate>, Box<BitmaskPredicate>),
    Or(Box<BitmaskPredicate>, Box<BitmaskPredicate>),
    Xor(Box<BitmaskPredicate>, Box<BitmaskPredicate>),
    Ite(
        Box<BitmaskPredicate>,
        Box<BitmaskPredicate>,
        Box<BitmaskPredicate>,
    ),
}

impl BitmaskPredicate {
    #[inline]
    #[must_use]
    pub fn konst(b: bool) -> Self {
        Self::Const(b)
    }

    #[inline]
    #[must_use]
    pub fn var(slot: u32) -> Self {
        Self::Var(slot)
    }

    #[inline]
    #[must_use]
    pub fn atom(slot: u32) -> Self {
        Self::Var(slot)
    }

    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn not(a: Self) -> Self {
        Self::Not(Box::new(a))
    }

    #[inline]
    #[must_use]
    pub fn and(a: Self, b: Self) -> Self {
        Self::And(Box::new(a), Box::new(b))
    }

    #[inline]
    #[must_use]
    pub fn or(a: Self, b: Self) -> Self {
        Self::Or(Box::new(a), Box::new(b))
    }

    #[inline]
    #[must_use]
    pub fn xor(a: Self, b: Self) -> Self {
        Self::Xor(Box::new(a), Box::new(b))
    }

    #[inline]
    #[must_use]
    pub fn ite(c: Self, t: Self, e: Self) -> Self {
        Self::Ite(Box::new(c), Box::new(t), Box::new(e))
    }

    #[inline]
    #[must_use]
    pub fn mux(c: Self, t: Self, e: Self) -> Self {
        Self::ite(c, t, e)
    }

    /// Highest referenced atom slot + 1 (`0` if purely constant).
    #[must_use]
    pub fn num_vars(&self) -> u32 {
        match self {
            Self::Const(_) => 0,
            Self::Var(i) => i.saturating_add(1),
            Self::Not(a) => a.num_vars(),
            Self::And(a, b) | Self::Or(a, b) | Self::Xor(a, b) => a.num_vars().max(b.num_vars()),
            Self::Ite(c, t, e) => c.num_vars().max(t.num_vars()).max(e.num_vars()),
        }
    }

    /// Evaluate the AST directly on scalar Booleans.
    #[must_use]
    pub fn eval_bool(&self, atoms: &[bool]) -> bool {
        match self {
            Self::Const(b) => *b,
            Self::Var(i) => atoms.get(*i as usize).copied().unwrap_or(false),
            Self::Not(a) => !a.eval_bool(atoms),
            Self::And(a, b) => a.eval_bool(atoms) && b.eval_bool(atoms),
            Self::Or(a, b) => a.eval_bool(atoms) || b.eval_bool(atoms),
            Self::Xor(a, b) => a.eval_bool(atoms) ^ b.eval_bool(atoms),
            Self::Ite(c, t, e) => {
                if c.eval_bool(atoms) {
                    t.eval_bool(atoms)
                } else {
                    e.eval_bool(atoms)
                }
            }
        }
    }

    /// Lower this AST into `dag`, returning its root [`TermId`].
    pub fn lower_into(&self, dag: &mut IteDag) -> TermId {
        match self {
            Self::Const(b) => dag.konst(*b),
            Self::Var(i) => dag.var(*i),
            Self::Not(a) => {
                let va = a.lower_into(dag);
                dag.not(va)
            }
            Self::And(a, b) => {
                let va = a.lower_into(dag);
                let vb = b.lower_into(dag);
                dag.and(va, vb)
            }
            Self::Or(a, b) => {
                let va = a.lower_into(dag);
                let vb = b.lower_into(dag);
                dag.or(va, vb)
            }
            Self::Xor(a, b) => {
                let va = a.lower_into(dag);
                let vb = b.lower_into(dag);
                dag.xor(va, vb)
            }
            Self::Ite(c, t, e) => {
                let vc = c.lower_into(dag);
                let vt = t.lower_into(dag);
                let ve = e.lower_into(dag);
                dag.ite(vc, vt, ve)
            }
        }
    }
}

/// Register reference with free polarity inversion (`reg == u32::MAX` denotes constant `0`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Val {
    pub reg: u32,
    pub neg: bool,
}

impl Val {
    pub const FALSE: Self = Self {
        reg: u32::MAX,
        neg: false,
    };
    pub const TRUE: Self = Self {
        reg: u32::MAX,
        neg: true,
    };

    #[inline]
    #[must_use]
    pub const fn inv(self) -> Self {
        Self {
            reg: self.reg,
            neg: !self.neg,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_const(self) -> Option<bool> {
        if self.reg == u32::MAX {
            Some(self.neg)
        } else {
            None
        }
    }
}

/// Linear bitmask register instruction.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Op {
    /// Bitwise `x & y`.
    And(Val, Val),
    /// Bitwise `x ^ y`.
    Xor(Val, Val),
    /// Bitwise controlled choice `y ^ (c & (x ^ y))` (`if c then x else y`).
    Mux(Val, Val, Val),
}

/// Scalar 3-valued Kleene dual-rail summary for a coarse stripe/block predicate atom.
///
/// - `may_true`: `true` if at least one row in the stripe/block *may* satisfy the atom.
/// - `may_false`: `true` if at least one row in the stripe/block *may* falsify the atom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KleeneBool {
    pub may_true: bool,
    pub may_false: bool,
}

impl KleeneBool {
    pub const UNKNOWN: Self = Self {
        may_true: true,
        may_false: true,
    };
    pub const ALWAYS_TRUE: Self = Self {
        may_true: true,
        may_false: false,
    };
    pub const ALWAYS_FALSE: Self = Self {
        may_true: false,
        may_false: true,
    };

    #[inline]
    #[must_use]
    pub const fn exact(b: bool) -> Self {
        Self {
            may_true: b,
            may_false: !b,
        }
    }

    /// Over-approximate Bloom / signature summary where `false` is definitive (`!may_contain => 0`
    /// matching rows) while `true` may still include non-matching rows (`may_false = true`).
    #[inline]
    #[must_use]
    pub const fn bloom(may_contain: bool) -> Self {
        Self {
            may_true: may_contain,
            may_false: true,
        }
    }

    #[inline]
    #[must_use]
    pub const fn inv(self) -> Self {
        Self {
            may_true: self.may_false,
            may_false: self.may_true,
        }
    }
}

/// 64-way bit-parallel Kleene dual-rail register (`(may_true, may_false)` across 64 stripes/blocks).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KleeneMask64 {
    pub may_true: u64,
    pub may_false: u64,
}

impl KleeneMask64 {
    pub const FALSE: Self = Self {
        may_true: 0,
        may_false: !0u64,
    };
    pub const TRUE: Self = Self {
        may_true: !0u64,
        may_false: 0,
    };

    #[inline(always)]
    #[must_use]
    pub const fn inv(self) -> Self {
        Self {
            may_true: self.may_false,
            may_false: self.may_true,
        }
    }
}

/// Optional domain theory constraints for `PROVEN UNSAT` query short-circuiting.
///
/// - `mutex_groups`: slices of atom indices where **at most one** atom can be `true` on any single
///   JSON document (e.g. `&[&[0, 1]]` for `status == "ok"` and `status == "error"`).
/// - `implications`: pairs `(a, b)` where `atom_a == true` implies `atom_b == true` on every
///   document (e.g. `(lat > 500) => (lat > 100)`).
#[derive(Clone, Copy, Debug, Default)]
pub struct PredicateConstraints<'a> {
    pub mutex_groups: &'a [&'a [u32]],
    pub implications: &'a [(u32, u32)],
}

#[derive(Default)]
struct TapeBuilder {
    vars: u32,
    ops: Vec<Op>,
    cse: BTreeMap<Op, u32>,
}

impl TapeBuilder {
    fn emit(&mut self, op: Op) -> Val {
        if let Some(&reg) = self.cse.get(&op) {
            return Val { reg, neg: false };
        }
        let reg = self.vars + self.ops.len() as u32;
        self.ops.push(op);
        self.cse.insert(op, reg);
        Val { reg, neg: false }
    }

    fn and(&mut self, a: Val, b: Val) -> Val {
        if a == Val::FALSE || b == Val::FALSE || a == b.inv() {
            return Val::FALSE;
        }
        if a == Val::TRUE || a == b {
            return b;
        }
        if b == Val::TRUE {
            return a;
        }
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        self.emit(Op::And(x, y))
    }

    fn xor(&mut self, mut a: Val, mut b: Val) -> Val {
        if a.reg == u32::MAX {
            return if a.neg { b.inv() } else { b };
        }
        if b.reg == u32::MAX {
            return if b.neg { a.inv() } else { a };
        }
        let neg = a.neg ^ b.neg;
        a.neg = false;
        b.neg = false;
        if a == b {
            return if neg { Val::TRUE } else { Val::FALSE };
        }
        let (x, y) = if a <= b { (a, b) } else { (b, a) };
        let mut out = self.emit(Op::Xor(x, y));
        out.neg ^= neg;
        out
    }

    fn ite(&mut self, mut c: Val, mut t: Val, mut e: Val) -> Val {
        if let Some(k) = c.is_const() {
            return if k { t } else { e };
        }
        if c.neg {
            c = c.inv();
            core::mem::swap(&mut t, &mut e);
        }
        if t == e {
            return t;
        }
        if t == Val::TRUE || t == c {
            return self.and(c.inv(), e.inv()).inv();
        }
        if t == Val::FALSE || t == c.inv() {
            return self.and(c.inv(), e);
        }
        if e == Val::FALSE || e == c {
            return self.and(c, t);
        }
        if e == Val::TRUE || e == c.inv() {
            return self.and(c, t.inv()).inv();
        }
        if t == e.inv() {
            return self.xor(c, e);
        }
        if t.neg {
            return self.ite(c, t.inv(), e.inv()).inv();
        }
        self.emit(Op::Mux(c, t, e))
    }
}

#[inline]
fn op_operands(op: Op) -> ([Val; 3], usize) {
    match op {
        Op::And(x, y) | Op::Xor(x, y) => ([x, y, x], 2),
        Op::Mux(c, x, y) => ([c, x, y], 3),
    }
}

/// Stack fast-path register capacity for zero-allocation `eval_u64` (`128 * 8 = 1 KiB`).
const STACK_REGS_U64: usize = 128;
/// Stack fast-path register capacity for zero-allocation `eval_u64x8` (`64 * 64 = 4 KiB`).
const STACK_REGS_512: usize = 64;

/// Compiled branchless bitmask predicate tape (`0..vars` = input atom registers,
/// `vars + i` = output of `ops[i]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitmaskPredicateTape {
    pub vars: u32,
    pub ops: Vec<Op>,
    pub out: Val,
}

impl BitmaskPredicateTape {
    /// Compile a [`BitmaskPredicate`] AST into a minimal hash-consed register tape.
    #[must_use]
    pub fn compile(pred: &BitmaskPredicate) -> Self {
        let vars = pred.num_vars();
        let mut dag = IteDag::new();
        let root = pred.lower_into(&mut dag);
        Self::from_ite_dag(&dag, root, vars)
    }

    /// Lower `root` of an [`IteDag`] over `vars` atom slots into a dead-code-eliminated register tape.
    #[must_use]
    pub fn from_ite_dag(dag: &IteDag, root: TermId, vars: u32) -> Self {
        let mut b = TapeBuilder {
            vars,
            ..TapeBuilder::default()
        };
        let subs = dag.subterms(root);
        let mut val_map: BTreeMap<TermId, Val> = BTreeMap::new();
        for u in subs {
            let v = match dag.get(u) {
                IteNode::Const(k) => {
                    if k {
                        Val::TRUE
                    } else {
                        Val::FALSE
                    }
                }
                IteNode::Var(i) => Val { reg: i, neg: false },
                IteNode::Ite(c, t, e) => b.ite(val_map[&c], val_map[&t], val_map[&e]),
            };
            val_map.insert(u, v);
        }
        let mut tape = Self {
            vars,
            ops: b.ops,
            out: val_map[&root],
        };
        tape.remove_dead();
        tape
    }

    /// Total register slots required (`vars as usize + ops.len()`).
    #[inline]
    #[must_use]
    pub fn total_regs(&self) -> usize {
        self.vars as usize + self.ops.len()
    }

    /// Reverse liveness pass dropping unreachable ops and renumbering live registers densely.
    pub fn remove_dead(&mut self) {
        let n = self.vars as usize;
        let mut live = vec![false; n + self.ops.len()];
        if self.out.reg != u32::MAX {
            live[self.out.reg as usize] = true;
        }
        for i in (0..self.ops.len()).rev() {
            if live[n + i] {
                let (vals, k) = op_operands(self.ops[i]);
                for v in &vals[..k] {
                    if v.reg != u32::MAX {
                        live[v.reg as usize] = true;
                    }
                }
            }
        }
        let mut remap: Vec<u32> = (0..self.vars).collect();
        let mut kept = Vec::with_capacity(self.ops.len());
        let fix = |v: Val, map: &[u32]| {
            if v.reg == u32::MAX {
                v
            } else {
                Val {
                    reg: map[v.reg as usize],
                    neg: v.neg,
                }
            }
        };
        for (i, &op) in self.ops.iter().enumerate() {
            let new_reg = if live[n + i] {
                kept.push(match op {
                    Op::And(x, y) => Op::And(fix(x, &remap), fix(y, &remap)),
                    Op::Xor(x, y) => Op::Xor(fix(x, &remap), fix(y, &remap)),
                    Op::Mux(c, x, y) => Op::Mux(fix(c, &remap), fix(x, &remap), fix(y, &remap)),
                });
                self.vars + kept.len() as u32 - 1
            } else {
                u32::MAX
            };
            remap.push(new_reg);
        }
        self.out = fix(self.out, &remap);
        self.ops = kept;
    }

    /// Evaluate the tape branchlessly across 64 parallel items (`u64`) using caller-provided `regs`
    /// (`regs.len() >= self.total_regs()`), performing **zero heap allocations**.
    #[inline]
    #[must_use]
    pub fn eval_u64_with_scratch(&self, atoms: &[u64], regs: &mut [u64]) -> u64 {
        if let Some(k) = self.out.is_const() {
            return if k { !0u64 } else { 0u64 };
        }
        let n_vars = self.vars as usize;
        assert!(regs.len() >= n_vars + self.ops.len());
        for (i, slot) in regs.iter_mut().enumerate().take(n_vars) {
            *slot = atoms.get(i).copied().unwrap_or(0);
        }
        #[inline(always)]
        fn rd(regs: &[u64], v: Val) -> u64 {
            let r = if v.reg == u32::MAX {
                0u64
            } else {
                regs[v.reg as usize]
            };
            if v.neg { !r } else { r }
        }
        for (i, &op) in self.ops.iter().enumerate() {
            regs[n_vars + i] = match op {
                Op::And(x, y) => rd(regs, x) & rd(regs, y),
                Op::Xor(x, y) => rd(regs, x) ^ rd(regs, y),
                Op::Mux(c, x, y) => {
                    let (cv, xv, yv) = (rd(regs, c), rd(regs, x), rd(regs, y));
                    yv ^ (cv & (xv ^ yv))
                }
            };
        }
        rd(regs, self.out)
    }

    /// Evaluate the tape branchlessly across 64 parallel items (`u64`), using a stack register file
    /// with **zero heap allocations** whenever `total_regs() <= 128`.
    #[inline]
    #[must_use]
    pub fn eval_u64(&self, atoms: &[u64]) -> u64 {
        if let Some(k) = self.out.is_const() {
            return if k { !0u64 } else { 0u64 };
        }
        let need = self.total_regs();
        if need <= STACK_REGS_U64 {
            let mut stack = [0u64; STACK_REGS_U64];
            self.eval_u64_with_scratch(atoms, &mut stack[..need])
        } else {
            let mut heap = vec![0u64; need];
            self.eval_u64_with_scratch(atoms, &mut heap)
        }
    }

    /// Evaluate the tape branchlessly across `64 * N` parallel bits (`&[[u64; N]]`) using
    /// caller-provided `regs` (`regs.len() >= self.total_regs()`), performing **zero heap allocations**.
    #[inline]
    #[must_use]
    pub fn eval_lanes_with_scratch<const N: usize>(
        &self,
        atoms: &[[u64; N]],
        regs: &mut [[u64; N]],
    ) -> [u64; N] {
        if let Some(k) = self.out.is_const() {
            return if k { [!0u64; N] } else { [0u64; N] };
        }
        let n_vars = self.vars as usize;
        assert!(regs.len() >= n_vars + self.ops.len());
        for (i, slot) in regs.iter_mut().enumerate().take(n_vars) {
            *slot = atoms.get(i).copied().unwrap_or([0u64; N]);
        }
        #[inline(always)]
        fn rd<const N: usize>(regs: &[[u64; N]], v: Val) -> [u64; N] {
            let mut r = if v.reg == u32::MAX {
                [0u64; N]
            } else {
                regs[v.reg as usize]
            };
            if v.neg {
                for w in &mut r {
                    *w = !*w;
                }
            }
            r
        }
        for (i, &op) in self.ops.iter().enumerate() {
            let mut r = [0u64; N];
            match op {
                Op::And(x, y) => {
                    let (xv, yv) = (rd(regs, x), rd(regs, y));
                    for k in 0..N {
                        r[k] = xv[k] & yv[k];
                    }
                }
                Op::Xor(x, y) => {
                    let (xv, yv) = (rd(regs, x), rd(regs, y));
                    for k in 0..N {
                        r[k] = xv[k] ^ yv[k];
                    }
                }
                Op::Mux(c, x, y) => {
                    let (cv, xv, yv) = (rd(regs, c), rd(regs, x), rd(regs, y));
                    for k in 0..N {
                        r[k] = yv[k] ^ (cv[k] & (xv[k] ^ yv[k]));
                    }
                }
            }
            regs[n_vars + i] = r;
        }
        rd(regs, self.out)
    }

    /// Evaluate the tape branchlessly across `64 * N` parallel bits (`&[[u64; N]]`).
    #[inline]
    #[must_use]
    pub fn eval_lanes<const N: usize>(&self, atoms: &[[u64; N]]) -> [u64; N] {
        if let Some(k) = self.out.is_const() {
            return if k { [!0u64; N] } else { [0u64; N] };
        }
        let need = self.total_regs();
        if N <= 8 && need <= STACK_REGS_512 {
            let mut stack = [[0u64; N]; STACK_REGS_512];
            self.eval_lanes_with_scratch(atoms, &mut stack[..need])
        } else {
            let mut heap = vec![[0u64; N]; need];
            self.eval_lanes_with_scratch(atoms, &mut heap)
        }
    }

    /// Evaluate the tape across a sequence of `&[[u64; N]]` batches into `out`, reusing a single
    /// register scratch file across every batch.
    pub fn eval_batches_into<const N: usize>(&self, batches: &[&[[u64; N]]], out: &mut [[u64; N]]) {
        assert!(out.len() >= batches.len());
        if let Some(k) = self.out.is_const() {
            let fill = if k { [!0u64; N] } else { [0u64; N] };
            out[..batches.len()].fill(fill);
            return;
        }
        let need = self.total_regs();
        if N <= 8 && need <= STACK_REGS_512 {
            let mut stack = [[0u64; N]; STACK_REGS_512];
            for (dst, &atoms) in out.iter_mut().zip(batches) {
                *dst = self.eval_lanes_with_scratch(atoms, &mut stack[..need]);
            }
        } else {
            let mut heap = vec![[0u64; N]; need];
            for (dst, &atoms) in out.iter_mut().zip(batches) {
                *dst = self.eval_lanes_with_scratch(atoms, &mut heap);
            }
        }
    }

    /// Evaluate the tape branchlessly across 512 parallel bits (`[u64; 8]`) using caller-provided
    /// `regs` (`regs.len() >= self.total_regs()`), performing **zero heap allocations**.
    #[inline]
    #[must_use]
    pub fn eval_u64x8_with_scratch(&self, atoms: &[[u64; 8]], regs: &mut [[u64; 8]]) -> [u64; 8] {
        self.eval_lanes_with_scratch::<8>(atoms, regs)
    }

    /// Evaluate the tape branchlessly across 512 parallel bits (`[u64; 8]`), using a stack register
    /// file with **zero heap allocations** whenever `total_regs() <= 64`.
    #[inline]
    #[must_use]
    pub fn eval_u64x8(&self, atoms: &[[u64; 8]]) -> [u64; 8] {
        self.eval_lanes::<8>(atoms)
    }

    /// Single-assignment scalar Boolean convenience evaluator.
    #[inline]
    #[must_use]
    pub fn eval_bool(&self, atoms: &[bool]) -> bool {
        if self.vars as usize <= STACK_REGS_U64 {
            let mut buf = [0u64; STACK_REGS_U64];
            let n = self.vars as usize;
            for (slot, &b) in buf[..n].iter_mut().zip(atoms) {
                *slot = u64::from(b);
            }
            (self.eval_u64(&buf[..n]) & 1) != 0
        } else {
            let buf: Vec<u64> = (0..self.vars as usize)
                .map(|i| u64::from(atoms.get(i).copied().unwrap_or(false)))
                .collect();
            (self.eval_u64(&buf) & 1) != 0
        }
    }

    // ========================================================================
    // 3-Valued Kleene Dual-Rail `(may_true, may_false)` Sound Pruning Evaluators
    // ========================================================================

    /// Soundly evaluate 64 coarse stripe/block summaries in parallel using 3-valued Kleene
    /// dual-rail logic (`(may_true, may_false)`), guaranteeing **0 false negatives** across
    /// arbitrary nested `NOT`, `AND`, `OR`, `XOR`, and `ITE/MUX`.
    #[inline]
    #[must_use]
    pub fn eval_kleene_u64_with_scratch(
        &self,
        atoms: &[KleeneMask64],
        regs: &mut [KleeneMask64],
    ) -> KleeneMask64 {
        if let Some(k) = self.out.is_const() {
            return if k {
                KleeneMask64::TRUE
            } else {
                KleeneMask64::FALSE
            };
        }
        let n_vars = self.vars as usize;
        assert!(regs.len() >= n_vars + self.ops.len());
        for (i, slot) in regs.iter_mut().enumerate().take(n_vars) {
            *slot = atoms.get(i).copied().unwrap_or(KleeneMask64::FALSE);
        }
        #[inline(always)]
        fn rd_k(regs: &[KleeneMask64], v: Val) -> KleeneMask64 {
            let r = if v.reg == u32::MAX {
                KleeneMask64::FALSE
            } else {
                regs[v.reg as usize]
            };
            if v.neg { r.inv() } else { r }
        }
        for (i, &op) in self.ops.iter().enumerate() {
            regs[n_vars + i] = match op {
                Op::And(x, y) => {
                    let (xv, yv) = (rd_k(regs, x), rd_k(regs, y));
                    KleeneMask64 {
                        may_true: xv.may_true & yv.may_true,
                        may_false: xv.may_false | yv.may_false,
                    }
                }
                Op::Xor(x, y) => {
                    let (xv, yv) = (rd_k(regs, x), rd_k(regs, y));
                    KleeneMask64 {
                        may_true: (xv.may_true & yv.may_false) | (xv.may_false & yv.may_true),
                        may_false: (xv.may_true & yv.may_true) | (xv.may_false & yv.may_false),
                    }
                }
                Op::Mux(c, x, y) => {
                    let (cv, xv, yv) = (rd_k(regs, c), rd_k(regs, x), rd_k(regs, y));
                    KleeneMask64 {
                        may_true: (cv.may_true & xv.may_true) | (cv.may_false & yv.may_true),
                        may_false: (cv.may_true & xv.may_false) | (cv.may_false & yv.may_false),
                    }
                }
            };
        }
        rd_k(regs, self.out)
    }

    /// Soundly evaluate 64 coarse stripe/block summaries in parallel using stack registers when
    /// `total_regs() <= 128`.
    #[inline]
    #[must_use]
    pub fn eval_kleene_u64(&self, atoms: &[KleeneMask64]) -> KleeneMask64 {
        if let Some(k) = self.out.is_const() {
            return if k {
                KleeneMask64::TRUE
            } else {
                KleeneMask64::FALSE
            };
        }
        let need = self.total_regs();
        if need <= STACK_REGS_U64 {
            let mut stack = [KleeneMask64::default(); STACK_REGS_U64];
            self.eval_kleene_u64_with_scratch(atoms, &mut stack[..need])
        } else {
            let mut heap = vec![KleeneMask64::default(); need];
            self.eval_kleene_u64_with_scratch(atoms, &mut heap)
        }
    }

    /// Soundly evaluate `512` (`8 * 64`) coarse stripe/block summaries in parallel using Kleene
    /// dual-rail logic with caller-provided scratch `(may_true_regs, may_false_regs)`.
    #[inline]
    #[must_use]
    pub fn eval_kleene_u64x8_with_scratch(
        &self,
        atoms_mt: &[[u64; 8]],
        atoms_mf: &[[u64; 8]],
        regs_mt: &mut [[u64; 8]],
        regs_mf: &mut [[u64; 8]],
    ) -> ([u64; 8], [u64; 8]) {
        if let Some(k) = self.out.is_const() {
            return if k {
                ([!0u64; 8], [0u64; 8])
            } else {
                ([0u64; 8], [!0u64; 8])
            };
        }
        let n_vars = self.vars as usize;
        let need = n_vars + self.ops.len();
        assert!(regs_mt.len() >= need && regs_mf.len() >= need);
        for i in 0..n_vars {
            regs_mt[i] = atoms_mt.get(i).copied().unwrap_or([0u64; 8]);
            regs_mf[i] = atoms_mf.get(i).copied().unwrap_or([!0u64; 8]);
        }
        #[inline(always)]
        fn rd_pair(regs_mt: &[[u64; 8]], regs_mf: &[[u64; 8]], v: Val) -> ([u64; 8], [u64; 8]) {
            let (mt, mf) = if v.reg == u32::MAX {
                ([0u64; 8], [!0u64; 8])
            } else {
                (regs_mt[v.reg as usize], regs_mf[v.reg as usize])
            };
            if v.neg { (mf, mt) } else { (mt, mf) }
        }
        for (i, &op) in self.ops.iter().enumerate() {
            let (mut omt, mut omf) = ([0u64; 8], [0u64; 8]);
            match op {
                Op::And(x, y) => {
                    let ((xmt, xmf), (ymt, ymf)) =
                        (rd_pair(regs_mt, regs_mf, x), rd_pair(regs_mt, regs_mf, y));
                    for w in 0..8 {
                        omt[w] = xmt[w] & ymt[w];
                        omf[w] = xmf[w] | ymf[w];
                    }
                }
                Op::Xor(x, y) => {
                    let ((xmt, xmf), (ymt, ymf)) =
                        (rd_pair(regs_mt, regs_mf, x), rd_pair(regs_mt, regs_mf, y));
                    for w in 0..8 {
                        omt[w] = (xmt[w] & ymf[w]) | (xmf[w] & ymt[w]);
                        omf[w] = (xmt[w] & ymt[w]) | (xmf[w] & ymf[w]);
                    }
                }
                Op::Mux(c, x, y) => {
                    let ((cmt, cmf), (xmt, xmf), (ymt, ymf)) = (
                        rd_pair(regs_mt, regs_mf, c),
                        rd_pair(regs_mt, regs_mf, x),
                        rd_pair(regs_mt, regs_mf, y),
                    );
                    for w in 0..8 {
                        omt[w] = (cmt[w] & xmt[w]) | (cmf[w] & ymt[w]);
                        omf[w] = (cmt[w] & xmf[w]) | (cmf[w] & ymf[w]);
                    }
                }
            }
            regs_mt[n_vars + i] = omt;
            regs_mf[n_vars + i] = omf;
        }
        rd_pair(regs_mt, regs_mf, self.out)
    }

    // ========================================================================
    // `#![no_std]` Propositional `PROVEN UNSAT` & CEC Equivalence Certification
    // ========================================================================

    /// Return `true` iff no Boolean assignment to `0..vars` can satisfy this predicate tape.
    #[must_use]
    pub fn is_unsatisfiable(&self) -> bool {
        self.is_unsat_with_constraints(&PredicateConstraints::default())
    }

    /// Return `true` iff this predicate tape is unsatisfiable under `constraints` (mutual-exclusion
    /// groups such as `status == "ok"` vs `status == "error"`, and implications such as
    /// `(lat > 500) => (lat > 100)`).
    ///
    /// Uses a zero-allocation `512`-way register truth-table sweep when `max_vars <= 12` (`<= 8`
    /// passes, `< 200 ns`) and an exact Tseitin unit-propagation DPLL solver for `max_vars > 12`.
    #[must_use]
    pub fn is_unsat_with_constraints(&self, constraints: &PredicateConstraints<'_>) -> bool {
        if let Some(k) = self.out.is_const() {
            if !k {
                return true;
            }
            if constraints.mutex_groups.is_empty() && constraints.implications.is_empty() {
                return false;
            }
        }

        let mut max_v = self.vars;
        for g in constraints.mutex_groups {
            for &v in *g {
                max_v = max_v.max(v.saturating_add(1));
            }
        }
        for &(a, b) in constraints.implications {
            max_v = max_v.max(a.saturating_add(1)).max(b.saturating_add(1));
        }

        if max_v == 0 {
            return !self.eval_bool(&[]);
        }

        if max_v <= 12 && self.total_regs() <= STACK_REGS_512 {
            let total_assigns = 1usize << max_v;
            let blocks = total_assigns.div_ceil(512);
            let mut basis = [[0u64; 8]; 12];
            let mut regs = [[0u64; 8]; STACK_REGS_512];
            let need = self.total_regs().max(1);

            for blk in 0..blocks {
                let base_row = blk * 512;
                for (v, lane) in basis.iter_mut().enumerate().take(max_v as usize) {
                    if v < 6 {
                        let pat = match v {
                            0 => 0xAAAA_AAAA_AAAA_AAAAu64,
                            1 => 0xCCCC_CCCC_CCCC_CCCCu64,
                            2 => 0xF0F0_F0F0_F0F0_F0F0u64,
                            3 => 0xFF00_FF00_FF00_FF00u64,
                            4 => 0xFFFF_0000_FFFF_0000u64,
                            _ => 0xFFFF_FFFF_0000_0000u64,
                        };
                        *lane = [pat; 8];
                    } else {
                        for (w, slot) in lane.iter_mut().enumerate() {
                            let idx = base_row + w * 64;
                            *slot = if ((idx >> v) & 1) != 0 { !0u64 } else { 0u64 };
                        }
                    }
                }

                let mut valid = [!0u64; 8];
                if total_assigns < 512 {
                    for (w, slot) in valid.iter_mut().enumerate() {
                        let lo = w * 64;
                        if lo >= total_assigns {
                            *slot = 0;
                        } else if lo + 64 > total_assigns {
                            *slot = (1u64 << (total_assigns - lo)) - 1;
                        }
                    }
                }
                for grp in constraints.mutex_groups {
                    if grp.len() >= 2 {
                        for w in 0..8 {
                            let mut seen_one = 0u64;
                            let mut two_or_more = 0u64;
                            for &v in *grp {
                                let bv = basis[v as usize][w];
                                two_or_more |= seen_one & bv;
                                seen_one |= bv;
                            }
                            valid[w] &= !two_or_more;
                        }
                    }
                }
                for &(a, b) in constraints.implications {
                    let (au, bu) = (a as usize, b as usize);
                    for w in 0..8 {
                        valid[w] &= (!basis[au][w]) | basis[bu][w];
                    }
                }

                if valid == [0u64; 8] {
                    continue;
                }
                let out =
                    self.eval_u64x8_with_scratch(&basis[..self.vars as usize], &mut regs[..need]);
                for w in 0..8 {
                    if (out[w] & valid[w]) != 0 {
                        return false;
                    }
                }
            }
            return true;
        }

        !tseitin_dpll_satisfiable(self, max_v as usize, constraints)
    }

    /// Combinational Equivalence Check (CEC miter): returns `true` iff `self` and `other` produce
    /// identical Boolean outputs across **all** $2^N$ truth-table assignments.
    #[must_use]
    pub fn is_equivalent(&self, other: &Self) -> bool {
        if self == other {
            return true;
        }
        let max_v = self.vars.max(other.vars);
        let mut b = TapeBuilder {
            vars: max_v,
            ..TapeBuilder::default()
        };
        let remap_tape = |t: &Self, tb: &mut TapeBuilder| -> Val {
            if t.out.is_const().is_some() {
                return t.out;
            }
            let n = t.vars as usize;
            let mut map = Vec::with_capacity(n + t.ops.len());
            for i in 0..t.vars {
                map.push(Val { reg: i, neg: false });
            }
            let tr = |v: Val, m: &[Val]| -> Val {
                if v.reg == u32::MAX {
                    v
                } else {
                    let base = m[v.reg as usize];
                    if v.neg { base.inv() } else { base }
                }
            };
            for &op in &t.ops {
                let v = match op {
                    Op::And(x, y) => tb.and(tr(x, &map), tr(y, &map)),
                    Op::Xor(x, y) => tb.xor(tr(x, &map), tr(y, &map)),
                    Op::Mux(c, x, y) => tb.ite(tr(c, &map), tr(x, &map), tr(y, &map)),
                };
                map.push(v);
            }
            tr(t.out, &map)
        };
        let va = remap_tape(self, &mut b);
        let vb = remap_tape(other, &mut b);
        let diff = b.xor(va, vb);
        let mut miter = Self {
            vars: max_v,
            ops: b.ops,
            out: diff,
        };
        miter.remove_dead();
        miter.is_unsatisfiable()
    }

    /// Evaluate this register tape bitwise across 512-bit [`crate::tesla::JsonSig512`] signatures.
    #[cfg(feature = "tesla")]
    #[cfg_attr(docsrs, doc(cfg(feature = "tesla")))]
    #[inline]
    #[must_use]
    pub fn eval_sig512(&self, atoms: &[crate::tesla::JsonSig512]) -> crate::tesla::JsonSig512 {
        if let Some(k) = self.out.is_const() {
            return crate::tesla::JsonSig512::from_words(if k { [!0u64; 8] } else { [0u64; 8] });
        }
        let n_vars = self.vars as usize;
        if n_vars <= STACK_REGS_512 && self.total_regs() <= STACK_REGS_512 {
            let mut in_words = [[0u64; 8]; STACK_REGS_512];
            for (i, slot) in in_words.iter_mut().enumerate().take(n_vars) {
                if let Some(s) = atoms.get(i) {
                    *slot = *s.as_words();
                }
            }
            let mut regs = [[0u64; 8]; STACK_REGS_512];
            let out =
                self.eval_u64x8_with_scratch(&in_words[..n_vars], &mut regs[..self.total_regs()]);
            crate::tesla::JsonSig512::from_words(out)
        } else {
            let in_words: Vec<[u64; 8]> = (0..n_vars)
                .map(|i| atoms.get(i).map_or([0u64; 8], |s| *s.as_words()))
                .collect();
            crate::tesla::JsonSig512::from_words(self.eval_u64x8(&in_words))
        }
    }

    /// Evaluate a compound Boolean query over exact per-document [`crate::tesla::JsonSig512`]
    /// containment atoms (`atom_a(doc) = doc.contains_query(&atom_queries[a])`), packing 512
    /// documents per `[u64; 8]` pass into `out_words` and returning the matching bit count.
    #[cfg(feature = "tesla")]
    #[cfg_attr(docsrs, doc(cfg(feature = "tesla")))]
    pub fn filter_doc_sigs512(
        &self,
        doc_sigs: &[crate::tesla::JsonSig512],
        atom_queries: &[crate::tesla::JsonSig512],
        out_words: &mut Vec<u64>,
    ) -> usize {
        let n_docs = doc_sigs.len();
        let n_words = n_docs.div_ceil(64);
        out_words.clear();
        out_words.resize(n_words, 0);
        if n_docs == 0 {
            return 0;
        }
        let n_vars = self.vars as usize;
        let mut atom_512 = vec![[0u64; 8]; n_vars];
        let mut atom_64 = vec![0u64; n_vars];
        let mut reg_512 = vec![[0u64; 8]; self.total_regs().max(1)];
        let mut reg_64 = vec![0u64; self.total_regs().max(1)];

        let mut total_hits = 0usize;
        let mut w_idx = 0usize;
        while w_idx + 8 <= n_words {
            for (a, slot) in atom_512.iter_mut().enumerate() {
                *slot = [0u64; 8];
                if let Some(q) = atom_queries.get(a) {
                    for (sub, word_slot) in slot.iter_mut().enumerate() {
                        let base = (w_idx + sub) * 64;
                        let mut m = 0u64;
                        for b in 0..64 {
                            if doc_sigs[base + b].contains_query(q) {
                                m |= 1u64 << b;
                            }
                        }
                        *word_slot = m;
                    }
                }
            }
            let res = self.eval_u64x8_with_scratch(&atom_512, &mut reg_512);
            for (sub, &rw) in res.iter().enumerate() {
                out_words[w_idx + sub] = rw;
                total_hits += rw.count_ones() as usize;
            }
            w_idx += 8;
        }
        while w_idx < n_words {
            let base = w_idx * 64;
            let valid = (n_docs - base).min(64);
            let tail_mask = if valid == 64 {
                !0u64
            } else {
                (1u64 << valid) - 1
            };
            for (a, slot) in atom_64.iter_mut().enumerate() {
                let mut m = 0u64;
                if let Some(q) = atom_queries.get(a) {
                    for b in 0..valid {
                        if doc_sigs[base + b].contains_query(q) {
                            m |= 1u64 << b;
                        }
                    }
                }
                *slot = m;
            }
            let rw = self.eval_u64_with_scratch(&atom_64, &mut reg_64) & tail_mask;
            out_words[w_idx] = rw;
            total_hits += rw.count_ones() as usize;
            w_idx += 1;
        }
        total_hits
    }

    /// Soundly prune `.tvj` document or block indices `active` using 3-valued Kleene dual-rail
    /// logic (`may_true = sig.contains_query(&q)`, `may_false = !0u64`), guaranteeing **0 false
    /// negatives** even when `self` contains `NOT`, `XOR`, or `ITE/MUX` over Bloom signatures,
    /// and short-circuiting immediately to `(empty, active.len())` when `constraints` prove `self`
    /// unsatisfiable.
    #[cfg(feature = "tesla")]
    #[cfg_attr(docsrs, doc(cfg(feature = "tesla")))]
    pub fn prune_doc_sigs512_kleene(
        &self,
        active: Vec<u32>,
        ngrams: &[crate::tesla::JsonSig512],
        atom_queries: &[crate::tesla::JsonSig512],
        constraints: Option<&PredicateConstraints<'_>>,
    ) -> (Vec<u32>, usize) {
        let orig_len = active.len();
        if orig_len == 0 {
            return (active, 0);
        }
        let default_c = PredicateConstraints::default();
        if self.is_unsat_with_constraints(constraints.unwrap_or(&default_c)) {
            return (Vec::new(), orig_len);
        }
        let n_vars = self.vars as usize;
        let need = self.total_regs().max(1);
        let mut atoms_mt = vec![[0u64; 8]; n_vars];
        let atoms_mf = vec![[!0u64; 8]; n_vars];
        let mut regs_mt = vec![[0u64; 8]; need];
        let mut regs_mf = vec![[0u64; 8]; need];
        let mut atoms_64 = vec![KleeneMask64::default(); n_vars];
        let mut regs_64 = vec![KleeneMask64::default(); need];

        let mut kept = Vec::with_capacity(orig_len);
        let mut idx = 0usize;
        while idx + 512 <= orig_len {
            for (a, slot) in atoms_mt.iter_mut().enumerate() {
                if let Some(q) = atom_queries.get(a) {
                    for (sub, word_slot) in slot.iter_mut().enumerate() {
                        let base = idx + sub * 64;
                        let mut m = 0u64;
                        for b in 0..64 {
                            let di = active[base + b] as usize;
                            if ngrams.get(di).is_none_or(|s| s.contains_query(q)) {
                                m |= 1u64 << b;
                            }
                        }
                        *word_slot = m;
                    }
                } else {
                    *slot = [!0u64; 8];
                }
            }
            let (surv_mt, _) = self.eval_kleene_u64x8_with_scratch(
                &atoms_mt,
                &atoms_mf,
                &mut regs_mt,
                &mut regs_mf,
            );
            for (sub, &w) in surv_mt.iter().enumerate() {
                let base = idx + sub * 64;
                let mut cur = w;
                while cur != 0 {
                    let b = cur.trailing_zeros() as usize;
                    kept.push(active[base + b]);
                    cur &= cur - 1;
                }
            }
            idx += 512;
        }
        while idx < orig_len {
            let valid = (orig_len - idx).min(64);
            let tail = if valid == 64 {
                !0u64
            } else {
                (1u64 << valid) - 1
            };
            for (a, slot) in atoms_64.iter_mut().enumerate() {
                let mut m = 0u64;
                if let Some(q) = atom_queries.get(a) {
                    for b in 0..valid {
                        let di = active[idx + b] as usize;
                        if ngrams.get(di).is_none_or(|s| s.contains_query(q)) {
                            m |= 1u64 << b;
                        }
                    }
                } else {
                    m = tail;
                }
                *slot = KleeneMask64 {
                    may_true: m,
                    may_false: !0u64,
                };
            }
            let surv = self
                .eval_kleene_u64_with_scratch(&atoms_64, &mut regs_64)
                .may_true
                & tail;
            let mut cur = surv;
            while cur != 0 {
                let b = cur.trailing_zeros() as usize;
                kept.push(active[idx + b]);
                cur &= cur - 1;
            }
            idx += valid;
        }
        let pruned = orig_len - kept.len();
        (kept, pruned)
    }
}

/// `#![no_std]` Tseitin CNF + iterative DPLL with unit propagation for `max_vars > 12`.
fn tseitin_dpll_satisfiable(
    tape: &BitmaskPredicateTape,
    max_vars: usize,
    constraints: &PredicateConstraints<'_>,
) -> bool {
    let total_vars = max_vars + tape.ops.len();
    let mut clauses: Vec<Vec<i32>> = Vec::with_capacity(tape.ops.len() * 4 + 16);

    let lit_of = |v: Val| -> Option<i32> {
        if v.reg == u32::MAX {
            None
        } else {
            let var1 = (v.reg as i32) + 1;
            Some(if v.neg { -var1 } else { var1 })
        }
    };

    for (i, &op) in tape.ops.iter().enumerate() {
        let z = ((tape.vars as usize + i) as i32) + 1;
        match op {
            Op::And(x, y) => {
                let (lx, ly) = (lit_of(x).unwrap(), lit_of(y).unwrap());
                clauses.push(vec![-z, lx]);
                clauses.push(vec![-z, ly]);
                clauses.push(vec![z, -lx, -ly]);
            }
            Op::Xor(x, y) => {
                let (lx, ly) = (lit_of(x).unwrap(), lit_of(y).unwrap());
                clauses.push(vec![-z, lx, ly]);
                clauses.push(vec![-z, -lx, -ly]);
                clauses.push(vec![z, -lx, ly]);
                clauses.push(vec![z, lx, -ly]);
            }
            Op::Mux(c, x, y) => {
                let (lc, lx, ly) = (lit_of(c).unwrap(), lit_of(x).unwrap(), lit_of(y).unwrap());
                clauses.push(vec![-lc, -z, lx]);
                clauses.push(vec![-lc, z, -lx]);
                clauses.push(vec![lc, -z, ly]);
                clauses.push(vec![lc, z, -ly]);
            }
        }
    }

    match tape.out.is_const() {
        Some(false) => return false,
        Some(true) => {}
        None => {
            if let Some(lo) = lit_of(tape.out) {
                clauses.push(vec![lo]);
            }
        }
    }

    for grp in constraints.mutex_groups {
        for i in 0..grp.len() {
            for j in (i + 1)..grp.len() {
                let a = (grp[i] as i32) + 1;
                let b = (grp[j] as i32) + 1;
                clauses.push(vec![-a, -b]);
            }
        }
    }
    for &(a, b) in constraints.implications {
        clauses.push(vec![-((a as i32) + 1), (b as i32) + 1]);
    }

    // Iterative DPLL stack over `assign[1..=total_vars]` (`0 = unassigned`, `1 = true`, `-1 = false`).
    let mut assign = vec![0i8; total_vars + 1];
    let mut trail: Vec<usize> = Vec::with_capacity(total_vars);
    let mut frames: Vec<(usize, usize, i8)> = Vec::with_capacity(max_vars + 1);

    let unit_prop = |clauses: &[Vec<i32>], assign: &mut [i8], trail: &mut Vec<usize>| -> bool {
        loop {
            let mut changed = false;
            for cl in clauses {
                let mut sat = false;
                let mut unk_cnt = 0usize;
                let mut last_unk = 0i32;
                for &lit in cl {
                    let v = lit.unsigned_abs() as usize;
                    let a = assign[v];
                    if (lit > 0 && a == 1) || (lit < 0 && a == -1) {
                        sat = true;
                        break;
                    }
                    if a == 0 {
                        unk_cnt += 1;
                        last_unk = lit;
                    }
                }
                if sat {
                    continue;
                }
                if unk_cnt == 0 {
                    return false;
                }
                if unk_cnt == 1 {
                    let v = last_unk.unsigned_abs() as usize;
                    assign[v] = if last_unk > 0 { 1 } else { -1 };
                    trail.push(v);
                    changed = true;
                }
            }
            if !changed {
                return true;
            }
        }
    };

    if !unit_prop(&clauses, &mut assign, &mut trail) {
        return false;
    }

    loop {
        if let Some(next_var) = (1..=total_vars).find(|&v| assign[v] == 0) {
            let mark = trail.len();
            assign[next_var] = 1;
            trail.push(next_var);
            frames.push((next_var, mark, 1));
            if unit_prop(&clauses, &mut assign, &mut trail) {
                continue;
            }
        } else {
            return true;
        }

        // Backtrack to last untried branch.
        loop {
            let Some((var, mark, tried)) = frames.pop() else {
                return false;
            };
            while trail.len() > mark {
                let v = trail.pop().unwrap();
                assign[v] = 0;
            }
            if tried == 1 {
                assign[var] = -1;
                trail.push(var);
                frames.push((var, mark, -1));
                if unit_prop(&clauses, &mut assign, &mut trail) {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhaustive_truth_table_6var_u64_and_9var_u64x8_parity() {
        let x = BitmaskPredicate::var;
        let pred = BitmaskPredicate::xor(
            BitmaskPredicate::ite(
                BitmaskPredicate::and(x(0), BitmaskPredicate::not(x(1))),
                BitmaskPredicate::or(x(2), x(3)),
                BitmaskPredicate::xor(x(3), BitmaskPredicate::not(x(4))),
            ),
            BitmaskPredicate::ite(x(5), x(1), BitmaskPredicate::and(x(0), x(4))),
        );
        let dag_tape = {
            let mut d = IteDag::new();
            let r = pred.lower_into(&mut d);
            assert!(d.dsize(r) >= 6);
            BitmaskPredicateTape::from_ite_dag(&d, r, 6)
        };
        let tape = BitmaskPredicateTape::compile(&pred);
        assert_eq!(tape, dag_tape);

        let basis_u64: [u64; 6] = [
            0xAAAA_AAAA_AAAA_AAAA,
            0xCCCC_CCCC_CCCC_CCCC,
            0xF0F0_F0F0_F0F0_F0F0,
            0xFF00_FF00_FF00_FF00,
            0xFFFF_0000_FFFF_0000,
            0xFFFF_FFFF_0000_0000,
        ];
        let got_64 = tape.eval_u64(&basis_u64);
        for row in 0..64usize {
            let assignment: [bool; 6] = core::array::from_fn(|i| ((row >> i) & 1) == 1);
            assert_eq!(
                ((got_64 >> row) & 1) == 1,
                pred.eval_bool(&assignment),
                "64-way mismatch at {row}"
            );
        }

        let pred9 = BitmaskPredicate::xor(
            pred,
            BitmaskPredicate::ite(
                x(6),
                BitmaskPredicate::or(x(7), x(8)),
                BitmaskPredicate::and(x(7), BitmaskPredicate::not(x(8))),
            ),
        );
        let tape9 = BitmaskPredicateTape::compile(&pred9);
        let mut basis_512 = [[0u64; 8]; 9];
        for v in 0..6 {
            basis_512[v] = [basis_u64[v]; 8];
        }
        for (v, lane) in basis_512.iter_mut().enumerate().skip(6) {
            for (w, slot) in lane.iter_mut().enumerate() {
                *slot = if ((w >> (v - 6)) & 1) == 1 {
                    !0u64
                } else {
                    0u64
                };
            }
        }
        let got_512 = tape9.eval_u64x8(&basis_512);
        for row in 0..512usize {
            let assignment: [bool; 9] = core::array::from_fn(|i| ((row >> i) & 1) == 1);
            let got_bit = ((got_512[row / 64] >> (row % 64)) & 1) == 1;
            assert_eq!(got_bit, pred9.eval_bool(&assignment), "row {row}");
        }
    }

    #[test]
    fn kleene_dual_rail_soundness_zero_false_negatives_and_proven_unsat() {
        let x = BitmaskPredicate::var;
        // Compound expression with nested NOT, XOR, and ITE!
        let pred = BitmaskPredicate::xor(
            BitmaskPredicate::not(BitmaskPredicate::and(x(0), x(1))),
            BitmaskPredicate::ite(x(2), BitmaskPredicate::not(x(0)), x(1)),
        );
        let tape = BitmaskPredicateTape::compile(&pred);

        // Exhaustively test all 3^3 = 27 non-empty Kleene summaries `(mt, mf)` (`mt | mf != 0`):
        // for every row assignment compatible with `(mt, mf)`, `pred(row) == true` MUST imply
        // `out.may_true == 1` and `pred(row) == false` MUST imply `out.may_false == 1`!
        let states = [
            KleeneBool::ALWAYS_FALSE,
            KleeneBool::ALWAYS_TRUE,
            KleeneBool::UNKNOWN,
        ];
        let mut masks = [KleeneMask64::default(); 3];
        for idx in 0..27usize {
            let s0 = states[idx % 3];
            let s1 = states[(idx / 3) % 3];
            let s2 = states[(idx / 9) % 3];
            for (k, st) in [s0, s1, s2].into_iter().enumerate() {
                if st.may_true {
                    masks[k].may_true |= 1u64 << idx;
                }
                if st.may_false {
                    masks[k].may_false |= 1u64 << idx;
                }
            }
        }
        let out = tape.eval_kleene_u64(&masks);
        for idx in 0..27usize {
            let s = [
                states[idx % 3],
                states[(idx / 3) % 3],
                states[(idx / 9) % 3],
            ];
            let out_mt = ((out.may_true >> idx) & 1) != 0;
            let out_mf = ((out.may_false >> idx) & 1) != 0;
            for bits in 0..8u8 {
                let a = [(bits & 1) != 0, (bits & 2) != 0, (bits & 4) != 0];
                let compat = (0..3).all(|k| if a[k] { s[k].may_true } else { s[k].may_false });
                if compat {
                    if pred.eval_bool(&a) {
                        assert!(out_mt, "FALSE NEGATIVE on state {idx}, assignment {a:?}!");
                    } else {
                        assert!(
                            out_mf,
                            "FALSE POSITIVE-ONLY on state {idx}, assignment {a:?}!"
                        );
                    }
                }
            }
        }

        // PROVEN UNSAT with domain constraints (both <=12-var SIMD sweep and >12-var Tseitin DPLL):
        // Suppose atom 0 (`status=="ok"`) and atom 1 (`status=="error"`) are mutually exclusive,
        // and atom 2 (`lat > 500`) implies atom 3 (`lat > 100`).
        let q_bad1 = BitmaskPredicateTape::compile(&BitmaskPredicate::and(x(0), x(1)));
        let q_bad2 = BitmaskPredicateTape::compile(&BitmaskPredicate::and(
            x(2),
            BitmaskPredicate::not(x(3)),
        ));
        let c_small = PredicateConstraints {
            mutex_groups: &[&[0, 1]],
            implications: &[(2, 3)],
        };
        assert!(!q_bad1.is_unsatisfiable());
        assert!(q_bad1.is_unsat_with_constraints(&c_small));
        assert!(q_bad2.is_unsat_with_constraints(&c_small));

        // > 12 variables forces Tseitin DPLL path:
        let q_large_unsat = BitmaskPredicateTape::compile(&BitmaskPredicate::and(x(14), x(15)));
        let c_large = PredicateConstraints {
            mutex_groups: &[&[14, 15]],
            implications: &[],
        };
        assert!(!q_large_unsat.is_unsatisfiable());
        assert!(q_large_unsat.is_unsat_with_constraints(&c_large));

        // CEC equivalence miter across De Morgan + Shannon expansion:
        let p_a = BitmaskPredicateTape::compile(&BitmaskPredicate::xor(x(0), x(1)));
        let p_b = BitmaskPredicateTape::compile(&BitmaskPredicate::or(
            BitmaskPredicate::and(x(0), BitmaskPredicate::not(x(1))),
            BitmaskPredicate::and(BitmaskPredicate::not(x(0)), x(1)),
        ));
        assert!(p_a.is_equivalent(&p_b));
    }

    #[cfg(feature = "venturi")]
    #[test]
    fn venturi_straddling_zone_map_kleene_tape_zero_false_negatives() {
        use crate::venturi::{SelectionMask, VenturiStore};

        // Stripe 4 has `status == "error"` and `lat in [400..463]` — straddling `lat > 420`!
        // Naive `eval_zone_map_tape` on `status == "error" XOR (lat > 420)` would compute
        // `true ^ true = false` and DROP stripe 4 (21 matching rows `400..=420`!).
        // Kleene dual-rail `(may_true, may_false)` MUST keep stripe 4!
        let mut nd = alloc::string::String::new();
        for s in 0..8usize {
            let status = if s % 2 == 0 { "error" } else { "ok" };
            let base_lat = (s as i64) * 100;
            for r in 0..64usize {
                let id = s * 64 + r;
                let lat = base_lat + (r as i64);
                nd.push_str(&alloc::format!(
                    "{{\"id\":{id},\"status\":\"{status}\",\"lat\":{lat}}}\n"
                ));
            }
        }
        let mut store = VenturiStore::new();
        store.set_stripe_rows(64);
        store.ingest_ndjson(&nd).unwrap();
        assert_eq!(store.catalog().stripes.len(), 8);

        let xor_tape = BitmaskPredicateTape::compile(&BitmaskPredicate::xor(
            BitmaskPredicate::var(0),
            BitmaskPredicate::var(1),
        ));
        let surv = store
            .catalog()
            .eval_zone_map_kleene_tape(&xor_tape, None, |slot, entry| match slot {
                0 => entry
                    .columns
                    .iter()
                    .find(|c| c.pointer == "/status")
                    .map_or(KleeneBool::UNKNOWN, |c| {
                        c.zone_map.kleene_dict_eq("error", entry.row_count)
                    }),
                1 => entry
                    .columns
                    .iter()
                    .find(|c| c.pointer == "/lat")
                    .map_or(KleeneBool::UNKNOWN, |c| {
                        c.zone_map.kleene_i64_gt(420, entry.row_count)
                    }),
                _ => KleeneBool::ALWAYS_FALSE,
            });
        // Stripe 4 (`error` & `lat in [400..463]`) MUST survive (`bit 4 == 1`)!
        assert_ne!(
            surv[0] & (1u64 << 4),
            0,
            "straddling stripe 4 must survive XOR!"
        );
        // Stripe 1 (`ok` & `lat in [100..163]`, both definitely false -> `false ^ false = false`) MUST be pruned!
        assert_eq!(surv[0] & (1u64 << 1), 0, "stripe 1 must be pruned!");
        // Stripe 6 (`error` & `lat in [600..663]`, both definitely true -> `true ^ true = false`) MUST be pruned!
        assert_eq!(surv[0] & (1u64 << 6), 0, "stripe 6 must be pruned!");

        // Contradictory mutex query (`status == "error" && status == "ok"`) short-circuits to 0 stripes!
        let unsat_tape = BitmaskPredicateTape::compile(&BitmaskPredicate::and(
            BitmaskPredicate::var(0),
            BitmaskPredicate::var(1),
        ));
        let c = PredicateConstraints {
            mutex_groups: &[&[0, 1]],
            implications: &[],
        };
        let mut callbacks = 0usize;
        let surv_unsat =
            store
                .catalog()
                .eval_zone_map_kleene_tape(&unsat_tape, Some(&c), |_, _| {
                    callbacks += 1;
                    KleeneBool::UNKNOWN
                });
        assert_eq!(surv_unsat, vec![0u64]);
        assert_eq!(callbacks, 0, "PROVEN UNSAT must touch 0 ZoneMaps!");

        // SelectionMask 512-row evaluation check
        let mut m0 = SelectionMask::none(600);
        let mut m1 = SelectionMask::none(600);
        for r in (0..600).step_by(2) {
            m0.set(r);
        }
        for r in (0..600).step_by(3) {
            m1.set(r);
        }
        let mut out = SelectionMask::none(0);
        out.eval_predicate_tape(&xor_tape, &[&m0, &m1], 600);
        for r in 0..600 {
            assert_eq!(out.is_set(r), (r % 2 == 0) ^ (r % 3 == 0));
        }
    }
}
