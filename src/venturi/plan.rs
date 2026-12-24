// SPDX-License-Identifier: AGPL-3.0-only

//! Projection plan compiler: compiles RFC 6901 JSON Pointers (including numeric array indices)
//! into a depth-indexed prefix tree of [`KeyChoker`] matchers and array index slots.
use crate::ondemand::KeyChoker;
use std::fmt;
use std::ops::Deref;
use std::string::String;
use std::sync::Arc;
use std::vec::Vec;

pub const MAX_PLAN_COLUMNS: usize = 256;
pub const MAX_PLAN_DEPTH: usize = 32;

/// Physical column encoding for a projected JSON path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColKind {
    U64,
    I64,
    F64,
    Bool,
    DictStr,
    RawStr,
}

/// Specification of a single projected JSON Pointer column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColSpec<'a> {
    pub pointer: &'a str,
    pub kind: ColKind,
}

/// Errors returned by [`ProjectionPlan::compile`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    EmptyPlan,
    InvalidPointer,
    DuplicatePointer,
    TooManyColumns,
    DepthExceeded,
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPlan => f.write_str("projection plan cannot be empty"),
            Self::InvalidPointer => f.write_str("invalid RFC 6901 JSON pointer"),
            Self::DuplicatePointer => f.write_str("duplicate JSON pointer in projection plan"),
            Self::TooManyColumns => f.write_str("projection plan exceeds maximum column count"),
            Self::DepthExceeded => f.write_str("JSON pointer exceeds maximum projection depth"),
        }
    }
}

impl std::error::Error for PlanError {}

/// Reference-counted shareable handle to a compiled [`ProjectionPlan`].
#[derive(Clone, Debug)]
pub struct PlanHandle(Arc<ProjectionPlan>);

impl PlanHandle {
    /// Compile a slice of column specifications into a shared [`PlanHandle`].
    pub fn compile(specs: &[ColSpec<'_>]) -> Result<Self, PlanError> {
        Ok(Self(Arc::new(ProjectionPlan::compile(specs)?)))
    }
}

impl Deref for PlanHandle {
    type Target = ProjectionPlan;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<ProjectionPlan> for PlanHandle {
    #[inline]
    fn as_ref(&self) -> &ProjectionPlan {
        &self.0
    }
}

impl From<ProjectionPlan> for PlanHandle {
    #[inline]
    fn from(plan: ProjectionPlan) -> Self {
        Self(Arc::new(plan))
    }
}

/// Compiled column metadata stored in a [`ProjectionPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledCol {
    pub pointer: String,
    pub kind: ColKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlanSlot {
    pub(crate) col_idx: Option<u16>,
    pub(crate) child_node: Option<u16>,
}

#[derive(Clone, Debug)]
pub(crate) struct PlanNode {
    pub(crate) keys: Vec<String>,
    pub(crate) choker: KeyChoker,
    pub(crate) slots: Vec<PlanSlot>,
    pub(crate) array_slots: Vec<(usize, PlanSlot)>,
}

#[inline]
fn parse_array_index(seg: &str) -> Option<usize> {
    let b = seg.as_bytes();
    if b == b"0" {
        return Some(0);
    }
    if b.is_empty() || !matches!(b[0], b'1'..=b'9') || !b.iter().all(u8::is_ascii_digit) {
        return None;
    }
    seg.parse::<usize>().ok().filter(|&v| v <= 16_777_216)
}

struct DraftNode {
    keys: Vec<String>,
    slots: Vec<PlanSlot>,
}

impl DraftNode {
    fn new() -> Self {
        Self {
            keys: Vec::new(),
            slots: Vec::new(),
        }
    }
}

fn decode_pointer(pointer: &str) -> Result<Vec<String>, PlanError> {
    let Some(rest) = pointer.strip_prefix('/') else {
        return Err(PlanError::InvalidPointer);
    };
    let mut segs = Vec::new();
    for raw in rest.split('/') {
        let mut decoded = String::new();
        crate::index_parser::decode_rfc6901_segment_into(raw, &mut decoded)
            .map_err(|_| PlanError::InvalidPointer)?;
        segs.push(decoded);
    }
    if segs.len() > MAX_PLAN_DEPTH {
        return Err(PlanError::DepthExceeded);
    }
    Ok(segs)
}

/// Append `/` plus the RFC 6901 escaped segment onto `out` without extra allocation on clean keys.
#[inline]
pub(crate) fn push_escaped_pointer_segment(out: &mut String, seg: &str) {
    out.push('/');
    crate::index_parser::encode_rfc6901_segment_into(seg, out);
}

/// Depth-indexed static projection automaton compiled from RFC 6901 JSON Pointers.
#[derive(Clone, Debug)]
pub struct ProjectionPlan {
    pub(crate) nodes: Vec<PlanNode>,
    cols: Vec<CompiledCol>,
    pub filter_cols_mask: u64,
    pub payload_cols_mask: u64,
}

impl ProjectionPlan {
    /// Compile a slice of column specifications into a reusable [`ProjectionPlan`].
    pub fn compile(specs: &[ColSpec<'_>]) -> Result<Self, PlanError> {
        if specs.is_empty() {
            return Err(PlanError::EmptyPlan);
        }
        if specs.len() > MAX_PLAN_COLUMNS {
            return Err(PlanError::TooManyColumns);
        }
        let mut drafts = std::vec![DraftNode::new()];
        let mut cols = Vec::with_capacity(specs.len());

        for (idx, spec) in specs.iter().enumerate() {
            if cols.iter().any(|c: &CompiledCol| c.pointer == spec.pointer) {
                return Err(PlanError::DuplicatePointer);
            }
            let segs = decode_pointer(spec.pointer)?;
            let mut node_idx = 0usize;
            for (depth_idx, seg) in segs.iter().enumerate() {
                let is_leaf = depth_idx + 1 == segs.len();
                let pos = drafts[node_idx].keys.iter().position(|k| k == seg);
                let slot_idx = match pos {
                    Some(p) => p,
                    None => {
                        let p = drafts[node_idx].keys.len();
                        drafts[node_idx].keys.push(seg.clone());
                        drafts[node_idx].slots.push(PlanSlot {
                            col_idx: None,
                            child_node: None,
                        });
                        p
                    }
                };
                if is_leaf {
                    if drafts[node_idx].slots[slot_idx].col_idx.is_some() {
                        return Err(PlanError::DuplicatePointer);
                    }
                    drafts[node_idx].slots[slot_idx].col_idx = Some(idx as u16);
                } else {
                    let next = match drafts[node_idx].slots[slot_idx].child_node {
                        Some(c) => c as usize,
                        None => {
                            let new_id = drafts.len();
                            drafts.push(DraftNode::new());
                            drafts[node_idx].slots[slot_idx].child_node = Some(new_id as u16);
                            new_id
                        }
                    };
                    node_idx = next;
                }
            }
            cols.push(CompiledCol {
                pointer: String::from(spec.pointer),
                kind: spec.kind,
            });
        }

        let nodes = drafts
            .into_iter()
            .map(|d| {
                let refs: Vec<&str> = d.keys.iter().map(String::as_str).collect();
                let mut array_slots: Vec<(usize, PlanSlot)> = d
                    .keys
                    .iter()
                    .enumerate()
                    .filter_map(|(i, k)| parse_array_index(k).map(|idx| (idx, d.slots[i])))
                    .collect();
                array_slots.sort_unstable_by_key(|&(idx, _)| idx);
                PlanNode {
                    choker: KeyChoker::new(&refs),
                    keys: d.keys,
                    slots: d.slots,
                    array_slots,
                }
            })
            .collect();

        let all_mask = if cols.len() >= 64 {
            u64::MAX
        } else {
            (1u64 << cols.len()) - 1
        };
        Ok(Self {
            nodes,
            cols,
            filter_cols_mask: all_mask,
            payload_cols_mask: all_mask,
        })
    }

    /// Annotate which column indices participate in filter vs payload roles.
    #[inline]
    pub fn with_masks(mut self, filter_cols_mask: u64, payload_cols_mask: u64) -> Self {
        self.filter_cols_mask = filter_cols_mask;
        self.payload_cols_mask = payload_cols_mask;
        self
    }

    /// Wrap this plan in a shareable [`PlanHandle`].
    #[inline]
    pub fn into_handle(self) -> PlanHandle {
        PlanHandle(Arc::new(self))
    }

    /// Compiled column descriptors in plan order.
    #[inline]
    pub fn cols(&self) -> &[CompiledCol] {
        &self.cols
    }

    /// Number of projected columns.
    #[inline]
    pub fn len(&self) -> usize {
        self.cols.len()
    }

    /// Returns `true` when the plan contains zero columns.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cols.is_empty()
    }

    /// Return the column index matching `pointer`, if present in this plan.
    #[inline]
    pub fn col_index(&self, pointer: &str) -> Option<usize> {
        self.cols.iter().position(|c| c.pointer == pointer)
    }

    /// Returns `true` when every projected path is a single top-level key (`depth == 1`).
    #[inline]
    pub(crate) fn is_flat(&self) -> bool {
        self.nodes.len() == 1
            && self.nodes[0].array_slots.is_empty()
            && self.nodes[0]
                .slots
                .iter()
                .all(|s| s.child_node.is_none() && s.col_idx.is_some())
    }
}
