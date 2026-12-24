// SPDX-License-Identifier: AGPL-3.0-only

//! Tier 1 (Stateless / Register Tier) Laminar Projector:
//! Stage-1 `SlimBitmasks` -> depth-aware `ProjectionPlan` -> BMI2/popcnt Subtree Vaulting
//! -> L1/L2-resident `ColumnBatch` SoA (1T + parallel NDJSON & Stream).
use super::batch::{ColumnBatch, ColumnData, DEFAULT_BATCH_ROWS, DictL1Slot};
use super::plan::{ColKind, CompiledCol, PlanNode, PlanSlot, ProjectionPlan};
use crate::index_parser::ParserScratch;
use crate::ondemand::{
    LazyOndemand, LazyValue, for_each_lazy_root_in_slice, for_each_ndjson_lazy_batch,
    for_each_ndjson_lazy_batch_bytes,
};
use crate::parser::JsonParseError;
use crate::token_ondemand::{ObjectCursor, TokenValue};
use std::vec::Vec;

const PAR_MIN_BYTES: usize = 256 * 1024;

/// Runtime configuration and ablation switches for the Tier 1 Laminar Projector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectorConfig {
    pub batch_rows: usize,
    pub ablate_vault: bool,
    pub ablate_esc_gate: bool,
    pub ablate_soa: bool,
    pub unique_keys_early_exit: bool,
}

impl Default for ProjectorConfig {
    fn default() -> Self {
        Self {
            batch_rows: DEFAULT_BATCH_ROWS,
            ablate_vault: false,
            ablate_esc_gate: false,
            ablate_soa: false,
            unique_keys_early_exit: false,
        }
    }
}

impl ProjectorConfig {
    #[inline]
    pub(crate) fn effective_batch_rows(&self) -> usize {
        if self.ablate_soa {
            1
        } else {
            self.batch_rows.max(1)
        }
    }
}

/// Reusable column writer cache synchronized across rows of a [`ColumnBatch`].
pub(crate) struct BatchWriters {
    dict_l1: crate::bpath_prim::SmallBuf<DictL1Slot, 8>,
    str_buf: Vec<u8>,
}

impl BatchWriters {
    pub(crate) fn new(plan: &ProjectionPlan) -> Self {
        let mut dict_l1 = crate::bpath_prim::SmallBuf::new();
        for _ in 0..plan.len() {
            dict_l1.push(DictL1Slot::new());
        }
        Self {
            dict_l1,
            str_buf: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn invalidate(&mut self) {
        for slot in self.dict_l1.as_mut_slice() {
            slot.valid = false;
        }
    }
}

fn walk_skip_value(mut val: LazyValue<'_, '_>) -> Result<(), JsonParseError> {
    if val.is_object()? {
        val.object_entries(|_, child| {
            walk_skip_value(child)?;
            Ok(true)
        })
    } else if val.is_array()? {
        val.array_items(|_, elem| {
            walk_skip_value(elem)?;
            Ok(true)
        })
    } else {
        val.skip()
    }
}

#[inline]
fn extract_leaf(
    val: LazyValue<'_, '_>,
    kind: ColKind,
    col_idx: usize,
    row: usize,
    batch: &mut ColumnBatch,
    writers: &mut BatchWriters,
    ablate_esc_gate: bool,
) -> Result<(), JsonParseError> {
    match kind {
        ColKind::U64 => {
            if let Some(v) = val.as_u64()? {
                batch.set_u64(col_idx, row, v);
            }
        }
        ColKind::I64 => {
            if let Some(v) = val.as_i64()? {
                batch.set_i64(col_idx, row, v);
            }
        }
        ColKind::F64 => {
            if let Some(v) = val.as_f64()? {
                batch.set_f64(col_idx, row, v);
            }
        }
        ColKind::Bool => {
            if let Some(v) = val.as_bool()? {
                batch.set_bool(col_idx, row, v);
            }
        }
        ColKind::DictStr => {
            if let Some(s) = val.as_str()? {
                let c = &mut writers.dict_l1[col_idx];
                if ablate_esc_gate {
                    let _ = crate::index_parser::find_backslash_swar(s.as_bytes());
                    let owned = s.into_owned();
                    batch.set_dict_str_l1(col_idx, row, &owned, c);
                } else {
                    batch.set_dict_str_l1(col_idx, row, &s, c);
                }
            }
        }
        ColKind::RawStr => {
            if let Some(s) = val.as_str()? {
                if ablate_esc_gate {
                    let _ = crate::index_parser::find_backslash_swar(s.as_bytes());
                    let owned = s.into_owned();
                    batch.set_raw_str(col_idx, row, owned.as_bytes());
                } else {
                    batch.set_raw_str(col_idx, row, s.as_bytes());
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn handle_matched_slot(
    child: LazyValue<'_, '_>,
    slot: PlanSlot,
    plan: &ProjectionPlan,
    row: usize,
    batch: &mut ColumnBatch,
    writers: &mut BatchWriters,
    cfg: ProjectorConfig,
) -> Result<(), JsonParseError> {
    if let Some(next_node) = slot.child_node {
        return project_node(child, plan, next_node as usize, row, batch, writers, cfg);
    }
    if let Some(col_idx) = slot.col_idx {
        let kind = plan.cols()[col_idx as usize].kind;
        extract_leaf(
            child,
            kind,
            col_idx as usize,
            row,
            batch,
            writers,
            cfg.ablate_esc_gate,
        )?;
    }
    Ok(())
}

fn project_node(
    mut val: LazyValue<'_, '_>,
    plan: &ProjectionPlan,
    node_idx: usize,
    row: usize,
    batch: &mut ColumnBatch,
    writers: &mut BatchWriters,
    cfg: ProjectorConfig,
) -> Result<(), JsonParseError> {
    let node = &plan.nodes[node_idx];
    if !node.array_slots.is_empty() && val.is_array()? {
        let arr = &node.array_slots;
        let max_idx = arr[arr.len() - 1].0;
        let mut cur = 0usize;
        return val.array_items(|idx, child| {
            while cur < arr.len() && arr[cur].0 < idx {
                cur += 1;
            }
            if cur < arr.len() && arr[cur].0 == idx {
                handle_matched_slot(child, arr[cur].1, plan, row, batch, writers, cfg)?;
                cur += 1;
            }
            Ok(idx < max_idx)
        });
    }
    if !val.is_object()? {
        return val.skip();
    }
    if cfg.ablate_vault {
        return val.object_entries(|key, child| {
            if let Some(slot_idx) = node.choker.match_bytes(key.as_bytes()) {
                handle_matched_slot(child, node.slots[slot_idx], plan, row, batch, writers, cfg)?;
                return Ok(true);
            }
            walk_skip_value(child)?;
            Ok(true)
        });
    }

    let all_mask = if cfg.unique_keys_early_exit && node.slots.len() <= 64 {
        if node.slots.len() == 64 {
            u64::MAX
        } else {
            (1u64 << node.slots.len()) - 1
        }
    } else {
        0
    };
    let mut seen_mask = 0u64;

    val.object_entries_choked_inline(&node.choker, |slot_idx, _key, child| {
        let slot = node.slots[slot_idx];
        let mut continue_scan = true;
        if all_mask != 0 {
            seen_mask |= 1u64 << slot_idx;
            continue_scan = seen_mask != all_mask;
        }
        handle_matched_slot(child, slot, plan, row, batch, writers, cfg)?;
        Ok(continue_scan)
    })
}

#[inline]
fn extract_token_leaf(
    val: TokenValue<'_, '_, '_>,
    kind: ColKind,
    col_idx: usize,
    row: usize,
    batch: &mut ColumnBatch,
    writers: &mut BatchWriters,
    ablate_esc_gate: bool,
) -> Result<(), JsonParseError> {
    match kind {
        ColKind::U64 => {
            if let Some(v) = val.as_u64()? {
                batch.set_u64(col_idx, row, v);
            }
        }
        ColKind::I64 => {
            if let Some(v) = val.as_i64()? {
                batch.set_i64(col_idx, row, v);
            }
        }
        ColKind::F64 => {
            if let Some(v) = val.as_f64()? {
                batch.set_f64(col_idx, row, v);
            }
        }
        ColKind::Bool => {
            if let Some(v) = val.as_bool()? {
                batch.set_bool(col_idx, row, v);
            }
        }
        ColKind::DictStr => {
            if let Some(s) = val.as_str_in(&mut writers.str_buf)? {
                let c = &mut writers.dict_l1[col_idx];
                if ablate_esc_gate {
                    let _ = crate::index_parser::find_backslash_swar(s.as_bytes());
                    let owned = std::string::String::from(s);
                    batch.set_dict_str_l1(col_idx, row, &owned, c);
                } else {
                    batch.set_dict_str_l1(col_idx, row, s, c);
                }
            }
        }
        ColKind::RawStr => {
            if let Some(s) = val.as_str_in(&mut writers.str_buf)? {
                if ablate_esc_gate {
                    let _ = crate::index_parser::find_backslash_swar(s.as_bytes());
                    let owned = std::string::String::from(s);
                    batch.set_raw_str(col_idx, row, owned.as_bytes());
                } else {
                    batch.set_raw_str(col_idx, row, s.as_bytes());
                }
            }
        }
    }
    Ok(())
}

const PRED_UNKNOWN: u8 = 0;
const PRED_SKIP_INLINE: u8 = 1;
const PRED_SLOT_INLINE: u8 = 2;
const PRED_SLOT_LONG: u8 = 3;

#[derive(Clone, Copy)]
struct PredField {
    w0: u64,
    w1: u64,
    slot: u16,
    len: u8,
    kind: u8,
}

impl PredField {
    const UNKNOWN: Self = Self {
        w0: 0,
        w1: 0,
        slot: 0,
        len: 0,
        kind: PRED_UNKNOWN,
    };
}

#[inline(always)]
fn pack_key16(kb: &[u8]) -> (u64, u64) {
    let n = kb.len();
    let p = kb.as_ptr();
    if n == 0 {
        return (0, 0);
    }
    if n <= 8 {
        let v = if n >= 4 {
            let lo = u64::from(u32::from_le(unsafe { (p as *const u32).read_unaligned() }));
            let hi = u64::from(u32::from_le(unsafe {
                (p.add(n - 4) as *const u32).read_unaligned()
            }));
            lo | (hi << ((n - 4) * 8))
        } else {
            let b0 = u64::from(unsafe { *p });
            let b1 = u64::from(unsafe { *p.add(n >> 1) });
            let b2 = u64::from(unsafe { *p.add(n - 1) });
            b0 | (b1 << ((n >> 1) * 8)) | (b2 << ((n - 1) * 8))
        };
        return (v, 0);
    }
    let w0 = u64::from_le(unsafe { (p as *const u64).read_unaligned() });
    let hi = u64::from_le(unsafe { (p.add(n - 8) as *const u64).read_unaligned() });
    let w1 = hi >> ((16 - n) * 8);
    (w0, w1)
}

#[inline(always)]
fn run_ndjson_tokens<'a, const CHECK_UTF8: bool, const BMI2: bool, F>(
    bytes: &'a [u8],
    scratch: &mut ParserScratch,
    on_doc: F,
) -> Result<(), JsonParseError>
where
    F: FnMut(TokenValue<'_, 'a, '_>) -> Result<bool, JsonParseError>,
{
    crate::token_ondemand::run_token_ndjson::<CHECK_UTF8, BMI2, 16_384, _>(bytes, scratch, on_doc)
}

#[inline(always)]
fn run_ndjson_lazy<'a, const CHECK_UTF8: bool, F>(
    bytes: &'a [u8],
    scratch: &mut ParserScratch,
    on_doc: F,
) -> Result<(), JsonParseError>
where
    F: FnMut(LazyValue<'_, 'a>) -> Result<bool, JsonParseError>,
{
    if CHECK_UTF8 {
        for_each_ndjson_lazy_batch_bytes(bytes, scratch, on_doc)
    } else {
        // SAFETY: callers with `CHECK_UTF8 == false` pass validated `&str` bytes.
        let s = unsafe { core::str::from_utf8_unchecked(bytes) };
        for_each_ndjson_lazy_batch(s, scratch, on_doc)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn project_ndjson_1col_typed<const CHECK_UTF8: bool, const BMI2: bool, F, P>(
    bytes: &[u8],
    target_key: &str,
    col_idx: usize,
    limit: usize,
    flush_at_limit: bool,
    use_prepared: bool,
    early_exit: bool,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
    writers: &mut BatchWriters,
    on_batch: &mut F,
    mut parse_cell: P,
) -> Result<(), JsonParseError>
where
    F: FnMut(&ColumnBatch),
    P: FnMut(
        TokenValue<'_, '_, '_>,
        usize,
        &mut ColumnBatch,
        &mut BatchWriters,
    ) -> Result<bool, JsonParseError>,
{
    let mut valid_acc = 0u64;
    let res = run_ndjson_tokens::<CHECK_UTF8, BMI2, _>(bytes, scratch, |doc| {
        let row = batch.alloc_prepared_row();
        if doc.peek_byte()? != b'{' {
            doc.skip();
        } else {
            let mut obj = doc.object()?;
            let mut ok = false;
            if early_exit {
                if let Some(child) = obj.try_find_field(target_key)?
                    && parse_cell(child, row, batch, writers)?
                {
                    ok = true;
                }
            } else {
                while let Some(child) = obj.try_find_field(target_key)? {
                    if parse_cell(child, row, batch, writers)? {
                        ok = true;
                    }
                }
            }
            if ok {
                valid_acc |= 1u64 << (row & 63);
            }
        }
        if (row & 63) == 63 {
            batch.validity[col_idx][row >> 6] = valid_acc;
            valid_acc = 0;
        }
        if flush_at_limit && batch.len() >= limit {
            if (limit & 63) != 0 && valid_acc != 0 {
                batch.validity[col_idx][limit >> 6] = valid_acc;
            }
            valid_acc = 0;
            flush_if_full(batch, writers, limit, use_prepared, on_batch);
        }
        Ok(true)
    });
    if (batch.len() & 63) != 0 && valid_acc != 0 {
        let wi = batch.len() >> 6;
        batch.validity[col_idx][wi] = valid_acc;
    }
    res
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn extract_kcol_fallback(
    mut obj: ObjectCursor<'_, '_, '_>,
    root_node: &PlanNode,
    cols: &[CompiledCol],
    k: usize,
    row: usize,
    batch: &mut ColumnBatch,
    writers: &mut BatchWriters,
    kbuf: &mut Vec<u8>,
) -> Result<([u8; 4], usize), JsonParseError> {
    let all_mask = (1u64 << k) - 1;
    let mut seen_mask = 0u64;
    let mut seen_order = [0u8; 4];
    let mut found = 0usize;
    while let Some((fk, child)) = obj.next_field_in(kbuf)? {
        if let Some(slot_idx) = root_node.choker.match_bytes(fk.as_bytes()) {
            let col_idx = root_node.slots[slot_idx].col_idx.unwrap() as usize;
            extract_token_leaf(
                child,
                cols[col_idx].kind,
                col_idx,
                row,
                batch,
                writers,
                false,
            )?;
            let bit = 1u64 << slot_idx;
            if (seen_mask & bit) == 0 {
                if found < 4 {
                    seen_order[found] = slot_idx as u8;
                    found += 1;
                }
                seen_mask |= bit;
                if seen_mask == all_mask {
                    break;
                }
            }
        } else {
            child.skip();
        }
    }
    Ok((seen_order, found))
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn project_ndjson_kcol_ordered<const CHECK_UTF8: bool, const BMI2: bool, F: FnMut(&ColumnBatch)>(
    bytes: &[u8],
    root_node: &PlanNode,
    cols: &[CompiledCol],
    limit: usize,
    flush_at_limit: bool,
    use_prepared: bool,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
    writers: &mut BatchWriters,
    on_batch: &mut F,
) -> Result<(), JsonParseError> {
    let k = cols.len();
    let mut order = [0u8, 1, 2, 3];
    let mut order_locked = false;
    let mut kbuf = Vec::new();
    run_ndjson_tokens::<CHECK_UTF8, BMI2, _>(bytes, scratch, |doc| {
        let row = batch.alloc_prepared_row();
        if doc.peek_byte()? != b'{' {
            doc.skip();
        } else if !order_locked {
            let obj = doc.object()?;
            let (seen_order, found) =
                extract_kcol_fallback(obj, root_node, cols, k, row, batch, writers, &mut kbuf)?;
            if found == k {
                order = seen_order;
                order_locked = true;
            }
        } else {
            let doc_tp = doc.tok_ptr();
            let cur = doc.into_cur();
            let mut obj = TokenValue::from_cur(cur).object()?;
            let mut all_hit = true;
            for &slot_u8 in &order[..k] {
                let slot_idx = slot_u8 as usize;
                let col_idx = root_node.slots[slot_idx].col_idx.unwrap() as usize;
                let Some(child) = obj.try_find_field(&root_node.keys[slot_idx])? else {
                    all_hit = false;
                    break;
                };
                extract_token_leaf(
                    child,
                    cols[col_idx].kind,
                    col_idx,
                    row,
                    batch,
                    writers,
                    false,
                )?;
            }
            if !all_hit {
                obj.abandon();
                batch.clear_row_validity(row);
                unsafe { cur.set_tok_ptr(doc_tp) };
                let obj2 = TokenValue::from_cur(cur).object()?;
                let (seen_order, found) = extract_kcol_fallback(
                    obj2, root_node, cols, k, row, batch, writers, &mut kbuf,
                )?;
                if found == k && seen_order != order {
                    order = seen_order;
                }
            }
        }
        if flush_at_limit {
            flush_if_full(batch, writers, limit, use_prepared, on_batch);
        }
        Ok(true)
    })
}

fn project_ndjson_core<const CHECK_UTF8: bool, F: FnMut(&ColumnBatch)>(
    bytes: &[u8],
    plan: &ProjectionPlan,
    cfg: ProjectorConfig,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
    flush_at_limit: bool,
    on_batch: F,
) -> Result<(), JsonParseError> {
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if crate::detect::avx2() && crate::detect::bmi2_popcnt() {
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn run_avx2<const C: bool, F: FnMut(&ColumnBatch)>(
            bytes: &[u8],
            plan: &ProjectionPlan,
            cfg: ProjectorConfig,
            scratch: &mut ParserScratch,
            batch: &mut ColumnBatch,
            flush_at_limit: bool,
            on_batch: F,
        ) -> Result<(), JsonParseError> {
            project_ndjson_impl::<C, true, F>(
                bytes,
                plan,
                cfg,
                scratch,
                batch,
                flush_at_limit,
                on_batch,
            )
        }
        return unsafe {
            run_avx2::<CHECK_UTF8, F>(bytes, plan, cfg, scratch, batch, flush_at_limit, on_batch)
        };
    }
    project_ndjson_impl::<CHECK_UTF8, false, F>(
        bytes,
        plan,
        cfg,
        scratch,
        batch,
        flush_at_limit,
        on_batch,
    )
}

#[inline(always)]
fn project_ndjson_impl<const CHECK_UTF8: bool, const BMI2: bool, F: FnMut(&ColumnBatch)>(
    bytes: &[u8],
    plan: &ProjectionPlan,
    cfg: ProjectorConfig,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
    flush_at_limit: bool,
    mut on_batch: F,
) -> Result<(), JsonParseError> {
    if bytes.is_empty() || plan.is_empty() {
        return Ok(());
    }
    let limit = if flush_at_limit {
        cfg.effective_batch_rows()
    } else {
        cfg.effective_batch_rows().max(batch.len() + 1)
    };
    let use_prepared = !cfg.ablate_soa && limit <= 65_536;
    if use_prepared {
        batch.reset_for_reuse(limit);
    } else {
        batch.clear();
    }
    let mut writers = BatchWriters::new(plan);

    if plan.is_flat() && !cfg.ablate_vault {
        let root_node = &plan.nodes[0];
        let cols = plan.cols();
        if cols.len() == 1
            && root_node.keys.len() == 1
            && root_node.slots.len() == 1
            && !cfg.ablate_esc_gate
            && let Some(col_idx) = root_node.slots[0].col_idx.map(|c| c as usize)
        {
            let target_key = root_node.keys[0].as_str();
            let early_exit = cfg.unique_keys_early_exit;
            match cols[col_idx].kind {
                ColKind::U64 => project_ndjson_1col_typed::<CHECK_UTF8, BMI2, _, _>(
                    bytes,
                    target_key,
                    col_idx,
                    limit,
                    flush_at_limit,
                    use_prepared,
                    early_exit,
                    scratch,
                    batch,
                    &mut writers,
                    &mut on_batch,
                    |child, row, b, _| match child.as_u64()? {
                        Some(v) => {
                            if let ColumnData::U64(vs) = &mut b.cols[col_idx] {
                                vs[row] = v;
                            }
                            Ok(true)
                        }
                        None => Ok(false),
                    },
                )?,
                ColKind::I64 => project_ndjson_1col_typed::<CHECK_UTF8, BMI2, _, _>(
                    bytes,
                    target_key,
                    col_idx,
                    limit,
                    flush_at_limit,
                    use_prepared,
                    early_exit,
                    scratch,
                    batch,
                    &mut writers,
                    &mut on_batch,
                    |child, row, b, _| match child.as_i64()? {
                        Some(v) => {
                            if let ColumnData::I64(vs) = &mut b.cols[col_idx] {
                                vs[row] = v;
                            }
                            Ok(true)
                        }
                        None => Ok(false),
                    },
                )?,
                ColKind::F64 => project_ndjson_1col_typed::<CHECK_UTF8, BMI2, _, _>(
                    bytes,
                    target_key,
                    col_idx,
                    limit,
                    flush_at_limit,
                    use_prepared,
                    early_exit,
                    scratch,
                    batch,
                    &mut writers,
                    &mut on_batch,
                    |child, row, b, _| match child.as_f64()? {
                        Some(v) => {
                            if let ColumnData::F64(vs) = &mut b.cols[col_idx] {
                                vs[row] = v;
                            }
                            Ok(true)
                        }
                        None => Ok(false),
                    },
                )?,
                ColKind::Bool => project_ndjson_1col_typed::<CHECK_UTF8, BMI2, _, _>(
                    bytes,
                    target_key,
                    col_idx,
                    limit,
                    flush_at_limit,
                    use_prepared,
                    early_exit,
                    scratch,
                    batch,
                    &mut writers,
                    &mut on_batch,
                    |child, row, b, _| match child.as_bool()? {
                        Some(v) => {
                            b.set_bool_unmarked(col_idx, row, v);
                            Ok(true)
                        }
                        None => Ok(false),
                    },
                )?,
                ColKind::DictStr => project_ndjson_1col_typed::<CHECK_UTF8, BMI2, _, _>(
                    bytes,
                    target_key,
                    col_idx,
                    limit,
                    flush_at_limit,
                    use_prepared,
                    early_exit,
                    scratch,
                    batch,
                    &mut writers,
                    &mut on_batch,
                    |child, row, b, w| match child.as_str_in(&mut w.str_buf)? {
                        Some(s) => Ok(b.set_dict_str_l1_unmarked(
                            col_idx,
                            row,
                            s,
                            &mut w.dict_l1[col_idx],
                        )),
                        None => Ok(false),
                    },
                )?,
                ColKind::RawStr => project_ndjson_1col_typed::<CHECK_UTF8, BMI2, _, _>(
                    bytes,
                    target_key,
                    col_idx,
                    limit,
                    flush_at_limit,
                    use_prepared,
                    early_exit,
                    scratch,
                    batch,
                    &mut writers,
                    &mut on_batch,
                    |child, row, b, w| match child.as_str_in(&mut w.str_buf)? {
                        Some(s) => Ok(b.set_raw_str_unmarked(col_idx, row, s.as_bytes())),
                        None => Ok(false),
                    },
                )?,
            }
        } else if (2..=4).contains(&cols.len())
            && root_node.slots.len() == cols.len()
            && cfg.unique_keys_early_exit
            && !cfg.ablate_esc_gate
            && root_node.slots.iter().all(|s| s.col_idx.is_some())
        {
            project_ndjson_kcol_ordered::<CHECK_UTF8, BMI2, _>(
                bytes,
                root_node,
                cols,
                limit,
                flush_at_limit,
                use_prepared,
                scratch,
                batch,
                &mut writers,
                &mut on_batch,
            )?;
        } else {
            let all_mask = if cfg.unique_keys_early_exit && root_node.slots.len() <= 64 {
                if root_node.slots.len() == 64 {
                    u64::MAX
                } else {
                    (1u64 << root_node.slots.len()) - 1
                }
            } else {
                0
            };
            const MAX_PRED: usize = 16;
            let mut pred = [PredField::UNKNOWN; MAX_PRED];
            let mut kbuf = Vec::new();

            run_ndjson_tokens::<CHECK_UTF8, BMI2, _>(bytes, scratch, |doc| {
                let row = batch.alloc_prepared_row();
                if doc.peek_byte()? != b'{' {
                    doc.skip();
                } else {
                    let mut seen_mask = 0u64;
                    let mut field_pos = 0usize;
                    let mut obj = doc.object()?;
                    while let Some((k, child)) = obj.next_field_in(&mut kbuf)? {
                        let kb = k.as_bytes();
                        let mut slot_opt = None;
                        let mut predicted_skip = false;
                        if field_pos < MAX_PRED {
                            let pf = pred[field_pos];
                            if pf.kind == PRED_SLOT_INLINE {
                                if kb.len() == usize::from(pf.len)
                                    && pack_key16(kb) == (pf.w0, pf.w1)
                                {
                                    slot_opt = Some(pf.slot as usize);
                                }
                            } else if pf.kind == PRED_SKIP_INLINE {
                                if kb.len() == usize::from(pf.len)
                                    && pack_key16(kb) == (pf.w0, pf.w1)
                                {
                                    predicted_skip = true;
                                }
                            } else if pf.kind == PRED_SLOT_LONG
                                && unsafe {
                                    root_node.keys.get_unchecked(pf.slot as usize).as_bytes()
                                } == kb
                            {
                                slot_opt = Some(pf.slot as usize);
                            }
                        }
                        if !predicted_skip && slot_opt.is_none() {
                            slot_opt = root_node.choker.match_bytes(kb);
                            if field_pos < MAX_PRED {
                                pred[field_pos] = match slot_opt {
                                    Some(s) if kb.len() <= 16 => {
                                        let (w0, w1) = pack_key16(kb);
                                        PredField {
                                            w0,
                                            w1,
                                            slot: s as u16,
                                            len: kb.len() as u8,
                                            kind: PRED_SLOT_INLINE,
                                        }
                                    }
                                    Some(s) => PredField {
                                        w0: 0,
                                        w1: 0,
                                        slot: s as u16,
                                        len: 0,
                                        kind: PRED_SLOT_LONG,
                                    },
                                    None if kb.len() <= 16 => {
                                        let (w0, w1) = pack_key16(kb);
                                        PredField {
                                            w0,
                                            w1,
                                            slot: 0,
                                            len: kb.len() as u8,
                                            kind: PRED_SKIP_INLINE,
                                        }
                                    }
                                    None => PredField::UNKNOWN,
                                };
                            }
                        }
                        field_pos += 1;
                        if let Some(slot_idx) = slot_opt {
                            let col_idx = root_node.slots[slot_idx].col_idx.unwrap() as usize;
                            extract_token_leaf(
                                child,
                                cols[col_idx].kind,
                                col_idx,
                                row,
                                batch,
                                &mut writers,
                                cfg.ablate_esc_gate,
                            )?;
                            if all_mask != 0 {
                                seen_mask |= 1u64 << slot_idx;
                                if seen_mask == all_mask {
                                    break;
                                }
                            }
                        } else {
                            child.skip();
                        }
                    }
                }
                if flush_at_limit {
                    flush_if_full(batch, &mut writers, limit, use_prepared, &mut on_batch);
                }
                Ok(true)
            })?;
        }
    } else {
        run_ndjson_lazy::<CHECK_UTF8, _>(bytes, scratch, |doc| {
            let row = batch.alloc_prepared_row();
            project_node(doc, plan, 0, row, batch, &mut writers, cfg)?;
            if flush_at_limit {
                flush_if_full(batch, &mut writers, limit, use_prepared, &mut on_batch);
            }
            Ok(true)
        })?;
    }
    if flush_at_limit {
        if !batch.is_empty() {
            on_batch(batch);
        }
        batch.reset_for_reuse(1);
    }
    Ok(())
}

/// Stream NDJSON lines from `input` into a single prepared `batch` without clearing at EOF.
pub(crate) fn project_ndjson_single_batch(
    input: &str,
    plan: &ProjectionPlan,
    cfg: ProjectorConfig,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
) -> Result<(), JsonParseError> {
    project_ndjson_core::<false, _>(input.as_bytes(), plan, cfg, scratch, batch, false, |_| {})
}

/// Stream raw UTF-8 NDJSON `bytes` into a single prepared `batch` with fused Stage-1 SIMD UTF-8 validation.
pub(crate) fn project_ndjson_single_batch_bytes(
    bytes: &[u8],
    plan: &ProjectionPlan,
    cfg: ProjectorConfig,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
) -> Result<(), JsonParseError> {
    project_ndjson_core::<true, _>(bytes, plan, cfg, scratch, batch, false, |_| {})
}

/// Stream NDJSON lines through Stage-1 `SlimBitmasks` into reusable [`ColumnBatch`]es.
pub fn project_ndjson<F: FnMut(&ColumnBatch)>(
    input: &str,
    plan: &ProjectionPlan,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
    on_batch: F,
) -> Result<(), JsonParseError> {
    project_ndjson_with_config(
        input,
        plan,
        ProjectorConfig::default(),
        scratch,
        batch,
        on_batch,
    )
}

/// Stream raw UTF-8 NDJSON `bytes` into reusable [`ColumnBatch`]es with fused Stage-1 SIMD UTF-8 validation.
pub fn project_ndjson_bytes<F: FnMut(&ColumnBatch)>(
    bytes: &[u8],
    plan: &ProjectionPlan,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
    on_batch: F,
) -> Result<(), JsonParseError> {
    project_ndjson_with_config_bytes(
        bytes,
        plan,
        ProjectorConfig::default(),
        scratch,
        batch,
        on_batch,
    )
}

#[inline(always)]
fn flush_if_full<F: FnMut(&ColumnBatch)>(
    batch: &mut ColumnBatch,
    writers: &mut BatchWriters,
    limit: usize,
    use_prepared: bool,
    on_batch: &mut F,
) {
    if batch.len() >= limit {
        on_batch(batch);
        if use_prepared {
            batch.reset_for_reuse(limit);
        } else {
            batch.clear();
        }
        writers.invalidate();
    }
}

/// Stream NDJSON lines with explicit [`ProjectorConfig`] (including ablation toggles).
pub fn project_ndjson_with_config<F: FnMut(&ColumnBatch)>(
    input: &str,
    plan: &ProjectionPlan,
    cfg: ProjectorConfig,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
    on_batch: F,
) -> Result<(), JsonParseError> {
    project_ndjson_core::<false, _>(input.as_bytes(), plan, cfg, scratch, batch, true, on_batch)
}

/// Stream raw UTF-8 NDJSON `bytes` with explicit [`ProjectorConfig`] and fused Stage-1 SIMD UTF-8 validation.
pub fn project_ndjson_with_config_bytes<F: FnMut(&ColumnBatch)>(
    bytes: &[u8],
    plan: &ProjectionPlan,
    cfg: ProjectorConfig,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
    on_batch: F,
) -> Result<(), JsonParseError> {
    project_ndjson_core::<true, _>(bytes, plan, cfg, scratch, batch, true, on_batch)
}

pub(crate) fn project_ndjson_par_core<
    const CHECK_UTF8: bool,
    T: Send,
    F: Fn(&ColumnBatch) -> T + Sync,
>(
    bytes: &[u8],
    plan: &ProjectionPlan,
    cfg: &ProjectorConfig,
    on_batch: F,
) -> Result<Vec<T>, JsonParseError> {
    if bytes.is_empty() || plan.is_empty() {
        return Ok(Vec::new());
    }
    let threads = crate::pool::effective_threads();
    if bytes.len() < PAR_MIN_BYTES || threads <= 1 {
        let mut results = Vec::new();
        crate::pool::with_tls_scratch(|sc| {
            crate::pool::with_tls_batch(plan, cfg.effective_batch_rows(), |batch| {
                project_ndjson_core::<CHECK_UTF8, _>(bytes, plan, *cfg, sc, batch, true, |b| {
                    results.push(on_batch(b))
                })
            })
        })?;
        return Ok(results);
    }
    let step = (bytes.len() / (threads * 2).max(2)).max(65_536);
    let mut chunks = Vec::new();
    let mut off = 0usize;
    while off < bytes.len() {
        let approx = (off + step).min(bytes.len());
        let end = if approx < bytes.len() {
            crate::byte_scan::memchr_newline(&bytes[approx..])
                .map_or(bytes.len(), |nl| approx + nl + 1)
        } else {
            bytes.len()
        };
        chunks.push(&bytes[off..end]);
        off = end;
    }
    let mapped = crate::pool::global_pool().par_map_indexed(chunks.len(), 2, &|idx,
                                                                               st: &mut Option<
        (ParserScratch, ColumnBatch),
    >|
     -> Result<
        Vec<T>,
        JsonParseError,
    > {
        let cap = cfg.effective_batch_rows();
        let (sc, batch) = st.get_or_insert_with(|| {
            (
                ParserScratch::for_tokens(16 * 1024),
                ColumnBatch::with_capacity(plan, cap),
            )
        });
        batch.reconfigure(plan, cap);
        let mut local = Vec::new();
        project_ndjson_core::<CHECK_UTF8, _>(chunks[idx], plan, *cfg, sc, batch, true, |b| {
            local.push(on_batch(b))
        })?;
        Ok(local)
    });
    let mut out = Vec::new();
    for r in mapped {
        out.extend(r?);
    }
    Ok(out)
}

/// Parallel NDJSON projection over newline-aligned chunks (`>= 256 KiB`), preserving exact chunk order.
pub fn project_ndjson_par<T: Send, F: Fn(&ColumnBatch) -> T + Sync>(
    input: &str,
    plan: &ProjectionPlan,
    cfg: &ProjectorConfig,
    on_batch: F,
) -> Result<Vec<T>, JsonParseError> {
    project_ndjson_par_core::<false, T, F>(input.as_bytes(), plan, cfg, on_batch)
}

/// Parallel raw UTF-8 NDJSON projection over newline-aligned chunks (`>= 256 KiB`) with fused
/// single-pass Stage-1 SIMD UTF-8 validation.
pub fn project_ndjson_par_bytes<T: Send, F: Fn(&ColumnBatch) -> T + Sync>(
    bytes: &[u8],
    plan: &ProjectionPlan,
    cfg: &ProjectorConfig,
    on_batch: F,
) -> Result<Vec<T>, JsonParseError> {
    project_ndjson_par_core::<true, T, F>(bytes, plan, cfg, on_batch)
}

#[inline(always)]
fn project_stream_core<F: FnMut(&ColumnBatch)>(
    input: &str,
    plan: &ProjectionPlan,
    cfg: ProjectorConfig,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
    #[allow(unused_mut)] mut on_batch: F,
) -> Result<(), JsonParseError> {
    if input.trim().is_empty() || plan.is_empty() {
        return Ok(());
    }
    let limit = cfg.effective_batch_rows();
    let use_prepared = !cfg.ablate_soa && limit <= 65_536;
    if use_prepared {
        batch.reset_for_reuse(limit);
    } else {
        batch.clear();
    }
    let mut writers = BatchWriters::new(plan);
    for_each_lazy_root_in_slice(input, scratch, |mut root| {
        if root.is_array()? {
            root.array_items(|_, elem| {
                let row = batch.alloc_prepared_row();
                project_node(elem, plan, 0, row, batch, &mut writers, cfg)?;
                flush_if_full(batch, &mut writers, limit, use_prepared, &mut on_batch);
                Ok(true)
            })?;
        } else {
            let row = batch.alloc_prepared_row();
            project_node(root, plan, 0, row, batch, &mut writers, cfg)?;
            flush_if_full(batch, &mut writers, limit, use_prepared, &mut on_batch);
        }
        Ok(true)
    })?;
    if !batch.is_empty() {
        on_batch(batch);
    }
    batch.reset_for_reuse(1);
    Ok(())
}

/// Project a whitespace-delimited JSON stream (including pretty-printed multi-line objects)
/// or a top-level JSON array of objects into [`ColumnBatch`]es.
pub fn project_stream<F: FnMut(&ColumnBatch)>(
    input: &str,
    plan: &ProjectionPlan,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
    on_batch: F,
) -> Result<(), JsonParseError> {
    project_stream_with_config(
        input,
        plan,
        ProjectorConfig::default(),
        scratch,
        batch,
        on_batch,
    )
}

/// Pretty-print / array-stream projector with explicit [`ProjectorConfig`].
pub fn project_stream_with_config<F: FnMut(&ColumnBatch)>(
    input: &str,
    plan: &ProjectionPlan,
    cfg: ProjectorConfig,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
    #[allow(unused_mut)] mut on_batch: F,
) -> Result<(), JsonParseError> {
    #[cfg(target_arch = "x86_64")]
    if crate::detect::bmi2_popcnt() {
        #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn fast_bmi2<F: FnMut(&ColumnBatch)>(
            input: &str,
            plan: &ProjectionPlan,
            cfg: ProjectorConfig,
            scratch: &mut ParserScratch,
            batch: &mut ColumnBatch,
            on_batch: &mut F,
        ) -> Result<(), JsonParseError> {
            project_stream_core(input, plan, cfg, scratch, batch, on_batch)
        }
        return unsafe { fast_bmi2(input, plan, cfg, scratch, batch, &mut on_batch) };
    }
    project_stream_core(input, plan, cfg, scratch, batch, on_batch)
}

/// Project a multi-document or root-array stream in parallel when `input >= 256 KiB` and
/// newline-delimited top-level objects are detected (falling back to single-threaded streaming
/// for root arrays or pretty-printed multi-line streams).
pub fn project_stream_par<T: Send, F: Fn(&ColumnBatch) -> T + Sync>(
    input: &str,
    plan: &ProjectionPlan,
    cfg: &ProjectorConfig,
    on_batch: F,
) -> Result<Vec<T>, JsonParseError> {
    if input.trim().is_empty() || plan.is_empty() {
        return Ok(Vec::new());
    }
    let trimmed = input.trim_start();
    // Safe parallel NDJSON fast path: root is not `[` and newline-cut boundaries land on clean
    // top-level `{` objects (so each chunk is independently parseable in parallel via WorkerPool).
    if trimmed.as_bytes().first() == Some(&b'{')
        && let Some(chunks) = crate::index_parser::par_ndjson_chunks(input, 131_072)
    {
        let clean_ndjson = chunks.iter().all(|c| {
            let t = c.trim();
            t.is_empty()
                || (t.as_bytes().first() == Some(&b'{') && t.as_bytes().last() == Some(&b'}'))
        });
        if clean_ndjson {
            let batch_rows = cfg.effective_batch_rows();
            let parts =
                crate::pool::global_pool().par_map_indexed(chunks.len(), 2, &|idx,
                                                                              tls: &mut Option<
                    (ParserScratch, ColumnBatch),
                >| {
                    let (sc, batch) = tls.get_or_insert_with(|| {
                        (
                            ParserScratch::for_slim(16 * 1024),
                            ColumnBatch::with_capacity(plan, batch_rows),
                        )
                    });
                    let mut local = Vec::new();
                    project_stream_with_config(chunks[idx], plan, *cfg, sc, batch, |b| {
                        local.push(on_batch(b));
                    })?;
                    Ok::<Vec<T>, JsonParseError>(local)
                });
            let mut results = Vec::new();
            for p in parts {
                results.extend(p?);
            }
            return Ok(results);
        }
    }
    let mut results = Vec::new();
    crate::pool::with_tls_scratch(|sc| {
        crate::pool::with_tls_batch(plan, cfg.effective_batch_rows(), |batch| {
            project_stream_with_config(input, plan, *cfg, sc, batch, |b| results.push(on_batch(b)))
        })
    })?;
    Ok(results)
}

#[inline(always)]
fn project_document_core(
    input: &str,
    plan: &ProjectionPlan,
    cfg: ProjectorConfig,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
) -> Result<(), JsonParseError> {
    batch.clear();
    if input.trim().is_empty() || plan.is_empty() {
        return Ok(());
    }
    let mut od = LazyOndemand::from_scratch(input, scratch)?;
    let root = od.root()?;
    let row = batch.push_empty_row();
    let mut writers = BatchWriters::new(plan);
    let res = project_node(root, plan, 0, row, batch, &mut writers, cfg);
    od.into_scratch(scratch);
    res
}

/// Project a single (possibly giant) JSON object document into 1 row of `batch`,
/// skipping unprojected subtrees via Stage-1 `popcnt`/BMI2 Subtree Vaulting.
pub fn project_document(
    input: &str,
    plan: &ProjectionPlan,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
) -> Result<(), JsonParseError> {
    project_document_with_config(input, plan, ProjectorConfig::default(), scratch, batch)
}

/// Single-document projector with explicit [`ProjectorConfig`].
pub fn project_document_with_config(
    input: &str,
    plan: &ProjectionPlan,
    cfg: ProjectorConfig,
    scratch: &mut ParserScratch,
    batch: &mut ColumnBatch,
) -> Result<(), JsonParseError> {
    #[cfg(target_arch = "x86_64")]
    if crate::detect::bmi2_popcnt() {
        #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
        unsafe fn fast_bmi2(
            input: &str,
            plan: &ProjectionPlan,
            cfg: ProjectorConfig,
            scratch: &mut ParserScratch,
            batch: &mut ColumnBatch,
        ) -> Result<(), JsonParseError> {
            project_document_core(input, plan, cfg, scratch, batch)
        }
        return unsafe { fast_bmi2(input, plan, cfg, scratch, batch) };
    }
    project_document_core(input, plan, cfg, scratch, batch)
}
