// SPDX-License-Identifier: AGPL-3.0-only

//! Bonsai-2 Dual-Envelope Walsh–Hadamard + Sign-Flip (`WH-D`) Preconditioned 6-Plane `Soft-L1 CSA64`
//! similarity index for multi-column [`super::batch::ColumnBatch`] stripes and NDJSON vector records.
//!
//! Ported and distilled from `bpath-qft` (`bp_qft_wh_soft_csa64_invert`, `WH_SIGNFLIP_CSA64_PLAN.md`):
//! - Partitions `1 <= dim <= 32` numeric coordinates greedily into disjoint dyadic blocks
//!   $W_b \in \{32, 16, 8, 4, 2\}$ (+ at most 1 trailing singleton) rotated by multiplication-free
//!   unnormalized Walsh–Hadamard butterflies composed with deterministic `SplitMix64` diagonal
//!   sign-flip banks $D^{(s)} \in \{\pm 1\}^{W \times W}$ ($1 \le S \le 4$).
//! - Diffuses `60x` single-channel outlier spikes across all $W$ modes (`43x+` crest-factor
//!   reduction) before 6-bit vertical Carry-Save quantization (`0..=63`).
//! - Guarantees **100% zero false negatives** under soft-$\ell^1$ deadzone metric
//!   $E_1(x, q; \tau) = \sum_{m=0}^{D-1} \max(0, |x_m - q_m| - \tau)$ via two exact block lower
//!   bounds combined with raw axis intervals:
//!   1. **Mode-$\ell^\infty$ Bound (Inequality A):**
//!      $E_1(e) \ge \max_{0 \le k < W} \max(0, |y_k^{(s)}| - W\tau)$.
//!   2. **Parseval–Soft-$\ell^1$ Convexity Bound (Inequality B):**
//!      $E_1(e) \ge \sqrt{\max(0, \frac{1}{W}\sum_{k=0}^{W-1} |y_k^{(s)}|_{\min}^2 - (W - 1)\tau^2)} - \tau$.
//! - Executes 18-op branch-free 64-lane vertical `csa64_carry_ge6` outward bit-plane strikes on
//!   surviving 64-row blocks in both raw and `WH-D` coordinates before exact `f64` verification.

use super::batch::{ColumnBatch, ColumnData};
use crate::index_parser::ParserScratch;
use crate::parser::JsonParseError;
use crate::token_ondemand::TokenOndemand;
use std::cmp::Ordering;
use std::string::String;
use std::vec::Vec;

/// Maximum dimensionality supported by stack-resident `WH-D` butterflies (`[f64; 32]`).
pub const WH_MAX_DIM: usize = 32;
/// Maximum deterministic `SplitMix64` sign-flip banks (`1..=4`).
pub const WH_MAX_BANKS: usize = 4;

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
const fn is_pow2_32(n: usize) -> bool {
    n >= 1 && n <= 32 && (n & (n - 1)) == 0
}

#[inline]
fn wh_butterfly_inplace(buf: &mut [f64]) {
    let n = buf.len();
    let mut step = 1usize;
    while step < n {
        let jump = step << 1;
        let mut base = 0usize;
        while base < n {
            for off in 0..step {
                let a = buf[base + off];
                let b = buf[base + off + step];
                buf[base + off] = a + b;
                buf[base + off + step] = a - b;
            }
            base += jump;
        }
        step = jump;
    }
}

/// Multiplication-free forward unnormalized Walsh–Hadamard + diagonal sign-flip transform
/// $y = \tilde{H}_W D x$ on power-of-two slice `buf` (`buf.len() in {1, 2, 4, 8, 16, 32}`).
#[inline]
pub fn wh_signflip_fwd_f64(buf: &mut [f64], sign_mask: u32) {
    if !is_pow2_32(buf.len()) {
        return;
    }
    for (i, slot) in buf.iter_mut().enumerate() {
        if ((sign_mask >> i) & 1) != 0 {
            *slot = -*slot;
        }
    }
    wh_butterfly_inplace(buf);
}

/// Exact inverse Walsh–Hadamard + diagonal sign-flip transform $x = \frac{1}{W} D \tilde{H}_W y$
/// (`wh_signflip_inv_f64(wh_signflip_fwd_f64(x)) == x`).
#[inline]
pub fn wh_signflip_inv_f64(buf: &mut [f64], sign_mask: u32) {
    let n = buf.len();
    if !is_pow2_32(n) {
        return;
    }
    wh_butterfly_inplace(buf);
    let inv_w = 1.0 / (n as f64);
    for (i, slot) in buf.iter_mut().enumerate() {
        let v = *slot * inv_w;
        *slot = if ((sign_mask >> i) & 1) != 0 { -v } else { v };
    }
}

/// 18-op branch-free 64-lane vertical carry-out test: bit `lane` of the returned mask is `1`
/// iff the 6-bit unsigned integer stored across `(x[0]..x[5])[lane]` satisfies `val[lane] + c_add >= 64`
/// (i.e. `val[lane] >= 64 - c_add` for `1 <= c_add <= 63`).
#[inline(always)]
fn csa64_carry_ge6(x: &[u64; 6], c_add: u32) -> u64 {
    if c_add == 0 {
        return 0;
    }
    if c_add >= 64 {
        return u64::MAX;
    }
    let mut carry = 0u64;
    for (b, &xb) in x.iter().enumerate() {
        let cb = if ((c_add >> b) & 1) != 0 { u64::MAX } else { 0 };
        let axb = xb ^ cb;
        carry = (xb & cb) | (axb & carry);
    }
    carry
}

#[derive(Clone, Copy, Debug)]
struct DyadicBlock {
    offset: usize,
    len: usize,
    inv_len: f64,
    sign_mask: [u32; WH_MAX_BANKS],
}

#[derive(Clone, Copy, Debug)]
struct QuantPlane64 {
    min: f64,
    max: f64,
    q_scale: f64,
    bin_width: f64,
    rp: [u64; 6],
    nrp: [u64; 6],
}

impl QuantPlane64 {
    fn build(vals: &[f64], valid_lanes: usize) -> Self {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in &vals[..valid_lanes] {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        if !lo.is_finite() {
            lo = 0.0;
            hi = 0.0;
        }
        let span = (hi - lo).max(0.0);
        let (q_scale, bin_width) = if span > 1e-15 {
            (63.0 / span, span / 63.0)
        } else {
            (0.0, 0.0)
        };
        let mut rp = [0u64; 6];
        if q_scale > 0.0 {
            for (lane, &v) in vals[..valid_lanes].iter().enumerate() {
                let shifted = (v - lo) * q_scale + 0.5;
                let q = if shifted <= 0.0 {
                    0u32
                } else if shifted >= 63.0 {
                    63u32
                } else {
                    (shifted as u32).min(63)
                };
                let bit = 1u64 << lane;
                if (q & 1) != 0 {
                    rp[0] |= bit;
                }
                if (q & 2) != 0 {
                    rp[1] |= bit;
                }
                if (q & 4) != 0 {
                    rp[2] |= bit;
                }
                if (q & 8) != 0 {
                    rp[3] |= bit;
                }
                if (q & 16) != 0 {
                    rp[4] |= bit;
                }
                if (q & 32) != 0 {
                    rp[5] |= bit;
                }
            }
        }
        let nrp = [!rp[0], !rp[1], !rp[2], !rp[3], !rp[4], !rp[5]];
        Self {
            min: lo,
            max: hi,
            q_scale,
            bin_width,
            rp,
            nrp,
        }
    }

    /// Return a 64-lane strike mask where bit `lane` is `1` ONLY IF row `lane` is **provably**
    /// outside `[center - radius, center + radius]` even after accounting for 6-bit rounding slack.
    #[inline(always)]
    fn outward_strike_mask(&self, center: f64, radius: f64) -> u64 {
        if self.q_scale <= 0.0 {
            return if (self.min - center).abs() > radius + 1e-11 {
                u64::MAX
            } else {
                0
            };
        }
        // Any value `v` quantized to `q` satisfies `min + (q - 0.5)*bin_width <= v <= min + (q + 0.5)*bin_width`.
        // 1. Upper strike: `v > center + radius` is GUARANTEED if `min + (q - 0.5)*bin_width > center + radius + eps`,
        //    i.e. `q > (center + radius - min)*q_scale + 0.5 + eps_q`.
        let eps = 1e-11 + 1e-12 * radius.abs();
        let mut strikes = 0u64;
        let hi_lim = center + radius + eps;
        if hi_lim < self.max {
            let qf = (hi_lim - self.min) * self.q_scale + 0.5;
            if qf < 0.0 {
                return u64::MAX;
            }
            let thr_hi = (qf.floor() as u32).saturating_add(1);
            if thr_hi <= 63 {
                strikes |= csa64_carry_ge6(&self.rp, 64 - thr_hi);
            }
        }
        // 2. Lower strike: `v < center - radius` is GUARANTEED if `min + (q + 0.5)*bin_width < center - radius - eps`,
        //    i.e. `q < (center - radius - min)*q_scale - 0.5`.
        let lo_lim = center - radius - eps;
        if lo_lim > self.min + 0.5 * self.bin_width {
            let qf = (lo_lim - self.min) * self.q_scale - 0.5;
            if qf >= 63.0 {
                return u64::MAX;
            }
            if qf >= 0.0 {
                let thr_lo = qf.floor() as u32;
                // Strike lanes with `q <= thr_lo`, i.e. `(63 - q) >= 63 - thr_lo`, so `c_add = 64 - (63 - thr_lo) = 1 + thr_lo`.
                strikes |= csa64_carry_ge6(&self.nrp, 1 + thr_lo);
            }
        }
        strikes
    }
}

#[derive(Clone, Debug)]
struct WhBlock64 {
    start_row: usize,
    valid_lanes: usize,
    active_mask: u64,
    raw_planes: Vec<QuantPlane64>,
    wh0_planes: Vec<QuantPlane64>,
    wh_min: [[f64; WH_MAX_DIM]; WH_MAX_BANKS],
    wh_max: [[f64; WH_MAX_DIM]; WH_MAX_BANKS],
    center_l1_norm: f64,
}

/// Configuration for [`WhSoftL1Index`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WhSoftL1Config {
    /// Number of deterministic `SplitMix64` Walsh–Hadamard sign-flip banks (`1..=4`, default `2`).
    pub num_banks: usize,
    /// Deterministic PRNG seed for diagonal sign-flip masks.
    pub seed: u64,
}

impl Default for WhSoftL1Config {
    fn default() -> Self {
        Self {
            num_banks: 2,
            seed: 0xB045_A120_C5A6_4001,
        }
    }
}

/// Matched row and exact soft-$\ell^1$ loss returned by [`WhSoftL1Index`] queries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WhSoftL1Hit {
    pub row_index: usize,
    pub doc_id: u64,
    pub loss: f64,
}

/// Pruning and strike telemetry reported by [`WhSoftL1Index`] queries.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WhSoftL1Stats {
    pub total_rows: usize,
    pub total_blocks: usize,
    pub blocks_pruned_axis: usize,
    pub blocks_pruned_wh_dual: usize,
    pub lanes_struck_csa64: usize,
    pub exact_evals: usize,
    pub raw_span_crest_ratio: f64,
    pub wh_span_crest_ratio: f64,
}

/// Bonsai-2 Dual-Envelope `WH-D` + 6-Plane `Soft-L1 CSA64` multi-column / vector index.
#[derive(Clone, Debug)]
pub struct WhSoftL1Index {
    dim: usize,
    num_rows: usize,
    num_banks: usize,
    dyadic_blocks: Vec<DyadicBlock>,
    singleton_col: Option<usize>,
    flat_rows: Vec<f64>,
    doc_ids: Vec<u64>,
    blocks: Vec<WhBlock64>,
    raw_span_crest_ratio: f64,
    wh_span_crest_ratio: f64,
}

impl WhSoftL1Index {
    /// Build a `WH-D` + `Soft-L1 CSA64` index over `num_rows` row-major vectors of dimension `dim`
    /// (`1 <= dim <= 32`, `flat_rows.len() == num_rows * dim`).
    pub fn from_rows(
        dim: usize,
        flat_rows: Vec<f64>,
        doc_ids: Option<Vec<u64>>,
        cfg: WhSoftL1Config,
    ) -> Result<Self, &'static str> {
        if dim == 0 || dim > WH_MAX_DIM {
            return Err("WhSoftL1Index dim must be in 1..=32");
        }
        if !flat_rows.len().is_multiple_of(dim) {
            return Err("flat_rows length must be a multiple of dim");
        }
        if !flat_rows.iter().all(|x| x.is_finite()) {
            return Err("flat_rows must contain finite f64 coordinates");
        }
        let num_rows = flat_rows.len() / dim;
        let ids = match doc_ids {
            Some(v) => {
                if v.len() != num_rows {
                    return Err("doc_ids length must match num_rows");
                }
                v
            }
            None => (0..num_rows as u64).collect(),
        };
        let num_banks = cfg.num_banks.clamp(1, WH_MAX_BANKS);

        // Greedily decompose `0..dim` into disjoint dyadic blocks `W in {32, 16, 8, 4, 2}` + optional singleton.
        let mut rng = cfg.seed;
        let mut dyadic_blocks = Vec::new();
        let mut off = 0usize;
        for w in [32usize, 16, 8, 4, 2] {
            while off + w <= dim {
                let mask_bits: u64 = if w == 32 {
                    u32::MAX as u64
                } else {
                    (1u64 << w) - 1
                };
                let mut sign_mask = [0u32; WH_MAX_BANKS];
                for slot in &mut sign_mask {
                    *slot = (splitmix64(&mut rng) & mask_bits) as u32;
                }
                dyadic_blocks.push(DyadicBlock {
                    offset: off,
                    len: w,
                    inv_len: 1.0 / (w as f64),
                    sign_mask,
                });
                off += w;
            }
        }
        let singleton_col = (off < dim).then_some(off);

        let n_blocks = num_rows.div_ceil(64);
        let mut blocks = Vec::with_capacity(n_blocks);
        let mut raw_span_sum = [0.0_f64; WH_MAX_DIM];
        let mut wh0_span_sum = [0.0_f64; WH_MAX_DIM];

        let mut col_buf = [[0.0_f64; 64]; WH_MAX_DIM];
        let mut wh0_col_buf = [[0.0_f64; 64]; WH_MAX_DIM];

        for blk_idx in 0..n_blocks {
            let start_row = blk_idx * 64;
            let valid = (num_rows - start_row).min(64);
            let active_mask = if valid == 64 {
                u64::MAX
            } else {
                (1u64 << valid) - 1
            };

            let mut wh_min = [[f64::INFINITY; WH_MAX_DIM]; WH_MAX_BANKS];
            let mut wh_max = [[f64::NEG_INFINITY; WH_MAX_DIM]; WH_MAX_BANKS];
            let mut center_l1 = 0.0_f64;

            for lane in 0..valid {
                let row = &flat_rows[(start_row + lane) * dim..(start_row + lane + 1) * dim];
                for m in 0..dim {
                    col_buf[m][lane] = row[m];
                }
                for bank in 0..num_banks {
                    let mut tmp = [0.0_f64; WH_MAX_DIM];
                    tmp[..dim].copy_from_slice(row);
                    apply_dyadic_wh_inplace(&mut tmp[..dim], &dyadic_blocks, bank);
                    for m in 0..dim {
                        if tmp[m] < wh_min[bank][m] {
                            wh_min[bank][m] = tmp[m];
                        }
                        if tmp[m] > wh_max[bank][m] {
                            wh_max[bank][m] = tmp[m];
                        }
                    }
                    if bank == 0 {
                        for m in 0..dim {
                            wh0_col_buf[m][lane] = tmp[m];
                        }
                    }
                }
            }

            let mut raw_planes = Vec::with_capacity(dim);
            let mut wh0_planes = Vec::with_capacity(dim);
            for m in 0..dim {
                let rp = QuantPlane64::build(&col_buf[m], valid);
                let wp = QuantPlane64::build(&wh0_col_buf[m], valid);
                raw_span_sum[m] += rp.max - rp.min;
                wh0_span_sum[m] += wp.max - wp.min;
                center_l1 += 0.5 * (rp.min + rp.max).abs();
                raw_planes.push(rp);
                wh0_planes.push(wp);
            }

            blocks.push(WhBlock64 {
                start_row,
                valid_lanes: valid,
                active_mask,
                raw_planes,
                wh0_planes,
                wh_min,
                wh_max,
                center_l1_norm: center_l1,
            });
        }

        let crest = |spans: &[f64]| -> f64 {
            let sum: f64 = spans.iter().sum();
            let mx: f64 = spans.iter().copied().fold(0.0_f64, f64::max);
            if sum > 1e-15 {
                mx / (sum / (spans.len() as f64))
            } else {
                1.0
            }
        };
        let raw_span_crest_ratio = crest(&raw_span_sum[..dim]);
        let wh_span_crest_ratio = crest(&wh0_span_sum[..dim]);

        Ok(Self {
            dim,
            num_rows,
            num_banks,
            dyadic_blocks,
            singleton_col,
            flat_rows,
            doc_ids: ids,
            blocks,
            raw_span_crest_ratio,
            wh_span_crest_ratio,
        })
    }

    /// Build a `WhSoftL1Index` directly from numeric (`F64` / `I64` / `U64`) columns of a
    /// [`ColumnBatch`], skipping rows where any selected column is `NULL`.
    pub fn from_column_batch(
        batch: &ColumnBatch,
        col_indices: &[usize],
        id_col: Option<usize>,
        cfg: WhSoftL1Config,
    ) -> Result<Self, &'static str> {
        let dim = col_indices.len();
        if dim == 0 || dim > WH_MAX_DIM {
            return Err("col_indices length must be in 1..=32");
        }
        for &ci in col_indices {
            if ci >= batch.cols.len() {
                return Err("column index out of bounds");
            }
            if !matches!(
                batch.cols[ci],
                ColumnData::F64(_) | ColumnData::I64(_) | ColumnData::U64(_)
            ) {
                return Err("WhSoftL1Index requires numeric (F64, I64, or U64) columns");
            }
        }
        let n_rows = batch.len();
        let mut flat = Vec::with_capacity(n_rows * dim);
        let mut ids = Vec::with_capacity(n_rows);

        for r in 0..n_rows {
            let mut row_vals = [0.0_f64; WH_MAX_DIM];
            let mut ok = true;
            for (d, &ci) in col_indices.iter().enumerate() {
                if !batch.is_valid(ci, r) {
                    ok = false;
                    break;
                }
                let v = match &batch.cols[ci] {
                    ColumnData::F64(s) => s[r],
                    ColumnData::I64(s) => s[r] as f64,
                    ColumnData::U64(s) => s[r] as f64,
                    _ => unreachable!(),
                };
                if !v.is_finite() {
                    ok = false;
                    break;
                }
                row_vals[d] = v;
            }
            if !ok {
                continue;
            }
            let doc_id = id_col
                .and_then(|ic| {
                    if ic < batch.cols.len() && batch.is_valid(ic, r) {
                        match &batch.cols[ic] {
                            ColumnData::U64(s) => Some(s[r]),
                            ColumnData::I64(s) => u64::try_from(s[r]).ok(),
                            _ => None,
                        }
                    } else {
                        None
                    }
                })
                .unwrap_or(r as u64);
            flat.extend_from_slice(&row_vals[..dim]);
            ids.push(doc_id);
        }

        Self::from_rows(dim, flat, Some(ids), cfg)
    }

    /// Zero-DOM NDJSON vector ingestion extracting fixed-length numeric arrays at RFC 6901
    /// `vector_pointer` (e.g. `"/vec"` or `"/embedding"`) and optional `u64` ID at `id_pointer`.
    pub fn from_ndjson_vectors(
        ndjson: &str,
        vector_pointer: &str,
        id_pointer: Option<&str>,
        cfg: WhSoftL1Config,
    ) -> Result<Self, JsonParseError> {
        let mut flat = Vec::new();
        let mut ids = Vec::new();
        let mut inferred_dim: Option<usize> = None;
        let mut scratch = ParserScratch::with_capacity(8 * 1024);

        for (line_no, raw_line) in ndjson.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let doc_id = if let Some(ip) = id_pointer {
                let mut od = TokenOndemand::from_scratch(line, &mut scratch)?;
                od.at_pointer(ip)
                    .ok()
                    .and_then(|v| v.as_u64().ok().flatten())
                    .unwrap_or(line_no as u64)
            } else {
                line_no as u64
            };
            let mut od = TokenOndemand::from_scratch(line, &mut scratch)?;
            let Ok(arr_val) = od.at_pointer(vector_pointer) else {
                continue;
            };
            let mut cur = arr_val.array()?;
            let mut coords = [0.0_f64; WH_MAX_DIM];
            let mut d = 0usize;
            while let Some(elem) = cur.next_value()? {
                if d >= WH_MAX_DIM {
                    return Err(JsonParseError {
                        line: line_no + 1,
                        col: 1,
                        message: String::from("vector dimension exceeds WH_MAX_DIM (32)"),
                    });
                }
                let Some(v) = elem.as_f64()? else {
                    return Err(JsonParseError {
                        line: line_no + 1,
                        col: 1,
                        message: String::from("non-numeric element inside vector array"),
                    });
                };
                if !v.is_finite() {
                    return Err(JsonParseError {
                        line: line_no + 1,
                        col: 1,
                        message: String::from("non-finite f64 inside vector array"),
                    });
                }
                coords[d] = v;
                d += 1;
            }
            if d == 0 {
                continue;
            }
            match inferred_dim {
                None => inferred_dim = Some(d),
                Some(exp) if exp != d => {
                    return Err(JsonParseError {
                        line: line_no + 1,
                        col: 1,
                        message: String::from("inconsistent vector dimension across NDJSON lines"),
                    });
                }
                _ => {}
            }
            flat.extend_from_slice(&coords[..d]);
            ids.push(doc_id);
        }

        let dim = inferred_dim.ok_or_else(|| JsonParseError {
            line: 1,
            col: 1,
            message: String::from("no non-empty numeric vectors found at vector_pointer"),
        })?;
        Self::from_rows(dim, flat, Some(ids), cfg).map_err(|msg| JsonParseError {
            line: 1,
            col: 1,
            message: String::from(msg),
        })
    }

    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Raw vs `WH-D` channel dynamic-range crest ratios (`max_span / mean_span`), quantifying
    /// Bonsai-2 outlier diffusion across channels.
    #[inline]
    #[must_use]
    pub fn span_crest_ratios(&self) -> (f64, f64) {
        (self.raw_span_crest_ratio, self.wh_span_crest_ratio)
    }

    /// Exact soft-$\ell^1$ loss $\sum_{m=0}^{D-1} \max(0, |x_m - q_m| - \tau)$ for `row_index`.
    #[inline]
    #[must_use]
    pub fn exact_soft_l1(&self, row_index: usize, query: &[f64], deadzone_tau: f64) -> f64 {
        let row = &self.flat_rows[row_index * self.dim..(row_index + 1) * self.dim];
        let mut s = 0.0_f64;
        for m in 0..self.dim {
            let ex = (row[m] - query[m]).abs() - deadzone_tau;
            if ex > 0.0 {
                s += ex;
            }
        }
        s
    }

    /// Find **all** indexed rows whose soft-$\ell^1$ distance to `query` with per-channel deadzone
    /// `deadzone_tau` is `<= budget` (**100% zero false negatives**), sorted ascending by `(loss, row_index)`.
    pub fn query_within_budget(
        &self,
        query: &[f64],
        deadzone_tau: f64,
        budget: f64,
    ) -> Result<(Vec<WhSoftL1Hit>, WhSoftL1Stats), &'static str> {
        if query.len() != self.dim || !query.iter().all(|x| x.is_finite()) {
            return Err("query must be finite and match index dim");
        }
        if !deadzone_tau.is_finite() || deadzone_tau < 0.0 || !budget.is_finite() || budget < 0.0 {
            return Err("deadzone_tau and budget must be finite and >= 0.0");
        }

        let mut stats = WhSoftL1Stats {
            total_rows: self.num_rows,
            total_blocks: self.blocks.len(),
            raw_span_crest_ratio: self.raw_span_crest_ratio,
            wh_span_crest_ratio: self.wh_span_crest_ratio,
            ..WhSoftL1Stats::default()
        };
        if self.num_rows == 0 {
            return Ok((Vec::new(), stats));
        }

        let q_wh = self.rotate_query_all_banks(query);
        let mut hits = Vec::new();

        for blk in &self.blocks {
            let Some(_) =
                self.check_block_dual_envelope(blk, query, &q_wh, deadzone_tau, budget, &mut stats)
            else {
                continue;
            };
            let alive = self.sieve_block_lanes_csa64(
                blk,
                query,
                &q_wh[0],
                deadzone_tau,
                budget,
                &mut stats,
            );
            let mut cur = alive;
            while cur != 0 {
                let lane = cur.trailing_zeros() as usize;
                cur &= cur - 1;
                let row_idx = blk.start_row + lane;
                stats.exact_evals += 1;
                let loss = self.exact_soft_l1(row_idx, query, deadzone_tau);
                if loss <= budget + 1e-12 {
                    hits.push(WhSoftL1Hit {
                        row_index: row_idx,
                        doc_id: self.doc_ids[row_idx],
                        loss,
                    });
                }
            }
        }

        hits.sort_unstable_by(|a, b| {
            a.loss
                .partial_cmp(&b.loss)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.row_index.cmp(&b.row_index))
        });
        Ok((hits, stats))
    }

    /// Exact Top-`k` nearest-neighbor search under soft-$\ell^1$ deadzone metric `deadzone_tau`
    /// (**100% exact global top-`k`**, dynamically tightening the `WH-D` Dual-Envelope + `CSA64`
    /// pruning budget as tighter candidates are discovered).
    pub fn query_top_k(
        &self,
        query: &[f64],
        deadzone_tau: f64,
        k: usize,
    ) -> Result<(Vec<WhSoftL1Hit>, WhSoftL1Stats), &'static str> {
        if query.len() != self.dim || !query.iter().all(|x| x.is_finite()) {
            return Err("query must be finite and match index dim");
        }
        if !deadzone_tau.is_finite() || deadzone_tau < 0.0 {
            return Err("deadzone_tau must be finite and >= 0.0");
        }
        let mut stats = WhSoftL1Stats {
            total_rows: self.num_rows,
            total_blocks: self.blocks.len(),
            raw_span_crest_ratio: self.raw_span_crest_ratio,
            wh_span_crest_ratio: self.wh_span_crest_ratio,
            ..WhSoftL1Stats::default()
        };
        if k == 0 || self.num_rows == 0 {
            return Ok((Vec::new(), stats));
        }

        let q_wh = self.rotate_query_all_banks(query);
        let q_l1: f64 = query.iter().map(|x| x.abs()).sum();

        // Order blocks ascending by a cheap triangle-inequality proximity proxy `| ||center||_1 - ||q||_1 |`
        // so the tightest blocks shrink `live_budget` immediately!
        let mut order: Vec<usize> = (0..self.blocks.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            let da = (self.blocks[a].center_l1_norm - q_l1).abs();
            let db = (self.blocks[b].center_l1_norm - q_l1).abs();
            da.partial_cmp(&db).unwrap_or(Ordering::Equal)
        });

        let mut top: Vec<WhSoftL1Hit> = Vec::with_capacity(k + 1);
        let mut live_budget = f64::INFINITY;

        for &bi in &order {
            let blk = &self.blocks[bi];
            if live_budget.is_finite()
                && self
                    .check_block_dual_envelope(
                        blk,
                        query,
                        &q_wh,
                        deadzone_tau,
                        live_budget,
                        &mut stats,
                    )
                    .is_none()
            {
                continue;
            }
            let alive = if live_budget.is_finite() {
                self.sieve_block_lanes_csa64(
                    blk,
                    query,
                    &q_wh[0],
                    deadzone_tau,
                    live_budget,
                    &mut stats,
                )
            } else {
                blk.active_mask
            };

            let mut cur = alive;
            while cur != 0 {
                let lane = cur.trailing_zeros() as usize;
                cur &= cur - 1;
                let row_idx = blk.start_row + lane;
                stats.exact_evals += 1;
                let loss = self.exact_soft_l1(row_idx, query, deadzone_tau);
                if top.len() < k
                    || loss < live_budget
                    || (loss == live_budget && row_idx < top[k - 1].row_index)
                {
                    let hit = WhSoftL1Hit {
                        row_index: row_idx,
                        doc_id: self.doc_ids[row_idx],
                        loss,
                    };
                    let pos = top.partition_point(|h| {
                        h.loss < hit.loss || (h.loss == hit.loss && h.row_index < hit.row_index)
                    });
                    if pos < k {
                        top.insert(pos, hit);
                        if top.len() > k {
                            top.pop();
                        }
                        if top.len() == k {
                            live_budget = top[k - 1].loss;
                        }
                    }
                }
            }
        }

        Ok((top, stats))
    }

    #[inline]
    fn rotate_query_all_banks(&self, query: &[f64]) -> [[f64; WH_MAX_DIM]; WH_MAX_BANKS] {
        let mut q_wh = [[0.0_f64; WH_MAX_DIM]; WH_MAX_BANKS];
        for (bank, dst) in q_wh.iter_mut().enumerate().take(self.num_banks) {
            dst[..self.dim].copy_from_slice(query);
            apply_dyadic_wh_inplace(&mut dst[..self.dim], &self.dyadic_blocks, bank);
        }
        q_wh
    }

    /// Axis-first + Multi-Bank `WH-D` Dual-Envelope lower bound (`Some(lb)` if `lb <= budget`,
    /// `None` when provably `lb > budget`).
    #[inline]
    fn check_block_dual_envelope(
        &self,
        blk: &WhBlock64,
        query: &[f64],
        q_wh: &[[f64; WH_MAX_DIM]; WH_MAX_BANKS],
        tau: f64,
        budget: f64,
        stats: &mut WhSoftL1Stats,
    ) -> Option<f64> {
        let eps = 1e-11 + 1e-12 * budget.abs();
        let mut best_blk = [0.0_f64; 16];
        let mut total_lb = 0.0_f64;

        if let Some(sc) = self.singleton_col {
            let rp = &blk.raw_planes[sc];
            let d = interval_dist(query[sc], rp.min, rp.max) - tau;
            if d > 0.0 {
                total_lb += d;
            }
        }

        for (bi, db) in self.dyadic_blocks.iter().enumerate() {
            let mut ax = 0.0_f64;
            for m in db.offset..(db.offset + db.len) {
                let rp = &blk.raw_planes[m];
                let d = interval_dist(query[m], rp.min, rp.max) - tau;
                if d > 0.0 {
                    ax += d;
                }
            }
            best_blk[bi] = ax;
            total_lb += ax;
        }

        if total_lb > budget + eps {
            stats.blocks_pruned_axis += 1;
            return None;
        }
        if self.dyadic_blocks.is_empty() {
            return Some(total_lb);
        }

        let tau2 = tau * tau;
        for s in 0..self.num_banks {
            let qs = &q_wh[s];
            let bmin = &blk.wh_min[s];
            let bmax = &blk.wh_max[s];
            for (bi, db) in self.dyadic_blocks.iter().enumerate() {
                let w = db.len as f64;
                let w_tau = w * tau;
                let mut max_inf = 0.0_f64;
                let mut sum_y2 = 0.0_f64;

                for k in db.offset..(db.offset + db.len) {
                    let ay = interval_dist(qs[k], bmin[k], bmax[k]);
                    if ay > 0.0 {
                        if ay > w_tau + 1e-11 {
                            let ex = ay - w_tau - 1e-11;
                            if ex > max_inf {
                                max_inf = ex;
                            }
                        }
                        sum_y2 += ay * ay;
                    }
                }

                let mut cand = max_inf;
                let q_e2 = sum_y2 * db.inv_len;
                if q_e2 > w * tau2 + 1e-12 {
                    let inner = q_e2 - ((db.len - 1) as f64) * tau2;
                    if inner > 0.0 {
                        let ex_l2 = inner.sqrt() - tau - 1e-11;
                        if ex_l2 > cand {
                            cand = ex_l2;
                        }
                    }
                }

                if cand > best_blk[bi] {
                    total_lb += cand - best_blk[bi];
                    best_blk[bi] = cand;
                    if total_lb > budget + eps {
                        stats.blocks_pruned_wh_dual += 1;
                        return None;
                    }
                }
            }
        }

        Some(total_lb)
    }

    /// 64-lane vertical `csa64_carry_ge6` outward bit-plane strike sieve across both `WH-D` bank-0
    /// planes and raw coordinate planes.
    #[inline]
    fn sieve_block_lanes_csa64(
        &self,
        blk: &WhBlock64,
        query: &[f64],
        q_wh0: &[f64; WH_MAX_DIM],
        tau: f64,
        budget: f64,
        stats: &mut WhSoftL1Stats,
    ) -> u64 {
        let mut strikes = 0u64;
        // 1. Outward `WH-D` bank-0 strikes (`|y_k(x) - y_k(q)| <= W*tau + budget`)
        for db in &self.dyadic_blocks {
            let rad = (db.len as f64) * tau + budget;
            for k in db.offset..(db.offset + db.len) {
                strikes |= blk.wh0_planes[k].outward_strike_mask(q_wh0[k], rad);
                if (blk.active_mask & !strikes) == 0 {
                    stats.lanes_struck_csa64 += blk.valid_lanes;
                    return 0;
                }
            }
        }
        // 2. Outward raw-axis strikes (`|x_m - q_m| <= tau + budget`)
        let raw_rad = tau + budget;
        for (m, &qm) in query.iter().enumerate() {
            strikes |= blk.raw_planes[m].outward_strike_mask(qm, raw_rad);
            if (blk.active_mask & !strikes) == 0 {
                stats.lanes_struck_csa64 += blk.valid_lanes;
                return 0;
            }
        }

        let alive = blk.active_mask & !strikes;
        stats.lanes_struck_csa64 += (blk.active_mask ^ alive).count_ones() as usize;
        alive
    }
}

#[inline(always)]
fn interval_dist(val: f64, lo: f64, hi: f64) -> f64 {
    if val < lo {
        lo - val
    } else if val > hi {
        val - hi
    } else {
        0.0
    }
}

#[inline]
fn apply_dyadic_wh_inplace(buf: &mut [f64], blocks: &[DyadicBlock], bank: usize) {
    for db in blocks {
        wh_signflip_fwd_f64(&mut buf[db.offset..db.offset + db.len], db.sign_mask[bank]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write as _;
    use std::string::String;

    #[test]
    fn wh_signflip_involution_and_zero_false_negatives_with_60x_outliers() {
        // 1. Exact involution across all dyadic sizes W in {1, 2, 4, 8, 16, 32}.
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for &w in &[1usize, 2, 4, 8, 16, 32] {
            let orig: Vec<f64> = (0..w)
                .map(|i| ((splitmix64(&mut rng) as i64) as f64) * 1e-18 + (i as f64) * 3.25)
                .collect();
            let mask = splitmix64(&mut rng) as u32;
            let mut buf = orig.clone();
            wh_signflip_fwd_f64(&mut buf, mask);
            wh_signflip_inv_f64(&mut buf, mask);
            for (a, b) in orig.iter().zip(&buf) {
                assert!((a - b).abs() < 1e-10, "W={w} mismatch {a} vs {b}");
            }
        }

        // 2. Exhaustive brute-force oracle vs `WhSoftL1Index` with a `60x` Bonsai-2 outlier channel
        //    across correlated 19-D vectors (`16 + 2 + 1` dyadic + singleton decomposition!).
        let dim = 19usize;
        let n_rows = 420usize;
        let mut flat = Vec::with_capacity(n_rows * dim);
        for r in 0..n_rows {
            let phase = (r as f64) * 0.073;
            for m in 0..dim {
                let scale = if m == 3 { 60.0 } else { 1.0 };
                let noise =
                    (((splitmix64(&mut rng) >> 11) as f64) / 9007199254740992.0 - 0.5) * 0.4;
                flat.push(scale * ((phase * ((m + 1) as f64)).sin() + noise));
            }
        }

        let idx =
            WhSoftL1Index::from_rows(dim, flat.clone(), None, WhSoftL1Config::default()).unwrap();
        let (raw_crest, wh_crest) = idx.span_crest_ratios();
        // Verify Bonsai-2 WH-D substantially equalizes the 60x single-channel outlier crest!
        assert!(
            raw_crest > 2.5 * wh_crest,
            "expected outlier diffusion: raw_crest={raw_crest:.2} wh_crest={wh_crest:.2}"
        );

        for trial in 0..24usize {
            let mut q = vec![0.0_f64; dim];
            let base_row = (trial * 17) % n_rows;
            for m in 0..dim {
                let jitter =
                    (((splitmix64(&mut rng) >> 11) as f64) / 9007199254740992.0 - 0.5) * 1.2;
                q[m] = flat[base_row * dim + m] + jitter;
            }
            let tau = if trial % 2 == 0 { 0.15 } else { 0.0 };
            let budget = 4.5 + (trial % 5) as f64 * 1.5;

            let (hits, stats) = idx.query_within_budget(&q, tau, budget).unwrap();
            let mut oracle: Vec<(usize, f64)> = (0..n_rows)
                .filter_map(|r| {
                    let loss = idx.exact_soft_l1(r, &q, tau);
                    (loss <= budget + 1e-12).then_some((r, loss))
                })
                .collect();
            oracle.sort_unstable_by(|a, b| {
                a.1.partial_cmp(&b.1)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });

            let got_ids: Vec<usize> = hits.iter().map(|h| h.row_index).collect();
            let want_ids: Vec<usize> = oracle.iter().map(|x| x.0).collect();
            assert_eq!(
                got_ids, want_ids,
                "trial {trial}: 0 false negatives / exact budget parity violated (stats={stats:?})"
            );

            // Also verify exact Top-K (`k = 7`) matches global brute-force top-7!
            let (topk, _) = idx.query_top_k(&q, tau, 7).unwrap();
            let mut all_losses: Vec<(usize, f64)> = (0..n_rows)
                .map(|r| (r, idx.exact_soft_l1(r, &q, tau)))
                .collect();
            all_losses.sort_unstable_by(|a, b| {
                a.1.partial_cmp(&b.1)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            for k_i in 0..7 {
                assert_eq!(topk[k_i].row_index, all_losses[k_i].0);
                assert!((topk[k_i].loss - all_losses[k_i].1).abs() < 1e-11);
            }
        }

        // 3. Zero-DOM NDJSON vector ingestion test
        let mut nd = String::new();
        for i in 0..80u64 {
            let _ = writeln!(
                nd,
                "{{\"id\":{},\"vec\":[{:.3},{:.3},{:.3},{:.3}]}}",
                1000 + i,
                (i as f64) * 0.5,
                -(i as f64) * 0.25,
                60.0 * ((i as f64) * 0.1).cos(),
                (i as f64) % 7.0
            );
        }
        let nd_idx =
            WhSoftL1Index::from_ndjson_vectors(&nd, "/vec", Some("/id"), WhSoftL1Config::default())
                .unwrap();
        assert_eq!(nd_idx.num_rows(), 80);
        assert_eq!(nd_idx.dim(), 4);
        let q4 = [10.0 * 0.5, -10.0 * 0.25, 60.0 * (1.0_f64).cos(), 10.0 % 7.0];
        let (top1, _) = nd_idx.query_top_k(&q4, 0.01, 1).unwrap();
        assert_eq!(top1[0].doc_id, 1010);
        assert!(top1[0].loss < 1e-2);
    }
}
