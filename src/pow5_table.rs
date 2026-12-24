// SPDX-License-Identifier: AGPL-3.0-only

//! Precomputed 128-bit truncated significands of `5^q` for `q in -342..=323` (`const`-evaluated).
pub(crate) const SMALLEST_POWER: i32 = -342;
pub(crate) const LARGEST_POWER: i32 = 308;
#[allow(dead_code)]
pub(crate) const TABLE_MAX_POWER: i32 = 323;
const fn build_pow5_table() -> [(u64, u64); 666] {
    let mut table = [(0u64, 0u64); 666];
    // Negative powers q = -1 down to -342: 1024-bit fixed-point division by 5 per step.
    let mut neg = [0u64; 16];
    neg[15] = 1u64 << 63;
    let mut k = 1usize;
    while k <= 342 {
        let mut rem = 0u128;
        let mut j = 16usize;
        while j > 0 {
            j -= 1;
            let v = (rem << 64) | (neg[j] as u128);
            neg[j] = (v / 5) as u64;
            rem = v % 5;
        }
        while (neg[15] >> 63) == 0 {
            let mut carry = 0u64;
            let mut j = 0usize;
            while j < 16 {
                let nv = (neg[j] << 1) | carry;
                carry = neg[j] >> 63;
                neg[j] = nv;
                j += 1;
            }
        }
        // Negative powers -27..=-1 match ceil(2^s / 5^(-q)) for exact Eisel-Lemire; -342..=-28 are floor.
        let mut hi = neg[15];
        let mut lo = neg[14];
        if k <= 27 && k != 0 {
            let (nlo, c) = lo.overflowing_add(1);
            lo = nlo;
            if c {
                hi = hi.wrapping_add(1);
            }
        }
        table[342 - k] = (hi, lo);
        k += 1;
    }
    // Positive powers q = 0..=323: exact 768-bit integer 5^q normalized to bit 127.
    let mut pos = [0u64; 12];
    pos[0] = 1;
    let mut top_idx = 0usize;
    let mut q = 0usize;
    while q <= 323 {
        let w = pos[top_idx];
        let lz = w.leading_zeros();
        let hi = if top_idx >= 1 {
            if lz == 0 {
                w
            } else {
                (w << lz) | (pos[top_idx - 1] >> (64 - lz))
            }
        } else {
            w << lz
        };
        let lo = if top_idx >= 2 {
            if lz == 0 {
                pos[top_idx - 1]
            } else {
                (pos[top_idx - 1] << lz) | (pos[top_idx - 2] >> (64 - lz))
            }
        } else if top_idx == 1 {
            pos[0] << lz
        } else {
            0
        };
        table[342 + q] = (hi, lo);
        let mut carry = 0u128;
        let mut j = 0usize;
        while j <= top_idx {
            let v = (pos[j] as u128) * 5 + carry;
            pos[j] = v as u64;
            carry = v >> 64;
            j += 1;
        }
        if carry != 0 && top_idx + 1 < 12 {
            top_idx += 1;
            pos[top_idx] = carry as u64;
        }
        q += 1;
    }
    table
}
const POW5_RAW: [(u64, u64); 666] = build_pow5_table();
const fn split_pow5_hi() -> [u64; 666] {
    let mut out = [0u64; 666];
    let mut i = 0usize;
    while i < 666 {
        out[i] = POW5_RAW[i].0;
        i += 1;
    }
    out
}
const fn split_pow5_lo() -> [u64; 666] {
    let mut out = [0u64; 666];
    let mut i = 0usize;
    while i < 666 {
        out[i] = POW5_RAW[i].1;
        i += 1;
    }
    out
}
pub(crate) static POW5_HI: [u64; 666] = split_pow5_hi();
pub(crate) static POW5_LO: [u64; 666] = split_pow5_lo();
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pow5_table_endpoints_match_reference() {
        assert_eq!(
            (POW5_HI[0], POW5_LO[0]),
            (0xeef453d6923bd65a, 0x113faa2906a13b3f)
        );
        assert_eq!(
            (POW5_HI[341], POW5_LO[341]),
            (0xcccccccccccccccc, 0xcccccccccccccccd)
        );
        assert_eq!(
            (POW5_HI[342], POW5_LO[342]),
            (0x8000000000000000, 0x0000000000000000)
        );
        assert_eq!(
            (POW5_HI[665], POW5_LO[665]),
            (0xfcf62c1dee382c42, 0x46729e03dd9ed7b5)
        );
    }
}
