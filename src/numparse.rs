// SPDX-License-Identifier: Apache-2.0

//! Correctly-rounded decimal-to-`f64` and single-pass SWAR/SIMD/Eisel-Lemire JSON number parser (`std`).
use crate::pow5_table::{LARGEST_POWER, POW5_HI, POW5_LO, SMALLEST_POWER};
use crate::value::Number;
pub(crate) const POW10_U64: [u64; 20] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
    10_000_000_000,
    100_000_000_000,
    1_000_000_000_000,
    10_000_000_000_000,
    100_000_000_000_000,
    1_000_000_000_000_000,
    10_000_000_000_000_000,
    100_000_000_000_000_000,
    1_000_000_000_000_000_000,
    10_000_000_000_000_000_000,
];
const POW10_F64: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];
#[inline(always)]
unsafe fn clinger_f64(mant: u64, scale: i32, neg: bool) -> f64 {
    let m = mant as f64;
    let f = if scale >= 0 {
        m * unsafe { *POW10_F64.get_unchecked(scale as usize) }
    } else {
        m / unsafe { *POW10_F64.get_unchecked((-scale) as usize) }
    };
    apply_sign(f, neg)
}
/// Strict RFC 8259 decimal-to-`f64` parser backed by Eisel-Lemire + `std::str::parse::<f64>()` (`dec2flt`).
#[allow(clippy::result_unit_err)]
pub(crate) fn parse_decimal(s: &str) -> Result<f64, ()> {
    let f = parse_number_ptr_sink::<false, true, _>(s.as_bytes(), 0, ReturnF64).map_err(|_| ())?;
    Ok(if f == 0.0 && s.starts_with('-') {
        -0.0
    } else {
        f
    })
}
// --- Eisel-Lemire + SWAR fast number parser --------------------------------
/// Eisel-Lemire conversion for up to 19-digit mantissas.
#[inline(always)]
fn signed_i64(i: u64, neg: bool) -> i64 {
    if neg {
        (i as i64).wrapping_neg()
    } else {
        i as i64
    }
}
#[inline(always)]
fn apply_sign(f: f64, neg: bool) -> f64 {
    if neg { -f } else { f }
}
#[inline(always)]
pub(crate) fn try_eisel_lemire(mant: u64, power: i32, negative: bool) -> Option<f64> {
    if mant == 0 {
        return Some(if negative { -0.0 } else { 0.0 });
    }
    if mant <= 9_007_199_254_740_991 {
        if (-22..=22).contains(&power) {
            return Some(unsafe { clinger_f64(mant, power, negative) });
        }
        if (23..=37).contains(&power)
            && let Some(scaled) =
                mant.checked_mul(unsafe { *POW10_U64.get_unchecked((power - 22) as usize) })
            && scaled <= 9_007_199_254_740_991
        {
            return Some(unsafe { clinger_f64(scaled, 22, negative) });
        }
    }
    (SMALLEST_POWER..=LARGEST_POWER)
        .contains(&power)
        .then(|| try_eisel_lemire_core(mant, power, negative))
        .flatten()
}
#[cold]
#[inline(never)]
fn eisel_lemire_subnormal(mut mantissa: u64, real_exponent: i64, negative: bool) -> f64 {
    let shift = -real_exponent + 1;
    if shift >= 64 {
        return if negative { -0.0 } else { 0.0 };
    }
    mantissa >>= shift as u32;
    mantissa += mantissa & 1;
    mantissa >>= 1;
    let exp_bits = u64::from(mantissa >= (1u64 << 52));
    let bits = (mantissa & !(1u64 << 52)) | (exp_bits << 52) | (u64::from(negative) << 63);
    f64::from_bits(bits)
}
#[inline(always)]
fn try_eisel_lemire_core(mant: u64, power: i32, negative: bool) -> Option<f64> {
    let mut lz = mant.leading_zeros() as i64;
    let i = mant << lz;
    let exponent = (((152_170i64 + 65_536i64) * i64::from(power)) >> 16) + 1024 + 63;
    let idx = (power - SMALLEST_POWER) as usize;
    let p5_hi = unsafe { *POW5_HI.get_unchecked(idx) };
    let prod1 = u128::from(i) * u128::from(p5_hi);
    let mut upper = (prod1 >> 64) as u64;
    let mut lower = prod1 as u64;
    if (upper & 0x1FF) == 0x1FF {
        let p5_lo = unsafe { *POW5_LO.get_unchecked(idx) };
        let prod2_hi = ((u128::from(i) * u128::from(p5_lo)) >> 64) as u64;
        let (new_lo, carry) = lower.overflowing_add(prod2_hi);
        lower = new_lo;
        upper = upper.wrapping_add(u64::from(carry));
        if (upper & 0x1FF) == 0x1FF && lower == u64::MAX {
            return None;
        }
    }
    let upperbit = upper >> 63;
    let mut mantissa = upper >> (upperbit + 9);
    if lower <= 1
        && (-4..=23).contains(&power)
        && (mantissa & 3) == 1
        && (mantissa << (upperbit + 9)) == upper
    {
        mantissa &= !1;
    }
    lz += 1 ^ (upperbit as i64);
    let mut real_exponent = exponent - lz;
    if real_exponent <= 0 {
        return Some(eisel_lemire_subnormal(mantissa, real_exponent, negative));
    }
    mantissa += mantissa & 1;
    mantissa >>= 1;
    if mantissa >= (1u64 << 53) {
        mantissa = 1u64 << 52;
        real_exponent += 1;
    }
    if real_exponent > 2046 {
        return None;
    }
    Some(f64::from_bits(
        (mantissa & !(1u64 << 52)) | ((real_exponent as u64) << 52) | (u64::from(negative) << 63),
    ))
}
#[inline(always)]
pub(crate) fn parse_eight_digits_swar_u64(val: u64) -> u64 {
    let v = val & 0x0F0F_0F0F_0F0F_0F0F;
    let v = ((v << 3).wrapping_add(v << 1).wrapping_add(v >> 8)) & 0x00FF_00FF_00FF_00FF;
    let lo = (v & 0x0000_00FF_0000_00FF).wrapping_mul(0x000F_4240_0000_0064);
    let hi = ((v >> 16) & 0x0000_00FF_0000_00FF).wrapping_mul(0x0000_2710_0000_0001);
    lo.wrapping_add(hi) >> 32
}
#[inline(always)]
pub(crate) fn mark_non_digits(val: u64) -> u64 {
    ((val.wrapping_add(0x4646_4646_4646_4646)) | (val.wrapping_sub(0x3030_3030_3030_3030)))
        & 0x8080_8080_8080_8080
}
const fn build_struct_or_ws_table() -> [bool; 256] {
    let mut t = [false; 256];
    let bytes = b" \t\n\r,:[]{}";
    let mut i = 0;
    while i < bytes.len() {
        t[bytes[i] as usize] = true;
        i += 1;
    }
    t
}
pub(crate) const IS_STRUCTURAL_OR_WS: [bool; 256] = build_struct_or_ws_table();
#[cold]
#[inline(never)]
fn parse_number_fallback_slice(slice: &[u8]) -> Result<Number, &'static str> {
    // SAFETY: syntax verified as ASCII digits/sign/dot/exponent prior to fallback.
    let s = unsafe { core::str::from_utf8_unchecked(slice) };
    let f: f64 = s.parse().map_err(|_| "Invalid number format")?;
    if !f.is_finite() {
        return Err("Number out of range");
    }
    Ok(Number::F64(f))
}
#[inline]
unsafe fn digits_from_first_nonzero(mut p: *const u8, end: *const u8) -> usize {
    // SAFETY: `p <= end` within valid byte slice.
    unsafe {
        while p < end && (*p == b'0' || *p == b'.') {
            p = p.add(1);
        }
        let mut count = 0usize;
        while p < end {
            count += usize::from(*p != b'.');
            p = p.add(1);
        }
        count
    }
}
trait NumberSink: Sized {
    type Out;
    unsafe fn emit_i64(self, v: i64) -> Self::Out;
    unsafe fn emit_u64(self, v: u64) -> Self::Out;
    unsafe fn emit_f64(self, v: f64) -> Self::Out;
    #[inline(always)]
    unsafe fn emit_number(self, num: Number) -> Self::Out {
        match num {
            Number::I64(v) => unsafe { self.emit_i64(v) },
            Number::U64(v) => unsafe { self.emit_u64(v) },
            Number::F64(v) => unsafe { self.emit_f64(v) },
        }
    }
}
struct ReturnNumber;
impl NumberSink for ReturnNumber {
    type Out = Number;
    #[inline(always)]
    unsafe fn emit_i64(self, v: i64) -> Number {
        Number::I64(v)
    }
    #[inline(always)]
    unsafe fn emit_u64(self, v: u64) -> Number {
        Number::U64(v)
    }
    #[inline(always)]
    unsafe fn emit_f64(self, v: f64) -> Number {
        Number::F64(v)
    }
}
struct ReturnF64;
impl NumberSink for ReturnF64 {
    type Out = f64;
    #[inline(always)]
    unsafe fn emit_i64(self, v: i64) -> f64 {
        v as f64
    }
    #[inline(always)]
    unsafe fn emit_u64(self, v: u64) -> f64 {
        v as f64
    }
    #[inline(always)]
    unsafe fn emit_f64(self, v: f64) -> f64 {
        v
    }
}
struct ValidateSink;
impl NumberSink for ValidateSink {
    type Out = ();
    #[inline(always)]
    unsafe fn emit_i64(self, _v: i64) {}
    #[inline(always)]
    unsafe fn emit_u64(self, _v: u64) {}
    #[inline(always)]
    unsafe fn emit_f64(self, _v: f64) {}
}
struct TapeWordSink {
    wp: *mut u64,
}
impl TapeWordSink {
    #[inline(always)]
    unsafe fn write_ext(self, tag: u64, payload: u64) -> *mut u64 {
        unsafe {
            self.wp.write(tag << 60);
            self.wp.add(1).write(payload);
            self.wp.add(2)
        }
    }
}
impl NumberSink for TapeWordSink {
    type Out = *mut u64;
    #[inline(always)]
    unsafe fn emit_i64(self, v: i64) -> *mut u64 {
        unsafe {
            if ((v << 4) >> 4) == v {
                self.wp
                    .write((3u64 << 60) | ((v as u64) & ((1u64 << 60) - 1)));
                self.wp.add(1)
            } else {
                self.write_ext(8, v as u64)
            }
        }
    }
    #[inline(always)]
    unsafe fn emit_u64(self, v: u64) -> *mut u64 {
        unsafe {
            if v <= ((1u64 << 59) - 1) {
                self.wp.write((3u64 << 60) | v);
                self.wp.add(1)
            } else {
                self.write_ext(if v <= i64::MAX as u64 { 8 } else { 9 }, v)
            }
        }
    }
    #[inline(always)]
    unsafe fn emit_f64(self, v: f64) -> *mut u64 {
        unsafe { self.write_ext(10, v.to_bits()) }
    }
}
#[inline(always)]
unsafe fn eat_digits_scalar(mut p: *const u8, bytes_end: *const u8, i: &mut u64) -> *const u8 {
    unsafe {
        while p < bytes_end {
            let d = (*p).wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            *i = (*i).wrapping_mul(10).wrapping_add(u64::from(d));
            p = p.add(1);
        }
        p
    }
}
#[inline(always)]
fn eisel_lemire_short_frac(mant: u64, frac_digits: i32, neg: bool) -> Option<f64> {
    if mant == 0 {
        return Some(if neg { -0.0 } else { 0.0 });
    }
    try_eisel_lemire_core(mant, -frac_digits, neg)
}
#[cold]
#[inline(never)]
unsafe fn try_truncated_19(
    mut p: *const u8,
    mant_end: *const u8,
    exp_val: i64,
    neg: bool,
) -> Option<f64> {
    let (mut mant, mut sig, mut saw_dot, mut frac_used, mut extra_int) =
        (0u64, 0usize, false, 0i64, 0i64);
    unsafe {
        while p < mant_end {
            let b = *p;
            p = p.add(1);
            if b == b'.' {
                saw_dot = true;
                continue;
            }
            let d = u64::from(b - b'0');
            if sig == 0 && d == 0 {
                if saw_dot {
                    frac_used += 1;
                }
            } else if sig < 19 {
                mant = mant * 10 + d;
                sig += 1;
                if saw_dot {
                    frac_used += 1;
                }
            } else if !saw_dot {
                extra_int += 1;
            }
        }
    }
    let scale = exp_val.saturating_add(extra_int).saturating_sub(frac_used);
    if !(SMALLEST_POWER as i64..=LARGEST_POWER as i64).contains(&scale) {
        return None;
    }
    let sc = scale as i32;
    let a = try_eisel_lemire(mant, sc, neg)?;
    let b = try_eisel_lemire(mant + 1, sc, neg)?;
    (a.to_bits() == b.to_bits()).then_some(a)
}
#[cfg(test)]
#[inline(always)]
pub(crate) fn parse_number_ptr(bytes: &[u8], pos: usize) -> Result<Number, &'static str> {
    parse_number_ptr_sink::<false, false, _>(bytes, pos, ReturnNumber)
}
#[inline(always)]
unsafe fn parse_number_bounded_sink<S: NumberSink>(
    bytes: &[u8],
    pos: usize,
    end_bound: usize,
    sink: S,
) -> Result<S::Out, &'static str> {
    if end_bound + 8 <= bytes.len() {
        parse_number_ptr_sink::<true, false, _>(bytes, pos, sink)
    } else {
        #[cold]
        #[inline(never)]
        fn fallback<S: NumberSink>(
            bytes: &[u8],
            pos: usize,
            sink: S,
        ) -> Result<S::Out, &'static str> {
            parse_number_ptr_sink::<false, false, _>(bytes, pos, sink)
        }
        fallback(bytes, pos, sink)
    }
}
#[inline]
pub(crate) fn validate_number_ptr_bounded(
    bytes: &[u8],
    pos: usize,
    end_bound: usize,
) -> Result<(), &'static str> {
    let lim = end_bound.min(bytes.len());
    unsafe { parse_number_bounded_sink(&bytes[..lim], pos, lim, ValidateSink) }
}
#[inline(always)]
pub(crate) fn parse_number_ptr_bounded_in(
    bytes: &[u8],
    pos: usize,
    end_bound: usize,
    in_bmi: bool,
) -> Result<Number, &'static str> {
    if !in_bmi {
        #[cfg(target_arch = "x86_64")]
        if crate::detect::bmi2_popcnt() {
            #[target_feature(enable = "bmi1,bmi2,lzcnt")]
            unsafe fn fast(
                bytes: &[u8],
                pos: usize,
                end_bound: usize,
            ) -> Result<Number, &'static str> {
                unsafe { parse_number_bounded_sink(bytes, pos, end_bound, ReturnNumber) }
            }
            return unsafe { fast(bytes, pos, end_bound) };
        }
    }
    unsafe { parse_number_bounded_sink(bytes, pos, end_bound, ReturnNumber) }
}
#[inline]
pub(crate) fn parse_number_ptr_bounded(
    bytes: &[u8],
    pos: usize,
    end_bound: usize,
) -> Result<Number, &'static str> {
    parse_number_ptr_bounded_in(bytes, pos, end_bound, false)
}
#[inline(always)]
pub(crate) fn parse_number_f64_bounded(
    bytes: &[u8],
    pos: usize,
    end_bound: usize,
    in_bmi: bool,
) -> Result<f64, &'static str> {
    if !in_bmi {
        #[cfg(target_arch = "x86_64")]
        if crate::detect::bmi2_popcnt() {
            #[target_feature(enable = "bmi1,bmi2,lzcnt")]
            unsafe fn fast(
                bytes: &[u8],
                pos: usize,
                end_bound: usize,
            ) -> Result<f64, &'static str> {
                unsafe { parse_number_bounded_sink(bytes, pos, end_bound, ReturnF64) }
            }
            return unsafe { fast(bytes, pos, end_bound) };
        }
    }
    unsafe { parse_number_bounded_sink(bytes, pos, end_bound, ReturnF64) }
}
#[inline(always)]
pub(crate) unsafe fn parse_number_into_tape_fast(
    bytes: &[u8],
    pos: usize,
    wp: *mut u64,
) -> Result<*mut u64, &'static str> {
    parse_number_ptr_sink::<true, false, _>(bytes, pos, TapeWordSink { wp })
}
#[cold]
#[inline(never)]
pub(crate) unsafe fn parse_number_into_tape_cold(
    bytes: &[u8],
    pos: usize,
    wp: *mut u64,
) -> Result<*mut u64, &'static str> {
    parse_number_ptr_sink::<false, false, _>(bytes, pos, TapeWordSink { wp })
}
#[inline(always)]
pub(crate) unsafe fn parse_number_f64_fast(bytes: &[u8], pos: usize) -> Result<f64, &'static str> {
    parse_number_ptr_sink::<true, false, _>(bytes, pos, ReturnF64)
}
#[cold]
#[inline(never)]
pub(crate) unsafe fn parse_number_f64_cold(bytes: &[u8], pos: usize) -> Result<f64, &'static str> {
    parse_number_ptr_sink::<false, false, _>(bytes, pos, ReturnF64)
}
#[inline(always)]
unsafe fn scan_digits_swar(mut p: *const u8, bytes_end: *const u8, i: &mut u64) -> *const u8 {
    unsafe {
        while (bytes_end as usize).wrapping_sub(p as usize) >= 8 {
            let v8 = u64::from_le((p as *const u64).read_unaligned());
            let non = mark_non_digits(v8);
            if non == 0 {
                *i = (*i)
                    .wrapping_mul(100_000_000)
                    .wrapping_add(parse_eight_digits_swar_u64(v8));
                p = p.add(8);
            } else {
                let dc = (non.trailing_zeros() >> 3) as usize;
                if dc > 0 {
                    let tail = parse_eight_digits_swar_u64(v8 << (64 - 8 * dc));
                    let mul10 = *POW10_U64.get_unchecked(dc);
                    *i = (*i).wrapping_mul(mul10).wrapping_add(tail);
                    p = p.add(dc);
                }
                return p;
            }
        }
        eat_digits_scalar(p, bytes_end, i)
    }
}
#[inline(always)]
fn parse_number_ptr_sink<const BOUNDED: bool, const EXACT: bool, S: NumberSink>(
    bytes: &[u8],
    pos: usize,
    sink: S,
) -> Result<S::Out, &'static str> {
    let total_len = bytes.len();
    if EXACT && pos >= total_len {
        return Err("Incomplete number");
    }
    if !BOUNDED && !EXACT && pos + 24 > total_len {
        let mut end = pos + 1;
        while end < total_len && !IS_STRUCTURAL_OR_WS[bytes[end] as usize] {
            end += 1;
        }
        return parse_number_ptr_sink::<false, true, S>(&bytes[pos..end], 0, sink);
    }
    unsafe {
        let (base, bytes_end) = (bytes.as_ptr(), bytes.as_ptr().add(total_len));
        let src = base.add(pos);
        let neg = *src == b'-';
        let mut p = src.add(usize::from(neg));
        if EXACT && p >= bytes_end {
            return Err("Incomplete number");
        }
        let start_digits = p;
        let (mut i, int_digits, lead_zero) = {
            let d0 = (*p).wrapping_sub(b'0');
            if d0 > 9 {
                return Err("Invalid number");
            }
            p = p.add(1);
            let mut val = u64::from(d0);
            if BOUNDED || p < bytes_end {
                let d1 = (*p).wrapping_sub(b'0');
                if d1 <= 9 {
                    if d0 == 0 {
                        return Err("Leading zero not allowed");
                    }
                    val = val * 10 + u64::from(d1);
                    p = p.add(1);
                    if BOUNDED || p < bytes_end {
                        let d2 = (*p).wrapping_sub(b'0');
                        if d2 <= 9 {
                            val = val * 10 + u64::from(d2);
                            p = p.add(1);
                            if BOUNDED || p < bytes_end {
                                let d3 = (*p).wrapping_sub(b'0');
                                if d3 <= 9 {
                                    val = val * 10 + u64::from(d3);
                                    p = scan_digits_swar(p.add(1), bytes_end, &mut val);
                                }
                            }
                        }
                    }
                }
            }
            (val, p.offset_from(start_digits) as usize, d0 == 0)
        };
        let (mut is_float, mut frac_digits) = (false, 0i64);
        if (BOUNDED || p < bytes_end) && *p == b'.' {
            is_float = true;
            p = p.add(1);
            let frac_start = p;
            if !BOUNDED && (bytes_end as usize).wrapping_sub(p as usize) < 8 {
                p = eat_digits_scalar(p, bytes_end, &mut i);
                if p == frac_start {
                    return Err("Expected digits after decimal point");
                }
            } else {
                let v8 = u64::from_le((p as *const u64).read_unaligned());
                let non = mark_non_digits(v8);
                if non != 0 {
                    let dc = (non.trailing_zeros() >> 3) as usize;
                    if dc == 0 {
                        return Err("Expected digits after decimal point");
                    }
                    let tail = parse_eight_digits_swar_u64(v8 << (64 - 8 * dc));
                    i = i
                        .wrapping_mul(*POW10_U64.get_unchecked(dc))
                        .wrapping_add(tail);
                    p = p.add(dc);
                } else {
                    i = i
                        .wrapping_mul(100_000_000)
                        .wrapping_add(parse_eight_digits_swar_u64(v8));
                    if BOUNDED || (bytes_end as usize).wrapping_sub(p as usize) >= 16 {
                        let v8_2 = u64::from_le((p.add(8) as *const u64).read_unaligned());
                        let non2 = mark_non_digits(v8_2);
                        if non2 != 0 {
                            let dc2 = (non2.trailing_zeros() >> 3) as usize;
                            if dc2 > 0 {
                                let tail2 = parse_eight_digits_swar_u64(v8_2 << (64 - 8 * dc2));
                                i = i
                                    .wrapping_mul(*POW10_U64.get_unchecked(dc2))
                                    .wrapping_add(tail2);
                            }
                            p = p.add(8 + dc2);
                        } else {
                            i = i
                                .wrapping_mul(100_000_000)
                                .wrapping_add(parse_eight_digits_swar_u64(v8_2));
                            p = scan_digits_swar(p.add(16), bytes_end, &mut i);
                        }
                    } else {
                        p = eat_digits_scalar(p.add(8), bytes_end, &mut i);
                    }
                }
            }
            frac_digits = p.offset_from(frac_start) as i64;
            let sig_digits = (int_digits - usize::from(lead_zero)) + (frac_digits as usize);
            if (if EXACT {
                p == bytes_end
            } else {
                (BOUNDED || p < bytes_end) && IS_STRUCTURAL_OR_WS[*p as usize]
            }) && sig_digits <= 19
                && let Some(f) = eisel_lemire_short_frac(i, frac_digits as i32, neg)
            {
                return Ok(sink.emit_f64(f));
            }
        }
        if !is_float
            && int_digits < 19
            && if EXACT {
                p == bytes_end
            } else {
                (BOUNDED || p < bytes_end) && IS_STRUCTURAL_OR_WS[*p as usize]
            }
        {
            return Ok(sink.emit_i64(signed_i64(i, neg)));
        }
        parse_number_slow_tail::<BOUNDED, EXACT, S>(
            bytes,
            pos,
            src,
            bytes_end,
            start_digits,
            p,
            i,
            neg,
            int_digits,
            is_float,
            frac_digits,
            sink,
        )
    }
}
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn parse_number_slow_tail<const BOUNDED: bool, const EXACT: bool, S: NumberSink>(
    bytes: &[u8],
    pos: usize,
    src: *const u8,
    bytes_end: *const u8,
    start_digits: *const u8,
    mut p: *const u8,
    i: u64,
    neg: bool,
    int_digits: usize,
    mut is_float: bool,
    frac_digits: i64,
    sink: S,
) -> Result<S::Out, &'static str> {
    unsafe {
        macro_rules! bail_fallback {
            () => {{
                let num_len = p.offset_from(src) as usize;
                return Ok(
                    sink.emit_number(parse_number_fallback_slice(&bytes[pos..pos + num_len])?)
                );
            }};
        }
        let (mant_end, mant_digits) = (p, int_digits + frac_digits as usize);
        let (mut exp_val, mut exp_clamped) = (0i64, false);
        if (BOUNDED || p < bytes_end) && (*p == b'e' || *p == b'E') {
            is_float = true;
            p = p.add(1);
            let exp_neg = (BOUNDED || p < bytes_end) && (*p == b'-' || *p == b'+') && {
                let n = *p == b'-';
                p = p.add(1);
                n
            };
            let exp_start = p;
            while BOUNDED || p < bytes_end {
                let d = (*p).wrapping_sub(b'0');
                if d > 9 {
                    break;
                }
                if exp_val < 10_000_000 {
                    exp_val = exp_val * 10 + i64::from(d);
                } else {
                    exp_clamped = true;
                }
                p = p.add(1);
            }
            if p == exp_start {
                return Err("Expected digits in exponent");
            }
            if exp_neg {
                exp_val = -exp_val;
            }
        }
        if if EXACT {
            p != bytes_end
        } else {
            (BOUNDED || p < bytes_end) && !IS_STRUCTURAL_OR_WS[*p as usize]
        } {
            return Err("Invalid number");
        }
        if !is_float {
            if int_digits < 19 {
                return Ok(sink.emit_i64(signed_i64(i, neg)));
            }
            if int_digits == 19 {
                if !neg {
                    return Ok(if i <= i64::MAX as u64 {
                        sink.emit_i64(i as i64)
                    } else {
                        sink.emit_u64(i)
                    });
                } else if i <= (i64::MAX as u64) + 1 {
                    return Ok(sink.emit_i64(i.wrapping_neg() as i64));
                }
            } else if int_digits == 20 && !neg && *start_digits == b'1' && i > i64::MAX as u64 {
                return Ok(sink.emit_u64(i));
            }
            bail_fallback!();
        }
        if exp_clamped {
            bail_fallback!();
        }
        if mant_digits > 19 && digits_from_first_nonzero(start_digits, mant_end) > 19 {
            if let Some(f) = try_truncated_19(start_digits, mant_end, exp_val, neg) {
                return Ok(sink.emit_f64(f));
            }
            bail_fallback!();
        }
        let scale = exp_val.saturating_sub(frac_digits);
        if i <= (1u64 << 53) && (-22..=22).contains(&scale) {
            return Ok(sink.emit_f64(clinger_f64(i, scale as i32, neg)));
        }
        if i == 0 {
            return Ok(sink.emit_f64(if neg { -0.0 } else { 0.0 }));
        }
        if (SMALLEST_POWER as i64..=LARGEST_POWER as i64).contains(&scale)
            && let Some(f) = try_eisel_lemire_core(i, scale as i32, neg)
        {
            return Ok(sink.emit_f64(f));
        }
        bail_fallback!();
    }
}
#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::{
        format,
        string::{String, ToString},
        vec::Vec,
    };
    #[inline(always)]
    pub(crate) fn parse_number_fast(bytes: &[u8]) -> Result<Number, &'static str> {
        parse_number_ptr_sink::<false, true, _>(bytes, 0, ReturnNumber)
    }
    fn eq_std(s: &str) {
        match s.parse::<f64>() {
            Ok(std_f) if std_f.is_finite() => {
                assert_eq!(
                    crate::parse_decimal(s).unwrap().to_bits(),
                    std_f.to_bits(),
                    "{s}"
                );
            }
            _ => assert!(crate::parse_decimal(s).is_err(), "expected Err for {s}"),
        }
    }
    #[test]
    fn pow10_bignum_and_division() {
        for (n, &v) in POW10_F64.iter().enumerate() {
            assert_eq!(v, 10u128.pow(n as u32) as f64, "10^{n}");
        }
        for (s, want) in [
            ("1.0", 1.0f64),
            ("0.1", 0.1),
            ("0.07", 0.07),
            ("1e-3", 0.001),
            ("1e308", 1e308),
            ("5e-324", 5e-324),
        ] {
            assert_eq!(crate::parse_decimal(s).unwrap().to_bits(), want.to_bits());
        }
        for bad in ["+1", ".5", "1.", "01", "1e400", "inf", "NaN"] {
            assert!(crate::parse_decimal(bad).is_err(), "accepted {bad}");
            assert!(
                parse_number_fast(bad.as_bytes()).is_err(),
                "fast accepted {bad}"
            );
        }
    }
    #[test]
    fn scaling_extremes_and_truncated_ties() {
        eq_std("-0");
        const CASES: &[&str] = &[
            "1",
            "0",
            "-0.0",
            "3.14159",
            "1e23",
            "1e22",
            "1e-22",
            "1e-23",
            "1.5e300",
            "1e-300",
            "2.2250738585072014e-308",
            "5e-324",
            "9.999999999999999e22",
            "1.7976931348623157e308",
            "4.9e-324",
            "123456789012345678",
            "9007199254740991e15",
        ];
        for s in CASES {
            eq_std(s);
            assert_eq!(
                parse_number_fast(s.as_bytes()).unwrap().as_f64().to_bits(),
                s.parse::<f64>().unwrap().to_bits(),
                "fast {s}"
            );
        }
        assert!(crate::parse_decimal("1e309").is_err());
        let mut odd = (1u128 << 53) + 1;
        while !odd.is_multiple_of(25) {
            odd += 2;
        }
        let mut p = odd.to_string();
        for _ in 0..77 {
            let (mut d, mut c, mut out) = (
                p.bytes().map(|b| b - b'0').collect::<Vec<_>>(),
                0u8,
                String::new(),
            );
            for x in d.iter_mut().rev() {
                let v = *x * 2 + c;
                (*x, c) = (v % 10, v / 10);
            }
            if c > 0 {
                out.push((b'0' + c) as char);
            }
            out.extend(d.into_iter().map(|x| (b'0' + x) as char));
            p = out;
        }
        assert!(p.len() == 40 && p.ends_with("00"));
        eq_std(&p);
        eq_std(&format!("{}1", &p[..p.len() - 1]));
    }
    #[test]
    fn agrees_with_std_over_a_wide_sweep() {
        let (mut state, mut checked) = (0x243F_6A88_85A3_08D3u64, 0u64);
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let gen_mant = |next: &mut dyn FnMut() -> u64| -> u128 {
            (1..1 + (next() % 25) as usize).fold(u128::from(1 + (next() % 9) as u8), |m, _| {
                m * 10 + u128::from((next() % 10) as u8)
            })
        };
        for _ in 0..6_000 {
            let mant = gen_mant(&mut next);
            let mut exp = (next() % 640) as i64 - 320;
            if next() % 2 == 0 {
                exp = -exp;
            }
            let text = format!("{mant}e{exp}");
            for s in [text.clone(), format!("-{text}")] {
                eq_std(&s);
                checked += 1;
            }
        }
        for _ in 0..3_000 {
            eq_std(&format!(
                "{}.{}",
                gen_mant(&mut next),
                10u128.pow(1 + (next() % 25) as u32)
            ));
            checked += 1;
        }
        assert!(checked >= 15_000);
    }
    #[test]
    fn fast_and_ptr_parsers_match_std_and_edge_cases() {
        const INTS: &[(&str, Number)] = &[
            ("0", Number::I64(0)),
            ("-0", Number::I64(0)),
            ("42", Number::I64(42)),
            ("-42", Number::I64(-42)),
            ("9223372036854775807", Number::I64(i64::MAX)),
            ("-9223372036854775808", Number::I64(i64::MIN)),
            (
                "9223372036854775808",
                Number::U64(9_223_372_036_854_775_808),
            ),
            ("18446744073709551615", Number::U64(u64::MAX)),
            ("123456789012345678", Number::I64(123_456_789_012_345_678)),
            (
                "18446744073709551616",
                Number::F64(18_446_744_073_709_551_616.0),
            ),
            (
                "-9223372036854775809",
                Number::F64(-9_223_372_036_854_775_809.0),
            ),
        ];
        for (s, w) in INTS {
            assert_eq!(parse_number_fast(s.as_bytes()).unwrap(), *w, "{s}");
        }
        const FLOATS: &[&str] = &[
            "0.0",
            "-0.0",
            "0.000000000123456789",
            "1.5",
            "-3.141592653589793",
            "2.2250738585072013e-308",
            "2.2250738585072014e-308",
            "5e-324",
            "2.47e-324",
            "1e-324",
            "1.7976931348623157e308",
            "7.2057594037927933e+16",
            "123456789.123456789e10",
            "0e99999999",
            "-0.0e99999999",
        ];
        for s in FLOATS {
            assert_eq!(
                parse_number_fast(s.as_bytes()).unwrap().as_f64().to_bits(),
                s.parse::<f64>().unwrap().to_bits(),
                "{s}"
            );
        }
        for bad in [
            "", "-", "01", "-01", "1.", ".1", "1e", "1e+", "1a", "1e400", "-1e400",
        ] {
            assert!(parse_number_fast(bad.as_bytes()).is_err(), "{bad}");
        }
        const NUMS: &[&str] = &[
            "0",
            "-0",
            "42",
            "-9223372036854775808",
            "9223372036854775807",
            "9223372036854775808",
            "18446744073709551615",
            "18446744073709551616",
            "-9223372036854775809",
            "12345678901234567",
            "-73.63529100000001",
            "45.49850100000001",
            "0.0000000000000000000123456789",
            "3.1415926535897932384626433832795",
            "1e-324",
            "5e-324",
            "1.7976931348623157e308",
            "-0.0e99999999",
            "1e-400",
        ];
        let (mut buf, mut offsets) = (b"[".to_vec(), Vec::new());
        for (idx, s) in NUMS.iter().enumerate() {
            if idx > 0 {
                buf.push(b',');
            }
            offsets.push((buf.len(), *s));
            buf.extend_from_slice(s.as_bytes());
        }
        buf.extend_from_slice(b"]                                        ");
        for &(pos, s) in &offsets {
            assert_eq!(
                parse_number_ptr(&buf, pos).unwrap(),
                parse_number_fast(s.as_bytes()).unwrap()
            );
        }
        for s in NUMS {
            for pad in ["", ",", "]", "   "] {
                assert_eq!(
                    parse_number_ptr(format!("{s}{pad}").as_bytes(), 0).unwrap(),
                    parse_number_fast(s.as_bytes()).unwrap()
                );
            }
        }
        for bad in ["123abc", "1.2.3", "01,", "-,", "1e400,", "1e+,"] {
            assert!(
                parse_number_ptr(format!("{bad}                         ").as_bytes(), 0).is_err(),
                "{bad}"
            );
        }
        assert_eq!(parse_number_ptr(b"1e-10000000 ", 0).unwrap().as_f64(), 0.0);
        assert_eq!(
            parse_number_ptr(b"-0e10000000 ", 0)
                .unwrap()
                .as_f64()
                .to_bits(),
            (-0.0f64).to_bits()
        );
        assert!(parse_number_ptr(b"1e10000000 ", 0).is_err());
    }
    #[test]
    fn eisel_lemire_short_float_fast_path_matches_std_bit_for_bit() {
        let mut cases: Vec<String> = vec![
            "0.0".into(),
            "-0.0".into(),
            "0.000000000000".into(),
            "-0.000000000000".into(),
            "9007199254740991.0".into(),
            "9007199254740992.0".into(),
            "-900719925474099.1".into(),
            "900719925474099.2".into(),
        ];
        // Halfway ties and multiples of 5^k * odd across k = 1..=18
        for k in 1u32..=18 {
            let p5 = 5u128.pow(k);
            for mult in [1u128, 3, 7, 9, 11, (1u128 << 53) - 1, (1u128 << 53) + 1] {
                if let Some(m) = p5.checked_mul(mult)
                    && m < 10u128.pow(19)
                {
                    let s = format!("{m}");
                    let split = s.len().saturating_sub(k as usize);
                    let f = if split == 0 {
                        format!("0.{}{s}", "0".repeat(k as usize - s.len()))
                    } else {
                        format!("{}.{}", &s[..split], &s[split..])
                    };
                    cases.push(format!("-{f}"));
                    cases.push(f);
                }
            }
        }
        // Powers of 2 scaled into decimal fractions
        for shift in 0..56 {
            let m = 1u64 << shift;
            for frac in 1..=6 {
                let s = format!("{m}");
                if s.len() > frac {
                    cases.push(format!("{}.{}", &s[..s.len() - frac], &s[s.len() - frac..]));
                } else {
                    cases.push(format!("0.{}{s}", "0".repeat(frac - s.len())));
                }
            }
        }
        // 10,000+ pseudo-random decimal floats across 1..19 total digits
        let mut rng = 0x517cc1b727220a95u64;
        for _ in 0..10_500 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let total_digits = ((rng % 19) + 1) as usize;
            let pow_cap = POW10_U64[total_digits.min(19)].min(u64::MAX / 2);
            let m = rng % pow_cap.max(10);
            let frac = (((rng >> 20) as usize) % total_digits).max(1);
            let s = format!("{m}");
            let neg = (rng & 1) != 0;
            let txt = if s.len() > frac {
                format!("{}.{}", &s[..s.len() - frac], &s[s.len() - frac..])
            } else {
                format!("0.{}{s}", "0".repeat(frac - s.len()))
            };
            cases.push(if neg { format!("-{txt}") } else { txt });
        }
        for s in &cases {
            let want = s.parse::<f64>().unwrap().to_bits();
            let padded = format!("{s},         ");
            let bounded = parse_number_ptr_bounded(padded.as_bytes(), 0, s.len())
                .unwrap()
                .as_f64()
                .to_bits();
            assert_eq!(bounded, want, "bounded mismatch on {s}");
        }
        // 20-40 digit floats (truncated Eisel-Lemire + tie fallback parity)
        for digits in 20..=40usize {
            let mut body = String::with_capacity(digits + 2);
            body.push(char::from(b'1' + (digits as u8 % 9)));
            body.push('.');
            for k in 1..digits {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                body.push(char::from(b'0' + (rng % 10) as u8));
                let _ = k;
            }
            for suffix in ["", "e-12", "e18", "e-150", "e200"] {
                let s = if (digits & 1) == 0 {
                    format!("-{body}{suffix}")
                } else {
                    format!("{body}{suffix}")
                };
                let want = s.parse::<f64>().unwrap().to_bits();
                let padded = format!("{s},         ");
                let bounded = parse_number_ptr_bounded(padded.as_bytes(), 0, s.len())
                    .unwrap()
                    .as_f64()
                    .to_bits();
                assert_eq!(bounded, want, "20-40 digit bounded mismatch on {s}");
                assert_eq!(
                    crate::parse_decimal(&s).unwrap().to_bits(),
                    want,
                    "20-40 digit parse_decimal mismatch on {s}"
                );
            }
        }
    }
    #[test]
    fn swar_int_frac_short_inputs_and_errors() {
        // Lengths 1..=9 (alternating 2/3 digits like canada.json & 9-digit IDs like citm_catalog)
        let mut s = String::new();
        for len in 1..=10usize {
            s.clear();
            for d in 1..=len {
                s.push(char::from(b'0' + (d % 10) as u8));
            }
            let want: i64 = s.parse().unwrap();
            let padded = format!("{s},        ");
            assert_eq!(
                parse_number_ptr_bounded(padded.as_bytes(), 0, s.len()).unwrap(),
                Number::I64(want),
                "bounded int len={len}"
            );
            assert_eq!(
                parse_number_fast(s.as_bytes()).unwrap(),
                Number::I64(want),
                "exact short int len={len}"
            );
            let neg = format!("-{s}");
            let neg_pad = format!("{neg},        ");
            assert_eq!(
                parse_number_ptr_bounded(neg_pad.as_bytes(), 0, neg.len()).unwrap(),
                Number::I64(-want),
                "bounded neg int len={len}"
            );
            assert_eq!(
                parse_number_fast(neg.as_bytes()).unwrap(),
                Number::I64(-want),
                "exact short neg int len={len}"
            );
        }
        // Fractional lengths 1..=9 (both bounded SWAR and exact < 8-byte paths)
        for flen in 1..=9usize {
            let mut frac = String::new();
            for d in 1..=flen {
                frac.push(char::from(b'0' + ((d * 3) % 10) as u8));
            }
            for int_part in ["0", "-73", "12", "-123", "123456789"] {
                let txt = format!("{int_part}.{frac}");
                let want = txt.parse::<f64>().unwrap().to_bits();
                let padded = format!("{txt},        ");
                assert_eq!(
                    parse_number_ptr_bounded(padded.as_bytes(), 0, txt.len())
                        .unwrap()
                        .as_f64()
                        .to_bits(),
                    want,
                    "bounded float {txt}"
                );
                assert_eq!(
                    parse_number_fast(txt.as_bytes())
                        .unwrap()
                        .as_f64()
                        .to_bits(),
                    want,
                    "exact float {txt}"
                );
            }
        }
        // Short (< 8 total bytes) bounded/unbounded errors & dc == 0 cases
        for bad in ["-", "-a", "a", "1.", "-1.", "1.a", "0.", "12."] {
            assert!(parse_number_fast(bad.as_bytes()).is_err(), "exact {bad}");
            let padded = format!("{bad},        ");
            assert!(
                parse_number_ptr_bounded(padded.as_bytes(), 0, bad.len()).is_err(),
                "bounded {bad}"
            );
        }
    }
}
