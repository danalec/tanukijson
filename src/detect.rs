// SPDX-License-Identifier: AGPL-3.0-only

//! Runtime CPU feature probing via CPUID / XGETBV / aarch64 hwcap, cached in one atomic word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuTier {
    Portable,
    Avx2,
    Znver4,
}
impl CpuTier {
    pub const ALL: [CpuTier; 3] = [CpuTier::Portable, CpuTier::Avx2, CpuTier::Znver4];
    pub const fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Avx2 => "avx2",
            Self::Znver4 => "znver4",
        }
    }
    pub fn parse(word: &str) -> Option<CpuTier> {
        Self::ALL
            .into_iter()
            .find(|&t| word.eq_ignore_ascii_case(t.name()))
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuProfile {
    pub authentic_amd: bool,
    pub family: u32,
    pub v3: bool,
    pub zen_avx512: bool,
}
pub const fn decide_tier(cpu: CpuProfile) -> CpuTier {
    if !cpu.v3 {
        CpuTier::Portable
    } else if cpu.authentic_amd && cpu.family >= 0x19 && cpu.zen_avx512 {
        CpuTier::Znver4
    } else {
        CpuTier::Avx2
    }
}
pub fn probe_profile() -> CpuProfile {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        x86::probe_profile()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
    {
        CpuProfile::default()
    }
}
pub fn cpu_tier() -> CpuTier {
    decide_tier(probe_profile())
}
macro_rules! feature_fn {
    ($($vis:vis fn $name:ident($arch:meta) => $mask:expr;)*) => {$(
        #[inline]
        $vis fn $name() -> bool {
            #[cfg($arch)] { x86::has_all($mask) }
            #[cfg(not($arch))] { false }
        }
    )*};
}
#[inline(always)]
pub(crate) fn features_bits() -> u32 {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        x86::features_bits()
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::features_bits()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64")))]
    {
        0
    }
}
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
pub(crate) const F_AVX512F_MASK: u32 = x86::F_AVX512F;
#[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
pub(crate) const F_AVX512F_MASK: u32 = 0;
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
pub(crate) const F_AVX512BW_MASK: u32 = x86::F_AVX512F | x86::F_AVX512BW;
#[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
pub(crate) const F_AVX512BW_MASK: u32 = 0;
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
pub(crate) const F_AVX2_MASK: u32 = x86::F_AVX2;
#[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
pub(crate) const F_AVX2_MASK: u32 = 0;
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
use x86::*;
feature_fn! {
    pub fn avx2(any(target_arch = "x86_64", target_arch = "x86")) => F_AVX2;
    pub fn avx512f(target_arch = "x86_64") => F_AVX512F;
    pub fn avx512bw(target_arch = "x86_64") => F_AVX512F | F_AVX512BW;
    pub fn avx512vbmi(target_arch = "x86_64") => F_AVX512BW | F_AVX512VBMI;
    pub fn avx512vbmi2(target_arch = "x86_64") => F_AVX512VBMI2;
    pub fn avx512vpopcntdq(target_arch = "x86_64") => F_AVX512BW | F_AVX512VPOPCNTDQ;
    pub fn vpclmulqdq(any(target_arch = "x86_64", target_arch = "x86")) => F_AVX2 | F_VPCLMULQDQ;
    pub fn avx512_vpclmulqdq(target_arch = "x86_64") => F_AVX512BW | F_AVX512DQ_VL | F_VPCLMULQDQ;
    pub fn pclmulqdq(any(target_arch = "x86_64", target_arch = "x86")) => F_PCLMULQDQ;
    pub fn sha(any(target_arch = "x86_64", target_arch = "x86")) => F_SHA;
    pub fn ssse3(any(target_arch = "x86_64", target_arch = "x86")) => F_SSSE3;
    pub fn sse4_1(any(target_arch = "x86_64", target_arch = "x86")) => F_SSE4_1;
    pub fn sse4_2(any(target_arch = "x86_64", target_arch = "x86")) => F_SSE4_2;
    pub fn bmi2_popcnt(any(target_arch = "x86_64", target_arch = "x86")) => F_BMI2_POPCNT;
    pub(crate) fn avx512dq_vl(target_arch = "x86_64") => F_AVX512DQ_VL;
    pub(crate) fn avx512cd_vl(target_arch = "x86_64") => F_AVX512BW | F_AVX512CD;
    pub fn avx512_json(target_arch = "x86_64") => F_AVX512VBMI2 | F_PCLMULQDQ;
    pub fn sse42_json(any(target_arch = "x86_64", target_arch = "x86")) => F_SSSE3 | F_SSE4_1 | F_SSE4_2;
}
#[inline]
pub fn aes() -> bool {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        x86::has_all(F_AES)
    }
    #[cfg(target_arch = "aarch64")]
    {
        arm::has_all(arm::F_ARM_AES)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64")))]
    {
        false
    }
}
#[inline]
pub fn aarch64_pmull() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        arm::has_all(arm::F_ARM_PMULL)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}
#[inline]
pub fn aarch64_crc() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        arm::has_all(arm::F_ARM_CRC)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}
#[cfg(target_arch = "aarch64")]
mod arm {
    use core::sync::atomic::{AtomicU32, Ordering};
    const ARM_INIT: u32 = 1 << 0;
    pub(super) const F_ARM_PMULL: u32 = 1 << 1;
    pub(super) const F_ARM_AES: u32 = 1 << 2;
    pub(super) const F_ARM_CRC: u32 = 1 << 3;
    static ARM_FEATURES: AtomicU32 = AtomicU32::new(0);
    #[cold]
    fn init_arm() -> u32 {
        let mut bits = ARM_INIT;
        #[cfg(feature = "std")]
        {
            if std::arch::is_aarch64_feature_detected!("pmull") {
                bits |= F_ARM_PMULL;
            }
            if std::arch::is_aarch64_feature_detected!("aes") {
                bits |= F_ARM_AES;
            }
            if std::arch::is_aarch64_feature_detected!("crc") {
                bits |= F_ARM_CRC;
            }
        }
        #[cfg(not(feature = "std"))]
        {
            if cfg!(target_feature = "aes") {
                bits |= F_ARM_AES | F_ARM_PMULL;
            }
            if cfg!(target_feature = "crc") {
                bits |= F_ARM_CRC;
            }
        }
        ARM_FEATURES.store(bits, Ordering::Relaxed);
        bits
    }
    #[inline(always)]
    pub(super) fn features_bits() -> u32 {
        let f = ARM_FEATURES.load(Ordering::Relaxed);
        if (f & ARM_INIT) == 0 {
            return init_arm();
        }
        f
    }
    #[inline(always)]
    pub(super) fn has_all(mask: u32) -> bool {
        (features_bits() & mask) == mask
    }
}
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
mod x86 {
    #[cfg(not(miri))]
    use crate::x86_arch::{__cpuid, __cpuid_count, _xgetbv};
    use core::sync::atomic::{AtomicU32, Ordering};
    const INIT: u32 = 1 << 0;
    pub(super) const F_AVX2: u32 = 1 << 1;
    pub(super) const F_AVX512BW: u32 = 1 << 2;
    pub(super) const F_AVX512VBMI2: u32 = 1 << 3;
    pub(super) const F_PCLMULQDQ: u32 = 1 << 4;
    pub(super) const F_SHA: u32 = 1 << 5;
    pub(super) const F_SSSE3: u32 = 1 << 6;
    pub(super) const F_SSE4_1: u32 = 1 << 7;
    pub(super) const F_SSE4_2: u32 = 1 << 8;
    pub(super) const F_BMI2_POPCNT: u32 = 1 << 9;
    pub(super) const F_AVX512DQ_VL: u32 = 1 << 10;
    pub(super) const F_VPCLMULQDQ: u32 = 1 << 11;
    pub(super) const F_AVX512VBMI: u32 = 1 << 12;
    pub(super) const F_AVX512VPOPCNTDQ: u32 = 1 << 13;
    pub(super) const F_AES: u32 = 1 << 14;
    pub(super) const F_AVX512F: u32 = 1 << 15;
    pub(super) const F_AVX512CD: u32 = 1 << 16;
    static FEATURES: AtomicU32 = AtomicU32::new(0);

    #[derive(Default)]
    struct RawX86Caps {
        max_basic: u32,
        l0_ebx: u32,
        l0_ecx: u32,
        l0_edx: u32,
        l1_eax: u32,
        l1_ecx: u32,
        l7_eax: u32,
        l7_ebx: u32,
        l7_ecx: u32,
        l7_1_eax: u32,
        ext1_ecx: u32,
        xmm_ymm: bool,
        zmm: bool,
    }

    #[cfg(miri)]
    fn read_raw_caps() -> RawX86Caps {
        RawX86Caps::default()
    }

    #[cfg(not(miri))]
    #[allow(unused_unsafe)]
    fn read_raw_caps() -> RawX86Caps {
        let l0 = unsafe { __cpuid(0) };
        let l1 = if l0.eax >= 1 {
            unsafe { __cpuid(1) }
        } else {
            unsafe { core::mem::zeroed() }
        };
        let l7 = if l0.eax >= 7 {
            unsafe { __cpuid_count(7, 0) }
        } else {
            unsafe { core::mem::zeroed() }
        };
        let l7_1_eax = if l0.eax >= 7 && l7.eax >= 1 {
            unsafe { __cpuid_count(7, 1).eax }
        } else {
            0
        };
        let ext0 = unsafe { __cpuid(0x8000_0000) };
        let ext1_ecx = if ext0.eax >= 0x8000_0001 {
            unsafe { __cpuid(0x8000_0001).ecx }
        } else {
            0
        };
        // OSXSAVE (CPUID.1:ECX[27]) guarantees CR4.OSXSAVE == 1 so XGETBV(0) is valid.
        let xcr0 = if (l1.ecx & (1 << 27)) != 0 {
            unsafe { _xgetbv(0) }
        } else {
            0
        };
        let xmm_ymm = (xcr0 & 0x6) == 0x6;
        let zmm = xmm_ymm && (xcr0 & 0xE0) == 0xE0;
        RawX86Caps {
            max_basic: l0.eax,
            l0_ebx: l0.ebx,
            l0_ecx: l0.ecx,
            l0_edx: l0.edx,
            l1_eax: l1.eax,
            l1_ecx: l1.ecx,
            l7_eax: l7.eax,
            l7_ebx: l7.ebx,
            l7_ecx: l7.ecx,
            l7_1_eax,
            ext1_ecx,
            xmm_ymm,
            zmm,
        }
    }

    #[cold]
    fn init_features() -> u32 {
        let c = read_raw_caps();
        let _ = (c.max_basic, c.l7_eax);
        let bit = |w: u32, b: u32| (w & (1u32 << b)) != 0;
        let pclmulqdq = bit(c.l1_ecx, 1);
        let ssse3 = bit(c.l1_ecx, 9);
        let sse4_1 = bit(c.l1_ecx, 19);
        let sse4_2 = bit(c.l1_ecx, 20);
        let popcnt = bit(c.l1_ecx, 23);
        let aes = bit(c.l1_ecx, 25);
        let avx = c.xmm_ymm && bit(c.l1_ecx, 28);
        let bmi1 = bit(c.l7_ebx, 3);
        let avx2 = avx && bit(c.l7_ebx, 5);
        let bmi2 = bit(c.l7_ebx, 8);
        let sha = bit(c.l7_ebx, 29);
        let lzcnt = bit(c.ext1_ecx, 5);
        let bmi2_pop = popcnt && bmi1 && bmi2 && lzcnt;

        let avx512f = c.zmm && bit(c.l7_ebx, 16);
        let avx512dq = avx512f && bit(c.l7_ebx, 17);
        let avx512cd = avx512f && bit(c.l7_ebx, 28);
        let avx512bw = avx512f && bit(c.l7_ebx, 30);
        let avx512vl = avx512f && bit(c.l7_ebx, 31);
        let avx512vbmi = avx512bw && bit(c.l7_ecx, 1);
        let avx512vbmi2 = avx512bw && bit(c.l7_ecx, 6);
        let vpclmulqdq = avx2 && pclmulqdq && bit(c.l7_ecx, 9);
        let avx512vpopcntdq = avx512bw && bit(c.l7_ecx, 14);

        let mut bits = INIT;
        for (cond, flag) in [
            (pclmulqdq, F_PCLMULQDQ),
            (ssse3, F_SSSE3),
            (sse4_1, F_SSE4_1),
            (sse4_2, F_SSE4_2),
            (aes, F_AES),
            (sha, F_SHA),
            (avx2, F_AVX2),
            (bmi2_pop, F_BMI2_POPCNT),
            (avx512f, F_AVX512F),
            (avx512bw && avx512vl, F_AVX512BW),
            (
                avx512bw && avx512vl && bmi2_pop && avx512vbmi2,
                F_AVX512VBMI2,
            ),
            (avx512bw && avx512vl && avx512dq, F_AVX512DQ_VL),
            (vpclmulqdq, F_VPCLMULQDQ),
            (avx512vbmi, F_AVX512VBMI),
            (avx512vpopcntdq, F_AVX512VPOPCNTDQ),
            (avx512bw && avx512vl && avx512cd, F_AVX512CD),
        ] {
            if cond {
                bits |= flag;
            }
        }
        FEATURES.store(bits, Ordering::Relaxed);
        bits
    }
    #[inline(always)]
    pub(super) fn features_bits() -> u32 {
        let mut f = FEATURES.load(Ordering::Relaxed);
        if (f & INIT) == 0 {
            f = init_features();
        }
        f
    }
    #[inline(always)]
    pub(super) fn has_all(mask: u32) -> bool {
        (features_bits() & mask) == mask
    }
    pub(super) fn probe_profile() -> super::CpuProfile {
        let c = read_raw_caps();
        let bit = |w: u32, b: u32| (w & (1u32 << b)) != 0;
        let bf = (c.l1_eax >> 8) & 0xF;
        let avx = c.xmm_ymm && bit(c.l1_ecx, 28);
        let avx512f = c.zmm && bit(c.l7_ebx, 16);
        super::CpuProfile {
            authentic_amd: c.l0_ebx == 0x6874_7541
                && c.l0_edx == 0x6974_6e65
                && c.l0_ecx == 0x444d_4163,
            family: if bf == 0xF {
                bf + ((c.l1_eax >> 20) & 0xFF)
            } else {
                bf
            },
            v3: bit(c.l1_ecx, 9)
                && bit(c.l1_ecx, 19)
                && bit(c.l1_ecx, 20)
                && bit(c.l1_ecx, 23)
                && (c.xmm_ymm && bit(c.l1_ecx, 12))
                && bit(c.l1_ecx, 22)
                && (c.xmm_ymm && bit(c.l1_ecx, 29))
                && bit(c.l1_ecx, 26)
                && avx
                && bit(c.l7_ebx, 3)
                && (avx && bit(c.l7_ebx, 5))
                && bit(c.l7_ebx, 8)
                && bit(c.ext1_ecx, 5),
            zen_avx512: avx512f
                && bit(c.l7_ebx, 17)
                && bit(c.l7_ebx, 28)
                && bit(c.l7_ebx, 30)
                && bit(c.l7_ebx, 31)
                && bit(c.l7_ecx, 1)
                && bit(c.l7_ecx, 6)
                && bit(c.l7_ebx, 21)
                && bit(c.l7_ecx, 11)
                && bit(c.l7_ecx, 12)
                && bit(c.l7_ecx, 14)
                && bit(c.l7_1_eax, 5),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn probes_and_tier_selection() {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        {
            use std::is_x86_feature_detected as d;
            assert_eq!(
                (avx2(), pclmulqdq(), sha(), ssse3(), sse4_1(), sse4_2()),
                (
                    d!("avx2"),
                    d!("pclmulqdq"),
                    d!("sha"),
                    d!("ssse3"),
                    d!("sse4.1"),
                    d!("sse4.2")
                )
            );
            #[cfg(target_arch = "x86_64")]
            {
                assert_eq!(avx512bw(), d!("avx512bw"));
                assert_eq!(
                    avx512vbmi2(),
                    d!("avx512vbmi2") && d!("avx512bw") && d!("avx512vl")
                );
                assert_eq!(
                    avx512dq_vl(),
                    d!("avx512dq") && d!("avx512bw") && d!("avx512vl")
                );
                assert_eq!(
                    probe_profile().v3,
                    d!("ssse3")
                        && d!("sse4.1")
                        && d!("sse4.2")
                        && d!("popcnt")
                        && d!("fma")
                        && d!("movbe")
                        && d!("f16c")
                        && d!("xsave")
                        && d!("avx")
                        && d!("bmi1")
                        && d!("avx2")
                        && d!("bmi2")
                        && d!("lzcnt")
                );
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
        for f in [
            avx2,
            avx512bw,
            avx512vbmi2,
            avx512_json,
            pclmulqdq,
            sha,
            ssse3,
            sse4_1,
            sse4_2,
            sse42_json,
        ] {
            assert!(!f());
        }
        [avx2, avx512bw, sha, ssse3, sse4_1, sse4_2]
            .iter()
            .for_each(|f| assert_eq!(f(), f()));
        for (amd, fam, v3, z, want) in [
            (true, 0x19, true, true, CpuTier::Znver4),
            (false, 0x06, true, true, CpuTier::Avx2),
            (true, 0x19, false, true, CpuTier::Portable),
        ] {
            assert_eq!(
                decide_tier(CpuProfile {
                    authentic_amd: amd,
                    family: fam,
                    v3,
                    zen_avx512: z
                }),
                want
            );
        }
        assert_eq!(
            (CpuTier::parse("ZnVeR4"), CpuTier::parse("unknown")),
            (Some(CpuTier::Znver4), None)
        );
    }
}
