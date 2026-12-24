// SPDX-License-Identifier: AGPL-3.0-only

//! Tests for the structural scanner: oracle parity across scalar, SWAR, AVX2, SSE4.2, and AVX-512.
use super::*;
use crate::fuzzkit::Rng;
use std::{format, string::String, vec, vec::Vec};
fn is_punct_or_ws(b: u8) -> bool {
    matches!(
        b,
        b' ' | b'\t' | b'\n' | b'\r' | b'{' | b'}' | b'[' | b']' | b':' | b','
    )
}
impl BitSet {
    fn set(&mut self, i: usize) {
        self.words[i / 64] |= 1u64 << (i % 64);
        self.any = true;
    }
}
fn oracle(bytes: &[u8]) -> StructuralIndex {
    let (mut st, mut qt, mut in_str, mut run) = (
        BitSet::with_len(bytes.len()),
        BitSet::with_len(bytes.len()),
        false,
        0usize,
    );
    for (i, &b) in bytes.iter().enumerate() {
        let esc = run % 2 == 1;
        match b {
            b'"' => {
                run = 0;
                if !esc {
                    qt.set(i);
                    st.set(i);
                    in_str = !in_str;
                }
            }
            b'\\' => run += 1,
            _ => {
                run = 0;
                if !in_str && is_punct_or_ws(b) {
                    st.set(i);
                }
            }
        }
    }
    StructuralIndex {
        structural: st,
        quote: qt,
        len: bytes.len(),
        end_in_string: in_str,
    }
}
#[test]
fn cpuid_detection_matches_the_std_macro() {
    #[cfg(target_arch = "x86_64")]
    {
        use std::is_x86_feature_detected as det;
        assert_eq!(
            (
                has_avx2(),
                crate::detect::avx2(),
                crate::detect::pclmulqdq(),
                has_avx2_pclmulqdq()
            ),
            (
                det!("avx2"),
                det!("avx2"),
                det!("pclmulqdq"),
                det!("avx2") && det!("pclmulqdq")
            )
        );
    }
    #[cfg(target_arch = "x86_64")]
    assert_eq!(
        (
            has_avx2_pclmulqdq()
                .then(|| unsafe { scan_avx2(b"{}") })
                .is_some(),
            has_avx2_pclmulqdq()
        ),
        (
            has_avx2_pclmulqdq(),
            crate::detect::avx2() && crate::detect::pclmulqdq()
        )
    );
}
fn sketch(input: &[u8]) -> String {
    let s: String = input
        .iter()
        .take(48)
        .map(|&b| {
            if (b' '..=b'~').contains(&b) {
                format!("{}", b as char)
            } else {
                format!("\\x{b:02x}")
            }
        })
        .collect();
    format!(
        "len {} [{s}{}]",
        input.len(),
        if input.len() > 48 { "..." } else { "" }
    )
}
fn assert_same(name: &str, got: &StructuralIndex, want: &StructuralIndex, input: &[u8]) {
    if got != want {
        let diff = (0..want.len).find(|&i| {
            want.structural.contains(i) != got.structural.contains(i)
                || want.quote.contains(i) != got.quote.contains(i)
        });
        panic!(
            "{name} disagrees at {diff:?} ({} vs {}) on {}",
            want.end_in_string,
            got.end_in_string,
            sketch(input)
        );
    }
}
fn assert_agree(input: &[u8]) {
    let want = oracle(input);
    for (nm, got) in [
        ("scan_scalar", scan_scalar(input)),
        ("scan_swar", scan_swar(input)),
        ("scan", scan(input)),
    ] {
        assert_same(nm, &got, &want, input);
    }
    let mut c_sc = CompactIndex::new();
    scan_compact_scalar_into(input, &mut c_sc);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_pclmulqdq() {
            assert_same("scan_avx2", &unsafe { scan_avx2(input) }, &want, input);
            let mut cx = CompactIndex::new();
            unsafe {
                simd::avx2_scan_sink(input, CompactSink::<true, true>::new(&mut cx, input.len()))
            };
            assert_eq!(cx, c_sc, "compact scan_avx2 on {}", sketch(input));
        }
        if has_avx512_json() {
            assert_same("scan_avx512", &unsafe { scan_avx512(input) }, &want, input);
            let mut cx = CompactIndex::new();
            unsafe {
                simd::avx512_scan_sink(input, CompactSink::<true, true>::new(&mut cx, input.len()))
            };
            assert_eq!(cx, c_sc, "compact scan_avx512 on {}", sketch(input));
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    assert_same("scan_neon", &scan_neon(input), &want, input);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    assert_same("scan_wasm", &scan_wasm(input), &want, input);
}
#[test]
fn tables_and_classify16_invariants() {
    for b in 0..=255u8 {
        let exp = match b {
            b'"' => CLASS_QUOTE,
            b'\\' => CLASS_BACKSLASH,
            _ if is_punct_or_ws(b) => CLASS_STRUCTURAL,
            _ => CLASS_OTHER,
        };
        assert_eq!(
            (CLASS_TABLE[b as usize], class_of(b), is_whitespace(b)),
            (exp, exp, matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
        );
    }
    let rb = rect_bytes((
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ));
    assert!(
        rb[b' ' as usize] != 0
            && rb
                .iter()
                .enumerate()
                .all(|(i, &v)| (i == b' ' as usize) == (v != 0))
    );
    assert_eq!(
        (
            CLASS_BACKSLASH & CLASS_STRUCTURAL,
            CLASS_BACKSLASH & CLASS_QUOTE
        ),
        (0b01, 0b10)
    );
    let w = [
        b'{', b'"', b'a', b'\\', b'"', b'b', b':', 0x20, 0x09, 0x0A, 0x0D, 0x2C, 0x5B, 0x5D, 0xC3,
        0xA9,
    ];
    let g = classify16(&w);
    for (i, &b) in w.iter().enumerate() {
        assert_eq!(
            (
                ((g.code >> (2 * i)) & 0b11) as u8,
                (g.whitespace >> i) & 1 == 1,
                (g.backslash >> i) & 1 == 1
            ),
            (CLASS_TABLE[b as usize], is_whitespace(b), b == b'\\')
        );
    }
    assert_eq!(g.code >> 30, 0);
}
#[cfg(target_arch = "x86_64")]
#[test]
fn classify16_avx2_and_clmul_match_reference() {
    for off in 0..16usize {
        for val in 0..=255u8 {
            let mut w = [b'.'; 16];
            w[off] = val;
            assert_eq!(classify16_avx2(&w), classify16(&w));
        }
    }
    for base in (0..=240u16).step_by(16) {
        let w: [u8; 16] = core::array::from_fn(|i| (base as u8).wrapping_add(i as u8));
        assert_eq!(classify16_avx2(&w), classify16(&w));
    }
    if has_avx2_pclmulqdq() {
        let mut rng = Rng::new(0xC1E5_5EED_0000_0001);
        for x in [
            0,
            1,
            u64::MAX,
            1 << 63,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
        ]
        .into_iter()
        .chain((0..2000).map(|_| rng.next_u64()))
        {
            assert_eq!(unsafe { prefix_xor_clmul(x) }, prefix_xor(x));
        }
    }
}
#[test]
fn prefix_xor_is_an_inclusive_prefix_parity() {
    let mut rng = Rng::new(0x5EED_1234_ABCD_0001);
    for x in (0..1000).map(|_| rng.next_u64()) {
        let g = prefix_xor(x);
        (0..64usize).for_each(|i| {
            assert_eq!(
                (g >> i) & 1,
                (x & u64::MAX >> (63 - i)).count_ones() as u64 & 1
            )
        });
    }
    assert_eq!(
        (prefix_xor(0), prefix_xor(1), prefix_xor(1 << 63)),
        (0, u64::MAX, 0x8000_0000_0000_0000)
    );
}
#[test]
fn core_documents_escapes_and_utf8() {
    let sp = |g: &StructuralIndex| g.structural_positions().collect::<Vec<_>>();
    let qp = |g: &StructuralIndex| g.quote_positions().collect::<Vec<_>>();
    for case in [
        &b""[..],
        b"null",
        b"{}",
        b"[]",
        b"1",
        b"  \t\r\n ",
        b"{\"a\":1}",
        b"{\"a\":[1,2,3],\"b\":{\"c\":null}}",
        b"[[[[[[]]]]]]",
        b"\"\"",
        b"\"\"\"\"",
        b"\"a\"\"b\"",
        b"[1,2,3]",
        b"-1.5e+10",
        br#"{"k":"v"}"#,
        b"\"\\\"",
        b"\"\\\\\"",
        b"\"a\\\\\"",
        b"\"a\\\"",
        b"{\"\":\"\"}",
        br#"{"": "v", "": [""  ,  ""]}"#,
    ] {
        assert_agree(case);
    }
    let small = scan_scalar(br#"{"a":"b"}"#);
    assert_eq!(
        (sp(&small), qp(&small), small.end_in_string),
        (vec![0, 1, 3, 4, 5, 7, 8], vec![1, 3, 5, 7], false)
    );
    for (inp, st, q) in [
        (&b"\\\" "[..], &[2][..], &[][..]),
        (b"\\\"\"", &[2], &[2]),
        (b"\\\"{}", &[2, 3], &[]),
        (b"{}\\\"", &[0, 1], &[]),
    ] {
        let got = scan_scalar(inp);
        assert_eq!((sp(&got).as_slice(), qp(&got).as_slice()), (st, q));
    }
    assert_eq!(
        (
            qp(&scan_scalar(b"\\\\\"")),
            scan_scalar(b"\\\\\"").end_in_string
        ),
        (vec![2], true)
    );
    for run in 0..=17usize {
        let mut inp = vec![b'"'];
        inp.extend(core::iter::repeat_n(b'\\', run));
        inp.extend_from_slice(b"\",}");
        let got = scan_scalar(&inp);
        assert_eq!(
            (got.end_in_string, got.quote.count_ones()),
            (run % 2 == 1, 1 + usize::from(run % 2 == 0))
        );
    }
    for (inp, want) in [
        (&b"\""[..], true),
        (b"{\"a\":\"bc\\", true),
        (b"\"\\", true),
        (b"\"a\\\"b", true),
        (b"{", false),
        (b"\\\\\\[\\\\", false),
        (b"{\"a\":1,\"b\":", false),
    ] {
        assert_eq!(scan_scalar(inp).end_in_string, want);
    }
    let ug = scan_scalar("{\"k\":\"héllo€😀\",\"é\":1}".as_bytes());
    assert!(
        "{\"k\":\"héllo€😀\",\"é\":1}"
            .as_bytes()
            .iter()
            .enumerate()
            .all(|(i, &b)| b < 0x80 || !ug.structural.contains(i))
    );
    assert_eq!(sp(&scan_scalar("{€:1}".as_bytes())), [0, 4, 6]);
    for b in 0x80..=0xFFu8 {
        [vec![b], vec![b'"', b, b'"'], vec![b'"', b'\\', b, b'"']]
            .iter()
            .for_each(|v| assert_agree(v));
    }
    for n in 0..=9usize {
        let g = scan_scalar(&vec![b'"'; n]);
        assert_eq!((g.quote.count_ones(), g.end_in_string), (n, n % 2 == 1));
    }
}
const INTERESTING: &[u8] = &[
    b'"', b'\\', b'{', b'}', b'[', b']', b':', b',', b' ', b'\t', b'\n', b'\r', 0x21, 0x2A, 0x23,
    0x7E, 0x80, 0xC3, 0xA9, 0xFF, 0x00, 0x1F, 0x30, 0x40,
];
#[test]
fn boundaries_utf8_split_and_long_strings() {
    let mut long = Vec::from(&b"{\"key\":\""[..]);
    long.resize(long.len() + 5000, b'x');
    long.extend_from_slice(b"\",\"k2\":[1,2,{\"a\":\"b\"}]}");
    let gl = scan(&long);
    assert_agree(&long);
    assert!(
        !gl.end_in_string
            && (8..5008).all(|i| !gl.structural.contains(i))
            && gl.structural.contains(7)
    );
    let mut esc = Vec::from(&b"["[..]);
    (0..600).for_each(|_| esc.extend_from_slice(b"\\\""));
    esc.push(b']');
    assert_agree(&esc);
    let mut buf = vec![b'x'; 192];
    for off in [
        0usize, 1, 15, 31, 62, 63, 64, 65, 126, 127, 128, 129, 190, 191,
    ] {
        for &b in INTERESTING {
            for mode in 0..3 {
                buf.fill(b'x');
                if mode >= 1 {
                    buf[0] = b'"';
                }
                if mode == 2 && off >= 1 {
                    buf[off - 1] = b'"';
                }
                buf[off] = b;
                assert_agree(&buf);
            }
        }
        for run in 0..=5usize {
            if off + run < 190 {
                buf.fill(b'x');
                buf[off..off + run].fill(b'\\');
                buf[off + run] = b'"';
                assert_agree(&buf);
            }
        }
    }
    for len in [0usize, 1, 2, 63, 64, 65, 127, 128, 129, 191, 192, 193] {
        for pat in [&b"{"[..], b"\"", b"\\", b"{\"a\":\"b\\\"c\"}"] {
            assert_agree(&pat.iter().copied().cycle().take(len).collect::<Vec<u8>>());
        }
    }
    let mut sp = vec![b'"'; 61];
    sp.extend_from_slice("é€".as_bytes());
    sp.extend_from_slice(b"\",}");
    assert_agree(&sp);
    assert_eq!(
        scan(&sp).quote_positions().collect::<Vec<_>>(),
        (0..=60).chain([66]).collect::<Vec<_>>()
    );
}
#[test]
fn byte_sweep_and_randomized_oracle_checks() {
    assert_agree(&(0..=255u8).collect::<Vec<u8>>());
    for b in 0..=255u8 {
        for ctx in [
            vec![b],
            vec![b'"', b, b'"'],
            vec![b'"', b'\\', b, b'"'],
            vec![b'"', b'\\', b'\\', b, b'"'],
            vec![b'{', b, b':', b, b'}'],
        ] {
            assert_agree(&ctx);
        }
    }
    let (mut r1, mut r2, mut r3) = (
        Rng::new(0x0A11_CE0F_1CE5_EED0),
        Rng::new(0x00B0_A75E_ED5E_ED02),
        Rng::new(0xC0FF_EE5E_ED5E_ED03),
    );
    for i in 0..290 {
        let len = if i < 140 { i } else { 140 + r1.below(1800) };
        assert_agree(&(0..len).map(|_| r1.byte()).collect::<Vec<_>>());
    }
    for _ in 0..800 {
        let l = r2.below(200);
        assert_agree(
            &(0..l)
                .map(|_| INTERESTING[r2.below(INTERESTING.len())])
                .collect::<Vec<_>>(),
        );
    }
    const TOKENS: &[&str] = &[
        "{",
        "}",
        "[",
        "]",
        ",",
        ":",
        " ",
        "\t",
        "\n",
        "\r",
        "\"",
        "\\",
        "\\\"",
        "\\\\",
        "a",
        "1",
        "true",
        "null",
        "é",
        "😀",
        "\"a\\\"b\"",
    ];
    for _ in 0..800 {
        let mut inp = Vec::new();
        (0..r3.below(40))
            .for_each(|_| inp.extend_from_slice(TOKENS[r3.below(TOKENS.len())].as_bytes()));
        assert_agree(&inp);
    }
}
#[test]
fn bitset_empty_repetition_and_compact_helpers() {
    let e = BitSet::with_len(0);
    assert!(e.is_empty() && e.count_ones() == 0 && !e.contains(0) && e.words().is_empty());
    let (mut s, exp) = (
        BitSet::with_len(200),
        [0usize, 1, 63, 64, 65, 127, 128, 199],
    );
    exp.iter().for_each(|&i| s.set(i));
    assert!(
        !s.is_empty()
            && s.len() == 200
            && s.count_ones() == 8
            && s.iter_set().collect::<Vec<_>>() == exp
    );
    assert!((0..200).all(|i| s.contains(i) == exp.contains(&i)) && !s.contains(200));
    let mut raw =
        br#"{"a":"plain","b":"with\\escape","c":"ctrl\x01","d":{"nested":[1,2,3]},"e":42}"#
            .to_vec();
    let p_ctrl = raw.windows(4).position(|w| w == b"\\x01").unwrap();
    raw[p_ctrl] = 0x01;
    let mut idx = CompactIndex::new();
    scan_compact_into(&raw, &mut idx);
    let oa = raw.windows(3).position(|w| w == br#""a""#).unwrap();
    assert_eq!(
        (
            idx.next_quote_after(oa),
            idx.span_has_backslash(oa + 1, oa + 2)
        ),
        (Some(oa + 2), false)
    );
    assert!(
        idx.has_ctrl_error
            && !idx.has_non_ascii
            && idx.span_first_ctrl(p_ctrl - 2, p_ctrl + 2) == Some(p_ctrl)
    );
    let db = raw.windows(9).position(|w| w == br#"{"nested""#).unwrap();
    let ti = idx.tokens.iter().position(|&t| t as usize == db).unwrap();
    let (close_pos, next_tok) = idx.skip_container_span(ti).unwrap();
    assert_eq!(
        (raw[close_pos], raw[idx.tokens[next_tok] as usize]),
        (b'}', b',')
    );
}
fn assert_all_scan_modes(slice: &[u8]) {
    let (mut sc, mut disp, mut light) = (
        CompactIndex::new(),
        CompactIndex::new(),
        CompactIndex::new(),
    );
    scan_compact_scalar_into(slice, &mut sc);
    scan_compact_into(slice, &mut disp);
    scan_compact_light_into(slice, &mut light);
    assert_eq!(
        (&disp, &light.tokens, light.open_braces.is_empty()),
        (&sc, &sc.tokens, true)
    );
    let (mut bm_sc, mut bm_d) = (CompactBitmasks::new(), CompactBitmasks::new());
    scan_bitmasks_scalar_into(slice, &mut bm_sc);
    scan_bitmasks_into(slice, &mut bm_d);
    assert_eq!(bm_d, bm_sc);
    for scalar in [true, false] {
        let mut tok = CompactIndex::new();
        if scalar {
            scan_tokens_only_scalar_into(slice, &mut tok);
        } else {
            scan_tokens_only_into(slice, &mut tok);
        }
        assert_eq!(
            (
                &tok.tokens,
                tok.has_backslash,
                tok.has_ctrl_error,
                tok.end_in_string
            ),
            (
                &sc.tokens,
                sc.has_backslash,
                sc.has_ctrl_error,
                sc.end_in_string
            )
        );
        assert_eq!(
            unsafe { *tok.tokens.as_ptr().add(tok.tokens.len()) },
            slice.len() as u32
        );
    }
    let (mut sl_sc, mut sl_d) = (SlimBitmasks::new(), SlimBitmasks::new());
    scan_slim_bitmasks_scalar_into(slice, &mut sl_sc);
    scan_slim_bitmasks_into(slice, &mut sl_d);
    assert_eq!(&sl_d, &sl_sc);
    for &p32 in &sc.tokens {
        let p = p32 as usize;
        if matches!(slice[p], b'{' | b'[') {
            assert_eq!(sl_d.matching_close_byte(p), bm_sc.matching_close_byte(p));
        }
    }
}
#[test]
fn scan_modes_agree_across_backends_and_lengths() {
    let mut sample = Vec::new();
    for i in 0..8usize {
        sample.extend_from_slice(format!("{{\"id\":{i},\"text\":\"esc \\\" \\\\\\\\ {i} café\",\"arr\":[1,2,{{\"k\":{i}}},true,null]}},").as_bytes());
    }
    let mut with_ctrl = sample.clone();
    with_ctrl[15] = 0x07;
    for data in [&sample, &with_ctrl] {
        for &len in &[
            0usize,
            1,
            2,
            15,
            16,
            31,
            32,
            63,
            64,
            65,
            127,
            128,
            129,
            192,
            255,
            data.len(),
        ] {
            assert_all_scan_modes(&data[..len]);
        }
    }
}
#[test]
fn scan_non_ascii_positions_in_pair_and_tail() {
    for (total, pos) in [
        (130usize, 10usize),
        (130, 80),
        (150, 140),
        (64, 61),
        (63, 60),
    ] {
        let mut buf = vec![b' '; total];
        buf[0] = b'"';
        buf[total - 1] = b'"';
        buf[pos] = 0xC3;
        buf[pos + 1] = 0xA9;
        assert_all_scan_modes(&buf);
    }
}
#[test]
fn scan_utf8_flags_agree_on_valid_and_invalid_positions() {
    for (total, pos, invalid_byte) in [
        (130usize, 10usize, 0xC3u8),
        (130, 80, 0xFF),
        (130, 63, 0xC3),
        (130, 127, 0xC3),
        (150, 140, 0xC3),
        (150, 149, 0xFF),
        (63, 62, 0xC3),
        (64, 63, 0xC3),
        (128, 127, 0xC3),
    ] {
        let mut buf = vec![b' '; total];
        buf[0] = b'"';
        if pos + 1 < total {
            buf[total - 1] = b'"';
        }
        buf[pos] = invalid_byte;
        assert_all_scan_modes(&buf);

        let (mut sc, mut disp) = (CompactIndex::new(), CompactIndex::new());
        scan_compact_scalar_into(&buf, &mut sc);
        scan_compact_into(&buf, &mut disp);
        assert_eq!(
            (sc.has_non_ascii, sc.utf8_checked, sc.has_utf8_error),
            (true, true, true)
        );
        assert_eq!(
            (disp.has_non_ascii, disp.utf8_checked, disp.has_utf8_error),
            (sc.has_non_ascii, sc.utf8_checked, sc.has_utf8_error)
        );
        assert!(disp.ensure_utf8_valid(&buf).is_err());

        let (mut bm_sc, mut bm_d) = (CompactBitmasks::new(), CompactBitmasks::new());
        scan_bitmasks_scalar_into(&buf, &mut bm_sc);
        scan_bitmasks_into(&buf, &mut bm_d);
        assert_eq!(
            (bm_d.has_non_ascii, bm_d.utf8_checked, bm_d.has_utf8_error),
            (true, true, true)
        );
        assert_eq!(bm_d, bm_sc);

        let mut slim = SlimBitmasks::new();
        scan_slim_bitmasks_bytes_into(&buf, &mut slim);
        assert_eq!(
            (slim.has_non_ascii, slim.utf8_checked, slim.has_utf8_error),
            (true, true, true)
        );
        assert!(slim.ensure_utf8_valid(&buf).is_err());

        let mut tok = CompactIndex::new();
        scan_tokens_only_bytes_into(&buf, &mut tok);
        assert_eq!(
            (tok.has_non_ascii, tok.utf8_checked, tok.has_utf8_error),
            (true, true, true)
        );
        assert!(tok.ensure_utf8_valid(&buf).is_err());
    }
}
#[test]
fn par_stage1_matches_sequential_across_chunk_edge_cases() {
    let mut doc = Vec::with_capacity(620 * 1024);
    for i in 0..8500usize {
        doc.extend_from_slice(
            format!("{{\"id\":{i},\"msg\":\"café \\\"val_{i}\\\" ok\",\"v\":[1,2,3]}},\n")
                .as_bytes(),
        );
    }
    let bs_run = vec![b'\\'; 4200];
    doc.extend_from_slice(b"{\"bs\":\"");
    doc.extend_from_slice(&bs_run);
    doc.extend_from_slice(b"\",\"tail\":99999999}\n");

    let mut seq_slim = SlimBitmasks::new();
    let mut par_slim = SlimBitmasks::new();
    scan_slim_bitmasks_into(&doc, &mut seq_slim);
    scan_slim_bitmasks_par_min(&doc, &mut par_slim, 262_144);
    assert_eq!(par_slim, seq_slim);

    let mut seq_tok = CompactIndex::new();
    let mut par_tok = CompactIndex::new();
    scan_tokens_only_bytes_into(&doc, &mut seq_tok);
    scan_compact_par_min::<false, false, true>(&doc, &mut par_tok, 262_144);
    assert_eq!(
        (
            &par_tok.tokens,
            par_tok.has_backslash,
            par_tok.has_ctrl_error,
            par_tok.has_non_ascii,
            par_tok.end_in_string
        ),
        (
            &seq_tok.tokens,
            seq_tok.has_backslash,
            seq_tok.has_ctrl_error,
            seq_tok.has_non_ascii,
            seq_tok.end_in_string
        )
    );
}
#[test]
#[ignore = "a measurement, not a check"]
fn throughput_probe() {
    let (mut input, mut rng) = (Vec::with_capacity(4 << 20), Rng::new(0x007E_375E_ED5E_ED05));
    while input.len() < (4 << 20) - 64 {
        input.extend_from_slice(
            [&b"{"[..], b"\"", b"key", b":", b","]
                .get(rng.below(8))
                .copied()
                .unwrap_or(b"value"),
        );
    }
    let small = &input[..32 * 1024];
    for (label, slice) in [("32KiB", small), ("4MiB", input.as_slice())] {
        let mb = slice.len() as f64 / (1024.0 * 1024.0);
        let t0 = std::time::Instant::now();
        let mut r = 0u64;
        let mut bm = SlimBitmasks::new();
        while t0.elapsed().as_secs_f64() < 0.3 {
            scan_slim_bitmasks_into(slice, &mut bm);
            r += 1;
        }
        std::eprintln!(
            "  {label} slim_1T  {:8.1} MB/s ({r}x, blocks {})",
            mb * r as f64 / t0.elapsed().as_secs_f64(),
            bm.num_blocks
        );
        let t1 = std::time::Instant::now();
        let mut r1 = 0u64;
        while t1.elapsed().as_secs_f64() < 0.3 {
            scan_slim_bitmasks_par(slice, &mut bm);
            r1 += 1;
        }
        std::eprintln!(
            "  {label} slim_MT  {:8.1} MB/s ({r1}x, blocks {})",
            mb * r1 as f64 / t1.elapsed().as_secs_f64(),
            bm.num_blocks
        );
        let mut idx = CompactIndex::new();
        let t2 = std::time::Instant::now();
        let mut r2 = 0u64;
        while t2.elapsed().as_secs_f64() < 0.3 {
            scan_compact_par::<false, false, false>(slice, &mut idx);
            r2 += 1;
        }
        std::eprintln!(
            "  {label} tok_MT   {:8.1} MB/s ({r2}x, toks {})",
            mb * r2 as f64 / t2.elapsed().as_secs_f64(),
            idx.tokens.len()
        );
    }
}
