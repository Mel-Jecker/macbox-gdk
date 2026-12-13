//! The float shortcuts (`lower::fast_math`, `Options::fast_math`, after
//! staged-copy's `FAST_MATH`). A model of the lowering's minimum, maximum
//! and legacy multiply, with the host's choices left open, gives the same
//! bits with and without each shortcut over edge values; the translation
//! tests show where the shortcuts act and that elsewhere the translation is
//! the one without the switch, byte for byte.

use super::lower::{self, Mac};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{gfx10, io, ir, resource, structure};

// ---- the model ----

const EXP: u32 = 0x7F80_0000;
const SIGN: u32 = 0x8000_0000;
const MAGNITUDE: u32 = 0x7FFF_FFFF;

/// What the host may do where the lowering leaves it a choice: which of two
/// zeros (or two NaNs) its minimum or maximum gives, and whether it reads
/// denormals as zeros and flushes denormal results.
#[derive(Clone, Copy, Debug)]
struct Host {
    first_of_equal: bool,
    ftz: bool,
}

const HOSTS: [Host; 4] = [
    Host { first_of_equal: true, ftz: false },
    Host { first_of_equal: false, ftz: false },
    Host { first_of_equal: true, ftz: true },
    Host { first_of_equal: false, ftz: true },
];

fn is_nan(x: u32) -> bool {
    x & MAGNITUDE > EXP
}

fn ftz(x: u32) -> u32 {
    if x & EXP == 0 { x & SIGN } else { x }
}

impl Host {
    fn input(self, x: u32) -> f32 {
        f32::from_bits(if self.ftz { ftz(x) } else { x })
    }

    /// DXIL's FMax / FMin: the number where one operand is a NaN, the
    /// larger (smaller); of equal ones (two zeros) either.
    fn max_min(self, max: bool, a: u32, b: u32) -> u32 {
        let (x, y) = (self.input(a), self.input(b));
        let (a, b) = (x.to_bits(), y.to_bits());
        match (is_nan(a), is_nan(b)) {
            (true, true) => {
                if self.first_of_equal { a } else { b }
            }
            (true, false) => b,
            (false, true) => a,
            _ if x == y => {
                if self.first_of_equal { a } else { b }
            }
            _ => {
                if (x > y) == max { a } else { b }
            }
        }
    }

    fn mul(self, a: u32, b: u32) -> u32 {
        let r = (self.input(a) * self.input(b)).to_bits();
        if self.ftz { ftz(r) } else { r }
    }
}

/// `Lower::max_min` as it is without the switch.
fn max_min(h: Host, max: bool, a: u32, b: u32) -> u32 {
    let (a, b) = (ftz(a), ftz(b));
    let r = h.max_min(max, a, b);
    if (a | b) & MAGNITUDE == 0 {
        if max { a & b } else { a | b }
    } else {
        r
    }
}

/// `Lower::legacy_mul` as it is without the switch.
fn legacy_mul(h: Host, a: u32, b: u32) -> u32 {
    if a & EXP == 0 || b & EXP == 0 { 0 } else { h.mul(a, b) }
}

/// `Lower::max_min_known` where it applies (`constant`: which operand is a
/// known constant, 0 or 1), the way it writes the result.
fn max_min_known(h: Host, max: bool, a: u32, b: u32, constant: Option<usize>) -> Option<u32> {
    if constant.is_none() {
        return (a == b).then(|| {
            let f = ftz(a);
            h.max_min(max, f, f)
        });
    }
    let k = if constant == Some(1) { b } else { a };
    let other = if constant == Some(1) { a } else { b };
    if k == if max { 0 } else { SIGN } {
        let o = f32::from_bits(other);
        let past = if max { o >= f32::MIN_POSITIVE } else { o <= -f32::MIN_POSITIVE };
        return Some(if past { other } else { k });
    }
    if k & EXP == 0 {
        return None;
    }
    let size = k & MAGNITUDE;
    let beats = (0x0080_0000..=EXP).contains(&size) && (k >> 31 == 0) == max;
    let other = if constant == Some(1) { a } else { b };
    let other = if beats { other } else { ftz(other) };
    Some(if constant == Some(1) { h.max_min(max, other, k) } else { h.max_min(max, k, other) })
}

/// `Lower::legacy_mul_known` where it applies: `constant` as above, `int`
/// whether the other operand is a value converted from an integer.
fn legacy_mul_known(h: Host, a: u32, b: u32, constant: Option<usize>, int: bool) -> Option<u32> {
    let k = constant.map(|c| if c == 1 { b } else { a });
    if k.is_some_and(|k| k & EXP == 0) {
        return Some(0);
    }
    let positive_normal = k.is_some_and(|k| (0x0080_0000..EXP).contains(&k));
    (a == b && constant.is_none() || positive_normal && int).then(|| h.mul(a, b))
}

/// Floats at the edges of the console's float mode: zeros, denormals,
/// the smallest normals, ordinary numbers, the largest, infinities, NaNs.
fn edges() -> Vec<u32> {
    let mut v = vec![
        0x0000_0000, 0x0000_0001, 0x0000_1234, 0x007F_FFFF, 0x0080_0000, 0x0080_0001,
        0x3F00_0000, 0x3F80_0000, 0x4000_0000, 0x3DCC_CCCD, 0x4B80_0000, 0x7F7F_FFFF,
        0x7F80_0000, 0x7FC0_0000, 0x7F80_0001, 0x7FFF_FFFF, 0x1F80_0000, 0x5F80_0000,
    ];
    let negative: Vec<u32> = v.iter().map(|x| x | SIGN).collect();
    v.extend(negative);
    v
}

/// What `v_cvt_f32_u32` / `v_cvt_f32_i32` give.
fn from_ints() -> Vec<u32> {
    let mut v: Vec<u32> = [0u32, 1, 2, 3, 255, 65_535, 65_536, 16_777_217, 0x7FFF_FFFF, u32::MAX]
        .iter()
        .map(|&n| (n as f32).to_bits())
        .collect();
    v.extend([0i32, -1, -2, -255, i32::MIN].iter().map(|&n| (n as f32).to_bits()));
    v
}

/// `Lower::max_min_flushed`: of operands the host finds equal, their bits
/// and-ed (max) or or-ed (min); else the host's result, an operand's own
/// bits (Apple GPUs return them unflushed).
fn max_min_flushed(h: Host, max: bool, a: u32, b: u32) -> u32 {
    let (x, y) = (h.input(a), h.input(b));
    match (is_nan(a), is_nan(b)) {
        (true, _) => b,
        (false, true) => a,
        _ if x == y => if max { a & b } else { a | b },
        _ => if (x > y) == max { a } else { b },
    }
}

#[test]
fn a_minimum_or_maximum_without_denormals_gives_the_same_bits() {
    let operands: Vec<u32> = edges().into_iter().filter(|x| x & EXP != 0 || x & MAGNITUDE == 0).collect();
    for h in HOSTS {
        for max in [false, true] {
            for &a in &operands {
                for &b in &operands {
                    let (got, want) = (max_min_flushed(h, max, a, b), max_min(h, max, a, b));
                    assert!(got == want || is_nan(got) && is_nan(want), "{h:?} max={max} {a:#x} {b:#x}");
                }
            }
        }
    }
}

#[test]
fn a_minimum_or_maximum_on_a_host_reading_denormals_as_zeros_gives_the_same_bits() {
    for h in HOSTS.into_iter().filter(|h| h.ftz) {
        for max in [false, true] {
            for &a in &edges() {
                for &b in &edges() {
                    let (got, want) = (ftz(max_min_flushed(h, max, a, b)), max_min(h, max, a, b));
                    assert!(got == want || is_nan(got) && is_nan(want), "{h:?} max={max} {a:#x} {b:#x}");
                }
            }
        }
    }
}

#[test]
fn a_minimum_or_maximum_with_a_known_operand_gives_the_same_bits() {
    let mut cases = 0;
    for h in HOSTS {
        for max in [false, true] {
            for &a in &edges() {
                if let Some(r) = max_min_known(h, max, a, a, None) {
                    assert_eq!(r, max_min(h, max, a, a), "{h:?} max={max} {a:#x} twice");
                    cases += 1;
                }
                for &b in &edges() {
                    for constant in [0, 1] {
                        if let Some(r) = max_min_known(h, max, a, b, Some(constant)) {
                            let want = max_min(h, max, a, b);
                            assert_eq!(r, want, "{h:?} max={max} {a:#x} {b:#x} constant {constant}");
                            cases += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(cases > 4000, "{cases}");
}

#[test]
fn a_legacy_multiply_with_a_known_operand_gives_the_same_bits() {
    let mut cases = 0;
    let mut operands = edges();
    operands.extend(from_ints());
    for h in HOSTS {
        for &a in &operands {
            if let Some(r) = legacy_mul_known(h, a, a, None, false) {
                assert_eq!(r, legacy_mul(h, a, a), "{h:?} {a:#x} squared");
                cases += 1;
            }
            for &b in &operands {
                for constant in [0, 1] {
                    let int = from_ints().contains(if constant == 1 { &a } else { &b });
                    if let Some(r) = legacy_mul_known(h, a, b, Some(constant), int) {
                        let want = legacy_mul(h, a, b);
                        assert_eq!(r, want, "{h:?} {a:#x} * {b:#x} constant {constant} int {int}");
                        cases += 1;
                    }
                }
            }
        }
    }
    assert!(cases > 1000, "{cases}");
}

/// The model's shortcuts are not all of them: the constant cases do not
/// hold for operands the module notes leave out (so the rules are needed).
#[test]
fn the_rules_left_out_would_change_results() {
    let h = HOSTS[0];
    // A maximum with a negative constant still flushes the other operand.
    let (denormal, minus_one) = (0x0000_0001, 0xBF80_0000);
    assert_ne!(h.max_min(true, denormal, minus_one), max_min(h, true, denormal, minus_one));
    // A legacy multiply by a negative constant of a converted 0 is -0.
    assert_ne!(h.mul(minus_one, 0), legacy_mul(h, minus_one, 0));
    // An infinity times a converted 0 is a NaN, legacy +0.
    assert_ne!(h.mul(0x7F80_0000, 0), legacy_mul(h, 0x7F80_0000, 0));
    // A zero and the other zero: the fix-up decides.
    let host_first = Host { first_of_equal: true, ftz: false };
    assert_ne!(host_first.max_min(true, SIGN, 0), max_min(host_first, true, SIGN, 0));
}

// ---- translations ----

const S_ENDPGM: u32 = 0xBF81_0000;

/// VOP2 `op v<dst>, <src0>, v<src1>`.
const fn vop2(op: u32, dst: u32, src0: u32, src1: u32) -> u32 {
    op << 25 | dst << 17 | src1 << 9 | src0
}

const V_MUL_LEGACY_F32: u32 = 0x07;
const V_MIN_F32: u32 = 0x0F;
const V_MAX_F32: u32 = 0x10;
/// Source operands: VGPR n, the inline floats.
const fn vg(n: u32) -> u32 {
    256 + n
}
const ZERO: u32 = 128;
const HALF: u32 = 240;
const ONE: u32 = 242;
const MINUS_ONE: u32 = 243;
/// `v_cvt_f32_u32 v2, v1`.
const CVT_V2_V1: u32 = 0x7E04_0D01;
/// `v_max_f32 v0, v1, v1 clamp` (VOP3).
const MAX_V1_V1_CLAMP: [u32; 2] = [0xD510_8000, 0x101 | 0x101 << 9];

/// A one-thread compute program that copies four root constants (s0..s3)
/// into v1..v4, runs `body`, and stores v0 to a raw buffer, lowered with
/// `mac`.
fn lowered(body: &[u32], mac: Mac) -> lower::Lowered {
    let mut words = vec![0xBE85_0380, 0xF408_0202, 0xFA00_0000];
    words.extend((0..4u32).map(|i| 0x7E00_0200 | (i + 1) << 17 | i));
    words.extend_from_slice(body);
    words.extend_from_slice(&[0xE070_0000, 0x8002_0000, S_ENDPGM]);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let root = |root, user_data, slot, sgprs| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![root(RootType::Constants, 0, 0, 4), root(RootType::Table, 4, 1, 1)],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15 | 5 << 1,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower::lower(&lower::Parts {
        mac,
        ..lower::Parts::for_test(&native, &p, &st, &io, &res)
    })
    .expect("lowers")
}

fn fast() -> Mac {
    Mac { fast_math: true, ..Mac::default() }
}

/// (instructions without the switch, with it, whether the DXIL differs).
fn compare(body: &[u32]) -> (usize, usize, bool) {
    let (off, on) = (lowered(body, Mac::default()), lowered(body, fast()));
    (off.shape.instructions, on.shape.instructions, off.dxil != on.dxil)
}

#[test]
fn the_test_programs_are_what_their_comments_say() {
    let text = |words: &[u32]| {
        let code: Vec<u8> = words.iter().chain(&[S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
        let insts = gfx10::decode(&code).expect("decodes");
        let n = insts.len() - 1;
        insts[..n].iter().map(|i| i.text(true)).collect::<Vec<_>>().join("\n")
    };
    assert_eq!(text(&[vop2(V_MUL_LEGACY_F32, 0, vg(1), 1)]), "v_mul_legacy_f32 v0, v1, v1");
    assert_eq!(text(&[vop2(V_MAX_F32, 0, ONE, 1)]), "v_max_f32 v0, 1.0, v1");
    assert_eq!(text(&[vop2(V_MIN_F32, 0, MINUS_ONE, 1)]), "v_min_f32 v0, -1.0, v1");
    assert_eq!(text(&[vop2(V_MUL_LEGACY_F32, 0, ZERO, 1)]), "v_mul_legacy_f32 v0, 0, v1");
    assert_eq!(text(&[CVT_V2_V1]), "v_cvt_f32_u32 v2, v1");
    assert_eq!(text(&[vop2(V_MUL_LEGACY_F32, 0, HALF, 2)]), "v_mul_legacy_f32 v0, 0.5, v2");
    assert_eq!(text(&MAX_V1_V1_CLAMP), "v_max_f32 v0, v1, v1 clamp");
}

#[test]
fn known_operands_take_fewer_instructions() {
    for (what, body) in [
        ("legacy square", vec![vop2(V_MUL_LEGACY_F32, 0, vg(1), 1)]),
        ("legacy by 0", vec![vop2(V_MUL_LEGACY_F32, 0, ZERO, 1)]),
        ("0.5 by a converted u32", vec![CVT_V2_V1, vop2(V_MUL_LEGACY_F32, 0, HALF, 2)]),
        ("max with 1.0", vec![vop2(V_MAX_F32, 0, ONE, 1)]),
        ("min with -1.0", vec![vop2(V_MIN_F32, 0, MINUS_ONE, 1)]),
        ("min with 1.0", vec![vop2(V_MIN_F32, 0, ONE, 1)]),
        ("saturate", MAX_V1_V1_CLAMP.to_vec()),
    ] {
        let (off, on, differs) = compare(&body);
        assert!(differs && on < off, "{what}: {off} -> {on}");
    }
    // A maximum with a positive constant also leaves the other operand's
    // flush out; a minimum with one keeps it.
    let (_, max_one, _) = compare(&[vop2(V_MAX_F32, 0, ONE, 1)]);
    let (_, min_one, _) = compare(&[vop2(V_MIN_F32, 0, ONE, 1)]);
    assert!(max_one < min_one, "{max_one} {min_one}");
}

#[test]
fn unknown_operands_translate_as_without_the_switch() {
    for (what, body) in [
        ("legacy", vec![vop2(V_MUL_LEGACY_F32, 0, vg(2), 1)]),
        ("max", vec![vop2(V_MAX_F32, 0, vg(2), 1)]),
        ("min", vec![vop2(V_MIN_F32, 0, vg(2), 1)]),
    ] {
        let (off, on, differs) = compare(&body);
        assert!(!differs && off == on, "{what}: {off} -> {on}");
    }
    // A negative constant times a converted integer (-0 for 0) and a positive
    // constant times an unknown operand keep the zero-override `select` for the
    // variable operand, while dropping only the statically-false zero check on
    // the known-nonzero constant operand.
    for (what, body) in [
        ("-1.0 by a converted u32", vec![CVT_V2_V1, vop2(V_MUL_LEGACY_F32, 0, MINUS_ONE, 2)]),
        ("0.5 by v1", vec![vop2(V_MUL_LEGACY_F32, 0, HALF, 1)]),
    ] {
        let off = lowered(&body, Mac::default());
        let on = lowered(&body, fast());
        assert!(on.shape.instructions < off.shape.instructions, "{what}: {} -> {}", off.shape.instructions, on.shape.instructions);
        // Must still emit a zero-check + select (not collapse to bare fmul).
        let bare = lowered(&[vop2(V_MUL_LEGACY_F32, 0, vg(1), 1)], fast());
        assert!(on.shape.instructions > bare.shape.instructions, "{what} must keep variable zero check");
    }
}

// ---- values known flushed (`Mac::fast_flush`) ----

fn denormal(x: u32) -> bool {
    x & EXP == 0 && x & MAGNITUDE != 0
}

/// What the module notes take as no denormal is none: the flush's result
/// (and the flush of it is itself), a minimum or maximum with or without the
/// shortcuts, a converted integer.
#[test]
fn values_taken_as_flushed_are_no_denormals() {
    for &x in &edges() {
        assert!(!denormal(ftz(x)) && ftz(ftz(x)) == ftz(x), "{x:#x}");
    }
    for &x in &from_ints() {
        assert!(!denormal(x), "{x:#x}");
    }
    for h in HOSTS {
        for max in [false, true] {
            for &a in &edges() {
                for &b in &edges() {
                    let r = max_min(h, max, a, b);
                    assert!(!denormal(r), "{h:?} max={max} {a:#x} {b:#x}: {r:#x}");
                    for constant in [None, Some(0), Some(1)] {
                        if let Some(r) = max_min_known(h, max, a, b, constant) {
                            assert!(!denormal(r), "{h:?} max={max} {a:#x} {b:#x} {constant:?}: {r:#x}");
                        }
                    }
                }
            }
        }
    }
}

const V_MAX3_V1_V2_V3: [u32; 2] = [0xD554_0000, 0x101 | 0x102 << 9 | 0x103 << 18];

fn flush() -> Mac {
    Mac { fast_flush: true, ..Mac::default() }
}

#[test]
fn the_flush_test_programs_are_what_their_comments_say() {
    let text = |words: &[u32]| {
        let code: Vec<u8> = words.iter().chain(&[S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
        let insts = gfx10::decode(&code).expect("decodes");
        let n = insts.len() - 1;
        insts[..n].iter().map(|i| i.text(true)).collect::<Vec<_>>().join("\n")
    };
    assert_eq!(text(&V_MAX3_V1_V2_V3), "v_max3_f32 v0, v1, v2, v3");
    assert_eq!(
        text(&[vop2(V_MAX_F32, 0, ZERO, 1), vop2(V_MIN_F32, 0, ONE, 0)]),
        "v_max_f32 v0, 0, v1\nv_min_f32 v0, 1.0, v0"
    );
}

#[test]
fn values_known_flushed_are_not_flushed_again() {
    let both = Mac { fast_math: true, ..flush() };
    for (what, body) in [
        ("max3", V_MAX3_V1_V2_V3.to_vec()),
        ("min of a max", vec![vop2(V_MAX_F32, 0, ZERO, 1), vop2(V_MIN_F32, 0, ONE, 0)]),
        ("max of a converted u32", vec![CVT_V2_V1, vop2(V_MAX_F32, 0, vg(1), 2)]),
    ] {
        let off = lowered(&body, Mac::default());
        let on = lowered(&body, flush());
        assert!(on.shape.instructions < off.shape.instructions, "{what}: {} -> {}", off.shape.instructions, on.shape.instructions);
        let fast = lowered(&body, fast());
        let all = lowered(&body, both);
        assert!(all.shape.instructions <= fast.shape.instructions.min(on.shape.instructions), "{what}");
    }
    // Nothing known: the host's own reading of denormals (`Lower::daz`).
    let body = [vop2(V_MAX_F32, 0, vg(2), 1)];
    assert!(lowered(&body, flush()).shape.instructions < lowered(&body, Mac::default()).shape.instructions);
}

#[test]
fn daz_and_finite_non_neg_optimize_legacy_mul_omod_and_guarded_writes() {
    let both = Mac { fast_math: true, ..flush() };
    // 1. `v_mul_legacy_f32 v0, v1, v2` under Apple DAZ (`fast_flush`) uses
    //    `fcmp oeq` instead of bitcast + exponent mask on both operands.
    let legacy_unk = [vop2(V_MUL_LEGACY_F32, 0, vg(1), 2)];
    let off = lowered(&legacy_unk, Mac::default());
    let on_flush = lowered(&legacy_unk, flush());
    assert!(
        on_flush.shape.instructions < off.shape.instructions,
        "DAZ legacy_mul should cut instructions: {} -> {}",
        off.shape.instructions,
        on_flush.shape.instructions,
    );

    // 2. `v_mul_legacy_f32 v0, 1.0, v1` skips testing the known-nonzero constant `1.0`.
    let legacy_const = [vop2(V_MUL_LEGACY_F32, 0, ONE, 1)];
    let no_fm = lowered(&legacy_const, flush());
    let with_fm = lowered(&legacy_const, both);
    assert!(
        with_fm.shape.instructions < no_fm.shape.instructions,
        "known-nonzero constant operand should skip its zero check: {} -> {}",
        no_fm.shape.instructions,
        with_fm.shape.instructions,
    );

    // 3. `v_add_f32_e64 v0, v1, v2 clamp` followed by `v_mul_legacy_f32 v0, 1.0, v0`:
    //    `saturate` produces finite non-negative `[+0.0, 1.0]`, so under DAZ +
    //    fast_math the legacy multiply collapses to plain `fmul` with zero checks.
    //    VOP3 `v_add_f32_e64`: 0xD400_0000 | (0x103 << 16) = 0xD503_0000, clmp=bit15.
    let sat_mul = [
        0xD503_8000, // v_add_f32_e64 v0, v1, v2 clamp
        257 | (258 << 9),
        vop2(V_MUL_LEGACY_F32, 0, ONE, 0),
    ];
    let sat_no_fm = lowered(&sat_mul, flush());
    let sat_both = lowered(&sat_mul, both);
    assert!(
        sat_both.shape.instructions + 2 <= sat_no_fm.shape.instructions,
        "saturated * positive-normal legacy_mul should collapse to plain mul: {} -> {}",
        sat_no_fm.shape.instructions,
        sat_both.shape.instructions,
    );

    // 4. `v_add_f32_e64 v0, v1, v2 mul:2` (omod=1): DAZ drops input ftz and
    //    bitcast exponent masking on the scaled product.
    let omod_add = [
        0xD503_0000,
        257 | (258 << 9) | (1 << 27), // omod = 1 (*2)
    ];
    let omod_off = lowered(&omod_add, Mac::default());
    let omod_daz = lowered(&omod_add, flush());
    assert!(
        omod_daz.shape.instructions < omod_off.shape.instructions,
        "DAZ omod should cut instructions: {} -> {}",
        omod_off.shape.instructions,
        omod_daz.shape.instructions,
    );

    // 5. Guarded float write fast path (`write_f_guarded`): predicated
    //    `v_add_f32 v0, v1, v2` after an earlier `v_add_f32 v0, v1, v3` selects
    //    directly in `f32` and stays in `self.floats`.
    //    `v_cmpx_ne_u32 exec, 0, v1` = 0x7D9A_0280 (VOPC v_cmpx_ne_u32 s=0(128), v1).
    let guarded = [
        vop2(0x03, 0, vg(1), 3),          // v_add_f32 v0, v1, v3
        0x7D9A_0280,                      // v_cmpx_ne_u32 exec, 0, v1
        vop2(0x03, 0, vg(1), 2),          // v_add_f32 v0, v1, v2 (guarded)
        vop2(0x03, 0, vg(0), 2),          // v_add_f32 v0, v0, v2 (reads guarded v0 as float)
    ];
    let g_off = lowered(&guarded, Mac::default());
    let g_fast = lowered(&guarded, fast());
    assert!(
        g_fast.shape.instructions <= g_off.shape.instructions,
        "guarded float write fast path should not add instructions: {} -> {}",
        g_off.shape.instructions,
        g_fast.shape.instructions,
    );
}

#[test]
fn med3_with_float_consumer_keeps_nan_guard_unless_inputs_are_finite() {
    let both = Mac { fast_math: true, ..flush() };
    let v_med3 = |dst: u32, s0: u32, s1: u32, s2: u32| -> [u32; 2] {
        [
            0xD400_0000 | (0x157 << 16) | dst,
            (s0 & 0x1FF) | ((s1 & 0x1FF) << 9) | ((s2 & 0x1FF) << 18),
        ]
    };
    let unknown_med3 = [
        v_med3(0, 256 + 1, 256 + 2, 256 + 3)[0],
        v_med3(0, 256 + 1, 256 + 2, 256 + 3)[1],
        vop2(0x03, 0, ZERO, 0),
    ];
    let unk_both = lowered(&unknown_med3, both);
    let finite_med3 = [
        0xD503_8001,
        (256 + 1) | ((256 + 2) << 9),
        v_med3(0, 128, 242, 256 + 1)[0],
        v_med3(0, 128, 242, 256 + 1)[1],
        vop2(0x03, 0, ZERO, 0),
    ];
    let fin_both = lowered(&finite_med3, both);
    assert!(
        unk_both.shape.instructions > fin_both.shape.instructions,
        "unknown-input med3 must keep its NaN guard (unk={} vs fin={})",
        unk_both.shape.instructions,
        fin_both.shape.instructions,
    );

    let vop1 = |op: u32, d: u32, s0: u32| 0x7E00_0000 | (d << 17) | (op << 9) | s0;
    let max_to_rcp = [
        vop2(V_MAX_F32, 0, vg(1), 2),
        vop1(0x2A, 0, 256),
    ];
    let rcp_off = lowered(&max_to_rcp, flush());
    let rcp_fast = lowered(&max_to_rcp, both);
    assert_eq!(
        rcp_fast.shape.instructions, rcp_off.shape.instructions,
        "v_max_f32 -> v_rcp_f32 must preserve signed-zero ordering"
    );
}

#[test]
fn agx_fast_valu_collapses_minmax_interval_clamps_and_legacy_mul() {
    let base = Mac {
        fast_math: true,
        fast_flush: true,
        fast_fp: true,
        ..Mac::default()
    };
    let agx1 = Mac {
        agx_fast_valu: 1,
        ..base
    };
    let agx2 = Mac {
        agx_fast_valu: 2,
        ..base
    };
    let vop1 = |op: u32, d: u32, s0: u32| 0x7E00_0000 | (d << 17) | (op << 9) | s0;

    // 1. Two-step interval clamp `v1 = max(v1, 0.0); v1 = min(v1, 1.0)` followed by
    //    `v2 = max(v2, -2.0); v2 = min(v2, 2.0)` proves both `v1` and `v2` finite,
    //    so `v_mul_legacy_f32 v3, v1, v2` consumed by float ALU (`v_add_f32`) collapses
    //    to a single `fmul` without zero tests, while a sign-bit/raw-store consumer
    //    retains the `+0.0` override so `-0.0` never leaks into bit manipulation.
    let clamped_legacy_mul = [
        vop2(V_MAX_F32, 1, ZERO, 1), // v1 = max(0.0, v1)
        vop2(V_MIN_F32, 1, 242, 1),  // v1 = min(1.0, v1)
        vop2(V_MAX_F32, 2, 245, 2),  // v2 = max(-2.0, v2)
        vop2(V_MIN_F32, 2, 244, 2),  // v2 = min(2.0, v2)
        vop2(V_MUL_LEGACY_F32, 3, vg(1), 2),
        vop2(0x03, 0, vg(3), 1),     // v0 = v3 + v1 (float-only consumer of v3)
    ];
    let base_clamped = lowered(&clamped_legacy_mul, base);
    let agx1_clamped = lowered(&clamped_legacy_mul, agx1);
    let agx2_clamped = lowered(&clamped_legacy_mul, agx2);
    assert!(
        agx1_clamped.shape.instructions + 3 <= base_clamped.shape.instructions,
        "agx_fast_valu=1 must collapse float-consumed interval-clamped legacy_mul: base={} agx1={}",
        base_clamped.shape.instructions,
        agx1_clamped.shape.instructions,
    );
    assert_eq!(
        agx1_clamped.shape.instructions, agx2_clamped.shape.instructions,
        "interval-clamped legacy_mul in mode 1 must already be a single fmul like mode 2"
    );

    let clamped_sign_bit = [
        vop2(V_MAX_F32, 1, ZERO, 1),
        vop2(V_MIN_F32, 1, 242, 1),
        vop2(V_MAX_F32, 2, 245, 2),
        vop2(V_MIN_F32, 2, 244, 2),
        vop2(V_MUL_LEGACY_F32, 0, vg(1), 2), // directly stored to raw buffer (non-float consumer)
    ];
    let agx1_sign_safe = lowered(&clamped_sign_bit, agx1);
    assert!(
        agx1_sign_safe.shape.instructions > agx1_clamped.shape.instructions,
        "raw-stored / bit-inspected legacy_mul with signed operand must keep +0.0 guard: safe={} float_only={}",
        agx1_sign_safe.shape.instructions,
        agx1_clamped.shape.instructions,
    );

    // 2. Mode 2 collapses float-consumed unclamped `v_mul_legacy_f32`, while keeping
    //    zero-override guards when an operand comes from `v_rsq_f32` (`0x2E`).
    let plain_legacy_mul = [
        vop2(V_MUL_LEGACY_F32, 3, vg(1), 2),
        vop2(0x03, 0, vg(3), 1),
    ];
    let agx1_plain = lowered(&plain_legacy_mul, agx1);
    let agx2_plain = lowered(&plain_legacy_mul, agx2);
    assert!(
        agx2_plain.shape.instructions < agx1_plain.shape.instructions,
        "agx_fast_valu=2 must collapse float-consumed non-cone legacy_mul: agx1={} agx2={}",
        agx1_plain.shape.instructions,
        agx2_plain.shape.instructions,
    );

    let rsq_legacy_mul = [
        vop1(0x2E, 2, vg(2)), // v2 = rsqrt(v2)
        vop2(V_MUL_LEGACY_F32, 3, vg(1), 2),
        vop2(0x03, 0, vg(3), 1),
    ];
    let agx1_rsq = lowered(&rsq_legacy_mul, agx1);
    let agx2_rsq = lowered(&rsq_legacy_mul, agx2);
    assert_eq!(
        agx2_rsq.shape.instructions, agx1_rsq.shape.instructions,
        "agx_fast_valu=2 must preserve 0*Inf guard on rsqrt consumer"
    );
}
