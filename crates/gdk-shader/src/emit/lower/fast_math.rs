//! Exact shortcuts in the float lowering ([`Mac::fast_math`],
//! `emit::Options::fast_math`, `MACBOX_FAST_MATH=1`). After staged-copy's
//! `FAST_MATH` (upstream, `fork/gdk-shader-speed.patch`: `max_min` and
//! `legacy_mul`), adapted to this line's float mode.
//!
//! The console runs with IEEE mode off and reads 32-bit denormals as zeros.
//! The host does neither, so [`Lower::max_min`] flushes both operands and
//! orders -0 below +0 (a compare and a select on the bits), and
//! [`Lower::legacy_mul`] tests both operands' exponent bits for a zero
//! (`0 × anything = +0`). Where an operand is known, part of that cannot
//! change the result, and is left out:
//!
//! * the same value twice ([`Lower::same_sources`]: both sources the same
//!   operand with the same modifiers, the title's `v_max_f32 x, x clamp`
//!   saturate): a minimum or maximum then sees two zeros of one sign, so
//!   the fix-up for zeros of opposite signs gives what the host's
//!   operation gives; a legacy square is the plain square, which is +0
//!   wherever the operand's exponent bits are 0 (the square of a zero, or
//!   of a denormal, at most 2^-252, rounds to +0 in any denormal mode);
//! * a minimum or maximum with a constant whose exponent bits are not all 0
//!   (a normal number, an infinity, a NaN): no zero after the flush, so the
//!   fix-up never applies. Where that constant beats every denormal (a
//!   maximum with a positive one, a minimum with a negative one), the other
//!   operand's flush is left out too: a denormal and the zero it flushes to
//!   both give the constant, and so does a NaN;
//! * a legacy multiply with a constant whose exponent bits are 0: +0;
//! * a legacy multiply of a positive normal constant and a value converted
//!   from an integer ([`Known::from_int`]: +0, or finite and at least 1 in
//!   size, never -0): the plain product is +0 exactly where the integer is
//!   0, and the legacy test says the same.
//!
//! Constants are known as the lowering makes float operands of literals and
//! inline constants: an integer constant cast to a float
//! ([`Lower::as_float`]). Nothing else is assumed of the host: its
//! minimum, maximum and product are used as before, on the same operands
//! wherever the result could differ.
//!
//! staged-copy's form compares with a float compare and so treats a
//! denormal constant as no zero; here a constant's exponent bits decide, as
//! the lowering's own tests do.
//!
//! # Values known flushed
//!
//! Mac ([`Mac::fast_flush`], `emit::Options::fast_flush`,
//! `MACBOX_FAST_FLUSH=1`; this line's, in the same spirit). The flush
//! ([`Lower::ftz`]: five instructions on the bits) is the identity on a
//! value that is no denormal, and some values the lowering makes cannot
//! be one ([`Known::flushed`]):
//!
//! * what the flush itself gives;
//! * a minimum or maximum ([`Lower::max_min`], with or without the
//!   shortcuts above) and a median ([`Lower::med3`]): the host's operation
//!   gives one of its operands, which are flushed, or a NaN, or the
//!   fix-up's zero; where a shortcut keeps an operand unflushed, the
//!   constant beats it and a denormal gives the constant;
//! * a result after the output modifier, which flushes ([`Lower::write_f`]),
//!   and a clamp to [0, 1] of a flushed value (it gives the value, 0 or 1);
//! * a value converted from an integer ([`Known::from_int`]);
//! * a constant: its flush is worked out here, as a constant.
//!
//! So `v_max3_f32` flushes its first result no more, nor does a minimum of
//! a maximum (`min(max(x, 0), 1)` written as two instructions) or a
//! median of a clamp.

use super::*;

/// 32-bit float exponent bits.
const EXP: u32 = 0x7F80_0000;
/// 32-bit float magnitude bound (`2^60`): two bounded values multiplied or added
/// cannot overflow `f32` (`2^120 < 2^128`), so their product/sum stays finite.
const BOUNDED_MAX: u32 = 0x5D80_0000;

/// Unbiased exponent ceiling `E` (`|f32::from_bits(bits)| < 2^(E + 1)`) for a
/// finite 32-bit float constant, or `None` for `±Inf` / `NaN`.
pub(super) fn const_exp_bound(bits: u32) -> Option<i16> {
    if (bits & EXP) == EXP {
        return None;
    }
    let be = ((bits >> 23) & 0xFF) as i16;
    Some(if (bits & 0x7FFF_FFFF) == 0 {
        -127
    } else if be == 0 {
        -126
    } else {
        be - 127
    })
}

/// What the lowering knows of float values it made ([`Mac::fast_math`]).
#[derive(Default)]
pub(super) struct Known {
    /// Float casts of integer constants, by their bits.
    pub consts: Map<V, u32>,
    /// Values converted from integers (`v_cvt_f32_*`): +0, or finite and at
    /// least 1 in size.
    pub from_int: Set<V>,
    /// Values that are no denormal ([`Mac::fast_flush`]; the module notes).
    pub flushed: Set<V>,
    /// Values guaranteed neither `±Inf` nor `NaN`.
    pub finite: Set<V>,
    /// Values guaranteed finite with `|x| <= 2^60` (one mul/add stays finite).
    pub bounded: Set<V>,
    /// Values guaranteed non-negative (`>= +0.0`, never `-0.0` or negative;
    /// may still be `+Inf` or `NaN` unless also in `finite`).
    pub non_neg: Set<V>,
    /// Values guaranteed not `NaN`, not `-Inf`, and `> -2^(El + 1)`.
    pub lower_exp: Map<V, i16>,
    /// Values guaranteed not `NaN`, not `+Inf`, and `< +2^(Eu + 1)`.
    pub upper_exp: Map<V, i16>,
}

impl Lower<'_> {
    /// Notes that `f`, a float cast of `x`, is a constant where `x` is one.
    pub(super) fn note_float_const(&mut self, x: V, f: V) {
        if let Some(k) = self.s.m.int_value(x) {
            let bits = k as u32;
            self.known.consts.insert(f, bits);
            if let Some(e) = const_exp_bound(bits) {
                self.note_symmetric_exp(f, e);
                if (bits & 0x7FFF_FFFF) <= BOUNDED_MAX {
                    self.known.bounded.insert(f);
                }
                if bits & 0x8000_0000 == 0 {
                    self.known.non_neg.insert(f);
                }
            }
        }
    }

    /// Notes that `f` is a value converted from an integer (`v_cvt_f32_*`).
    pub(super) fn note_from_int(&mut self, f: V) {
        self.known.from_int.insert(f);
        self.note_symmetric_exp(f, 31);
    }

    /// Notes symmetric finite magnitude bound `|f| < 2^(exp + 1)`.
    pub(super) fn note_symmetric_exp(&mut self, f: V, exp: i16) {
        let e = exp.clamp(-127, 127);
        self.known.lower_exp.insert(f, e);
        self.known.upper_exp.insert(f, e);
        self.known.finite.insert(f);
        if e <= 60 {
            self.known.bounded.insert(f);
        }
    }

    /// Notes one- or two-sided exponent bounds (`> -2^(lo+1)`, `< +2^(hi+1)`).
    pub(super) fn note_exp_bounds(&mut self, f: V, lo: Option<i16>, hi: Option<i16>) {
        if let Some(l) = lo {
            self.known.lower_exp.insert(f, l.clamp(-127, 127));
        }
        if let Some(u) = hi {
            self.known.upper_exp.insert(f, u.clamp(-127, 127));
        }
        if let Some(m) = self.max_exp(f) {
            self.known.finite.insert(f);
            if m <= 60 {
                self.known.bounded.insert(f);
            }
        }
    }

    pub(super) fn lower_exp(&self, v: V) -> Option<i16> {
        self.known
            .lower_exp
            .get(&v)
            .copied()
            .or_else(|| self.s.m.f32_bits(v).and_then(const_exp_bound))
    }

    pub(super) fn upper_exp(&self, v: V) -> Option<i16> {
        self.known
            .upper_exp
            .get(&v)
            .copied()
            .or_else(|| self.s.m.f32_bits(v).and_then(const_exp_bound))
    }

    pub(super) fn max_exp(&self, v: V) -> Option<i16> {
        match (self.lower_exp(v), self.upper_exp(v)) {
            (Some(l), Some(u)) => Some(l.max(u)),
            _ => None,
        }
    }

    /// Notes that `f` is no denormal (the module notes, "Values known
    /// flushed"), with [`Mac::fast_flush`].
    pub(super) fn note_flushed(&mut self, f: V) {
        if self.x.mac.fast_flush || self.x.mac.agx_fast_valu != 0 {
            self.known.flushed.insert(f);
        }
    }

    /// Whether `v` is guaranteed neither `±Inf` nor `NaN`.
    pub(super) fn is_finite(&self, v: V) -> bool {
        self.known.finite.contains(&v)
            || self.known.bounded.contains(&v)
            || self.known.from_int.contains(&v)
            || self.max_exp(v).is_some()
    }

    /// Whether `v` is guaranteed finite with `|v| <= 2^60`.
    pub(super) fn is_bounded(&self, v: V) -> bool {
        self.known.bounded.contains(&v)
            || self.known.from_int.contains(&v)
            || self.max_exp(v).is_some_and(|e| e <= 60)
    }

    /// Whether `v` is guaranteed not to be a 32-bit denormal.
    pub(super) fn is_flushed(&self, v: V) -> bool {
        self.known.flushed.contains(&v) || self.known.from_int.contains(&v)
    }

    /// Whether `v` is guaranteed `>= +0.0` (never negative and never `-0.0`).
    pub(super) fn is_non_neg(&self, v: V) -> bool {
        self.known.non_neg.contains(&v)
            || self
                .s
                .m
                .f32_bits(v)
                .is_some_and(|b| (b & EXP) != EXP && (b & 0x8000_0000) == 0)
    }

    /// Propagates known float properties across `abs` / `neg` source modifiers.
    pub(super) fn note_float_props(
        &mut self,
        f: V,
        flushed: bool,
        finite: bool,
        bounded: bool,
        non_neg: bool,
    ) {
        if flushed {
            self.note_flushed(f);
        }
        if finite {
            self.known.finite.insert(f);
        }
        if bounded {
            self.known.bounded.insert(f);
        }
        if non_neg {
            self.known.non_neg.insert(f);
        }
    }

    /// [`Lower::ftz`] of a value known: itself, or a constant's flush as a
    /// constant; `None` otherwise, or without [`Mac::fast_flush`].
    pub(super) fn ftz_known(&mut self, f: V) -> Option<V> {
        if !self.x.mac.fast_flush && self.x.mac.agx_fast_valu == 0 {
            return None;
        }
        if self.known.flushed.contains(&f) || self.known.from_int.contains(&f) {
            return Some(f);
        }
        let k = self
            .known
            .consts
            .get(&f)
            .copied()
            .or_else(|| (self.x.mac.agx_fast_valu != 0).then(|| self.s.m.f32_bits(f)).flatten())?;
        if k & EXP != 0 {
            self.known.flushed.insert(f);
            return Some(f);
        }
        let r = if self.x.mac.agx_fast_valu != 0 {
            let r = self.s.m.f32(k & 0x8000_0000);
            self.note_symmetric_exp(r, -127);
            r
        } else {
            let zero = self.s.m.i32(k & 0x8000_0000);
            self.as_float(zero)
        };
        self.known.flushed.insert(r);
        Some(r)
    }

    /// The output modifier `clamp` (DXIL `saturate`) of `f`: always in `[+0.0, 1.0]`
    /// (so finite, bounded, and non-negative), and no denormal where `f` is none
    /// or the host flushes denormals ([`Mac::fast_flush`]).
    pub(super) fn saturate_known(&mut self, f: V) -> V {
        let r = self.unary(7, f);
        self.note_symmetric_exp(r, 0);
        self.known.non_neg.insert(r);
        if self.x.mac.agx_fast_valu != 0 || self.is_flushed(f) || self.daz(&[f]) {
            self.note_flushed(r);
        }
        r
    }

    /// The bits of a float constant operand, with [`Mac::fast_math`].
    fn known_bits(&self, v: V) -> Option<u32> {
        if self.x.mac.agx_fast_valu != 0 {
            return self
                .known
                .consts
                .get(&v)
                .copied()
                .or_else(|| self.s.m.f32_bits(v));
        }
        self.x
            .mac
            .fast_math
            .then(|| self.known.consts.get(&v).copied())
            .flatten()
    }

    /// Whether sources 0 and 1 of `inst` are one value: the same operand,
    /// the same modifiers, no DPP or SDWA, with [`Mac::fast_math`].
    pub(super) fn same_sources(&self, inst: &Inst) -> bool {
        let Fields::Valu(v) = &inst.fields else {
            return false;
        };
        let bit = |m: u8, k: u8| m >> k & 1;
        self.x.mac.fast_math
            && self.src0.is_none()
            && v.dpp.is_none()
            && v.sdwa.is_none()
            && v.src.len() >= 2
            && v.src[0] == v.src[1]
            && bit(v.abs, 0) == bit(v.abs, 1)
            && bit(v.neg, 0) == bit(v.neg, 1)
    }

    /// [`Lower::max_min`] where an operand makes part of it unnecessary (the
    /// module notes); `None`: as before.
    pub(super) fn max_min_known(&mut self, max: bool, a: V, b: V) -> Option<V> {
        if !self.x.mac.fast_math {
            return None;
        }
        let op = if max { 35 } else { 36 };
        if a == b {
            let f = self.ftz(a);
            return Some(self.binary(op, f, f));
        }
        // A constant that beats every denormal: positive for a maximum,
        // negative for a minimum (infinities included, NaNs not).
        let beats = |k: u32| {
            let size = k & 0x7FFF_FFFF;
            (0x0080_0000..=EXP).contains(&size) && (k >> 31 == 0) == max
        };
        // The operands keep their order (a NaN's payload is the host's choice).
        for constant_second in [true, false] {
            let (constant, other) = if constant_second { (b, a) } else { (a, b) };
            // A maximum with +0 (minimum with -0): the other where it is a
            // number past the zero's denormals, else the zero.
            if self.known_bits(constant) == Some(if max { 0 } else { 0x8000_0000 }) {
                let c = self.cur;
                let edge = self.s.m.f32(if max { 0x0080_0000 } else { 0x8080_0000 });
                let past = self.s.m.cmp(c, if max { pred::OGE } else { pred::OLE }, other, edge);
                return Some(self.s.m.select(c, past, other, constant));
            }
            let Some(k) = self.known_bits(constant).filter(|k| k & EXP != 0) else {
                continue;
            };
            let other = if beats(k) || (self.x.mac.agx_fast_valu != 0 && self.daz(&[other])) {
                other
            } else {
                self.ftz(other)
            };
            let (x, y) = if constant_second { (other, constant) } else { (constant, other) };
            return Some(self.binary(op, x, y));
        }
        // Two non-negative operands cannot contain `-0.0`, so `+0.0`/`-0.0`
        // sign tie-breaking is a no-op; emit a direct `FMax`/`FMin` (avoiding
        // integer bitcast tie-breaking that also blocks FMA contraction).
        if self.is_non_neg(a) && self.is_non_neg(b) {
            let r = if self.is_flushed(a) && self.is_flushed(b) {
                self.binary(op, a, b)
            } else if self.daz(&[a, b]) {
                let r = self.binary(op, a, b);
                self.ftz(r)
            } else {
                let (a, b) = (self.ftz(a), self.ftz(b));
                self.binary(op, a, b)
            };
            return Some(r);
        }
        None
    }

    /// [`Lower::legacy_mul`] where an operand decides it (the module notes);
    /// `None`: as before.
    pub(super) fn legacy_mul_known(&mut self, a: V, b: V, sign_zero_ok: bool) -> Option<V> {
        if self.x.mac.agx_fast_valu != 0 {
            let zero_exp = |l: &Self, v: V| l.known_bits(v).is_some_and(|k| k & EXP == 0);
            if zero_exp(self, a) || zero_exp(self, b) {
                let z = self.s.m.f32(0);
                self.note_symmetric_exp(z, -127);
                self.known.non_neg.insert(z);
                self.note_flushed(z);
                return Some(z);
            }
            let positive_normal =
                |l: &Self, v: V| l.known_bits(v).is_some_and(|k| (0x0080_0000..EXP).contains(&k));
            let int = |l: &Self, v: V| l.known.from_int.contains(&v);
            if a == b
                || (positive_normal(self, a)
                    && (int(self, b) || (self.is_finite(b) && (self.is_non_neg(b) || sign_zero_ok))))
                || (positive_normal(self, b)
                    && (int(self, a) || (self.is_finite(a) && (self.is_non_neg(a) || sign_zero_ok))))
                || (self.is_finite(a)
                    && self.is_finite(b)
                    && ((self.is_non_neg(a) && self.is_non_neg(b)) || sign_zero_ok))
                || (self.x.mac.agx_fast_valu >= 2
                    && sign_zero_ok
                    && !self.s.m.may_be_non_finite_cone(a, 4)
                    && !self.s.m.may_be_non_finite_cone(b, 4))
            {
                return Some(self.s.m.bin(self.cur, Bin::Mul, a, b));
            }
            return None;
        }
        if !self.x.mac.fast_math {
            return None;
        }
        let zero_exp = |l: &Self, v: V| l.known_bits(v).is_some_and(|k| k & EXP == 0);
        if zero_exp(self, a) || zero_exp(self, b) {
            return Some(self.s.m.f32(0));
        }
        let positive_normal = |l: &Self, v: V| l.known_bits(v).is_some_and(|k| (0x0080_0000..EXP).contains(&k));
        let int = |l: &Self, v: V| l.known.from_int.contains(&v);
        if a == b || positive_normal(self, a) && int(self, b) || positive_normal(self, b) && int(self, a) {
            return Some(self.s.m.bin(self.cur, Bin::Mul, a, b));
        }
        // Two finite non-negative operands (or a positive normal constant times
        // a finite non-negative/from-int operand) cannot produce `0 * Inf`,
        // `0 * NaN`, or `-0.0`; under DAZ (`fast_flush`), denormal inputs and
        // outputs also flush to `+0.0`, so plain `fmul` is bit-exact.
        if self.daz(&[a, b])
            && self.is_finite(a)
            && self.is_finite(b)
            && ((self.is_non_neg(a) && self.is_non_neg(b))
                || (positive_normal(self, a) && (self.is_non_neg(b) || int(self, b)))
                || (positive_normal(self, b) && (self.is_non_neg(a) || int(self, a))))
        {
            return Some(self.s.m.bin(self.cur, Bin::Mul, a, b));
        }
        None
    }

    /// Emits `v == 0` (including 32-bit denormals): single `fcmp oeq v, 0.0`
    /// on Apple GPUs (`daz` / `agx_fast_valu`), or bitcast + exponent mask elsewhere.
    pub(super) fn legacy_is_zero(&mut self, v: V) -> V {
        let c = self.cur;
        if self.x.mac.agx_fast_valu != 0 || self.daz(&[v]) {
            let fzero = self.s.m.f32(0);
            return self.s.m.cmp(c, pred::OEQ, v, fzero);
        }
        let exp = self.s.m.i32(EXP);
        let izero = self.s.m.i32(0);
        let bits = self.as_int(v);
        let e = self.s.m.bin(c, Bin::And, bits, exp);
        self.s.m.cmp(c, pred::EQ, e, izero)
    }

    /// Computes the zero-override predicate for `legacy_mul(a, b)`, skipping
    /// any operand statically known to have a nonzero exponent (or whose
    /// partner is proven finite under `agx_fast_valu`).
    pub(super) fn legacy_zero_cond(&mut self, a: V, b: V, sign_zero_ok: bool) -> V {
        let agx = self.x.mac.agx_fast_valu != 0;
        let known_nz = |v: V| {
            (self.x.mac.fast_math || agx) && self.known_bits(v).is_some_and(|k| k & EXP != 0)
        };
        let skip_a = known_nz(a) || (agx && sign_zero_ok && self.is_finite(b));
        let skip_b = known_nz(b) || (agx && sign_zero_ok && self.is_finite(a));
        match (!skip_a, !skip_b) {
            (true, true) => {
                let az = self.legacy_is_zero(a);
                let bz = self.legacy_is_zero(b);
                self.s.m.bin(self.cur, Bin::Or, az, bz)
            }
            (true, false) => self.legacy_is_zero(a),
            (false, true) => self.legacy_is_zero(b),
            (false, false) => self.s.m.bool(false),
        }
    }

    /// Notes Apple GPU arithmetic flush on `f` and applies RDNA2 `omod` (`*2`, `*4`, `*0.5`).
    /// On Apple DAZ hosts (`self.daz(&[f])`), input and output denormals flush
    /// in hardware, so only the `-0.0 -> +0.0` canonicalization via `fcmp oeq`
    /// is needed instead of bitcast-based `ftz` and exponent masking.
    pub(super) fn apply_omod_and_flush(&mut self, mut f: V, omod: u8) -> V {
        if self.x.mac.agx_fast_valu != 0 {
            self.note_flushed(f);
            if omod == 0 {
                return f;
            }
            let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(omod)];
            let shift: i16 = [0, 1, 2, -1][usize::from(omod)];
            let fk = self.s.m.f32(factor.to_bits());
            let lo = self.lower_exp(f).and_then(|e| (e + shift <= 126).then_some(e + shift));
            let hi = self.upper_exp(f).and_then(|e| (e + shift <= 126).then_some(e + shift));
            let non_neg = self.is_non_neg(f);
            let r = self.s.m.bin(self.cur, Bin::Mul, f, fk);
            self.note_exp_bounds(r, lo, hi);
            if non_neg {
                self.known.non_neg.insert(r);
            }
            self.note_flushed(r);
            return r;
        }
        if self.daz(&[]) && self.s.m.arith_of_unknowns(f, self.s.t.f32) {
            self.note_flushed(f);
        }
        if omod == 0 {
            return f;
        }
        let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(omod)];
        let c = self.cur;
        let fk = self.s.m.f32(factor.to_bits());
        if self.daz(&[f]) {
            let r = self.s.m.bin(c, Bin::Mul, f, fk);
            let zero = self.s.m.f32(0);
            let tiny = self.s.m.cmp(c, pred::OEQ, r, zero);
            f = self.s.m.select(c, tiny, zero, r);
        } else {
            let r = self.ftz(f);
            let r = self.s.m.bin(c, Bin::Mul, r, fk);
            let x = self.as_int(r);
            let (exp, zero) = (self.s.m.i32(EXP), self.s.m.i32(0));
            let e = self.s.m.bin(c, Bin::And, x, exp);
            let tiny = self.s.m.cmp(c, pred::EQ, e, zero);
            let x = self.s.m.select(c, tiny, zero, x);
            f = self.as_float(x);
        }
        self.note_flushed(f);
        f
    }

    /// Guarded float write fast path: selects directly in `f32` when the old
    /// VGPR value is already tracked in `self.floats`, keeping the merged value
    /// in `self.floats` and preserving float properties so chained predicated
    /// float writes avoid `bitcast -> select(i32) -> bitcast` pairs.
    pub(super) fn write_f_guarded(&mut self, inst: &Inst, reg: u8, f: V, guard: Option<V>) -> bool {
        if (self.x.mac.fast_math || self.x.mac.agx_fast_valu != 0)
            && let Some(g) = guard
            && Self::sdwa_dst(inst).is_none()
            && let Some(new) = inst.write(Reg::V(reg))
            && let Some(o) = inst.read(Reg::V(reg))
        {
            let old_f = if let Some(&old_f) = self.floats.get(&o) {
                old_f
            } else if let Some(&Val::I32(old_i)) = self.vals.get(&o) {
                self.as_float(old_i)
            } else {
                return false;
            };
            let sel_f = self.s.m.select(self.cur, g, f, old_f);
            let sel_i = self.as_int(sel_f);
            self.vals.insert(new, Val::I32(sel_i));
            self.floats.insert(new, sel_f);
            let lo = self.lower_exp(f).zip(self.lower_exp(old_f)).map(|(a, b)| a.max(b));
            let hi = self.upper_exp(f).zip(self.upper_exp(old_f)).map(|(a, b)| a.max(b));
            self.note_exp_bounds(sel_f, lo, hi);
            if self.is_flushed(f) && self.is_flushed(old_f) {
                self.note_flushed(sel_f);
            }
            if self.is_finite(f) && self.is_finite(old_f) {
                self.known.finite.insert(sel_f);
            }
            if self.is_bounded(f) && self.is_bounded(old_f) {
                self.known.bounded.insert(sel_f);
            }
            if self.is_non_neg(f) && self.is_non_neg(old_f) {
                self.known.non_neg.insert(sel_f);
            }
            return true;
        }
        false
    }

    /// Compact bit-exact lowering of `v_cmp_class_f32` for constant class
    /// masks (NaN, ±Inf, ±0, finite, normal, denormal), replacing the ~30-op
    /// general bitfield dispatch with 1–4 pure integer bit ops (avoiding
    /// `dx.op.isSpecialFloat`, whose `IsNormal` opcode 11 crashes Apple's
    /// `libmetalirconverter`, and staying immune to DAZ/fast-math flags).
    pub(super) fn f32_class_test(&mut self, block: usize, x: V, mask: u32) -> Option<V> {
        const SIGN: u32 = 0x8000_0000;
        const INF: u32 = 0x7F80_0000;
        const QUIET_NAN: u32 = 0x7FC0_0000;
        const MIN_NORMAL: u32 = 0x0080_0000;
        let cmp = |l: &mut Self, p, value, constant| {
            let k = l.s.m.i32(constant);
            l.s.m.cmp(block, p, value, k)
        };
        let magnitude = |l: &mut Self| {
            let clear_sign = l.s.m.i32(!SIGN);
            l.s.m.bin(block, Bin::And, x, clear_sign)
        };
        let range = |l: &mut Self, value, start, end| {
            let first = l.s.m.i32(start);
            let offset = l.s.m.bin(block, Bin::Sub, value, first);
            cmp(l, pred::IULT, offset, end - start)
        };
        Some(match mask {
            0x003 => {
                // Both NaNs: |x| > INF.
                let abs = magnitude(self);
                cmp(self, pred::IUGT, abs, INF)
            }
            0x204 => {
                // Both infinities: |x| == INF.
                let abs = magnitude(self);
                cmp(self, pred::EQ, abs, INF)
            }
            0x1F8 => {
                // All finite classes: |x| < INF.
                let abs = magnitude(self);
                cmp(self, pred::IULT, abs, INF)
            }
            0x108 => {
                // Both normals: MIN_NORMAL <= |x| < INF.
                let abs = magnitude(self);
                range(self, abs, MIN_NORMAL, INF)
            }
            0x207 => {
                // NaN or ±Inf: |x| >= INF.
                let abs = magnitude(self);
                cmp(self, pred::IUGE, abs, INF)
            }
            0x007 | 0x203 => {
                // NaN or one signed infinity.
                let abs = magnitude(self);
                let nan = cmp(self, pred::IUGT, abs, INF);
                let inf = cmp(
                    self,
                    pred::EQ,
                    x,
                    INF | if mask == 0x007 { SIGN } else { 0 },
                );
                self.s.m.bin(block, Bin::Or, nan, inf)
            }
            0x004 => cmp(self, pred::EQ, x, SIGN | INF),
            0x200 => cmp(self, pred::EQ, x, INF),
            0x020 => cmp(self, pred::EQ, x, SIGN),
            0x040 => cmp(self, pred::EQ, x, 0),
            0x060 => {
                let abs = magnitude(self);
                cmp(self, pred::EQ, abs, 0)
            }
            0x001 => {
                let abs = magnitude(self);
                range(self, abs, INF + 1, QUIET_NAN)
            }
            0x002 => {
                let abs = magnitude(self);
                cmp(self, pred::IUGE, abs, QUIET_NAN)
            }
            0x008 => range(self, x, SIGN | MIN_NORMAL, SIGN | INF),
            0x100 => range(self, x, MIN_NORMAL, INF),
            0x010 => range(self, x, SIGN | 1, SIGN | MIN_NORMAL),
            0x080 => range(self, x, 1, MIN_NORMAL),
            0x090 => {
                let abs = magnitude(self);
                range(self, abs, 1, MIN_NORMAL)
            }
            _ => return None,
        })
    }

    /// Lowers `v_cmp_class_{f32,f16}`: bit `k` of `src1` tests class `k`
    /// (sNaN, qNaN, -inf, -normal, -denorm, -0, +0, +denorm, +normal, +inf).
    pub(super) fn lower_cmp_class(&mut self, c: usize, inst: &Inst, f16: bool) -> Result<V, Why> {
        let x = if f16 {
            let Fields::Valu(v) = &inst.fields else {
                unreachable!()
            };
            let mut h = self.half_src(inst, 0)?;
            if v.abs & 1 != 0 {
                let m = self.s.m.i32(0x7FFF);
                h = self.s.m.bin(c, Bin::And, h, m);
            }
            if v.neg & 1 != 0 {
                let s = self.s.m.i32(0x8000);
                h = self.s.m.bin(c, Bin::Xor, h, s);
            }
            h
        } else {
            let x = self.fsrc(inst, 0)?;
            self.as_int(x)
        };
        let mask = self.src(inst, 1)?;
        if !f16
            && let Some(test) = self.s.m.int_value(mask)
            && let Some(fast) = self.f32_class_test(c, x, test as u32 & 0x3FF)
        {
            return Ok(fast);
        }
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (exp_sh, sign_sh, exp_mask, mant_mask, quiet_bit) = if f16 {
            (10, 15, 0x1F, 0x03FF, 0x0200)
        } else {
            (23, 31, 0xFF, 0x7F_FFFF, 0x40_0000)
        };
        let (k_exp, k_sign, k_emax, mant, quiet) = (
            k(self, exp_sh),
            k(self, sign_sh),
            k(self, exp_mask),
            k(self, mant_mask),
            k(self, quiet_bit),
        );
        let e = self.s.m.bin(c, Bin::LShr, x, k_exp);
        let e = self.s.m.bin(c, Bin::And, e, k_emax);
        let m = self.s.m.bin(c, Bin::And, x, mant);
        let neg = self.s.m.bin(c, Bin::LShr, x, k_sign);
        let zero = k(self, 0);
        let (e0, emax) = (
            self.s.m.cmp(c, pred::EQ, e, zero),
            self.s.m.cmp(c, pred::EQ, e, k_emax),
        );
        let m0 = self.s.m.cmp(c, pred::EQ, m, zero);
        let q = self.s.m.bin(c, Bin::And, x, quiet);
        let q = self.s.m.cmp(c, pred::NE, q, zero);
        // Positive classes 6-9; negative ones are 11 minus those.
        let (normal, inf, zero_c, denorm) = (k(self, 8), k(self, 9), k(self, 6), k(self, 7));
        let t = self.s.m.select(c, m0, zero_c, denorm);
        let t = self.s.m.select(c, e0, t, normal);
        let t = self.s.m.select(c, emax, inf, t);
        let eleven = k(self, 11);
        let mirrored = self.s.m.bin(c, Bin::Sub, eleven, t);
        let is_neg = self.s.m.cmp(c, pred::NE, neg, zero);
        let t = self.s.m.select(c, is_neg, mirrored, t);
        let (one, snan) = (k(self, 1), k(self, 0));
        let nan_class = self.s.m.select(c, q, one, snan);
        let yes = self.s.m.bool(true);
        let nan = self.s.m.bin(c, Bin::Xor, m0, yes);
        let nan = self.s.m.bin(c, Bin::And, nan, emax);
        let t = self.s.m.select(c, nan, nan_class, t);
        let bit = self.s.m.bin(c, Bin::LShr, mask, t);
        let bit = self.s.m.bin(c, Bin::And, bit, one);
        Ok(self.s.m.cmp(c, pred::NE, bit, zero))
    }

    pub(super) fn note_add_sub_bounds(&mut self, r: V, a: V, b: V, is_sub: bool) {
        if self.x.mac.agx_fast_valu != 0 {
            if let (Some(ea), Some(eb)) = (self.max_exp(a), self.max_exp(b)) {
                let es = ea.max(eb) + 1;
                if es <= 126 {
                    self.note_symmetric_exp(r, es);
                }
            } else if self.is_bounded(a) && self.is_bounded(b) {
                self.known.finite.insert(r);
            }
            if !is_sub && self.is_non_neg(a) && self.is_non_neg(b) {
                self.known.non_neg.insert(r);
            }
        } else if self.is_bounded(a) && self.is_bounded(b) {
            self.known.finite.insert(r);
        }
    }

    pub(super) fn note_mul_bounds(&mut self, r: V, a: V, b: V) {
        if self.x.mac.agx_fast_valu != 0 {
            if let (Some(ea), Some(eb)) = (self.max_exp(a), self.max_exp(b)) {
                let em = (ea + eb + 1).max(-127);
                if em <= 126 {
                    self.note_symmetric_exp(r, em);
                }
            } else if self.is_bounded(a) && self.is_bounded(b) {
                self.known.finite.insert(r);
            }
            if (a == b && self.is_finite(a)) || (self.is_non_neg(a) && self.is_non_neg(b)) {
                self.known.non_neg.insert(r);
            }
        } else if self.is_bounded(a) && self.is_bounded(b) {
            self.known.finite.insert(r);
        }
    }

    pub(super) fn note_fma_bounds(&mut self, r: V, a: V, b: V, c: V) {
        if self.x.mac.agx_fast_valu != 0 {
            if let (Some(ea), Some(eb), Some(ec)) =
                (self.max_exp(a), self.max_exp(b), self.max_exp(c))
            {
                let ep = (ea + eb + 1).max(-127);
                let es = ep.max(ec) + 1;
                if ep <= 126 && es <= 126 {
                    self.note_symmetric_exp(r, es);
                }
            } else if self.is_bounded(a) && self.is_bounded(b) && self.is_bounded(c) {
                self.known.finite.insert(r);
            }
            if ((a == b && self.is_finite(a)) || (self.is_non_neg(a) && self.is_non_neg(b)))
                && self.is_non_neg(c)
            {
                self.known.non_neg.insert(r);
            }
        } else if self.is_bounded(a) && self.is_bounded(b) && self.is_bounded(c) {
            self.known.finite.insert(r);
        }
    }

    pub(super) fn note_max_min_bounds(&mut self, r: V, max: bool, a: V, b: V) {
        if self.is_bounded(a) && self.is_bounded(b) {
            self.known.bounded.insert(r);
            self.known.finite.insert(r);
        } else if self.is_finite(a) && self.is_finite(b) {
            self.known.finite.insert(r);
        }
        if self.is_non_neg(a) && self.is_non_neg(b) {
            self.known.non_neg.insert(r);
        }
        if self.x.mac.agx_fast_valu != 0 {
            if max {
                let lo = match (self.lower_exp(a), self.lower_exp(b)) {
                    (Some(la), Some(lb)) => Some(la.min(lb)),
                    (Some(la), None) if self.is_finite(a) => Some(la),
                    (None, Some(lb)) if self.is_finite(b) => Some(lb),
                    _ => None,
                };
                let hi = self.upper_exp(a).zip(self.upper_exp(b)).map(|(ua, ub)| ua.max(ub));
                self.note_exp_bounds(r, lo, hi);
                if (self.is_finite(a) && self.is_non_neg(a))
                    || (self.is_finite(b) && self.is_non_neg(b))
                {
                    self.known.non_neg.insert(r);
                }
            } else {
                let lo = self.lower_exp(a).zip(self.lower_exp(b)).map(|(la, lb)| la.max(lb));
                let hi = match (self.upper_exp(a), self.upper_exp(b)) {
                    (Some(ua), Some(ub)) => Some(ua.min(ub)),
                    (Some(ua), None) if self.is_finite(a) => Some(ua),
                    (None, Some(ub)) if self.is_finite(b) => Some(ub),
                    _ => None,
                };
                self.note_exp_bounds(r, lo, hi);
            }
        }
    }

    pub(super) fn note_max_min3_bounds(&mut self, r: V, name: &str, a: V, bb: V, cc: V) {
        if self.is_bounded(a) && self.is_bounded(bb) && self.is_bounded(cc) {
            self.known.bounded.insert(r);
            self.known.finite.insert(r);
        } else if self.is_finite(a) && self.is_finite(bb) && self.is_finite(cc) {
            self.known.finite.insert(r);
        }
        if self.is_non_neg(a) && self.is_non_neg(bb) && self.is_non_neg(cc) {
            self.known.non_neg.insert(r);
        }
        if self.x.mac.agx_fast_valu != 0 {
            if name == "v_med3_f32" {
                let exps: Vec<i16> = [a, bb, cc]
                    .into_iter()
                    .filter_map(|v| self.max_exp(v))
                    .collect();
                if exps.len() >= 2 {
                    let m = exps.into_iter().max().unwrap_or(0);
                    self.note_symmetric_exp(r, m);
                }
                let nn_fin = [a, bb, cc]
                    .into_iter()
                    .filter(|&v| self.is_finite(v) && self.is_non_neg(v))
                    .count();
                if nn_fin >= 2 {
                    self.known.non_neg.insert(r);
                }
            } else {
                let is_max = name == "v_max3_f32";
                let tmp = self.s.m.f32(0);
                self.note_max_min_bounds(tmp, is_max, a, bb);
                self.note_max_min_bounds(r, is_max, tmp, cc);
            }
        }
    }

    pub(super) fn note_unary_bounds(&mut self, r: V, op: u32, a: V) {
        if self.x.mac.agx_fast_valu == 0 {
            return;
        }
        match op {
            12 | 13 if self.is_finite(a) => {
                self.note_symmetric_exp(r, 0);
            }
            22 if self.is_finite(a) => {
                self.note_symmetric_exp(r, 0);
                self.known.non_neg.insert(r);
            }
            24 if self.is_non_neg(a) => {
                if let Some(ea) = self.max_exp(a) {
                    self.note_symmetric_exp(r, (ea + 1).div_euclid(2));
                } else if self.is_finite(a) {
                    self.known.finite.insert(r);
                }
                if self.is_finite(a) {
                    self.known.non_neg.insert(r);
                }
            }
            26..=29 => {
                if let Some(ea) = self.max_exp(a) {
                    if ea < 126 {
                        self.note_symmetric_exp(r, ea.max(0));
                    }
                } else if self.is_finite(a) {
                    self.known.finite.insert(r);
                }
                if self.is_non_neg(a) {
                    self.known.non_neg.insert(r);
                }
            }
            _ => {}
        }
    }

    pub(super) fn try_float_cndmask(
        &mut self,
        c: usize,
        inst: &Inst,
        cond: V,
        guard: Option<V>,
    ) -> Result<bool, Why> {
        let Fields::Valu(v) = &inst.fields else {
            return Ok(false);
        };
        if self.x.mac.agx_fast_valu == 0
            || guard.is_some()
            || v.sdwa.is_some()
            || v.dpp.is_some()
            || self.src0.is_some()
        {
            return Ok(false);
        }
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Ok(false);
        };
        let reg_float = |l: &Self, k: usize| -> Option<V> {
            match *v.src.get(k)? {
                Operand::Vector { reg: sr, .. } => {
                    inst.read(Reg::V(sr)).and_then(|val| l.floats.get(&val).copied())
                }
                Operand::Scalar { code: sr, .. } if sr != NULL => {
                    inst.read(Reg::S(sr)).and_then(|val| l.floats.get(&val).copied())
                }
                _ => None,
            }
        };
        let (Some(fa), Some(fb)) = (reg_float(self, 0), reg_float(self, 1)) else {
            return Ok(false);
        };
        if !self.float_only_result(inst) {
            return Ok(false);
        }
        let rf = self.s.m.select(c, cond, fb, fa);
        let lo = self.lower_exp(fa).zip(self.lower_exp(fb)).map(|(x, y)| x.max(y));
        let hi = self.upper_exp(fa).zip(self.upper_exp(fb)).map(|(x, y)| x.max(y));
        self.note_exp_bounds(rf, lo, hi);
        if self.is_flushed(fa) && self.is_flushed(fb) {
            self.note_flushed(rf);
        }
        if self.is_finite(fa) && self.is_finite(fb) {
            self.known.finite.insert(rf);
        }
        if self.is_bounded(fa) && self.is_bounded(fb) {
            self.known.bounded.insert(rf);
        }
        if self.is_non_neg(fa) && self.is_non_neg(fb) {
            self.known.non_neg.insert(rf);
        }
        let ri = self.as_int(rf);
        self.write(inst, Reg::V(reg), ri, None);
        if let Some(new) = inst.write(Reg::V(reg)) {
            self.floats.insert(new, rf);
        }
        Ok(true)
    }
}
