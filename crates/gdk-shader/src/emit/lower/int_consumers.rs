use super::*;

pub(super) struct ValueReaders {
    pub(super) phis: Map<Value, Vec<Value>>,
    pub(super) insts: Map<Value, Vec<Site>>,
}

impl ValueReaders {
    pub(super) fn build(p: &Program) -> Self {
        let mut phis: Map<Value, Vec<Value>> = Map::default();
        let mut insts: Map<Value, Vec<Site>> = Map::default();
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                for &arg in &phi.args {
                    phis.entry(arg).or_default().push(phi.value);
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.reads {
                    insts.entry(v).or_default().push((b, i));
                }
            }
        }
        Self { phis, insts }
    }

    pub(super) fn float_only_consumers(&self, p: &Program, val: Value) -> bool {
        if self.phis.get(&val).is_some_and(|v| !v.is_empty()) {
            return false;
        }
        let Some(sites) = self.insts.get(&val) else {
            return false;
        };
        !sites.is_empty()
            && sites.iter().all(|&(ub, ui)| {
                let u = &p.blocks[ub].insts[ui];
                matches!(u.fields, Fields::Valu(_))
                    && matches!(
                        u.name(),
                        "v_add_f32"
                            | "v_sub_f32"
                            | "v_subrev_f32"
                            | "v_mul_f32"
                            | "v_fma_f32"
                            | "v_fmaak_f32"
                            | "v_fmamk_f32"
                            | "v_fmac_f32"
                            | "v_mad_f32"
                            | "v_madak_f32"
                            | "v_madmk_f32"
                            | "v_mac_f32"
                            | "v_max_f32"
                            | "v_min_f32"
                            | "v_max3_f32"
                            | "v_min3_f32"
                            | "v_med3_f32"
                            | "v_exp_f32"
                            | "v_sin_f32"
                            | "v_cos_f32"
                            | "v_floor_f32"
                            | "v_ceil_f32"
                            | "v_trunc_f32"
                            | "v_rndne_f32"
                            | "v_fract_f32"
                            | "v_mul_legacy_f32"
                            | "v_mad_legacy_f32"
                            | "v_mac_legacy_f32"
                    )
            })
    }
}

impl Lower<'_> {
    pub(super) fn float_only_result(&mut self, inst: &Inst) -> bool {
        if (!self.x.mac.fast_math && self.x.mac.agx_fast_valu == 0) || inst.writes.len() != 1 {
            return false;
        }
        let (Reg::V(_), val) = inst.writes[0] else {
            return false;
        };
        let p = self.x.p;
        self.value_readers
            .get_or_insert_with(|| ValueReaders::build(p))
            .float_only_consumers(p, val)
    }

    pub(super) fn max_min_for(&mut self, inst: &Inst, max: bool, a: V, b: V) -> V {
        if self.float_only_result(inst) {
            let r = self.binary(if max { 35 } else { 36 }, a, b);
            self.note_flushed(r);
            return r;
        }
        self.max_min(max, a, b)
    }

    pub(super) fn max_min3_for(&mut self, inst: &Inst, name: &str, a: V, b: V, c: V) -> V {
        let fast = self.float_only_result(inst);
        let mm = |l: &mut Self, max: bool, x: V, y: V| -> V {
            if fast {
                let r = l.binary(if max { 35 } else { 36 }, x, y);
                l.note_flushed(r);
                r
            } else {
                l.max_min(max, x, y)
            }
        };
        match name {
            "v_max3_f32" => {
                let t = mm(self, true, a, b);
                mm(self, true, t, c)
            }
            "v_min3_f32" => {
                let t = mm(self, false, a, b);
                mm(self, false, t, c)
            }
            _ if fast => {
                let lo = mm(self, false, a, b);
                let hi = mm(self, true, a, b);
                let t = mm(self, false, hi, c);
                let median = mm(self, true, lo, t);
                // RDNA2 `v_med3_f32` returns `min(a, b, c)` whenever any operand is
                // NaN (shaders rely on `clamp(radiance, 0.0, max)` to zero NaNs).
                // Bare 4-op FMin/FMax skips NaN and returns `max` in 4 of 6 operand
                // orders, so keep the NaN -> least select unless all three inputs
                // are statically known finite.
                if self.is_finite(a) && self.is_finite(b) && self.is_finite(c) {
                    median
                } else {
                    let least = mm(self, false, lo, c);
                    let nan = match (self.is_finite(a), self.is_finite(b), self.is_finite(c)) {
                        (true, true, false) => self.s.m.cmp(self.cur, pred::UNO, c, c),
                        (true, false, true) => self.s.m.cmp(self.cur, pred::UNO, b, b),
                        (false, true, true) => self.s.m.cmp(self.cur, pred::UNO, a, a),
                        _ => {
                            let ab = self.s.m.cmp(self.cur, pred::UNO, a, b);
                            if self.is_finite(c) {
                                ab
                            } else {
                                let nan3 = self.s.m.cmp(self.cur, pred::UNO, c, c);
                                self.s.m.bin(self.cur, Bin::Or, ab, nan3)
                            }
                        }
                    };
                    let r = self.s.m.select(self.cur, nan, least, median);
                    self.note_flushed(r);
                    r
                }
            }
            _ => self.med3(a, b, c),
        }
    }
}

fn operand_has_reg(op: Operand, r: Reg) -> bool {
    match (op, r) {
        (Operand::Vector { reg, dwords }, Reg::V(v)) => {
            v >= reg && v < reg.saturating_add(dwords)
        }
        (Operand::Scalar { code, dwords }, Reg::S(s)) => {
            s >= code && s < code.saturating_add(dwords)
        }
        _ => false,
    }
}

pub(super) fn is_type_neutral_passthrough(u: &Inst, regs: &[Reg]) -> bool {
    let name = u.name();
    match &u.fields {
        Fields::Valu(v) => {
            if v.abs != 0 || v.neg != 0 || v.neg_hi != 0 || v.clamp || v.omod != 0 {
                return false;
            }
            if name == "v_readlane_b32" {
                return v.src.first().is_some_and(|&s0| {
                    regs.iter().all(|&r| operand_has_reg(s0, r))
                }) && !v.src.get(1).is_some_and(|&s1| {
                    regs.iter().any(|&r| operand_has_reg(s1, r))
                });
            }
            matches!(
                name,
                "v_mov_b32"
                    | "v_cndmask_b32"
                    | "v_readfirstlane_b32"
                    | "v_and_b32"
                    | "v_or_b32"
                    | "v_xor_b32"
                    | "v_not_b32"
                    | "v_or3_b32"
            )
        }
        Fields::Sop { .. } => matches!(
            name,
            "s_mov_b32"
                | "s_cmov_b32"
                | "s_cselect_b32"
                | "s_and_b32"
                | "s_or_b32"
                | "s_xor_b32"
                | "s_not_b32"
        ),
        _ => false,
    }
}

pub(super) fn is_int_only_consumer(u: &Inst, regs: &[Reg]) -> bool {
    let name = u.name();
    match &u.fields {
        Fields::Valu(v) => {
            if v.abs != 0 || v.neg != 0 || v.neg_hi != 0 || v.clamp || v.omod != 0 {
                return false;
            }
            if name == "v_readlane_b32" {
                return v.src.get(1).is_some_and(|&s1| {
                    regs.iter().all(|&r| operand_has_reg(s1, r))
                }) && !v.src.first().is_some_and(|&s0| {
                    regs.iter().any(|&r| operand_has_reg(s0, r))
                });
            }
            const INT_SUFFIXES: &[&str] = &[
                "_u32", "_i32", "_u16", "_i16", "_u24", "_i24", "_u8", "_i8", "_u64", "_i64",
                "_ubyte0", "_ubyte1", "_ubyte2", "_ubyte3",
            ];
            if INT_SUFFIXES.iter().any(|s| name.ends_with(s)) {
                return true;
            }
            matches!(
                name,
                "v_lshlrev_b32"
                    | "v_lshlrev_b16"
                    | "v_lshlrev_b64"
                    | "v_lshrrev_b32"
                    | "v_lshrrev_b16"
                    | "v_lshrrev_b64"
                    | "v_lshl_or_b32"
                    | "v_and_or_b32"
                    | "v_bfi_b32"
                    | "v_bfm_b32"
                    | "v_bfrev_b32"
                    | "v_ffbl_b32"
                    | "v_bcnt_u32_b32"
                    | "v_alignbit_b32"
                    | "v_alignbyte_b32"
                    | "v_perm_b32"
            )
        }
        Fields::Sop { .. } => {
            const SOP_INT_SUFFIXES: &[&str] = &["_u32", "_i32", "_u64", "_i64"];
            if SOP_INT_SUFFIXES.iter().any(|s| name.ends_with(s)) {
                return true;
            }
            matches!(
                name,
                "s_lshl_b32"
                    | "s_lshr_b32"
                    | "s_lshl_b64"
                    | "s_lshr_b64"
                    | "s_bitcmp0_b32"
                    | "s_bitcmp1_b32"
                    | "s_bitset0_b32"
                    | "s_bitset1_b32"
                    | "s_ff0_i32_b32"
                    | "s_ff1_i32_b32"
                    | "s_bcnt0_i32_b32"
                    | "s_bcnt1_i32_b32"
                    | "s_flbit_i32_b32"
            )
        }
        Fields::Image {
            addr,
            data,
            rsrc,
            sampler,
            ..
        } => {
            (matches!(name, "image_load" | "image_load_mip" | "image_store")
                || name.starts_with("image_atomic_"))
                && regs.iter().all(|&r| {
                    addr.iter().any(|&a| operand_has_reg(a, r))
                        && !operand_has_reg(*data, r)
                        && !operand_has_reg(*rsrc, r)
                        && !sampler.is_some_and(|s| operand_has_reg(s, r))
                })
        }
        Fields::Buffer {
            addr,
            soffset,
            data,
            rsrc,
            ..
        } => regs.iter().all(|&r| {
            (operand_has_reg(*addr, r) || operand_has_reg(*soffset, r))
                && !data.is_some_and(|d| operand_has_reg(d, r))
                && !operand_has_reg(*rsrc, r)
        }),
        Fields::Ds { addr, data, .. } => regs.iter().all(|&r| {
            addr.is_some_and(|a| operand_has_reg(a, r))
                && !data.iter().any(|&d| operand_has_reg(d, r))
        }),
        Fields::Smem {
            soffset,
            base,
            data,
            ..
        } => regs.iter().all(|&r| {
            operand_has_reg(*soffset, r)
                && !operand_has_reg(*base, r)
                && !data.is_some_and(|d| operand_has_reg(d, r))
        }),
        Fields::Flat {
            addr,
            saddr,
            data,
            ..
        } => regs.iter().all(|&r| {
            (addr.is_some_and(|a| operand_has_reg(a, r))
                || saddr.is_some_and(|s| operand_has_reg(s, r)))
                && !data.is_some_and(|d| operand_has_reg(d, r))
        }),
        _ => false,
    }
}
