//! Strictly register-neutral / register-reducing DXIL clean-up passes tailored
//! to Apple Silicon (AGX) SIMD occupancy constraints.
//!
//! Unlike desktop-GPU cross-block load hoisting (`DOM_LOADS`) or gap-bridging
//! load widening (which stretch per-thread VGPR live ranges across branches and
//! loops and trigger AGX occupancy cliffs), every pass here either shrinks
//! instructions/registers in place or eliminates redundant stalls/waterfalls:
//!
//! - [`Module::narrow_raw_loads`]: trims unused trailing components from
//!   `dx.op.rawBufferLoad.*` masks, shrinking load width and live registers.
//! - [`Module::dedup_barriers`]: drops consecutive redundant `dx.op.barrier`
//!   calls within a block when an earlier barrier already subsumes its flags
//!   with no intervening memory or side-effecting operations.
//! - [`Module::fold_uniform_wave_reads`]: clears the `nonUniformIndex` flag on
//!   `dx.op.createHandleFromHeap` when the index is provably wave-uniform
//!   (skipping handles passed to `getDimensions`), eliminating Metal waterfall
//!   `simd_ballot` loops.
//! - [`Module::fold_bitcast_fabs_fneg`]: rewrites non-strict bitcast sign-bit
//!   masks (`bitcast(and(bitcast(x), 0x7FFF_FFFF))` and
//!   `bitcast(xor(bitcast(x), 0x8000_0000))`) into `dx.op.unary.f32(FAbs)` and
//!   canonical `fsub -0.0, x`, folding into free AGX hardware source modifiers.
//! - [`Module::contract_non_strict_fmad`]: contracts same-block, single-use
//!   `fmul` + `fadd` / `fsub` into `dx.op.tertiary.f32(FMad)` strictly outside
//!   [`Module::strict_fp_insts`], eliminating the intermediate multiply
//!   instruction and register.

use super::super::{Attr, Bin, Cast, Inst, Module, Op, Term, TypeDef, V, for_each_operand};

impl Module {
    /// Trims unused trailing components from `dx.op.rawBufferLoad.*` masks.
    /// Never reorders or widens loads, so live ranges only shrink.
    pub(crate) fn narrow_raw_loads(&mut self) -> bool {
        let reached = self.reached();
        let n = self.insts.len();
        // Bitmask of extracted components (bits 0..4) per instruction, or `0xFF` if
        // the aggregate escapes to anything other than `Op::Extract(_, 0..=3)`.
        let mut used_mask = vec![0u8; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[id as usize];
                if let Op::Extract(V::Inst(src), idx) = inst.op {
                    if idx < 4 {
                        used_mask[src as usize] |= 1u8 << idx;
                    } else {
                        used_mask[src as usize] = 0xFF;
                    }
                    continue;
                }
                for_each_operand(&inst.op, |v| {
                    if let V::Inst(src) = v {
                        used_mask[src as usize] = 0xFF;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term {
                used_mask[src as usize] = 0xFF;
            }
        }
        // Any load participating in `self.tails` must keep its original mask.
        for &k in self.tails.keys() {
            if let V::Inst(src) = k {
                used_mask[src as usize] = 0xFF;
            }
        }

        let mut changed = false;
        let mut updates: Vec<(u32, u8)> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                let used = used_mask[id as usize];
                if used == 0 || used == 0xFF {
                    continue;
                }
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                if !self.funcs[*f as usize]
                    .name
                    .starts_with("dx.op.rawBufferLoad.")
                    || args.len() < 6
                {
                    continue;
                }
                let Some(cur_mask) = self.int_value(args[4]).and_then(|v| u8::try_from(v).ok())
                else {
                    continue;
                };
                if cur_mask == 0 || cur_mask > 15 {
                    continue;
                }
                // Trailing-only trim: keep components `0..=highest_used` so every
                // remaining extract index stays valid and unchanged.
                let highest = 7 - used.leading_zeros() as u8;
                let narrowed = (1u8 << (highest + 1)) - 1;
                if narrowed < cur_mask {
                    updates.push((id, narrowed));
                }
            }
        }
        for (id, narrowed) in updates {
            let mask_val = self.i8(narrowed);
            if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                args[4] = mask_val;
                changed = true;
            }
        }
        changed
    }

    /// Clears `nonUniformIndex` on `dx.op.createHandleFromHeap` calls whose
    /// heap index is statically wave-uniform, removing unnecessary Metal
    /// waterfall loops. Skips handles passed to `dx.op.getDimensions` to
    /// preserve host descriptor-query compatibility.
    pub(crate) fn fold_uniform_wave_reads(&mut self) -> bool {
        let reached = self.reached();
        let n = self.insts.len();
        let mut uniform = vec![false; n];
        let mut const_ptr = vec![false; n];
        let is_u = |v: V, uniform: &[bool]| match v {
            V::Const(_) | V::Func(_) | V::Global(_) => true,
            V::Inst(id) => uniform[id as usize],
        };
        let is_const_global = |g: u32| {
            self.globals
                .get(g as usize)
                .is_some_and(|glob| glob.init.is_some())
        };

        // Mark blocks that can be reached along both arms of any conditional
        // branch whose condition is not yet proven uniform (convergent phis in
        // those blocks cannot be assumed wave-uniform).
        let compute_divergent_blocks = |uniform: &[bool]| -> Vec<bool> {
            let nb = self.blocks.len();
            let mut div = vec![false; nb];
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(cond, t, f)) = blk.term else {
                    continue;
                };
                if t == f || is_u(cond, uniform) {
                    continue;
                }
                let mut rt = vec![false; nb];
                let mut stack = vec![t];
                rt[t] = true;
                while let Some(x) = stack.pop() {
                    for &s in super::super::successors(self.blocks[x].term).iter() {
                        if !rt[s] {
                            rt[s] = true;
                            stack.push(s);
                        }
                    }
                }
                let mut rf = vec![false; nb];
                stack.push(f);
                rf[f] = true;
                while let Some(x) = stack.pop() {
                    if rt[x] {
                        div[x] = true;
                    }
                    for &s in super::super::successors(self.blocks[x].term).iter() {
                        if !rf[s] {
                            rf[s] = true;
                            stack.push(s);
                        }
                    }
                }
            }
            div
        };

        for _ in 0..8 {
            let div_blocks = compute_divergent_blocks(&uniform);
            let mut progress = false;
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                if !div_blocks[b] {
                    for &id in &blk.phis {
                        if uniform[id as usize] {
                            continue;
                        }
                        if let Op::Phi(inc) = &self.insts[id as usize].op
                            && !inc.is_empty()
                            && inc.iter().all(|&(v, _)| is_u(v, &uniform))
                        {
                            uniform[id as usize] = true;
                            progress = true;
                        }
                    }
                }
                for &id in &blk.body {
                    if uniform[id as usize] {
                        continue;
                    }
                    let u = match &self.insts[id as usize].op {
                        Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                            is_u(*a, &uniform) && is_u(*b, &uniform)
                        }
                        Op::Cast(_, v) | Op::Extract(v, _) => is_u(*v, &uniform),
                        Op::Select(c, t, f) => {
                            is_u(*c, &uniform) && is_u(*t, &uniform) && is_u(*f, &uniform)
                        }
                        Op::Gep(_, base, idx) => {
                            let base_const = match *base {
                                V::Global(g) => is_const_global(g),
                                V::Inst(p) => const_ptr[p as usize],
                                _ => false,
                            };
                            if base_const && idx.iter().all(|&i| is_u(i, &uniform)) {
                                const_ptr[id as usize] = true;
                                true
                            } else {
                                false
                            }
                        }
                        Op::Load(ptr) => match *ptr {
                            V::Global(g) => is_const_global(g),
                            V::Inst(p) => const_ptr[p as usize],
                            _ => false,
                        },
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let short = name.strip_prefix("dx.op.").unwrap_or(name);
                            if short.starts_with("groupId.")
                                || short.starts_with("waveGetLaneCount")
                                || short.starts_with("waveReadLaneFirst.")
                                || short.starts_with("waveActiveAllEqual.")
                                || short.starts_with("waveActiveBallot")
                                || short.starts_with("waveActiveOp.")
                                || short.starts_with("waveActiveBit.")
                                || short.starts_with("waveAllTrue")
                                || short.starts_with("waveAnyTrue")
                                || short.starts_with("waveAllBitCount")
                            {
                                true
                            } else if short.starts_with("waveReadLaneAt.") {
                                args.get(2).is_some_and(|&lane| is_u(lane, &uniform))
                            } else if short.starts_with("cbufferLoadLegacy.") {
                                args.get(1).is_some_and(|&h| is_u(h, &uniform))
                                    && args.get(2).is_some_and(|&row| is_u(row, &uniform))
                            } else if short == "createHandleFromBinding" {
                                args.get(2).is_some_and(|&idx| is_u(idx, &uniform))
                            } else if short == "createHandle" {
                                args.get(3).is_some_and(|&idx| is_u(idx, &uniform))
                            } else if short == "createHandleForLib" {
                                args.get(1).is_some_and(|&h| is_u(h, &uniform))
                            } else if short == "createHandleFromHeap" {
                                args.get(1).is_some_and(|&idx| is_u(idx, &uniform))
                            } else if short == "annotateHandle" {
                                args.get(1).is_some_and(|&h| is_u(h, &uniform))
                            } else if short.starts_with("rawBufferLoad.")
                                || short.starts_with("bufferLoad.")
                            {
                                args.len() >= 4
                                    && (self.read_only_buffers
                                        || self.immutable_handles.contains(&args[1]))
                                    && is_u(args[1], &uniform)
                                    && is_u(args[2], &uniform)
                                    && is_u(args[3], &uniform)
                            } else if short.starts_with("unary.")
                                || short.starts_with("unaryBits.")
                                || short.starts_with("binary.")
                                || short.starts_with("tertiary.")
                                || short.starts_with("isSpecialFloat.")
                            {
                                args.iter().skip(1).all(|&a| is_u(a, &uniform))
                            } else {
                                false
                            }
                        }
                        _ => false,
                    };
                    if u {
                        uniform[id as usize] = true;
                        progress = true;
                    }
                }
            }
            if !progress {
                break;
            }
        }

        // Collect handles passed (directly or via `annotateHandle`) to `getDimensions`.
        let mut get_dim_handles = vec![false; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.getDimensions"
                    && let Some(&V::Inst(h)) = args.get(1)
                {
                    get_dim_handles[h as usize] = true;
                    if let Op::Call(af, aargs) = &self.insts[h as usize].op
                        && self.funcs[*af as usize].name == "dx.op.annotateHandle"
                        && let Some(&V::Inst(raw)) = aargs.get(1)
                    {
                        get_dim_handles[raw as usize] = true;
                    }
                }
            }
        }

        let mut to_clear: Vec<u32> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                if get_dim_handles[id as usize] {
                    continue;
                }
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    && args.len() >= 4
                    && self.int_value(args[3]).is_some_and(|v| v != 0)
                    && is_u(args[1], &uniform)
                {
                    to_clear.push(id);
                }
            }
        }
        if to_clear.is_empty() {
            return false;
        }
        let no = self.bool(false);
        for id in to_clear {
            if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                args[3] = no;
            }
        }
        true
    }

    /// Rewrites non-strict bitcast float sign-bit tricks into native float
    /// operations so Apple AGX folds them into zero-cost `.abs` / `.neg`
    /// hardware source modifiers:
    /// - `bitcast(and(bitcast(x: f32, i32), 0x7FFF_FFFF), f32)` -> `dx.op.unary.f32(FAbs, x)`
    /// - `bitcast(xor(bitcast(x: f32, i32), 0x8000_0000), f32)` -> `fsub -0.0, x`
    ///
    /// Strictly skips any instruction in [`Module::strict_fp_insts`].
    pub(crate) fn fold_bitcast_fabs_fneg(&mut self) -> bool {
        let strict_fp = self.strict_fp_insts();
        let reached = self.reached();
        let mut fabs_decl: Option<(u32, V)> = None;
        let mut neg_zero: Option<V> = None;
        let mut changed = false;

        let float_from_bitcast = |m: &Self, v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            if let Op::Cast(Cast::Bitcast, src) = m.insts[id as usize].op
                && matches!(m.types[m.type_of(src).0 as usize], TypeDef::Float)
            {
                Some(src)
            } else {
                None
            }
        };
        let is_i32_const = |m: &Self, v: V, want: u32| -> bool {
            matches!(m.types[m.type_of(v).0 as usize], TypeDef::Int(32))
                && m.int_value(v).is_some_and(|k| (k as u32) == want)
        };

        for (b, &is_reached) in reached.iter().enumerate() {
            if !is_reached {
                continue;
            }
            for pos in 0..self.blocks[b].body.len() {
                let id = self.blocks[b].body[pos];
                if strict_fp[id as usize]
                    || !matches!(
                        self.types[self.insts[id as usize].ty.0 as usize],
                        TypeDef::Float
                    )
                {
                    continue;
                }
                let Op::Cast(Cast::Bitcast, V::Inst(mid)) = self.insts[id as usize].op else {
                    continue;
                };
                match self.insts[mid as usize].op {
                    Op::Bin(Bin::And, a, b_op) => {
                        let src = if is_i32_const(self, b_op, 0x7FFF_FFFF) {
                            float_from_bitcast(self, a)
                        } else if is_i32_const(self, a, 0x7FFF_FFFF) {
                            float_from_bitcast(self, b_op)
                        } else {
                            None
                        };
                        if let Some(x) = src {
                            let (fabs_fn, k6) = *fabs_decl.get_or_insert_with(|| {
                                let f32t = self.float();
                                let i32t = self.int(32);
                                let sig = self.func_ty(f32t, vec![i32t, f32t]);
                                let V::Func(f) = self.function(
                                    "dx.op.unary.f32",
                                    sig,
                                    Some(Attr::ReadNone),
                                    false,
                                ) else {
                                    unreachable!()
                                };
                                (f, self.i32(6))
                            });
                            self.insts[id as usize].op = Op::Call(fabs_fn, vec![k6, x]);
                            changed = true;
                        }
                    }
                    Op::Bin(Bin::Xor, a, b_op) => {
                        let src = if is_i32_const(self, b_op, 0x8000_0000) {
                            float_from_bitcast(self, a)
                        } else if is_i32_const(self, a, 0x8000_0000) {
                            float_from_bitcast(self, b_op)
                        } else {
                            None
                        };
                        if let Some(x) = src {
                            let nz = *neg_zero
                                .get_or_insert_with(|| self.f32((-0.0f32).to_bits()));
                            self.insts[id as usize].op = Op::Bin(Bin::Sub, nz, x);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        changed
    }

    /// Contracts single-use, same-block `fmul` + `fadd` / `fsub` into
    /// `dx.op.tertiary.f32(FMad)` strictly outside [`Module::strict_fp_insts`].
    /// For non-constant `fsub`, inserts a canonical `fsub -0.0, v` right before
    /// the `FMad` (or unwraps an existing `fneg`), which folds directly into
    /// Apple AGX's free FMA source-negate modifier.
    pub(crate) fn contract_non_strict_fmad(&mut self) {
        let strict_fp = self.strict_fp_insts();
        let reached = self.reached();
        let mut uses = vec![0u32; self.insts.len()];
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for &id in &blk.body {
                def_block[id as usize] = b;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                uses[u as usize] += 1;
            }
        }
        let unwrap_fneg = |m: &Self, v: V| -> Option<V> {
            let V::Inst(ni) = v else { return None };
            if let Op::Bin(Bin::Sub, lhs, rhs) = m.insts[ni as usize].op
                && m.f32_value(lhs).is_some_and(|k| k.to_bits() == (-0.0f32).to_bits())
            {
                Some(rhs)
            } else {
                None
            }
        };
        let mut fmad_decl: Option<(u32, V)> = None;
        let mut neg_zero: Option<V> = None;
        let f32t = self.float();
        for (b, &is_reached) in reached.iter().enumerate() {
            if !is_reached {
                continue;
            }
            let old_body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(old_body.len());
            for i in old_body {
                if (i as usize) >= strict_fp.len()
                    || strict_fp[i as usize]
                    || !matches!(
                        self.types[self.insts[i as usize].ty.0 as usize],
                        TypeDef::Float
                    )
                {
                    new_body.push(i);
                    continue;
                }
                let single_mul = |m: &Self, v: V| -> Option<(V, V)> {
                    let V::Inst(mi) = v else { return None };
                    if (mi as usize) >= strict_fp.len()
                        || uses[mi as usize] != 1
                        || def_block[mi as usize] != b
                        || strict_fp[mi as usize]
                    {
                        return None;
                    }
                    match m.insts[mi as usize].op {
                        Op::Bin(Bin::Mul, x, y) => Some((x, y)),
                        _ => None,
                    }
                };
                // `(x, y, z, optional_negate_slot)` where slot 0 negates `x` and slot 2 negates `z`.
                let plan: Option<(V, V, V, Option<u8>)> = match self.insts[i as usize].op {
                    Op::Bin(Bin::Add, a, b_op) => {
                        if let Some((x, y)) = single_mul(self, a) {
                            Some((x, y, b_op, None))
                        } else if let Some((x, y)) = single_mul(self, b_op) {
                            Some((x, y, a, None))
                        } else {
                            None
                        }
                    }
                    Op::Bin(Bin::Sub, a, b_op) => {
                        if let Some((x, y)) = single_mul(self, a) {
                            if let Some(kb) = self.f32_value(b_op).filter(|v| v.is_finite()) {
                                Some((x, y, self.f32((-kb).to_bits()), None))
                            } else if let Some(unneg) = unwrap_fneg(self, b_op) {
                                Some((x, y, unneg, None))
                            } else {
                                Some((x, y, b_op, Some(2)))
                            }
                        } else if let Some((x, y)) = single_mul(self, b_op) {
                            if let Some(kx) = self.f32_value(x).filter(|v| v.is_finite()) {
                                Some((self.f32((-kx).to_bits()), y, a, None))
                            } else if let Some(ky) = self.f32_value(y).filter(|v| v.is_finite()) {
                                Some((x, self.f32((-ky).to_bits()), a, None))
                            } else if let Some(unneg) = unwrap_fneg(self, x) {
                                Some((unneg, y, a, None))
                            } else if let Some(unneg) = unwrap_fneg(self, y) {
                                Some((x, unneg, a, None))
                            } else {
                                Some((x, y, a, Some(0)))
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some((mut x, y, mut z, neg_slot)) = plan {
                    if let Some(slot) = neg_slot {
                        let nz = *neg_zero.get_or_insert_with(|| self.f32((-0.0f32).to_bits()));
                        let target = if slot == 0 { x } else { z };
                        let neg_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: f32t,
                            op: Op::Bin(Bin::Sub, nz, target),
                        });
                        new_body.push(neg_id);
                        if slot == 0 {
                            x = V::Inst(neg_id);
                        } else {
                            z = V::Inst(neg_id);
                        }
                    }
                    let (fmad_fn, k46) = *fmad_decl.get_or_insert_with(|| {
                        let i32t = self.int(32);
                        let sig = self.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
                        let V::Func(f) =
                            self.function("dx.op.tertiary.f32", sig, Some(Attr::ReadNone), false)
                        else {
                            unreachable!()
                        };
                        (f, self.i32(46))
                    });
                    self.insts[i as usize].op = Op::Call(fmad_fn, vec![k46, x, y, z]);
                }
                new_body.push(i);
            }
            self.blocks[b].body = new_body;
        }
    }

    /// Runs the full Apple-Silicon-safe AGX pass suite (all register-neutral
    /// or register-reducing).
    pub(crate) fn optimise_agx(&mut self) {
        self.drop_dead();
        let _ = self.dedup_barriers();
        let _ = self.fold_uniform_wave_reads();
        let _ = self.fold_bitcast_fabs_fneg();
        self.contract_non_strict_fmad();
        self.drop_dead();
        let _ = self.narrow_raw_loads();
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Attr, Bin, Cast, Module, Op, Term, V};
    use super::super::ALL;

    #[test]
    fn narrow_raw_loads_trims_trailing_unused_components_only() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let void = m.void();
        let i8p = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let load_ty = m.func_ty(res_ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        let load_fn = m.function("dx.op.rawBufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);
        let sink_ty = m.func_ty(void, vec![f32t]);
        let sink_fn = m.function("dx.op.sink", sink_ty, Some(Attr::NoUnwind), false);
        let b = m.new_block();
        let h = m.undef(handle);
        let k139 = m.i32(139);
        let z = m.i32(0);
        let u = m.undef(i32t);
        let m15 = m.i8(15);
        let al = m.i32(4);
        let r = m.call(b, load_fn, vec![k139, h, z, u, m15, al]);
        let x0 = m.extract(b, r, 0);
        let x1 = m.extract(b, r, 1);
        let sum = m.bin(b, Bin::Add, x0, x1);
        m.call(b, sink_fn, vec![sum]);
        m.terminate(b, Term::Ret);

        assert!(m.narrow_raw_loads());
        let V::Inst(rid) = r else { unreachable!() };
        let Op::Call(_, args) = &m.insts[rid as usize].op else {
            unreachable!()
        };
        assert_eq!(m.int_value(args[4]), Some(3));
    }

    #[test]
    fn dedup_barriers_drops_subsumed_adjacent_barrier_and_keeps_separated() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let bar_ty = m.func_ty(void, vec![i32t, i32t]);
        let bar_fn = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
        let V::Func(bar_id) = bar_fn else { unreachable!() };
        let st_ty = m.func_ty(void, vec![i32t]);
        let st_fn = m.function("dx.op.rawBufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
        let b = m.new_block();
        let k80 = m.i32(80);
        let all = m.i32(3);
        let tgsm = m.i32(1);
        m.call(b, bar_fn, vec![k80, all]);
        m.call(b, bar_fn, vec![k80, tgsm]); // subsumed -> dropped
        m.call(b, st_fn, vec![all]);
        m.call(b, bar_fn, vec![k80, tgsm]); // separated by store -> kept
        m.terminate(b, Term::Ret);

        assert!(m.dedup_barriers());
        let bar_count = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if f == bar_id))
            .count();
        assert_eq!(bar_count, 2);
    }

    #[test]
    fn fold_uniform_wave_reads_clears_uniform_and_preserves_divergent_and_get_dimensions() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let void = m.void();
        let i8p = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let dims = m.named_struct("dx.types.Dimensions", vec![i32t, i32t, i32t, i32t]);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
        let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let dim_ty = m.func_ty(dims, vec![i32t, handle, i32t]);
        let dim_fn = m.function("dx.op.getDimensions", dim_ty, Some(Attr::ReadOnly), false);
        let sink_ty = m.func_ty(void, vec![handle]);
        let sink_fn = m.function("dx.op.sink", sink_ty, Some(Attr::NoUnwind), false);
        let b = m.new_block();
        let k218 = m.i32(218);
        let k0 = m.i32(0);
        let no = m.bool(false);
        let yes = m.bool(true);
        let gid = m.call(b, gid_fn, vec![k0, k0]);
        let tid = m.call(b, tid_fn, vec![k0, k0]);
        let h_uni = m.call(b, heap_fn, vec![k218, gid, no, yes]);
        let h_div = m.call(b, heap_fn, vec![k218, tid, no, yes]);
        let h_dim = m.call(b, heap_fn, vec![k218, gid, no, yes]);
        m.call(b, dim_fn, vec![k0, h_dim, k0]);
        m.call(b, sink_fn, vec![h_uni]);
        m.call(b, sink_fn, vec![h_div]);
        m.terminate(b, Term::Ret);

        assert!(m.fold_uniform_wave_reads());
        let flag = |v: V| -> Option<i64> {
            let V::Inst(id) = v else { unreachable!() };
            let Op::Call(_, args) = &m.insts[id as usize].op else {
                unreachable!()
            };
            m.int_value(args[3])
        };
        assert_eq!(flag(h_uni), Some(0), "uniform heap handle must clear nonUniformIndex");
        assert_ne!(flag(h_div), Some(0), "divergent heap handle must keep nonUniformIndex");
        assert_ne!(flag(h_dim), Some(0), "getDimensions handle must keep nonUniformIndex");
    }

    #[test]
    fn contract_non_strict_fmad_respects_strict_outputs_and_pinned_ops() {
        let mut m = Module {
            fast_fp: true,
            strict_outputs: vec![0],
            ..Default::default()
        };
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let in_ty = m.func_ty(f32t, vec![i32t, i32t]);
        let in_fn = m.function("dx.op.loadInput.f32", in_ty, Some(Attr::ReadNone), false);
        let st_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
        let st_fn = m.function("dx.op.storeOutput.f32", st_ty, Some(Attr::NoUnwind), false);
        let st_i_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, i32t]);
        let st_i_fn = m.function("dx.op.storeOutput.i32", st_i_ty, Some(Attr::NoUnwind), false);
        let b = m.new_block();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k5 = m.i32(5);
        let col0 = m.i8(0);
        let a = m.call(b, in_fn, vec![k0, k0]);
        let x = m.call(b, in_fn, vec![k0, k1]);
        let y = m.call(b, in_fn, vec![k1, k0]);

        // Strict SV_Position output (sig_id 0): must NOT contract.
        let p_mul = m.bin(b, Bin::Mul, a, x);
        let p_add = m.bin(b, Bin::Add, p_mul, y);
        m.call(b, st_fn, vec![k5, k0, k0, col0, p_add]);

        // Non-strict color output (sig_id 1): MUST contract into FMad.
        let c_mul = m.bin(b, Bin::Mul, a, y);
        let c_add = m.bin(b, Bin::Add, c_mul, x);
        m.call(b, st_fn, vec![k5, k1, k0, col0, c_add]);

        // Explicitly pinned (e.g. BVH slab): must NOT contract.
        let pin_mul = m.bin(b, Bin::Mul, x, y);
        let pin_add = m.bin(b, Bin::Add, pin_mul, a);
        m.mark_strict_fp(pin_mul);
        m.mark_strict_fp(pin_add);
        m.call(b, st_fn, vec![k5, k1, k1, col0, pin_add]);

        // Bitcast float -> int consumer: must NOT contract.
        let bc_mul = m.bin(b, Bin::Mul, a, a);
        let bc_add = m.bin(b, Bin::Add, bc_mul, y);
        let bits = m.cast(b, Cast::Bitcast, bc_add, i32t);
        m.call(b, st_i_fn, vec![k5, k1, k1, col0, bits]);
        m.terminate(b, Term::Ret);

        m.optimise(ALL);
        m.contract_non_strict_fmad();
        m.drop_dead();

        let is_fmad = |v: V| -> bool {
            let V::Inst(id) = v else { return false };
            matches!(&m.insts[id as usize].op, Op::Call(f, args)
                if m.funcs[*f as usize].name == "dx.op.tertiary.f32"
                    && m.int_value(args[0]) == Some(46))
        };
        assert!(!is_fmad(p_add), "SV_Position output must remain strict");
        assert!(is_fmad(c_add), "non-strict color fmul+fadd must contract to FMad");
        assert!(!is_fmad(pin_add), "explicitly pinned op must remain strict");
        assert!(!is_fmad(bc_add), "bitcast-inspected float must remain strict");
        // Verify bitcode emits cleanly with fast_fp=true and no panic.
        let _bc = m.write();
    }

    #[test]
    fn fold_bitcast_fabs_fneg_and_dynamic_fsub_fmad_keep_ssa_valid() {
        let mut m = Module {
            fast_fp: true,
            strict_outputs: vec![0],
            ..Default::default()
        };
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let in_ty = m.func_ty(f32t, vec![i32t, i32t]);
        let in_fn = m.function("dx.op.loadInput.f32", in_ty, Some(Attr::ReadNone), false);
        let st_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
        let st_fn = m.function("dx.op.storeOutput.f32", st_ty, Some(Attr::NoUnwind), false);
        let b = m.new_block();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k5 = m.i32(5);
        let col0 = m.i8(0);
        let col1 = m.i8(1);
        let a = m.call(b, in_fn, vec![k0, k0]);
        let x = m.call(b, in_fn, vec![k0, k1]);
        let y = m.call(b, in_fn, vec![k1, k0]);

        // Non-strict bitcast abs -> FAbs.
        let ai = m.cast(b, Cast::Bitcast, a, i32t);
        let mabs = m.i32(0x7FFF_FFFF);
        let anded = m.bin(b, Bin::And, ai, mabs);
        let af = m.cast(b, Cast::Bitcast, anded, f32t);

        // Non-strict bitcast neg -> fsub -0.0, x.
        let xi = m.cast(b, Cast::Bitcast, x, i32t);
        let mneg = m.i32(0x8000_0000);
        let xored = m.bin(b, Bin::Xor, xi, mneg);
        let xf = m.cast(b, Cast::Bitcast, xored, f32t);

        // Non-strict dynamic fmul - fsub -> FMad with negated addend.
        let prod = m.bin(b, Bin::Mul, af, xf);
        let sub = m.bin(b, Bin::Sub, prod, y);
        m.call(b, st_fn, vec![k5, k1, k0, col0, sub]);

        // Strict SV_Position abs must stay bitcast+and.
        let pi = m.cast(b, Cast::Bitcast, y, i32t);
        let pand = m.bin(b, Bin::And, pi, mabs);
        let pf = m.cast(b, Cast::Bitcast, pand, f32t);
        m.call(b, st_fn, vec![k5, k0, k0, col1, pf]);
        m.terminate(b, Term::Ret);

        m.optimise_agx();
        assert!(super::super::check::ssa(&m).is_ok());

        let V::Inst(af_id) = af else { unreachable!() };
        assert!(matches!(
            &m.insts[af_id as usize].op,
            Op::Call(f, args)
                if m.funcs[*f as usize].name == "dx.op.unary.f32"
                    && m.int_value(args[0]) == Some(6)
        ));
        let V::Inst(xf_id) = xf else { unreachable!() };
        assert!(matches!(
            m.insts[xf_id as usize].op,
            Op::Bin(Bin::Sub, nz, src)
                if m.f32_value(nz).is_some_and(|v| v.to_bits() == (-0.0f32).to_bits())
                    && src == x
        ));
        let V::Inst(sub_id) = sub else { unreachable!() };
        assert!(matches!(
            &m.insts[sub_id as usize].op,
            Op::Call(f, args)
                if m.funcs[*f as usize].name == "dx.op.tertiary.f32"
                    && m.int_value(args[0]) == Some(46)
        ));
        let V::Inst(pf_id) = pf else { unreachable!() };
        assert!(matches!(
            m.insts[pf_id as usize].op,
            Op::Cast(Cast::Bitcast, _)
        ));
        let _bc = m.write();
    }

    #[test]
    fn fold_uniform_wave_reads_checks_cbv_handle_and_handles_create_handle() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1t = m.int(1);
        let void = m.void();
        let i8p = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let cb_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let ch_ty = m.func_ty(handle, vec![i32t, i8t, i32t, i32t, i1t]);
        let ch_fn = m.function("dx.op.createHandle", ch_ty, Some(Attr::ReadNone), false);
        let chb_ty = m.func_ty(handle, vec![i32t, i32t, i32t, i1t]);
        let chb_fn = m.function("dx.op.createHandleFromBinding", chb_ty, Some(Attr::ReadNone), false);
        let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
        let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.func_ty(cb_ret, vec![i32t, handle, i32t]);
        let cb_fn = m.function("dx.op.cbufferLoadLegacy.i32", cb_ty, Some(Attr::ReadOnly), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.func_ty(void, vec![handle]);
        let sink_fn = m.function("dx.op.sink", sink_ty, Some(Attr::NoUnwind), false);
        let b = m.new_block();
        let k0 = m.i32(0);
        let k2 = m.i8(2);
        let k57 = m.i32(57);
        let k59 = m.i32(59);
        let k217 = m.i32(217);
        let k218 = m.i32(218);
        let no = m.bool(false);
        let yes = m.bool(true);

        // Uniform root CBV (both createHandle and createHandleFromBinding) -> heap handle clears nonUniformIndex.
        let root_cb = m.call(b, ch_fn, vec![k57, k2, k0, k0, no]);
        let cb_u = m.call(b, cb_fn, vec![k59, root_cb, k0]);
        let idx_u = m.extract(b, cb_u, 0);
        let h_u = m.call(b, heap_fn, vec![k218, idx_u, no, yes]);
        m.call(b, sink_fn, vec![h_u]);

        let bind_cb = m.call(b, chb_fn, vec![k217, k0, k0, no]);
        let cb_u2 = m.call(b, cb_fn, vec![k59, bind_cb, k0]);
        let idx_u2 = m.extract(b, cb_u2, 0);
        let h_u2 = m.call(b, heap_fn, vec![k218, idx_u2, no, yes]);
        m.call(b, sink_fn, vec![h_u2]);

        // Divergent heap CBV -> cbufferLoadLegacy -> heap handle must keep nonUniformIndex.
        let tid = m.call(b, tid_fn, vec![k0, k0]);
        let div_cb = m.call(b, heap_fn, vec![k218, tid, no, yes]);
        let cb_d = m.call(b, cb_fn, vec![k59, div_cb, k0]);
        let idx_d = m.extract(b, cb_d, 0);
        let h_d = m.call(b, heap_fn, vec![k218, idx_d, no, yes]);
        m.call(b, sink_fn, vec![h_d]);
        m.terminate(b, Term::Ret);

        assert!(m.fold_uniform_wave_reads());
        let flag = |v: V| -> Option<i64> {
            let V::Inst(id) = v else { unreachable!() };
            let Op::Call(_, args) = &m.insts[id as usize].op else {
                unreachable!()
            };
            m.int_value(args[3])
        };
        assert_eq!(flag(h_u), Some(0));
        assert_eq!(flag(h_u2), Some(0));
        assert_ne!(flag(h_d), Some(0));
    }
}
