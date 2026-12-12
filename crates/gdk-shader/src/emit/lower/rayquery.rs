//! Lowers [`sites::Synthetic`] instructions (opaque, dual-opaque back-face,
//! and candidate-body loops) into DXIL 6.5+ inline `RayQuery` reading the TLAS
//! directly from Metal's `ResourceDescriptorHeap` via `createHandleFromHeap` +
//! `annotate(16, 0)`.

use super::super::sites::{self, Commit, Kind, Meaning, SPARES, Synthetic, Tmin};
use super::{Lower, Why};
use crate::emit::bitcode::{Attr, Bin, Cast, Term, V, pred};
use crate::ir::{Inst, Reg};

/// `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` (`0x200`): enables Apple Silicon's
/// hardware triangle-only traversal fast path.
const RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;
const RAY_FLAG_FORCE_OPAQUE: u32 = 0x1;
const RAY_FLAG_FORCE_NON_OPAQUE: u32 = 0x2;
/// `RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH` (`0x4`): for visibility-only
/// opaque queries (hit/miss only, no closest-hit distance or attributes),
/// hardware RT traversal stops at the first opaque triangle hit.
const RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x4;
const RAY_FLAG_CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
const RAY_FLAG_CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;

fn opaque_query_flags(site: &sites::Site, field_mask: u8) -> u32 {
    let mut flags = (site.flags & !RAY_FLAG_FORCE_NON_OPAQUE)
        | RAY_FLAG_FORCE_OPAQUE
        | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES;
    let needs_closest_attrs = site.needs_t()
        || field_mask != 0
        || site
            .outputs
            .iter()
            .any(|o| matches!(o.1, Meaning::HitKind | Meaning::BaryI | Meaning::BaryJ));
    if site.body.is_none() && !needs_closest_attrs {
        flags |= RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }
    flags
}

/// Live state of an open candidate-body `RayQuery` between `Trace` and `Committed`.
#[derive(Clone, Copy)]
pub(super) struct OpenQuery {
    rq: V,
    traced: V,
}

struct Ray {
    handle: V,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
    tmin: V,
}

impl Lower<'_> {
    /// Hoists `dx.op.allocateRayQuery` into `self.s.entry` (block 0) and reuses
    /// the handle across all sites sharing the same compile-time `raw_flags`.
    fn alloc_ray_query(&mut self, raw_flags: u32) -> V {
        if let Some(&rq) = self.ray_query_pool.get(&raw_flags) {
            return rq;
        }
        self.s.flags |= super::flags::RAY_QUERY;
        let entry = self.s.entry;
        let i32t = self.s.t.i32;
        let flags = self.s.m.i32(raw_flags);
        let rq = self.s.op(entry, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
        self.ray_query_pool.insert(raw_flags, rq);
        rq
    }

    /// Lowers a synthetic hardware `RayQuery` instruction emitted by [`sites`].
    pub(super) fn synthetic(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        s: Synthetic,
    ) -> Result<(), Why> {
        let site = sites::site(s.site).ok_or("a ray-query site not in the table")?;
        match s.kind {
            Kind::Init => {
                let zero = self.s.m.i32(0);
                for k in 0..SPARES {
                    self.write(inst, Reg::V(s.spare + k), zero, None);
                }
                Ok(())
            }
            Kind::Query => self.ray_query_opaque(inst, b, i, s, site),
            Kind::DualBackface => self.ray_dual_backface(inst, b, i, s, site),
            Kind::Trace => self.ray_trace(inst, b, i, s, site),
            Kind::Proceed => self.ray_proceed(inst, s),
            Kind::Candidate => self.ray_candidate(inst, b, i, s, site),
            Kind::Commit => self.ray_commit(inst, b, i, s, site),
            Kind::Committed => self.ray_committed(inst, b, i, s, site),
        }
    }

    fn ray_query_opaque(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        s: Synthetic,
        site: &sites::Site,
    ) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let Ray {
            handle,
            tmax,
            origin,
            direction,
            tmin,
        } = self.site_ray(inst, site)?;
        let (i1, i32t, f32t, void) = (self.s.t.i1, self.s.t.i32, self.s.t.f32, self.s.t.void);
        let (fls, zero, one, no_t) = (
            self.s.m.bool(false),
            self.s.m.i32(0),
            self.s.m.i32(1),
            self.s.m.f32(0),
        );
        let needs_t = site.needs_t();
        let needs_kind = site.outputs.iter().any(|o| o.1 == Meaning::HitKind);
        let needs_bary = site
            .outputs
            .iter()
            .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ));
        let field_mask = sites::committed_field_mask(s.site);
        let needs_fields = field_mask != 0;
        let any_hit_attrs = needs_t || needs_kind || needs_bary || needs_fields;

        // Force opaque + skip procedural primitives so Apple Silicon's hardware
        // RT intersector completes traversal in a single Proceed() with zero
        // shader callbacks; for visibility-only rays (no closest-hit attrs),
        // also end search on the first opaque hit.
        let raw_flags = opaque_query_flags(site, field_mask);
        let rq = self.alloc_ray_query(raw_flags);
        let c0 = self.cur;
        let valid = self.ray_valid(tmin, tmax, origin, direction);
        let run = match guard {
            Some(g) => self.s.m.bin(c0, Bin::And, g, valid),
            None => valid,
        };
        let gate = self.begin_guarded(Some(run));
        let d = self.cur;
        let mask = self.s.m.i32(site.mask);
        // Compile-time flags are already baked into `allocateRayQuery`; pass 0 dynamic flags.
        let mut args = vec![rq, handle, zero, mask];
        args.extend(origin);
        args.push(tmin);
        args.extend(direction);
        args.push(tmax);
        self.s.op(d, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
        let _ = self.s.op(d, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        let status = self.s.op(d, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        let hit = self.s.m.cmp(d, pred::EQ, status, one);

        let hit_vals = if any_hit_attrs {
            // Gate committed hit attribute/field queries inside `if (hit)` so
            // missed rays skip StateScalar/StateVector and Contribution loads.
            let hit_gate = self.begin_guarded(Some(hit));
            let h = self.cur;
            let mut hv = Vec::new();
            if needs_t {
                let t = self.s.op(h, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]);
                hv.push((t, no_t));
            }
            if needs_kind {
                let front = self.s.op(h, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq]);
                hv.push((front, fls));
            }
            if needs_bary {
                let [bi, bj] = self.query_barycentrics(h, rq, true);
                hv.push((bi, no_t));
                hv.push((bj, no_t));
            }
            if needs_fields {
                for v in self.query_fields(h, rq, true, field_mask) {
                    hv.push((v, zero));
                }
            }
            self.end_guarded(hit_gate, &hv)
        } else {
            Vec::new()
        };

        let mut values = vec![(hit, fls)];
        let mut hcur = 0usize;
        if needs_t {
            values.push((hit_vals[hcur], no_t));
            hcur += 1;
        }
        if needs_kind {
            values.push((hit_vals[hcur], fls));
            hcur += 1;
        }
        if needs_bary {
            values.push((hit_vals[hcur], no_t));
            values.push((hit_vals[hcur + 1], no_t));
            hcur += 2;
        }
        if needs_fields {
            for &v in &hit_vals[hcur..] {
                values.push((v, zero));
            }
        }
        let out = self.end_guarded(gate, &values);
        let j = self.cur;
        let mut cursor = 0usize;
        let hit = out[cursor];
        cursor += 1;
        let t_int = if needs_t {
            let v = self.as_int(out[cursor]);
            cursor += 1;
            Some(v)
        } else {
            None
        };
        let kind = if needs_kind {
            let f = out[cursor];
            cursor += 1;
            Some(self.hit_kind(j, f))
        } else {
            None
        };
        let bary_int: Vec<V> = if needs_bary {
            let b0 = self.as_int(out[cursor]);
            let b1 = self.as_int(out[cursor + 1]);
            cursor += 2;
            vec![b0, b1]
        } else {
            Vec::new()
        };
        let field_vals: Vec<V> = if needs_fields {
            out[cursor..].to_vec()
        } else {
            Vec::new()
        };
        let (mut regs, mut vals) = (Vec::new(), Vec::new());
        for &(reg, meaning) in site.outputs {
            let at_e = |l: &mut Self| -> Result<V, Why> {
                let v = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                l.i32_of(v)
            };
            let v = match meaning {
                Meaning::Hit | Meaning::Instance => self.s.m.select(j, hit, one, zero),
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => {
                    let e = at_e(self)?;
                    let t = t_int.ok_or("a committed-t output without t")?;
                    self.s.m.select(j, hit, t, e)
                }
                Meaning::HitKind => {
                    let e = at_e(self)?;
                    let k = kind.ok_or("a hit-kind output without front")?;
                    self.s.m.select(j, hit, k, e)
                }
                Meaning::BaryI | Meaning::BaryJ => {
                    let e = at_e(self)?;
                    let v = bary_int[usize::from(meaning == Meaning::BaryJ)];
                    self.s.m.select(j, hit, v, e)
                }
                Meaning::T => return Err("an output an opaque query cannot give"),
            };
            regs.push(Reg::V(reg));
            vals.push(v);
        }
        if needs_fields {
            for (reg, v) in s.committed_fields().into_iter().zip(field_vals) {
                regs.push(reg);
                vals.push(v);
            }
        }
        for (reg, v) in regs.into_iter().zip(vals) {
            self.write(inst, reg, v, guard);
        }
        Ok(())
    }

    /// Dual-opaque hardware replacement for single-block front/back-face sites:
    /// Query 1 (`CULL_FRONT_FACING_TRIANGLES`) commits the nearest back face;
    /// Query 2 (`CULL_BACK_FACING_TRIANGLES`, clamped to `back_t`) finds the
    /// nearest front face so the original body runs at most once with zero `Proceed()`.
    fn ray_dual_backface(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        s: Synthetic,
        site: &sites::Site,
    ) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("dual backface site without body")?;
        let guard = self.guard(b, i)?;
        let Ray {
            handle,
            tmax,
            origin,
            direction,
            tmin,
        } = self.site_ray(inst, site)?;
        let (i1, i32t, f32t, void) = (self.s.t.i1, self.s.t.i32, self.s.t.f32, self.s.t.void);
        let (fls, zero, one, no_t) = (
            self.s.m.bool(false),
            self.s.m.i32(0),
            self.s.m.i32(1),
            self.s.m.f32(0),
        );
        let base_flags = (site.flags & !RAY_FLAG_FORCE_NON_OPAQUE)
            | RAY_FLAG_FORCE_OPAQUE
            | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES;
        let rq_back = self.alloc_ray_query(base_flags | RAY_FLAG_CULL_FRONT_FACING_TRIANGLES);
        let rq_front = self.alloc_ray_query(base_flags | RAY_FLAG_CULL_BACK_FACING_TRIANGLES);
        let c0 = self.cur;
        let valid = self.ray_valid(tmin, tmax, origin, direction);
        let run = match guard {
            Some(g) => self.s.m.bin(c0, Bin::And, g, valid),
            None => valid,
        };
        let gate = self.begin_guarded(Some(run));
        let d = self.cur;
        let mask = self.s.m.i32(site.mask);

        // Query 1: nearest back-facing triangle.
        let mut back_args = vec![rq_back, handle, zero, mask];
        back_args.extend(origin);
        back_args.push(tmin);
        back_args.extend(direction);
        back_args.push(tmax);
        self.s.op(d, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &back_args);
        let _ = self.s.op(d, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq_back]);
        let back_status = self.s.op(d, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq_back]);
        let back_hit = self.s.m.cmp(d, pred::EQ, back_status, one);
        let bh_gate = self.begin_guarded(Some(back_hit));
        let bh = self.cur;
        let back_t_raw = self.s.op(bh, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq_back]);
        let back_t = self.end_guarded(bh_gate, &[(back_t_raw, tmax)])[0];

        // Query 2: nearest front-facing triangle strictly before `back_t` (or `tmax`).
        let d2 = self.cur;
        let mut front_args = vec![rq_front, handle, zero, mask];
        front_args.extend(origin);
        front_args.push(tmin);
        front_args.extend(direction);
        front_args.push(back_t);
        self.s.op(d2, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &front_args);
        let _ = self.s.op(d2, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq_front]);
        let front_status = self.s.op(d2, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq_front]);
        let front_hit = self.s.m.cmp(d2, pred::EQ, front_status, one);
        let fh_gate = self.begin_guarded(Some(front_hit));
        let fh = self.cur;
        let front_t_raw = self.s.op(fh, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq_front]);
        let front_t = self.end_guarded(fh_gate, &[(front_t_raw, no_t)])[0];

        let out = self.end_guarded(
            gate,
            &[(back_hit, fls), (back_t, no_t), (front_hit, fls), (front_t, no_t)],
        );
        let j = self.cur;
        let (back_hit, back_t_int, front_hit, front_t_int) = (
            out[0],
            self.as_int(out[1]),
            out[2],
            self.as_int(out[3]),
        );
        let hit_kind_front = self.s.m.i32(0xFE);
        let (mut regs, mut vals) = (Vec::new(), Vec::new());
        for &(reg, meaning) in site.outputs {
            let at_e = |l: &mut Self| -> Result<V, Why> {
                let v = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                l.i32_of(v)
            };
            let v = match meaning {
                Meaning::Hit | Meaning::Instance => self.s.m.select(j, back_hit, one, zero),
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => {
                    let e = at_e(self)?;
                    self.s.m.select(j, back_hit, back_t_int, e)
                }
                Meaning::HitKind => {
                    let e = at_e(self)?;
                    let k = self.s.m.i32(0xFF);
                    self.s.m.select(j, back_hit, k, e)
                }
                Meaning::BaryI | Meaning::BaryJ | Meaning::T => {
                    return Err("unsupported output on dual backface site");
                }
            };
            regs.push(Reg::V(reg));
            vals.push(v);
        }
        for &(reg, meaning) in body.candidates {
            let v = match meaning {
                Meaning::T => front_t_int,
                Meaning::HitKind => hit_kind_front,
                Meaning::Hit | Meaning::Instance => one,
                Meaning::Zero => zero,
                Meaning::BaryI | Meaning::BaryJ | Meaning::CommittedTOrEntry => {
                    return Err("unsupported candidate output on dual backface site");
                }
            };
            regs.push(Reg::V(reg));
            vals.push(v);
        }
        let front_flag = self.s.m.cast(j, Cast::ZExt, front_hit, i32t);
        regs.push(s.proceed());
        vals.push(front_flag);
        for (reg, v) in regs.into_iter().zip(vals) {
            self.write(inst, reg, v, guard);
        }
        Ok(())
    }

    fn site_ray(&mut self, inst: &Inst, site: &sites::Site) -> Result<Ray, Why> {
        let at = self
            .x
            .p
            .blocks
            .iter()
            .enumerate()
            .find_map(|(b, block)| {
                block
                    .insts
                    .iter()
                    .position(|i| i.machine.offset == site.view)
                    .map(|i| (b, i))
            })
            .ok_or("a ray-query site's structure view load is gone")?;
        let index = self.heap_index(at, 0, false)?;
        let c = self.cur;
        let false_v = self.s.m.bool(false);
        let raw = self.s.op(
            c,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.s.t.handle,
            218,
            &[index, false_v, false_v],
        );
        // DXIL resource kind 16 = RTAccelerationStructure.
        let handle = self.s.annotate(c, raw, 16, 0);
        self.heap[0] = true;

        let mut bits = Vec::with_capacity(8);
        for &r in &site.ray {
            let v = inst.read(Reg::V(r)).ok_or("an unread ray register")?;
            bits.push(self.i32_of(v)?);
        }
        let tmin_bits = match site.tmin {
            Tmin::Const(f) => self.s.m.i32(f.to_bits()),
            Tmin::Reg { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread t min register")?;
                self.i32_of(v)?
            }
        };
        bits.push(tmin_bits);
        let x: Vec<V> = bits.iter().map(|&b| self.as_float(b)).collect();
        Ok(Ray {
            handle,
            tmax: x[0],
            origin: [x[1], x[2], x[3]],
            direction: [x[4], x[5], x[6]],
            tmin: x[7],
        })
    }

    /// Rejects malformed rays before hardware `TraceRayInline`:
    /// requires `0.0 <= tmin <= tmax`, finite (non-NaN, non-Inf) origin and
    /// direction components, and a non-zero direction vector.
    fn ray_valid(&mut self, tmin: V, tmax: V, origin: [V; 3], direction: [V; 3]) -> V {
        let c = self.cur;
        let fzero = self.s.m.f32(0);
        let exp_mask = self.s.m.i32(0x7F80_0000);
        let abs_mask = self.s.m.i32(0x7FFF_FFFF);
        let izero = self.s.m.i32(0);

        let ge0 = self.s.m.cmp(c, pred::OLE, fzero, tmin);
        let le_max = self.s.m.cmp(c, pred::OLE, tmin, tmax);
        let mut valid = self.s.m.bin(c, Bin::And, ge0, le_max);

        for &v in &origin {
            let bits = self.as_int(v);
            let exp = self.s.m.bin(c, Bin::And, bits, exp_mask);
            let finite = self.s.m.cmp(c, pred::NE, exp, exp_mask);
            valid = self.s.m.bin(c, Bin::And, valid, finite);
        }
        let mut dir_or = izero;
        for &v in &direction {
            let bits = self.as_int(v);
            let exp = self.s.m.bin(c, Bin::And, bits, exp_mask);
            let finite = self.s.m.cmp(c, pred::NE, exp, exp_mask);
            valid = self.s.m.bin(c, Bin::And, valid, finite);
            dir_or = self.s.m.bin(c, Bin::Or, dir_or, bits);
        }
        let dir_mag = self.s.m.bin(c, Bin::And, dir_or, abs_mask);
        let dir_nz = self.s.m.cmp(c, pred::NE, dir_mag, izero);
        self.s.m.bin(c, Bin::And, valid, dir_nz)
    }

    fn ray_trace(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        s: Synthetic,
        site: &sites::Site,
    ) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let Ray {
            handle,
            tmax,
            origin,
            direction,
            tmin,
        } = self.site_ray(inst, site)?;
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        // Preserve `FORCE_NON_OPAQUE` (0x2) on candidate-body sites so
        // `Proceed()` stops at every triangle for the alpha-test body.
        let raw_flags = site.flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES;
        let rq = self.alloc_ray_query(raw_flags);
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let valid = self.ray_valid(tmin, tmax, origin, direction);
        let traced = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, valid),
            None => valid,
        };
        let (trace, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, trace, join));
        let mask = self.s.m.i32(site.mask);
        let mut args = vec![rq, handle, zero, mask];
        args.extend(origin);
        args.push(tmin);
        args.extend(direction);
        args.push(tmax);
        self.s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
        self.s.m.terminate(trace, Term::Br(join));
        self.cur = join;
        let alive = self.s.m.cast(join, Cast::ZExt, traced, i32t);
        self.write(inst, s.proceed(), alive, None);
        self.ray_queries.insert(s.site, OpenQuery { rq, traced });
        Ok(())
    }

    fn open_query(&self, s: Synthetic) -> Result<(V, V), Why> {
        let q = self
            .ray_queries
            .get(&s.site)
            .ok_or("a ray query used before its trace")?;
        Ok((q.rq, q.traced))
    }

    fn ray_proceed(&mut self, inst: &Inst, s: Synthetic) -> Result<(), Why> {
        let (rq, _) = self.open_query(s)?;
        let (i1, i32t) = (self.s.t.i1, self.s.t.i32);
        let prev = inst
            .read(s.proceed())
            .ok_or("an unread proceed flag")?;
        let prev = self.i32_of(prev)?;
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let alive = self.s.m.cmp(c, pred::NE, prev, zero);
        let (step, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(alive, step, join));
        let more = self.s.op(step, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        self.s.m.terminate(step, Term::Br(join));
        self.cur = join;
        let fls = self.s.m.bool(false);
        let phi = self.s.m.phi(join, i1);
        self.s.m.set_phi(phi, vec![(fls, c), (more, step)]);
        let flag = self.s.m.cast(join, Cast::ZExt, phi, i32t);
        self.write(inst, s.proceed(), flag, None);
        Ok(())
    }

    /// Queries only the subset of the 5 hit metadata fields requested in
    /// `field_mask` (avoiding unused global-VRAM `Contribution` loads op 214/215).
    fn query_fields(&mut self, c: usize, rq: V, committed: bool, field_mask: u8) -> Vec<V> {
        let i32t = self.s.t.i32;
        let zero = self.s.m.i32(0);
        let ops: [(u32, u32); 5] = [(202, 208), (214, 215), (201, 207), (203, 209), (204, 210)];
        let mut out = Vec::with_capacity(ops.len());
        for (slot, &(candidate, commit)) in ops.iter().enumerate() {
            if (field_mask & (1u8 << slot)) == 0 {
                out.push(zero);
                continue;
            }
            let op = if committed { commit } else { candidate };
            let mut v = self.s.op(c, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, op, &[rq]);
            if slot == 3 {
                let eight = self.s.m.i32(8);
                v = self.s.m.bin(c, Bin::Shl, v, eight);
            }
            out.push(v);
        }
        out
    }

    fn query_barycentrics(&mut self, c: usize, rq: V, committed: bool) -> [V; 2] {
        let f32t = self.s.t.f32;
        let op = if committed { 194 } else { 193 };
        let (i, j) = (self.s.m.i8(0), self.s.m.i8(1));
        let bi = self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, i]);
        let bj = self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, j]);
        [bi, bj]
    }

    fn hit_kind(&mut self, c: usize, front: V) -> V {
        let (f, k) = (self.s.m.i32(0xFE), self.s.m.i32(0xFF));
        self.s.m.select(c, front, f, k)
    }

    fn ray_candidate(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        s: Synthetic,
        site: &sites::Site,
    ) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a candidate at a site without a body")?;
        let (rq, _) = self.open_query(s)?;
        let (i1, f32t) = (self.s.t.i1, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let pflag = inst
            .read(s.proceed())
            .ok_or("an unread proceed flag at candidate")?;
        let pflag = self.i32_of(pflag)?;
        let zero = self.s.m.i32(0);
        let active = self.s.m.cmp(self.cur, pred::NE, pflag, zero);
        let cand_guard = match guard {
            Some(g) => Some(self.s.m.bin(self.cur, Bin::And, g, active)),
            None => Some(active),
        };
        let gate = self.begin_guarded(cand_guard);
        let c = self.cur;
        let needs_t = body.candidates.iter().any(|o| o.1 == Meaning::T);
        let needs_kind = body.candidates.iter().any(|o| o.1 == Meaning::HitKind);
        let needs_bary = body
            .candidates
            .iter()
            .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ));
        let t = needs_t
            .then(|| self.s.op(c, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 199, &[rq]));
        let front = needs_kind
            .then(|| self.s.op(c, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 191, &[rq]));
        let bary = needs_bary.then(|| self.query_barycentrics(c, rq, false));
        let mut regs = Vec::new();
        let mut values = Vec::new();
        for &(reg, meaning) in body.candidates {
            let v = match meaning {
                Meaning::T => self.as_int(t.ok_or("candidate t not read")?),
                Meaning::HitKind => self.hit_kind(c, front.ok_or("candidate front not read")?),
                Meaning::Hit | Meaning::Instance => self.s.m.i32(1),
                Meaning::BaryI | Meaning::BaryJ => {
                    let [bi, bj] = bary.ok_or("barycentrics not read")?;
                    self.as_int(if meaning == Meaning::BaryI { bi } else { bj })
                }
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => return Err("a candidate register the query cannot give"),
            };
            regs.push(Reg::V(reg));
            values.push((v, zero));
        }
        let field_mask = sites::candidate_field_mask(body);
        if field_mask != 0 {
            for (reg, v) in s
                .candidate_fields()
                .into_iter()
                .zip(self.query_fields(c, rq, false, field_mask))
            {
                regs.push(reg);
                values.push((v, zero));
            }
        }
        let out = self.end_guarded(gate, &values);
        for (reg, v) in regs.into_iter().zip(out) {
            self.write(inst, reg, v, guard);
        }
        Ok(())
    }

    fn ray_commit(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        s: Synthetic,
        site: &sites::Site,
    ) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a commit at a site without a body")?;
        let (rq, _) = self.open_query(s)?;
        let void = self.s.t.void;
        let guard = self.guard(b, i)?;
        let d = inst.read(Reg::V(body.decision)).ok_or("an unread decision register")?;
        let d = self.i32_of(d)?;
        let pflag = inst
            .read(s.proceed())
            .ok_or("an unread proceed flag at commit")?;
        let pflag = self.i32_of(pflag)?;
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let active = self.s.m.cmp(c, pred::NE, pflag, zero);
        let (p, value) = match body.commit {
            Commit::Eq(k) => (pred::EQ, k),
            Commit::Ne(k) => (pred::NE, k),
        };
        let want = self.s.m.i32(value);
        let yes = self.s.m.cmp(c, p, d, want);
        let yes = self.s.m.bin(c, Bin::And, active, yes);
        let yes = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, yes),
            None => yes,
        };
        let (commit, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(yes, commit, join));
        self.s.op(commit, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[rq]);
        self.s.m.terminate(commit, Term::Br(join));
        self.cur = join;
        Ok(())
    }

    fn ray_committed(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        s: Synthetic,
        site: &sites::Site,
    ) -> Result<(), Why> {
        let (rq, traced) = self.open_query(s)?;
        let (i1, i32t, f32t) = (self.s.t.i1, self.s.t.i32, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let run = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, traced),
            None => traced,
        };
        let gate = self.begin_guarded(Some(run));
        let d = self.cur;
        let status = self.s.op(d, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        let (fls, zero, one, no_t) = (
            self.s.m.bool(false),
            self.s.m.i32(0),
            self.s.m.i32(1),
            self.s.m.f32(0),
        );
        let hit = self.s.m.cmp(d, pred::EQ, status, one);
        let needs_t = site.needs_t();
        let needs_kind = site.outputs.iter().any(|o| o.1 == Meaning::HitKind);
        let needs_bary = site
            .outputs
            .iter()
            .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ));
        let field_mask = sites::committed_field_mask(s.site);
        let needs_fields = field_mask != 0;
        let any_hit_attrs = needs_t || needs_kind || needs_bary || needs_fields;

        let hit_vals = if any_hit_attrs {
            let hit_gate = self.begin_guarded(Some(hit));
            let h = self.cur;
            let mut hv = Vec::new();
            if needs_t {
                let t = self.s.op(h, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]);
                hv.push((t, no_t));
            }
            if needs_kind {
                let front = self.s.op(h, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq]);
                hv.push((front, fls));
            }
            if needs_bary {
                let [bi, bj] = self.query_barycentrics(h, rq, true);
                hv.push((bi, no_t));
                hv.push((bj, no_t));
            }
            if needs_fields {
                for v in self.query_fields(h, rq, true, field_mask) {
                    hv.push((v, zero));
                }
            }
            self.end_guarded(hit_gate, &hv)
        } else {
            Vec::new()
        };

        let mut values = vec![(hit, fls)];
        let mut hcur = 0usize;
        if needs_t {
            values.push((hit_vals[hcur], no_t));
            hcur += 1;
        }
        if needs_kind {
            values.push((hit_vals[hcur], fls));
            hcur += 1;
        }
        if needs_bary {
            values.push((hit_vals[hcur], no_t));
            values.push((hit_vals[hcur + 1], no_t));
            hcur += 2;
        }
        if needs_fields {
            for &v in &hit_vals[hcur..] {
                values.push((v, zero));
            }
        }
        let out = self.end_guarded(gate, &values);
        let j = self.cur;
        let mut cursor = 0usize;
        let hit = out[cursor];
        cursor += 1;
        let t_int = if needs_t {
            let v = self.as_int(out[cursor]);
            cursor += 1;
            Some(v)
        } else {
            None
        };
        let kind = if needs_kind {
            let f = out[cursor];
            cursor += 1;
            Some(self.hit_kind(j, f))
        } else {
            None
        };
        let bary_int: Vec<V> = if needs_bary {
            let b0 = self.as_int(out[cursor]);
            let b1 = self.as_int(out[cursor + 1]);
            cursor += 2;
            vec![b0, b1]
        } else {
            Vec::new()
        };
        let field_vals: Vec<V> = if needs_fields {
            out[cursor..].to_vec()
        } else {
            Vec::new()
        };
        let (mut regs, mut vals) = (Vec::new(), Vec::new());
        for &(reg, meaning) in site.outputs {
            let at_e = |l: &mut Self| -> Result<V, Why> {
                let v = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                l.i32_of(v)
            };
            let v = match meaning {
                Meaning::Hit | Meaning::Instance => self.s.m.select(j, hit, one, zero),
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => {
                    let e = at_e(self)?;
                    let t = t_int.ok_or("a committed-t output without t")?;
                    self.s.m.select(j, hit, t, e)
                }
                Meaning::HitKind => {
                    let e = at_e(self)?;
                    let k = kind.ok_or("a hit-kind output without front")?;
                    self.s.m.select(j, hit, k, e)
                }
                Meaning::BaryI | Meaning::BaryJ => {
                    let e = at_e(self)?;
                    let v = bary_int[usize::from(meaning == Meaning::BaryJ)];
                    self.s.m.select(j, hit, v, e)
                }
                Meaning::T => return Err("an output the committed hit cannot give"),
            };
            regs.push(Reg::V(reg));
            vals.push(v);
        }
        if needs_fields {
            regs.extend(s.committed_fields());
            vals.extend(field_vals);
        }
        for (reg, v) in regs.into_iter().zip(vals) {
            self.write(inst, reg, v, guard);
        }
        Ok(())
    }
}

#[cfg(test)]
mod visibility_flag_tests {
    use super::sites::{Meaning, Site, Tmin};
    use super::{
        RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, RAY_FLAG_FORCE_OPAQUE,
        RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES, opaque_query_flags,
    };

    fn test_site(outputs: &'static [(u8, Meaning)]) -> Site {
        Site {
            entry: 0,
            exit: 0,
            test: 0,
            bottom: None,
            ray: [0; 7],
            view: 0,
            roots: &[],
            flags: 0,
            mask: 0xFF,
            tmin: Tmin::Const(0.0),
            outputs,
            loads: &[],
            body: None,
            pair: None,
        }
    }

    #[test]
    fn visibility_only_opaque_query_sets_accept_first_hit() {
        let vis = test_site(&[(0, Meaning::Hit), (1, Meaning::Zero)]);
        let flags = opaque_query_flags(&vis, 0);
        assert_ne!(flags & RAY_FLAG_FORCE_OPAQUE, 0);
        assert_ne!(flags & RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES, 0);
        assert_ne!(flags & RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0);

        // Closest-hit distance or attributes must not terminate early.
        let with_t = test_site(&[(0, Meaning::Hit), (1, Meaning::CommittedTOrEntry)]);
        assert_eq!(
            opaque_query_flags(&with_t, 0) & RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
            0
        );
        let with_bary = test_site(&[(0, Meaning::Hit), (1, Meaning::BaryI)]);
        assert_eq!(
            opaque_query_flags(&with_bary, 0) & RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
            0
        );
        assert_eq!(
            opaque_query_flags(&vis, 1) & RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
            0
        );
    }
}
