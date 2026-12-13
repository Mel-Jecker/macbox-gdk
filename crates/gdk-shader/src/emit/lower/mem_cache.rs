//! Dominating & guard-scoped per-page cache for title-memory page-table lookups
//! (`Lower::memory`), plus optional single-exit coalescing of read-miss marks.
//!
//! Many GPU shaders (especially SW BVH4 ray-tracing and instance-node traversal)
//! issue consecutive reads to adjacent fields of the same aligned struct or node
//! (`base | 48`, `base | 52`, `base | 56`, or `aligned_base + 64, +76, ..., +108`).
//! Without caching, each access repeats the full two-level page-table walk,
//! `createHandleFromHeap`, and miss-marking branch + `atomicBinOp`.
//!
//! Entries recorded at `guard_depth == 0` (the unconditional spine of an IR
//! block) are reused in any IR block dominated by the recording block. Entries
//! recorded inside `begin_guarded` (`guard_depth > 0`) live on a per-guard
//! frame stack and are popped on `end_guarded`, so guarded accesses reuse
//! lookups within their own guard scope without leaking SSA values past the
//! join block.

use super::*;
use crate::emit::bitcode::PageKey;

/// One cached title-memory page lookup.
#[derive(Clone, Copy)]
struct CachedPage {
    ir_block: usize,
    view: V,
    start: V,
    entry: V,
    block: V,
    l1: V,
    miss: V,
    /// Handles created in a dominating scope: `[srv, uav, uav_coherent]`, each
    /// paired with the IR block that created it so dominance is checked per kind.
    handles: [Option<(usize, V)>; 3],
    /// Lanes for which a miss mark was already emitted in this scope:
    /// `None` = none yet, `Some(None)` = all active lanes, `Some(Some(g))` =
    /// lanes where `g` held.
    miss_marked: Option<Option<V>>,
    /// Lanes for which a write mark (covering both hit and miss bits for this
    /// page) was already emitted in this scope.
    write_marked: Option<Option<V>>,
}

impl CachedPage {
    /// Record marks for this access, replacing guarded marks with an
    /// unguarded mark when all active lanes are covered.
    fn record_marks(&mut self, write: bool, active: Option<V>) -> bool {
        let mut updated = false;
        if write && (self.write_marked.is_none() || active.is_none()) {
            self.write_marked = Some(active);
            updated = true;
        }
        if self.miss_marked.is_none() || active.is_none() {
            self.miss_marked = Some(active);
            updated = true;
        }
        updated
    }
}

/// Scope frame pushed by `begin_guarded` and popped by `end_guarded`.
struct GuardFrame {
    entries: Vec<(PageKey, CachedPage)>,
    saved_miss: Option<V>,
}

#[derive(Default)]
pub(super) struct MemCache {
    /// Immediate dominator per IR block (`usize::MAX` if unreachable).
    ir_idom: Vec<usize>,
    /// Depth-0 spine cache entries indexed by canonical 64 KiB page key.
    entries: Map<PageKey, Vec<CachedPage>>,
    /// Guard-scoped cache frames around `self.cur`.
    guard_frames: Vec<GuardFrame>,
    /// Coalesce per-read miss marks into a single per-thread first-miss-wins
    /// slot flushed once before `Term::Ret` (`Mac::coalesce_read_misses`).
    pub(super) coalesce: bool,
    /// Current SSA value of the thread's first learnable read-miss entry
    /// (`0` = none yet, `>= 4096` = first uncovered page-table entry).
    cur_miss: Option<V>,
    /// Outgoing coalesced read-miss SSA value per IR block.
    miss_out: Vec<Option<V>>,
    /// IR-block entry phis for `cur_miss`, populated in `fill_phis`.
    miss_phis: Vec<(V, usize)>,
    /// Exit DXIL blocks (`LaneExit::End`) paired with their `cur_miss` value.
    ret_flushes: Vec<(usize, V)>,
    /// True once at least one title-memory read recorded a coalesced miss.
    had_coalesced_read_miss: bool,
}

impl MemCache {
    /// Computes the immediate-dominator tree of reachable IR blocks in `order`
    /// (Cooper-Harvey-Kennedy).
    pub(super) fn init_dominators(&mut self, blocks: &[Block], rpo: &[usize], order: &[usize]) {
        let n = blocks.len();
        self.ir_idom = vec![usize::MAX; n];
        if order.is_empty() {
            return;
        }
        let entry = order[0];
        self.ir_idom[entry] = entry;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &blocks[b].preds {
                    if self.ir_idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while rpo[x] > rpo[y] {
                            x = self.ir_idom[x];
                        }
                        while rpo[y] > rpo[x] {
                            y = self.ir_idom[y];
                        }
                    }
                    new = x;
                }
                if self.ir_idom[b] != new {
                    self.ir_idom[b] = new;
                    changed = true;
                }
            }
        }
    }

    /// Enables single-exit coalesced read-miss tracking when requested and the
    /// CFG entry block has no reachable backedge predecessors.
    pub(super) fn init_coalesce(
        &mut self,
        blocks: &[Block],
        rpo: &[usize],
        order: &[usize],
        enable: bool,
    ) {
        let entry_has_pred = order
            .first()
            .is_some_and(|&entry| blocks[entry].preds.iter().any(|&q| rpo[q] != usize::MAX));
        self.coalesce = enable && !order.is_empty() && !entry_has_pred;
        if self.coalesce {
            self.miss_out = vec![None; blocks.len()];
        }
    }

    pub(super) fn push_guard(&mut self) {
        self.guard_frames.push(GuardFrame {
            entries: Vec::new(),
            saved_miss: self.cur_miss,
        });
    }

    /// Pops the innermost guard frame, returning its saved coalesced miss value.
    pub(super) fn pop_guard(&mut self) -> Option<V> {
        self.guard_frames
            .pop()
            .expect("balanced guard frames")
            .saved_miss
    }

    #[inline]
    pub(super) fn guard_depth(&self) -> usize {
        self.guard_frames.len()
    }

    #[inline]
    pub(super) fn cur_miss(&self) -> Option<V> {
        self.cur_miss
    }

    #[inline]
    pub(super) fn set_cur_miss(&mut self, miss: Option<V>) {
        self.cur_miss = miss;
    }

    /// Whether IR block `a` dominates IR block `b`.
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        if a == b {
            return true;
        }
        let n = self.ir_idom.len();
        if a >= n || b >= n || self.ir_idom[b] == usize::MAX {
            return false;
        }
        loop {
            let parent = self.ir_idom[b];
            if parent == a {
                return true;
            }
            if parent == b || parent == usize::MAX {
                return false;
            }
            b = parent;
        }
    }
}

fn handle_slot(write: bool, coherent: bool) -> usize {
    if coherent {
        2
    } else if write {
        1
    } else {
        0
    }
}

impl Lower<'_> {
    /// Initializes `cur_miss` at the entry of reachable IR block `b`.
    pub(super) fn mem_cache_enter_block(&mut self, b: usize, preds: &[usize]) {
        if !self.mem_cache.coalesce {
            return;
        }
        let cur = if preds.is_empty() {
            self.s.m.i32(0)
        } else if preds.len() == 1 && self.rpo[preds[0]] < self.rpo[b] {
            self.mem_cache.miss_out[preds[0]].expect("rpo pred lowered")
        } else {
            let phi = self.s.m.phi(self.cur, self.s.t.i32);
            self.mem_cache.miss_phis.push((phi, b));
            phi
        };
        self.mem_cache.cur_miss = Some(cur);
    }

    /// Records the outgoing `cur_miss` value for IR block `b`.
    pub(super) fn mem_cache_leave_block(&mut self, b: usize) {
        debug_assert_eq!(self.mem_cache.guard_depth(), 0);
        if self.mem_cache.coalesce {
            self.mem_cache.miss_out[b] = self.mem_cache.cur_miss;
        }
    }

    /// Notes a `LaneExit::End` DXIL block so its coalesced read-miss value can
    /// be flushed once before `Term::Ret` after all IR blocks are lowered.
    pub(super) fn mem_cache_note_ret(&mut self, ret_block: usize) {
        if self.mem_cache.coalesce
            && let Some(miss) = self.mem_cache.cur_miss
        {
            self.mem_cache.ret_flushes.push((ret_block, miss));
        }
    }

    /// Reconciles `cur_miss` across a `begin_guarded` / `end_guarded` join when
    /// a coalesced title-memory read occurred inside the guarded branch.
    pub(super) fn mem_cache_join_guard(
        &mut self,
        head: usize,
        then: usize,
        join: usize,
        saved_miss: Option<V>,
    ) {
        if !self.mem_cache.coalesce {
            return;
        }
        let (Some(inside), Some(outside)) = (self.mem_cache.cur_miss, saved_miss) else {
            return;
        };
        if inside != outside {
            let phi = self.s.m.phi(join, self.s.t.i32);
            self.s.m.set_phi(phi, vec![(inside, then), (outside, head)]);
            self.mem_cache.cur_miss = Some(phi);
        }
    }

    /// Records a branchless first-miss-wins update to `cur_miss` for a
    /// title-memory read. Only non-block-0 misses (`entry >= 4096`) carry a
    /// learnable 64 KiB page address on Metal; skipping block 0 prevents
    /// speculative null-pointer reads from shadowing a real uncovered wrap.
    pub(super) fn record_coalesced_read_miss(
        &mut self,
        entry: V,
        miss: V,
        active: Option<V>,
    ) {
        let c = self.cur;
        let mut m = match active {
            Some(a) => self.s.m.bin(c, Bin::And, miss, a),
            None => miss,
        };
        let k4096 = self.s.m.i32(4096);
        let valid = self.s.m.cmp(c, pred::IUGE, entry, k4096);
        m = self.s.m.bin(c, Bin::And, m, valid);
        let zero = self.s.m.i32(0);
        let cur = self.mem_cache.cur_miss.expect("coalesce active");
        // Last-miss-wins saves 2 ALU ops per page walk while still recording a
        // valid non-block-0 uncovered page-table entry on exit.
        let next = if cur == zero {
            self.s.m.select(c, m, entry, zero)
        } else {
            self.s.m.select(c, m, entry, cur)
        };
        self.mem_cache.cur_miss = Some(next);
        self.mem_cache.had_coalesced_read_miss = true;
    }

    /// Emits a single exit-time read-miss flush before `Term::Ret` on every
    /// exit block whose coalesced miss slot can be non-zero.
    pub(super) fn finish_coalesced_read_misses(&mut self) {
        if !self.mem_cache.had_coalesced_read_miss {
            return;
        }
        let zero = self.s.m.i32(0);
        let flushes = std::mem::take(&mut self.mem_cache.ret_flushes);
        for (ret_blk, miss) in flushes {
            if miss == zero {
                continue;
            }
            let bitmap = self.s.memory_dirty_handle();
            self.s.m.clear_terminator(ret_blk);
            self.cur = ret_blk;
            let has = self.s.m.cmp(ret_blk, pred::NE, miss, zero);
            let at = self.begin_guarded(Some(has));
            self.mark_memory_bit(bitmap, miss);
            self.end_guarded(at, &[]);
            self.s.m.terminate(self.cur, Term::Ret);
        }
    }

    /// Populates the IR-block entry phis created for `cur_miss`.
    pub(super) fn fill_miss_phis(&mut self) {
        let p = self.x.p;
        for (phi, b) in std::mem::take(&mut self.mem_cache.miss_phis) {
            let mut incoming = Vec::new();
            for &q in &p.blocks[b].preds {
                let Some(qb) = self.tail[q] else { continue };
                let qb = self.edges.get(&(q, b)).copied().unwrap_or(qb);
                let val = self.mem_cache.miss_out[q].expect("miss_out lowered");
                incoming.push((val, qb));
            }
            self.s.m.set_phi(phi, incoming);
        }
    }

    /// Builds a resource-heap handle for page-table view index `view` with the
    /// SRV/UAV/coherent properties requested.
    pub(super) fn memory_view_handle(&mut self, view: V, write: bool, coherent: bool) -> V {
        let c = self.cur;
        let (view, props) = if write || coherent {
            let one = self.s.m.i32(1);
            let coh = if coherent { 0x4000 } else { 0 };
            (self.s.m.bin(c, Bin::Add, view, one), (11 | 0x1000 | coh, 0))
        } else {
            (view, (11, 0))
        };
        let handle = self.s.heap_handle(c, view, false, true, props);
        // Pages written here are marked in the page table's bitmap.
        self.s.view_index.remove(&handle);
        handle
    }

    fn cached_memory_entry(&mut self, page: CachedPage, lo: V, handle: V) -> MemoryEntry {
        MemoryEntry {
            handle,
            offset: self.s.m.bin(self.cur, Bin::Sub, lo, page.start),
            entry: page.entry,
            block: page.block,
            l1: page.l1,
            miss: page.miss,
        }
    }

    /// Looks up `(hi:lo)` in the guard-scoped and dominating page-table caches,
    /// returning the resolved [`MemoryEntry`] and whether a dominating lookup
    /// already emitted the required mark (write mark for writes, miss mark for
    /// reads) for a superset of `active` lanes. On a miss, performs the
    /// page-table walk and records it in the current guard frame (or depth-0
    /// spine when unguarded).
    pub(super) fn memory_lookup_cached(
        &mut self,
        lo: V,
        hi: V,
        bytes: u32,
        write: bool,
        coherent: bool,
        active: Option<V>,
    ) -> (MemoryEntry, bool) {
        let needs_fresh_handle = !write
            && bytes > 4
            && self.x.mac.cross_page_reads
            && !self.pages.one_page
            && self.s.m.can_cross_64k_page(lo, bytes);
        let slot = handle_slot(write, coherent);
        let cur_ir = self.cur_ir;
        let mark_covered = |mark: Option<Option<V>>| match mark {
            Some(None) => true,
            Some(Some(g)) => active == Some(g),
            None => false,
        };

        if !self.paired || self.x.mac.agx_fast_valu != 0 {
            let key = self.s.m.memory_page_key(lo, hi);
            let depth = self.mem_cache.guard_frames.len();

            // 1. Search enclosing guard frames from innermost to outermost.
            let guard_hit = (0..depth).rev().find_map(|fi| {
                self.mem_cache.guard_frames[fi]
                    .entries
                    .iter()
                    .position(|(k, _)| *k == key)
                    .map(|ei| (fi, ei))
            });
            if let Some((fi, ei)) = guard_hit {
                let mut e = self.mem_cache.guard_frames[fi].entries[ei].1;
                let cached_handle = if needs_fresh_handle {
                    None
                } else {
                    e.handles[slot].map(|(_, h)| h)
                };
                let already_marked = mark_covered(if write { e.write_marked } else { e.miss_marked });
                let mut updated = false;
                let handle = match cached_handle {
                    Some(h) => h,
                    None => {
                        let h = self.memory_view_handle(e.view, write, coherent);
                        if !needs_fresh_handle {
                            e.handles[slot] = Some((cur_ir, h));
                            updated = true;
                        }
                        h
                    }
                };
                if !already_marked {
                    updated |= e.record_marks(write, active);
                }
                if updated {
                    if fi + 1 == depth {
                        self.mem_cache.guard_frames[fi].entries[ei].1 = e;
                    } else {
                        self.mem_cache.guard_frames[depth - 1]
                            .entries
                            .push((key, e));
                    }
                }
                return (self.cached_memory_entry(e, lo, handle), already_marked);
            }

            // 2. Search dominating depth-0 spine entries (most-recent/deepest first
            //    so derived entries carrying newly cached handles or write marks win).
            //    In paired wave64 mode, restrict spine hits to the same IR block so
            //    cached view/start/handle registers never stretch across loop headers.
            let hit_idx = self.mem_cache.entries.get(&key).and_then(|list| {
                list.iter().rposition(|e| {
                    if self.paired {
                        e.ir_block == cur_ir
                    } else {
                        self.mem_cache.dominates(e.ir_block, cur_ir)
                    }
                })
            });
            if let Some(idx) = hit_idx {
                let mut e = self.mem_cache.entries[&key][idx];
                let cached_handle = if needs_fresh_handle {
                    None
                } else {
                    e.handles[slot]
                        .filter(|&(hb, _)| self.mem_cache.dominates(hb, cur_ir))
                        .map(|(_, h)| h)
                };
                let already_marked = mark_covered(if write { e.write_marked } else { e.miss_marked });
                let mut updated = false;
                let handle = match cached_handle {
                    Some(h) => h,
                    None => {
                        let h = self.memory_view_handle(e.view, write, coherent);
                        if !needs_fresh_handle {
                            e.handles[slot] = Some((cur_ir, h));
                            updated = true;
                        }
                        h
                    }
                };
                if !already_marked {
                    updated |= e.record_marks(write, active);
                }
                if updated {
                    if depth == 0 {
                        // Only mutate the depth-0 entry in place when recorded
                        // in the same IR block; otherwise record a new entry
                        // dominated by `cur_ir` so non-dominated blocks never
                        // see a handle or mark created below them.
                        if e.ir_block == cur_ir {
                            let list = self.mem_cache.entries.get_mut(&key).unwrap();
                            if !needs_fresh_handle && list[idx].handles[slot].is_none() {
                                list[idx].handles[slot] = Some((cur_ir, handle));
                            }
                            if !already_marked {
                                list[idx].record_marks(write, active);
                            }
                        } else {
                            // Keep `handles[slot]` only if it already dominates `cur_ir`
                            // or was just created in `cur_ir`.
                            let mut derived = e;
                            derived.ir_block = cur_ir;
                            for hs in &mut derived.handles {
                                if let Some((hb, _)) = *hs
                                    && !self.mem_cache.dominates(hb, cur_ir)
                                {
                                    *hs = None;
                                }
                            }
                            if !needs_fresh_handle {
                                derived.handles[slot] = Some((cur_ir, handle));
                            }
                            self.mem_cache
                                .entries
                                .get_mut(&key)
                                .unwrap()
                                .push(derived);
                        }
                    } else {
                        self.mem_cache.guard_frames[depth - 1]
                            .entries
                            .push((key, e));
                    }
                }
                return (self.cached_memory_entry(e, lo, handle), already_marked);
            }

            // 3. Cache miss: walk the page table and record in the current scope.
            let (me, view, start) = self.memory_entry_raw(lo, hi, write, coherent);
            let mut handles = [None; 3];
            if !needs_fresh_handle {
                handles[slot] = Some((cur_ir, me.handle));
            }
            let cached = CachedPage {
                ir_block: cur_ir,
                view,
                start,
                entry: me.entry,
                block: me.block,
                l1: me.l1,
                miss: me.miss,
                handles,
                miss_marked: Some(active),
                write_marked: write.then_some(active),
            };
            if depth == 0 {
                self.mem_cache
                    .entries
                    .entry(key)
                    .or_default()
                    .push(cached);
            } else {
                self.mem_cache.guard_frames[depth - 1]
                    .entries
                    .push((key, cached));
            }
            return (me, false);
        }

        let (me, _, _) = self.memory_entry_raw(lo, hi, write, coherent);
        (me, false)
    }

    /// `(hi:lo) + x` with `x` zero-extended, or sign-extended when
    /// `negative` says its top bit means it. Splits aligned constant offsets
    /// `k = k_hi + k_lo` so sibling offsets on the same aligned base share
    /// one carry and one [`PageKey`].
    pub(super) fn add64(&mut self, lo: V, hi: V, x: V, negative: bool) -> (V, V) {
        if !negative && let Some(k) = self.s.m.int_value(x).map(|v| v as u32) {
            if k == 0 {
                return (lo, hi);
            }
            let tz = self.s.m.known_low_zeros(lo).min(16);
            let align_mask = (1u32 << tz) - 1;
            let k_hi = k & !align_mask;
            let k_lo = k & align_mask;
            if k_hi == 0 {
                let kv = self.s.m.i32(k_lo);
                return (self.s.m.bin(self.cur, Bin::Or, lo, kv), hi);
            }
            if k_lo != 0 {
                let kv_hi = self.s.m.i32(k_hi);
                let (mid_lo, mid_hi) = self.raw_add64(lo, hi, kv_hi, false);
                let kv_lo = self.s.m.i32(k_lo);
                return (self.s.m.bin(self.cur, Bin::Or, mid_lo, kv_lo), mid_hi);
            }
        }
        self.raw_add64(lo, hi, x, negative)
    }

    fn raw_add64(&mut self, lo: V, hi: V, x: V, negative: bool) -> (V, V) {
        let c = self.cur;
        let sum = self.s.m.bin(c, Bin::Add, lo, x);
        let carry = self.s.m.cmp(c, pred::IULT, sum, lo);
        let carry = self.s.m.cast(c, Cast::ZExt, carry, self.s.t.i32);
        let hi = self.s.m.bin(c, Bin::Add, hi, carry);
        let hi = if negative {
            let all = self.s.m.i32(u32::MAX);
            self.s.m.bin(c, Bin::Add, hi, all)
        } else {
            hi
        };
        (sum, hi)
    }

    /// Title memory at a raw GPU address (: the unified-memory
    /// item). Every access to an address the program computes goes through
    /// here: scalar and global loads, stores and atomics, the BVH node
    /// fetch, and in a program that uses title memory its root SRVs and UAVs
    /// ([`Self::raw_view`]). `(hi:lo)` is the 64-bit address of the access's
    /// first byte (`hi` holds bits 32-47), `bytes` its size, `write` whether
    /// it stores or does atomics, `active` the lanes that access (`None`:
    /// all; the others look up but mark nothing). Returns a raw buffer handle
    /// (read-write with `write`) and the address's byte offset in it; the
    /// access's dwords follow at `+ 4k`. Memory no host copy holds is the
    /// null view: reads give 0, writes are dropped. Contract (`emit` "Title
    /// memory"): a page table in the root SRV `t0` of
    /// [`super::shader::MEMORY_SPACE`]; the root UAV `u0` there takes a bit
    /// per page written and per page or 256 MiB region missed. May end in a
    /// new block: callers take [`Lower::cur`] afresh.
    // shortcut: one lookup per access, so its bytes are taken to lie in one
    // host copy of title memory (any access within a 64 KiB page does);
    // with `Mac::cross_page_reads` a read's next page is looked up (`pages`).
    pub(crate) fn memory(
        &mut self,
        lo: V,
        hi: V,
        bytes: u32,
        write: bool,
        coherent: bool,
        active: Option<V>,
    ) -> (V, V) {
        if write {
            self.writes_title_memory = true;
        }
        let (e, already_marked) =
            self.memory_lookup_cached(lo, hi, bytes, write, coherent, active);
        if write {
            if !already_marked {
                let c = self.cur;
                // Writes always mark (written or missed pages).
                let missed = self.memory_mark_index(e.entry, e.block, e.l1);
                let first = self.s.m.select(c, e.miss, missed, e.entry);
                let bitmap = self.s.memory_dirty_handle();
                self.mark_memory_bit_if_clear(bitmap, first, active);
            }
        } else if !already_marked {
            if self.mem_cache.coalesce {
                self.record_coalesced_read_miss(e.entry, e.miss, active);
            } else {
                let c = self.cur;
                let marks = match active {
                    Some(a) => Some(self.s.m.bin(c, Bin::And, e.miss, a)),
                    None => Some(e.miss),
                };
                let bitmap = self.s.memory_dirty_handle();
                let at = self.begin_guarded(marks);
                let missed = self.memory_mark_index(e.entry, e.block, e.l1);
                self.mark_memory_bit(bitmap, missed);
                self.end_guarded(at, &[]);
            }
        }
        let may_cross = bytes > 1 && self.s.m.can_cross_64k_page(lo, bytes);
        if write && may_cross {
            // A multi-byte write crossing a 64 KiB boundary can enter another
            // 256 MiB region or cross 4 GiB, so look up its last byte in the
            // page table rather than offsetting `e.entry`.
            let c = self.cur;
            let k = |l: &mut Self, x: u32| l.s.m.i32(x);
            let (last, k16, mask) = (k(self, bytes - 1), k(self, 16), k(self, 0xFFFF));
            let (end_lo, end_hi) = self.add64(lo, hi, last, false);
            let end_hi = self.s.m.bin(c, Bin::And, end_hi, mask);
            let a = self.s.m.bin(c, Bin::LShr, lo, k16);
            let b = self.s.m.bin(c, Bin::LShr, end_lo, k16);
            let crossed = self.s.m.cmp(c, pred::NE, a, b);
            let t = self.s.m.bool(true);
            let not_miss = self.s.m.bin(c, Bin::Xor, e.miss, t);
            let mut cross = self.s.m.bin(c, Bin::And, not_miss, crossed);
            if let Some(a) = active {
                cross = self.s.m.bin(c, Bin::And, cross, a);
            }
            let bitmap = self.s.memory_dirty_handle();
            let at = self.begin_guarded(Some(cross));
            let (entry2, block2, l1_2) = self.memory_page(end_lo, end_hi);
            let second = self.memory_mark_index(entry2, block2, l1_2);
            self.mark_memory_bit(bitmap, second);
            self.end_guarded(at, &[]);
        }
        if !write && bytes > 4 && may_cross && self.x.mac.cross_page_reads && !self.pages.one_page {
            self.page_tail(lo, hi, bytes, e.handle, e.offset, active);
        }
        (e.handle, e.offset)
    }

    /// Bitmap bit for a page-table lookup: `l1` in block 0 when the 256 MiB
    /// region has no block, otherwise `entry`.
    pub(super) fn memory_mark_index(&mut self, entry: V, block: V, l1: V) -> V {
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let empty = self.s.m.cmp(c, pred::EQ, block, zero);
        self.s.m.select(c, empty, l1, entry)
    }

    /// Sets bit `n` in the title-memory dirty bitmap `bitmap`.
    pub(super) fn mark_memory_bit(&mut self, bitmap: V, n: V) {
        let c = self.cur;
        let k2 = self.s.m.i32(2);
        let iu = self.s.m.undef(self.s.t.i32);
        let (word, bit) = self.memory_bit(n);
        // Operation 2 is OR.
        self.atomic_bin_op(c, &[bitmap, k2, word, iu, iu, bit]);
    }

    /// Sets bit `n` in `bitmap` in the lanes `guard` lets through (`None`:
    /// all), with an atomic only where a load finds it clear: most stores
    /// find their page marked. A lane that reads a stale 0 only ORs again.
    fn mark_memory_bit_if_clear(&mut self, bitmap: V, n: V, guard: Option<V>) {
        let c = self.cur;
        let (k2, zero) = (self.s.m.i32(2), self.s.m.i32(0));
        let (word, bit) = self.memory_bit(n);
        // Read in every lane: out of the bitmap reads 0, an index the
        // atomic then drops.
        let old = self.raw_dword(bitmap, word);
        let set = self.s.m.bin(c, Bin::And, old, bit);
        let mut clear = self.s.m.cmp(c, pred::EQ, set, zero);
        if let Some(g) = guard {
            clear = self.s.m.bin(c, Bin::And, clear, g);
        }
        let at = self.begin_guarded(Some(clear));
        let iu = self.s.m.undef(self.s.t.i32);
        self.atomic_bin_op(self.cur, &[bitmap, k2, word, iu, iu, bit]);
        self.end_guarded(at, &[]);
    }

    /// The byte offset of the bitmap dword holding bit `n`, and the bit's
    /// mask in it.
    fn memory_bit(&mut self, n: V) -> (V, V) {
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let (k5, k31, k2, one) = (k(self, 5), k(self, 31), k(self, 2), k(self, 1));
        let word = self.s.m.bin(c, Bin::LShr, n, k5);
        let word = self.s.m.bin(c, Bin::Shl, word, k2);
        let bit = self.s.m.bin(c, Bin::And, n, k31);
        (word, self.s.m.bin(c, Bin::Shl, one, bit))
    }

    /// The level-2 page-table index, block, and level-1 index of title
    /// address `(hi:lo)` (`block == 0` when the 256 MiB region has no block).
    pub(super) fn memory_page(&mut self, lo: V, hi: V) -> (V, V, V) {
        let c = self.cur;
        let map = self.s.memory_handle();
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        // Level 1: (hi:lo) >> 28, 4096 entries for 40-bit addresses.
        let (k4, k28, k256) = (k(self, 4), k(self, 28), k(self, 256));
        let top = self.s.m.bin(c, Bin::Shl, hi, k4);
        let low = self.s.m.bin(c, Bin::LShr, lo, k28);
        let l1 = self.s.m.bin(c, Bin::Or, top, low);
        let inside = self.s.m.cmp(c, pred::IULT, hi, k256);
        let zero = k(self, 0);
        let l1 = self.s.m.select(c, inside, l1, zero);
        let two = k(self, 2);
        let at = self.s.m.bin(c, Bin::Shl, l1, two);
        let block = self.raw_dword(map, at);
        let block = self.s.m.select(c, inside, block, zero);
        // Level 2: block b holds 4096 entries of two dwords after level 1.
        let (k16, k12, mask) = (k(self, 16), k(self, 12), k(self, 0xFFF));
        let page = self.s.m.bin(c, Bin::LShr, lo, k16);
        let page = self.s.m.bin(c, Bin::And, page, mask);
        let entry = self.s.m.bin(c, Bin::Shl, block, k12);
        let entry = self.s.m.bin(c, Bin::Or, entry, page);
        (entry, block, l1)
    }

    /// [`Self::memory`]'s raw page-table lookup, returning the entry along with
    /// `(view, start)` so [`mem_cache`] can reuse them across dominating hits.
    fn memory_entry_raw(
        &mut self,
        lo: V,
        hi: V,
        write: bool,
        coherent: bool,
    ) -> (MemoryEntry, V, V) {
        let (entry, block, l1) = self.memory_page(lo, hi);
        let c = self.cur;
        let map = self.s.memory_handle();
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let (k3, first) = (k(self, 3), k(self, 4096 * 4));
        let at = self.s.m.bin(c, Bin::Shl, entry, k3);
        let at = self.s.m.bin(c, Bin::Add, at, first);
        // The entry's two dwords in one load: view, then start.
        let (u, mask, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i8(3), k(self, 4));
        let r = self.raw_buffer_load(c, &[map, at, u, mask, al]);
        let [view, start] = [0, 1].map(|j| {
            let x = self.s.m.extract(c, r, j);
            self.as_int(x)
        });
        let null = self.memory_null();
        let miss = self.s.m.cmp(c, pred::EQ, view, null);
        let handle = self.memory_view_handle(view, write, coherent);
        (
            MemoryEntry {
                handle,
                offset: self.s.m.bin(c, Bin::Sub, lo, start),
                entry,
                block,
                l1,
                miss,
            },
            view,
            start,
        )
    }

    /// Block 0's first entry in the page table, the null pair's view: no
    /// copy holds a page whose entry names it. The same for every access,
    /// so read once, in the entry block.
    pub(super) fn memory_null(&mut self) -> V {
        if let Some(null) = self.memory_null {
            return null;
        }
        let map = self.s.memory_handle();
        let b = self.s.entry;
        let u = self.s.m.undef(self.s.t.i32);
        let (mask, al, first) = (self.s.m.i8(1), self.s.m.i32(4), self.s.m.i32(4096 * 4));
        let r = self.raw_buffer_load(b, &[map, first, u, mask, al]);
        let x = self.s.m.extract(b, r, 0);
        let null = self.s.m.cast(b, Cast::Bitcast, x, self.s.t.i32);
        self.memory_null = Some(null);
        null
    }
}
