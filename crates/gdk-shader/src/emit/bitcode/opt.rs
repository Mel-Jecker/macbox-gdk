//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//!
//! Which passes run is `emit::Options::shader_clean`
//! (`MACBOX_SHADER_CLEAN=1`, `MACBOX_SHADER_CLEAN_PASSES`), part of the
//! translation and so of the shader cache's key; off by default, and then
//! [`Module::optimise`] is never called.
//!
//! Mac: ported from staged-copy (upstream), `emit/bitcode/opt.rs`. Left out
//! of the port: his `FIRST` bit (a change to his `lower.rs`, not a pass over
//! the module); his `Usage` (the flags a module declares follow what
//! `Module::uses` finds in what `Module::write` writes, here as before); and
//! his removal of unused declarations and constant tables (`Module::write`
//! already leaves them out, so function and global numbers stay as the
//! lowering made them). Added: no facts for the entry block (a branch back to
//! it would otherwise be taken for its only way in).

use std::collections::{HashMap as StdHashMap, HashSet as StdHashSet};
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517cc1b727220a95);
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517cc1b727220a95);
    }
}

type HashMap<K, V> = StdHashMap<K, V, BuildHasherDefault<FxHasher>>;
type HashSet<T> = StdHashSet<T, BuildHasherDefault<FxHasher>>;

mod barriers;
#[cfg(test)]
pub(crate) mod check;

use super::{
    Attr, Bin, Cast, Const, Func, Inst, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand,
    pred, successors,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS;
/// Every pass.
pub const ALL: u32 = MODULE;
/// Mac: consecutive group barriers where only hand-overs across the halves
/// and arithmetic stand between them meet at one ([`barriers`],
/// `emit::Options::halves_coalesce`). Not one of [`ALL`]: asked for by its
/// own switch, and kept apart from the clean-up's checks.
pub const BARRIERS: u32 = 32;

/// [`BARRIERS`]: modules it changed and barriers it left out, in this
/// process.
static COALESCED: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

thread_local! {
    /// [`BARRIERS`] on this thread: barriers it saw and left out.
    static COALESCED_HERE: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// Counts a module of [`BARRIERS`] that had `seen` barriers and left out
/// `removed` of them.
pub(crate) fn note_coalesced((seen, removed): (usize, usize)) {
    use std::sync::atomic::Ordering::Relaxed;
    if removed > 0 {
        COALESCED[0].fetch_add(1, Relaxed);
        COALESCED[1].fetch_add(removed as u64, Relaxed);
    }
    COALESCED_HERE.with(|c| {
        let (s, r) = c.get();
        c.set((s + seen as u64, r + removed as u64));
    });
}

/// [`BARRIERS`] so far in this process: modules changed, barriers left out.
pub fn coalesced() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (COALESCED[0].load(Relaxed), COALESCED[1].load(Relaxed))
}

/// [`BARRIERS`] so far on this thread: barriers seen, barriers left out.
#[cfg(test)]
pub(crate) fn coalesced_here() -> (u64, u64) {
    COALESCED_HERE.with(std::cell::Cell::get)
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Immediate dominator of each reached block (`usize::MAX` if unreached).
    idom: Vec<usize>,
    /// Depth in the dominator tree (`0` for entry block).
    depth: Vec<usize>,
}

impl Tree {
    /// Lowest common ancestor of two reached blocks in the dominator tree.
    fn common(&self, mut a: usize, mut b: usize) -> usize {
        while a != b {
            if self.depth[a] >= self.depth[b] {
                a = self.idom[a];
            } else {
                b = self.idom[b];
            }
        }
        a
    }

    /// For each reached block inside a natural loop, returns the immediate
    /// dominator of its outermost enclosing loop header (`None` outside loops).
    fn loop_preheaders(&self) -> Vec<Option<usize>> {
        let mut headers = vec![None::<usize>; self.preds.len()];
        let mut seen = vec![usize::MAX; self.preds.len()];
        for &header in &self.order[1..] {
            let mut stack = Vec::new();
            for &tail in &self.preds[header] {
                if self.common(header, tail) == header {
                    stack.push(tail);
                }
            }
            if stack.is_empty() {
                continue;
            }
            stack.push(header);
            while let Some(b) = stack.pop() {
                if seen[b] == header {
                    continue;
                }
                seen[b] = header;
                if headers[b].is_none_or(|old| self.depth[header] < self.depth[old]) {
                    headers[b] = Some(header);
                }
                if b != header {
                    stack.extend(&self.preds[b]);
                }
            }
        }
        headers
            .into_iter()
            .map(|h| h.map(|h| self.idom[h]))
            .collect()
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes & (FOLD | REUSE | FACTS | LOADS) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..4 {
                let mut changed = self.merge(passes);
                if passes & REUSE != 0 {
                    changed |= self.hoist_loop_invariant();
                }
                if passes & FOLD != 0 {
                    changed |= self.simplify_select_trees();
                    changed |= self.narrow_guarded_selects();
                    if passes & REUSE != 0 {
                        changed |= self.fold_uniform_and_idioms();
                    }
                    changed |= self.prune();
                    if passes & DEAD != 0 {
                        changed |= self.fold_simple_diamonds();
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & (FOLD | REUSE) == (FOLD | REUSE)
            && !self.blocks.is_empty()
            && self.place_descriptors()
            && passes & DEAD != 0
        {
            let _ = self.fold_simple_diamonds();
        }
        if passes & (REUSE | LOADS) == (REUSE | LOADS) && !self.blocks.is_empty() {
            self.coalesce_raw_loads();
        }
        if passes & (FOLD | DEAD) == (FOLD | DEAD) && !self.blocks.is_empty() {
            self.fold_quad_derivatives();
            self.retype_float_joins();
        }
        if passes & (DEAD | LOADS) == (DEAD | LOADS) && !self.blocks.is_empty() {
            self.dedup_barriers();
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
        if passes & (DEAD | LOADS) == (DEAD | LOADS) && !self.blocks.is_empty() {
            self.narrow_raw_loads();
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        let mut depth = vec![0usize; n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
            depth[b] = depth[idom[b]] + 1;
        }
        Tree {
            order,
            children,
            preds,
            idom,
            depth,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, learned: &mut Learned, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, learned, depth - 1);
                self.learn(b, true, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, learned, depth - 1);
                self.learn(b, false, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, learned, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    learned.compares.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => return Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => return Some(b),
                    (Bin::Shl | Bin::LShr | Bin::AShr, Some(0), _) => return Some(a),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => return Some(a),
                    (Bin::Mul, Some(1), _) => return Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => return Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => return Some(a),
                    (Bin::And, _, Some(m)) if m == all => return Some(a),
                    (Bin::And, Some(m), _) if m == all => return Some(b),
                    (Bin::Or, _, Some(m)) if m == all => return Some(b),
                    (Bin::Or, Some(m), _) if m == all => return Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => return Some(a),
                    (Bin::Sub | Bin::Xor, _, _) if a == b => return Some(self.k(ty, bits, 0)),
                    _ => {}
                }
                // Power-of-two multiply/udiv/urem strength reduction to single-cycle shift/mask.
                if let Some(y) = kb
                    && y > 1
                    && y.is_power_of_two()
                {
                    let shift = y.trailing_zeros();
                    if shift < bits {
                        match op {
                            Bin::Mul => {
                                let ks = self.k(ty, bits, u64::from(shift));
                                self.insts[i as usize].op = Op::Bin(Bin::Shl, a, ks);
                                *changed = true;
                                return self.simplify(i, changed);
                            }
                            Bin::UDiv => {
                                let ks = self.k(ty, bits, u64::from(shift));
                                self.insts[i as usize].op = Op::Bin(Bin::LShr, a, ks);
                                *changed = true;
                                return self.simplify(i, changed);
                            }
                            Bin::URem => {
                                let km = self.k(ty, bits, y - 1);
                                self.insts[i as usize].op = Op::Bin(Bin::And, a, km);
                                *changed = true;
                                return self.simplify(i, changed);
                            }
                            _ => {}
                        }
                    }
                }
                if op == Bin::Mul
                    && let Some(x) = ka
                    && x > 1
                    && x.is_power_of_two()
                {
                    let shift = x.trailing_zeros();
                    if shift < bits {
                        let ks = self.k(ty, bits, u64::from(shift));
                        self.insts[i as usize].op = Op::Bin(Bin::Shl, b, ks);
                        *changed = true;
                        return self.simplify(i, changed);
                    }
                }
                // `(x >> k) << k` -> `x & !mask(k)` (aligning down to a power-of-two multiple).
                if op == Bin::Shl
                    && let Some(s) = kb
                    && s < u64::from(bits)
                    && let V::Inst(inner) = a
                    && let Op::Bin(Bin::LShr, x, c) = self.insts[inner as usize].op
                    && self.int_k(c).is_some_and(|(_, k1)| k1 == s)
                {
                    let clear_low = all & !mask(s as u32);
                    let km = self.k(ty, bits, clear_low);
                    self.insts[i as usize].op = Op::Bin(Bin::And, x, km);
                    *changed = true;
                    return self.simplify(i, changed);
                }
                // `(x >> k) & m` when `m` covers every remaining bit `>= 0` after the shift.
                if op == Bin::And {
                    let pair = match (ka, kb) {
                        (None, Some(m)) => Some((a, m)),
                        (Some(m), None) => Some((b, m)),
                        _ => None,
                    };
                    if let Some((v, m)) = pair
                        && let V::Inst(inner) = v
                        && let Op::Bin(Bin::LShr, _, c) = self.insts[inner as usize].op
                        && let Some((_, s)) = self.int_k(c)
                        && s < u64::from(bits)
                    {
                        let active = all >> s;
                        if (m & active) == 0 {
                            return Some(self.k(ty, bits, 0));
                        }
                        if (m & active) == active {
                            return Some(v);
                        }
                    }
                }
                // Reassociate `(x op k1) op k2` -> `x op (k1 op k2)` for associative integer ops.
                if let Some(y) = kb
                    && matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && let V::Inst(inner) = a
                    && let Op::Bin(op2, x, c) = self.insts[inner as usize].op
                    && op2 == op
                    && let Some((_, k1)) = self.int_k(c)
                {
                    let combined = match op {
                        Bin::Add => k1.wrapping_add(y),
                        Bin::Mul => k1.wrapping_mul(y),
                        Bin::And => k1 & y,
                        Bin::Or => k1 | y,
                        Bin::Xor => k1 ^ y,
                        _ => unreachable!(),
                    };
                    let kc = self.k(ty, bits, combined);
                    self.insts[i as usize].op = Op::Bin(op, x, kc);
                    *changed = true;
                    return self.simplify(i, changed);
                }
                // Collapse chained shifts `(x sh k1) sh k2` -> `x sh (k1 + k2)` when in range.
                if let Some(y) = kb
                    && matches!(op, Bin::Shl | Bin::LShr | Bin::AShr)
                    && y < u64::from(bits)
                    && let V::Inst(inner) = a
                    && let Op::Bin(op2, x, c) = self.insts[inner as usize].op
                    && op2 == op
                    && let Some((_, k1)) = self.int_k(c)
                    && k1 < u64::from(bits)
                {
                    let total = k1 + y;
                    if total < u64::from(bits) {
                        let kt = self.k(ty, bits, total);
                        self.insts[i as usize].op = Op::Bin(op, x, kt);
                        *changed = true;
                        return None;
                    } else if matches!(op, Bin::Shl | Bin::LShr) {
                        return Some(self.k(ty, bits, 0));
                    }
                }
                // Drop low-bit masks/ORs/XORs shifted out by `LShr`:
                // `(x | k) >> s -> x >> s` when `(k >> s) == 0`, and
                // `(x & m) >> s -> x >> s` when every bit `>= s` of `m` is 1.
                if op == Bin::LShr
                    && let Some(s) = kb
                    && s < u64::from(bits)
                    && let V::Inst(inner) = a
                    && let Op::Bin(op2, lhs, rhs) = self.insts[inner as usize].op
                    && matches!(op2, Bin::Or | Bin::Xor | Bin::And)
                {
                    let pair = match (self.int_k(lhs), self.int_k(rhs)) {
                        (None, Some((_, k1))) => Some((lhs, k1)),
                        (Some((_, k1)), None) => Some((rhs, k1)),
                        _ => None,
                    };
                    if let Some((x, k1)) = pair {
                        let shifted = k1 >> s;
                        let redundant = match op2 {
                            Bin::Or | Bin::Xor => shifted == 0,
                            Bin::And if shifted == 0 => return Some(self.k(ty, bits, 0)),
                            Bin::And => shifted == (all >> s),
                            _ => false,
                        };
                        if redundant {
                            self.insts[i as usize].op = Op::Bin(Bin::LShr, x, b);
                            *changed = true;
                            return self.simplify(i, changed);
                        }
                    }
                }
                // Drop bits OR'd/XOR'd in that a surrounding `And` clears:
                // `(x | k) & m -> x & m` when `(k & m) == 0`.
                if op == Bin::And {
                    let outer = match (ka, kb) {
                        (None, Some(m)) => Some((a, b, m)),
                        (Some(m), None) => Some((b, a, m)),
                        _ => None,
                    };
                    if let Some((inner_v, m_v, m)) = outer
                        && let V::Inst(inner) = inner_v
                        && let Op::Bin(op2 @ (Bin::Or | Bin::Xor), lhs, rhs) =
                            self.insts[inner as usize].op
                    {
                        let _ = op2;
                        let pair = match (self.int_k(lhs), self.int_k(rhs)) {
                            (None, Some((_, k1))) => Some((lhs, k1)),
                            (Some((_, k1)), None) => Some((rhs, k1)),
                            _ => None,
                        };
                        if let Some((x, k1)) = pair
                            && (k1 & m) == 0
                        {
                            self.insts[i as usize].op = Op::Bin(Bin::And, x, m_v);
                            *changed = true;
                            return self.simplify(i, changed);
                        }
                    }
                }
                None
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                // Unsigned range check against a masked value: `(x & m) <u K`
                // always holds when `m < K` (e.g. `(hi & 255) < 256` in
                // title-memory page lookups).
                if matches!(p, pred::IULT | pred::IULE | pred::IUGT | pred::IUGE)
                    && let Some((_, k)) = self.int_k(b)
                    && let V::Inst(inner) = a
                    && let Op::Bin(Bin::And, lhs, rhs) = self.insts[inner as usize].op
                {
                    let m = self
                        .int_k(lhs)
                        .or_else(|| self.int_k(rhs))
                        .map(|(_, v)| v);
                    if let Some(m) = m {
                        let known = match p {
                            pred::IULT if m < k => Some(true),
                            pred::IULE if m <= k => Some(true),
                            pred::IUGT if m <= k => Some(false),
                            pred::IUGE if m < k => Some(false),
                            _ => None,
                        };
                        if let Some(holds) = known {
                            return Some(self.bool(holds));
                        }
                    }
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // `select (c ^ 1), t, f` -> `select c, f, t` (eliminates the xor and
                // exposes nested selects on `c`).
                let mut inner = false;
                if let V::Inst(cx) = c
                    && let Op::Bin(Bin::Xor, c0, k) = self.insts[cx as usize].op
                    && self.int_k(k).is_some_and(|(b, v)| b == 1 && v == 1)
                {
                    c = c0;
                    std::mem::swap(&mut t, &mut f);
                    inner = true;
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1) {
                    let (kt, kf) = (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1));
                    if kt == Some(1) && kf == Some(0) {
                        return Some(c);
                    }
                    if kt == Some(0) && kf == Some(1) {
                        let one = self.bool(true);
                        self.insts[i as usize].op = Op::Bin(Bin::Xor, c, one);
                        *changed = true;
                        return self.simplify(i, changed);
                    }
                    if kt == Some(1) {
                        self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                        *changed = true;
                        return self.simplify(i, changed);
                    }
                    if kf == Some(0) {
                        self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                        *changed = true;
                        return self.simplify(i, changed);
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // Push bitcast through select when both arms already exist in `ty`
                        // (via an inverse bitcast or a 32-bit constant). Bit-exact for all
                        // 32-bit bit patterns including NaNs and -0.0.
                        if let V::Inst(y) = x
                            && let Op::Select(c, a, b) = self.insts[y as usize].op
                        {
                            let cast_arm = |m: &mut Self, arm: V| -> Option<V> {
                                match arm {
                                    V::Inst(ai) => match m.insts[ai as usize].op {
                                        Op::Cast(Cast::Bitcast, z) if m.type_of(z) == ty => Some(z),
                                        _ => None,
                                    },
                                    V::Const(ci) => {
                                        let to_float = matches!(m.types[ty.0 as usize], TypeDef::Float);
                                        match m.consts[ci as usize].1 {
                                            Const::Int(bits) if to_float && m.int_bits(from) == Some(32) => {
                                                Some(m.f32(bits as u32))
                                            }
                                            Const::Float(bits) if m.int_bits(ty) == Some(32) => {
                                                Some(m.int_const(ty, i64::from(bits as i32)))
                                            }
                                            _ => None,
                                        }
                                    }
                                    _ => None,
                                }
                            };
                            if let Some(a2) = cast_arm(self, a)
                                && let Some(b2) = cast_arm(self, b)
                            {
                                self.insts[i as usize].op = Op::Select(c, a2, b2);
                                *changed = true;
                                return None;
                            }
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, args) => {
                let e = effects[*f as usize];
                if e == Effect::Reads {
                    let is_imm = args
                        .get(1)
                        .is_some_and(|h| self.immutable_handles.contains(h));
                    let op_name = self.funcs[*f as usize].name.strip_prefix("dx.op.");
                    let is_ro_buf = self.read_only_buffers
                        && op_name.is_some_and(|n| {
                            n.starts_with("rawBufferLoad") || n.starts_with("bufferLoad")
                        });
                    let is_ro_tex = self.read_only_textures
                        && op_name.is_some_and(|n| {
                            n.starts_with("textureLoad")
                                || n.starts_with("sampleLevel")
                                || n.starts_with("sampleGrad")
                        });
                    if is_imm || is_ro_buf || is_ro_tex {
                        Effect::Pure
                    } else {
                        e
                    }
                } else {
                    e
                }
            }
        }
    }

    /// Hoists loop-invariant `Effect::Pure` instructions out of natural-loop
    /// headers into a single-successor preheader (`Term::Br(header)`).
    fn hoist_loop_invariant(&mut self) -> bool {
        let nb = self.blocks.len();
        if nb < 2 {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let mut idom = vec![usize::MAX; nb];
        for (p, kids) in tree.children.iter().enumerate() {
            for &c in kids {
                idom[c] = p;
            }
        }
        let dominates = |a: usize, mut b: usize| -> bool {
            while b != usize::MAX {
                if b == a {
                    return true;
                }
                b = idom[b];
            }
            false
        };
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, block) in self.blocks.iter().enumerate() {
            for &i in &block.phis {
                def_block[i as usize] = b;
            }
            for &i in &block.body {
                def_block[i as usize] = b;
            }
        }
        let mut hoisted = false;
        for &h in &tree.order {
            if h == 0 {
                continue;
            }
            let back: Vec<usize> = tree.preds[h]
                .iter()
                .copied()
                .filter(|&u| dominates(h, u))
                .collect();
            if back.is_empty() {
                continue;
            }
            let mut in_loop = vec![false; nb];
            in_loop[h] = true;
            let mut stack = back.clone();
            while let Some(u) = stack.pop() {
                if !in_loop[u] {
                    in_loop[u] = true;
                    for &p in &tree.preds[u] {
                        if !in_loop[p] {
                            stack.push(p);
                        }
                    }
                }
            }
            let mut pre: Option<usize> = None;
            let mut ok_pre = true;
            for &p in &tree.preds[h] {
                if !in_loop[p] {
                    match pre {
                        None => pre = Some(p),
                        Some(prev) if prev == p => {}
                        Some(_) => {
                            ok_pre = false;
                            break;
                        }
                    }
                }
            }
            let Some(pre) = pre.filter(|_| ok_pre) else {
                continue;
            };
            if !matches!(self.blocks[pre].term, Some(Term::Br(t)) if t == h) {
                continue;
            }
            // Only the header is guaranteed to run after entering the loop.
            // A block that dominates every back edge can still be bypassed by
            // an early exit. Loads from constant tables can rely on a guard
            // even though their values are immutable.
            let loop_blocks: Vec<usize> = tree
                .order
                .iter()
                .copied()
                .filter(|&b| in_loop[b] && dominates(h, b))
                .collect();
            let mut again = true;
            while again {
                again = false;
                for &b in &loop_blocks {
                    let mut keep = Vec::with_capacity(self.blocks[b].body.len());
                    let body = std::mem::take(&mut self.blocks[b].body);
                    for i in body {
                        let safe_to_hoist = self.class(&effects, i) == Effect::Pure
                            && (b == h
                                || match self.insts[i as usize].op {
                                    // Integer div/rem may trap on /0; IEEE-754 float fdiv never
                                    // traps on GPU (1.0/0.0 = inf), so loop-invariant fdiv (such
                                    // as BVH triangle shear `1.0 / d[2]`) is safe to hoist.
                                    Op::Bin(Bin::UDiv | Bin::URem, ..) | Op::Load(..) => false,
                                    Op::Bin(Bin::SDiv, ..)
                                        if !matches!(
                                            self.types[self.insts[i as usize].ty.0 as usize],
                                            TypeDef::Float
                                        ) =>
                                    {
                                        false
                                    }
                                    // Speculatively hoisting resource-indexing / memory-reading
                                    // `Effect::Pure` calls (`cbufferLoadLegacy`, `getDimensions`,
                                    // `createHandle*`, `annotateHandle`, `loadInput`) out of
                                    // conditional loop blocks (`b != h`) can evaluate them on
                                    // out-of-bounds indices or null handles (issue #73). Only
                                    // pure `Attr::ReadNone` ALU/ID intrinsics are speculatable.
                                    Op::Call(f, _) => {
                                        let func = &self.funcs[f as usize];
                                        let name = func.name.strip_prefix("dx.op.").unwrap_or(&func.name);
                                        func.attr == Some(Attr::ReadNone)
                                            && !name.starts_with("createHandle")
                                            && !name.starts_with("annotateHandle")
                                            && !name.starts_with("loadInput")
                                    }
                                    _ => true,
                                });
                        if safe_to_hoist {
                            let mut invariant = true;
                            for_each_operand(&self.insts[i as usize].op, |v| {
                                if let V::Inst(op) = v {
                                    let db = def_block[op as usize];
                                    if db == usize::MAX || in_loop[db] {
                                        invariant = false;
                                    }
                                }
                            });
                            if invariant {
                                self.blocks[pre].body.push(i);
                                def_block[i as usize] = pre;
                                hoisted = true;
                                again = true;
                                continue;
                            }
                        }
                        keep.push(i);
                    }
                    self.blocks[b].body = keep;
                }
            }
        }
        hoisted
    }

    fn key(&self, i: u32) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                let (a, b) = if matches!(*p, pred::EQ | pred::NE) && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Cmp(*p, a, b)
            }
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => Key::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`] and [`LOADS`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // Identical PHIs in the same block (same type and resolved incoming
        // `(value, pred)` pairs) compute the same value; keep one to halve
        // loop-header register pressure (especially in paired-wave shaders).
        if passes & REUSE != 0 {
            let mut seen_phis: HashMap<(Ty, Vec<(V, usize)>), V> = HashMap::default();
            for &b in &tree.order {
                if self.blocks[b].phis.len() < 2 {
                    continue;
                }
                seen_phis.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let inst = &self.insts[p as usize];
                    let Op::Phi(incoming) = &inst.op else {
                        continue;
                    };
                    let mut key: Vec<(V, usize)> = incoming
                        .iter()
                        .map(|&(v, pred)| (resolve(&repl, v), pred))
                        .collect();
                    key.sort_unstable_by_key(|&(_, pred)| pred);
                    if let Some(&prev) = seen_phis.get(&(inst.ty, key.clone())) {
                        repl[p as usize] = Some(prev);
                        changed = true;
                    } else {
                        seen_phis.insert((inst.ty, key), V::Inst(p));
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: HashMap<Key, V> = HashMap::default();
        // The reads of the block being walked since its last store.
        let mut read: HashMap<Key, V> = HashMap::default();
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && b != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, &mut learned, 8);
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::default();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                if passes & REUSE != 0
                    && class == Effect::Pure
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = known.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added.push(key);
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = read.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    read.insert(key, V::Inst(i));
                }
                if class == Effect::Writes {
                    read.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
    }

    /// Rewrites every use of replaced instructions across reachable blocks and metadata.
    fn rewrite_values(&mut self, repl: &[Option<V>]) {
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            blk.body.retain(|&i| repl[i as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(repl, v));
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = resolve(repl, *v);
            }
        }
    }

    fn op_of(&self, v: V) -> Option<&Op> {
        match v {
            V::Inst(i) => Some(&self.insts[i as usize].op),
            _ => None,
        }
    }

    fn undef_value(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef))
    }

    /// Extracts the constant mode bitmask of a `dx.op.barrier` call.
    fn barrier_mode(&self, inst_idx: u32) -> Option<u32> {
        let Op::Call(f, args) = &self.insts[inst_idx as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name != "dx.op.barrier" {
            return None;
        }
        self.int_k(*args.get(1)?).map(|(_, mode)| mode as u32)
    }

    /// Drops redundant back-to-back `dx.op.barrier` calls within a block when
    /// no memory read, write, or cross-lane operation stands between them and
    /// one barrier's fence flags cover the other.
    fn dedup_barriers(&mut self) {
        let effects = self.effects();
        for b in 0..self.blocks.len() {
            if self.blocks[b].body.len() < 2 {
                continue;
            }
            let mut body = std::mem::take(&mut self.blocks[b].body);
            let mut keep = vec![true; body.len()];
            let mut last: Option<(usize, u32)> = None;
            let mut changed = false;
            for (pos, &inst_idx) in body.iter().enumerate() {
                if let Some(mode) = self.barrier_mode(inst_idx) {
                    if let Some((prev_pos, prev_mode)) = last {
                        if (prev_mode & mode) == mode {
                            keep[pos] = false;
                            changed = true;
                        } else if (prev_mode & mode) == prev_mode {
                            keep[prev_pos] = false;
                            last = Some((pos, mode));
                            changed = true;
                        } else {
                            last = Some((pos, mode));
                        }
                    } else {
                        last = Some((pos, mode));
                    }
                } else {
                    let sync_break = match &self.insts[inst_idx as usize].op {
                        Op::Load(..) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => {
                            self.funcs[*f as usize].name == "dx.op.barrier"
                                || matches!(
                                    self.class(&effects, inst_idx),
                                    Effect::Reads | Effect::Writes | Effect::Lanes
                                )
                        }
                        _ => false,
                    };
                    if sync_break {
                        last = None;
                    }
                }
            }
            if changed {
                let mut k = 0;
                body.retain(|_| {
                    let r = keep[k];
                    k += 1;
                    r
                });
            }
            self.blocks[b].body = body;
        }
    }

    /// Collapses nested `select` chains and factors identical outer `select`/`and`/`or`
    /// ops out of `select` arms so duplicated per-lane guard trees shrink and expose CSE.
    fn simplify_select_trees(&mut self) -> bool {
        let mut any_changed = false;
        let i1_ty = self.int(1);
        for _ in 0..4 {
            let reached = self.reached();
            let mut uses = vec![0u32; self.insts.len()];
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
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
            let mut round_changed = false;
            for (b, &is_reached) in reached.iter().enumerate() {
                if !is_reached || self.blocks[b].body.is_empty() {
                    continue;
                }
                let old_body = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(old_body.len());
                for i in old_body {
                    let ty = self.insts[i as usize].ty;
                    if let Op::Select(c, t, f) = self.insts[i as usize].op {
                        // 1. `select(c1, select(c2, a, b), b)` -> `select(c1 & c2, a, b)`
                        if let V::Inst(ti) = t
                            && uses[ti as usize] == 1
                            && let Op::Select(c2, a, b_arm) = self.insts[ti as usize].op
                            && b_arm == f
                        {
                            let m_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::And, c, c2),
                            });
                            uses.push(1);
                            uses[ti as usize] = 0;
                            self.insts[i as usize].op = Op::Select(V::Inst(m_id), a, f);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 2. `select(c1, a, select(c2, a, b))` -> `select(c1 | c2, a, b)`
                        if let V::Inst(fi) = f
                            && uses[fi as usize] == 1
                            && let Op::Select(c2, a, b_arm) = self.insts[fi as usize].op
                            && a == t
                        {
                            let m_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::Or, c, c2),
                            });
                            uses.push(1);
                            uses[fi as usize] = 0;
                            self.insts[i as usize].op = Op::Select(V::Inst(m_id), t, b_arm);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 3. `select(c1, or(c2, x), x)` (i1) -> `or(c1 & c2, x)`
                        if ty == i1_ty
                            && let V::Inst(ti) = t
                            && uses[ti as usize] == 1
                            && let Op::Bin(Bin::Or, oa, ob) = self.insts[ti as usize].op
                            && (oa == f || ob == f)
                        {
                            let c2 = if oa == f { ob } else { oa };
                            let m_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1_ty,
                                op: Op::Bin(Bin::And, c, c2),
                            });
                            uses.push(1);
                            uses[ti as usize] = 0;
                            self.insts[i as usize].op = Op::Bin(Bin::Or, V::Inst(m_id), f);
                            new_body.push(m_id);
                            new_body.push(i);
                            round_changed = true;
                            continue;
                        }
                        // 4. Factor identical outer select/and/or out of both arms when at least
                        //    one arm is single-use.
                        if let (V::Inst(ti), V::Inst(fi)) = (t, f)
                            && ti != fi
                            && (uses[ti as usize] == 1 || uses[fi as usize] == 1)
                        {
                            let factored = match (
                                self.insts[ti as usize].op.clone(),
                                self.insts[fi as usize].op.clone(),
                            ) {
                                (Op::Select(d1, a1, b1), Op::Select(d2, a2, b2)) if d1 == d2 => {
                                    if a1 == a2 {
                                        Some((Op::Select(c, b1, b2), true, d1, a1))
                                    } else if b1 == b2 {
                                        Some((Op::Select(c, a1, a2), false, d1, b1))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some((inner_op, shared_true, d1, k)) = factored {
                                let s_id = self.insts.len() as u32;
                                self.insts.push(Inst { ty, op: inner_op });
                                uses.push(1);
                                uses[ti as usize] = uses[ti as usize].saturating_sub(1);
                                uses[fi as usize] = uses[fi as usize].saturating_sub(1);
                                self.insts[i as usize].op = if shared_true {
                                    Op::Select(d1, k, V::Inst(s_id))
                                } else {
                                    Op::Select(d1, V::Inst(s_id), k)
                                };
                                new_body.push(s_id);
                                new_body.push(i);
                                round_changed = true;
                                continue;
                            }
                            if self.int_bits(ty).is_some()
                                && let (Op::Bin(bop1, a1, b1), Op::Bin(bop2, a2, b2)) = (
                                    self.insts[ti as usize].op.clone(),
                                    self.insts[fi as usize].op.clone(),
                                )
                                && bop1 == bop2
                                && matches!(bop1, Bin::And | Bin::Or)
                            {
                                let shared = if a1 == a2 {
                                    Some((a1, b1, b2))
                                } else if a1 == b2 {
                                    Some((a1, b1, a2))
                                } else if b1 == a2 {
                                    Some((b1, a1, b2))
                                } else if b1 == b2 {
                                    Some((b1, a1, a2))
                                } else {
                                    None
                                };
                                if let Some((k, o1, o2)) = shared {
                                    let s_id = self.insts.len() as u32;
                                    self.insts.push(Inst {
                                        ty,
                                        op: Op::Select(c, o1, o2),
                                    });
                                    uses.push(1);
                                    uses[ti as usize] = uses[ti as usize].saturating_sub(1);
                                    uses[fi as usize] = uses[fi as usize].saturating_sub(1);
                                    self.insts[i as usize].op = Op::Bin(bop1, k, V::Inst(s_id));
                                    new_body.push(s_id);
                                    new_body.push(i);
                                    round_changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                    new_body.push(i);
                }
                self.blocks[b].body = new_body;
            }
            if !round_changed {
                break;
            }
            any_changed = true;
        }
        any_changed
    }

    /// Narrows inner `select(cond, t2, f2)` operands inside single-use pure
    /// passthrough chains feeding the true or false arm of an outer live
    /// `select(cond, t, f)`. Dead selects (`uses == 0`) are skipped so they
    /// cannot mutate operands still shared with a live arm.
    fn narrow_guarded_selects(&mut self) -> bool {
        let reached = self.reached();
        let mut uses = vec![0u32; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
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
        let is_safe_passthrough = |id: u32, insts: &[Inst], funcs: &[Func]| -> bool {
            let eff = match &insts[id as usize].op {
                Op::Call(f, _) => effect(&funcs[*f as usize]),
                _ => Effect::Pure,
            };
            if eff != Effect::Pure {
                return false;
            }
            matches!(
                insts[id as usize].op,
                Op::Bin(b, ..) if !matches!(b, Bin::SDiv | Bin::UDiv | Bin::URem)
            ) || matches!(
                insts[id as usize].op,
                Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) | Op::Select(..)
            )
        };
        let mut dead_q = Vec::new();
        let drop_dead_uses = |dead_q: &mut Vec<u32>,
                              uses: &mut [u32],
                              insts: &[Inst],
                              funcs: &[Func]| {
            while let Some(d) = dead_q.pop() {
                let is_pure = match &insts[d as usize].op {
                    Op::Call(f, _) => effect(&funcs[*f as usize]) == Effect::Pure,
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
                    _ => true,
                };
                if !is_pure {
                    continue;
                }
                for_each_operand(&insts[d as usize].op, |v| {
                    if let V::Inst(op) = v
                        && uses[op as usize] > 0
                    {
                        uses[op as usize] -= 1;
                        if uses[op as usize] == 0 {
                            dead_q.push(op);
                        }
                    }
                });
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                if uses[id as usize] == 0 {
                    dead_q.push(id);
                }
            }
        }
        drop_dead_uses(&mut dead_q, &mut uses, &self.insts, &self.funcs);

        let mut changed = false;
        let block_count = self.blocks.len();
        for b in (0..block_count).rev() {
            if !reached[b] {
                continue;
            }
            for idx in (0..self.blocks[b].body.len()).rev() {
                let s_id = self.blocks[b].body[idx];
                if uses[s_id as usize] == 0 {
                    continue;
                }
                let Op::Select(cond, t, f) = self.insts[s_id as usize].op else {
                    continue;
                };
                let mut stack = vec![(t, true), (f, false)];
                let mut seen = HashSet::default();
                while let Some((val, want)) = stack.pop() {
                    let V::Inst(u) = val else {
                        continue;
                    };
                    if uses[u as usize] != 1
                        || !seen.insert(u)
                        || !is_safe_passthrough(u, &self.insts, &self.funcs)
                    {
                        continue;
                    }
                    let mut op = self.insts[u as usize].op.clone();
                    let mut local_changed = false;
                    let mut next = Vec::new();
                    map_operands(&mut op, |v| {
                        if let V::Inst(s2) = v
                            && let Op::Select(c2, t2, f2) = self.insts[s2 as usize].op
                            && c2 == cond
                        {
                            let chosen = if want { t2 } else { f2 };
                            if chosen != v {
                                if uses[s2 as usize] > 0 {
                                    uses[s2 as usize] -= 1;
                                    if uses[s2 as usize] == 0 {
                                        dead_q.push(s2);
                                    }
                                }
                                if let V::Inst(cn) = chosen {
                                    uses[cn as usize] += 1;
                                }
                                drop_dead_uses(&mut dead_q, &mut uses, &self.insts, &self.funcs);
                                local_changed = true;
                                next.push(chosen);
                                return chosen;
                            }
                        }
                        next.push(v);
                        v
                    });
                    if local_changed {
                        self.insts[u as usize].op = op;
                        changed = true;
                    }
                    for nv in next {
                        stack.push((nv, want));
                    }
                }
            }
        }
        changed
    }

    /// Folds small two-arm CFG diamonds whose arms contain only pure,
    /// non-trapping scalar ops into branchless `select`s, eliminating SIMD
    /// branch divergence and exposing straight-line code to CSE and LICM.
    fn fold_simple_diamonds(&mut self) -> bool {
        let mut any_changed = false;
        for _ in 0..8 {
            if self.blocks.len() < 3 {
                break;
            }
            let reached = self.reached();
            let mut incoming_edges = vec![0usize; self.blocks.len()];
            for (b, block) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &to in successors(block.term).iter() {
                    incoming_edges[to] += 1;
                }
            }
            let mut touched = vec![false; self.blocks.len()];
            let mut repl = vec![None; self.insts.len()];
            let mut changed = false;

            for (entry, &is_reached) in reached.iter().enumerate() {
                if !is_reached || touched[entry] {
                    continue;
                }
                let Some(Term::CondBr(cond, t, f)) = self.blocks[entry].term else {
                    continue;
                };
                if t == f {
                    continue;
                }
                let is_arm = |b: usize, m: usize, incoming: &[usize], touched: &[bool]| {
                    b != 0
                        && b != entry
                        && b != m
                        && !touched[b]
                        && incoming[b] == 1
                        && self.blocks[b].phis.is_empty()
                        && matches!(self.blocks[b].term, Some(Term::Br(x)) if x == m)
                };

                let Some(Term::Br(m)) = self.blocks[t].term else {
                    continue;
                };
                if m == 0
                    || m == entry
                    || touched[m]
                    || !is_arm(t, m, &incoming_edges, &touched)
                    || !is_arm(f, m, &incoming_edges, &touched)
                {
                    continue;
                }

                let pure_inst = |i: u32| {
                    matches!(
                        &self.insts[i as usize].op,
                        Op::Extract(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..)
                    ) || matches!(
                        &self.insts[i as usize].op,
                        Op::Bin(op, ..)
                            if !matches!(op, Bin::SDiv | Bin::UDiv | Bin::URem)
                    )
                };
                let tb = &self.blocks[t].body;
                let fb = &self.blocks[f].body;
                if tb.len() + fb.len() > 6
                    || !tb.iter().all(|&i| pure_inst(i))
                    || !fb.iter().all(|&i| pure_inst(i))
                {
                    continue;
                }

                let mut phi_pairs = Vec::with_capacity(self.blocks[m].phis.len());
                let mut phis_ok = true;
                for &p in &self.blocks[m].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        phis_ok = false;
                        break;
                    };
                    let vt = incoming.iter().rfind(|&&(_, from)| from == t).map(|&(v, _)| v);
                    let vf = incoming.iter().rfind(|&&(_, from)| from == f).map(|&(v, _)| v);
                    let (Some(vt), Some(vf)) = (vt, vf) else {
                        phis_ok = false;
                        break;
                    };
                    let ty = self.insts[p as usize].ty;
                    let select_legal = matches!(
                        self.types[ty.0 as usize],
                        TypeDef::Int(_) | TypeDef::Float
                    );
                    if vt != vf && !select_legal {
                        phis_ok = false;
                        break;
                    }
                    phi_pairs.push((p, vt, vf));
                }
                if !phis_ok {
                    continue;
                }

                let arm_t = std::mem::take(&mut self.blocks[t]);
                self.blocks[entry].body.extend(arm_t.body);
                let arm_f = std::mem::take(&mut self.blocks[f]);
                self.blocks[entry].body.extend(arm_f.body);
                touched[t] = true;
                touched[f] = true;

                let mut remaining_phis = Vec::new();
                for (p, vt, vf) in phi_pairs {
                    let sel = if vt == vf {
                        vt
                    } else {
                        self.select(entry, cond, vt, vf)
                    };
                    let Op::Phi(incoming) = &mut self.insts[p as usize].op else {
                        unreachable!()
                    };
                    incoming.retain(|&(_, from)| reached[from] && from != t && from != f);
                    if incoming.is_empty() {
                        repl[p as usize] = Some(sel);
                    } else {
                        incoming.push((sel, entry));
                        remaining_phis.push(p);
                    }
                }
                self.blocks[m].phis = remaining_phis;
                self.blocks[entry].term = Some(Term::Br(m));
                incoming_edges[m] = incoming_edges[m].saturating_sub(1);
                touched[entry] = true;
                touched[m] = true;
                changed = true;
            }

            if !changed {
                break;
            }
            any_changed = true;
            if repl.iter().any(Option::is_some) {
                repl.resize(self.insts.len(), None);
                self.rewrite_values(&repl);
            }
        }
        any_changed
    }

    /// Retypes connected components of `i32` `Phi` and `Select` instructions
    /// directly to `float` when every external input carries float bits (a
    /// `bitcast float -> i32`, 32-bit int constant, or `undef`) and every
    /// external use is `bitcast i32 -> float`, eliminating bitcast churn and
    /// reducing register pressure.
    fn retype_float_joins(&mut self) {
        let (float, i32t) = (self.float(), self.int(32));
        let instructions = || {
            self.blocks
                .iter()
                .flat_map(|b| b.phis.iter().chain(&b.body).copied())
        };
        let joins: Vec<_> = instructions()
            .filter(|&i| {
                let inst = &self.insts[i as usize];
                inst.ty == i32t && matches!(inst.op, Op::Phi(_) | Op::Select(..))
            })
            .collect();
        if joins.is_empty() {
            return;
        }
        let mut index = vec![None; self.insts.len()];
        for (n, &i) in joins.iter().enumerate() {
            index[i as usize] = Some(n);
        }
        let join_index = |v: V| match v {
            V::Inst(i) => index[i as usize],
            _ => None,
        };
        let mut neighbors = vec![Vec::new(); joins.len()];
        let mut blocked = vec![false; joins.len()];
        for (n, &i) in joins.iter().enumerate() {
            let mut input = |v| {
                if let Some(m) = join_index(v) {
                    if n != m {
                        neighbors[n].push(m);
                        neighbors[m].push(n);
                    }
                } else if !matches!(v, V::Const(c) if matches!(self.consts[c as usize].1, Const::Int(_) | Const::Undef))
                    && !matches!(self.op_of(v), Some(&Op::Cast(Cast::Bitcast, f))
                        if self.type_of(f) == float)
                {
                    blocked[n] = true;
                }
            };
            match &self.insts[i as usize].op {
                Op::Phi(incoming) => incoming.iter().for_each(|&(v, _)| input(v)),
                &Op::Select(_, a, b) => {
                    input(a);
                    input(b);
                }
                _ => unreachable!(),
            }
        }
        let mut casts = Vec::new();
        let mut block_use = |v| {
            if let Some(n) = join_index(v) {
                blocked[n] = true;
            }
        };
        for i in instructions() {
            let inst = &self.insts[i as usize];
            if let Op::Cast(Cast::Bitcast, v) = inst.op
                && inst.ty == float
                && let Some(n) = join_index(v)
            {
                casts.push((i, n));
            } else if index[i as usize].is_none() {
                for_each_operand(&inst.op, &mut block_use);
            } else if let Op::Select(c, _, _) = inst.op {
                block_use(c);
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, v) = *md {
                block_use(v);
            }
        }
        let mut seen = vec![false; joins.len()];
        let mut convert = vec![false; joins.len()];
        let mut repl = vec![None; self.insts.len()];
        for (cast, n) in casts {
            if !seen[n] {
                let mut component = vec![n];
                seen[n] = true;
                let mut cursor = 0;
                while let Some(&m) = component.get(cursor) {
                    cursor += 1;
                    for &next in &neighbors[m] {
                        if !seen[next] {
                            seen[next] = true;
                            component.push(next);
                        }
                    }
                }
                if component.iter().all(|&m| !blocked[m]) {
                    for m in component {
                        convert[m] = true;
                    }
                }
            }
            if convert[n] {
                repl[cast as usize] = Some(V::Inst(joins[n]));
            }
        }
        if !convert.iter().any(|&c| c) {
            return;
        }
        for (n, &i) in joins.iter().enumerate() {
            if !convert[n] {
                continue;
            }
            let mut op = self.insts[i as usize].op.clone();
            let mut input = |v: V| {
                if join_index(v).is_some() {
                    v
                } else if self.undef_value(v) {
                    self.undef(float)
                } else if let Some(&Op::Cast(Cast::Bitcast, f)) = self.op_of(v) {
                    f
                } else if let Some((_, bits)) = self.int_k(v) {
                    self.f32(bits as u32)
                } else {
                    unreachable!("proved float bits")
                }
            };
            match &mut op {
                Op::Phi(incoming) => incoming.iter_mut().for_each(|(v, _)| *v = input(*v)),
                Op::Select(_, a, b) => {
                    *a = input(*a);
                    *b = input(*b);
                }
                _ => unreachable!(),
            }
            self.insts[i as usize] = Inst { ty: float, op };
        }
        self.rewrite_values(&repl);
    }

    /// Recognizes a non-UAV raw-buffer SRV `dx.op.rawBufferLoad.*` call.
    fn raw_srv_load(&self, i: u32) -> Option<(u32, &[V])> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !self.funcs[*f as usize]
            .name
            .starts_with("dx.op.rawBufferLoad.")
        {
            return None;
        }
        let handle = *args.get(1)?;
        if self.read_only_buffers || self.immutable_handles.contains(&handle) {
            return Some((*f, args.as_slice()));
        }
        let V::Inst(hi) = handle else {
            return None;
        };
        let Op::Call(annotate, a) = &self.insts[hi as usize].op else {
            return None;
        };
        if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let V::Const(props) = *a.get(2)? else {
            return None;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return None;
        };
        // RawBuffer SRV (kind == 11), no UAV / coherent / ROV bits.
        (self.int_k(V::Const(*words.first()?)) == Some((32, 11))).then_some((*f, args.as_slice()))
    }

    /// Splits a 32-bit byte address into `(Option<base>, byte_offset, align_limit)`
    /// where `byte_offset < align_limit` guarantees `base + byte_offset` never
    /// carries past the proven alignment boundary of `base` (zero wraparound).
    fn raw_addr_base_offset(&self, v: V) -> Option<(Option<V>, u32, u64)> {
        if let Some((32, k)) = self.int_k(v) {
            return Some((None, k as u32, u64::from(u32::MAX) + 1));
        }
        if let V::Inst(id) = v
            && let Op::Bin(op @ (Bin::Add | Bin::Or), lhs, rhs) = self.insts[id as usize].op
        {
            let pair = match (self.int_k(lhs), self.int_k(rhs)) {
                (None, Some((32, k))) => Some((lhs, k as u32)),
                (Some((32, k)), None) => Some((rhs, k as u32)),
                _ => None,
            };
            if let Some((base, k)) = pair {
                let zeros = self.known_low_zeros(base).min(31);
                let align_limit = 1u64 << zeros;
                if zeros >= 4 && u64::from(k) < align_limit {
                    let _ = op;
                    return Some((Some(base), k, align_limit));
                }
            }
        }
        let zeros = self.known_low_zeros(v).min(31);
        if zeros >= 4 {
            return Some((Some(v), 0, 1u64 << zeros));
        }
        None
    }

    /// Coalesces contiguous non-overlapping scalar/narrow raw-buffer SRV
    /// `rawBufferLoad` calls within a single basic block and store-free region
    /// into a single 2-, 3-, or 4-wide vector load placed at the earliest load
    /// in the run.
    fn coalesce_raw_loads(&mut self) {
        let mut only_extract_uses = vec![true; self.insts.len()];
        for blk in &self.blocks {
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(id) = v {
                        only_extract_uses[id as usize] = false;
                    }
                });
            }
            for &id in &blk.body {
                if matches!(self.insts[id as usize].op, Op::Extract(V::Inst(_), 0..=3)) {
                    continue;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        only_extract_uses[src as usize] = false;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(id), _, _)) = blk.term {
                only_extract_uses[id as usize] = false;
            }
        }
        let effects = self.effects();
        let mut def_block = vec![usize::MAX; self.insts.len()];
        let mut def_pos = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
                def_pos[p as usize] = 0;
            }
            for (pos, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = pos + 1;
            }
        }
        let is_before = |v: V, blk: usize, pos: usize, def_block: &[usize], def_pos: &[usize]| -> bool {
            match v {
                V::Inst(id) => {
                    let db = def_block[id as usize];
                    db != blk || def_pos[id as usize] <= pos
                }
                _ => true,
            }
        };

        #[derive(Clone)]
        struct Candidate {
            pos: usize,
            inst: u32,
            handle: V,
            base: Option<V>,
            off: u32,
            align_limit: u64,
            width: u32,
            addr: V,
            opcode: V,
            elem_off: V,
            align: V,
        }

        let mut repl_extract: HashMap<(u32, u32), (V, u32)> = HashMap::default();
        let num_blocks = self.blocks.len();
        for b in 0..num_blocks {
            let body_len = self.blocks[b].body.len();
            if body_len < 2 {
                continue;
            }
            let mut region_id = 0u32;
            let mut by_key: HashMap<(u32, V, Option<V>, u32), Vec<Candidate>> = HashMap::default();
            for pos in 0..body_len {
                let id = self.blocks[b].body[pos];
                if self.class(&effects, id) == Effect::Writes {
                    region_id += 1;
                    continue;
                }
                let Some((f, args)) = self.raw_srv_load(id) else {
                    continue;
                };
                if !only_extract_uses[id as usize] {
                    continue;
                }
                let [opcode, handle, index, elem_off, mask_v, align_v] = *args else {
                    continue;
                };
                if !self.undef_value(elem_off) {
                    continue;
                }
                if self.int_k(align_v) != Some((32, 4)) {
                    continue;
                }
                let Some((8, mask_bits)) = self.int_k(mask_v) else {
                    continue;
                };
                let width = match mask_bits {
                    1 => 1,
                    3 => 2,
                    7 => 3,
                    _ => continue,
                };
                let Some((base, off, align_limit)) = self.raw_addr_base_offset(index) else {
                    continue;
                };
                if !off.is_multiple_of(4) {
                    continue;
                }
                by_key
                    .entry((region_id, handle, base, f))
                    .or_default()
                    .push(Candidate {
                        pos,
                        inst: id,
                        handle,
                        base,
                        off,
                        align_limit,
                        width,
                        addr: index,
                        opcode,
                        elem_off,
                        align: align_v,
                    });
            }
            if by_key.is_empty() {
                continue;
            }
            let mut removed = vec![false; body_len];
            let mut insertions: Vec<(usize, u32)> = Vec::new();
            for ((_, _, _, f), mut cands) in by_key {
                if cands.len() < 2 {
                    continue;
                }
                cands.sort_by_key(|c| (c.off, c.pos));
                let mut i = 0;
                while i < cands.len() {
                    let run_start = cands[i].off;
                    let limit = cands[i].align_limit;
                    let mut run = vec![cands[i].clone()];
                    let mut cur_end = match run_start.checked_add(4 * cands[i].width) {
                        Some(end) if u64::from(end) <= limit => end,
                        _ => {
                            i += 1;
                            continue;
                        }
                    };
                    let mut j = i + 1;
                    while j < cands.len() && cur_end - run_start < 16 {
                        if let Some(new_end) = cands[j].off.checked_add(4 * cands[j].width)
                            && cands[j].off >= cur_end
                            && cands[j].off <= cur_end + 4
                            && new_end - run_start <= 16
                            && u64::from(new_end) <= limit
                        {
                            cur_end = new_end;
                            run.push(cands[j].clone());
                            j += 1;
                        } else if cands[j].off < cur_end {
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    let total_dwords = (cur_end - run_start) / 4;
                    i = if run.len() >= 2 { j } else { i + 1 };
                    if run.len() < 2 || total_dwords > 4 {
                        continue;
                    }
                    let first_pos = run.iter().map(|c| c.pos).min().unwrap();
                    let min_cand = &run[0];
                    if !is_before(min_cand.handle, b, first_pos, &def_block, &def_pos) {
                        continue;
                    }
                    if let Some(base) = min_cand.base
                        && !is_before(base, b, first_pos, &def_block, &def_pos)
                    {
                        continue;
                    }
                    let wide_mask = self.i8(((1u32 << total_dwords) - 1) as u8);
                    let wide_addr = if is_before(min_cand.addr, b, first_pos, &def_block, &def_pos) {
                        min_cand.addr
                    } else if let Some(base) = min_cand.base {
                        if run_start == 0 {
                            base
                        } else {
                            let off_v = self.i32(run_start);
                            let i32_ty = self.int(32);
                            let add_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i32_ty,
                                op: Op::Bin(Bin::Add, base, off_v),
                            });
                            def_block.push(b);
                            def_pos.push(first_pos);
                            insertions.push((first_pos, add_id));
                            V::Inst(add_id)
                        }
                    } else {
                        self.i32(run_start)
                    };
                    let ret_ty = self.insts[min_cand.inst as usize].ty;
                    let wide_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: ret_ty,
                        op: Op::Call(
                            f,
                            vec![
                                min_cand.opcode,
                                min_cand.handle,
                                wide_addr,
                                min_cand.elem_off,
                                wide_mask,
                                min_cand.align,
                            ],
                        ),
                    });
                    def_block.push(b);
                    def_pos.push(first_pos);
                    insertions.push((first_pos, wide_id));
                    for c in &run {
                        removed[c.pos] = true;
                        let lane_base = (c.off - run_start) / 4;
                        for lane in 0..c.width {
                            repl_extract.insert((c.inst, lane), (V::Inst(wide_id), lane_base + lane));
                        }
                    }
                }
            }
            if !insertions.is_empty() {
                insertions.sort_by_key(|&(pos, _)| pos);
                let old_body = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(old_body.len() + insertions.len());
                let mut ins_idx = 0;
                for (pos, id) in old_body.into_iter().enumerate() {
                    while ins_idx < insertions.len() && insertions[ins_idx].0 == pos {
                        new_body.push(insertions[ins_idx].1);
                        ins_idx += 1;
                    }
                    if !removed[pos] {
                        new_body.push(id);
                    }
                }
                while ins_idx < insertions.len() {
                    new_body.push(insertions[ins_idx].1);
                    ins_idx += 1;
                }
                self.blocks[b].body = new_body;
            }
        }
        if !repl_extract.is_empty() {
            for blk in &self.blocks {
                for &id in &blk.body {
                    if let Op::Extract(V::Inst(src), field) = self.insts[id as usize].op
                        && let Some(&(new_src, new_field)) = repl_extract.get(&(src, field))
                    {
                        self.insts[id as usize].op = Op::Extract(new_src, new_field);
                    }
                }
            }
        }
    }

    /// Narrows the component mask of `dx.op.rawBufferLoad.*` calls when higher
    /// lanes (and status lane 4) are never extracted, reducing GPU fetch width
    /// and VGPR register pressure.
    fn narrow_raw_loads(&mut self) {
        let reached = self.reached();
        let mut used_lanes = vec![0u8; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v {
                        used_lanes[src as usize] = 0xFF;
                    }
                });
            }
            for &id in &blk.body {
                if let Op::Extract(V::Inst(src), lane) = self.insts[id as usize].op {
                    if lane <= 3 {
                        if used_lanes[src as usize] != 0xFF {
                            used_lanes[src as usize] |= 1u8 << lane;
                        }
                    } else {
                        used_lanes[src as usize] = 0xFF;
                    }
                    continue;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        used_lanes[src as usize] = 0xFF;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term {
                used_lanes[src as usize] = 0xFF;
            }
        }
        for (b, &is_reached) in reached.iter().enumerate() {
            if !is_reached {
                continue;
            }
            for pos in 0..self.blocks[b].body.len() {
                let id = self.blocks[b].body[pos];
                let lanes = used_lanes[id as usize];
                if lanes == 0 || lanes == 0xFF {
                    continue;
                }
                let orig_w = match &self.insts[id as usize].op {
                    Op::Call(f, args)
                        if self.funcs[*f as usize]
                            .name
                            .starts_with("dx.op.rawBufferLoad.")
                            && args.len() == 6 =>
                    {
                        match self.int_k(args[4]) {
                            Some((8, 3)) => 2u32,
                            Some((8, 7)) => 3,
                            Some((8, 15)) => 4,
                            _ => continue,
                        }
                    }
                    _ => continue,
                };
                let max_lane = 31 - u32::from(lanes).leading_zeros();
                if max_lane + 1 < orig_w {
                    let new_mask = self.i8(((1u32 << (max_lane + 1)) - 1) as u8);
                    if let Op::Call(_, ref mut mut_args) = self.insts[id as usize].op {
                        mut_args[4] = new_mask;
                    }
                }
            }
        }
    }

    fn call_args(&self, v: V, name: &str) -> Option<&[V]> {
        let V::Inst(i) = v else {
            return None;
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        (self.funcs[*f as usize].name == name).then_some(args.as_slice())
    }

    /// Classifies an instruction for [`Self::place_descriptors`]: `Some(true)`
    /// for descriptor/handle/cbuffer targets worth hoisting across sibling
    /// branches or out of loops, `Some(false)` for pure helper arithmetic that
    /// may feed them once its operands are proved invariant.
    fn descriptor_op(&self, i: u32) -> Option<bool> {
        let inst = &self.insts[i as usize];
        match &inst.op {
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor, ..)
                if self.int_bits(inst.ty).is_some() =>
            {
                Some(false)
            }
            Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, amount)
                if self
                    .int_k(*amount)
                    .is_some_and(|(bits, k)| k < u64::from(bits)) =>
            {
                Some(false)
            }
            Op::Cast(Cast::Bitcast | Cast::Trunc | Cast::ZExt | Cast::SExt, _)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..) => Some(false),
            Op::Call(f, args) => match (self.funcs[*f as usize].name.as_str(), &args[..]) {
                ("dx.op.createHandleFromHeap", [_, _, _, uniform])
                    if self.int_k(*uniform) == Some((1, 0)) =>
                {
                    Some(true)
                }
                ("dx.op.annotateHandle", [_, handle, _]) => Some(
                    self.call_args(*handle, "dx.op.createHandleFromHeap")
                        .is_some()
                        || self
                            .call_args(*handle, "dx.op.createHandleFromBinding")
                            .is_some(),
                ),
                ("dx.op.createHandleFromBinding", [_, _, index, uniform])
                    if self.int_k(*index).is_some() && self.int_k(*uniform) == Some((1, 0)) =>
                {
                    Some(false)
                }
                (name, _)
                    if name.starts_with("dx.op.cbufferLoadLegacy.")
                        || name == "dx.op.getDimensions" =>
                {
                    Some(true)
                }
                ("dx.op.binary.i32", [opcode, _, _])
                    if matches!(self.int_k(*opcode), Some((32, 37..=40))) =>
                {
                    Some(false)
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn key_of(&self, inst: &Inst) -> Option<Key> {
        let commute = |op, a: V, b: V| {
            let order = matches!(
                op,
                Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor
            ) && self.int_bits(inst.ty).is_some();
            if order && b < a { (b, a) } else { (a, b) }
        };
        Some(match &inst.op {
            &Op::Bin(op, a, b) => {
                let (a, b) = commute(op, a, b);
                Key::Bin(op as u8, a, b)
            }
            &Op::Cast(op, v) => Key::Cast(op as u8, inst.ty, v),
            &Op::Cmp(p, a, b) => {
                let (a, b) = if matches!(p, pred::EQ | pred::NE | pred::OEQ | pred::UNE) && b < a {
                    (b, a)
                } else {
                    (a, b)
                };
                Key::Cmp(p, a, b)
            }
            &Op::Select(c, t, f) => Key::Select(c, t, f),
            &Op::Extract(v, field) => Key::Extract(v, field),
            Op::Call(f, args) => Key::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            &Op::Load(p) => Key::Load(p),
            _ => return None,
        })
    }

    /// Hoists identical pure descriptor/handle/cbuffer expressions duplicated
    /// across sibling branches or inside loops to their dominator-tree LCA
    /// outside loops, eliminating redundant bindless lookups and exposing more
    /// pure CFG diamonds to [`Self::fold_simple_diamonds`].
    fn place_descriptors(&mut self) -> bool {
        struct DescVal {
            inst: u32,
            common: usize,
            move_to: Option<usize>,
            across_blocks: bool,
        }

        let tree = self.dominator_tree();
        let preheader = tree.loop_preheaders();
        let outside_loops = |mut b: usize| {
            while let Some(p) = preheader[b] {
                b = p;
            }
            b
        };
        let mut keys: HashMap<Key, usize> = HashMap::default();
        let mut values = Vec::<DescVal>::new();
        let mut numbers = vec![None::<usize>; self.insts.len()];

        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                let Some(target) = self.descriptor_op(i) else {
                    continue;
                };
                let mut canonical = self.insts[i as usize].clone();
                let mut invariant = true;
                map_operands(&mut canonical.op, |v| match v {
                    V::Const(_) if !self.undef_value(v) => v,
                    V::Inst(j) if numbers[j as usize].is_some() => {
                        V::Inst(values[numbers[j as usize].unwrap()].inst)
                    }
                    _ => {
                        invariant = false;
                        v
                    }
                });
                if !invariant {
                    continue;
                }
                let Some(key) = self.key_of(&canonical) else {
                    continue;
                };
                let n = *keys.entry(key).or_insert_with(|| {
                    let n = values.len();
                    values.push(DescVal {
                        inst: i,
                        common: b,
                        move_to: None,
                        across_blocks: false,
                    });
                    n
                });
                numbers[i as usize] = Some(n);
                let value = &mut values[n];
                value.across_blocks |= b != value.common;
                value.common = tree.common(b, value.common);
                if target && (value.across_blocks || preheader[b].is_some()) {
                    value.move_to = Some(value.common);
                }
            }
        }

        for n in (0..values.len()).rev() {
            if values[n].move_to.is_none() {
                continue;
            }
            let i = values[n].inst;
            let at = outside_loops(values[n].common);
            values[n].move_to = Some(at);
            for_each_operand(&self.insts[i as usize].op, |v| {
                if let V::Inst(j) = v {
                    let op_idx = numbers[j as usize].expect("invariant operand");
                    let operand = &mut values[op_idx];
                    operand.common = tree.common(operand.common, at);
                    operand.move_to = Some(operand.common);
                }
            });
        }
        if values.iter().all(|v| v.move_to.is_none()) {
            return false;
        }

        let mut prefix = vec![Vec::new(); self.blocks.len()];
        let mut repl = vec![None; self.insts.len()];
        for value in &values {
            if let Some(b) = value.move_to {
                prefix[b].push(value.inst);
            }
        }
        for &b in &tree.order {
            let mut body = std::mem::take(&mut prefix[b]);
            for i in self.blocks[b].body.drain(..) {
                if let Some(n) = numbers[i as usize]
                    && values[n].move_to.is_some()
                {
                    if values[n].inst != i {
                        repl[i as usize] = Some(V::Inst(values[n].inst));
                    }
                } else {
                    body.push(i);
                }
            }
            self.blocks[b].body = body;
        }
        self.rewrite_values(&repl);
        true
    }

    /// Computes wave-uniform SSA instructions via fixed-point propagation.
    fn wave_uniform_set(&self) -> Vec<bool> {
        let mut uni = vec![false; self.insts.len()];
        let tree = (!self.blocks.is_empty()).then(|| self.dominator_tree());
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
        }
        let op_uniform = |id: u32, uni: &[bool]| -> bool {
            let is_u = |v: V| match v {
                V::Const(c) => self.consts[c as usize].1 != Const::Undef,
                V::Global(_) | V::Func(_) => true,
                V::Inst(i) => uni[i as usize],
            };
            match &self.insts[id as usize].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => is_u(*a) && is_u(*b),
                Op::Cast(_, v) | Op::Extract(v, _) => is_u(*v),
                Op::Select(c, t, f) => is_u(*c) && is_u(*t) && is_u(*f),
                Op::Phi(incoming) => {
                    let Some(ref tree) = tree else {
                        return false;
                    };
                    let b = def_block[id as usize];
                    if b == usize::MAX || b == 0 || tree.idom[b] == usize::MAX {
                        return false;
                    }
                    if !incoming.iter().all(|&(v, _)| is_u(v)) {
                        return false;
                    }
                    // Conservative uniform-CFG check: every predecessor's
                    // immediate dominator path back to `idom[b]` uses only
                    // uniform branch conditions.
                    let stop = tree.idom[b];
                    let mut visited = vec![false; self.blocks.len()];
                    let mut stack = Vec::new();
                    for &(_, pred) in incoming {
                        if tree.idom[pred] == usize::MAX {
                            continue;
                        }
                        if !visited[pred] {
                            visited[pred] = true;
                            stack.push(pred);
                        }
                    }
                    while let Some(x) = stack.pop() {
                        if let Some(Term::CondBr(c, _, _)) = self.blocks[x].term
                            && !is_u(c)
                        {
                            return false;
                        }
                        if x == stop {
                            continue;
                        }
                        if x == 0 {
                            return false;
                        }
                        for &p in &tree.preds[x] {
                            if tree.idom[p] != usize::MAX && !visited[p] {
                                visited[p] = true;
                                stack.push(p);
                            }
                        }
                    }
                    true
                }
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize]
                        .name
                        .strip_prefix("dx.op.")
                        .unwrap_or(&self.funcs[*f as usize].name);
                    if name == "groupId.i32"
                        || name == "waveGetLaneCount"
                        || name.starts_with("waveReadLaneFirst.")
                        || name.starts_with("waveActive")
                    {
                        true
                    } else if name.starts_with("cbufferLoadLegacy.")
                        || name == "getDimensions"
                        || name == "createHandleFromBinding"
                        || name == "createHandleFromHeap"
                        || name == "annotateHandle"
                        || name.starts_with("unary.")
                        || name.starts_with("binary.")
                        || name.starts_with("tertiary.")
                        || name.starts_with("unaryBits.")
                    {
                        args.iter().all(|&a| is_u(a))
                    } else if (name.starts_with("rawBufferLoad.") || name.starts_with("bufferLoad."))
                        && args.len() >= 3
                        && (self.read_only_buffers
                            || self.immutable_handles.contains(&args[1]))
                    {
                        args.iter()
                            .enumerate()
                            .all(|(idx, &a)| (idx == 3 && self.undef_value(a)) || is_u(a))
                    } else {
                        false
                    }
                }
                _ => false,
            }
        };

        let reached = self.reached();
        for _ in 0..8 {
            let mut changed = false;
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &id in blk.phis.iter().chain(&blk.body) {
                    if !uni[id as usize] && op_uniform(id, &uni) {
                        uni[id as usize] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        uni
    }

    /// Eliminates redundant `waveReadLaneFirst`/`waveReadLaneAt` calls on
    /// wave-uniform values, and folds constant/identity `countbits`, `bfrev`,
    /// and `imin`/`imax`/`umin`/`umax` intrinsics.
    fn fold_uniform_and_idioms(&mut self) -> bool {
        let reached = self.reached();
        let uni = self.wave_uniform_set();
        let mut repl = vec![None; self.insts.len()];
        let mut changed = false;

        for (b, &is_reached) in reached.iter().enumerate() {
            if !is_reached {
                continue;
            }
            for idx in 0..self.blocks[b].body.len() {
                let id = self.blocks[b].body[idx];
                let Op::Call(f, ref args) = self.insts[id as usize].op else {
                    continue;
                };
                let name = self.funcs[f as usize].name.as_str();
                match (name, args.as_slice()) {
                    // WaveReadLaneFirst(x) / WaveReadLaneAt(x, lane) on uniform `x` -> `x`.
                    ("dx.op.waveReadLaneFirst.i32" | "dx.op.waveReadLaneFirst.f32", &[op, x])
                        if self.int_k(op) == Some((32, 118)) =>
                    {
                        let is_u = match x {
                            V::Const(c) => self.consts[c as usize].1 != Const::Undef,
                            V::Inst(xi) => uni[xi as usize],
                            _ => false,
                        };
                        if is_u {
                            repl[id as usize] = Some(x);
                            changed = true;
                        }
                    }
                    ("dx.op.waveReadLaneAt.i32" | "dx.op.waveReadLaneAt.f32", &[op, x, _])
                        if self.int_k(op) == Some((32, 117)) =>
                    {
                        let is_u = match x {
                            V::Const(c) => self.consts[c as usize].1 != Const::Undef,
                            V::Inst(xi) => uni[xi as usize],
                            _ => false,
                        };
                        if is_u {
                            repl[id as usize] = Some(x);
                            changed = true;
                        }
                    }
                    // countbits (31) and bfrev (30) of a constant.
                    ("dx.op.unaryBits.i32", &[op, x]) => {
                        if let Some((32, k)) = self.int_k(x) {
                            match self.int_k(op) {
                                Some((32, 31)) => {
                                    repl[id as usize] = Some(self.i32((k as u32).count_ones()));
                                    changed = true;
                                }
                                Some((32, 30)) => {
                                    repl[id as usize] = Some(self.i32((k as u32).reverse_bits()));
                                    changed = true;
                                }
                                _ => {}
                            }
                        }
                    }
                    // imin (37), imax (38), umin (39), umax (40).
                    ("dx.op.binary.i32", &[op, a, b_val]) => {
                        let Some((32, code)) = self.int_k(op) else {
                            continue;
                        };
                        if !matches!(code, 37..=40) {
                            continue;
                        }
                        if a == b_val {
                            repl[id as usize] = Some(a);
                            changed = true;
                            continue;
                        }
                        let (ka, kb) = (
                            self.int_k(a).map(|(_, k)| k as u32),
                            self.int_k(b_val).map(|(_, k)| k as u32),
                        );
                        if let (Some(x), Some(y)) = (ka, kb) {
                            let r = match code {
                                37 => (x as i32).min(y as i32) as u32,
                                38 => (x as i32).max(y as i32) as u32,
                                39 => x.min(y),
                                _ => x.max(y),
                            };
                            repl[id as usize] = Some(self.i32(r));
                            changed = true;
                            continue;
                        }
                        let folded = match (code, ka, kb) {
                            (39, Some(0), _) | (39, _, Some(0)) => Some(self.i32(0)),
                            (39, Some(u32::MAX), _) => Some(b_val),
                            (39, _, Some(u32::MAX)) => Some(a),
                            (40, Some(0), _) => Some(b_val),
                            (40, _, Some(0)) => Some(a),
                            (40, Some(u32::MAX), _) | (40, _, Some(u32::MAX)) => {
                                Some(self.i32(u32::MAX))
                            }
                            // `umin(x & m, k) -> x & m` when `m <= k`.
                            (39, None, Some(k)) => self
                                .op_of(a)
                                .and_then(|o| match *o {
                                    Op::Bin(Bin::And, l, r) => self
                                        .int_k(l)
                                        .or_else(|| self.int_k(r))
                                        .filter(|&(_, m)| m <= u64::from(k))
                                        .map(|_| a),
                                    _ => None,
                                }),
                            (39, Some(k), None) => self
                                .op_of(b_val)
                                .and_then(|o| match *o {
                                    Op::Bin(Bin::And, l, r) => self
                                        .int_k(l)
                                        .or_else(|| self.int_k(r))
                                        .filter(|&(_, m)| m <= u64::from(k))
                                        .map(|_| b_val),
                                    _ => None,
                                }),
                            _ => None,
                        };
                        if let Some(v) = folded {
                            repl[id as usize] = Some(v);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if changed {
            self.rewrite_values(&repl);
        }
        changed
    }

    fn quad_float_read(&self, v: V, reads: &HashSet<V>) -> Option<(V, u64)> {
        let &Op::Cast(Cast::Bitcast, q) = self.op_of(v)? else {
            return None;
        };
        if !reads.contains(&q) {
            return None;
        }
        let &[op, x, lane] = self.call_args(q, "dx.op.quadReadLaneAt.i32")? else {
            return None;
        };
        (self.int_k(op) == Some((32, 122))).then_some((x, self.int_k(lane)?.1))
    }

    fn quad_difference(&self, i: u32, reads: &HashSet<V>) -> Option<(V, u32, u32)> {
        let inst = &self.insts[i as usize];
        let Op::Bin(Bin::Sub, a, b) = inst.op else {
            return None;
        };
        if !matches!(self.types[inst.ty.0 as usize], TypeDef::Float) {
            return None;
        }
        let ((x, hi), (y, lo)) = (
            self.quad_float_read(a, reads)?,
            self.quad_float_read(b, reads)?,
        );
        if x != y {
            return None;
        }
        match (hi, lo) {
            (1, 0) => Some((x, 83, 0)),
            (3, 2) => Some((x, 83, 2)),
            (2, 0) => Some((x, 84, 0)),
            (3, 1) => Some((x, 84, 1)),
            _ => None,
        }
    }

    /// Folds RDNA2 quad-lane subtraction idioms (`quadReadLaneAt(x, 1) - quadReadLaneAt(x, 0)`,
    /// etc.) into native hardware `dx.op.unary.f32` `DerivFineX` (83) / `DerivFineY` (84).
    fn fold_quad_derivatives(&mut self) {
        let has_quad = self
            .funcs
            .iter()
            .any(|f| f.name == "dx.op.quadReadLaneAt.i32");
        if !has_quad {
            return;
        }
        let reached = self.reached();
        for (block, &is_reached) in reached.iter().enumerate() {
            if !is_reached || self.blocks[block].body.len() < 3 {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[block].body);
            let mut reads = HashSet::default();
            let mut floats: HashMap<V, V> = HashMap::default();
            for i in body {
                if let Some((x, opcode, lane)) = self.quad_difference(i, &reads) {
                    let (float, i32t) = (self.float(), self.int(32));
                    let input = *floats.entry(x).or_insert_with(|| {
                        if let Some(&Op::Cast(Cast::Bitcast, f)) = self.op_of(x)
                            && self.type_of(f) == float
                        {
                            f
                        } else {
                            self.cast(block, Cast::Bitcast, x, float)
                        }
                    });
                    let ty = self.func_ty(float, vec![i32t, float]);
                    let f = self.function("dx.op.unary.f32", ty, Some(Attr::ReadNone), false);
                    let code = self.i32(opcode);
                    let fine = self.call(block, f, vec![code, input]);
                    let ty = self.func_ty(float, vec![i32t, float, i32t]);
                    let V::Func(f) =
                        self.function("dx.op.quadReadLaneAt.f32", ty, Some(Attr::NoUnwind), false)
                    else {
                        unreachable!()
                    };
                    let code = self.i32(122);
                    let lane = self.i32(lane);
                    self.insts[i as usize].op = Op::Call(f, vec![code, fine, lane]);
                } else if let Op::Call(f, _) = self.insts[i as usize].op {
                    match self.funcs[f as usize].name.as_str() {
                        "dx.op.quadReadLaneAt.i32" => {
                            reads.insert(V::Inst(i));
                        }
                        "dx.op.discard" => reads.clear(),
                        _ => {}
                    }
                }
                self.blocks[block].body.push(i);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `main` with one block and a function of each kind of effect.
    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            pure,
            reads,
            writes,
        }
    }

    fn body(m: &Module, b: usize) -> usize {
        m.blocks[b].body.len()
    }

    #[test]
    fn loop_hoisting_keeps_a_table_load_behind_its_bounds_check() {
        for exits_on_invalid_index in [false, true] {
            let Kit { mut m, b: entry, reads, writes, .. } = kit();
            let (zero, one, two) = (m.i32(0), m.i32(1), m.i32(2));
            let i32t = m.int(32);
            let table_ty = m.array(2, i32t);
            let init = m.aggregate(table_ty, &[one, two]);
            let table = m.constant_global("table", init);
            let index = m.call(entry, reads, vec![zero, one]);
            let (head, in_bounds, latch, exit) =
                (m.new_block(), m.new_block(), m.new_block(), m.new_block());
            m.terminate(entry, Term::Br(head));
            let valid = m.cmp(head, pred::IULT, index, two);
            let invalid = if exits_on_invalid_index { exit } else { latch };
            m.terminate(head, Term::CondBr(valid, in_bounds, invalid));
            let address = m.element(in_bounds, table, index);
            let value = m.load(in_bounds, address);
            m.call(in_bounds, writes, vec![value, zero]);
            m.terminate(in_bounds, Term::Br(latch));
            let count = m.call(latch, reads, vec![one, one]);
            let repeat = m.cmp(latch, pred::NE, count, zero);
            m.terminate(latch, Term::CondBr(repeat, head, exit));
            m.terminate(exit, Term::Ret);

            m.optimise(ALL);
            let V::Inst(load) = value else { unreachable!() };
            assert!(
                m.blocks[in_bounds].body.contains(&load),
                "a load must only run for an in-range index (early exit: {exits_on_invalid_index})"
            );
            let _ = m.write();
        }
    }

    #[test]
    fn unread_results_without_effect_are_dropped() {
        let Kit {
            mut m,
            b,
            pure,
            reads,
            writes,
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let used = m.call(b, reads, vec![one, two]);
        let dead = m.call(b, reads, vec![two, one]);
        let chain = m.bin(b, Bin::Add, dead, one);
        let _unread = m.call(b, pure, vec![chain, two]);
        // A store's result is unread and stays, with what it reads.
        let kept = m.bin(b, Bin::Add, used, two);
        m.call(b, writes, vec![kept, one]);
        m.terminate(b, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(body(&m, b), 3, "the load, the add and the store");
        m.write();
    }

    #[test]
    fn branch_conditions_and_phi_cycles() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        // A counter that decides the branch, and a register that only
        // feeds itself round the loop.
        let count = m.phi(head, i32t);
        let idle = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let idle_next = m.call(head, reads, vec![idle, one]);
        let more = m.cmp(head, pred::IULT, next, one);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
        m.call(exit, writes, vec![zero, one]);
        m.terminate(exit, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
        assert_eq!(body(&m, head), 2, "the step and the test");
        assert_eq!(body(&m, exit), 1);
        m.write();
    }

    #[test]
    fn wave_operations_have_no_effect_of_their_own() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let first = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let barrier =
            k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let one = k.m.i32(1);
        k.m.call(k.b, first, vec![one, one]);
        k.m.call(k.b, barrier, vec![one, one]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        assert_eq!(body(&k.m, k.b), 1, "the barrier");
        let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
            panic!("a call");
        };
        assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
        // Mac: the declarations nothing calls any more are left out when
        // the module is written (`Module::kept`), not here: `main` and the
        // barrier.
        let (_, (_, written)) = k.m.kept(&k.m.plan());
        assert_eq!(written, 2);
        k.m.write();
    }

    /// The operands of each store left in block `b`.
    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn constants_and_identities_fold() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
        let x = m.call(b, reads, vec![one, one]);
        // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
        let a = m.bin(b, Bin::Add, x, zero);
        let a = m.bin(b, Bin::And, all, a);
        let a = m.bin(b, Bin::LShr, a, zero);
        let a = m.bin(b, Bin::Mul, a, one);
        let a = m.bin(b, Bin::Or, a, a);
        // There and back.
        let f = m.cast(b, Cast::Bitcast, a, f32t);
        let a = m.cast(b, Cast::Bitcast, f, i32t);
        // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
        let k = m.i32(262168);
        let sixteen = m.i32(16);
        let k = m.bin(b, Bin::LShr, k, sixteen);
        let k127 = m.i32(127);
        let k = m.bin(b, Bin::And, k, k127);
        let minus8 = m.i32(-8i32 as u32);
        let s = m.bin(b, Bin::AShr, minus8, one);
        // A shift by the width is left alone.
        let k32 = m.i32(32);
        let wide = m.bin(b, Bin::Shl, one, k32);
        // A select between a value and itself, and on a constant.
        let c = m.cmp(b, pred::IULT, zero, one);
        let sel = m.select(b, c, a, wide);
        let same = m.select(b, c, sel, sel);
        m.call(b, writes, vec![same, k]);
        m.call(b, writes, vec![s, wide]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);
        assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
        let four = m.i32(4);
        let minus4 = m.i32(-4i32 as u32);
        let stores = stores(&m, b);
        assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
        m.write();
    }

    #[test]
    fn float_arithmetic_is_not_folded() {
        let Kit {
            mut m, b, writes, ..
        } = kit();
        let f32t = m.float();
        let fty = m.func_ty(f32t, vec![f32t, f32t]);
        let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
        let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
        let x = m.call(b, input, vec![zero, zero]);
        let y = m.call(b, input, vec![one, one]);
        let a = m.bin(b, Bin::Add, x, zero);
        let p = m.bin(b, Bin::Mul, a, one);
        // The same sum the other way round is another instruction.
        let xy = m.bin(b, Bin::Add, x, y);
        let yx = m.bin(b, Bin::Add, y, x);
        // Constants compare here: 1 < 2, and nothing equals a NaN.
        let nan = m.f32(f32::NAN.to_bits());
        let lt = m.cmp(b, pred::OLT, one, two);
        let eq = m.cmp(b, pred::OEQ, nan, nan);
        let une = m.cmp(b, pred::UNE, nan, one);
        let sel = m.select(b, lt, xy, yx);
        let sel = m.select(b, eq, p, sel);
        let sel = m.select(b, une, sel, p);
        m.call(b, writes, vec![sel, p]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);
        // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
        // selects are gone.
        assert_eq!(body(&m, b), 6);
        assert_eq!(stores(&m, b), [[xy, p]]);
        m.write();
    }

    /// entry: `c = x < y`, branch to `then` or `other`, which join.
    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        c: V,
        then: usize,
        other: usize,
        join: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            c,
            then,
            other,
            join,
        }
    }

    #[test]
    fn a_value_is_reused_below_its_block_and_not_beside_it() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    pure,
                    writes,
                    ..
                },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        // The entry's value again in a branch; a branch's value again in
        // the other branch and in the join (neither is on every path).
        let top = m.call(b, pure, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, pure, vec![x, y]);
        let side = m.bin(then, Bin::Add, y, x);
        m.call(then, writes, vec![again, side]);
        let beside = m.bin(other, Bin::Add, x, y);
        m.call(other, writes, vec![beside, beside]);
        let after = m.bin(join, Bin::Add, x, y);
        m.call(join, writes, vec![after, after]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[top, side]]);
        assert_eq!(body(&m, then), 2);
        assert_eq!(body(&m, other), 2);
        assert_eq!(body(&m, join), 2);
        m.write();
    }

    #[test]
    fn a_branch_taken_says_what_its_condition_is() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        // Behind the branch: the condition again (a guard), its opposite
        // comparison, and a guarded write.
        let guard = m.bin(then, Bin::And, c, d);
        let old = m.select(then, guard, x, y);
        let not = m.cmp(then, pred::IUGE, x, y);
        let new = m.select(then, not, y, old);
        m.call(then, writes, vec![new, new]);
        let kept = m.select(other, c, x, y);
        m.call(other, writes, vec![kept, kept]);
        // After the join nothing is known.
        let open = m.select(join, c, x, y);
        m.call(join, writes, vec![open, open]);
        m.optimise(FOLD | FACTS);
        // then: select(d, x, y) and the store; other: y is stored.
        assert_eq!(body(&m, then), 2);
        let V::Inst(sel) = stores(&m, then)[0][0] else {
            panic!()
        };
        assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
        assert_eq!(stores(&m, other), [[y, y]]);
        assert_eq!(body(&m, join), 2);
        let _ = both;
        m.write();

        // Both terms of an `and` that held hold behind it.
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            ..
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        let (inner, out) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(both, inner, out));
        let a = m.select(inner, c, x, y);
        let z = m.select(inner, d, a, y);
        m.call(inner, writes, vec![z, z]);
        m.terminate(inner, Term::Br(out));
        // Where the `and` did not hold either term may.
        let w = m.select(out, d, x, y);
        m.call(out, writes, vec![w, w]);
        m.terminate(out, Term::Ret);
        m.optimise(FOLD | FACTS);
        assert_eq!(stores(&m, inner), [[x, x]]);
        assert_eq!(body(&m, out), 2);
        m.write();
    }

    #[test]
    fn a_branch_on_a_constant_goes_one_way() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let i32t = m.int(32);
        // Behind the branch the same test again: its other side is never
        // run, and the join behind it has one value.
        let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(then, Term::CondBr(c, deep, never));
        m.terminate(deep, Term::Br(meet));
        m.call(never, writes, vec![y, y]);
        m.terminate(never, Term::Br(meet));
        let p = m.phi(meet, i32t);
        m.set_phi(p, vec![(x, deep), (y, never)]);
        m.call(meet, writes, vec![p, p]);
        m.terminate(meet, Term::Br(join));
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(p, meet), (y, other)]);
        m.call(join, writes, vec![q, q]);
        m.optimise(ALL);
        assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == deep));
        assert_eq!(stores(&m, meet), [[x, x]]);
        assert!(m.blocks[meet].phis.is_empty());
        assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(incoming, &vec![(x, meet), (y, other)]);
        let _ = b;
        m.write();
    }

    #[test]
    fn a_read_is_reused_within_its_block_until_a_store() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        // The entry reads (1, 1) for x: again in the entry it is x; in the
        // next block it is read again.
        let one = m.i32(1);
        let again = m.call(b, reads, vec![one, one]);
        m.call(b, writes, vec![again, y]);
        let after = m.call(b, reads, vec![one, one]);
        let twice = m.call(b, reads, vec![one, one]);
        let sum = m.bin(b, Bin::Add, after, twice);
        m.call(b, writes, vec![sum, sum]);
        let below = m.call(then, reads, vec![one, one]);
        m.call(then, writes, vec![below, below]);
        // A constant buffer cannot change: one load for the function.
        let cfty = m.func_ty(i32t, vec![i32t, i32t]);
        let cb = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            cfty,
            Some(Attr::ReadOnly),
            false,
        );
        let top = m.call(b, cb, vec![one, one]);
        m.call(b, writes, vec![top, top]);
        let under = m.call(then, cb, vec![one, one]);
        m.call(then, writes, vec![under, under]);
        m.optimise(REUSE | LOADS);
        let stores = stores(&m, b);
        assert_eq!(stores[0], [x, y], "the second read is the first");
        let V::Inst(sum) = stores[1][0] else { panic!() };
        assert!(
            matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z) if a == after && z == after),
            "read again after the store, once"
        );
        assert_eq!(stores[2], [top, top]);
        assert_eq!(
            super::tests::stores(&m, then),
            [vec![below, below], vec![top, top]]
        );
        m.write();
    }

    #[test]
    fn a_join_of_one_value_and_two_equal_joins() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        let i32t = m.int(32);
        let one = m.phi(join, i32t);
        m.set_phi(one, vec![(x, then), (x, other)]);
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (y, other)]);
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(y, other), (x, then)]);
        m.call(join, writes, vec![one, p]);
        let sum = m.bin(join, Bin::Add, p, q);
        m.call(join, writes, vec![sum, q]);
        m.optimise(FOLD | REUSE);
        assert_eq!(
            m.blocks[join].phis,
            [match p {
                V::Inst(i) => i,
                _ => unreachable!(),
            }]
        );
        let stores = stores(&m, join);
        assert_eq!(stores[0], [x, p]);
        assert_eq!(stores[1][1], p);
        m.write();
    }

    // ---- the passes against an interpreter, on random programs ----

    /// Runs `m` on `inputs`: the stores it makes, in order (and how it
    /// ended). Reads a value before its definition ran: a panic.
    fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut memory = [0u64; 16];
        let mut trace = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => {
                    match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                        (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                        (Const::Float(bits), _) => u64::from(*bits),
                        _ => 0,
                    }
                }
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..4000 {
            let blk = &m.blocks[b];
            // Joins take their values together, before any is assigned.
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("a value for the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty);
                let float = |x: u64| f32::from_bits(x as u32);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match bits {
                            Some(bits) => {
                                let r = match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x << y,
                                    Bin::LShr => x >> y,
                                    Bin::AShr => (signed(bits, x) >> y) as u64,
                                    Bin::UDiv => x / y,
                                    Bin::URem => x % y,
                                    _ => panic!("no signed divisions here"),
                                };
                                r & mask(bits)
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                let r = match op {
                                    Bin::Add => x + y,
                                    Bin::Sub => x - y,
                                    _ => x * y,
                                };
                                u64::from(r.to_bits())
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let wide = m.int_bits(m.type_of(*x));
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let holds = match wide {
                            Some(bits) => {
                                let (sx, sy) = (signed(bits, x), signed(bits, y));
                                match *p {
                                    pred::EQ => x == y,
                                    pred::NE => x != y,
                                    pred::IUGT => x > y,
                                    pred::IUGE => x >= y,
                                    pred::IULT => x < y,
                                    pred::IULE => x <= y,
                                    pred::SGT => sx > sy,
                                    pred::SGE => sx >= sy,
                                    pred::SLT => sx < sy,
                                    _ => sx <= sy,
                                }
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                if x.is_nan() || y.is_nan() {
                                    p & 8 != 0
                                } else {
                                    (p & 1 != 0 && x == y)
                                        || (p & 2 != 0 && x > y)
                                        || (p & 4 != 0 && x < y)
                                }
                            }
                        };
                        u64::from(holds)
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from_bits = m.int_bits(m.type_of(*x));
                        let x = eval(&vals, *x);
                        match (op, from_bits, bits) {
                            (Cast::Bitcast, _, _) => x,
                            (Cast::ZExt, _, _) => x,
                            (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                            (Cast::Trunc, _, Some(t)) => x & mask(t),
                            _ => panic!("a cast the generator does not make"),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        match name {
                            "dx.op.loadInput.i32" => {
                                u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                            }
                            "dx.op.binary.i32" => a[0].min(a[1]),
                            "dx.op.cbufferLoadLegacy.i32" => u64::from(
                                inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                            ),
                            "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                            "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                            _ => {
                                memory[a[0] as usize % 16] = a[1];
                                trace.push((name.to_owned(), a));
                                0
                            }
                        }
                    }
                    _ => panic!("an instruction the generator does not make"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => {
                    trace.push(("ret".into(), Vec::new()));
                    return trace;
                }
                Term::Br(t) => t,
                Term::CondBr(c, t, f) => {
                    if eval(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
            };
        }
        trace.push(("still running".into(), Vec::new()));
        trace
    }

    /// A random structured program over a few registers, as the lowering
    /// makes them: every register joined at every join, conditions tested
    /// again behind their branch, values computed again.
    struct Gen {
        k: Kit,
        rng: u64,
        regs: Vec<V>,
        conds: Vec<V>,
        cur: usize,
        input: V,
        table: V,
        wave: V,
        /// The operands of the block's last read (to read the place again,
        /// and to store to it).
        last: Option<(V, V)>,
    }

    impl Gen {
        fn next(&mut self, n: u64) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 11) % n
        }

        fn reg(&mut self) -> V {
            let n = self.next(self.regs.len() as u64) as usize;
            self.regs[n]
        }

        /// A register or a small constant.
        fn value(&mut self) -> V {
            match self.next(4) {
                0 => {
                    let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                    self.k.m.i32(k)
                }
                _ => self.reg(),
            }
        }

        fn cond(&mut self) -> V {
            let c = self.cur;
            let made = match self.next(6) {
                0 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    return self.conds[n];
                }
                1 if self.conds.len() > 1 => {
                    let (a, b) = (
                        self.next(self.conds.len() as u64),
                        self.next(self.conds.len() as u64),
                    );
                    let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                    self.k
                        .m
                        .bin(c, op, self.conds[a as usize], self.conds[b as usize])
                }
                2 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    let t = self.k.m.bool(true);
                    self.k.m.bin(c, Bin::Xor, self.conds[n], t)
                }
                _ => {
                    let p = pred::EQ + self.next(10) as u8;
                    let (x, y) = (self.reg(), self.value());
                    self.k.m.cmp(c, p, x, y)
                }
            };
            self.conds.push(made);
            made
        }

        fn statement(&mut self) {
            let c = self.cur;
            let d = self.next(self.regs.len() as u64) as usize;
            let i32t = self.k.m.int(32);
            let f32t = self.k.m.float();
            let r = match self.next(14) {
                0..=3 => {
                    let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                        [self.next(6) as usize];
                    let (x, y) = (self.value(), self.value());
                    self.k.m.bin(c, op, x, y)
                }
                4 => {
                    let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                    let x = self.value();
                    let by = self.next(32) as u32;
                    let by = self.k.m.i32(by);
                    self.k.m.bin(c, op, x, by)
                }
                5 | 6 => {
                    // A guarded write: the old value where the guard fails.
                    let g = self.cond();
                    let x = self.value();
                    self.k.m.select(self.cur, g, x, self.regs[d])
                }
                7 => {
                    let (x, y) = (self.value(), self.value());
                    let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                    self.k.m.call(c, f, vec![x, y])
                }
                8 | 9 => {
                    let again = self.next(2) == 0;
                    let (x, y) = match self.last {
                        Some(last) if again => last,
                        _ => (self.value(), self.value()),
                    };
                    self.last = Some((x, y));
                    self.k.m.call(c, self.k.reads, vec![x, y])
                }
                10 => {
                    // A store, half the time to the place read last.
                    let (mut x, y) = (self.value(), self.value());
                    let there = self.next(2) == 0;
                    if let Some((a, b)) = self.last
                        && there
                    {
                        x = self.k.m.bin(c, Bin::Xor, a, b);
                    }
                    self.k.m.call(c, self.k.writes, vec![x, y]);
                    return;
                }
                11 => {
                    // Float arithmetic, read back as bits.
                    let (x, y) = (self.value(), self.value());
                    let (x, y) = (
                        self.k.m.cast(c, Cast::Bitcast, x, f32t),
                        self.k.m.cast(c, Cast::Bitcast, y, f32t),
                    );
                    let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                    let f = self.k.m.bin(c, op, x, y);
                    if self.next(2) == 0 {
                        let p = self.next(16) as u8;
                        let t = self.k.m.cmp(c, p, f, y);
                        self.conds.push(t);
                    }
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
                12 => {
                    let g = self.cond();
                    self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
                }
                _ => {
                    let x = self.value();
                    let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
            };
            self.regs[d] = r;
        }

        fn code(&mut self, depth: u32) {
            for _ in 0..1 + self.next(6) {
                match self.next(8) {
                    0 | 1 if depth > 0 => self.branch(depth - 1),
                    2 if depth > 0 => self.repeat(depth - 1),
                    _ => self.statement(),
                }
            }
        }

        /// if / else, every register joined.
        fn branch(&mut self, depth: u32) {
            let c = self.cond();
            let i32t = self.k.m.int(32);
            let (then, other, join) = (
                self.k.m.new_block(),
                self.k.m.new_block(),
                self.k.m.new_block(),
            );
            self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
            let (before, known) = (self.regs.clone(), self.conds.len());
            self.cur = then;
            self.last = None;
            self.code(depth);
            let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
            self.k.m.terminate(then_end, Term::Br(join));
            self.conds.truncate(known);
            self.cur = other;
            self.last = None;
            if self.next(3) != 0 {
                self.code(depth);
            }
            let other_end = self.cur;
            self.k.m.terminate(other_end, Term::Br(join));
            self.conds.truncate(known);
            for (r, &t) in then_regs.iter().enumerate() {
                let p = self.k.m.phi(join, i32t);
                self.k
                    .m
                    .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
                self.regs[r] = p;
            }
            self.cur = join;
            self.last = None;
        }

        /// A loop that runs at most a few times, every register joined at
        /// its head.
        fn repeat(&mut self, depth: u32) {
            let i32t = self.k.m.int(32);
            let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
            let before = self.cur;
            self.k.m.terminate(before, Term::Br(head));
            let entering = self.regs.clone();
            let joins: Vec<V> = (0..self.regs.len())
                .map(|_| self.k.m.phi(head, i32t))
                .collect();
            let count = self.k.m.phi(head, i32t);
            self.regs = joins.clone();
            let known = self.conds.len();
            self.cur = head;
            self.last = None;
            self.code(depth);
            let one = self.k.m.i32(1);
            let next = self.k.m.bin(self.cur, Bin::Add, count, one);
            let limit = 1 + self.next(3) as u32;
            let limit = self.k.m.i32(limit);
            let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
            if self.next(2) == 0 {
                let c = self.cond();
                more = self.k.m.bin(self.cur, Bin::And, more, c);
            }
            let latch = self.cur;
            self.k.m.terminate(latch, Term::CondBr(more, head, exit));
            for (r, &p) in joins.iter().enumerate() {
                self.k
                    .m
                    .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
            }
            let zero = self.k.m.i32(0);
            self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
            self.conds.truncate(known);
            self.cur = exit;
            self.last = None;
        }
    }

    fn random_program(seed: u64) -> Module {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let input =
            k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let table = k.m.function(
            "dx.op.cbufferLoadLegacy.i32",
            fty,
            Some(Attr::ReadOnly),
            false,
        );
        let wave = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let b = k.b;
        let mut g = Gen {
            k,
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            regs: Vec::new(),
            conds: Vec::new(),
            cur: b,
            input,
            table,
            wave,
            last: None,
        };
        for r in 0..5 {
            let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
            let v = g.k.m.call(b, input, vec![x, y]);
            g.regs.push(v);
        }
        g.code(3);
        g.code(2);
        // Every register is read at the end.
        for r in 0..g.regs.len() {
            let at = g.k.m.i32(r as u32);
            g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
        }
        g.k.m.terminate(g.cur, Term::Ret);
        g.k.m
    }

    #[test]
    fn every_pass_leaves_what_random_programs_store() {
        let mut removed = 0;
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => {
                                (seed as u32 ^ n)
                                    .wrapping_mul(0x9E37_79B9)
                                    .rotate_left(i * 5)
                                    ^ (i << 28)
                            }
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            let written: usize = plain
                .blocks
                .iter()
                .map(|b| b.body.len() + b.phis.len())
                .sum();
            for passes in [
                DEAD,
                FOLD,
                REUSE,
                FACTS,
                LOADS,
                FOLD | FACTS,
                FOLD | REUSE | DEAD,
                ALL,
            ] {
                let mut m = random_program(seed);
                m.optimise(passes);
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
                }
                if passes == ALL {
                    let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                    removed += written - left;
                }
                m.write();
            }
        }
        // The programs are of the wasteful kind: the passes find work.
        assert!(removed > 4000, "{removed} instructions removed");
    }

    #[test]
    fn shift_mask_and_range_folds_are_exact_for_page_table_arithmetic() {
        let Kit {
            mut m,
            b,
            pure,
            writes,
            ..
        } = kit();
        let z = m.i32(0);
        let x = m.call(b, pure, vec![z, z]);
        let k52 = m.i32(52);
        let k60 = m.i32(60);
        let k16 = m.i32(16);
        let km256 = m.i32((-256i32) as u32);
        let k255 = m.i32(255);
        let k256 = m.i32(256);
        let khi_mask = m.i32(0xFFFF_0000);
        let one = m.i32(1);

        // `(x | 52) >> 16` and `(x | 60) >> 16` and `(x & -256) >> 16` all merge to `x >> 16`.
        let or52 = m.bin(b, Bin::Or, x, k52);
        let or60 = m.bin(b, Bin::Or, x, k60);
        let and256 = m.bin(b, Bin::And, x, km256);
        let s1 = m.bin(b, Bin::LShr, or52, k16);
        let s2 = m.bin(b, Bin::LShr, or60, k16);
        let s3 = m.bin(b, Bin::LShr, and256, k16);
        // `(x | 52) & 0xFFFF0000` -> `x & 0xFFFF0000`
        let m1 = m.bin(b, Bin::And, or52, khi_mask);
        // `(x & 255) <u 256` -> `true`
        let lo8 = m.bin(b, Bin::And, x, k255);
        let lt256 = m.cmp(b, pred::IULT, lo8, k256);
        let sel = m.select(b, lt256, s1, one);
        let sum = m.bin(b, Bin::Add, s2, s3);
        let sum = m.bin(b, Bin::Add, sum, m1);
        let sum = m.bin(b, Bin::Add, sum, sel);
        m.call(b, writes, vec![z, sum]);
        m.terminate(b, Term::Ret);

        let before = run(&m, &[0x1234_5678, 0xFFFF_FFFF, 0]);
        m.optimise(ALL);
        let after = run(&m, &[0x1234_5678, 0xFFFF_FFFF, 0]);
        assert_eq!(before, after);
        // Only ONE `lshr` instruction should remain (s1/s2/s3 all folded & merged).
        let lshrs = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::LShr, ..)))
            .count();
        assert_eq!(lshrs, 1, "expected all three page shifts to collapse to 1");
        // No `icmp ult` should remain (folded to constant `true`).
        let cmps = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cmp(..)))
            .count();
        assert_eq!(cmps, 0, "expected (x & 255) <u 256 to fold away");
    }

    #[test]
    fn redundant_barriers_collapse_unless_separated_by_memory_ops() {
        let mut k = kit();
        let void = k.m.void();
        let i32t = k.m.int(32);
        let bty = k.m.func_ty(void, vec![i32t, i32t]);
        k.m.ptr(bty);
        let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let op = k.m.i32(80);
        let tg = k.m.i32(1);
        let all = k.m.i32(3);
        let z = k.m.i32(0);

        // Two adjacent barriers where the second covers the first: collapse to `all`.
        k.m.call(k.b, barrier, vec![op, tg]);
        k.m.call(k.b, barrier, vec![op, all]);
        // A redundant narrower barrier right after `all`: dropped.
        k.m.call(k.b, barrier, vec![op, tg]);
        // Memory write splits synchronization regions: the barrier after stays.
        k.m.call(k.b, k.writes, vec![z, z]);
        k.m.call(k.b, barrier, vec![op, tg]);
        k.m.terminate(k.b, Term::Ret);

        k.m.optimise(ALL);
        let modes: Vec<u64> = k.m.blocks[k.b]
            .body
            .iter()
            .filter_map(|&i| k.m.barrier_mode(i).map(u64::from))
            .collect();
        assert_eq!(modes, vec![3, 1]);
    }

    #[test]
    fn narrow_guarded_selects_skips_dead_select_sharing_operand_with_live_arm() {
        let Kit {
            mut m,
            b: entry,
            reads,
            writes,
            ..
        } = kit();
        let f32t = m.float();
        let zero_i = m.i32(0);
        let one_i = m.i32(1);
        let two_i = m.i32(2);
        let add_f = m.f32(1.5f32.to_bits());
        let fallback_f = m.f32(9.0f32.to_bits());

        let cond_src = m.call(entry, reads, vec![zero_i, zero_i]);
        let new_val = m.call(entry, reads, vec![one_i, one_i]);
        let old_val = m.call(entry, reads, vec![two_i, two_i]);
        let cond = m.cmp(entry, pred::NE, cond_src, zero_i);

        let sel1_i = m.select(entry, cond, new_val, old_val);
        let v_f = m.cast(entry, Cast::Bitcast, sel1_i, f32t);
        let updated_f = m.bin(entry, Bin::Add, v_f, add_f);
        let mid_f = m.select(entry, cond, updated_f, v_f);
        let outer_f = m.select(entry, cond, mid_f, fallback_f);
        let i32t = m.int(32);
        let out_i = m.cast(entry, Cast::Bitcast, outer_f, i32t);
        m.call(entry, writes, vec![zero_i, out_i]);
        m.terminate(entry, Term::Ret);

        let before_true = run(&m, &[1, 2.0f32.to_bits(), 5.0f32.to_bits()]);
        let before_false = run(&m, &[0, 2.0f32.to_bits(), 5.0f32.to_bits()]);
        m.optimise(ALL);
        assert!(check::ssa(&m).is_ok());
        assert_eq!(before_true, run(&m, &[1, 2.0f32.to_bits(), 5.0f32.to_bits()]));
        assert_eq!(before_false, run(&m, &[0, 2.0f32.to_bits(), 5.0f32.to_bits()]));
    }

    #[test]
    fn fold_simple_diamonds_flattens_pure_branch_to_select() {
        let Kit {
            mut m,
            b: entry,
            pure,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let z = m.i32(0);
        let one = m.i32(1);
        let two = m.i32(2);
        let x = m.call(entry, pure, vec![z, z]);
        let cond = m.cmp(entry, pred::NE, x, z);

        let t = m.new_block();
        let f = m.new_block();
        let join = m.new_block();
        m.terminate(entry, Term::CondBr(cond, t, f));

        let tv = m.bin(t, Bin::Add, x, one);
        m.terminate(t, Term::Br(join));

        let fv = m.bin(f, Bin::Add, x, two);
        m.terminate(f, Term::Br(join));

        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(tv, t), (fv, f)]);
        m.call(join, writes, vec![z, p]);
        m.terminate(join, Term::Ret);

        let before = run(&m, &[0, 1, 7]);
        m.optimise(ALL);
        assert!(check::ssa(&m).is_ok());
        assert_eq!(before, run(&m, &[0, 1, 7]));
        assert!(matches!(m.blocks[entry].term, Some(Term::Br(b)) if b == join));
        assert!(m.blocks[join].phis.is_empty());
    }

    #[test]
    fn retype_float_joins_eliminates_roundtrip_bitcasts_on_select_and_phi() {
        let Kit {
            mut m,
            b: entry,
            pure,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f32t = m.float();
        let z = m.i32(0);
        let one = m.i32(1);
        let four = m.i32(4);
        let init_bits = m.i32(1.0f32.to_bits());
        let step_f = m.f32(0.5f32.to_bits());
        let _x = m.call(entry, pure, vec![z, z]);

        let head = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(head));

        let idx = m.phi(head, i32t);
        let acc_i = m.phi(head, i32t);
        let acc_f = m.cast(head, Cast::Bitcast, acc_i, f32t);
        let next_f = m.bin(head, Bin::Add, acc_f, step_f);
        let next_i = m.cast(head, Cast::Bitcast, next_f, i32t);
        let next_idx = m.bin(head, Bin::Add, idx, one);
        let more = m.cmp(head, pred::IULT, next_idx, four);
        m.set_phi(idx, vec![(z, entry), (next_idx, head)]);
        m.set_phi(acc_i, vec![(init_bits, entry), (next_i, head)]);
        m.terminate(head, Term::CondBr(more, head, exit));

        let final_f = m.cast(exit, Cast::Bitcast, acc_i, f32t);
        let scaled_f = m.bin(exit, Bin::Add, final_f, step_f);
        let out = m.cast(exit, Cast::Bitcast, scaled_f, i32t);
        m.call(exit, writes, vec![z, out]);
        m.terminate(exit, Term::Ret);

        let before = run(&m, &[0]);
        m.optimise(ALL);
        assert!(check::ssa(&m).is_ok());
        assert_eq!(before, run(&m, &[0]));
        let has_float_phi = m.blocks[head]
            .phis
            .iter()
            .any(|&p| m.insts[p as usize].ty == f32t);
        assert!(has_float_phi, "expected loop phi carrying float bits to be retyped to float");
    }

    #[test]
    fn coalesce_raw_loads_merges_contiguous_aligned_srv_reads() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let void = m.void();
        let i8_ptr = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8_ptr]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        let ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        let pure_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let write_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(load_ty);
        m.ptr(ann_ty);
        m.ptr(pure_ty);
        m.ptr(write_ty);
        let raw_load = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let pure = m.function("dx.op.binary.i32", pure_ty, Some(Attr::ReadNone), false);
        let writes = m.function("dx.op.bufferStore.i32", write_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();

        let z = m.i32(0);
        let c11 = m.i32(11);
        let props = m.aggregate(props_ty, &[c11, z]);
        let raw_h = m.undef(handle_ty);
        let op_ann = m.i32(216);
        let h = m.call(b, annotate, vec![op_ann, raw_h, props]);
        let idx = m.call(b, pure, vec![z, z]);
        let k4 = m.i32(4);
        let base = m.bin(b, Bin::Shl, idx, k4); // 16-byte aligned!
        let off4 = m.bin(b, Bin::Add, base, k4);
        let k8 = m.i32(8);
        let off8 = m.bin(b, Bin::Add, base, k8);
        let k12 = m.i32(12);
        let off12 = m.bin(b, Bin::Add, base, k12);

        let op_load = m.i32(139);
        let undef_off = m.undef(i32t);
        let mask1 = m.i8(1);
        let l0 = m.call(b, raw_load, vec![op_load, h, base, undef_off, mask1, k4]);
        let l1 = m.call(b, raw_load, vec![op_load, h, off4, undef_off, mask1, k4]);
        let l2 = m.call(b, raw_load, vec![op_load, h, off8, undef_off, mask1, k4]);
        let l3 = m.call(b, raw_load, vec![op_load, h, off12, undef_off, mask1, k4]);

        let e0 = m.extract(b, l0, 0);
        let e1 = m.extract(b, l1, 0);
        let e2 = m.extract(b, l2, 0);
        let e3 = m.extract(b, l3, 0);
        let s01 = m.bin(b, Bin::Add, e0, e1);
        let s23 = m.bin(b, Bin::Add, e2, e3);
        let sum = m.bin(b, Bin::Add, s01, s23);
        m.call(b, writes, vec![z, sum]);
        m.terminate(b, Term::Ret);

        m.optimise(ALL);
        assert!(check::ssa(&m).is_ok());
        let loads: Vec<u64> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32" => {
                    m.int_k(args[4]).map(|(_, mask)| mask)
                }
                _ => None,
            })
            .collect();
        assert_eq!(loads, vec![15], "expected 4 contiguous scalar loads to coalesce into one mask=15 load");
    }

    #[test]
    fn pow2_strength_reduction_and_bool_selects_are_exact() {
        let Kit {
            mut m,
            b,
            pure,
            writes,
            ..
        } = kit();
        let z = m.i32(0);
        let x = m.call(b, pure, vec![z, z]);
        let k8 = m.i32(8);
        let k16 = m.i32(16);
        let a = m.bin(b, Bin::Mul, x, k8);
        let d = m.bin(b, Bin::UDiv, x, k16);
        let r = m.bin(b, Bin::URem, x, k16);
        let sum = m.bin(b, Bin::Add, a, d);
        let sum = m.bin(b, Bin::Add, sum, r);
        m.call(b, writes, vec![z, sum]);
        m.terminate(b, Term::Ret);

        let before = run(&m, &[0, 1, 37, 0xFFFF_FFFF]);
        m.optimise(ALL);
        assert!(check::ssa(&m).is_ok());
        assert_eq!(before, run(&m, &[0, 1, 37, 0xFFFF_FFFF]));
        let has_div_rem_mul = m.blocks[b].body.iter().any(|&i| {
            matches!(
                m.insts[i as usize].op,
                Op::Bin(Bin::Mul | Bin::UDiv | Bin::URem, ..)
            )
        });
        assert!(!has_div_rem_mul, "expected pow2 mul/udiv/urem to strength-reduce");
    }

    #[test]
    fn narrow_raw_loads_shrinks_unused_trailing_lanes() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let void = m.void();
        let i8_ptr = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8_ptr]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        let write_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(load_ty);
        m.ptr(write_ty);
        let raw_load = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", write_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();

        let z = m.i32(0);
        let k4 = m.i32(4);
        let op = m.i32(139);
        let h = m.undef(handle_ty);
        let undef_off = m.undef(i32t);
        let mask15 = m.i8(15);
        // Load 1 only uses lane 0 -> mask shrinks 15 -> 1.
        let l1 = m.call(b, raw_load, vec![op, h, z, undef_off, mask15, k4]);
        let e0 = m.extract(b, l1, 0);
        // Load 2 uses lane 1 -> mask shrinks 15 -> 3 (keeps leading lane 0).
        let l2 = m.call(b, raw_load, vec![op, h, k4, undef_off, mask15, k4]);
        let e1 = m.extract(b, l2, 1);
        let sum = m.bin(b, Bin::Add, e0, e1);
        m.call(b, writes, vec![z, sum]);
        m.terminate(b, Term::Ret);

        m.optimise(ALL);
        assert!(check::ssa(&m).is_ok());
        let masks: Vec<u64> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32" => {
                    m.int_k(args[4]).map(|(_, mask)| mask)
                }
                _ => None,
            })
            .collect();
        assert_eq!(masks, vec![1, 3]);
    }

    #[test]
    fn place_descriptors_hoists_sibling_heap_handles_to_lca() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let i8t = m.int(8);
        let void = m.void();
        let i8_ptr = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8_ptr]);
        let heap_ty = m.func_ty(handle_ty, vec![i32t, i32t, i32t, i1t]);
        let pure_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let use_ty = m.func_ty(void, vec![handle_ty]);
        m.ptr(heap_ty);
        m.ptr(pure_ty);
        m.ptr(use_ty);
        let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let pure = m.function("dx.op.binary.i32", pure_ty, Some(Attr::ReadNone), false);
        let sink = m.function("dx.op.useHandle", use_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let entry = m.new_block();
        let then_b = m.new_block();
        let else_b = m.new_block();
        let join = m.new_block();

        let z = m.i32(0);
        let op = m.i32(218);
        let slot = m.i32(7);
        let uniform = m.bool(false);
        let x = m.call(entry, pure, vec![z, z]);
        let cond = m.cmp(entry, pred::NE, x, z);
        m.terminate(entry, Term::CondBr(cond, then_b, else_b));

        let h1 = m.call(then_b, heap_fn, vec![op, slot, z, uniform]);
        m.call(then_b, sink, vec![h1]);
        m.terminate(then_b, Term::Br(join));

        let h2 = m.call(else_b, heap_fn, vec![op, slot, z, uniform]);
        m.call(else_b, sink, vec![h2]);
        m.terminate(else_b, Term::Br(join));

        m.terminate(join, Term::Ret);

        m.optimise(ALL);
        assert!(check::ssa(&m).is_ok());
        let total_handles: usize = m
            .blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| {
                matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap")
            })
            .count();
        assert_eq!(total_handles, 1, "sibling heap handles should hoist to 1 handle in LCA");
        let in_entry = m.blocks[entry].body.iter().any(|&i| {
            matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap")
        });
        assert!(in_entry, "hoisted handle should reside in entry block");
    }

    #[test]
    fn uniform_wave_read_lane_first_and_umin_idioms_fold() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let rlf_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let write_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(gid_ty);
        m.ptr(rlf_ty);
        m.ptr(bin_ty);
        m.ptr(write_ty);
        let gid = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let rlf = m.function("dx.op.waveReadLaneFirst.i32", rlf_ty, Some(Attr::NoUnwind), false);
        let bin32 = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
        let writes = m.function("dx.op.bufferStore.i32", write_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();

        let z = m.i32(0);
        let op_gid = m.i32(94);
        let op_rlf = m.i32(118);
        let op_umin = m.i32(39);
        let mask255 = m.i32(255);
        let clamp512 = m.i32(512);

        let gx = m.call(b, gid, vec![op_gid, z]);
        let masked = m.bin(b, Bin::And, gx, mask255);
        // Redundant umin(gx & 255, 512) -> gx & 255, and redundant WaveReadLaneFirst on uniform value.
        let clamped = m.call(b, bin32, vec![op_umin, masked, clamp512]);
        let broadcast = m.call(b, rlf, vec![op_rlf, clamped]);
        m.call(b, writes, vec![z, broadcast]);
        m.terminate(b, Term::Ret);

        m.optimise(ALL);
        assert!(check::ssa(&m).is_ok());
        let has_rlf = m.blocks[b].body.iter().any(|&i| {
            matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32")
        });
        let has_umin = m.blocks[b].body.iter().any(|&i| {
            matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.binary.i32")
        });
        assert!(!has_rlf, "uniform waveReadLaneFirst should fold away");
        assert!(!has_umin, "redundant umin(x & 255, 512) should fold away");
    }

    #[test]
    fn fold_quad_derivatives_lowers_quad_diff_to_deriv_fine() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let pure_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let quad_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let write_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(pure_ty);
        m.ptr(quad_ty);
        m.ptr(write_ty);
        let pure = m.function("dx.op.binary.i32", pure_ty, Some(Attr::ReadNone), false);
        let quad = m.function("dx.op.quadReadLaneAt.i32", quad_ty, Some(Attr::NoUnwind), false);
        let writes = m.function("dx.op.bufferStore.i32", write_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();

        let z = m.i32(0);
        let one = m.i32(1);
        let op_q = m.i32(122);
        let x = m.call(b, pure, vec![z, z]);
        let q1 = m.call(b, quad, vec![op_q, x, one]);
        let q0 = m.call(b, quad, vec![op_q, x, z]);
        let f1 = m.cast(b, Cast::Bitcast, q1, f32t);
        let f0 = m.cast(b, Cast::Bitcast, q0, f32t);
        let diff = m.bin(b, Bin::Sub, f1, f0);
        let out = m.cast(b, Cast::Bitcast, diff, i32t);
        m.call(b, writes, vec![z, out]);
        m.terminate(b, Term::Ret);

        m.optimise(ALL);
        assert!(check::ssa(&m).is_ok());
        let has_deriv = m.blocks[b].body.iter().any(|&i| {
            matches!(&m.insts[i as usize].op, Op::Call(f, args)
                if m.funcs[*f as usize].name == "dx.op.unary.f32" && m.int_k(args[0]) == Some((32, 83)))
        });
        assert!(has_deriv, "expected quad lane 1 - lane 0 to fold into DerivFineX (83)");
    }
}
