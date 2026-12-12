//! Direct `bitcode::Module` → MSL 3.2 compute shader emitter (macOS Metal).
//!
//! Bypasses DXIL bitcode serialization and Apple's closed-source
//! `libmetalirconverter.dylib` by emitting clean native MSL 3.2 directly from
//! the optimized `bitcode::Module`, matching MacBox's existing `K_DISPATCH`
//! binding ABI (`buffer(0)` = view heap, `buffer(1)` = sampler heap,
//! `buffer(2)` = packed root arguments + optional static sampler table pointer).

#![allow(
    clippy::collapsible_if,
    clippy::manual_range_patterns,
    clippy::needless_range_loop,
    clippy::unnecessary_sort_by
)]

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{Bin, Cast, Const, Module, Op, Rmw, Term, Ty, TypeDef, V, pred};

static MSL_OK: AtomicU64 = AtomicU64::new(0);
static MSL_FALLBACK: AtomicU64 = AtomicU64::new(0);
static MSL_REASONS: Mutex<Option<HashMap<&'static str, u64>>> = Mutex::new(None);

pub(crate) fn note_msl_outcome(res: Result<(), &'static str>) {
    match res {
        Ok(()) => {
            MSL_OK.fetch_add(1, Ordering::Relaxed);
        }
        Err(why) => {
            MSL_FALLBACK.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut g) = MSL_REASONS.lock() {
                *g.get_or_insert_with(HashMap::new).entry(why).or_insert(0) += 1;
            }
        }
    }
}

/// Summary of direct MSL compute shader emission (`ok`, `fallback`, top reasons).
pub fn stats() -> String {
    let ok = MSL_OK.load(Ordering::Relaxed);
    let fb = MSL_FALLBACK.load(Ordering::Relaxed);
    let mut pairs: Vec<(&'static str, u64)> = MSL_REASONS
        .lock()
        .ok()
        .and_then(|g| g.as_ref().map(|m| m.iter().map(|(&k, &v)| (k, v)).collect()))
        .unwrap_or_default();
    pairs.sort_by(|a, b| b.1.cmp(&a.1));
    let mut s = format!("ok={ok} fallback={fb}");
    for (k, v) in pairs.into_iter().take(8) {
        let _ = write!(s, " {k}={v}");
    }
    s
}

/// How a `(space, register, class)` binding is located in `root_args` (`buffer(2)`).
#[derive(Clone, Copy, Debug)]
pub(crate) enum MslRootBind {
    /// Inline 32-bit root constants at `byte_off`, total `dwords` dwords.
    UserData { byte_off: u32, dwords: u32 },
    /// 64-bit GPU address stored at `byte_off` in `root_args`.
    RootPtr { byte_off: u32 },
}

/// Root-argument layout for one compute shader's `buffer(2)`.
#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
pub(crate) struct MslRootMap {
    pub threads: [u32; 3],
    pub wave_size: Option<u32>,
    /// Key: `(space, register, class)` where class is 0=SRV, 1=UAV, 2=CBV, 3=Sampler.
    pub bindings: HashMap<(u32, u32, u8), MslRootBind>,
    /// Byte offset in `root_args` of the `ulong` static-sampler table GPU address (array of 24-byte `Entry`).
    pub static_samplers_off: Option<u32>,
}

/// Tracked metadata for a `dx.types.Handle` SSA value.
#[derive(Clone, Debug)]
enum HandleOrigin {
    Root { space: u32, reg: u32, class: u8 },
    Heap { idx: V, is_sampler: bool },
}

#[derive(Clone, Debug)]
struct HandleInfo {
    origin: HandleOrigin,
    /// `props0` from `annotateHandle`: low byte is resource kind (1..=14), bit 12 = UAV, bit 15 = cmp sampler.
    props0: u32,
    /// `props1` from `annotateHandle`: struct stride (for StructuredBuffer) or comp_type (for Typed/Texture).
    props1: u32,
}

impl HandleInfo {
    fn kind(&self) -> u32 {
        self.props0 & 0xff
    }
    fn is_uav(&self) -> bool {
        (self.props0 & 0x1000) != 0
    }
    fn comp_type(&self) -> u32 {
        self.props1 & 0xff
    }
    fn stride(&self) -> u32 {
        self.props1
    }
}

/// Simplified MSL type classification for `bitcode::Ty`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MslTy {
    Void,
    Bool,
    U8,
    U16,
    U32,
    U64,
    F32,
    /// `dx.types.CBufRet.i32` or 4x i32 struct (e.g. `waveActiveBallot`).
    U32x4,
    /// `dx.types.ResRet.f32` (4 floats + status i32).
    F32x4S,
    /// `dx.types.ResRet.i32` (4 uints + status i32).
    U32x4S,
    /// `{i32, i1}` from `cmpxchg`.
    CmpXchg32,
    /// `dx.types.Handle` (compile-time tracked, never emitted as an MSL variable).
    Handle,
    /// Pointer to LDS / constant table (tracked via `Gep`, never emitted as an MSL variable).
    Ptr,
    /// Other/unsupported aggregate.
    Other,
}

impl MslTy {
    fn c_type(self) -> Option<&'static str> {
        match self {
            MslTy::Void => Some("void"),
            MslTy::Bool => Some("bool"),
            MslTy::U8 => Some("uchar"),
            MslTy::U16 => Some("ushort"),
            MslTy::U32 => Some("uint"),
            MslTy::U64 => Some("ulong"),
            MslTy::F32 => Some("float"),
            MslTy::U32x4 => Some("uint4"),
            MslTy::F32x4S => Some("float4"),
            MslTy::U32x4S => Some("uint4"),
            MslTy::CmpXchg32 => Some("MslCmpXchg"),
            MslTy::Handle | MslTy::Ptr | MslTy::Other => None,
        }
    }

    fn zero_init(self) -> &'static str {
        match self {
            MslTy::Bool => "false",
            MslTy::U8 => "uchar(0)",
            MslTy::U16 => "ushort(0)",
            MslTy::U32 => "0u",
            MslTy::U64 => "0ull",
            MslTy::F32 => "0.0f",
            MslTy::U32x4 => "uint4(0u)",
            MslTy::F32x4S => "float4(0.0f)",
            MslTy::U32x4S => "uint4(0u)",
            MslTy::CmpXchg32 => "MslCmpXchg{0u, false}",
            _ => "0u",
        }
    }
}

/// Prepends an `MSL_RC_SPEC` root-constant specialization prologue to a Direct
/// MSL compute shader emitted by [`emit_compute_msl`], constant-folding the
/// specified `(byte_off, value)` inline root-constant dwords at compile time
/// while keeping all other `root_args` reads dynamic.
pub fn specialize_msl_root_constants(msl: &str, dwords: &[(u32, u32)]) -> Option<String> {
    if dwords.is_empty() || !msl.contains("#ifndef MSL_RC_SPEC") {
        return None;
    }
    let marker = "using namespace metal;\n";
    let pos = msl.find(marker)? + marker.len();
    let mut out = String::with_capacity(msl.len() + 256 + dwords.len() * 44);
    out.push_str(&msl[..pos]);
    out.push_str("#define MSL_RC_SPEC 1\n");
    out.push_str("static inline uint msl_rc_u32(constant uchar *root_args, uint byte_off) {\n");
    out.push_str("    switch (byte_off) {\n");
    for &(off, val) in dwords {
        let _ = writeln!(out, "        case {off}u: return 0x{val:08x}u;");
    }
    out.push_str("        default: return *reinterpret_cast<constant uint*>(root_args + byte_off);\n");
    out.push_str("    }\n}\n");
    out.push_str(&msl[pos..]);
    Some(out)
}

/// Emit MSL 3.2 source for a compute `bitcode::Module`.
/// Returns `Err(reason)` if any instruction or intrinsic is not yet supported,
/// allowing the caller to fall back cleanly to DXIL + `metal-shaderconverter`.
fn msl_nobounds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("MACBOX_METAL_FAST_IR").ok().is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "nobounds" | "1" | "2" | "4" | "fast" | "max" | "aggressive"
            )
        })
    })
}

fn msl_half_alu() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        msl_nobounds()
            || std::env::var("MACBOX_MSL_HALF_ALU")
                .ok()
                .is_some_and(|v| matches!(v.trim(), "1" | "true" | "on" | "yes"))
    })
}

/// Returns `Some(f16_bits)` iff `f32::from_bits(bits)` is representable
/// bit-for-bit as an IEEE 754 binary16 `half` (normal, subnormal, ±0, ±Inf;
/// excludes NaNs so signaling/payload bits are never altered).
fn f32_exact_half(bits: u32) -> Option<u16> {
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return (frac == 0).then_some(sign | 0x7c00);
    }
    if exp == 0 {
        return (frac == 0).then_some(sign);
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return None;
    }
    if unbiased >= -14 {
        if (frac & 0x1fff) != 0 {
            return None;
        }
        let h_exp = ((unbiased + 15) as u16) << 10;
        let h_frac = (frac >> 13) as u16;
        return Some(sign | h_exp | h_frac);
    }
    if unbiased >= -24 {
        let shift = (-1 - unbiased) as u32;
        let full = (1u32 << 23) | frac;
        let mask = (1u32 << shift) - 1;
        if (full & mask) != 0 {
            return None;
        }
        return Some(sign | ((full >> shift) as u16));
    }
    None
}

fn msl_max_insts() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("MACBOX_MSL_MAX_INSTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(8000)
    })
}

/// Largest CFG, in basic blocks, that the reducible `if (_n == k)` fallback
/// will emit; bigger kernels go through DXIL instead. 0 = no limit. The
/// default was measured on one M5 Max workload; other GPU families may want
/// another value.
fn msl_max_reducible_blocks() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("MACBOX_MSL_MAX_REDUCIBLE_BLOCKS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(DEFAULT_MAX_REDUCIBLE_BLOCKS)
    })
}

const DEFAULT_MAX_REDUCIBLE_BLOCKS: usize = 16;

pub(crate) fn emit_compute_msl(m: &Module, map: &MslRootMap) -> Result<String, &'static str> {
    if m.blocks.is_empty() {
        return Err("empty_module");
    }
    let mut e = Emitter::new(m, map)?;
    e.emit()
}

struct Emitter<'a> {
    m: &'a Module,
    map: &'a MslRootMap,
    /// Reachable blocks in RPO order.
    rpo: Vec<usize>,
    /// Map from original block index to compact RPO label (0..rpo.len()).
    block_id: HashMap<usize, usize>,
    /// Which block defines each `Inst(id)`.
    inst_block: Vec<usize>,
    /// Instructions whose value must be declared at function scope (cross-block use or PHI).
    hoisted: HashSet<u32>,
    /// Tracked handles for `dx.types.Handle` instructions.
    handles: HashMap<u32, HandleInfo>,
    /// `MslTy::Handle` instructions (`Select`/`Phi`) lowered as runtime `uint` heap indices.
    handle_idx_vals: HashSet<u32>,
    /// Per-block cache of emitted `(ptr, sz, is_root)` for buffer handles so
    /// repeated loads/stores in the same block reuse one `view_heap` fetch.
    buf_ptr_cache: HashMap<u32, (String, String, bool)>,
    /// Tracked GEP pointers: `Inst(id) -> (global_idx, index_v)`.
    geps: HashMap<u32, (u32, V)>,
    /// Tracked `dx.op.allocateRayQuery` handles: `Inst(id) -> (static_flags, stateless_intersector)`.
    ray_queries: HashMap<u32, (u32, bool)>,
    /// `MslTy::F32` instructions kept in native 16-bit Metal `half` registers
    /// (halving Dynamic Caching register pressure on Apple Silicon while staying
    /// bit-exact; widened to `float(v{id})` automatically for 32-bit consumers).
    half_vals: HashSet<u32>,
    /// True if the kernel uses `raytracing::intersection_query` or `intersector`.
    need_raytracing: bool,
    /// True if at least one `RayQuery` uses stateless `raytracing::intersector`.
    need_rt_intersector: bool,
    /// Which system values are used (so we only declare needed kernel parameters).
    need_tid: bool,
    need_gid: bool,
    need_ltid: bool,
    need_flat_id: bool,
    need_lane_id: bool,
    need_simd_size: bool,
    out: String,
    tmp_id: u32,
}

impl<'a> Emitter<'a> {
    fn new(m: &'a Module, map: &'a MslRootMap) -> Result<Self, &'static str> {
        // Compute reachable blocks in RPO from block 0.
        let mut visited = vec![false; m.blocks.len()];
        let mut post = Vec::new();
        fn dfs(m: &Module, b: usize, visited: &mut [bool], post: &mut Vec<usize>) {
            if b >= m.blocks.len() || visited[b] {
                return;
            }
            visited[b] = true;
            if let Some(term) = m.blocks[b].term {
                match term {
                    Term::Br(t) => dfs(m, t, visited, post),
                    Term::CondBr(_, t, f) => {
                        dfs(m, f, visited, post);
                        dfs(m, t, visited, post);
                    }
                    Term::Ret => {}
                }
            }
            post.push(b);
        }
        dfs(m, 0, &mut visited, &mut post);
        post.reverse();
        let mut block_id = HashMap::with_capacity(post.len());
        for (i, &b) in post.iter().enumerate() {
            block_id.insert(b, i);
        }

        let mut inst_block = vec![usize::MAX; m.insts.len()];
        for &b in &post {
            for &id in &m.blocks[b].phis {
                inst_block[id as usize] = b;
            }
            for &id in &m.blocks[b].body {
                inst_block[id as usize] = b;
            }
        }

        let mut e = Self {
            m,
            map,
            rpo: post,
            block_id,
            inst_block,
            hoisted: HashSet::new(),
            handles: HashMap::new(),
            handle_idx_vals: HashSet::new(),
            buf_ptr_cache: HashMap::new(),
            geps: HashMap::new(),
            ray_queries: HashMap::new(),
            half_vals: HashSet::new(),
            need_raytracing: false,
            need_rt_intersector: false,
            need_tid: false,
            need_gid: false,
            need_ltid: false,
            need_flat_id: false,
            need_lane_id: false,
            need_simd_size: false,
            out: String::with_capacity(16 * 1024),
            tmp_id: 0,
        };
        e.analyze()?;
        Ok(e)
    }

    fn classify_ty(&self, ty: Ty) -> MslTy {
        match &self.m.types[ty.0 as usize] {
            TypeDef::Void => MslTy::Void,
            TypeDef::Int(1) => MslTy::Bool,
            TypeDef::Int(8) => MslTy::U8,
            TypeDef::Int(16) => MslTy::U16,
            TypeDef::Int(32) => MslTy::U32,
            TypeDef::Int(64) => MslTy::U64,
            TypeDef::Float => MslTy::F32,
            TypeDef::Ptr(_, _) => MslTy::Ptr,
            TypeDef::Struct(name, fields) => {
                if let Some(n) = name {
                    if n == "dx.types.Handle" {
                        return MslTy::Handle;
                    }
                    if n == "dx.types.CBufRet.i32" || n == "dx.types.four_i32" {
                        return MslTy::U32x4;
                    }
                    if n == "dx.types.ResRet.f32" {
                        return MslTy::F32x4S;
                    }
                    if n == "dx.types.ResRet.i32" {
                        return MslTy::U32x4S;
                    }
                    if n == "dx.types.Dimensions" {
                        return MslTy::U32x4;
                    }
                }
                // Anonymous or named structs by shape.
                if fields.len() == 4
                    && fields.iter().all(|&f| self.classify_ty(f) == MslTy::U32)
                {
                    return MslTy::U32x4;
                }
                if fields.len() == 2
                    && self.classify_ty(fields[0]) == MslTy::U32
                    && self.classify_ty(fields[1]) == MslTy::Bool
                {
                    return MslTy::CmpXchg32;
                }
                if fields.len() == 5
                    && self.classify_ty(fields[4]) == MslTy::U32
                {
                    if self.classify_ty(fields[0]) == MslTy::F32 {
                        return MslTy::F32x4S;
                    }
                    if self.classify_ty(fields[0]) == MslTy::U32 {
                        return MslTy::U32x4S;
                    }
                }
                MslTy::Other
            }
            _ => MslTy::Other,
        }
    }

    fn val_ty(&self, v: V) -> MslTy {
        self.classify_ty(self.m.type_of(v))
    }

    fn const_i64(&self, v: V) -> Option<i64> {
        if let V::Const(id) = v {
            if let (_, Const::Int(x)) = self.m.consts[id as usize] {
                return Some(x);
            }
        }
        None
    }

    fn const_u32(&self, v: V) -> Option<u32> {
        self.const_i64(v).map(|x| x as u32)
    }

    fn is_undef(&self, v: V) -> bool {
        matches!(v, V::Const(id) if matches!(self.m.consts[id as usize].1, Const::Undef))
    }

    /// Pre-pass: track handles, GEPs, cross-block values, and system value requirements.
    fn analyze(&mut self) -> Result<(), &'static str> {
        let rpo = self.rpo.clone();
        let mut pending_handle_phis: Vec<(usize, u32)> = Vec::new();
        let mut pending_handle_selects: Vec<(usize, u32)> = Vec::new();
        let mut pending_annotates: Vec<(u32, u32, Option<V>)> = Vec::new();
        // First pass: resolve handles and GEPs in RPO order, plus detect hoisted values.
        for &b in &rpo {
            let blk = &self.m.blocks[b];
            for &id in &blk.phis {
                let mty = self.classify_ty(self.m.insts[id as usize].ty);
                if mty == MslTy::Handle {
                    pending_handle_phis.push((b, id));
                    continue;
                }
                if mty == MslTy::Ptr {
                    return Err("phi_ptr");
                }
                if mty == MslTy::Other {
                    return Err("phi_other_ty");
                }
                self.hoisted.insert(id);
                if let Op::Phi(entries) = &self.m.insts[id as usize].op {
                    for &(v, pred_bb) in entries {
                        if self.block_id.contains_key(&pred_bb) {
                            self.note_use_in(v, pred_bb);
                        }
                    }
                }
            }
            for &id in &blk.body {
                let inst = &self.m.insts[id as usize];
                match &inst.op {
                    Op::Bin(_, a, c) | Op::Cmp(_, a, c) => {
                        self.note_use_in(*a, b);
                        self.note_use_in(*c, b);
                    }
                    Op::Cast(_, a) | Op::Extract(a, _) => {
                        self.note_use_in(*a, b);
                    }
                    Op::Select(c, t, f) => {
                        if self.classify_ty(inst.ty) == MslTy::Handle {
                            self.note_use_in(*c, b);
                            pending_handle_selects.push((b, id));
                        } else {
                            self.note_use_in(*c, b);
                            self.note_use_in(*t, b);
                            self.note_use_in(*f, b);
                        }
                    }
                    Op::Gep(_, base, idxs) => {
                        let V::Global(g) = *base else {
                            return Err("gep_non_global");
                        };
                        if idxs.len() != 2 || self.const_u32(idxs[0]) != Some(0) {
                            return Err("gep_shape");
                        }
                        let idx = idxs[1];
                        self.note_use_in(idx, b);
                        self.geps.insert(id, (g, idx));
                    }
                    Op::Load(p) => {
                        self.note_use_in(*p, b);
                    }
                    Op::Store(p, v) | Op::AtomicRmw(_, p, v) => {
                        self.note_use_in(*p, b);
                        self.note_use_in(*v, b);
                    }
                    Op::CmpXchg(p, c, n) => {
                        self.note_use_in(*p, b);
                        self.note_use_in(*c, b);
                        self.note_use_in(*n, b);
                    }
                    Op::Call(fid, args) => {
                        let fname = self.m.funcs[*fid as usize].name.as_str();
                        let opcode = args.first().and_then(|&v| self.const_u32(v)).unwrap_or(u32::MAX);
                        match opcode {
                            217 if fname == "dx.op.createHandleFromBinding" => {
                                // args: [217, bind_agg, idx, non_uniform]
                                let bind = self.parse_res_bind(args.get(1).copied())?;
                                let reg = args.get(2).and_then(|&v| self.const_u32(v)).unwrap_or(bind.0);
                                self.handles.insert(
                                    id,
                                    HandleInfo {
                                        origin: HandleOrigin::Root { space: bind.2, reg, class: bind.3 },
                                        props0: 0,
                                        props1: 0,
                                    },
                                );
                            }
                            218 if fname == "dx.op.createHandleFromHeap" => {
                                // args: [218, idx, is_sampler, non_uniform]
                                let idx = *args.get(1).ok_or("heap_handle_args")?;
                                let is_sampler = args.get(2).and_then(|&v| self.const_i64(v)).unwrap_or(0) != 0;
                                self.note_use_in(idx, b);
                                // Heap handle index may be used in later blocks where the handle is dereferenced.
                                if let V::Inst(iid) = idx {
                                    self.hoisted.insert(iid);
                                }
                                self.handles.insert(
                                    id,
                                    HandleInfo {
                                        origin: HandleOrigin::Heap { idx, is_sampler },
                                        props0: 0,
                                        props1: 0,
                                    },
                                );
                            }
                            216 if fname == "dx.op.annotateHandle" => {
                                // args: [216, handle, props_agg]
                                let V::Inst(hid) = *args.get(1).ok_or("annotate_args")? else {
                                    return Err("annotate_non_inst");
                                };
                                if let Some(mut info) = self.handles.get(&hid).cloned() {
                                    let (p0, p1) = self.parse_res_props(args.get(2).copied())?;
                                    info.props0 = p0;
                                    info.props1 = p1;
                                    self.handles.insert(id, info);
                                } else {
                                    pending_annotates.push((id, hid, args.get(2).copied()));
                                }
                            }
                            93 => self.need_tid = true,
                            94 => self.need_gid = true,
                            95 => self.need_ltid = true,
                            96 => self.need_flat_id = true,
                            111 => self.need_lane_id = true,
                            112 => self.need_simd_size = true,
                            178 if fname == "dx.op.allocateRayQuery" => {
                                let raw_flags = args
                                    .get(1)
                                    .and_then(|&v| self.const_u32(v))
                                    .ok_or("rq_flags_non_const")?;
                                self.ray_queries.insert(id, (raw_flags, false));
                                self.need_raytracing = true;
                            }
                            _ => {
                                for &a in args.iter().skip(1) {
                                    self.note_use_in(a, b);
                                }
                            }
                        }
                    }
                    Op::Phi(_) => {}
                }
            }
            if let Some(Term::CondBr(cond, _, _)) = blk.term {
                self.note_use_in(cond, b);
            }
        }
        // Resolve bindless heap-handle Selects, Phis, and any dependent annotateHandles.
        if !pending_handle_phis.is_empty() || !pending_handle_selects.is_empty() || !pending_annotates.is_empty() {
            for _ in 0..8 {
                let mut changed = false;
                let mut i = 0;
                while i < pending_handle_selects.len() {
                    let (b, id) = pending_handle_selects[i];
                    let Op::Select(_, t, f) = self.m.insts[id as usize].op else {
                        return Err("select_handle");
                    };
                    let (V::Inst(tid), V::Inst(fid)) = (t, f) else {
                        return Err("select_handle");
                    };
                    if let (Some(ht), Some(hf)) = (self.handles.get(&tid).cloned(), self.handles.get(&fid).cloned()) {
                        let (HandleOrigin::Heap { idx: it, is_sampler: st }, HandleOrigin::Heap { idx: if_, is_sampler: sf }) =
                            (ht.origin, hf.origin)
                        else {
                            return Err("select_handle");
                        };
                        if st != sf || ht.props0 != hf.props0 || ht.props1 != hf.props1 {
                            return Err("select_handle");
                        }
                        self.note_use_in(it, b);
                        self.note_use_in(if_, b);
                        self.hoisted.insert(id);
                        self.handle_idx_vals.insert(id);
                        self.handles.insert(
                            id,
                            HandleInfo {
                                origin: HandleOrigin::Heap { idx: V::Inst(id), is_sampler: st },
                                props0: ht.props0,
                                props1: ht.props1,
                            },
                        );
                        pending_handle_selects.swap_remove(i);
                        changed = true;
                    } else {
                        i += 1;
                    }
                }
                let mut i = 0;
                while i < pending_handle_phis.len() {
                    let (_, id) = pending_handle_phis[i];
                    let Op::Phi(ref entries) = self.m.insts[id as usize].op else {
                        return Err("phi_handle");
                    };
                    let entries = entries.clone();
                    let mut common: Option<(bool, u32, u32)> = None;
                    let mut all_ready = true;
                    let mut incoming_idxs: Vec<(V, usize)> = Vec::new();
                    for &(v, pred_bb) in &entries {
                        if !self.block_id.contains_key(&pred_bb) || v == V::Inst(id) {
                            continue;
                        }
                        let V::Inst(oid) = v else {
                            return Err("phi_handle");
                        };
                        let Some(info) = self.handles.get(&oid) else {
                            all_ready = false;
                            break;
                        };
                        let HandleOrigin::Heap { idx, is_sampler } = info.origin else {
                            return Err("phi_handle");
                        };
                        let sig = (is_sampler, info.props0, info.props1);
                        if let Some(prev) = common {
                            if prev != sig {
                                return Err("phi_handle");
                            }
                        } else {
                            common = Some(sig);
                        }
                        incoming_idxs.push((idx, pred_bb));
                    }
                    if all_ready && let Some((is_sampler, props0, props1)) = common {
                        for (idx, pred_bb) in incoming_idxs {
                            self.note_use_in(idx, pred_bb);
                            if let V::Inst(iid) = idx {
                                self.hoisted.insert(iid);
                            }
                        }
                        self.hoisted.insert(id);
                        self.handle_idx_vals.insert(id);
                        self.handles.insert(
                            id,
                            HandleInfo {
                                origin: HandleOrigin::Heap { idx: V::Inst(id), is_sampler },
                                props0,
                                props1,
                            },
                        );
                        pending_handle_phis.swap_remove(i);
                        changed = true;
                    } else {
                        i += 1;
                    }
                }
                let mut i = 0;
                while i < pending_annotates.len() {
                    let (id, hid, props_v) = pending_annotates[i];
                    if let Some(mut info) = self.handles.get(&hid).cloned() {
                        let (p0, p1) = self.parse_res_props(props_v)?;
                        info.props0 = p0;
                        info.props1 = p1;
                        self.handles.insert(id, info);
                        pending_annotates.swap_remove(i);
                        changed = true;
                    } else {
                        i += 1;
                    }
                }
                if !changed {
                    break;
                }
            }
            if !pending_handle_phis.is_empty() {
                return Err("phi_handle");
            }
            if !pending_handle_selects.is_empty() {
                return Err("select_handle");
            }
            if !pending_annotates.is_empty() {
                return Err("annotate_unknown_handle");
            }
        }
        // Any GEP whose index is used across blocks must hoist that index.
        let geps: Vec<(u32, V)> = self.geps.values().copied().collect();
        for (_, idx) in geps {
            if let V::Inst(iid) = idx {
                self.hoisted.insert(iid);
            }
        }
        // Promote opaque single-shot RayQuery handles to stateless `raytracing::intersector`
        // (avoids persistent `intersection_query` traversal state in M4 Dynamic Caching registers).
        if !self.ray_queries.is_empty() {
            struct RqScan {
                all_opaque: bool,
                has_candidate_or_abort: bool,
                has_proceed: bool,
                traces: u32,
                read_before_proceed: bool,
            }
            let mut scans: HashMap<u32, RqScan> = self
                .ray_queries
                .keys()
                .map(|&id| {
                    (
                        id,
                        RqScan {
                            all_opaque: true,
                            has_candidate_or_abort: false,
                            has_proceed: false,
                            traces: 0,
                            read_before_proceed: false,
                        },
                    )
                })
                .collect();
            for &b in &self.rpo {
                let mut traced_not_proceeded: HashSet<u32> = HashSet::new();
                for &id in &self.m.blocks[b].body {
                    let Op::Call(_, ref args) = self.m.insts[id as usize].op else {
                        continue;
                    };
                    let Some(opcode) = args.first().and_then(|&v| self.const_u32(v)) else {
                        continue;
                    };
                    let Some(V::Inst(rq_id)) = args.get(1).copied() else {
                        continue;
                    };
                    let Some(scan) = scans.get_mut(&rq_id) else {
                        continue;
                    };
                    let static_flags = self.ray_queries[&rq_id].0;
                    match opcode {
                        179 => {
                            scan.traces += 1;
                            traced_not_proceeded.insert(rq_id);
                            let eff_opaque = match args.get(3).and_then(|&v| self.const_u32(v)) {
                                Some(dyn_f) => {
                                    let f = static_flags | dyn_f;
                                    (f & 0x1) != 0 && (f & 0x2) == 0
                                }
                                None => (static_flags & 0x1) != 0 && (static_flags & 0x2) == 0,
                            };
                            if !eff_opaque {
                                scan.all_opaque = false;
                            }
                        }
                        180 => {
                            scan.has_proceed = true;
                            traced_not_proceeded.remove(&rq_id);
                        }
                        181 | 182 | 185 | 191 | 193 | 199 | 201..=204 | 214 => {
                            scan.has_candidate_or_abort = true;
                        }
                        184 | 192 | 194 | 200 | 207..=210 | 215 => {
                            if traced_not_proceeded.contains(&rq_id) {
                                scan.read_before_proceed = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            for (rq_id, scan) in scans {
                let stateless = scan.all_opaque
                    && !scan.has_candidate_or_abort
                    && scan.has_proceed
                    && scan.traces > 0
                    && !scan.read_before_proceed;
                if stateless {
                    if let Some(entry) = self.ray_queries.get_mut(&rq_id) {
                        entry.1 = true;
                    }
                    self.need_rt_intersector = true;
                }
            }
        }
        // Narrow f16-sourced SSA chains to native 16-bit Metal `half` registers.
        // Default mode only narrows bit-exact ops (`legacyF16ToF32`, `fabs`,
        // `saturate`, `fmin`, `fmax`, `select`, `phi`); `msl_half_alu()` also
        // narrows `add`/`sub`/`mul`/`fmad` chains whose consumers are f16-only.
        self.analyze_half_vals();
        Ok(())
    }

    fn is_half_v_with(&self, v: V, set: &HashSet<u32>) -> bool {
        match v {
            V::Inst(id) => set.contains(&id),
            V::Const(cid) => match self.m.consts[cid as usize].1 {
                Const::Float(bits) => f32_exact_half(bits).is_some(),
                Const::Undef => true,
                _ => false,
            },
            _ => false,
        }
    }

    fn is_half_val(&self, v: V) -> bool {
        self.is_half_v_with(v, &self.half_vals)
    }

    fn analyze_half_vals(&mut self) {
        let mut set: HashSet<u32> = HashSet::new();
        for &b in &self.rpo {
            for &id in &self.m.blocks[b].body {
                let inst = &self.m.insts[id as usize];
                if self.classify_ty(inst.ty) != MslTy::F32 {
                    continue;
                }
                if let Op::Call(_, ref args) = inst.op
                    && args.first().and_then(|&v| self.const_u32(v)) == Some(131)
                {
                    set.insert(id);
                }
            }
        }
        if set.is_empty() {
            return;
        }
        let allow_alu = msl_half_alu();
        let mut non_half_consumers: HashSet<u32> = HashSet::new();
        if allow_alu {
            for &b in &self.rpo {
                let blk = &self.m.blocks[b];
                for &id in &blk.body {
                    let inst = &self.m.insts[id as usize];
                    let half_ok_user = match &inst.op {
                        Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, _, _) => self.classify_ty(inst.ty) == MslTy::F32,
                        Op::Select(_, _, _) => self.classify_ty(inst.ty) == MslTy::F32,
                        Op::Call(_, args) => matches!(
                            args.first().and_then(|&v| self.const_u32(v)),
                            Some(6 | 7 | 35 | 36 | 46 | 47 | 130)
                        ),
                        _ => false,
                    };
                    if !half_ok_user {
                        let mark = |v: V, bad: &mut HashSet<u32>| {
                            if let V::Inst(uid) = v {
                                bad.insert(uid);
                            }
                        };
                        match &inst.op {
                            Op::Bin(_, a, c) | Op::Cmp(_, a, c) | Op::Store(a, c) | Op::AtomicRmw(_, a, c) => {
                                mark(*a, &mut non_half_consumers);
                                mark(*c, &mut non_half_consumers);
                            }
                            Op::Cast(_, a) | Op::Extract(a, _) | Op::Load(a) => mark(*a, &mut non_half_consumers),
                            Op::Select(c, t, f) | Op::CmpXchg(c, t, f) => {
                                mark(*c, &mut non_half_consumers);
                                mark(*t, &mut non_half_consumers);
                                mark(*f, &mut non_half_consumers);
                            }
                            Op::Gep(_, base, idxs) => {
                                mark(*base, &mut non_half_consumers);
                                for &x in idxs {
                                    mark(x, &mut non_half_consumers);
                                }
                            }
                            Op::Call(_, args) => {
                                for &a in args.iter().skip(1) {
                                    mark(a, &mut non_half_consumers);
                                }
                            }
                            Op::Phi(_) => {}
                        }
                    }
                }
            }
        }
        for _ in 0..8 {
            let mut changed = false;
            for &b in &self.rpo {
                let blk = &self.m.blocks[b];
                for &id in &blk.phis {
                    if set.contains(&id) || self.classify_ty(self.m.insts[id as usize].ty) != MslTy::F32 {
                        continue;
                    }
                    if let Op::Phi(ref entries) = self.m.insts[id as usize].op
                        && !entries.is_empty()
                        && entries.iter().all(|&(v, _)| v == V::Inst(id) || self.is_half_v_with(v, &set))
                        && entries.iter().any(|&(v, _)| matches!(v, V::Inst(oid) if oid != id && set.contains(&oid)))
                    {
                        set.insert(id);
                        changed = true;
                    }
                }
                for &id in &blk.body {
                    if set.contains(&id) {
                        continue;
                    }
                    let inst = &self.m.insts[id as usize];
                    if self.classify_ty(inst.ty) != MslTy::F32 {
                        continue;
                    }
                    let promote = match &inst.op {
                        Op::Select(_, t, f) => self.is_half_v_with(*t, &set) && self.is_half_v_with(*f, &set),
                        Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, c) if allow_alu && !non_half_consumers.contains(&id) => {
                            self.is_half_v_with(*a, &set) && self.is_half_v_with(*c, &set)
                        }
                        Op::Call(_, args) => match args.first().and_then(|&v| self.const_u32(v)) {
                            Some(6 | 7) => args.get(1).is_some_and(|&a| self.is_half_v_with(a, &set)),
                            Some(35 | 36) => {
                                args.get(1).is_some_and(|&a| self.is_half_v_with(a, &set))
                                    && args.get(2).is_some_and(|&c| self.is_half_v_with(c, &set))
                            }
                            Some(46 | 47) if allow_alu && !non_half_consumers.contains(&id) => {
                                args.get(1).is_some_and(|&a| self.is_half_v_with(a, &set))
                                    && args.get(2).is_some_and(|&c| self.is_half_v_with(c, &set))
                                    && args.get(3).is_some_and(|&d| self.is_half_v_with(d, &set))
                            }
                            _ => false,
                        },
                        _ => false,
                    };
                    if promote {
                        set.insert(id);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        self.half_vals = set;
    }

    fn note_use_in(&mut self, v: V, use_block: usize) {
        if let V::Inst(id) = v {
            let def_block = self.inst_block[id as usize];
            if def_block != use_block {
                let mty = self.classify_ty(self.m.insts[id as usize].ty);
                if mty.c_type().is_some() {
                    self.hoisted.insert(id);
                }
            }
        }
    }

    fn parse_res_bind(&self, v: Option<V>) -> Result<(u32, u32, u32, u8), &'static str> {
        let Some(V::Const(cid)) = v else {
            return Err("bind_non_const");
        };
        let (_, Const::Aggregate(fields)) = &self.m.consts[cid as usize] else {
            return Err("bind_non_agg");
        };
        if fields.len() != 4 {
            return Err("bind_len");
        }
        let get = |i: usize| -> Result<i64, &'static str> {
            match self.m.consts[fields[i] as usize].1 {
                Const::Int(x) => Ok(x),
                _ => Err("bind_field"),
            }
        };
        Ok((get(0)? as u32, get(1)? as u32, get(2)? as u32, get(3)? as u8))
    }

    fn parse_res_props(&self, v: Option<V>) -> Result<(u32, u32), &'static str> {
        let Some(V::Const(cid)) = v else {
            return Err("props_non_const");
        };
        let (_, Const::Aggregate(fields)) = &self.m.consts[cid as usize] else {
            return Err("props_non_agg");
        };
        if fields.len() != 2 {
            return Err("props_len");
        }
        let get = |i: usize| -> Result<u32, &'static str> {
            match self.m.consts[fields[i] as usize].1 {
                Const::Int(x) => Ok(x as u32),
                _ => Err("props_field"),
            }
        };
        Ok((get(0)?, get(1)?))
    }

    fn emit(&mut self) -> Result<String, &'static str> {
        // Oversized kernels compile slowly through Apple's newLibraryWithSource:
        // Clang frontend and can crash MTLCompilerService (XPC_ERROR_CONNECTION_INTERRUPTED).
        // Count only live instructions in reachable blocks (Module::insts is an
        // append-only arena that retains dead/rewritten instructions from opt.rs).
        let max_insts = msl_max_insts();
        if max_insts > 0 {
            let live_insts: usize = self.rpo.iter().map(|&b| self.m.blocks[b].body.len()).sum();
            if live_insts > max_insts {
                return Err("msl_too_large");
            }
        }
        self.emit_header()?;
        self.emit_const_globals()?;
        self.emit_kernel_sig();
        self.emit_lds_globals()?;
        self.emit_ray_query_decls();
        self.emit_hoisted_decls()?;

        if self.rpo.len() == 1 && matches!(self.m.blocks[self.rpo[0]].term, Some(Term::Ret) | None) {
            let b = self.rpo[0];
            self.emit_block_body(b, " ")?;
        } else {
            let cfg = CfgInfo::build(self.m, &self.rpo, &self.block_id)?;
            let body_start = self.out.len();
            let saved_tmp = self.tmp_id;
            let structured_ok = if cfg.ipdom.is_some() && self.rpo.len() > 1 {
                let mut emitted = vec![false; self.rpo.len()];
                match self.emit_region(0, None, None, &cfg, &mut emitted, " ") {
                    Ok(()) => !emitted.iter().any(|&x| !x),
                    Err("unstructured_cfg" | "cfg_guard") => false,
                    Err(e) => return Err(e),
                }
            } else {
                false
            };
            if !structured_ok {
                // Large topological `if (_n == k)` chains defeat Clang jump-threading
                // and inflate register pressure on Apple GPUs; let DXIL + the IR
                // converter handle them with native CFG branches instead.
                let max_blocks = msl_max_reducible_blocks();
                if max_blocks > 0 && self.rpo.len() > max_blocks {
                    return Err("reducible_cfg_too_large");
                }
                self.out.truncate(body_start);
                self.tmp_id = saved_tmp;
                let all_nodes: HashSet<usize> = (0..self.rpo.len()).collect();
                self.emit_reducible_region(0, None, None, &all_nodes, &cfg, " ")?;
            }
        }
        self.out.push_str("}\n");
        let max_bytes = (msl_max_insts().max(2500) * 44).max(320 * 1024);
        if self.out.len() > max_bytes {
            return Err("msl_too_large");
        }
        Ok(std::mem::take(&mut self.out))
    }

    /// Structured loop-tree + topological DAG emitter for any reducible CFG.
    /// Collapses every natural loop into a native `while (true)` and emits each
    /// loop body / top-level region as a strictly-forward topological `if (_n == k)`
    /// chain (zero block duplication, zero state-machine loops, native SIMT
    /// reconvergence for barriers, wave ops, and spinlocks).
    fn emit_reducible_region(
        &mut self,
        entry: usize,
        cur_loop: Option<usize>,
        cur_ex_var: Option<u32>,
        region_set: &HashSet<usize>,
        cfg: &CfgInfo,
        ind: &str,
    ) -> Result<(), &'static str> {
        // 1. Identify immediate child loops strictly inside `region_set`.
        let mut child_loops: Vec<usize> = cfg
            .loop_bodies
            .keys()
            .copied()
            .filter(|&h| Some(h) != cur_loop && region_set.contains(&h))
            .collect();
        child_loops.sort_unstable();
        let immediate_loops: HashSet<usize> = child_loops
            .iter()
            .copied()
            .filter(|&h| {
                !child_loops.iter().any(|&other| {
                    other != h
                        && cfg.loop_bodies[&other].contains(&h)
                        && cfg.loop_bodies[&other].len() > cfg.loop_bodies[&h].len()
                })
            })
            .collect();

        // 2. Map every block in `region_set` to its top-level item (either its
        //    enclosing immediate child loop header or itself).
        let mut owner: HashMap<usize, usize> = HashMap::with_capacity(region_set.len());
        let mut items: Vec<usize> = Vec::new();
        for &h in &immediate_loops {
            items.push(h);
            for &v in &cfg.loop_bodies[&h] {
                if region_set.contains(&v) {
                    owner.insert(v, h);
                }
            }
        }
        for &v in region_set {
            if let std::collections::hash_map::Entry::Vacant(e) = owner.entry(v) {
                e.insert(v);
                items.push(v);
            }
        }
        items.sort_unstable();

        // 3. Build collapsed item DAG and topological-sort via Kahn's algorithm.
        let mut dag_succs: HashMap<usize, Vec<usize>> = items.iter().map(|&it| (it, Vec::new())).collect();
        let mut indeg: HashMap<usize, usize> = items.iter().map(|&it| (it, 0usize)).collect();
        for &u in region_set {
            let src_it = owner[&u];
            for &v in &cfg.succs[u] {
                if Some(v) == cur_loop || !region_set.contains(&v) {
                    continue;
                }
                let dst_it = owner[&v];
                if dst_it != src_it {
                    let list = dag_succs.get_mut(&src_it).unwrap();
                    if !list.contains(&dst_it) {
                        list.push(dst_it);
                        *indeg.get_mut(&dst_it).unwrap() += 1;
                    }
                }
            }
        }
        let mut ready: std::collections::BTreeSet<usize> =
            indeg.iter().filter(|&(_, &d)| d == 0).map(|(&it, _)| it).collect();
        let mut topo: Vec<usize> = Vec::with_capacity(items.len());
        while let Some(it) = ready.pop_first() {
            topo.push(it);
            for &nxt in &dag_succs[&it] {
                let d = indeg.get_mut(&nxt).unwrap();
                *d -= 1;
                if *d == 0 {
                    ready.insert(nxt);
                }
            }
        }
        if topo.len() != items.len() {
            return Err("irreducible_cfg");
        }

        // 4. Emit topological DAG; only allocate `_n{t}` when >1 item exists.
        let n_var = if topo.len() > 1 {
            let t = self.next_tmp();
            let entry_it = owner[&entry];
            let _ = writeln!(self.out, "{ind}uint _n{t} = {entry_it}u;");
            Some(t)
        } else {
            None
        };
        let inner_ind = if n_var.is_some() { format!("{ind} ") } else { ind.to_owned() };

        for it in topo {
            if let Some(nv) = n_var {
                let _ = writeln!(self.out, "{ind}if (_n{nv} == {it}u) {{");
            }
            if immediate_loops.contains(&it) {
                let exits = &cfg.loop_exits[&it];
                let child_ex = if exits.len() > 1 {
                    let t = self.next_tmp();
                    let _ = writeln!(self.out, "{inner_ind}uint _ex{t} = 0xffffffffu;");
                    Some(t)
                } else {
                    None
                };
                let _ = writeln!(self.out, "{inner_ind}while (true) {{");
                let loop_ind = format!("{inner_ind}    ");
                self.emit_reducible_region(it, Some(it), child_ex, &cfg.loop_bodies[&it], cfg, &loop_ind)?;
                let _ = writeln!(self.out, "{loop_ind}break;");
                let _ = writeln!(self.out, "{inner_ind}}}");
                if exits.len() == 1 {
                    let ex = exits[0];
                    self.emit_reducible_target(ex, cur_loop, cur_ex_var, n_var, region_set, &inner_ind);
                } else if exits.len() > 1 {
                    let ev = child_ex.unwrap();
                    if let Some(h) = cur_loop {
                        if exits.contains(&h) {
                            let _ = writeln!(self.out, "{inner_ind}if (_ex{ev} == {h}u) {{ continue; }}");
                        }
                    }
                    let outer_exits: Vec<usize> = exits
                        .iter()
                        .copied()
                        .filter(|&ex| Some(ex) != cur_loop && !region_set.contains(&ex))
                        .collect();
                    if !outer_exits.is_empty() {
                        let cond = outer_exits
                            .iter()
                            .map(|&ex| format!("_ex{ev} == {ex}u"))
                            .collect::<Vec<_>>()
                            .join(" || ");
                        let _ = writeln!(self.out, "{inner_ind}if ({cond}) {{");
                        if let Some(pv) = cur_ex_var {
                            let _ = writeln!(self.out, "{inner_ind}    _ex{pv} = _ex{ev};");
                        }
                        let _ = writeln!(self.out, "{inner_ind}    break;");
                        let _ = writeln!(self.out, "{inner_ind}}}");
                    }
                    if let Some(nv) = n_var {
                        if exits.iter().any(|&ex| Some(ex) != cur_loop && region_set.contains(&ex)) {
                            let _ = writeln!(self.out, "{inner_ind}_n{nv} = _ex{ev};");
                        }
                    }
                }
            } else {
                let orig_b = self.rpo[it];
                self.emit_block_body(orig_b, &inner_ind)?;
                match self.m.blocks[orig_b].term {
                    Some(Term::Ret) | None => {
                        let _ = writeln!(self.out, "{inner_ind}return;");
                    }
                    Some(Term::Br(dst_orig)) => {
                        self.emit_phi_copies(orig_b, dst_orig, &inner_ind)?;
                        let dst = self.block_id[&dst_orig];
                        self.emit_reducible_target(dst, cur_loop, cur_ex_var, n_var, region_set, &inner_ind);
                    }
                    Some(Term::CondBr(cond, t_orig, f_orig)) => {
                        let ec = self.val_expr(cond)?;
                        let t = self.block_id[&t_orig];
                        let f = self.block_id[&f_orig];
                        let b_ind = format!("{inner_ind}    ");
                        let _ = writeln!(self.out, "{inner_ind}if ({ec}) {{");
                        self.emit_phi_copies(orig_b, t_orig, &b_ind)?;
                        self.emit_reducible_target(t, cur_loop, cur_ex_var, n_var, region_set, &b_ind);
                        let _ = writeln!(self.out, "{inner_ind}}} else {{");
                        self.emit_phi_copies(orig_b, f_orig, &b_ind)?;
                        self.emit_reducible_target(f, cur_loop, cur_ex_var, n_var, region_set, &b_ind);
                        let _ = writeln!(self.out, "{inner_ind}}}");
                    }
                }
            }
            if n_var.is_some() {
                let _ = writeln!(self.out, "{ind}}}");
            }
        }
        Ok(())
    }

    fn emit_reducible_target(
        &mut self,
        dst: usize,
        cur_loop: Option<usize>,
        cur_ex_var: Option<u32>,
        n_var: Option<u32>,
        region_set: &HashSet<usize>,
        ind: &str,
    ) {
        if Some(dst) == cur_loop {
            let _ = writeln!(self.out, "{ind}continue;");
        } else if region_set.contains(&dst) {
            if let Some(nv) = n_var {
                let _ = writeln!(self.out, "{ind}_n{nv} = {dst}u;");
            }
        } else {
            if let Some(ev) = cur_ex_var {
                let _ = writeln!(self.out, "{ind}_ex{ev} = {dst}u;");
            }
            let _ = writeln!(self.out, "{ind}break;");
        }
    }

    fn emit_region(
        &mut self,
        mut cur: usize,
        stop: Option<usize>,
        loop_ctx: Option<(usize, usize, Option<u32>)>,
        cfg: &CfgInfo,
        emitted: &mut [bool],
        ind: &str,
    ) -> Result<(), &'static str> {
        let mut guard = 0usize;
        while Some(cur) != stop {
            guard += 1;
            if guard > self.rpo.len() * 2 + 4 {
                return Err("cfg_guard");
            }
            // If `cur` is a loop header we haven't entered yet, emit `while (true) { ... }`.
            if cfg.loop_bodies.contains_key(&cur) && loop_ctx.map(|(h, _, _)| h) != Some(cur) {
                let exits = cfg.loop_exits.get(&cur).cloned().unwrap_or_default();
                let inner_ex_var = if exits.len() > 1 {
                    let t = self.next_tmp();
                    let _ = writeln!(self.out, "{ind}uint _ex{t} = 0u;");
                    Some(t)
                } else {
                    None
                };
                let single_exit = if exits.len() == 1 { Some(exits[0]) } else { None };
                let _ = writeln!(self.out, "{ind}while (true) {{");
                self.emit_region(cur, single_exit, Some((cur, cur, inner_ex_var)), cfg, emitted, &format!("{ind} "))?;
                let _ = writeln!(self.out, "{ind}}}");
                if exits.is_empty() {
                    break;
                } else if exits.len() == 1 {
                    let ex = exits[0];
                    if Some(ex) == stop {
                        break;
                    }
                    if self.emit_loop_jump(ex, loop_ctx, cfg, ind) {
                        break;
                    }
                    cur = ex;
                    continue;
                } else {
                    let ex_var = inner_ex_var.unwrap();
                    let ipdom = cfg.ipdom.as_ref().and_then(|v| v[cur]);
                    let after_merge = match ipdom {
                        Some(m) if Some(m) != stop => Some(m),
                        _ => stop,
                    };
                    let inner_ind = format!("{ind} ");
                    for (k, &ex) in exits.iter().enumerate() {
                        if k == 0 {
                            let _ = writeln!(self.out, "{ind}if (_ex{ex_var} == 0u) {{");
                        } else if k + 1 == exits.len() {
                            let _ = writeln!(self.out, "{ind}}} else {{");
                        } else {
                            let _ = writeln!(self.out, "{ind}}} else if (_ex{ex_var} == {k}u) {{");
                        }
                        // An exit that leaves or continues the enclosing loop
                        // jumps first, as in `emit_edge`: it may also be `stop`
                        // (that loop's exit), and falling through to the end of
                        // the loop body would run the loop again.
                        if self.emit_loop_jump(ex, loop_ctx, cfg, &inner_ind) {
                            // Continues or breaks outer loop.
                        } else if Some(ex) == after_merge || Some(ex) == stop {
                            // Falls through to merge after the exit dispatch.
                        } else {
                            self.emit_region(ex, after_merge, loop_ctx, cfg, emitted, &inner_ind)?;
                        }
                    }
                    let _ = writeln!(self.out, "{ind}}}");
                    match after_merge {
                        Some(m) if Some(m) != stop && !self.is_loop_target(m, loop_ctx, cfg) => {
                            cur = m;
                            continue;
                        }
                        _ => break,
                    }
                }
            }
            if emitted[cur] {
                return Err("unstructured_cfg");
            }
            emitted[cur] = true;
            let orig_b = self.rpo[cur];
            self.emit_block_body(orig_b, ind)?;
            match self.m.blocks[orig_b].term {
                Some(Term::Ret) | None => {
                    let _ = writeln!(self.out, "{ind}return;");
                    break;
                }
                Some(Term::Br(dst_orig)) => {
                    let dst = self.block_id[&dst_orig];
                    self.emit_phi_copies(orig_b, dst_orig, ind)?;
                    if self.emit_loop_jump(dst, loop_ctx, cfg, ind) {
                        break;
                    }
                    if Some(dst) == stop {
                        break;
                    }
                    cur = dst;
                }
                Some(Term::CondBr(cond, t_orig, f_orig)) => {
                    let ec = self.val_expr(cond)?;
                    let t = self.block_id[&t_orig];
                    let f = self.block_id[&f_orig];
                    let in_loop_body = |m: usize| -> bool {
                        match loop_ctx {
                            Some((h, _, _)) => cfg.loop_bodies.get(&h).is_some_and(|b| b.contains(&m)),
                            None => true,
                        }
                    };
                    let ipdom = cfg.ipdom.as_ref().and_then(|v| v[cur]);
                    let merge = match ipdom {
                        Some(m) if Some(m) != stop && (in_loop_body(m) || self.is_loop_target(m, loop_ctx, cfg)) => {
                            Some(m)
                        }
                        _ => stop,
                    };
                    let inner_ind = format!("{ind} ");
                    let _ = writeln!(self.out, "{ind}if ({ec}) {{");
                    self.emit_edge(cur, orig_b, t, t_orig, merge, loop_ctx, cfg, emitted, &inner_ind)?;
                    let need_else = f != merge.unwrap_or(usize::MAX)
                        || self.has_phi_copies(orig_b, f_orig)
                        || self.is_loop_target(f, loop_ctx, cfg);
                    if need_else {
                        let _ = writeln!(self.out, "{ind}}} else {{");
                        self.emit_edge(cur, orig_b, f, f_orig, merge, loop_ctx, cfg, emitted, &inner_ind)?;
                    }
                    let _ = writeln!(self.out, "{ind}}}");
                    match merge {
                        Some(m)
                            if Some(m) != stop
                                && in_loop_body(m)
                                && !self.is_loop_target(m, loop_ctx, cfg) =>
                        {
                            cur = m;
                        }
                        _ => break,
                    }
                }
            }
        }
        Ok(())
    }

    fn is_loop_target(&self, dst: usize, loop_ctx: Option<(usize, usize, Option<u32>)>, cfg: &CfgInfo) -> bool {
        let Some((h, _, _)) = loop_ctx else {
            return false;
        };
        if dst == h {
            return true;
        }
        cfg.loop_exits.get(&h).is_some_and(|exits| exits.contains(&dst))
    }

    fn emit_loop_jump(
        &mut self,
        dst: usize,
        loop_ctx: Option<(usize, usize, Option<u32>)>,
        cfg: &CfgInfo,
        ind: &str,
    ) -> bool {
        let Some((h, _, ex_var)) = loop_ctx else {
            return false;
        };
        if dst == h {
            let _ = writeln!(self.out, "{ind}continue;");
            return true;
        }
        if let Some(exits) = cfg.loop_exits.get(&h) {
            if let Some(k) = exits.iter().position(|&x| x == dst) {
                if let Some(ev) = ex_var {
                    if k > 0 {
                        let _ = writeln!(self.out, "{ind}_ex{ev} = {k}u;");
                    }
                }
                let _ = writeln!(self.out, "{ind}break;");
                return true;
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_edge(
        &mut self,
        _src: usize,
        src_orig: usize,
        dst: usize,
        dst_orig: usize,
        stop: Option<usize>,
        loop_ctx: Option<(usize, usize, Option<u32>)>,
        cfg: &CfgInfo,
        emitted: &mut [bool],
        ind: &str,
    ) -> Result<(), &'static str> {
        self.emit_phi_copies(src_orig, dst_orig, ind)?;
        if self.emit_loop_jump(dst, loop_ctx, cfg, ind) {
            return Ok(());
        }
        if Some(dst) == stop {
            return Ok(());
        }
        let dblk = &self.m.blocks[dst_orig];
        if dblk.phis.is_empty() && dblk.body.is_empty() && matches!(dblk.term, Some(Term::Ret) | None) {
            emitted[dst] = true;
            let _ = writeln!(self.out, "{ind}return;");
            return Ok(());
        }
        self.emit_region(dst, stop, loop_ctx, cfg, emitted, ind)
    }

    fn has_phi_copies(&self, src: usize, dst: usize) -> bool {
        for &pid in &self.m.blocks[dst].phis {
            if let Op::Phi(entries) = &self.m.insts[pid as usize].op {
                if let Some(&(v, _)) = entries.iter().find(|&&(_, bb)| bb == src) {
                    if v != V::Inst(pid) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn emit_header(&mut self) -> Result<(), &'static str> {
        self.out.push_str(
            "#pragma clang diagnostic ignored \"-Wunused-variable\"\n\
#include <metal_stdlib>\n\
using namespace metal;\n\
\n\
struct MslHeapEntry {\n\
    ulong gpu;\n\
    ulong view;\n\
    ulong metadata;\n\
};\n\
template <typename T>\n\
struct MslTexSlot {\n\
    ulong gpu;\n\
    T tex;\n\
    ulong metadata;\n\
};\n\
struct MslSampSlot {\n\
    sampler samp;\n\
    ulong view;\n\
    ulong metadata;\n\
};\n\
struct MslCmpXchg { uint old; bool ok; };\n\
\n\
static inline bool msl_isnan(float x) { return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u; }\n\
static inline bool msl_isinf(float x) { return (as_type<uint>(x) & 0x7fffffffu) == 0x7f800000u; }\n\
static inline bool msl_isfinite(float x) { return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u; }\n\
static inline uint msl_firstbit_lo(uint x) { return (x == 0u) ? 0xffffffffu : ctz(x); }\n\
static inline uint msl_firstbit_hi(uint x) { return (x == 0u) ? 0xffffffffu : clz(x); }\n\
static inline uint msl_firstbit_shi(int x) {\n\
    uint u = (x < 0) ? ~uint(x) : uint(x);\n\
    return (u == 0u) ? 0xffffffffu : clz(u);\n\
}\n\
static inline uint msl_bfi(uint w, uint o, uint ins, uint base) {\n\
    uint width = w & 31u;\n\
    uint offset = o & 31u;\n\
    uint mask = ((1u << width) - 1u) << offset;\n\
    return ((ins << offset) & mask) | (base & ~mask);\n\
}\n\
static inline uint msl_dot4_i8(uint acc, uint a, uint b) {\n\
    int s = int(acc);\n\
    s += int(char(a & 0xffu)) * int(char(b & 0xffu));\n\
    s += int(char((a >> 8u) & 0xffu)) * int(char((b >> 8u) & 0xffu));\n\
    s += int(char((a >> 16u) & 0xffu)) * int(char((b >> 16u) & 0xffu));\n\
    s += int(char((a >> 24u) & 0xffu)) * int(char((b >> 24u) & 0xffu));\n\
    return uint(s);\n\
}\n\
static inline uint msl_f32_to_f16(float x) {\n\
    uint u = as_type<uint>(x);\n\
    uint mag = u & 0x7fffffffu;\n\
    if (mag >= 0x38800000u && mag < 0x47800000u) {\n\
        return uint(as_type<ushort>(half(as_type<float>(u & 0xffffe000u))));\n\
    }\n\
    uint sign = (u >> 16u) & 0x8000u;\n\
    if (mag >= 0x7f800000u) return sign | 0x7c00u | ((mag > 0x7f800000u) ? 0x0200u : 0u);\n\
    if (mag >= 0x47800000u) return sign | 0x7c00u;\n\
    if (mag < 0x33000000u) return sign;\n\
    uint shift = 126u - (mag >> 23u);\n\
    uint mant = (mag & 0x007fffffu) | 0x00800000u;\n\
    return sign | (mant >> shift);\n\
}\n\
static inline float msl_f16_to_f32(uint x) { return float(as_type<half>(ushort(x & 0xffffu))); }\n\
static inline uint msl_half_to_u16(half h) { uint u = uint(as_type<ushort>(h)); return isnan(h) ? ((u & 0x8000u) | 0x7e00u) : u; }\n\
#ifndef MSL_RC_SPEC\n\
static inline uint msl_rc_u32(constant uchar *root_args, uint byte_off) { return *reinterpret_cast<constant uint*>(root_args + byte_off); }\n\
#endif\n\
\n",
        );
        if self.need_raytracing {
            self.out.push_str(
                "using namespace raytracing;\n\
struct MslAsHeader {\n\
    instance_acceleration_structure as;\n\
    ulong contrib_addr;\n\
};\n\
static inline intersection_params msl_ray_params(uint flags) {\n\
    intersection_params ip;\n\
    if (flags & 0x1u) ip.force_opacity(forced_opacity::opaque);\n\
    else if (flags & 0x2u) ip.force_opacity(forced_opacity::non_opaque);\n\
    if (flags & 0x4u) ip.accept_any_intersection(true);\n\
    if (flags & 0x10u) ip.set_triangle_cull_mode(triangle_cull_mode::back);\n\
    else if (flags & 0x20u) ip.set_triangle_cull_mode(triangle_cull_mode::front);\n\
    if (flags & 0x200u) ip.assume_geometry_type(geometry_type::triangle);\n\
    return ip;\n\
}\n\
static inline uint msl_rq_contrib(const device MslAsHeader *hdr, uint inst_idx) {\n\
    return (hdr != nullptr && hdr->contrib_addr != 0ull)\n\
        ? reinterpret_cast<const device uint *>(hdr->contrib_addr)[inst_idx]\n\
        : 0u;\n\
}\n",
            );
            if self.need_rt_intersector {
                self.out.push_str(
                    "static inline intersector<triangle_data, instancing>::result_type msl_ray_intersect(\n\
    const device MslAsHeader *hdr,\n\
    ray r,\n\
    uint mask,\n\
    uint flags\n\
) {\n\
    intersector<triangle_data, instancing> isect;\n\
    isect.force_opacity(forced_opacity::opaque);\n\
    if (flags & 0x4u) isect.accept_any_intersection(true);\n\
    if (flags & 0x10u) isect.set_triangle_cull_mode(triangle_cull_mode::back);\n\
    else if (flags & 0x20u) isect.set_triangle_cull_mode(triangle_cull_mode::front);\n\
    if (flags & 0x200u) isect.assume_geometry_type(geometry_type::triangle);\n\
    return isect.intersect(r, hdr->as, mask);\n\
}\n",
                );
            }
            self.out.push('\n');
        }
        Ok(())
    }

    fn emit_const_globals(&mut self) -> Result<(), &'static str> {
        for (gi, g) in self.m.globals.iter().enumerate() {
            if let Some(init_cid) = g.init {
                let TypeDef::Array(n, elem) = self.m.types[g.ty.0 as usize] else {
                    return Err("const_global_non_array");
                };
                if self.classify_ty(elem) != MslTy::U32 {
                    return Err("const_global_non_u32");
                }
                let (_, Const::Aggregate(items)) = &self.m.consts[init_cid as usize] else {
                    return Err("const_global_non_agg");
                };
                let _ = write!(self.out, "constant uint g_c{gi}[{n}] = {{ ");
                for (k, &cid) in items.iter().enumerate() {
                    if k > 0 {
                        self.out.push_str(", ");
                    }
                    let val = match self.m.consts[cid as usize].1 {
                        Const::Int(x) => x as u32,
                        Const::Float(b) => b,
                        Const::Undef => 0,
                        Const::Aggregate(_) => return Err("const_global_nested"),
                    };
                    let _ = write!(self.out, "{val}u");
                }
                self.out.push_str(" };\n");
            }
        }
        Ok(())
    }

    fn emit_kernel_sig(&mut self) {
        self.out.push_str("kernel void main_cs(\n");
        self.out.push_str("    const device MslHeapEntry *__restrict view_heap [[buffer(0)]],\n");
        self.out.push_str("    const device MslHeapEntry *__restrict sampler_heap [[buffer(1)]],\n");
        self.out.push_str("    constant uchar *__restrict root_args [[buffer(2)]]");
        if self.need_tid {
            self.out.push_str(",\n    uint3 _tid [[thread_position_in_grid]]");
        }
        if self.need_gid {
            self.out.push_str(",\n    uint3 _gid [[threadgroup_position_in_grid]]");
        }
        if self.need_ltid {
            self.out.push_str(",\n    uint3 _ltid [[thread_position_in_threadgroup]]");
        }
        if self.need_flat_id {
            self.out.push_str(",\n    uint _flat_id [[thread_index_in_threadgroup]]");
        }
        if self.need_lane_id {
            self.out.push_str(",\n    uint _lane_id [[thread_index_in_simdgroup]]");
        }
        if self.need_simd_size {
            self.out.push_str(",\n    uint _simd_size [[threads_per_simdgroup]]");
        }
        self.out.push_str("\n) {\n");
    }

    fn emit_lds_globals(&mut self) -> Result<(), &'static str> {
        for (gi, g) in self.m.globals.iter().enumerate() {
            if g.init.is_some() {
                continue;
            }
            if g.space != 3 {
                return Err("global_non_lds");
            }
            let TypeDef::Array(n, elem) = self.m.types[g.ty.0 as usize] else {
                return Err("lds_non_array");
            };
            if self.classify_ty(elem) != MslTy::U32 {
                return Err("lds_non_u32");
            }
            let _ = writeln!(self.out, "    threadgroup uint g_lds{gi}[{n}];");
        }
        Ok(())
    }

    fn emit_ray_query_decls(&mut self) {
        if self.ray_queries.is_empty() {
            return;
        }
        let mut ids: Vec<u32> = self.ray_queries.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            let stateless = self.ray_queries[&id].1;
            if stateless {
                let _ = writeln!(self.out, "    intersector<triangle_data, instancing>::result_type _rqr{id};");
            } else {
                let _ = writeln!(self.out, "    intersection_query<triangle_data, instancing> _rq{id};");
            }
            let _ = writeln!(self.out, "    const device MslAsHeader *_rqh{id} = nullptr;");
        }
    }

    fn emit_hoisted_decls(&mut self) -> Result<(), &'static str> {
        let mut ids: Vec<u32> = self.hoisted.iter().copied().collect();
        ids.sort_unstable();
        for id in ids {
            if self.ray_queries.contains_key(&id) {
                continue;
            }
            if self.handle_idx_vals.contains(&id) {
                let _ = writeln!(self.out, "    uint v{id} = 0u;");
                continue;
            }
            if self.half_vals.contains(&id) {
                let _ = writeln!(self.out, "    half v{id} = 0.0h;");
                continue;
            }
            let mty = self.classify_ty(self.m.insts[id as usize].ty);
            let Some(ct) = mty.c_type() else {
                continue;
            };
            let z = mty.zero_init();
            let _ = writeln!(self.out, "    {ct} v{id} = {z};");
        }
        Ok(())
    }

    fn val_expr(&self, v: V) -> Result<String, &'static str> {
        match v {
            V::Inst(id) => {
                if self.half_vals.contains(&id) {
                    Ok(format!("float(v{id})"))
                } else {
                    Ok(format!("v{id}"))
                }
            }
            V::Const(cid) => {
                let (ty, c) = &self.m.consts[cid as usize];
                let mty = self.classify_ty(*ty);
                match c {
                    Const::Int(x) => match mty {
                        MslTy::Bool => Ok(if *x != 0 { "true".into() } else { "false".into() }),
                        MslTy::U8 => Ok(format!("uchar({}u)", *x as u8)),
                        MslTy::U16 => Ok(format!("ushort({}u)", *x as u16)),
                        MslTy::U32 => Ok(format!("{}u", *x as u32)),
                        MslTy::U64 => Ok(format!("{}ull", *x as u64)),
                        _ => Err("int_const_ty"),
                    },
                    Const::Float(bits) => {
                        let bits = *bits;
                        let f = f32::from_bits(bits);
                        if bits == 0 {
                            Ok("0.0f".into())
                        } else if f.is_finite() && !f.is_subnormal() {
                            let s = format!("{f:?}f");
                            if s.trim_end_matches('f').parse::<f32>().ok().is_some_and(|p| p.to_bits() == bits) {
                                Ok(s)
                            } else {
                                Ok(format!("as_type<float>(0x{bits:08x}u)"))
                            }
                        } else {
                            Ok(format!("as_type<float>(0x{bits:08x}u)"))
                        }
                    }
                    Const::Undef => Ok(mty.zero_init().into()),
                    Const::Aggregate(_) => Err("agg_val_expr"),
                }
            }
            V::Global(_) | V::Func(_) => Err("global_or_func_expr"),
        }
    }

    fn next_tmp(&mut self) -> u32 {
        let t = self.tmp_id;
        self.tmp_id += 1;
        t
    }

    fn half_expr(&self, v: V) -> Result<String, &'static str> {
        match v {
            V::Inst(id) if self.half_vals.contains(&id) => Ok(format!("v{id}")),
            V::Const(cid) => match self.m.consts[cid as usize].1 {
                Const::Float(bits) => {
                    let h = f32_exact_half(bits).ok_or("half_const_inexact")?;
                    Ok(format!("as_type<half>(ushort(0x{h:04x}u))"))
                }
                Const::Undef => Ok("0.0h".into()),
                _ => Err("half_const_ty"),
            },
            _ => Err("half_expr_non_half"),
        }
    }

    fn bind_lhs(&self, id: u32, mty: MslTy, ind: &str) -> Result<String, &'static str> {
        if self.hoisted.contains(&id) {
            Ok(format!("{ind}v{id}"))
        } else if self.handle_idx_vals.contains(&id) {
            Ok(format!("{ind}uint v{id}"))
        } else if self.half_vals.contains(&id) {
            Ok(format!("{ind}half v{id}"))
        } else {
            let ct = mty.c_type().ok_or("lhs_no_ctype")?;
            Ok(format!("{ind}{ct} v{id}"))
        }
    }

    fn emit_block_body(&mut self, b: usize, ind: &str) -> Result<(), &'static str> {
        self.buf_ptr_cache.clear();
        let body = self.m.blocks[b].body.clone();
        for id in body {
            let inst = self.m.insts[id as usize].clone();
            let mty = self.classify_ty(inst.ty);
            match inst.op {
                Op::Phi(_) | Op::Gep(_, _, _) => {}
                Op::Bin(op, a, c) => {
                    let lhs = self.bind_lhs(id, mty, ind)?;
                    let rhs = if self.half_vals.contains(&id) {
                        let ha = self.half_expr(a)?;
                        let hc = self.half_expr(c)?;
                        match op {
                            Bin::Add => format!("({ha} + {hc})"),
                            Bin::Sub => format!("({ha} - {hc})"),
                            Bin::Mul => format!("({ha} * {hc})"),
                            _ => return Err("half_bin_op"),
                        }
                    } else if mty == MslTy::F32 {
                        let ea = self.val_expr(a)?;
                        let ec = self.val_expr(c)?;
                        match op {
                            Bin::Add => format!("({ea} + {ec})"),
                            Bin::Sub => format!("({ea} - {ec})"),
                            Bin::Mul => format!("({ea} * {ec})"),
                            Bin::UDiv | Bin::SDiv => format!("({ea} / {ec})"),
                            Bin::URem => format!("fmod({ea}, {ec})"),
                            _ => return Err("f32_bin_op"),
                        }
                    } else {
                        let ea = self.val_expr(a)?;
                        let ec = self.val_expr(c)?;
                        let (s_ty, u_ty) = match mty {
                            MslTy::Bool => ("bool", "bool"),
                            MslTy::U8 => ("char", "uchar"),
                            MslTy::U16 => ("short", "ushort"),
                            MslTy::U32 => ("int", "uint"),
                            MslTy::U64 => ("long", "ulong"),
                            _ => return Err("int_bin_ty"),
                        };
                        match op {
                            Bin::Add => format!("({ea} + {ec})"),
                            Bin::Sub => format!("({ea} - {ec})"),
                            Bin::Mul => format!("({ea} * {ec})"),
                            Bin::UDiv => format!("(({ec} == 0) ? {u_ty}(0) : ({ea} / {ec}))"),
                            Bin::SDiv => format!(
                                "(({ec} == 0) ? {u_ty}(0) : {u_ty}({s_ty}({ea}) / {s_ty}({ec})))"
                            ),
                            Bin::URem => format!("(({ec} == 0) ? {u_ty}(0) : ({ea} % {ec}))"),
                            Bin::Shl => {
                                let mask = match mty {
                                    MslTy::U8 => "7u",
                                    MslTy::U16 => "15u",
                                    MslTy::U32 => "31u",
                                    MslTy::U64 => "63ull",
                                    _ => "31u",
                                };
                                format!("({ea} << ({ec} & {mask}))")
                            }
                            Bin::LShr => {
                                let mask = match mty {
                                    MslTy::U8 => "7u",
                                    MslTy::U16 => "15u",
                                    MslTy::U32 => "31u",
                                    MslTy::U64 => "63ull",
                                    _ => "31u",
                                };
                                format!("({ea} >> ({ec} & {mask}))")
                            }
                            Bin::AShr => {
                                let mask = match mty {
                                    MslTy::U8 => "7u",
                                    MslTy::U16 => "15u",
                                    MslTy::U32 => "31u",
                                    MslTy::U64 => "63ull",
                                    _ => "31u",
                                };
                                format!("{u_ty}({s_ty}({ea}) >> ({ec} & {mask}))")
                            }
                            Bin::And => format!("({ea} & {ec})"),
                            Bin::Or => format!("({ea} | {ec})"),
                            Bin::Xor => format!("({ea} ^ {ec})"),
                        }
                    };
                    let _ = writeln!(self.out, "{lhs} = {rhs};");
                }
                Op::Cast(cast, a) => {
                    let lhs = self.bind_lhs(id, mty, ind)?;
                    let ea = self.val_expr(a)?;
                    let src_ty = self.val_ty(a);
                    let dst_ct = mty.c_type().ok_or("cast_dst_ty")?;
                    let rhs = match cast {
                        Cast::Trunc => {
                            if mty == MslTy::Bool {
                                format!("(({ea} & 1) != 0)")
                            } else {
                                format!("{dst_ct}({ea})")
                            }
                        }
                        Cast::ZExt => {
                            if src_ty == MslTy::Bool {
                                format!("({ea} ? {dst_ct}(1) : {dst_ct}(0))")
                            } else {
                                format!("{dst_ct}({ea})")
                            }
                        }
                        Cast::SExt => {
                            let dst_signed = match mty {
                                MslTy::U8 => "char",
                                MslTy::U16 => "short",
                                MslTy::U32 => "int",
                                MslTy::U64 => "long",
                                _ => return Err("sext_dst"),
                            };
                            match src_ty {
                                MslTy::Bool => format!("({ea} ? {dst_ct}({dst_signed}(-1)) : {dst_ct}(0))"),
                                MslTy::U8 => format!("{dst_ct}({dst_signed}(char({ea})))"),
                                MslTy::U16 => format!("{dst_ct}({dst_signed}(short({ea})))"),
                                MslTy::U32 => format!("{dst_ct}({dst_signed}(int({ea})))"),
                                _ => return Err("sext_src"),
                            }
                        }
                        Cast::FpToUi => format!("{dst_ct}({ea})"),
                        Cast::FpToSi => {
                            let s = match mty {
                                MslTy::U8 => "char",
                                MslTy::U16 => "short",
                                MslTy::U32 => "int",
                                MslTy::U64 => "long",
                                _ => return Err("fptosi_dst"),
                            };
                            format!("{dst_ct}({s}({ea}))")
                        }
                        Cast::UiToFp => format!("float({ea})"),
                        Cast::SiToFp => {
                            let s = match src_ty {
                                MslTy::U8 => "char",
                                MslTy::U16 => "short",
                                MslTy::U32 => "int",
                                MslTy::U64 => "long",
                                _ => return Err("sitofp_src"),
                            };
                            format!("float({s}({ea}))")
                        }
                        Cast::Bitcast => format!("as_type<{dst_ct}>({ea})"),
                    };
                    let _ = writeln!(self.out, "{lhs} = {rhs};");
                }
                Op::Cmp(p, a, c) => {
                    let lhs = self.bind_lhs(id, MslTy::Bool, ind)?;
                    let src_ty = self.val_ty(a);
                    let rhs = if src_ty == MslTy::F32
                        && self.is_half_val(a)
                        && self.is_half_val(c)
                        && matches!(
                            p,
                            pred::FALSE
                                | pred::TRUE
                                | pred::OEQ
                                | pred::OGT
                                | pred::OGE
                                | pred::OLT
                                | pred::OLE
                                | pred::UGT
                                | pred::UGE
                                | pred::ULT
                                | pred::ULE
                                | pred::UNE
                        )
                    {
                        let ha = self.half_expr(a)?;
                        let hc = self.half_expr(c)?;
                        match p {
                            pred::FALSE => "false".into(),
                            pred::TRUE => "true".into(),
                            pred::OEQ => format!("({ha} == {hc})"),
                            pred::OGT => format!("({ha} > {hc})"),
                            pred::OGE => format!("({ha} >= {hc})"),
                            pred::OLT => format!("({ha} < {hc})"),
                            pred::OLE => format!("({ha} <= {hc})"),
                            pred::UGT => format!("(!({ha} <= {hc}))"),
                            pred::UGE => format!("(!({ha} < {hc}))"),
                            pred::ULT => format!("(!({ha} >= {hc}))"),
                            pred::ULE => format!("(!({ha} > {hc}))"),
                            pred::UNE => format!("({ha} != {hc})"),
                            _ => unreachable!(),
                        }
                    } else if src_ty == MslTy::F32 {
                        let ea = self.val_expr(a)?;
                        let ec = self.val_expr(c)?;
                        match p {
                            pred::FALSE => "false".into(),
                            pred::TRUE => "true".into(),
                            pred::OEQ => format!("({ea} == {ec})"),
                            pred::OGT => format!("({ea} > {ec})"),
                            pred::OGE => format!("({ea} >= {ec})"),
                            pred::OLT => format!("({ea} < {ec})"),
                            pred::OLE => format!("({ea} <= {ec})"),
                            pred::ORD => format!("(!msl_isnan({ea}) && !msl_isnan({ec}))"),
                            pred::UNO => format!("(msl_isnan({ea}) || msl_isnan({ec}))"),
                            pred::UEQ => format!("(({ea} == {ec}) || msl_isnan({ea}) || msl_isnan({ec}))"),
                            pred::UGT => format!("(!({ea} <= {ec}))"),
                            pred::UGE => format!("(!({ea} < {ec}))"),
                            pred::ULT => format!("(!({ea} >= {ec}))"),
                            pred::ULE => format!("(!({ea} > {ec}))"),
                            pred::UNE => format!("({ea} != {ec})"),
                            _ => return Err("fcmp_pred"),
                        }
                    } else {
                        let ea = self.val_expr(a)?;
                        let ec = self.val_expr(c)?;
                        let s = match src_ty {
                            MslTy::Bool => "bool",
                            MslTy::U8 => "char",
                            MslTy::U16 => "short",
                            MslTy::U32 => "int",
                            MslTy::U64 => "long",
                            _ => return Err("icmp_ty"),
                        };
                        match p {
                            pred::EQ => format!("({ea} == {ec})"),
                            pred::NE => format!("({ea} != {ec})"),
                            pred::IUGT => format!("({ea} > {ec})"),
                            pred::IUGE => format!("({ea} >= {ec})"),
                            pred::IULT => format!("({ea} < {ec})"),
                            pred::IULE => format!("({ea} <= {ec})"),
                            pred::SGT => format!("({s}({ea}) > {s}({ec}))"),
                            pred::SGE => format!("({s}({ea}) >= {s}({ec}))"),
                            pred::SLT => format!("({s}({ea}) < {s}({ec}))"),
                            pred::SLE => format!("({s}({ea}) <= {s}({ec}))"),
                            _ => return Err("icmp_pred"),
                        }
                    };
                    let _ = writeln!(self.out, "{lhs} = {rhs};");
                }
                Op::Select(cond, t, f) => {
                    let lhs = self.bind_lhs(id, mty, ind)?;
                    let ec = self.val_expr(cond)?;
                    let (et, ef) = if self.handle_idx_vals.contains(&id) {
                        let HandleOrigin::Heap { idx: it, .. } = self.handle_of(t)?.origin else {
                            return Err("select_handle");
                        };
                        let HandleOrigin::Heap { idx: if_, .. } = self.handle_of(f)?.origin else {
                            return Err("select_handle");
                        };
                        (self.val_expr(it)?, self.val_expr(if_)?)
                    } else if self.half_vals.contains(&id) {
                        (self.half_expr(t)?, self.half_expr(f)?)
                    } else {
                        (self.val_expr(t)?, self.val_expr(f)?)
                    };
                    let _ = writeln!(self.out, "{lhs} = ({ec} ? {et} : {ef});");
                }
                Op::Extract(agg, idx) => {
                    let lhs = self.bind_lhs(id, mty, ind)?;
                    let ea = self.val_expr(agg)?;
                    let agg_ty = self.val_ty(agg);
                    let rhs = match (agg_ty, idx) {
                        (MslTy::U32x4, 0) => format!("{ea}.x"),
                        (MslTy::U32x4, 1) => format!("{ea}.y"),
                        (MslTy::U32x4, 2) => format!("{ea}.z"),
                        (MslTy::U32x4, 3) => format!("{ea}.w"),
                        (MslTy::F32x4S | MslTy::U32x4S, 0) => format!("{ea}.x"),
                        (MslTy::F32x4S | MslTy::U32x4S, 1) => format!("{ea}.y"),
                        (MslTy::F32x4S | MslTy::U32x4S, 2) => format!("{ea}.z"),
                        (MslTy::F32x4S | MslTy::U32x4S, 3) => format!("{ea}.w"),
                        (MslTy::F32x4S | MslTy::U32x4S, 4) => "0u".into(),
                        (MslTy::CmpXchg32, 0) => format!("{ea}.old"),
                        (MslTy::CmpXchg32, 1) => format!("{ea}.ok"),
                        _ => return Err("extract_shape"),
                    };
                    let _ = writeln!(self.out, "{lhs} = {rhs};");
                }
                Op::Load(ptr) => {
                    let V::Inst(pid) = ptr else {
                        return Err("load_non_gep");
                    };
                    let &(gi, idx) = self.geps.get(&pid).ok_or("load_unknown_gep")?;
                    let lhs = self.bind_lhs(id, mty, ind)?;
                    let eidx = self.val_expr(idx)?;
                    let g = &self.m.globals[gi as usize];
                    let arr_name = if g.init.is_some() {
                        format!("g_c{gi}")
                    } else {
                        format!("g_lds{gi}")
                    };
                    let _ = writeln!(self.out, "{lhs} = {arr_name}[{eidx}];");
                }
                Op::Store(ptr, val) => {
                    let V::Inst(pid) = ptr else {
                        return Err("store_non_gep");
                    };
                    let &(gi, idx) = self.geps.get(&pid).ok_or("store_unknown_gep")?;
                    let eidx = self.val_expr(idx)?;
                    let ev = self.val_expr(val)?;
                    let _ = writeln!(self.out, "{ind}g_lds{gi}[{eidx}] = {ev};");
                }
                Op::AtomicRmw(rmw, ptr, val) => {
                    let V::Inst(pid) = ptr else {
                        return Err("rmw_non_gep");
                    };
                    let &(gi, idx) = self.geps.get(&pid).ok_or("rmw_unknown_gep")?;
                    let lhs = self.bind_lhs(id, mty, ind)?;
                    let eidx = self.val_expr(idx)?;
                    let ev = self.val_expr(val)?;
                    let rhs = match rmw {
                        Rmw::Xchg => format!(
                            "atomic_exchange_explicit(reinterpret_cast<threadgroup atomic_uint*>(&g_lds{gi}[{eidx}]), {ev}, memory_order_relaxed)"
                        ),
                        Rmw::Add => format!(
                            "atomic_fetch_add_explicit(reinterpret_cast<threadgroup atomic_uint*>(&g_lds{gi}[{eidx}]), {ev}, memory_order_relaxed)"
                        ),
                        Rmw::Sub => format!(
                            "atomic_fetch_sub_explicit(reinterpret_cast<threadgroup atomic_uint*>(&g_lds{gi}[{eidx}]), {ev}, memory_order_relaxed)"
                        ),
                        Rmw::And => format!(
                            "atomic_fetch_and_explicit(reinterpret_cast<threadgroup atomic_uint*>(&g_lds{gi}[{eidx}]), {ev}, memory_order_relaxed)"
                        ),
                        Rmw::Or => format!(
                            "atomic_fetch_or_explicit(reinterpret_cast<threadgroup atomic_uint*>(&g_lds{gi}[{eidx}]), {ev}, memory_order_relaxed)"
                        ),
                        Rmw::Xor => format!(
                            "atomic_fetch_xor_explicit(reinterpret_cast<threadgroup atomic_uint*>(&g_lds{gi}[{eidx}]), {ev}, memory_order_relaxed)"
                        ),
                        Rmw::Max => format!(
                            "uint(atomic_fetch_max_explicit(reinterpret_cast<threadgroup atomic_int*>(&g_lds{gi}[{eidx}]), int({ev}), memory_order_relaxed))"
                        ),
                        Rmw::Min => format!(
                            "uint(atomic_fetch_min_explicit(reinterpret_cast<threadgroup atomic_int*>(&g_lds{gi}[{eidx}]), int({ev}), memory_order_relaxed))"
                        ),
                        Rmw::UMax => format!(
                            "atomic_fetch_max_explicit(reinterpret_cast<threadgroup atomic_uint*>(&g_lds{gi}[{eidx}]), {ev}, memory_order_relaxed)"
                        ),
                        Rmw::UMin => format!(
                            "atomic_fetch_min_explicit(reinterpret_cast<threadgroup atomic_uint*>(&g_lds{gi}[{eidx}]), {ev}, memory_order_relaxed)"
                        ),
                    };
                    let _ = writeln!(self.out, "{lhs} = {rhs};");
                }
                Op::CmpXchg(ptr, cmp, new) => {
                    let V::Inst(pid) = ptr else {
                        return Err("cmpxchg_non_gep");
                    };
                    let &(gi, idx) = self.geps.get(&pid).ok_or("cmpxchg_unknown_gep")?;
                    let eidx = self.val_expr(idx)?;
                    let ecmp = self.val_expr(cmp)?;
                    let enew = self.val_expr(new)?;
                    let t = self.next_tmp();
                    let _ = writeln!(self.out, "{ind}uint _ce{t} = {ecmp};");
                    let _ = writeln!(
                        self.out,
                        "{ind}bool _cok{t} = false;\n{ind}while (!(_cok{t} = atomic_compare_exchange_weak_explicit(reinterpret_cast<threadgroup atomic_uint*>(&g_lds{gi}[{eidx}]), &_ce{t}, {enew}, memory_order_relaxed, memory_order_relaxed)) && _ce{t} == {ecmp}) {{}}"
                    );
                    let lhs = self.bind_lhs(id, MslTy::CmpXchg32, ind)?;
                    let _ = writeln!(self.out, "{lhs} = MslCmpXchg{{_ce{t}, _cok{t}}};");
                }
                Op::Call(fid, args) => {
                    self.emit_call(id, mty, fid, &args, ind)?;
                }
            }
        }
        Ok(())
    }

    /// Parallel-copy semantics for PHI nodes in `dst` taking values from `src`.
    fn emit_phi_copies(&mut self, src: usize, dst: usize, ind: &str) -> Result<(), &'static str> {
        let phis = self.m.blocks[dst].phis.clone();
        if phis.is_empty() {
            return Ok(());
        }
        let mut moves: Vec<(u32, MslTy, bool, bool, String)> = Vec::new();
        for pid in phis {
            let mty = self.classify_ty(self.m.insts[pid as usize].ty);
            let is_half = self.half_vals.contains(&pid);
            let is_hidx = self.handle_idx_vals.contains(&pid);
            if let Op::Phi(entries) = &self.m.insts[pid as usize].op {
                if let Some(&(v, _)) = entries.iter().find(|&&(_, bb)| bb == src) {
                    if v != V::Inst(pid) {
                        let expr = if is_hidx {
                            let HandleOrigin::Heap { idx, .. } = self.handle_of(v)?.origin else {
                                return Err("phi_handle");
                            };
                            self.val_expr(idx)?
                        } else if is_half {
                            self.half_expr(v)?
                        } else {
                            self.val_expr(v)?
                        };
                        moves.push((pid, mty, is_half, is_hidx, expr));
                    }
                }
            }
        }
        if moves.len() <= 1 {
            for (pid, _, _, _, expr) in moves {
                let _ = writeln!(self.out, "{ind}v{pid} = {expr};");
            }
        } else {
            // Evaluate all RHS into temporaries first so cyclic PHIs are exact.
            let mut tmps = Vec::with_capacity(moves.len());
            for (pid, mty, is_half, is_hidx, expr) in moves {
                let t = self.next_tmp();
                let ct = if is_hidx {
                    "uint"
                } else if is_half {
                    "half"
                } else {
                    mty.c_type().ok_or("phi_tmp_ty")?
                };
                let _ = writeln!(self.out, "{ind}{ct} _p{t} = {expr};");
                tmps.push((pid, t));
            }
            for (pid, t) in tmps {
                let _ = writeln!(self.out, "{ind}v{pid} = _p{t};");
            }
        }
        Ok(())
    }

    fn handle_of(&self, v: V) -> Result<&HandleInfo, &'static str> {
        let V::Inst(id) = v else {
            return Err("handle_non_inst");
        };
        self.handles.get(&id).ok_or("handle_unknown")
    }

    fn rq_of(&self, v: V) -> Result<(u32, u32, bool), &'static str> {
        let V::Inst(id) = v else {
            return Err("rq_non_inst");
        };
        self.ray_queries.get(&id).copied().map(|(flags, stateless)| (id, flags, stateless)).ok_or("rq_unknown")
    }

    /// Emit code defining `ulong _ptr = ...; uint _sz = ...;` for a raw/structured buffer handle.
    /// Caches per handle within the current basic block to avoid redundant `view_heap` loads.
    /// When `need_size` is true, always reads `.metadata` even under `msl_nobounds()`.
    /// Returns `(ptr_var, sz_var, is_root)`.
    fn emit_buf_ptr(
        &mut self,
        handle_v: V,
        h: &HandleInfo,
        ind: &str,
        need_size: bool,
    ) -> Result<(String, String, bool), &'static str> {
        if let V::Inst(hid) = handle_v
            && let Some(cached) = self.buf_ptr_cache.get(&hid)
            && (!need_size || !cached.2 || matches!(h.origin, HandleOrigin::Root { .. }))
        {
            return Ok(cached.clone());
        }
        let t = self.next_tmp();
        let res = match &h.origin {
            HandleOrigin::Root { space, reg, class } => {
                let Some(&MslRootBind::RootPtr { byte_off }) = self.map.bindings.get(&(*space, *reg, *class)) else {
                    return Err("root_buf_missing_bind");
                };
                let _ = writeln!(
                    self.out,
                    "{ind}ulong _bp{t} = *reinterpret_cast<constant ulong*>(root_args + {byte_off}u);"
                );
                (format!("_bp{t}"), "0xffffffffu".into(), true)
            }
            HandleOrigin::Heap { idx, is_sampler } => {
                if *is_sampler {
                    return Err("buf_on_sampler_heap");
                }
                let eidx = self.val_expr(*idx)?;
                let _ = writeln!(self.out, "{ind}MslHeapEntry _be{t} = view_heap[{eidx}];");
                let _ = writeln!(self.out, "{ind}ulong _bp{t} = _be{t}.gpu;");
                if msl_nobounds() && !need_size {
                    (format!("_bp{t}"), "0xffffffffu".into(), true)
                } else {
                    let _ = writeln!(self.out, "{ind}uint _bs{t} = uint(_be{t}.metadata & 0xffffffffull);");
                    (format!("_bp{t}"), format!("_bs{t}"), msl_nobounds())
                }
            }
        };
        if let V::Inst(hid) = handle_v {
            self.buf_ptr_cache.insert(hid, res.clone());
        }
        Ok(res)
    }

    fn emit_sampler_expr(&self, h: &HandleInfo) -> Result<String, &'static str> {
        match &h.origin {
            HandleOrigin::Root { reg, .. } => {
                let off = self.map.static_samplers_off.ok_or("missing_static_sampler_table")?;
                Ok(format!(
                    "reinterpret_cast<const device MslSampSlot*>(*reinterpret_cast<constant ulong*>(root_args + {off}u))[{reg}u].samp"
                ))
            }
            HandleOrigin::Heap { idx, is_sampler } => {
                if !is_sampler {
                    return Err("sampler_on_view_heap");
                }
                let eidx = self.val_expr(*idx)?;
                Ok(format!(
                    "reinterpret_cast<const device MslSampSlot*>(sampler_heap)[{eidx}].samp"
                ))
            }
        }
    }

    fn tex_elem_type(comp: u32) -> &'static str {
        match comp {
            4 => "int",
            5 => "uint",
            _ => "float",
        }
    }

    fn tex_metal_type(kind: u32, comp: u32, access: &str, depth: bool) -> Result<String, &'static str> {
        if depth {
            return match kind {
                2 => Ok("depth2d<float, access::sample>".into()),
                5 => Ok("depthcube<float, access::sample>".into()),
                7 => Ok("depth2d_array<float, access::sample>".into()),
                9 => Ok("depthcube_array<float, access::sample>".into()),
                _ => Err("depth_tex_kind"),
            };
        }
        let elem = Self::tex_elem_type(comp);
        match kind {
            1 => Ok(format!("texture1d<{elem}, access::{access}>")),
            2 => Ok(format!("texture2d<{elem}, access::{access}>")),
            3 => Ok(format!("texture2d_ms<{elem}, access::read>")),
            4 => Ok(format!("texture3d<{elem}, access::{access}>")),
            5 => Ok(format!("texturecube<{elem}, access::sample>")),
            6 => Ok(format!("texture1d_array<{elem}, access::{access}>")),
            7 => Ok(format!("texture2d_array<{elem}, access::{access}>")),
            8 => Ok(format!("texture2d_ms_array<{elem}, access::read>")),
            9 => Ok(format!("texturecube_array<{elem}, access::sample>")),
            10 => Ok(format!("texture_buffer<{elem}, access::{access}>")),
            _ => Err("tex_kind"),
        }
    }

    fn emit_tex_expr(&self, h: &HandleInfo, access: &str, depth: bool) -> Result<(String, u32, u32), &'static str> {
        let HandleOrigin::Heap { idx, is_sampler } = &h.origin else {
            return Err("tex_non_heap");
        };
        if *is_sampler {
            return Err("tex_on_sampler_heap");
        }
        let eidx = self.val_expr(*idx)?;
        let kind = h.kind();
        let comp = h.comp_type();
        let ty = Self::tex_metal_type(kind, comp, access, depth)?;
        Ok((
            format!("reinterpret_cast<const device MslTexSlot<{ty}>*>(view_heap)[{eidx}].tex"),
            kind,
            comp,
        ))
    }

    fn emit_call(
        &mut self,
        id: u32,
        mty: MslTy,
        fid: u32,
        args: &[V],
        ind: &str,
    ) -> Result<(), &'static str> {
        let fname = self.m.funcs[fid as usize].name.clone();
        let opcode = args.first().and_then(|&v| self.const_u32(v)).ok_or("call_no_opcode")?;

        // Handle-creating ops are compile-time tracked.
        if matches!(opcode, 216 | 217 | 218) {
            return Ok(());
        }

        match opcode {
            // --- Unary f32 (or native half) ---
            6 => {
                let expr = if self.half_vals.contains(&id) {
                    format!("fabs({})", self.half_expr(args[1])?)
                } else {
                    format!("fabs({})", self.val_expr(args[1])?)
                };
                self.emit_simple(id, mty, ind, expr)?;
            }
            7 => {
                let expr = if self.half_vals.contains(&id) {
                    format!("saturate({})", self.half_expr(args[1])?)
                } else {
                    format!("saturate({})", self.val_expr(args[1])?)
                };
                self.emit_simple(id, mty, ind, expr)?;
            }
            8 => self.emit_simple(id, MslTy::Bool, ind, format!("msl_isnan({})", self.val_expr(args[1])?))?,
            9 => self.emit_simple(id, MslTy::Bool, ind, format!("msl_isinf({})", self.val_expr(args[1])?))?,
            10 => self.emit_simple(id, MslTy::Bool, ind, format!("msl_isfinite({})", self.val_expr(args[1])?))?,
            12 => self.emit_simple(id, mty, ind, format!("cos({})", self.val_expr(args[1])?))?,
            13 => self.emit_simple(id, mty, ind, format!("sin({})", self.val_expr(args[1])?))?,
            14 => self.emit_simple(id, mty, ind, format!("tan({})", self.val_expr(args[1])?))?,
            15 => self.emit_simple(id, mty, ind, format!("acos({})", self.val_expr(args[1])?))?,
            16 => self.emit_simple(id, mty, ind, format!("asin({})", self.val_expr(args[1])?))?,
            17 => self.emit_simple(id, mty, ind, format!("atan({})", self.val_expr(args[1])?))?,
            18 => self.emit_simple(id, mty, ind, format!("cosh({})", self.val_expr(args[1])?))?,
            19 => self.emit_simple(id, mty, ind, format!("sinh({})", self.val_expr(args[1])?))?,
            20 => self.emit_simple(id, mty, ind, format!("tanh({})", self.val_expr(args[1])?))?,
            21 => self.emit_simple(id, mty, ind, format!("exp2({})", self.val_expr(args[1])?))?,
            22 => self.emit_simple(id, mty, ind, format!("fract({})", self.val_expr(args[1])?))?,
            23 => self.emit_simple(id, mty, ind, format!("log2({})", self.val_expr(args[1])?))?,
            24 => self.emit_simple(id, mty, ind, format!("sqrt({})", self.val_expr(args[1])?))?,
            25 => self.emit_simple(id, mty, ind, format!("rsqrt({})", self.val_expr(args[1])?))?,
            26 => self.emit_simple(id, mty, ind, format!("rint({})", self.val_expr(args[1])?))?,
            27 => self.emit_simple(id, mty, ind, format!("floor({})", self.val_expr(args[1])?))?,
            28 => self.emit_simple(id, mty, ind, format!("ceil({})", self.val_expr(args[1])?))?,
            29 => self.emit_simple(id, mty, ind, format!("trunc({})", self.val_expr(args[1])?))?,

            // --- Unary bits i32 ---
            30 => self.emit_simple(id, mty, ind, format!("reverse_bits({})", self.val_expr(args[1])?))?,
            31 => self.emit_simple(id, mty, ind, format!("popcount({})", self.val_expr(args[1])?))?,
            32 => self.emit_simple(id, mty, ind, format!("msl_firstbit_lo({})", self.val_expr(args[1])?))?,
            33 => self.emit_simple(id, mty, ind, format!("msl_firstbit_hi({})", self.val_expr(args[1])?))?,
            34 => self.emit_simple(id, mty, ind, format!("msl_firstbit_shi(int({}))", self.val_expr(args[1])?))?,

            // --- Binary ---
            35 => {
                let expr = if self.half_vals.contains(&id) {
                    format!("fmax({}, {})", self.half_expr(args[1])?, self.half_expr(args[2])?)
                } else {
                    format!("fmax({}, {})", self.val_expr(args[1])?, self.val_expr(args[2])?)
                };
                self.emit_simple(id, mty, ind, expr)?;
            }
            36 => {
                let expr = if self.half_vals.contains(&id) {
                    format!("fmin({}, {})", self.half_expr(args[1])?, self.half_expr(args[2])?)
                } else {
                    format!("fmin({}, {})", self.val_expr(args[1])?, self.val_expr(args[2])?)
                };
                self.emit_simple(id, mty, ind, expr)?;
            }
            37 => self.emit_simple(id, mty, ind, format!("uint(max(int({}), int({})))", self.val_expr(args[1])?, self.val_expr(args[2])?))?,
            38 => self.emit_simple(id, mty, ind, format!("uint(min(int({}), int({})))", self.val_expr(args[1])?, self.val_expr(args[2])?))?,
            39 => self.emit_simple(id, mty, ind, format!("max({}, {})", self.val_expr(args[1])?, self.val_expr(args[2])?))?,
            40 => self.emit_simple(id, mty, ind, format!("min({}, {})", self.val_expr(args[1])?, self.val_expr(args[2])?))?,

            // --- Tertiary ---
            46 | 47 => {
                let expr = if self.half_vals.contains(&id) {
                    format!("fma({}, {}, {})", self.half_expr(args[1])?, self.half_expr(args[2])?, self.half_expr(args[3])?)
                } else {
                    format!("fma({}, {}, {})", self.val_expr(args[1])?, self.val_expr(args[2])?, self.val_expr(args[3])?)
                };
                self.emit_simple(id, mty, ind, expr)?;
            }
            48 => self.emit_simple(
                id,
                mty,
                ind,
                format!("({} * {} + {})", self.val_expr(args[1])?, self.val_expr(args[2])?, self.val_expr(args[3])?),
            )?,
            49 => self.emit_simple(
                id,
                mty,
                ind,
                format!("({} * {} + {})", self.val_expr(args[1])?, self.val_expr(args[2])?, self.val_expr(args[3])?),
            )?,
            51 => self.emit_simple(
                id,
                mty,
                ind,
                format!(
                    "msl_bfi({}, {}, {}, {})",
                    self.val_expr(args[1])?,
                    self.val_expr(args[2])?,
                    self.val_expr(args[3])?,
                    self.val_expr(args[4])?,
                ),
            )?,

            // --- Legacy f16 <-> f32 & dot4 ---
            130 => {
                let expr = if self.is_half_val(args[1]) {
                    let ha = self.half_expr(args[1])?;
                    if msl_nobounds() {
                        format!("uint(as_type<ushort>({ha}))")
                    } else {
                        format!("msl_half_to_u16({ha})")
                    }
                } else {
                    let ev = self.val_expr(args[1])?;
                    if msl_nobounds() {
                        format!("uint(as_type<ushort>(half({ev})))")
                    } else {
                        format!("msl_f32_to_f16({ev})")
                    }
                };
                self.emit_simple(id, mty, ind, expr)?;
            }
            131 => {
                let ev = self.val_expr(args[1])?;
                let expr = if self.half_vals.contains(&id) {
                    format!("as_type<half>(ushort(({ev}) & 0xffffu))")
                } else {
                    format!("msl_f16_to_f32({ev})")
                };
                self.emit_simple(id, mty, ind, expr)?;
            }
            163 => self.emit_simple(
                id,
                mty,
                ind,
                format!("msl_dot4_i8({}, {}, {})", self.val_expr(args[1])?, self.val_expr(args[2])?, self.val_expr(args[3])?),
            )?,

            // --- Compute IDs ---
            93 => {
                let c = self.const_u32(args[1]).ok_or("tid_comp")?;
                let comp = ["x", "y", "z"].get(c as usize).ok_or("tid_comp_oob")?;
                self.emit_simple(id, mty, ind, format!("_tid.{comp}"))?;
            }
            94 => {
                let c = self.const_u32(args[1]).ok_or("gid_comp")?;
                let comp = ["x", "y", "z"].get(c as usize).ok_or("gid_comp_oob")?;
                self.emit_simple(id, mty, ind, format!("_gid.{comp}"))?;
            }
            95 => {
                let c = self.const_u32(args[1]).ok_or("ltid_comp")?;
                let comp = ["x", "y", "z"].get(c as usize).ok_or("ltid_comp_oob")?;
                self.emit_simple(id, mty, ind, format!("_ltid.{comp}"))?;
            }
            96 => self.emit_simple(id, mty, ind, "_flat_id".into())?,

            // --- Barrier (DXIL mode bits: 1=SyncThreadGroup, 2=UAVFenceGlobal, 4=UAVFenceThreadGroup, 8=TGSMFence) ---
            80 => {
                let mode = self.const_u32(args[1]).unwrap_or(0xf);
                let sync_tg = (mode & 1) != 0;
                let mut flags = Vec::new();
                if (mode & 8) != 0 {
                    flags.push("mem_flags::mem_threadgroup");
                }
                if (mode & (2 | 4)) != 0 {
                    flags.push("mem_flags::mem_device");
                    flags.push("mem_flags::mem_texture");
                }
                if sync_tg {
                    if (mode & 2) != 0 {
                        let _ = writeln!(
                            self.out,
                            "{ind}atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_texture, memory_order_seq_cst, thread_scope_device);"
                        );
                    }
                    if flags.is_empty() {
                        flags.push("mem_flags::mem_none");
                    }
                    let _ = writeln!(self.out, "{ind}threadgroup_barrier({});", flags.join(" | "));
                } else if !flags.is_empty() {
                    let scope = if (mode & 2) != 0 {
                        "thread_scope_device"
                    } else {
                        "thread_scope_threadgroup"
                    };
                    let _ = writeln!(
                        self.out,
                        "{ind}atomic_thread_fence({}, memory_order_seq_cst, {scope});",
                        flags.join(" | ")
                    );
                }
            }

            // --- Wave / SIMD & Quad ---
            111 => self.emit_simple(id, mty, ind, "_lane_id".into())?,
            112 => self.emit_simple(id, mty, ind, "_simd_size".into())?,
            113 => self.emit_simple(id, MslTy::Bool, ind, "simd_is_first()".into())?,
            114 => self.emit_simple(id, MslTy::Bool, ind, format!("simd_any({})", self.val_expr(args[1])?))?,
            115 => self.emit_simple(id, MslTy::Bool, ind, format!("simd_all({})", self.val_expr(args[1])?))?,
            116 => {
                let ec = self.val_expr(args[1])?;
                self.emit_simple(
                    id,
                    MslTy::U32x4,
                    ind,
                    format!("uint4(uint(ulong(simd_ballot({ec}))), 0u, 0u, 0u)"),
                )?;
            }
            117 => {
                let ev = self.val_expr(args[1])?;
                let el = self.val_expr(args[2])?;
                self.emit_simple(id, mty, ind, format!("simd_shuffle({ev}, ushort({el}))"))?;
            }
            118 => {
                let ev = self.val_expr(args[1])?;
                self.emit_simple(id, mty, ind, format!("simd_broadcast_first({ev})"))?;
            }
            119 => {
                // dx.op.waveActiveOp(119, val, op, sop)
                let ev = self.val_expr(args[1])?;
                let wop = self.const_u32(args[2]).ok_or("wave_op_kind")?;
                let unsigned = self.const_u32(args[3]).unwrap_or(1) != 0;
                let expr = if mty == MslTy::F32 {
                    match wop {
                        0 => format!("simd_sum({ev})"),
                        1 => format!("simd_product({ev})"),
                        2 => format!("simd_min({ev})"),
                        3 => format!("simd_max({ev})"),
                        _ => return Err("wave_active_f32_op"),
                    }
                } else if unsigned {
                    match wop {
                        0 => format!("simd_sum({ev})"),
                        1 => format!("simd_product({ev})"),
                        2 => format!("simd_min({ev})"),
                        3 => format!("simd_max({ev})"),
                        _ => return Err("wave_active_u32_op"),
                    }
                } else {
                    match wop {
                        0 => format!("uint(simd_sum(int({ev})))"),
                        1 => format!("uint(simd_product(int({ev})))"),
                        2 => format!("uint(simd_min(int({ev})))"),
                        3 => format!("uint(simd_max(int({ev})))"),
                        _ => return Err("wave_active_i32_op"),
                    }
                };
                self.emit_simple(id, mty, ind, expr)?;
            }
            120 => {
                let ev = self.val_expr(args[1])?;
                let wop = self.const_u32(args[2]).ok_or("wave_bit_kind")?;
                let expr = match wop {
                    0 => format!("simd_and({ev})"),
                    1 => format!("simd_or({ev})"),
                    2 => format!("simd_xor({ev})"),
                    _ => return Err("wave_bit_op"),
                };
                self.emit_simple(id, mty, ind, expr)?;
            }
            121 => {
                let ev = self.val_expr(args[1])?;
                let wop = self.const_u32(args[2]).ok_or("wave_prefix_kind")?;
                let is_unsigned = self.const_u32(args[3]).unwrap_or(0) != 0;
                let expr = if mty == MslTy::F32 {
                    match wop {
                        0 => format!("simd_prefix_exclusive_sum({ev})"),
                        1 => format!("simd_prefix_exclusive_product({ev})"),
                        _ => return Err("wave_prefix_f32_op"),
                    }
                } else if is_unsigned {
                    match wop {
                        0 => format!("simd_prefix_exclusive_sum({ev})"),
                        1 => format!("simd_prefix_exclusive_product({ev})"),
                        _ => return Err("wave_prefix_u32_op"),
                    }
                } else {
                    match wop {
                        0 => format!("uint(simd_prefix_exclusive_sum(int({ev})))"),
                        1 => format!("uint(simd_prefix_exclusive_product(int({ev})))"),
                        _ => return Err("wave_prefix_i32_op"),
                    }
                };
                self.emit_simple(id, mty, ind, expr)?;
            }
            122 => {
                let ev = self.val_expr(args[1])?;
                let el = self.val_expr(args[2])?;
                self.emit_simple(id, mty, ind, format!("quad_shuffle({ev}, ushort({el}))"))?;
            }
            123 => {
                let ev = self.val_expr(args[1])?;
                let qop = self.const_u32(args[2]).ok_or("quad_op_kind")?;
                let mask = match qop {
                    0 => 1u32,
                    1 => 2u32,
                    2 => 3u32,
                    _ => return Err("quad_op"),
                };
                self.emit_simple(id, mty, ind, format!("quad_shuffle_xor({ev}, ushort({mask}u))"))?;
            }

            // --- CBufferLoadLegacy (59) ---
            59 => {
                let h = self.handle_of(args[1])?.clone();
                let erow = self.val_expr(args[2])?;
                let lhs = self.bind_lhs(id, MslTy::U32x4, ind)?;
                match h.origin {
                    HandleOrigin::Heap { is_sampler: false, .. } => {
                        let (ptr, sz, is_root) = self.emit_buf_ptr(args[1], &h, ind, false)?;
                        let t = self.next_tmp();
                        let _ = writeln!(self.out, "{ind}ulong _co{t} = ulong({erow}) * 16ull;");
                        if is_root {
                            let _ = writeln!(
                                self.out,
                                "{lhs} = ({ptr} != 0ull) ? uint4(*reinterpret_cast<const device packed_uint4*>({ptr} + _co{t})) : uint4(0u);"
                            );
                        } else {
                            let _ = writeln!(
                                self.out,
                                "{lhs} = ({ptr} != 0ull && _co{t} + 16ull <= ulong({sz})) ? uint4(*reinterpret_cast<const device packed_uint4*>({ptr} + _co{t})) : uint4(0u);"
                            );
                        }
                    }
                    HandleOrigin::Heap { is_sampler: true, .. } => return Err("cbuf_on_sampler_heap"),
                    HandleOrigin::Root { space, reg, class } => {
                        let bind = self.map.bindings.get(&(space, reg, class)).copied().ok_or("cbuf_missing_bind")?;
                        match bind {
                            MslRootBind::UserData { byte_off, dwords } => {
                                if let Some(row) = self.const_u32(args[2]) {
                                    let base_dw = row.saturating_mul(4);
                                    let c = |k: u32| {
                                        if base_dw + k < dwords {
                                            format!("msl_rc_u32(root_args, {}u)", byte_off + (base_dw + k) * 4)
                                        } else {
                                            "0u".into()
                                        }
                                    };
                                    let _ = writeln!(self.out, "{lhs} = uint4({}, {}, {}, {});", c(0), c(1), c(2), c(3));
                                } else {
                                    let t = self.next_tmp();
                                    let _ = writeln!(self.out, "{ind}uint _cr{t} = ({erow}) * 4u;");
                                    let _ = writeln!(
                                        self.out,
                                        "{lhs} = uint4((_cr{t} + 0u < {dwords}u) ? msl_rc_u32(root_args, {byte_off}u + (_cr{t} + 0u) * 4u) : 0u, \
                                         (_cr{t} + 1u < {dwords}u) ? msl_rc_u32(root_args, {byte_off}u + (_cr{t} + 1u) * 4u) : 0u, \
                                         (_cr{t} + 2u < {dwords}u) ? msl_rc_u32(root_args, {byte_off}u + (_cr{t} + 2u) * 4u) : 0u, \
                                         (_cr{t} + 3u < {dwords}u) ? msl_rc_u32(root_args, {byte_off}u + (_cr{t} + 3u) * 4u) : 0u);"
                                    );
                                }
                            }
                            MslRootBind::RootPtr { byte_off } => {
                                let t = self.next_tmp();
                                let _ = writeln!(
                                    self.out,
                                    "{ind}ulong _ca{t} = *reinterpret_cast<constant ulong*>(root_args + {byte_off}u);"
                                );
                                let _ = writeln!(
                                    self.out,
                                    "{lhs} = (_ca{t} != 0ull) ? reinterpret_cast<constant uint4*>(_ca{t})[{erow}] : uint4(0u);"
                                );
                            }
                        }
                    }
                }
            }

            // --- RawBufferLoad (139) ---
            139 => {
                let h = self.handle_of(args[1])?.clone();
                let (ptr, sz, is_root) = self.emit_buf_ptr(args[1], &h, ind, false)?;
                let eidx = self.val_expr(args[2])?;
                let mask = self.const_u32(args[4]).unwrap_or(0xf);
                let mut align = args.get(5).and_then(|&v| self.const_u32(v)).unwrap_or(4);
                let is_f32 = fname.ends_with(".f32");
                let t = self.next_tmp();
                let boff_expr = if h.kind() == 12 {
                    let stride = h.stride();
                    let const_off = if self.is_undef(args[3]) { Some(0u32) } else { self.const_u32(args[3]) };
                    if let Some(co) = const_off {
                        if stride != 0 && stride % 16 == 0 && co % 16 == 0 {
                            align = align.max(16);
                        } else if stride != 0 && stride % 8 == 0 && co % 8 == 0 {
                            align = align.max(8);
                        }
                    }
                    let eoff = if self.is_undef(args[3]) { "0u".into() } else { self.val_expr(args[3])? };
                    format!("(({eidx}) * {stride}u + ({eoff}))")
                } else {
                    eidx
                };
                let _ = writeln!(self.out, "{ind}uint _bo{t} = {boff_expr};");
                let lhs = self.bind_lhs(id, mty, ind)?;
                let (v4_ty, s_ty, p2, p3, p4, z) = if is_f32 {
                    (
                        "float4",
                        "float",
                        if align >= 8 { "float2" } else { "packed_float2" },
                        "packed_float3",
                        if align >= 16 { "float4" } else { "packed_float4" },
                        "0.0f",
                    )
                } else {
                    (
                        "uint4",
                        "uint",
                        if align >= 8 { "uint2" } else { "packed_uint2" },
                        "packed_uint3",
                        if align >= 16 { "uint4" } else { "packed_uint4" },
                        "0u",
                    )
                };
                let check = |bytes: u32| -> String {
                    if is_root {
                        format!("({ptr} != 0ull)")
                    } else {
                        format!("({ptr} != 0ull && _bo{t} <= {sz} && ({sz} - _bo{t}) >= {bytes}u)")
                    }
                };
                match mask {
                    0x1 => {
                        let c = check(4);
                        let _ = writeln!(
                            self.out,
                            "{lhs} = {c} ? {v4_ty}(*reinterpret_cast<const device {s_ty}*>({ptr} + ulong(_bo{t})), {z}, {z}, {z}) : {v4_ty}({z});"
                        );
                    }
                    0x3 => {
                        let c = check(8);
                        let _ = writeln!(
                            self.out,
                            "{lhs} = {c} ? {v4_ty}({s_ty}2(*reinterpret_cast<const device {p2}*>({ptr} + ulong(_bo{t}))), {z}, {z}) : {v4_ty}({z});"
                        );
                    }
                    0x7 => {
                        let c = check(12);
                        let _ = writeln!(
                            self.out,
                            "{lhs} = {c} ? {v4_ty}({s_ty}3(*reinterpret_cast<const device {p3}*>({ptr} + ulong(_bo{t}))), {z}) : {v4_ty}({z});"
                        );
                    }
                    0xf => {
                        let c = check(16);
                        let _ = writeln!(
                            self.out,
                            "{lhs} = {c} ? {v4_ty}(*reinterpret_cast<const device {p4}*>({ptr} + ulong(_bo{t}))) : {v4_ty}({z});"
                        );
                    }
                    _ => {
                        let mut lanes = [String::new(), String::new(), String::new(), String::new()];
                        for k in 0..4u32 {
                            if (mask >> k) & 1 == 0 {
                                lanes[k as usize] = z.into();
                            } else {
                                let b = k * 4;
                                let cond = if is_root {
                                    format!("({ptr} != 0ull)")
                                } else {
                                    format!("({ptr} != 0ull && (ulong(_bo{t}) + {b}ull + 4ull) <= ulong({sz}))")
                                };
                                let rd = format!("*reinterpret_cast<const device {s_ty}*>({ptr} + ulong(_bo{t}) + {b}ull)");
                                lanes[k as usize] = format!("({cond} ? {rd} : {z})");
                            }
                        }
                        let _ = writeln!(
                            self.out,
                            "{lhs} = {v4_ty}({}, {}, {}, {});",
                            lanes[0], lanes[1], lanes[2], lanes[3]
                        );
                    }
                }
            }

            // --- RawBufferStore (140) ---
            140 => {
                let h = self.handle_of(args[1])?.clone();
                let (ptr, sz, is_root) = self.emit_buf_ptr(args[1], &h, ind, false)?;
                let eidx = self.val_expr(args[2])?;
                let mask = self.const_u32(args[8]).unwrap_or(0xf);
                let mut align = args.get(9).and_then(|&v| self.const_u32(v)).unwrap_or(4);
                let is_f32 = fname.ends_with(".f32");
                let t = self.next_tmp();
                let boff_expr = if h.kind() == 12 {
                    let stride = h.stride();
                    let const_off = if self.is_undef(args[3]) { Some(0u32) } else { self.const_u32(args[3]) };
                    if let Some(co) = const_off {
                        if stride != 0 && stride % 16 == 0 && co % 16 == 0 {
                            align = align.max(16);
                        } else if stride != 0 && stride % 8 == 0 && co % 8 == 0 {
                            align = align.max(8);
                        }
                    }
                    let eoff = if self.is_undef(args[3]) { "0u".into() } else { self.val_expr(args[3])? };
                    format!("(({eidx}) * {stride}u + ({eoff}))")
                } else {
                    eidx
                };
                let _ = writeln!(self.out, "{ind}uint _bo{t} = {boff_expr};");
                let (s_ty, p2, p3, p4) = if is_f32 {
                    (
                        "float",
                        if align >= 8 { "float2" } else { "packed_float2" },
                        "packed_float3",
                        if align >= 16 { "float4" } else { "packed_float4" },
                    )
                } else {
                    (
                        "uint",
                        if align >= 8 { "uint2" } else { "packed_uint2" },
                        "packed_uint3",
                        if align >= 16 { "uint4" } else { "packed_uint4" },
                    )
                };
                let check = |bytes: u32| -> String {
                    if is_root {
                        format!("({ptr} != 0ull)")
                    } else {
                        format!("({ptr} != 0ull && _bo{t} <= {sz} && ({sz} - _bo{t}) >= {bytes}u)")
                    }
                };
                match mask {
                    0x1 => {
                        let v0 = self.val_expr(args[4])?;
                        let c = check(4);
                        let _ = writeln!(self.out, "{ind}if {c} {{ *reinterpret_cast<device {s_ty}*>({ptr} + ulong(_bo{t})) = {v0}; }}");
                    }
                    0x3 => {
                        let (v0, v1) = (self.val_expr(args[4])?, self.val_expr(args[5])?);
                        let c = check(8);
                        let _ = writeln!(self.out, "{ind}if {c} {{ *reinterpret_cast<device {p2}*>({ptr} + ulong(_bo{t})) = {p2}({v0}, {v1}); }}");
                    }
                    0x7 => {
                        let (v0, v1, v2) = (self.val_expr(args[4])?, self.val_expr(args[5])?, self.val_expr(args[6])?);
                        let c = check(12);
                        let _ = writeln!(self.out, "{ind}if {c} {{ *reinterpret_cast<device {p3}*>({ptr} + ulong(_bo{t})) = {p3}({v0}, {v1}, {v2}); }}");
                    }
                    0xf => {
                        let (v0, v1, v2, v3) = (
                            self.val_expr(args[4])?,
                            self.val_expr(args[5])?,
                            self.val_expr(args[6])?,
                            self.val_expr(args[7])?,
                        );
                        let c = check(16);
                        let _ = writeln!(self.out, "{ind}if {c} {{ *reinterpret_cast<device {p4}*>({ptr} + ulong(_bo{t})) = {p4}({v0}, {v1}, {v2}, {v3}); }}");
                    }
                    _ => {
                        for k in 0..4u32 {
                            if (mask >> k) & 1 == 0 {
                                continue;
                            }
                            let ev = self.val_expr(args[4 + k as usize])?;
                            let b = k * 4;
                            let cond = if is_root {
                                format!("({ptr} != 0ull)")
                            } else {
                                format!("({ptr} != 0ull && (ulong(_bo{t}) + {b}ull + 4ull) <= ulong({sz}))")
                            };
                            let _ = writeln!(
                                self.out,
                                "{ind}if {cond} {{ *reinterpret_cast<device {s_ty}*>({ptr} + ulong(_bo{t}) + {b}ull) = {ev}; }}"
                            );
                        }
                    }
                }
            }

            // --- Typed BufferLoad (68) ---
            68 => {
                let h = self.handle_of(args[1])?.clone();
                let access = if h.is_uav() { "read_write" } else { "read" };
                let (tex, _, comp) = self.emit_tex_expr(&h, access, false)?;
                let eidx = self.val_expr(args[2])?;
                let is_f32 = fname.ends_with(".f32");
                let lhs = self.bind_lhs(id, mty, ind)?;
                let t = self.next_tmp();
                let elem = Self::tex_elem_type(comp);
                let _ = writeln!(self.out, "{ind}{elem}4 _tb{t} = {tex}.read({eidx});");
                if is_f32 {
                    let conv = if comp == 4 || comp == 5 {
                        format!("as_type<float4>(_tb{t})")
                    } else {
                        format!("_tb{t}")
                    };
                    let _ = writeln!(self.out, "{lhs} = {conv};");
                } else {
                    let conv = if comp == 4 {
                        format!("uint4(_tb{t})")
                    } else if comp == 5 {
                        format!("_tb{t}")
                    } else {
                        format!("as_type<uint4>(_tb{t})")
                    };
                    let _ = writeln!(self.out, "{lhs} = {conv};");
                }
            }

            // --- Typed BufferStore (69) ---
            69 => {
                let h = self.handle_of(args[1])?.clone();
                let (tex, _, comp) = self.emit_tex_expr(&h, "read_write", false)?;
                let eidx = self.val_expr(args[2])?;
                let v0 = self.val_expr(args[4])?;
                let v1 = self.val_expr(args[5])?;
                let v2 = self.val_expr(args[6])?;
                let v3 = self.val_expr(args[7])?;
                let is_f32 = fname.ends_with(".f32");
                let vec_expr = match (comp, is_f32) {
                    (5, false) => format!("uint4({v0}, {v1}, {v2}, {v3})"),
                    (4, false) => format!("int4(int({v0}), int({v1}), int({v2}), int({v3}))"),
                    (5, true) => format!("as_type<uint4>(float4({v0}, {v1}, {v2}, {v3}))"),
                    (4, true) => format!("as_type<int4>(float4({v0}, {v1}, {v2}, {v3}))"),
                    (_, true) => format!("float4({v0}, {v1}, {v2}, {v3})"),
                    (_, false) => format!("as_type<float4>(uint4({v0}, {v1}, {v2}, {v3}))"),
                };
                let _ = writeln!(self.out, "{ind}{tex}.write({vec_expr}, {eidx});");
            }

            // --- AtomicBinOp (78) ---
            78 => {
                let h = self.handle_of(args[1])?.clone();
                let aop = self.const_u32(args[2]).ok_or("atomic_op_non_const")?;
                let ev = self.val_expr(args[6])?;
                if matches!(h.kind(), 11 | 12) {
                    let (ptr, sz, is_root) = self.emit_buf_ptr(args[1], &h, ind, false)?;
                    let c0 = self.val_expr(args[3])?;
                    let boff = if h.kind() == 12 {
                        let stride = h.stride();
                        let c1 = if self.is_undef(args[4]) { "0u".into() } else { self.val_expr(args[4])? };
                        format!("(({c0}) * {stride}u + ({c1}))")
                    } else {
                        c0
                    };
                    let t = self.next_tmp();
                    let _ = writeln!(self.out, "{ind}uint _ao{t} = {boff};");
                    let cond = if is_root {
                        format!("({ptr} != 0ull)")
                    } else {
                        format!("({ptr} != 0ull && _ao{t} <= {sz} && ({sz} - _ao{t}) >= 4u)")
                    };
                    let addr = format!("({ptr} + ulong(_ao{t}))");
                    let call = match aop {
                        0 => format!("atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>({addr}), {ev}, memory_order_relaxed)"),
                        1 => format!("atomic_fetch_and_explicit(reinterpret_cast<device atomic_uint*>({addr}), {ev}, memory_order_relaxed)"),
                        2 => format!("atomic_fetch_or_explicit(reinterpret_cast<device atomic_uint*>({addr}), {ev}, memory_order_relaxed)"),
                        3 => format!("atomic_fetch_xor_explicit(reinterpret_cast<device atomic_uint*>({addr}), {ev}, memory_order_relaxed)"),
                        4 => format!("uint(atomic_fetch_min_explicit(reinterpret_cast<device atomic_int*>({addr}), int({ev}), memory_order_relaxed))"),
                        5 => format!("uint(atomic_fetch_max_explicit(reinterpret_cast<device atomic_int*>({addr}), int({ev}), memory_order_relaxed))"),
                        6 => format!("atomic_fetch_min_explicit(reinterpret_cast<device atomic_uint*>({addr}), {ev}, memory_order_relaxed)"),
                        7 => format!("atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint*>({addr}), {ev}, memory_order_relaxed)"),
                        8 => format!("atomic_exchange_explicit(reinterpret_cast<device atomic_uint*>({addr}), {ev}, memory_order_relaxed)"),
                        _ => return Err("atomic_binop_kind"),
                    };
                    let lhs = self.bind_lhs(id, mty, ind)?;
                    let _ = writeln!(self.out, "{lhs} = ({cond} ? {call} : 0u);");
                } else if matches!(h.kind(), 2 | 4 | 7) && matches!(h.comp_type(), 4 | 5) {
                    let comp = h.comp_type();
                    if (matches!(aop, 4 | 5) && comp != 4) || (matches!(aop, 6 | 7) && comp != 5) {
                        return Err("atomic_tex_sign_mismatch");
                    }
                    let (tex, kind, _) = self.emit_tex_expr(&h, "read_write", false)?;
                    let c0 = self.val_expr(args[3])?;
                    let c1 = self.val_expr(args[4])?;
                    let coord_args = match kind {
                        2 => format!("uint2({c0}, {c1})"),
                        4 => {
                            let c2 = self.val_expr(args[5])?;
                            format!("uint3({c0}, {c1}, {c2})")
                        }
                        7 => {
                            let c2 = self.val_expr(args[5])?;
                            format!("uint2({c0}, {c1}), {c2}")
                        }
                        _ => return Err("atomic_binop_tex"),
                    };
                    let (varg, wrap_l, wrap_r) = if comp == 4 {
                        (format!("int4(int({ev}), 0, 0, 0)"), "uint(", ")")
                    } else {
                        (format!("uint4({ev}, 0u, 0u, 0u)"), "", "")
                    };
                    let call = match aop {
                        0 => format!("{wrap_l}{tex}.atomic_fetch_add({coord_args}, {varg}).x{wrap_r}"),
                        1 => format!("{wrap_l}{tex}.atomic_fetch_and({coord_args}, {varg}).x{wrap_r}"),
                        2 => format!("{wrap_l}{tex}.atomic_fetch_or({coord_args}, {varg}).x{wrap_r}"),
                        3 => format!("{wrap_l}{tex}.atomic_fetch_xor({coord_args}, {varg}).x{wrap_r}"),
                        4 | 6 => format!("{wrap_l}{tex}.atomic_fetch_min({coord_args}, {varg}).x{wrap_r}"),
                        5 | 7 => format!("{wrap_l}{tex}.atomic_fetch_max({coord_args}, {varg}).x{wrap_r}"),
                        8 => format!("{wrap_l}{tex}.atomic_exchange({coord_args}, {varg}).x{wrap_r}"),
                        _ => return Err("atomic_binop_kind"),
                    };
                    let lhs = self.bind_lhs(id, mty, ind)?;
                    let _ = writeln!(self.out, "{lhs} = {call};");
                } else {
                    return Err("atomic_binop_tex");
                }
            }

            // --- AtomicCompareExchange (79) ---
            79 => {
                let h = self.handle_of(args[1])?.clone();
                if matches!(h.kind(), 11 | 12) {
                    let (ptr, sz, is_root) = self.emit_buf_ptr(args[1], &h, ind, false)?;
                    let c0 = self.val_expr(args[2])?;
                    let boff = if h.kind() == 12 {
                        let stride = h.stride();
                        let c1 = if self.is_undef(args[3]) { "0u".into() } else { self.val_expr(args[3])? };
                        format!("(({c0}) * {stride}u + ({c1}))")
                    } else {
                        c0
                    };
                    let ecmp = self.val_expr(args[5])?;
                    let enew = self.val_expr(args[6])?;
                    let t = self.next_tmp();
                    let _ = writeln!(self.out, "{ind}uint _ao{t} = {boff};");
                    let _ = writeln!(self.out, "{ind}uint _ae{t} = 0u;");
                    let cond = if is_root {
                        format!("({ptr} != 0ull)")
                    } else {
                        format!("({ptr} != 0ull && _ao{t} <= {sz} && ({sz} - _ao{t}) >= 4u)")
                    };
                    let _ = writeln!(self.out, "{ind}if {cond} {{");
                    let _ = writeln!(self.out, "{ind} _ae{t} = {ecmp};");
                    let _ = writeln!(
                        self.out,
                        "{ind} while (!atomic_compare_exchange_weak_explicit(reinterpret_cast<device atomic_uint*>({ptr} + ulong(_ao{t})), &_ae{t}, {enew}, memory_order_relaxed, memory_order_relaxed) && _ae{t} == {ecmp}) {{}}"
                    );
                    let _ = writeln!(self.out, "{ind}}}");
                    let lhs = self.bind_lhs(id, mty, ind)?;
                    let _ = writeln!(self.out, "{lhs} = _ae{t};");
                } else if matches!(h.kind(), 2 | 4 | 7) && matches!(h.comp_type(), 4 | 5) {
                    let comp = h.comp_type();
                    let (tex, kind, _) = self.emit_tex_expr(&h, "read_write", false)?;
                    let c0 = self.val_expr(args[2])?;
                    let c1 = self.val_expr(args[3])?;
                    let coord_args = match kind {
                        2 => format!("uint2({c0}, {c1})"),
                        4 => {
                            let c2 = self.val_expr(args[4])?;
                            format!("uint3({c0}, {c1}, {c2})")
                        }
                        7 => {
                            let c2 = self.val_expr(args[4])?;
                            format!("uint2({c0}, {c1}), {c2}")
                        }
                        _ => return Err("atomic_cas_tex"),
                    };
                    let ecmp = self.val_expr(args[5])?;
                    let enew = self.val_expr(args[6])?;
                    let t = self.next_tmp();
                    if comp == 4 {
                        let _ = writeln!(self.out, "{ind}int4 _ae{t} = int4(int({ecmp}), 0, 0, 0);");
                        let _ = writeln!(
                            self.out,
                            "{ind}while (!{tex}.atomic_compare_exchange_weak({coord_args}, &_ae{t}, int4(int({enew}), 0, 0, 0)) && _ae{t}.x == int({ecmp})) {{}}"
                        );
                        let lhs = self.bind_lhs(id, mty, ind)?;
                        let _ = writeln!(self.out, "{lhs} = uint(_ae{t}.x);");
                    } else {
                        let _ = writeln!(self.out, "{ind}uint4 _ae{t} = uint4({ecmp}, 0u, 0u, 0u);");
                        let _ = writeln!(
                            self.out,
                            "{ind}while (!{tex}.atomic_compare_exchange_weak({coord_args}, &_ae{t}, uint4({enew}, 0u, 0u, 0u)) && _ae{t}.x == {ecmp}) {{}}"
                        );
                        let lhs = self.bind_lhs(id, mty, ind)?;
                        let _ = writeln!(self.out, "{lhs} = _ae{t}.x;");
                    }
                } else {
                    return Err("atomic_cas_tex");
                }
            }

            // --- TextureLoad (66) ---
            66 => {
                // args: [66, handle, mip/sample, c0, c1, c2, off0, off1, off2]
                let h = self.handle_of(args[1])?.clone();
                let access = if h.is_uav() { "read_write" } else { "read" };
                let (tex, kind, comp) = self.emit_tex_expr(&h, access, false)?;
                let mip = if self.is_undef(args[2]) { None } else { Some(self.val_expr(args[2])?) };
                let mut c0 = self.val_expr(args[3])?;
                let mut c1 = if self.is_undef(args[4]) { "0u".into() } else { self.val_expr(args[4])? };
                let mut c2 = if self.is_undef(args[5]) { "0u".into() } else { self.val_expr(args[5])? };
                if !self.is_undef(args[6]) {
                    let o0 = self.val_expr(args[6])?;
                    c0 = format!("uint(int({c0}) + int({o0}))");
                }
                if !self.is_undef(args[7]) {
                    let o1 = self.val_expr(args[7])?;
                    c1 = format!("uint(int({c1}) + int({o1}))");
                }
                if !self.is_undef(args[8]) {
                    let o2 = self.val_expr(args[8])?;
                    c2 = format!("uint(int({c2}) + int({o2}))");
                }
                let call = match kind {
                    1 => format!("{tex}.read({c0})"),
                    2 => match mip {
                        Some(m) if !h.is_uav() => format!("{tex}.read(uint2({c0}, {c1}), {m})"),
                        _ => format!("{tex}.read(uint2({c0}, {c1}))"),
                    },
                    3 => {
                        let s = mip.unwrap_or_else(|| "0u".into());
                        format!("{tex}.read(uint2({c0}, {c1}), {s})")
                    }
                    4 => match mip {
                        Some(m) if !h.is_uav() => format!("{tex}.read(uint3({c0}, {c1}, {c2}), {m})"),
                        _ => format!("{tex}.read(uint3({c0}, {c1}, {c2}))"),
                    },
                    6 => format!("{tex}.read({c0}, {c1})"),
                    7 => match mip {
                        Some(m) if !h.is_uav() => format!("{tex}.read(uint2({c0}, {c1}), {c2}, {m})"),
                        _ => format!("{tex}.read(uint2({c0}, {c1}), {c2})"),
                    },
                    8 => {
                        let s = mip.unwrap_or_else(|| "0u".into());
                        format!("{tex}.read(uint2({c0}, {c1}), {c2}, {s})")
                    }
                    _ => return Err("tex_load_kind"),
                };
                let is_f32 = fname.ends_with(".f32");
                let lhs = self.bind_lhs(id, mty, ind)?;
                let t = self.next_tmp();
                let elem = Self::tex_elem_type(comp);
                let _ = writeln!(self.out, "{ind}{elem}4 _tl{t} = {call};");
                if is_f32 {
                    let conv = if comp == 4 || comp == 5 { format!("as_type<float4>(_tl{t})") } else { format!("_tl{t}") };
                    let _ = writeln!(self.out, "{lhs} = {conv};");
                } else {
                    let conv = if comp == 4 {
                        format!("uint4(_tl{t})")
                    } else if comp == 5 {
                        format!("_tl{t}")
                    } else {
                        format!("as_type<uint4>(_tl{t})")
                    };
                    let _ = writeln!(self.out, "{lhs} = {conv};");
                }
            }

            // --- TextureStore (67) ---
            67 => {
                // args: [67, handle, c0, c1, c2, v0, v1, v2, v3, mask]
                let h = self.handle_of(args[1])?.clone();
                let (tex, kind, comp) = self.emit_tex_expr(&h, "read_write", false)?;
                let c0 = self.val_expr(args[2])?;
                let c1 = if self.is_undef(args[3]) { "0u".into() } else { self.val_expr(args[3])? };
                let c2 = if self.is_undef(args[4]) { "0u".into() } else { self.val_expr(args[4])? };
                let v0 = self.val_expr(args[5])?;
                let v1 = self.val_expr(args[6])?;
                let v2 = self.val_expr(args[7])?;
                let v3 = self.val_expr(args[8])?;
                let is_f32 = fname.ends_with(".f32");
                let vec_expr = match (comp, is_f32) {
                    (5, false) => format!("uint4({v0}, {v1}, {v2}, {v3})"),
                    (4, false) => format!("int4(int({v0}), int({v1}), int({v2}), int({v3}))"),
                    (5, true) => format!("as_type<uint4>(float4({v0}, {v1}, {v2}, {v3}))"),
                    (4, true) => format!("as_type<int4>(float4({v0}, {v1}, {v2}, {v3}))"),
                    (_, true) => format!("float4({v0}, {v1}, {v2}, {v3})"),
                    (_, false) => format!("as_type<float4>(uint4({v0}, {v1}, {v2}, {v3}))"),
                };
                match kind {
                    1 => writeln!(self.out, "{ind}{tex}.write({vec_expr}, {c0});").unwrap(),
                    2 => writeln!(self.out, "{ind}{tex}.write({vec_expr}, uint2({c0}, {c1}));").unwrap(),
                    4 => writeln!(self.out, "{ind}{tex}.write({vec_expr}, uint3({c0}, {c1}, {c2}));").unwrap(),
                    6 => writeln!(self.out, "{ind}{tex}.write({vec_expr}, {c0}, {c1});").unwrap(),
                    7 => writeln!(self.out, "{ind}{tex}.write({vec_expr}, uint2({c0}, {c1}), {c2});").unwrap(),
                    _ => return Err("tex_store_kind"),
                }
            }

            // --- Helper lane (always false in compute) ---
            221 => self.emit_simple(id, MslTy::Bool, ind, "false".into())?,

            // --- Sample / SampleBias (in compute, explicit level(0.0f) / bias, optional clamp) ---
            60 | 61 => {
                // args: [60/61, tex_h, samp_h, c0, c1, c2, c3, off0, off1, off2, (bias if 61), clamp]
                let clamp_arg = if opcode == 61 { args.get(11) } else { args.get(10) };
                let h = self.handle_of(args[1])?.clone();
                let sh = self.handle_of(args[2])?.clone();
                let (tex, kind, _) = self.emit_tex_expr(&h, "sample", false)?;
                let samp = self.emit_sampler_expr(&sh)?;
                let c0 = self.val_expr(args[3])?;
                let c1 = if self.is_undef(args[4]) { "0.0f".into() } else { self.val_expr(args[4])? };
                let c2 = if self.is_undef(args[5]) { "0.0f".into() } else { self.val_expr(args[5])? };
                let c3 = if self.is_undef(args[6]) { "0.0f".into() } else { self.val_expr(args[6])? };
                let base_lod = if opcode == 61 && !self.is_undef(args[10]) {
                    self.val_expr(args[10])?
                } else {
                    "0.0f".into()
                };
                let lod = if let Some(&cl_v) = clamp_arg
                    && !self.is_undef(cl_v)
                {
                    format!("fmax({base_lod}, {})", self.val_expr(cl_v)?)
                } else {
                    base_lod
                };
                let has_off = !self.is_undef(args[7]) || !self.is_undef(args[8]) || !self.is_undef(args[9]);
                let o0 = if self.is_undef(args[7]) { "0".into() } else { format!("int({})", self.val_expr(args[7])?) };
                let o1 = if self.is_undef(args[8]) { "0".into() } else { format!("int({})", self.val_expr(args[8])?) };
                let o2 = if self.is_undef(args[9]) { "0".into() } else { format!("int({})", self.val_expr(args[9])?) };
                let call = match (kind, has_off) {
                    (1, _) => format!("{tex}.sample({samp}, {c0})"),
                    (2, false) => format!("{tex}.sample({samp}, float2({c0}, {c1}), level({lod}))"),
                    (2, true) => format!("{tex}.sample({samp}, float2({c0}, {c1}), level({lod}), int2({o0}, {o1}))"),
                    (4, false) => format!("{tex}.sample({samp}, float3({c0}, {c1}, {c2}), level({lod}))"),
                    (4, true) => format!("{tex}.sample({samp}, float3({c0}, {c1}, {c2}), level({lod}), int3({o0}, {o1}, {o2}))"),
                    (5, _) => format!("{tex}.sample({samp}, float3({c0}, {c1}, {c2}), level({lod}))"),
                    (6, _) => format!("{tex}.sample({samp}, {c0}, uint(max(0, int(rint({c1})))))"),
                    (7, false) => format!("{tex}.sample({samp}, float2({c0}, {c1}), uint(max(0, int(rint({c2})))), level({lod}))"),
                    (7, true) => format!("{tex}.sample({samp}, float2({c0}, {c1}), uint(max(0, int(rint({c2})))), level({lod}), int2({o0}, {o1}))"),
                    (9, _) => format!("{tex}.sample({samp}, float3({c0}, {c1}, {c2}), uint(max(0, int(rint({c3})))), level({lod}))"),
                    _ => return Err("sample_kind"),
                };
                let lhs = self.bind_lhs(id, MslTy::F32x4S, ind)?;
                let _ = writeln!(self.out, "{lhs} = {call};");
            }

            // --- SampleLevel (62) ---
            62 => {
                // args: [62, tex_h, samp_h, c0, c1, c2, c3, off0, off1, off2, lod]
                let h = self.handle_of(args[1])?.clone();
                let sh = self.handle_of(args[2])?.clone();
                let (tex, kind, _) = self.emit_tex_expr(&h, "sample", false)?;
                let samp = self.emit_sampler_expr(&sh)?;
                let c0 = self.val_expr(args[3])?;
                let c1 = if self.is_undef(args[4]) { "0.0f".into() } else { self.val_expr(args[4])? };
                let c2 = if self.is_undef(args[5]) { "0.0f".into() } else { self.val_expr(args[5])? };
                let c3 = if self.is_undef(args[6]) { "0.0f".into() } else { self.val_expr(args[6])? };
                let lod = self.val_expr(args[10])?;
                let has_off = !self.is_undef(args[7]) || !self.is_undef(args[8]) || !self.is_undef(args[9]);
                let o0 = if self.is_undef(args[7]) { "0".into() } else { format!("int({})", self.val_expr(args[7])?) };
                let o1 = if self.is_undef(args[8]) { "0".into() } else { format!("int({})", self.val_expr(args[8])?) };
                let o2 = if self.is_undef(args[9]) { "0".into() } else { format!("int({})", self.val_expr(args[9])?) };
                let call = match (kind, has_off) {
                    (1, false) => format!("{tex}.sample({samp}, {c0})"),
                    (1, true) => format!("{tex}.sample({samp}, {c0})"),
                    (2, false) => format!("{tex}.sample({samp}, float2({c0}, {c1}), level({lod}))"),
                    (2, true) => format!("{tex}.sample({samp}, float2({c0}, {c1}), level({lod}), int2({o0}, {o1}))"),
                    (4, false) => format!("{tex}.sample({samp}, float3({c0}, {c1}, {c2}), level({lod}))"),
                    (4, true) => format!("{tex}.sample({samp}, float3({c0}, {c1}, {c2}), level({lod}), int3({o0}, {o1}, {o2}))"),
                    (5, _) => format!("{tex}.sample({samp}, float3({c0}, {c1}, {c2}), level({lod}))"),
                    (6, _) => format!("{tex}.sample({samp}, {c0}, uint(max(0, int(rint({c1})))))"),
                    (7, false) => format!("{tex}.sample({samp}, float2({c0}, {c1}), uint(max(0, int(rint({c2})))), level({lod}))"),
                    (7, true) => format!("{tex}.sample({samp}, float2({c0}, {c1}), uint(max(0, int(rint({c2})))), level({lod}), int2({o0}, {o1}))"),
                    (9, _) => format!("{tex}.sample({samp}, float3({c0}, {c1}, {c2}), uint(max(0, int(rint({c3})))), level({lod}))"),
                    _ => return Err("sample_level_kind"),
                };
                let lhs = self.bind_lhs(id, MslTy::F32x4S, ind)?;
                let _ = writeln!(self.out, "{lhs} = {call};");
            }

            // --- SampleGrad (63) ---
            63 => {
                // args: [63, tex_h, samp_h, c0, c1, c2, c3, o0, o1, o2, ddx0, ddx1, ddx2, ddy0, ddy1, ddy2, clamp]
                let h = self.handle_of(args[1])?.clone();
                let sh = self.handle_of(args[2])?.clone();
                let (tex, kind, _) = self.emit_tex_expr(&h, "sample", false)?;
                let samp = self.emit_sampler_expr(&sh)?;
                let c0 = self.val_expr(args[3])?;
                let c1 = if self.is_undef(args[4]) { "0.0f".into() } else { self.val_expr(args[4])? };
                let c2 = if self.is_undef(args[5]) { "0.0f".into() } else { self.val_expr(args[5])? };
                let c3 = if self.is_undef(args[6]) { "0.0f".into() } else { self.val_expr(args[6])? };
                let dx0 = self.val_expr(args[10])?;
                let dx1 = if self.is_undef(args[11]) { "0.0f".into() } else { self.val_expr(args[11])? };
                let dx2 = if self.is_undef(args[12]) { "0.0f".into() } else { self.val_expr(args[12])? };
                let dy0 = self.val_expr(args[13])?;
                let dy1 = if self.is_undef(args[14]) { "0.0f".into() } else { self.val_expr(args[14])? };
                let dy2 = if self.is_undef(args[15]) { "0.0f".into() } else { self.val_expr(args[15])? };
                let has_off = !self.is_undef(args[7]) || !self.is_undef(args[8]) || !self.is_undef(args[9]);
                let off_const = |v: V| -> Result<i64, &'static str> {
                    if self.is_undef(v) {
                        Ok(0)
                    } else {
                        self.const_i64(v).ok_or("sample_grad_dyn_off")
                    }
                };
                let (o0, o1, o2) = if has_off {
                    (off_const(args[7])?, off_const(args[8])?, off_const(args[9])?)
                } else {
                    (0, 0, 0)
                };
                let clamp_suffix = if args.get(16).is_some_and(|&v| !self.is_undef(v)) {
                    format!(", min_lod_clamp({})", self.val_expr(args[16])?)
                } else {
                    String::new()
                };
                let off2_suffix = if has_off { format!(", int2({o0}, {o1})") } else { String::new() };
                let off3_suffix = if has_off { format!(", int3({o0}, {o1}, {o2})") } else { String::new() };
                let call = match kind {
                    2 => format!("{tex}.sample({samp}, float2({c0}, {c1}), gradient2d(float2({dx0}, {dx1}), float2({dy0}, {dy1})){clamp_suffix}{off2_suffix})"),
                    4 => format!("{tex}.sample({samp}, float3({c0}, {c1}, {c2}), gradient3d(float3({dx0}, {dx1}, {dx2}), float3({dy0}, {dy1}, {dy2})){clamp_suffix}{off3_suffix})"),
                    5 if !has_off => format!("{tex}.sample({samp}, float3({c0}, {c1}, {c2}), gradientcube(float3({dx0}, {dx1}, {dx2}), float3({dy0}, {dy1}, {dy2})){clamp_suffix})"),
                    7 => format!("{tex}.sample({samp}, float2({c0}, {c1}), uint(max(0, int(rint({c2})))), gradient2d(float2({dx0}, {dx1}), float2({dy0}, {dy1})){clamp_suffix}{off2_suffix})"),
                    9 if !has_off => format!("{tex}.sample({samp}, float3({c0}, {c1}, {c2}), uint(max(0, int(rint({c3})))), gradientcube(float3({dx0}, {dx1}, {dx2}), float3({dy0}, {dy1}, {dy2})){clamp_suffix})"),
                    _ => return Err("sample_grad_kind"),
                };
                let lhs = self.bind_lhs(id, MslTy::F32x4S, ind)?;
                let _ = writeln!(self.out, "{lhs} = {call};");
            }

            // --- SampleCmpLevelZero (65) ---
            65 => {
                // args: [65, tex_h, samp_h, c0, c1, c2, c3, o0, o1, o2, cmp_val]
                let h = self.handle_of(args[1])?.clone();
                let sh = self.handle_of(args[2])?.clone();
                let (tex, kind, _) = self.emit_tex_expr(&h, "sample", true)?;
                let samp = self.emit_sampler_expr(&sh)?;
                let c0 = self.val_expr(args[3])?;
                let c1 = if self.is_undef(args[4]) { "0.0f".into() } else { self.val_expr(args[4])? };
                let c2 = if self.is_undef(args[5]) { "0.0f".into() } else { self.val_expr(args[5])? };
                let c3 = if self.is_undef(args[6]) { "0.0f".into() } else { self.val_expr(args[6])? };
                let rval = self.val_expr(args[10])?;
                let has_off = !self.is_undef(args[7]) || !self.is_undef(args[8]) || !self.is_undef(args[9]);
                let o0 = if self.is_undef(args[7]) { "0".into() } else { format!("int({})", self.val_expr(args[7])?) };
                let o1 = if self.is_undef(args[8]) { "0".into() } else { format!("int({})", self.val_expr(args[8])?) };
                let call = match (kind, has_off) {
                    (2, false) => format!("{tex}.sample_compare({samp}, float2({c0}, {c1}), {rval}, level(0.0f))"),
                    (2, true) => format!("{tex}.sample_compare({samp}, float2({c0}, {c1}), {rval}, level(0.0f), int2({o0}, {o1}))"),
                    (5, false) => format!("{tex}.sample_compare({samp}, float3({c0}, {c1}, {c2}), {rval}, level(0.0f))"),
                    (7, false) => format!("{tex}.sample_compare({samp}, float2({c0}, {c1}), uint(max(0, int(rint({c2})))), {rval}, level(0.0f))"),
                    (7, true) => format!("{tex}.sample_compare({samp}, float2({c0}, {c1}), uint(max(0, int(rint({c2})))), {rval}, level(0.0f), int2({o0}, {o1}))"),
                    (9, false) => format!("{tex}.sample_compare({samp}, float3({c0}, {c1}, {c2}), uint(max(0, int(rint({c3})))), {rval}, level(0.0f))"),
                    _ => return Err("sample_cmp_kind"),
                };
                let lhs = self.bind_lhs(id, MslTy::F32x4S, ind)?;
                let _ = writeln!(self.out, "{lhs} = float4({call}, 0.0f, 0.0f, 0.0f);");
            }

            // --- TextureGather (73) ---
            73 => {
                // args: [73, tex_h, samp_h, c0, c1, c2, c3, off0, off1, channel]
                let h = self.handle_of(args[1])?.clone();
                let sh = self.handle_of(args[2])?.clone();
                let (tex, kind, comp_ty) = self.emit_tex_expr(&h, "sample", false)?;
                let samp = self.emit_sampler_expr(&sh)?;
                let c0 = self.val_expr(args[3])?;
                let c1 = if self.is_undef(args[4]) { "0.0f".into() } else { self.val_expr(args[4])? };
                let c2 = if self.is_undef(args[5]) { "0.0f".into() } else { self.val_expr(args[5])? };
                let chan = self.const_u32(args[9]).unwrap_or(0);
                let comp = ["component::x", "component::y", "component::z", "component::w"]
                    .get(chan as usize)
                    .ok_or("gather_comp")?;
                let has_off = !self.is_undef(args[7]) || !self.is_undef(args[8]);
                let o0 = if self.is_undef(args[7]) { "0".into() } else { format!("int({})", self.val_expr(args[7])?) };
                let o1 = if self.is_undef(args[8]) { "0".into() } else { format!("int({})", self.val_expr(args[8])?) };
                let call = match (kind, has_off) {
                    (2, false) => format!("{tex}.gather({samp}, float2({c0}, {c1}), int2(0, 0), {comp})"),
                    (2, true) => format!("{tex}.gather({samp}, float2({c0}, {c1}), int2({o0}, {o1}), {comp})"),
                    (7, false) => format!("{tex}.gather({samp}, float2({c0}, {c1}), uint(max(0, int(rint({c2})))), int2(0, 0), {comp})"),
                    (7, true) => format!("{tex}.gather({samp}, float2({c0}, {c1}), uint(max(0, int(rint({c2})))), int2({o0}, {o1}), {comp})"),
                    (5, false) => format!("{tex}.gather({samp}, float3({c0}, {c1}, {c2}), {comp})"),
                    _ => return Err("gather_kind"),
                };
                let is_f32 = fname.ends_with(".f32");
                let lhs = self.bind_lhs(id, mty, ind)?;
                let t = self.next_tmp();
                let elem = Self::tex_elem_type(comp_ty);
                let _ = writeln!(self.out, "{ind}{elem}4 _tg{t} = {call};");
                if is_f32 {
                    let conv = if comp_ty == 4 || comp_ty == 5 {
                        format!("as_type<float4>(_tg{t})")
                    } else {
                        format!("_tg{t}")
                    };
                    let _ = writeln!(self.out, "{lhs} = {conv};");
                } else {
                    let conv = if comp_ty == 4 {
                        format!("uint4(_tg{t})")
                    } else if comp_ty == 5 {
                        format!("_tg{t}")
                    } else {
                        format!("as_type<uint4>(_tg{t})")
                    };
                    let _ = writeln!(self.out, "{lhs} = {conv};");
                }
            }

            // --- GetDimensions (72) ---
            72 => {
                let h = self.handle_of(args[1])?.clone();
                let lhs = self.bind_lhs(id, MslTy::U32x4, ind)?;
                if matches!(h.kind(), 11 | 12) {
                    let (_, sz, _) = self.emit_buf_ptr(args[1], &h, ind, true)?;
                    let cnt = if h.kind() == 12 && h.stride() > 0 {
                        format!("({sz} / {}u)", h.stride())
                    } else {
                        sz
                    };
                    let _ = writeln!(self.out, "{lhs} = uint4({cnt}, 0u, 0u, 0u);");
                } else {
                    let access = if h.is_uav() { "read_write" } else { "read" };
                    let (tex, kind, _) = self.emit_tex_expr(&h, access, false)?;
                    let mip = if self.is_undef(args[2]) { "0u".into() } else { self.val_expr(args[2])? };
                    let expr = match kind {
                        10 => format!("uint4({tex}.get_width(), 0u, 0u, 0u)"),
                        1 => format!("uint4({tex}.get_width(), 0u, 0u, 1u)"),
                        2 => format!("uint4({tex}.get_width({mip}), {tex}.get_height({mip}), 0u, {tex}.get_num_mip_levels())"),
                        3 => format!("uint4({tex}.get_width(), {tex}.get_height(), 0u, {tex}.get_num_samples())"),
                        4 => format!("uint4({tex}.get_width({mip}), {tex}.get_height({mip}), {tex}.get_depth({mip}), {tex}.get_num_mip_levels())"),
                        5 => format!("uint4({tex}.get_width({mip}), {tex}.get_height({mip}), 0u, {tex}.get_num_mip_levels())"),
                        6 => format!("uint4({tex}.get_width(), {tex}.get_array_size(), 0u, 1u)"),
                        7 => format!("uint4({tex}.get_width({mip}), {tex}.get_height({mip}), {tex}.get_array_size(), {tex}.get_num_mip_levels())"),
                        8 => format!("uint4({tex}.get_width(), {tex}.get_height(), {tex}.get_array_size(), {tex}.get_num_samples())"),
                        9 => format!("uint4({tex}.get_width({mip}), {tex}.get_height({mip}), {tex}.get_array_size(), {tex}.get_num_mip_levels())"),
                        _ => return Err("get_dims_kind"),
                    };
                    let _ = writeln!(self.out, "{lhs} = {expr};");
                }
            }

            // --- Inline Hardware RayQuery (178..215) ---
            178 => {}
            179 => {
                // dx.op.rayQuery_TraceRayInline(179, rq, handle, dyn_flags, mask, ox, oy, oz, tmin, dx, dy, dz, tmax)
                if args.len() < 13 {
                    return Err("rq_trace_args");
                }
                let (rq_id, static_flags, stateless) = self.rq_of(args[1])?;
                let h = self.handle_of(args[2])?.clone();
                if h.kind() != 16 {
                    return Err("rq_handle_not_rtas");
                }
                let (ptr, _, _) = self.emit_buf_ptr(args[2], &h, ind, false)?;
                let dyn_flags = self.val_expr(args[3])?;
                let mask = self.val_expr(args[4])?;
                let ox = self.val_expr(args[5])?;
                let oy = self.val_expr(args[6])?;
                let oz = self.val_expr(args[7])?;
                let tmin = self.val_expr(args[8])?;
                let dx = self.val_expr(args[9])?;
                let dy = self.val_expr(args[10])?;
                let dz = self.val_expr(args[11])?;
                let tmax = self.val_expr(args[12])?;
                let _ = writeln!(self.out, "{ind}_rqh{rq_id} = reinterpret_cast<const device MslAsHeader *>({ptr});");
                if stateless {
                    let _ = writeln!(
                        self.out,
                        "{ind}if (_rqh{rq_id} != nullptr) {{ _rqr{rq_id} = msl_ray_intersect(_rqh{rq_id}, ray(float3({ox}, {oy}, {oz}), float3({dx}, {dy}, {dz}), {tmin}, {tmax}), {mask}, {static_flags}u | ({dyn_flags})); }}"
                    );
                } else {
                    let _ = writeln!(
                        self.out,
                        "{ind}if (_rqh{rq_id} != nullptr) {{ _rq{rq_id}.reset(ray(float3({ox}, {oy}, {oz}), float3({dx}, {dy}, {dz}), {tmin}, {tmax}), _rqh{rq_id}->as, {mask}, msl_ray_params({static_flags}u | ({dyn_flags}))); }}"
                    );
                }
            }
            180 => {
                let (rq_id, _, stateless) = self.rq_of(args[1])?;
                let expr = if stateless {
                    "false".to_string()
                } else {
                    format!("(_rqh{rq_id} != nullptr && _rq{rq_id}.next())")
                };
                self.emit_simple(id, MslTy::Bool, ind, expr)?;
            }
            181 => {
                let (rq_id, _, _) = self.rq_of(args[1])?;
                let _ = writeln!(self.out, "{ind}if (_rqh{rq_id} != nullptr) {{ _rq{rq_id}.abort(); }}");
            }
            182 => {
                let (rq_id, _, _) = self.rq_of(args[1])?;
                let _ = writeln!(
                    self.out,
                    "{ind}if (_rqh{rq_id} != nullptr) {{ _rq{rq_id}.commit_triangle_intersection(); }}"
                );
            }
            184 => {
                let (rq_id, _, stateless) = self.rq_of(args[1])?;
                let hit = if stateless {
                    format!("(_rqh{rq_id} != nullptr && _rqr{rq_id}.type == intersection_type::triangle)")
                } else {
                    format!("(_rqh{rq_id} != nullptr && _rq{rq_id}.get_committed_intersection_type() == intersection_type::triangle)")
                };
                self.emit_simple(id, MslTy::U32, ind, format!("({hit} ? 1u : 0u)"))?;
            }
            185 => {
                let (rq_id, _, _) = self.rq_of(args[1])?;
                self.emit_simple(
                    id,
                    MslTy::U32,
                    ind,
                    format!(
                        "((_rqh{rq_id} != nullptr && _rq{rq_id}.get_candidate_intersection_type() == intersection_type::triangle) ? 0u : 1u)"
                    ),
                )?;
            }
            191 => {
                let (rq_id, _, _) = self.rq_of(args[1])?;
                self.emit_simple(id, MslTy::Bool, ind, format!("_rq{rq_id}.is_candidate_triangle_front_facing()"))?;
            }
            192 => {
                let (rq_id, _, stateless) = self.rq_of(args[1])?;
                let expr = if stateless {
                    format!("_rqr{rq_id}.triangle_front_facing")
                } else {
                    format!("_rq{rq_id}.is_committed_triangle_front_facing()")
                };
                self.emit_simple(id, MslTy::Bool, ind, expr)?;
            }
            193 | 194 => {
                let (rq_id, _, stateless) = self.rq_of(args[1])?;
                let comp = self.const_u32(args[2]).ok_or("rq_bary_comp")?;
                let axis = match comp {
                    0 => "x",
                    1 => "y",
                    _ => return Err("rq_bary_comp_oob"),
                };
                let expr = if opcode == 194 && stateless {
                    format!("_rqr{rq_id}.triangle_barycentric_coord.{axis}")
                } else {
                    let method = if opcode == 194 {
                        "get_committed_triangle_barycentric_coord"
                    } else {
                        "get_candidate_triangle_barycentric_coord"
                    };
                    format!("_rq{rq_id}.{method}().{axis}")
                };
                self.emit_simple(id, MslTy::F32, ind, expr)?;
            }
            199 => {
                let (rq_id, _, _) = self.rq_of(args[1])?;
                self.emit_simple(id, MslTy::F32, ind, format!("_rq{rq_id}.get_candidate_triangle_distance()"))?;
            }
            200 => {
                let (rq_id, _, stateless) = self.rq_of(args[1])?;
                let expr = if stateless {
                    format!("_rqr{rq_id}.distance")
                } else {
                    format!("_rq{rq_id}.get_committed_distance()")
                };
                self.emit_simple(id, MslTy::F32, ind, expr)?;
            }
            201 => {
                let (rq_id, _, _) = self.rq_of(args[1])?;
                self.emit_simple(id, MslTy::U32, ind, format!("_rq{rq_id}.get_candidate_instance_id()"))?;
            }
            202 => {
                let (rq_id, _, _) = self.rq_of(args[1])?;
                self.emit_simple(id, MslTy::U32, ind, format!("_rq{rq_id}.get_candidate_user_instance_id()"))?;
            }
            203 => {
                let (rq_id, _, _) = self.rq_of(args[1])?;
                self.emit_simple(id, MslTy::U32, ind, format!("_rq{rq_id}.get_candidate_geometry_id()"))?;
            }
            204 => {
                let (rq_id, _, _) = self.rq_of(args[1])?;
                self.emit_simple(id, MslTy::U32, ind, format!("_rq{rq_id}.get_candidate_primitive_id()"))?;
            }
            207 => {
                let (rq_id, _, stateless) = self.rq_of(args[1])?;
                let expr = if stateless {
                    format!("_rqr{rq_id}.instance_id")
                } else {
                    format!("_rq{rq_id}.get_committed_instance_id()")
                };
                self.emit_simple(id, MslTy::U32, ind, expr)?;
            }
            208 => {
                let (rq_id, _, stateless) = self.rq_of(args[1])?;
                let expr = if stateless {
                    format!("_rqr{rq_id}.user_instance_id")
                } else {
                    format!("_rq{rq_id}.get_committed_user_instance_id()")
                };
                self.emit_simple(id, MslTy::U32, ind, expr)?;
            }
            209 => {
                let (rq_id, _, stateless) = self.rq_of(args[1])?;
                let expr = if stateless {
                    format!("_rqr{rq_id}.geometry_id")
                } else {
                    format!("_rq{rq_id}.get_committed_geometry_id()")
                };
                self.emit_simple(id, MslTy::U32, ind, expr)?;
            }
            210 => {
                let (rq_id, _, stateless) = self.rq_of(args[1])?;
                let expr = if stateless {
                    format!("_rqr{rq_id}.primitive_id")
                } else {
                    format!("_rq{rq_id}.get_committed_primitive_id()")
                };
                self.emit_simple(id, MslTy::U32, ind, expr)?;
            }
            214 => {
                let (rq_id, _, _) = self.rq_of(args[1])?;
                self.emit_simple(
                    id,
                    MslTy::U32,
                    ind,
                    format!("msl_rq_contrib(_rqh{rq_id}, _rq{rq_id}.get_candidate_instance_id())"),
                )?;
            }
            215 => {
                let (rq_id, _, stateless) = self.rq_of(args[1])?;
                let inst_id = if stateless {
                    format!("_rqr{rq_id}.instance_id")
                } else {
                    format!("_rq{rq_id}.get_committed_instance_id()")
                };
                self.emit_simple(
                    id,
                    MslTy::U32,
                    ind,
                    format!("msl_rq_contrib(_rqh{rq_id}, {inst_id})"),
                )?;
            }

            _ => return Err("unsupported_dx_op"),
        }
        Ok(())
    }

    fn emit_simple(&mut self, id: u32, mty: MslTy, ind: &str, expr: String) -> Result<(), &'static str> {
        let lhs = self.bind_lhs(id, mty, ind)?;
        let _ = writeln!(self.out, "{lhs} = {expr};");
        Ok(())
    }
}

/// Dominator, post-dominator, and natural-loop analysis for structured MSL CFG emission.
struct CfgInfo {
    /// Immediate post-dominator of each RPO block (`None` = virtual exit).
    /// `None` if some block cannot reach a return (handled by `emit_reducible_region`).
    ipdom: Option<Vec<Option<usize>>>,
    /// Forward/back successors of each RPO block.
    succs: Vec<Vec<usize>>,
    /// Natural loop body (set of RPO indices) keyed by loop header RPO index.
    loop_bodies: HashMap<usize, HashSet<usize>>,
    /// Distinct exit blocks (RPO indices) of each natural loop.
    loop_exits: HashMap<usize, Vec<usize>>,
}

impl CfgInfo {
    fn build(m: &Module, rpo: &[usize], block_id: &HashMap<usize, usize>) -> Result<Self, &'static str> {
        let n = rpo.len();
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, &orig_b) in rpo.iter().enumerate() {
            if let Some(term) = m.blocks[orig_b].term {
                match term {
                    Term::Br(t) => {
                        let ti = block_id[&t];
                        succs[i].push(ti);
                        preds[ti].push(i);
                    }
                    Term::CondBr(_, t, f) => {
                        let ti = block_id[&t];
                        let fi = block_id[&f];
                        succs[i].push(ti);
                        preds[ti].push(i);
                        if fi != ti {
                            succs[i].push(fi);
                            preds[fi].push(i);
                        }
                    }
                    Term::Ret => {}
                }
            }
        }

        // 1. Dominators (Cooper-Harvey-Kennedy on RPO 0..n).
        let undef = usize::MAX;
        let mut idom = vec![undef; n];
        idom[0] = 0;
        let intersect = |mut a: usize, mut b: usize, idom: &[usize]| -> usize {
            while a != b {
                while a > b {
                    a = idom[a];
                }
                while b > a {
                    b = idom[b];
                }
            }
            a
        };
        let mut changed = true;
        while changed {
            changed = false;
            for i in 1..n {
                let mut new_idom = undef;
                for &p in &preds[i] {
                    if idom[p] != undef {
                        new_idom = if new_idom == undef { p } else { intersect(p, new_idom, &idom) };
                    }
                }
                if new_idom != undef && idom[i] != new_idom {
                    idom[i] = new_idom;
                    changed = true;
                }
            }
        }
        let dominates = |a: usize, mut b: usize| -> bool {
            while b != a {
                if b == 0 || idom[b] == undef {
                    return false;
                }
                b = idom[b];
            }
            true
        };

        // 2. Natural loops from back-edges u -> h where h dominates u.
        let mut back_edges: HashMap<usize, Vec<usize>> = HashMap::new();
        for u in 0..n {
            for &h in &succs[u] {
                if dominates(h, u) {
                    back_edges.entry(h).or_default().push(u);
                }
            }
        }
        let mut loop_bodies: HashMap<usize, HashSet<usize>> = HashMap::new();
        let mut loop_exits: HashMap<usize, Vec<usize>> = HashMap::new();
        for (h, sources) in back_edges {
            let mut body = HashSet::new();
            body.insert(h);
            let mut stack = sources;
            while let Some(v) = stack.pop() {
                if body.insert(v) {
                    for &p in &preds[v] {
                        if !body.contains(&p) {
                            stack.push(p);
                        }
                    }
                }
            }
            // Single-entry reducibility check.
            for &v in &body {
                if v != h && preds[v].iter().any(|p| !body.contains(p)) {
                    return Err("irreducible_cfg");
                }
            }
            // Collect all distinct exit blocks outside `body`.
            let mut exits: Vec<usize> = Vec::new();
            for &v in &body {
                for &s in &succs[v] {
                    if !body.contains(&s) && !exits.contains(&s) {
                        exits.push(s);
                    }
                }
            }
            exits.sort_unstable();
            loop_exits.insert(h, exits);
            loop_bodies.insert(h, body);
        }

        // 3. Post-dominators on reversed CFG with virtual exit node `n`.
        let exit_node = n;
        let mut rsuccs: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for i in 0..n {
            if succs[i].is_empty() {
                rsuccs[exit_node].push(i);
            } else {
                for &s in &succs[i] {
                    rsuccs[s].push(i);
                }
            }
        }
        let mut rvis = vec![false; n + 1];
        let mut rpost = Vec::with_capacity(n + 1);
        fn rdfs(u: usize, rsuccs: &[Vec<usize>], vis: &mut [bool], post: &mut Vec<usize>) {
            if vis[u] {
                return;
            }
            vis[u] = true;
            for &v in &rsuccs[u] {
                rdfs(v, rsuccs, vis, post);
            }
            post.push(u);
        }
        rdfs(exit_node, &rsuccs, &mut rvis, &mut rpost);
        rpost.reverse();
        let mut rpos = vec![undef; n + 1];
        for (idx, &u) in rpost.iter().enumerate() {
            rpos[u] = idx;
        }
        let rn = rpost.len();
        let mut ridom = vec![undef; rn];
        ridom[0] = 0;
        let mut rpreds: Vec<Vec<usize>> = vec![Vec::new(); rn];
        for (ri, &u) in rpost.iter().enumerate() {
            for &v in &rsuccs[u] {
                let rv = rpos[v];
                if rv != undef {
                    rpreds[rv].push(ri);
                }
            }
        }
        let mut rchanged = true;
        while rchanged {
            rchanged = false;
            for ri in 1..rn {
                let mut new_idom = undef;
                for &p in &rpreds[ri] {
                    if ridom[p] != undef {
                        new_idom = if new_idom == undef { p } else { intersect(p, new_idom, &ridom) };
                    }
                }
                if new_idom != undef && ridom[ri] != new_idom {
                    ridom[ri] = new_idom;
                    rchanged = true;
                }
            }
        }
        let mut ipdom_vec = vec![None; n];
        let mut ipdom_ok = true;
        for i in 0..n {
            let ri = rpos[i];
            if ri == undef || ridom[ri] == undef {
                ipdom_ok = false;
                break;
            }
            let pd = rpost[ridom[ri]];
            ipdom_vec[i] = (pd < n).then_some(pd);
        }

        Ok(Self {
            ipdom: ipdom_ok.then_some(ipdom_vec),
            succs,
            loop_bodies,
            loop_exits,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dispatch after a multi-exit inner loop: each arm's lines, in order.
    fn exit_arms(msl: &str) -> Vec<Vec<String>> {
        let lines: Vec<&str> = msl.lines().collect();
        let start = lines
            .iter()
            .position(|l| l.trim_start().starts_with("if (_ex") && l.trim_end().ends_with("== 0u) {"))
            .expect("no exit dispatch");
        let indent = lines[start].len() - lines[start].trim_start().len();
        let mut arms = vec![Vec::new()];
        for line in &lines[start + 1..] {
            let at = line.len() - line.trim_start().len();
            if at == indent && line.trim_start().starts_with('}') {
                if line.trim() == "}" {
                    break;
                }
                arms.push(Vec::new());
            } else {
                arms.last_mut().unwrap().push(line.trim().to_string());
            }
        }
        arms
    }

    #[test]
    fn an_inner_loop_exit_to_the_outer_loops_exit_breaks_the_outer_loop() {
        // entry -> outer; outer: -> inner | done; inner: -> body | latch;
        // body: -> inner | done; latch -> outer; done: return.
        // The outer loop's only exit is `done`, which the inner loop also
        // exits to straight from `body`.
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let entry = m.new_block();
        let (outer, inner, body, latch, done) =
            (m.new_block(), m.new_block(), m.new_block(), m.new_block(), m.new_block());
        let (one, two) = (m.i32(1), m.i32(2));
        m.terminate(entry, Term::Br(outer));
        let c = m.cmp(outer, pred::EQ, one, two);
        m.terminate(outer, Term::CondBr(c, inner, done));
        let c = m.cmp(inner, pred::EQ, one, one);
        m.terminate(inner, Term::CondBr(c, body, latch));
        let c = m.cmp(body, pred::EQ, two, two);
        m.terminate(body, Term::CondBr(c, inner, done));
        m.terminate(latch, Term::Br(outer));
        m.terminate(done, Term::Ret);

        let msl = emit_compute_msl(&m, &MslRootMap { threads: [64, 1, 1], ..Default::default() }).unwrap();
        let arms = exit_arms(&msl);
        assert_eq!(arms.len(), 2, "{msl}");
        // `latch` continues the outer loop; `done` must leave it. Before the
        // fix the `done` arm was empty, so those lanes fell off the end of
        // the outer `while (true)` body and ran it again.
        assert!(arms.iter().any(|a| a.last().is_some_and(|l| l == "continue;")), "{msl}");
        assert!(arms.iter().any(|a| a.last().is_some_and(|l| l == "break;")), "{msl}");
        assert!(arms.iter().all(|a| !a.is_empty()), "{msl}");
    }

    /// An unstructured reducible DAG (a shared diamond) followed by a straight
    /// tail, `blocks` basic blocks in all. `emit_region` rejects the diamond, so
    /// the kernel reaches the reducible fallback and its block cap.
    fn shared_diamond_kernel(blocks: usize) -> Module {
        const DIAMOND: usize = 5;
        assert!(blocks > DIAMOND);
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let (one, two) = (m.i32(1), m.i32(2));
        let entry = m.new_block();
        let left = m.new_block();
        let right = m.new_block();
        let shared = m.new_block();
        let merge = m.new_block();
        let mut tail = Vec::new();
        for _ in 0..blocks - DIAMOND {
            tail.push(m.new_block());
        }
        let c0 = m.cmp(entry, pred::EQ, one, two);
        m.terminate(entry, Term::CondBr(c0, left, right));
        let c1 = m.cmp(left, pred::EQ, one, two);
        m.terminate(left, Term::CondBr(c1, shared, merge));
        m.terminate(right, Term::Br(shared));
        m.terminate(shared, Term::Br(merge));
        m.terminate(merge, Term::Br(tail[0]));
        for i in 0..tail.len() - 1 {
            m.terminate(tail[i], Term::Br(tail[i + 1]));
        }
        m.terminate(*tail.last().unwrap(), Term::Ret);
        m
    }

    fn emit_shared_diamond(blocks: usize) -> Result<String, &'static str> {
        let m = shared_diamond_kernel(blocks);
        emit_compute_msl(
            &m,
            &MslRootMap {
                threads: [64, 1, 1],
                ..Default::default()
            },
        )
    }

    #[test]
    fn large_reducible_cfg_falls_back_to_dxil() {
        assert_eq!(emit_shared_diamond(19), Err("reducible_cfg_too_large"));
    }

    #[test]
    fn reducible_cfg_block_cap_boundary() {
        // These assume MACBOX_MSL_MAX_REDUCIBLE_BLOCKS is unset (default 16).
        let at_cap = emit_shared_diamond(DEFAULT_MAX_REDUCIBLE_BLOCKS)
            .expect("a kernel at the block cap stays on Direct MSL");
        assert!(
            at_cap.contains("if (_n0 =="),
            "expected the reducible fallback: {at_cap}"
        );
        assert_eq!(
            emit_shared_diamond(DEFAULT_MAX_REDUCIBLE_BLOCKS + 1),
            Err("reducible_cfg_too_large")
        );
    }

    #[test]
    fn ray_query_opaque_and_candidate_emit_native_msl() {
        let opaque = super::synthetic_rayquery_msl_for_test(false)
            .expect("opaque RayQuery module emits Direct MSL");
        assert!(opaque.contains("using namespace raytracing;"), "{opaque}");
        assert!(opaque.contains("intersector<triangle_data, instancing>::result_type"), "{opaque}");
        assert!(opaque.contains("msl_ray_intersect("), "{opaque}");
        assert!(!opaque.contains("intersection_query<triangle_data, instancing>"), "{opaque}");
        assert!(opaque.contains(".distance"), "{opaque}");
        assert!(opaque.contains(".user_instance_id"), "{opaque}");
        assert!(opaque.contains("msl_rq_contrib("), "{opaque}");

        let cand = super::synthetic_rayquery_msl_for_test(true)
            .expect("candidate-body RayQuery module emits Direct MSL");
        assert!(cand.contains("intersection_query<triangle_data, instancing>"), "{cand}");
        assert!(cand.contains("commit_triangle_intersection()"), "{cand}");
        assert!(cand.contains("get_candidate_triangle_distance()"), "{cand}");
        assert!(cand.contains("is_candidate_triangle_front_facing()"), "{cand}");
    }

    #[test]
    fn half_narrowing_keeps_f16_chains_in_native_half_registers() {
        // Verify exact f32 <-> f16 round-trip classification.
        assert_eq!(f32_exact_half(0.0f32.to_bits()), Some(0x0000));
        assert_eq!(f32_exact_half((-0.0f32).to_bits()), Some(0x8000));
        assert_eq!(f32_exact_half(1.0f32.to_bits()), Some(0x3c00));
        assert_eq!(f32_exact_half(0.5f32.to_bits()), Some(0x3800));
        assert_eq!(f32_exact_half(f32::INFINITY.to_bits()), Some(0x7c00));
        assert_eq!(f32_exact_half(f32::NEG_INFINITY.to_bits()), Some(0xfc00));
        assert_eq!(f32_exact_half((1.0f32 / 16777216.0).to_bits()), Some(0x0001)); // 2^-24 min subnormal
        assert_eq!(f32_exact_half(0.1f32.to_bits()), None); // inexact in f16
        assert_eq!(f32_exact_half(f32::NAN.to_bits()), None);

        use super::super::Attr;
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let f32t = m.float();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let ty_tid = m.func_ty(i32t, vec![i32t, i32t]);
        let f_tid = m.function("dx.op.threadId.i32", ty_tid, Some(Attr::ReadNone), false);
        let ty_u2f = m.func_ty(f32t, vec![i32t, i32t]);
        let f_f16_to_f32 = m.function("dx.op.legacyF16ToF32.f32", ty_u2f, Some(Attr::ReadNone), false);
        let ty_f2u = m.func_ty(i32t, vec![i32t, f32t]);
        let f_f32_to_f16 = m.function("dx.op.legacyF32ToF16.f32", ty_f2u, Some(Attr::ReadNone), false);
        let ty_un = m.func_ty(f32t, vec![i32t, f32t]);
        let f_unary = m.function("dx.op.unary.f32", ty_un, Some(Attr::ReadNone), false);
        let ty_bin = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let f_binary = m.function("dx.op.binary.f32", ty_bin, Some(Attr::ReadNone), false);
        let b = m.new_block();
        let op93 = m.i32(93);
        let zero = m.i32(0);
        let tid = m.call(b, f_tid, vec![op93, zero]);
        let op131 = m.i32(131);
        let h = m.call(b, f_f16_to_f32, vec![op131, tid]);
        let op6 = m.i32(6);
        let a = m.call(b, f_unary, vec![op6, h]);
        let op35 = m.i32(35);
        let half_c = m.f32(0.5f32.to_bits());
        let mx = m.call(b, f_binary, vec![op35, a, half_c]);
        let op130 = m.i32(130);
        let _packed = m.call(b, f_f32_to_f16, vec![op130, mx]);
        m.terminate(b, Term::Ret);

        let msl = emit_compute_msl(&m, &MslRootMap { threads: [32, 1, 1], ..Default::default() })
            .expect("f16 chain emits Direct MSL");
        assert!(msl.contains("half v"), "expected native half registers:\n{msl}");
        assert!(msl.contains("as_type<half>(ushort("), "expected direct half unpack:\n{msl}");
        assert!(msl.contains("msl_half_to_u16(") || msl.contains("uint(as_type<ushort>(v"), "expected direct half repack:\n{msl}");
    }

    #[test]
    fn handle_select_phi_heap_cbuf_sample_clamp_grad_and_rc_spec_emit_msl() {
        use super::super::Attr;
        let mut m = Module::default();
        let void = m.void();
        let i1 = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let i8_ptr = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8_ptr]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let resret_f32 = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let cbret_i32 = m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let ty_tid = m.func_ty(i32t, vec![i32t, i32t]);
        let f_tid = m.function("dx.op.threadId.i32", ty_tid, Some(Attr::ReadNone), false);
        let ty_heap = m.func_ty(handle_ty, vec![i32t, i32t, i1, i1]);
        let f_heap = m.function("dx.op.createHandleFromHeap", ty_heap, Some(Attr::ReadNone), false);
        let ty_ann = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        let f_ann = m.function("dx.op.annotateHandle", ty_ann, Some(Attr::ReadNone), false);
        let ty_cb = m.func_ty(cbret_i32, vec![i32t, handle_ty, i32t]);
        let f_cb = m.function("dx.op.cbufferLoadLegacy.i32", ty_cb, Some(Attr::ReadOnly), false);
        let ty_sample = m.func_ty(
            resret_f32,
            vec![i32t, handle_ty, handle_ty, f32t, f32t, f32t, f32t, i32t, i32t, i32t, f32t],
        );
        let f_sample = m.function("dx.op.sample.f32", ty_sample, Some(Attr::ReadOnly), false);
        let ty_grad = m.func_ty(
            resret_f32,
            vec![
                i32t, handle_ty, handle_ty, f32t, f32t, f32t, f32t, i32t, i32t, i32t, f32t, f32t, f32t, f32t, f32t,
                f32t, f32t,
            ],
        );
        let f_grad = m.function("dx.op.sampleGrad.f32", ty_grad, Some(Attr::ReadOnly), false);

        let b0 = m.new_block();
        let b1 = m.new_block();
        let b2 = m.new_block();
        let b3 = m.new_block();

        let zero = m.i32(0);
        let one = m.i32(1);
        let two = m.i32(2);
        let c_false = m.bool(false);
        let c_true = m.bool(true);
        let op93 = m.i32(93);
        let op218 = m.i32(218);
        let op216 = m.i32(216);
        let tid = m.call(b0, f_tid, vec![op93, zero]);
        let cond = m.cmp(b0, pred::EQ, tid, zero);

        // Select between two heap texture handles + Phi across b1/b2 -> b3.
        let ht0 = m.call(b0, f_heap, vec![op218, zero, c_false, c_false]);
        let ht1 = m.call(b0, f_heap, vec![op218, one, c_false, c_false]);
        let hsel = m.select(b0, cond, ht0, ht1);
        let hsamp = m.call(b0, f_heap, vec![op218, zero, c_true, c_false]);
        let hcb_heap = m.call(b0, f_heap, vec![op218, two, c_false, c_false]);
        let c_tex_p0 = m.i32(2); // Texture2D
        let c_tex_p1 = m.i32(9); // f32
        let p_tex = m.aggregate(props_ty, &[c_tex_p0, c_tex_p1]);
        let c_samp_p0 = m.i32(14);
        let p_samp = m.aggregate(props_ty, &[c_samp_p0, zero]);
        let c_cb_p0 = m.i32(13);
        let p_cb = m.aggregate(props_ty, &[c_cb_p0, zero]);
        let h_tex_sel = m.call(b0, f_ann, vec![op216, hsel, p_tex]);
        let h_samp_a = m.call(b0, f_ann, vec![op216, hsamp, p_samp]);
        let h_cb_a = m.call(b0, f_ann, vec![op216, hcb_heap, p_cb]);
        let op59 = m.i32(59);
        let _cbv = m.call(b0, f_cb, vec![op59, h_cb_a, zero]);
        m.terminate(b0, Term::CondBr(cond, b1, b2));

        let h_b1 = m.call(b1, f_heap, vec![op218, zero, c_false, c_false]);
        let h_b1a = m.call(b1, f_ann, vec![op216, h_b1, p_tex]);
        m.terminate(b1, Term::Br(b3));

        let h_b2 = m.call(b2, f_heap, vec![op218, one, c_false, c_false]);
        let h_b2a = m.call(b2, f_ann, vec![op216, h_b2, p_tex]);
        m.terminate(b2, Term::Br(b3));

        let h_phi = m.phi(b3, handle_ty);
        m.set_phi(h_phi, vec![(h_b1a, b1), (h_b2a, b2)]);
        let uf32 = m.undef(f32t);
        let ui32 = m.undef(i32t);
        let f_half = m.f32(0.5f32.to_bits());
        let f_one = m.f32(1.0f32.to_bits());
        let f_tenth = m.f32(0.1f32.to_bits());
        let op60 = m.i32(60);
        let op63 = m.i32(63);
        let _s1 = m.call(
            b3,
            f_sample,
            vec![op60, h_tex_sel, h_samp_a, f_half, f_half, uf32, uf32, ui32, ui32, ui32, f_one],
        );
        let _s2 = m.call(
            b3,
            f_grad,
            vec![
                op63, h_phi, h_samp_a, f_half, f_half, uf32, uf32, one, zero, ui32, f_tenth, f_tenth, uf32, f_tenth,
                f_tenth, uf32, f_one,
            ],
        );
        m.terminate(b3, Term::Ret);

        let msl = emit_compute_msl(&m, &MslRootMap { threads: [32, 1, 1], ..Default::default() })
            .expect("handle select/phi + heap cbuf + sample clamp/grad emits Direct MSL");
        assert!(msl.contains("min_lod_clamp("), "{msl}");
        assert!(msl.contains("int2(1, 0)"), "{msl}");
        assert!(msl.contains("fmax(0.0f,"), "{msl}");
        assert!(msl.contains("#ifndef MSL_RC_SPEC"), "{msl}");

        let spec = specialize_msl_root_constants(&msl, &[(0, 0x0000_0005), (4, 0x1234_5678)])
            .expect("specialization succeeds");
        assert!(spec.contains("#define MSL_RC_SPEC 1"), "{spec}");
        assert!(spec.contains("case 0u: return 0x00000005u;"), "{spec}");
        assert!(spec.contains("case 4u: return 0x12345678u;"), "{spec}");
    }
}

/// Builds a synthetic compute `bitcode::Module` exercising DXIL inline `RayQuery`
/// (opaque when `candidate_loop` is false, or `FORCE_NON_OPAQUE` candidate loop
/// when true) and lowers it via [`emit_compute_msl`]. Used by both unit tests and
/// live Metal hardware RT verification in `gdk-gpu`.
#[doc(hidden)]
pub fn synthetic_rayquery_msl_for_test(candidate_loop: bool) -> Result<String, &'static str> {
    use super::Attr;

    let mut m = Module::default();
    let void = m.void();
    let i1 = m.int(1);
    let i8t = m.int(8);
    let i32t = m.int(32);
    let f32t = m.float();
    let i8_ptr = m.ptr(i8t);
    let handle_ty = m.named_struct("dx.types.Handle", vec![i8_ptr]);
    let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);

    let main_ty = m.func_ty(void, vec![]);
    m.function("main", main_ty, None, true);

    let ty_tid = m.func_ty(i32t, vec![i32t, i32t]);
    let f_tid = m.function("dx.op.threadId.i32", ty_tid, Some(Attr::ReadNone), false);
    let ty_heap = m.func_ty(handle_ty, vec![i32t, i32t, i1, i1]);
    let f_heap = m.function("dx.op.createHandleFromHeap", ty_heap, Some(Attr::ReadNone), false);
    let ty_ann = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
    let f_ann = m.function("dx.op.annotateHandle", ty_ann, Some(Attr::ReadNone), false);
    let ty_alloc = m.func_ty(i32t, vec![i32t, i32t]);
    let f_alloc_rq = m.function("dx.op.allocateRayQuery", ty_alloc, Some(Attr::NoUnwind), false);
    let ty_trace = m.func_ty(
        void,
        vec![i32t, i32t, handle_ty, i32t, i32t, f32t, f32t, f32t, f32t, f32t, f32t, f32t, f32t],
    );
    let f_trace = m.function("dx.op.rayQuery_TraceRayInline", ty_trace, Some(Attr::NoUnwind), false);
    let ty_proceed = m.func_ty(i1, vec![i32t, i32t]);
    let f_proceed = m.function("dx.op.rayQuery_Proceed.i1", ty_proceed, Some(Attr::NoUnwind), false);
    let ty_commit = m.func_ty(void, vec![i32t, i32t]);
    let f_commit = m.function("dx.op.rayQuery_CommitNonOpaqueTriangleHit", ty_commit, Some(Attr::NoUnwind), false);
    let ty_state_i32 = m.func_ty(i32t, vec![i32t, i32t]);
    let f_state_i32 = m.function("dx.op.rayQuery_StateScalar.i32", ty_state_i32, Some(Attr::ReadOnly), false);
    let ty_state_f32 = m.func_ty(f32t, vec![i32t, i32t]);
    let f_state_f32 = m.function("dx.op.rayQuery_StateScalar.f32", ty_state_f32, Some(Attr::ReadOnly), false);
    let ty_state_i1 = m.func_ty(i1, vec![i32t, i32t]);
    let f_state_i1 = m.function("dx.op.rayQuery_StateScalar.i1", ty_state_i1, Some(Attr::ReadOnly), false);
    let ty_store = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
    let f_store = m.function("dx.op.rawBufferStore.i32", ty_store, Some(Attr::NoUnwind), false);

    let entry = m.new_block();
    let zero = m.i32(0);
    let one = m.i32(1);
    let fls = m.bool(false);
    let op_tid = m.i32(93);
    let tid = m.call(entry, f_tid, vec![op_tid, zero]);

    // Slot 0 = TLAS (kind 16), Slot 1 = RWByteAddressBuffer (kind 11 | UAV 0x1000).
    let op_heap = m.i32(218);
    let op_ann = m.i32(216);
    let raw_tlas = m.call(entry, f_heap, vec![op_heap, zero, fls, fls]);
    let k16 = m.i32(16);
    let p_tlas = m.aggregate(props_ty, &[k16, zero]);
    let h_tlas = m.call(entry, f_ann, vec![op_ann, raw_tlas, p_tlas]);

    let raw_out = m.call(entry, f_heap, vec![op_heap, one, fls, fls]);
    let k11_uav = m.i32(11 | 0x1000);
    let p_out = m.aggregate(props_ty, &[k11_uav, zero]);
    let h_out = m.call(entry, f_ann, vec![op_ann, raw_out, p_out]);

    let raw_flags = if candidate_loop { 0x2 | 0x200 } else { 0x1 | 0x200 };
    let op_alloc = m.i32(178);
    let c_flags = m.i32(raw_flags);
    let rq = m.call(entry, f_alloc_rq, vec![op_alloc, c_flags]);

    // Thread 0 shoots (0,0,0) -> (0,0,1); thread 1 shoots (10,10,0) -> (0,0,1).
    let is_zero = m.cmp(entry, pred::EQ, tid, zero);
    let f0 = m.f32(0.0f32.to_bits());
    let f10 = m.f32(10.0f32.to_bits());
    let ox = m.select(entry, is_zero, f0, f10);
    let oy = ox;
    let oz = f0;
    let tmin = m.f32(0.001f32.to_bits());
    let dx = f0;
    let dy = f0;
    let dz = m.f32(1.0f32.to_bits());
    let tmax = m.f32(100.0f32.to_bits());
    let op_trace = m.i32(179);
    let c_mask = m.i32(0xFF);
    m.call(
        entry,
        f_trace,
        vec![op_trace, rq, h_tlas, zero, c_mask, ox, oy, oz, tmin, dx, dy, dz, tmax],
    );

    let op_proceed = m.i32(180);
    let after = if candidate_loop {
        let lp = m.new_block();
        let body = m.new_block();
        let done = m.new_block();
        m.terminate(entry, Term::Br(lp));
        let more = m.call(lp, f_proceed, vec![op_proceed, rq]);
        m.terminate(lp, Term::CondBr(more, body, done));
        let op_ct = m.i32(199);
        let op_cff = m.i32(191);
        let op_commit = m.i32(182);
        let _cand_t = m.call(body, f_state_f32, vec![op_ct, rq]);
        let _cand_ff = m.call(body, f_state_i1, vec![op_cff, rq]);
        m.call(body, f_commit, vec![op_commit, rq]);
        m.terminate(body, Term::Br(lp));
        done
    } else {
        let _ = m.call(entry, f_proceed, vec![op_proceed, rq]);
        entry
    };

    let op_status = m.i32(184);
    let op_rt = m.i32(200);
    let op_contrib = m.i32(215);
    let op_uid = m.i32(208);
    let status = m.call(after, f_state_i32, vec![op_status, rq]);
    let hit_b = m.cmp(after, pred::EQ, status, one);
    let hit_u = m.select(after, hit_b, one, zero);
    let t_raw = m.call(after, f_state_f32, vec![op_rt, rq]);
    let f_neg1 = m.f32((-1.0f32).to_bits());
    let t_val = m.select(after, hit_b, t_raw, f_neg1);
    let t_bits = m.cast(after, Cast::Bitcast, t_val, i32t);
    let contrib_raw = m.call(after, f_state_i32, vec![op_contrib, rq]);
    let contrib = m.select(after, hit_b, contrib_raw, zero);
    let uid_raw = m.call(after, f_state_i32, vec![op_uid, rq]);
    let uid = m.select(after, hit_b, uid_raw, zero);

    let c16 = m.i32(16);
    let off = m.bin(after, Bin::Mul, tid, c16);
    let undef = m.undef(i32t);
    let op_store = m.i32(140);
    let wmask = m.i8(0xf);
    let align4 = m.i32(4);
    m.call(
        after,
        f_store,
        vec![op_store, h_out, off, undef, hit_u, t_bits, contrib, uid, wmask, align4],
    );
    m.terminate(after, Term::Ret);

    emit_compute_msl(
        &m,
        &MslRootMap {
            threads: [2, 1, 1],
            ..Default::default()
        },
    )
}
