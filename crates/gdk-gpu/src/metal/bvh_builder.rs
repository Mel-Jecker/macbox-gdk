//! Generic `XboxBvhBuilder.dll` import interception for Apple Silicon Metal
//! hardware ray tracing (`MACBOX_METAL_HW_RT=1`).
//!
//! Intercepts the four standard Xbox GDK `XboxBvhBuilder.dll` C++ exports
//! (`Prebuild`, `Build`, `Rehydrate`, `Copy`) without any title-specific RVAs:
//! - Maps built BLASes and TLASes by their destination virtual address
//!   (`DestAccelerationStructureData`) in title memory.
//! - Builds native `MTLAccelerationStructure`s via `crate::metal::rt` and
//!   registers each TLAS's 64-byte `IRRaytracingAccelerationStructureGPUHeader`
//!   so `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE` descriptor slots
//!   bind directly to hardware RT structures.
//! - Shadows the original `XboxBvhBuilder.dll` calls while software `bvh.rs`
//!   fallback shaders remain active so no visual regressions occur.

#![allow(dead_code)]

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use crate::fx::FxHashMap as HashMap;

use super::bridge::{RtBlasJob, RtCompactJob, RtGeomDesc};
use super::rt::{self, Blas, MetalInstanceDesc};
use super::Handle;

/// Whether hardware RT shadowing is enabled (`MACBOX_METAL_HW_RT=1`).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("MACBOX_METAL_HW_RT")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Whether hardware `RayQuery` shader substitution is active (`MACBOX_METAL_HW_RT_SHADERS=1`).
/// Only then should dim-11 RTAS SRV slots bind `IRRaytracingAccelerationStructureGPUHeader`
/// instead of the raw title-memory BVH buffer read by software `bvh.rs`.
pub(crate) fn hw_rt_shaders_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        enabled()
            && std::env::var("MACBOX_METAL_HW_RT_SHADERS")
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

pub(crate) fn hw_rt_all_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        hw_rt_shaders_enabled()
            && (std::env::var("MACBOX_METAL_HW_RT_ALL")
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                || std::env::var("MACBOX_METAL_HW_RT_CANDIDATES")
                    .ok()
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")))
    })
}

/// Skip bit-identical TLAS rebuilds when instances and BLAS epochs are unchanged
/// (`MACBOX_METAL_RT_SKIP_STATIC_TLAS`, default ON; `=0` disables).
fn skip_static_tlas_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MACBOX_METAL_RT_SKIP_STATIC_TLAS").is_none_or(|v| v != "0"))
}

/// Coordinate magnitude threshold above which an `f32` triangle vertex is
/// treated as an uninitialized/inactive sentinel (e.g. `[1e6, 1e6, 1e6]` in
/// pre-skinning dynamic buffers). Sanitizing sentinels to `NaN` (or skipping
/// all-sentinel geometries) makes Metal exclude inactive triangles instead of
/// building world-spanning AABBs that inflate every ray query.
const SENTINEL_COORD_LIMIT: f32 = 100_000.0;

#[inline]
fn is_invalid_vertex(v: [f32; 3]) -> bool {
    // IEEE-754: `!(x.abs() < LIMIT)` is simultaneously true for NaN, ±Inf,
    // and `|x| >= LIMIT`, halving per-vertex float checks and aiding SIMD.
    !(v[0].abs() < SENTINEL_COORD_LIMIT
        && v[1].abs() < SENTINEL_COORD_LIMIT
        && v[2].abs() < SENTINEL_COORD_LIMIT)
}

#[inline]
fn read_float3_le(chunk: &[u8]) -> [f32; 3] {
    [
        f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
        f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
        f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
    ]
}

/// Scans `count` `Float3`/`Float4` vertices spaced `stride` bytes apart.
/// Returns `0` when all vertices are valid, `count` when every vertex is an
/// uninitialized/sentinel coordinate, or the count of bad vertices otherwise.
fn count_invalid_float3_vertices(src: &[u8], count: usize, stride: usize) -> usize {
    if count == 0 {
        return 0;
    }
    if stride >= 12
        && let Some(full_len) = stride.checked_mul(count)
        && src.len() >= full_len
    {
        return src[..full_len]
            .chunks_exact(stride)
            .filter(|chunk| is_invalid_vertex(read_float3_le(chunk)))
            .count();
    }
    let mut bad = 0usize;
    for k in 0..count {
        let Some(off) = k.checked_mul(stride) else {
            bad += 1;
            continue;
        };
        let Some(chunk) = src.get(off..off + 12) else {
            bad += 1;
            continue;
        };
        if is_invalid_vertex(read_float3_le(chunk)) {
            bad += 1;
        }
    }
    bad
}

/// Copies `count` `Float3`/`Float4` vertices into `out`, replacing invalid or
/// sentinel vertices with `[f32::NAN; 3]` so Metal's BVH builder ignores those
/// triangles cleanly.
fn sanitize_float3_vertices_into(src: &[u8], count: usize, stride: usize, out: &mut [[f32; 3]]) {
    let n = count.min(out.len());
    if n == 0 {
        return;
    }
    if stride >= 12
        && let Some(full_len) = stride.checked_mul(n)
        && src.len() >= full_len
    {
        for (chunk, dst) in src[..full_len].chunks_exact(stride).zip(&mut out[..n]) {
            let v = read_float3_le(chunk);
            *dst = if is_invalid_vertex(v) { [f32::NAN; 3] } else { v };
        }
        return;
    }
    for (k, dst) in out[..n].iter_mut().enumerate() {
        let Some(off) = k.checked_mul(stride) else {
            *dst = [f32::NAN; 3];
            continue;
        };
        let Some(chunk) = src.get(off..off + 12) else {
            *dst = [f32::NAN; 3];
            continue;
        };
        let v = read_float3_le(chunk);
        *dst = if is_invalid_vertex(v) { [f32::NAN; 3] } else { v };
    }
}

/// Non-blocking VRAM-gated static BLAS compaction (`MACBOX_METAL_RT_COMPACT`,
/// default ON; `=0` disables).
fn blas_compact_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MACBOX_METAL_RT_COMPACT").is_none_or(|v| v != "0"))
}

/// Byte budget cap for live Metal BLASes (`MACBOX_METAL_RT_BLAS_MAX_MB` overrides).
/// Defaults to 3.0 GiB on >=32 GiB working-set Macs, 1.5 GiB on 20–32 GiB Macs,
/// and 768 MiB on smaller Macs (e.g. 24 GiB unified-RAM Air M4 where
/// `recommendedMaxWorkingSetSize` is ~16 GiB) to stay well under wired-RAM caps.
fn blas_budget_bytes() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        if let Ok(v) = std::env::var("MACBOX_METAL_RT_BLAS_MAX_MB")
            && let Ok(mb) = v.trim().parse::<u64>()
            && mb >= 64
        {
            return mb << 20;
        }
        let ws = super::working_set();
        if ws >= (32u64 << 30) {
            3u64 << 30
        } else if ws >= (20u64 << 30) {
            1536u64 << 20
        } else {
            768u64 << 20
        }
    })
}

static ORIG_PREBUILD: AtomicUsize = AtomicUsize::new(0);
static ORIG_BUILD: AtomicUsize = AtomicUsize::new(0);
static ORIG_REHYDRATE: AtomicUsize = AtomicUsize::new(0);
static ORIG_COPY: AtomicUsize = AtomicUsize::new(0);

static BLAS_BUILT: AtomicU64 = AtomicU64::new(0);
static TLAS_BUILT: AtomicU64 = AtomicU64::new(0);
static TLAS_SKIPPED: AtomicU64 = AtomicU64::new(0);
static BLAS_COMPACTED: AtomicU64 = AtomicU64::new(0);
static BLAS_TOTAL_BYTES: AtomicU64 = AtomicU64::new(0);
static BLAS_DROPPED_FMTS: AtomicU64 = AtomicU64::new(0);
static NEXT_BLAS_EPOCH: AtomicU64 = AtomicU64::new(1);
static BLAS_CPU_US: AtomicU64 = AtomicU64::new(0);
static TLAS_CPU_US: AtomicU64 = AtomicU64::new(0);
static TLAS_INSTS_TOTAL: AtomicU64 = AtomicU64::new(0);
static TLAS_MATCHED_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Telemetry snapshot for `metal frame summary`.
#[derive(Debug, Clone, Copy)]
pub struct RtStats {
    pub blas: u64,
    pub tlas: u64,
    pub tlas_skip: u64,
    pub compact: u64,
    pub blas_mb: u64,
    pub dropped_fmt: u64,
    pub blas_ms: u64,
    pub tlas_ms: u64,
    pub avg_insts: u64,
    pub avg_matched: u64,
}

/// Shared lifetime lease for a Metal BLAS acceleration structure handle.
///
/// Held by [`BlasEntry`], cloned into every live [`TlasEntry`] referencing the
/// BLAS, and held across out-of-lock refit/compaction calls so BLAS overwrite,
/// compaction, or LRU eviction can never bury a standalone
/// `MTLAccelerationStructure` while any live TLAS (including a static TLAS
/// skipped by `MACBOX_METAL_RT_SKIP_STATIC_TLAS`) still holds its GPU address.
#[derive(Debug)]
struct AccelLease(Handle);

impl Drop for AccelLease {
    fn drop(&mut self) {
        if self.0 != 0 {
            super::memory::bury_view(self.0);
        }
    }
}

struct BlasEntry {
    blas: Blas,
    lease: Arc<AccelLease>,
    refittable: bool,
    compacted: bool,
    epoch: AtomicU64,
    last_used_tlas: AtomicU64,
}

struct TlasFingerprint {
    hash: u64,
    insts: Vec<MetalInstanceDesc>,
    blas_handle_epochs: Vec<(u64, u64)>,
    contribs: Vec<u32>,
}

impl TlasFingerprint {
    fn compute_hash(
        insts: &[MetalInstanceDesc],
        blas_handle_epochs: &[(u64, u64)],
        contribs: &[u32],
    ) -> u64 {
        const PRIME: u64 = 0x0100_0000_01b3;
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (insts.len() as u64);
        for &(bh, ep) in blas_handle_epochs {
            h = (h ^ bh).wrapping_mul(PRIME);
            h = (h ^ ep).wrapping_mul(PRIME);
        }
        for inst in insts {
            for col in &inst.transform {
                for &f in col {
                    h = (h ^ u64::from(f.to_bits())).wrapping_mul(PRIME);
                }
            }
            let packed = u64::from(inst.options)
                | (u64::from(inst.mask) << 8)
                | (u64::from(inst.acceleration_structure_index) << 16)
                | (u64::from(inst.user_id) << 40);
            h = (h ^ packed).wrapping_mul(PRIME);
        }
        for &c in contribs {
            h = (h ^ u64::from(c)).wrapping_mul(PRIME);
        }
        h
    }

    fn matches(
        &self,
        hash: u64,
        insts: &[MetalInstanceDesc],
        blas_handle_epochs: &[(u64, u64)],
        contribs: &[u32],
    ) -> bool {
        self.hash == hash
            && self.blas_handle_epochs == blas_handle_epochs
            && self.contribs == contribs
            && self.insts.len() == insts.len()
            && self.insts.iter().zip(insts.iter()).all(|(a, b)| a.bits_eq(b))
    }
}

/// Shared lifetime lease for a Metal TLAS, its GPU header buffer, and the
/// BLAS leases it references. Cloned when `CopyRaytracingAccelerationStructure`
/// aliases a TLAS to a new destination VA so rebuilding the source VA cannot
/// bury a header/TLAS still bound at the copied VA.
struct TlasLease {
    handle: Handle,
    header_handle: Handle,
    _blas_leases: Vec<Arc<AccelLease>>,
}

impl Drop for TlasLease {
    fn drop(&mut self) {
        if self.header_handle != 0 {
            super::memory::bury_view(self.header_handle);
        }
        if self.handle != 0 {
            super::memory::bury_view(self.handle);
        }
    }
}

struct TlasEntry {
    header_gpu_va: u64,
    lease: Arc<TlasLease>,
    fingerprint: Option<TlasFingerprint>,
}

/// Persistent shared buffer holding up to 32 `u64` compacted size readbacks.
const COMPACT_BATCH_MAX: usize = 16;

struct CompactSizeBuf {
    handle: Handle,
    cpu: *mut u64,
}
// SAFETY: `cpu` points into a shared Metal buffer valid for the process lifetime,
// and accesses are serialized under `PENDING_COMPACT`.
unsafe impl Send for CompactSizeBuf {}

struct PendingCompactItem {
    va: u64,
    orig_handle: Handle,
    orig_size: u64,
    orig_epoch: u64,
    _lease: Arc<AccelLease>,
}

struct PendingCompactState {
    buf: Option<CompactSizeBuf>,
    sig: u64,
    items: Vec<PendingCompactItem>,
}

static PENDING_COMPACT: OnceLock<Mutex<PendingCompactState>> = OnceLock::new();

fn pending_compact() -> &'static Mutex<PendingCompactState> {
    PENDING_COMPACT.get_or_init(|| {
        Mutex::new(PendingCompactState {
            buf: None,
            sig: 0,
            items: Vec::new(),
        })
    })
}

static BLAS_MAP: OnceLock<RwLock<HashMap<u64, BlasEntry>>> = OnceLock::new();
static BLAS_ALIAS: OnceLock<RwLock<HashMap<u64, u64>>> = OnceLock::new();
static TLAS_MAP: OnceLock<Mutex<HashMap<u64, TlasEntry>>> = OnceLock::new();
static RETIRED_BLAS_PREV: OnceLock<Mutex<Vec<Arc<AccelLease>>>> = OnceLock::new();
static RETIRED_BLAS_CURR: OnceLock<Mutex<Vec<Arc<AccelLease>>>> = OnceLock::new();
static RETIRED_TLAS_PREV: OnceLock<Mutex<Vec<Arc<TlasLease>>>> = OnceLock::new();
static RETIRED_TLAS_CURR: OnceLock<Mutex<Vec<Arc<TlasLease>>>> = OnceLock::new();

/// Selects BLAS keys to evict (oldest `last_used_tlas` first, never evicting
/// BLASes used in the current TLAS `tlas_gen`) until `total_bytes <= target_bytes`.
fn select_evictable_blases(
    entries: &[(u64, u64, u64)],
    tlas_gen: u64,
    total_bytes: u64,
    target_bytes: u64,
) -> Vec<u64> {
    if total_bytes <= target_bytes {
        return Vec::new();
    }
    let mut candidates: Vec<(u64, u64, u64)> = entries
        .iter()
        .copied()
        .filter(|&(_, last_used, _)| last_used < tlas_gen)
        .collect();
    candidates.sort_unstable_by_key(|&(_, last_used, _)| last_used);
    let mut cur = total_bytes;
    let mut out = Vec::new();
    for (va, _, sz) in candidates {
        if cur <= target_bytes {
            break;
        }
        out.push(va);
        cur = cur.saturating_sub(sz);
    }
    out
}

/// 4-chunk 48 MiB BLAS staging ring (waits only on async `rt_event` per chunk,
/// never stalling on main-queue `rt_tlas_event`) and dedicated 4-chunk 4 MiB
/// TLAS instance staging ring (waits only on `rt_tlas_event`).
const BLAS_STAGING_CHUNKS: usize = 4;
const BLAS_STAGING_CHUNK_SIZE: usize = 12 << 20;
const BLAS_STAGING_SIZE: usize = BLAS_STAGING_CHUNKS * BLAS_STAGING_CHUNK_SIZE;
const TLAS_STAGING_CHUNKS: usize = 4;
const TLAS_STAGING_CHUNK_SIZE: usize = 1 << 20;
const TLAS_STAGING_SIZE: usize = TLAS_STAGING_CHUNKS * TLAS_STAGING_CHUNK_SIZE;

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE`.
const BUILD_FLAG_ALLOW_UPDATE: u32 = 0x1;
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE`.
/// `0x2` is `ALLOW_COMPACTION`, which says nothing about whether the build
/// updates the structure already at the destination.
const BUILD_FLAG_PERFORM_UPDATE: u32 = 0x20;

/// Returns true if `[va, va + len)` is committed readable memory in the title's
/// address space (`VirtualQuery`), preventing access violations on GPU-only or
/// unmapped addresses. Uses a per-TLAS-epoch 16-entry thread-local region cache
/// so repeated checks within the same committed heap avoid Wine `VirtualQuery`
/// (`virtual_mutex`) round-trips.
fn is_readable(va: u64, len: usize) -> bool {
    if va == 0 || len == 0 {
        return false;
    }
    #[cfg(windows)]
    {
        use std::cell::RefCell;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
        };
        struct VqCache {
            epoch: (u64, u64),
            next: usize,
            slots: [(usize, usize); 16],
        }
        thread_local! {
            static VQ_CACHE: RefCell<VqCache> = const {
                RefCell::new(VqCache { epoch: (u64::MAX, u64::MAX), next: 0, slots: [(0, 0); 16] })
            };
        }
        let va_u = va as usize;
        let req_end = va_u.saturating_add(len);
        let epoch = (super::memory::epochs().0, TLAS_BUILT.load(Ordering::Relaxed));
        let hit = VQ_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            if c.epoch != epoch {
                c.epoch = epoch;
                c.next = 0;
                c.slots = [(0, 0); 16];
                return false;
            }
            c.slots.iter().any(|&(b, e)| b != 0 && va_u >= b && req_end <= e)
        });
        if hit {
            return true;
        }
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe {
            VirtualQuery(
                va as *const std::ffi::c_void,
                &mut info,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 || info.State != MEM_COMMIT {
            return false;
        }
        if (info.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0 {
            return false;
        }
        let base = info.BaseAddress as usize;
        let end = base.saturating_add(info.RegionSize);
        if req_end <= end {
            VQ_CACHE.with(|c| {
                let mut c = c.borrow_mut();
                let idx = c.next & 15;
                c.slots[idx] = (base, end);
                c.next = c.next.wrapping_add(1);
            });
            true
        } else {
            false
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (va, len);
        true
    }
}

struct ChunkedStagingRing<const N: usize> {
    handle: u64,
    cpu: *mut u8,
    chunk_size: usize,
    cur_chunk: usize,
    chunk_off: usize,
    chunk_sig: [u64; N],
}
// SAFETY: `cpu` points into a shared Metal buffer valid for the process lifetime,
// and all accesses are serialized under its mutex.
unsafe impl<const N: usize> Send for ChunkedStagingRing<N> {}

impl<const N: usize> ChunkedStagingRing<N> {
    fn alloc(
        &mut self,
        need: usize,
        wait_fn: impl FnOnce(u64),
    ) -> Option<(u64, u64, *mut u8, usize)> {
        if need > self.chunk_size {
            return None;
        }
        if self.chunk_off + need > self.chunk_size {
            self.cur_chunk = (self.cur_chunk + 1) % N;
            self.chunk_off = 0;
            let sig = self.chunk_sig[self.cur_chunk];
            if sig != 0 {
                wait_fn(sig);
                self.chunk_sig[self.cur_chunk] = 0;
            }
        }
        let chunk = self.cur_chunk;
        let off = chunk * self.chunk_size + self.chunk_off;
        self.chunk_off += need;
        // SAFETY: `off + need <= N * self.chunk_size`.
        let ptr = unsafe { self.cpu.add(off) };
        Some((self.handle, off as u64, ptr, chunk))
    }

    fn stamp_mask(&mut self, sig: u64, chunk_mask: u32) {
        if sig == 0 || chunk_mask == 0 {
            return;
        }
        for c in 0..N {
            if (chunk_mask & (1u32 << c)) != 0 {
                self.chunk_sig[c] = self.chunk_sig[c].max(sig);
            }
        }
    }
}

static RT_BLAS_STAGING: OnceLock<Mutex<Option<ChunkedStagingRing<BLAS_STAGING_CHUNKS>>>> = OnceLock::new();
static RT_TLAS_STAGING: OnceLock<Mutex<Option<ChunkedStagingRing<TLAS_STAGING_CHUNKS>>>> = OnceLock::new();

fn alloc_staging(m: &super::Metal, bytes: usize) -> Option<(u64, u64, *mut u8, usize)> {
    let need = (bytes.max(16) + 15) & !15;
    let cell = RT_BLAS_STAGING.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
    let ring = match guard.as_mut() {
        Some(r) => r,
        None => {
            let buf = m.new_buffer_unzeroed(BLAS_STAGING_SIZE)?;
            guard.insert(ChunkedStagingRing {
                handle: buf.handle,
                cpu: buf.cpu as *mut u8,
                chunk_size: BLAS_STAGING_CHUNK_SIZE,
                cur_chunk: 0,
                chunk_off: 0,
                chunk_sig: [0; BLAS_STAGING_CHUNKS],
            })
        }
    };
    ring.alloc(need, |sig| m.rt_wait_blas(sig))
}

fn stamp_blas_staging(sig: u64, chunk_mask: u32) {
    if sig == 0 || chunk_mask == 0 {
        return;
    }
    if let Some(cell) = RT_BLAS_STAGING.get()
        && let Some(ring) = cell.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
    {
        ring.stamp_mask(sig, chunk_mask);
    }
}

fn alloc_tlas_staging(m: &super::Metal, bytes: usize) -> Option<(u64, u64, *mut u8, usize)> {
    let need = (bytes.max(64) + 15) & !15;
    let cell = RT_TLAS_STAGING.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
    let ring = match guard.as_mut() {
        Some(r) => r,
        None => {
            let buf = m.new_buffer_unzeroed(TLAS_STAGING_SIZE)?;
            guard.insert(ChunkedStagingRing {
                handle: buf.handle,
                cpu: buf.cpu as *mut u8,
                chunk_size: TLAS_STAGING_CHUNK_SIZE,
                cur_chunk: 0,
                chunk_off: 0,
                chunk_sig: [0; TLAS_STAGING_CHUNKS],
            })
        }
    };
    ring.alloc(need, |sig| m.rt_wait_tlas(sig))
}

fn stamp_tlas_staging(sig: u64, chunk_mask: u32) {
    if sig == 0 || chunk_mask == 0 {
        return;
    }
    if let Some(cell) = RT_TLAS_STAGING.get()
        && let Some(ring) = cell.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
    {
        ring.stamp_mask(sig, chunk_mask);
    }
}

fn blas_map() -> &'static RwLock<HashMap<u64, BlasEntry>> {
    BLAS_MAP.get_or_init(|| RwLock::new(HashMap::default()))
}

fn blas_alias() -> &'static RwLock<HashMap<u64, u64>> {
    BLAS_ALIAS.get_or_init(|| RwLock::new(HashMap::default()))
}

fn tlas_map() -> &'static Mutex<HashMap<u64, TlasEntry>> {
    TLAS_MAP.get_or_init(|| Mutex::new(HashMap::default()))
}

/// Maps standard DXGI triangle vertex formats directly to Metal's native
/// `MTLAttributeFormat` enum index (zero-copy, zero CPU decode):
/// returns `(bridge_vertex_format, min_stride_bytes)`.
fn native_vertex_format(dxgi_fmt: u32) -> Option<(u64, u64)> {
    match dxgi_fmt {
        6 => Some((0, 12)),  // DXGI_FORMAT_R32G32B32_FLOAT -> Float3
        2 => Some((0, 16)),  // DXGI_FORMAT_R32G32B32A32_FLOAT -> Float3 (stride >= 16)
        10 => Some((1, 8)),  // DXGI_FORMAT_R16G16B16A16_FLOAT -> Half3
        13 => Some((2, 8)),  // DXGI_FORMAT_R16G16B16A16_SNORM -> Short3Normalized
        11 => Some((3, 8)),  // DXGI_FORMAT_R16G16B16A16_UNORM -> UShort3Normalized
        34 => Some((5, 4)),  // DXGI_FORMAT_R16G16_FLOAT -> Half2
        37 => Some((6, 4)),  // DXGI_FORMAT_R16G16_SNORM -> Short2Normalized
        35 => Some((7, 4)),  // DXGI_FORMAT_R16G16_UNORM -> UShort2Normalized
        _ => None,
    }
}

/// D3D12 `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct D3d12Inputs {
    /// `0` = TOP_LEVEL, `1` = BOTTOM_LEVEL.
    ty: u32,
    flags: u32,
    num_descs: u32,
    /// `0` = ARRAY, `1` = ARRAY_OF_POINTERS.
    descs_layout: u32,
    /// InstanceDescs VA (TLAS) or pointer to `D3D12_RAYTRACING_GEOMETRY_DESC` array (BLAS).
    data: u64,
}

/// D3D12 `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct D3d12BuildDesc {
    dest_va: u64,
    inputs: D3d12Inputs,
    src_va: u64,
    scratch_va: u64,
}

/// D3D12 `D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct D3d12TrianglesDesc {
    transform3x4_va: u64,
    index_format: u32,
    vertex_format: u32,
    index_count: u32,
    vertex_count: u32,
    index_buffer_va: u64,
    vertex_buffer_va: u64,
    vertex_stride: u64,
}

/// D3D12 `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct D3d12GeomDesc {
    /// `0` = TRIANGLES, `1` = PROCEDURAL_PRIMITIVE_AABBS.
    ty: u32,
    /// Bit 0 = OPAQUE, Bit 1 = NO_DUPLICATE_ANYHIT_INVOCATION.
    flags: u32,
    tris: D3d12TrianglesDesc,
}

/// D3D12 `D3D12_RAYTRACING_INSTANCE_DESC` (64 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct D3d12InstanceDesc {
    transform: [[f32; 4]; 3],
    id_and_mask: u32,
    contrib_and_flags: u32,
    blas_va: u64,
}

/// Records the original `XboxBvhBuilder.dll` export address and returns our
/// hook function pointer if `symbol` is one of the four RT builder exports.
pub fn hook_symbol(symbol: &str, original: usize) -> Option<usize> {
    if !enabled() || original == 0 {
        return None;
    }
    if symbol.starts_with("?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@") {
        ORIG_PREBUILD.store(original, Ordering::Release);
        return Some(prebuild as *const () as usize);
    }
    if symbol.starts_with("?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@") {
        ORIG_BUILD.store(original, Ordering::Release);
        return Some(build as *const () as usize);
    }
    if symbol.starts_with("?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@") {
        ORIG_REHYDRATE.store(original, Ordering::Release);
        return Some(rehydrate as *const () as usize);
    }
    if symbol.starts_with("?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@") {
        ORIG_COPY.store(original, Ordering::Release);
        return Some(copy as *const () as usize);
    }
    None
}

/// Returns RT acceleration structure telemetry for periodic frame summaries.
pub fn stats() -> RtStats {
    let blas = BLAS_BUILT.load(Ordering::Relaxed);
    let tlas = TLAS_BUILT.load(Ordering::Relaxed);
    let tlas_skip = TLAS_SKIPPED.load(Ordering::Relaxed);
    let compact = BLAS_COMPACTED.load(Ordering::Relaxed);
    let blas_mb = BLAS_TOTAL_BYTES.load(Ordering::Relaxed) >> 20;
    let dropped_fmt = BLAS_DROPPED_FMTS.load(Ordering::Relaxed);
    let blas_ms = BLAS_CPU_US.swap(0, Ordering::Relaxed) / 1000;
    let tlas_ms = TLAS_CPU_US.swap(0, Ordering::Relaxed) / 1000;
    let insts = TLAS_INSTS_TOTAL.load(Ordering::Relaxed);
    let matched = TLAS_MATCHED_TOTAL.load(Ordering::Relaxed);
    let denom = tlas.max(1);
    RtStats {
        blas,
        tlas,
        tlas_skip,
        compact,
        blas_mb,
        dropped_fmt,
        blas_ms,
        tlas_ms,
        avg_insts: insts / denom,
        avg_matched: matched / denom,
    }
}

pub extern "system" fn prebuild(this: usize, inputs: *const u8, stream: *const u8, info: *mut u8) {
    let orig = ORIG_PREBUILD.load(Ordering::Acquire);
    if orig != 0 {
        let f: extern "system" fn(usize, *const u8, *const u8, *mut u8) =
            unsafe { std::mem::transmute(orig) };
        f(this, inputs, stream, info);
    }
}

pub extern "system" fn build(this: usize, list: usize, count: u32, descs: *const u8) {
    shadow_build_batch(count, descs, BATCHED_DESC_STRIDE);
    if hw_rt_all_enabled() {
        return;
    }
    let orig = ORIG_BUILD.load(Ordering::Acquire);
    if orig != 0 {
        let f: extern "system" fn(usize, usize, u32, *const u8) =
            unsafe { std::mem::transmute(orig) };
        f(this, list, count, descs);
    }
}

pub extern "system" fn rehydrate(
    this: usize,
    list: usize,
    count: u32,
    descs: *const u8,
    cpu: *const u64,
) -> i32 {
    shadow_build_batch(count, descs, std::mem::size_of::<D3d12BuildDesc>());
    let orig = ORIG_REHYDRATE.load(Ordering::Acquire);
    if orig != 0 {
        let f: extern "system" fn(usize, usize, u32, *const u8, *const u64) -> i32 =
            unsafe { std::mem::transmute(orig) };
        return f(this, list, count, descs, cpu);
    }
    0
}

/// Clones an existing TLAS lease to `dest` when `CopyRaytracingAccelerationStructure`
/// copies a TLAS so rebuilding `source` cannot retire a header/TLAS still bound at `dest`.
fn copy_tlas_entry(
    map: &mut HashMap<u64, TlasEntry>,
    dest: u64,
    source: u64,
) -> Option<(u64, Option<Arc<TlasLease>>)> {
    if dest == 0 || source == 0 || dest == source {
        return None;
    }
    let (hdr_va, lease) = {
        let src = map.get(&source)?;
        (src.header_gpu_va, Arc::clone(&src.lease))
    };
    let replaced = map
        .insert(
            dest,
            TlasEntry {
                header_gpu_va: hdr_va,
                lease,
                fingerprint: None,
            },
        )
        .map(|old| old.lease);
    Some((hdr_va, replaced))
}

pub extern "system" fn copy(this: usize, list: usize, dest: u64, source: u64, mode: u32) {
    // Alias/register destination VA for both TLAS headers (with shared lease)
    // and compacted/copied BLASes.
    if dest != 0 && source != 0 {
        let copied_tlas = {
            let mut tmap = tlas_map().lock().unwrap_or_else(|e| e.into_inner());
            copy_tlas_entry(&mut tmap, dest, source)
        };
        if let Some((hdr_va, replaced)) = copied_tlas {
            rt::register_tlas_header(dest, hdr_va);
            if let Some(old_lease) = replaced {
                RETIRED_TLAS_CURR
                    .get_or_init(|| Mutex::new(Vec::new()))
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(old_lease);
            }
        } else if let Some(hdr) = rt::lookup_tlas_header(source) {
            rt::register_tlas_header(dest, hdr);
        }
        let mut aliases = blas_alias().write().unwrap_or_else(|e| e.into_inner());
        let root = aliases.get(&source).copied().unwrap_or(source);
        if root != dest {
            aliases.insert(dest, root);
        }
    }
    let orig = ORIG_COPY.load(Ordering::Acquire);
    if orig != 0 {
        let f: extern "system" fn(usize, usize, u64, u64, u32) =
            unsafe { std::mem::transmute(orig) };
        f(this, list, dest, source, mode);
    }
}

/// Bytes per entry of the batched build call's array: the D3D12 build
/// description (48 bytes) followed by the batch's own fields (post-build
/// information count and pointer, and two reserved words). Rehydration
/// passes plain build descriptions.
const BATCHED_DESC_STRIDE: usize = 80;

struct PreparedBlas {
    dest_va: u64,
    geoms: Vec<RtGeomDesc>,
    allow_refit: bool,
    perform_update: bool,
}

/// Transfers ownership of a BLAS entry at `dest_va` to its first reverse alias
/// (from `CopyRaytracingAccelerationStructure`) before `dest_va` is overwritten,
/// repointing any additional aliases to the new owner. Returns the entry that
/// should be retired (if any).
fn preserve_reverse_aliases(
    map: &mut HashMap<u64, BlasEntry>,
    aliases: &mut HashMap<u64, u64>,
    dest_va: u64,
    replaced: Option<BlasEntry>,
) -> Option<BlasEntry> {
    aliases.remove(&dest_va);
    let rev: Vec<u64> = aliases
        .iter()
        .filter_map(|(&k, &v)| (v == dest_va).then_some(k))
        .collect();
    if rev.is_empty() {
        return replaced;
    }
    for &k in &rev {
        aliases.remove(&k);
    }
    let Some(old) = replaced else {
        return None;
    };
    let new_owner = rev[0];
    for &other in &rev[1..] {
        aliases.insert(other, new_owner);
    }
    map.insert(new_owner, old)
}

fn flush_blas_batch(m: &super::Metal, batch: &mut Vec<PreparedBlas>, tlas_gen: u64, batch_chunks: u32) {
    if batch.is_empty() {
        return;
    }
    let t0 = std::time::Instant::now();
    // Always build fresh immutable BLASes on `rt_queue` rather than refitting
    // existing BLAS handles in place: `shadow_build_batch` runs at command-list
    // recording time, so in-place `refitAccelerationStructure` on `rt_queue`
    // can overwrite a BLAS while already-queued `queue`/`compute_queue` RayQuery
    // encoders or older live TLASes are still traversing it (and breaks
    // `AccelLease` immutability / risks topology or size mismatches).
    // Bit 3 (`0x8`): dynamic vertex buffer (waits on prior direct/compute work).
    // Bit 4 (`0x10`): per-frame update (`PERFORM_UPDATE`, uses `UsageNone` /
    // opt-in `PreferFastBuild` instead of `PreferFastIntersection`).
    let mut jobs: Vec<RtBlasJob> = batch
        .iter()
        .map(|p| {
            let flags = (u64::from(p.allow_refit || p.perform_update) << 3)
                | (u64::from(p.perform_update) << 4);
            RtBlasJob {
                geoms_ptr: p.geoms.as_ptr() as u64,
                geom_count: p.geoms.len() as u64,
                flags,
                handle: 0,
                gpu_resource_id: 0,
                as_size: 0,
                ok: 0,
            }
        })
        .collect();

    if let Some(sig) = m.rt_build_blas_batch(&mut jobs, false) {
        stamp_blas_staging(sig, batch_chunks);
        let mut retired: Vec<Arc<AccelLease>> = Vec::new();
        let mut map = blas_map().write().unwrap_or_else(|e| e.into_inner());
        let mut aliases_guard = BLAS_ALIAS.get().map(|a| a.write().unwrap_or_else(|e| e.into_inner()));
        for (prep, job) in batch.iter().zip(jobs.iter()) {
            if job.ok == 0 || job.handle == 0 {
                continue;
            }
            let epoch = NEXT_BLAS_EPOCH.fetch_add(1, Ordering::Relaxed);
            BLAS_BUILT.fetch_add(1, Ordering::Relaxed);
            let new_sz = job.as_size;
            let blas = Blas {
                handle: job.handle,
                gpu_resource_id: job.gpu_resource_id,
                size: new_sz,
            };
            let lease = Arc::new(AccelLease(blas.handle));
            let replaced = map.insert(
                prep.dest_va,
                BlasEntry {
                    blas,
                    lease,
                    refittable: prep.allow_refit || prep.perform_update,
                    compacted: false,
                    epoch: AtomicU64::new(epoch),
                    last_used_tlas: AtomicU64::new(tlas_gen),
                },
            );
            let to_retire = if let Some(aliases) = aliases_guard.as_mut() {
                preserve_reverse_aliases(&mut map, aliases, prep.dest_va, replaced)
            } else {
                replaced
            };
            BLAS_TOTAL_BYTES.fetch_add(new_sz, Ordering::Relaxed);
            if let Some(old) = to_retire {
                BLAS_TOTAL_BYTES
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                        Some(cur.saturating_sub(old.blas.size))
                    })
                    .ok();
                retired.push(old.lease);
            }
        }
        drop(aliases_guard);
        drop(map);
        if !retired.is_empty() {
            RETIRED_BLAS_CURR
                .get_or_init(|| Mutex::new(Vec::new()))
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(retired);
        }
    }
    batch.clear();
    BLAS_CPU_US.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// Shadows `count` build descriptions laid out `stride` bytes apart, each
/// starting with a `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`.
fn shadow_build_batch(count: u32, descs: *const u8, stride: usize) {
    let Some(m) = super::metal() else { return };
    if descs.is_null() || count == 0 || !m.supports_raytracing() {
        return;
    }
    let total_bytes = (count as usize).saturating_mul(stride);
    if stride < std::mem::size_of::<D3d12BuildDesc>() || !is_readable(descs as u64, total_bytes) {
        return;
    }
    let _wc = super::memory::WrapCacheGuard::enter();
    let tlas_gen = TLAS_BUILT.load(Ordering::Relaxed);
    let mut blas_batch: Vec<PreparedBlas> = Vec::new();
    let mut batch_staging = 0usize;
    let mut batch_chunks = 0u32;
    let staging_flush_limit = BLAS_STAGING_CHUNK_SIZE / 2;
    for i in 0..count as usize {
        let d = &unsafe { descs.add(i * stride).cast::<D3d12BuildDesc>().read_unaligned() };
        if d.dest_va == 0 || d.inputs.num_descs == 0 {
            continue;
        }
        match d.inputs.ty {
            1 => {
                if blas_batch.len() >= 32
                    || batch_staging >= staging_flush_limit
                    || batch_chunks.count_ones() >= 2
                {
                    flush_blas_batch(m, &mut blas_batch, tlas_gen, batch_chunks);
                    batch_staging = 0;
                    batch_chunks = 0;
                }
                if let Some((prep, used_staging, used_chunks)) = prepare_blas(m, d) {
                    batch_staging += used_staging;
                    batch_chunks |= used_chunks;
                    blas_batch.push(prep);
                }
            }
            0 => {
                flush_blas_batch(m, &mut blas_batch, tlas_gen, batch_chunks);
                batch_staging = 0;
                batch_chunks = 0;
                shadow_build_tlas(m, d);
            }
            _ => {}
        }
    }
    flush_blas_batch(m, &mut blas_batch, tlas_gen, batch_chunks);
}

/// Decodes Xbox GDK packed index format 53 directly into `out` (`3 * triangles`
/// `R16_UINT` entries). `swap` exchanges corners 0 and 2 (geometry stride bit 15).
/// Any triangle referencing an index `>= vertex_count` is degenerated to
/// `(0, 0, 0)` so Metal's BLAS builder cannot read past `vertex_buf`.
pub(crate) fn decode_format53_indices_into(
    src: &[u8],
    triangles: usize,
    vertex_count: usize,
    swap: bool,
    out: &mut [u16],
) -> bool {
    if src.len() < 12 || out.len() < triangles * 3 || vertex_count == 0 {
        return false;
    }
    let u32_at = |off: usize| -> Option<u32> {
        let bytes: [u8; 4] = src.get(off..off + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes))
    };
    let u16_at = |off: usize| -> Option<u16> {
        let bytes: [u8; 2] = src.get(off..off + 2)?.try_into().ok()?;
        Some(u16::from_le_bytes(bytes))
    };
    let Some(w0) = u32_at(0) else { return false };
    let Some(w1) = u32_at(4) else { return false };
    let blocks = (w0 & 0x1FFFF) as usize;
    let words = w1 as usize;
    let Some(first) = blocks.checked_mul(16).and_then(|b| 12usize.checked_add(b)) else {
        return false;
    };
    let Some(at) = words.checked_mul(4).and_then(|w| first.checked_add(w)) else {
        return false;
    };
    let max_v = vertex_count.min(usize::from(u16::MAX) + 1);
    for t in 0..triangles {
        let dst = t * 3;
        if t >= words {
            out[dst] = 0;
            out[dst + 1] = 0;
            out[dst + 2] = 0;
            continue;
        }
        let Some(tri) = u32_at(first + 4 * t) else { return false };
        let blk = (tri >> 21) as usize;
        let Some(rec0) = u32_at(12 + 16 * blk) else { return false };
        let Some(rec1) = u32_at(16 + 16 * blk) else { return false };
        let base = ((((rec0 >> 14) & 1) << 16) | (rec1 & 0xFFFF)) as usize;
        let mut c0 = (tri & 0x7F) as usize;
        let c1 = ((tri >> 7) & 0x7F) as usize;
        let mut c2 = ((tri >> 14) & 0x7F) as usize;
        if swap {
            std::mem::swap(&mut c0, &mut c2);
        }
        let i0 = u16_at(at + 2 * (base + c0)).unwrap_or(0);
        let i1 = u16_at(at + 2 * (base + c1)).unwrap_or(0);
        let i2 = u16_at(at + 2 * (base + c2)).unwrap_or(0);
        if usize::from(i0) < max_v && usize::from(i1) < max_v && usize::from(i2) < max_v {
            out[dst] = i0;
            out[dst + 1] = i1;
            out[dst + 2] = i2;
        } else {
            out[dst] = 0;
            out[dst + 1] = 0;
            out[dst + 2] = 0;
        }
    }
    true
}

#[cfg(test)]
pub(crate) fn decode_format53_indices(
    src: &[u8],
    triangles: usize,
    vertex_count: usize,
    swap: bool,
) -> Option<Vec<u16>> {
    let mut out = vec![0u16; triangles * 3];
    decode_format53_indices_into(src, triangles, vertex_count, swap, &mut out).then_some(out)
}

/// Decodes Xbox GDK quantized vertex format 16 (32-byte header immediately
/// preceding `verts` + 8-byte vertices at `stride`) directly into `out`.
pub(crate) fn decode_format16_vertices_into(
    header: &[u32; 8],
    verts: &[u8],
    count: usize,
    stride: usize,
    out: &mut [[f32; 3]],
) {
    let offset = [
        f32::from_bits(header[0]),
        f32::from_bits(header[1]),
        f32::from_bits(header[2]),
    ];
    let mode = header[3];
    let scale = [
        f32::from_bits(header[4]),
        f32::from_bits(header[5]),
        f32::from_bits(header[6]),
    ];
    let step = stride.max(8);
    for (v, dst) in out.iter_mut().take(count).enumerate() {
        let off = v * step;
        let Some(chunk) = verts.get(off..off + 8) else {
            *dst = [0.0; 3];
            continue;
        };
        let d0 = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let d1 = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let q = [d0 >> 8, ((d1 & 0xFFFF) << 8) | (d0 & 0xFF), d1 >> 16];
        let p = [
            q[0] as f32 * scale[0] + offset[0],
            q[1] as f32 * scale[1] + offset[1],
            q[2] as f32 * scale[2] + offset[2],
        ];
        let mut r = match mode {
            0 => [p[2], p[1], p[0]],
            1 => [p[1], p[2], p[0]],
            _ => p,
        };
        if is_invalid_vertex(r) {
            r = [f32::NAN; 3];
        }
        *dst = r;
    }
}

#[cfg(test)]
pub(crate) fn decode_format16_vertices(
    header: &[u32; 8],
    verts: &[u8],
    count: usize,
    stride: usize,
) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0f32; 3]; count];
    decode_format16_vertices_into(header, verts, count, stride, &mut out);
    out
}

fn prepare_blas(m: &super::Metal, d: &D3d12BuildDesc) -> Option<(PreparedBlas, usize, u32)> {
    let t0 = std::time::Instant::now();
    if d.inputs.data == 0 {
        return None;
    }
    let n = d.inputs.num_descs as usize;
    let table_bytes = if d.inputs.descs_layout == 1 {
        n.saturating_mul(8)
    } else {
        n.saturating_mul(std::mem::size_of::<D3d12GeomDesc>())
    };
    if !is_readable(d.inputs.data, table_bytes) {
        return None;
    }
    let mut geoms = Vec::with_capacity(n);
    let mut staging_used = 0usize;
    let mut staging_chunks = 0u32;
    for i in 0..n {
        let g = unsafe {
            if d.inputs.descs_layout == 1 {
                let ptr = *(d.inputs.data as *const *const D3d12GeomDesc).add(i);
                if ptr.is_null() || !is_readable(ptr as u64, std::mem::size_of::<D3d12GeomDesc>()) {
                    continue;
                }
                *ptr
            } else {
                *(d.inputs.data as *const D3d12GeomDesc).add(i)
            }
        };
        if g.ty != 0 || g.tris.vertex_buffer_va == 0 || g.tris.vertex_count == 0 {
            continue;
        }
        let swap_corners = (g.tris.vertex_stride & 0x8000) != 0;
        let stride = g.tris.vertex_stride & 0x7FFF;

        // Pass standard DXGI vertex formats zero-copy via native MTLAttributeFormat;
        // sanitize `Float3`/`Float4` buffers containing uninitialized/sentinel
        // coordinates (e.g. `[1e6, 1e6, 1e6]`) so Metal never builds world-spanning
        // AABBs, and decode Xbox quantized format 16 into Float3 staging.
        let (vhandle, voff, vstride, vfmt) = if let Some((mtl_fmt, min_stride)) = native_vertex_format(g.tris.vertex_format) {
            let eff_stride = stride.max(min_stride);
            let vc = g.tris.vertex_count as usize;
            let vbytes = u64::from(g.tris.vertex_count).saturating_mul(eff_stride).max(min_stride);
            let mut sanitized: Option<(u64, u64, u64, u64)> = None;
            if (g.tris.vertex_format == 6 || g.tris.vertex_format == 2)
                && vc > 0
                && is_readable(g.tris.vertex_buffer_va, vbytes as usize)
            {
                let vsrc = unsafe {
                    std::slice::from_raw_parts(g.tris.vertex_buffer_va as *const u8, vbytes as usize)
                };
                let bad_count = count_invalid_float3_vertices(vsrc, vc, eff_stride as usize);
                if bad_count == vc {
                    // Entire geometry is uninitialized/sentinel vertices -> skip cleanly.
                    continue;
                } else if bad_count > 0 {
                    let bytes = (vc * 12).max(16);
                    let Some((sh, soff, sptr, chunk)) = alloc_staging(m, bytes) else {
                        continue;
                    };
                    // SAFETY: `sptr` is 16-byte aligned and holds at least `vc * 12` bytes.
                    let dst = unsafe { std::slice::from_raw_parts_mut(sptr.cast::<[f32; 3]>(), vc) };
                    sanitize_float3_vertices_into(vsrc, vc, eff_stride as usize, dst);
                    staging_used += bytes;
                    staging_chunks |= 1u32 << chunk;
                    sanitized = Some((sh, soff, 12, 0u64));
                }
            }
            if let Some(s) = sanitized {
                s
            } else if let Some(vplace) = super::memory::translate(g.tris.vertex_buffer_va, vbytes) {
                (vplace.handle, vplace.offset, eff_stride, mtl_fmt)
            } else if is_readable(g.tris.vertex_buffer_va, vbytes as usize)
                && let Some((sh, soff, sptr, chunk)) = alloc_staging(m, vbytes as usize)
            {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        g.tris.vertex_buffer_va as *const u8,
                        sptr,
                        vbytes as usize,
                    );
                }
                staging_used += vbytes as usize;
                staging_chunks |= 1u32 << chunk;
                (sh, soff, eff_stride, mtl_fmt)
            } else {
                continue;
            }
        } else if g.tris.vertex_format == 16 && g.tris.vertex_buffer_va >= 32 {
            let eff_stride = stride.max(8);
            let vc = g.tris.vertex_count as usize;
            let vlen = vc.saturating_mul(eff_stride as usize);
            if !is_readable(g.tris.vertex_buffer_va - 32, 32 + vlen) {
                continue;
            }
            let hdr_ptr = (g.tris.vertex_buffer_va - 32) as *const [u32; 8];
            let hdr = unsafe { hdr_ptr.read_unaligned() };
            let vsrc = unsafe {
                std::slice::from_raw_parts(g.tris.vertex_buffer_va as *const u8, vlen)
            };
            let bytes = (vc * 12).max(16);
            let Some((sh, soff, sptr, chunk)) = alloc_staging(m, bytes) else {
                continue;
            };
            // SAFETY: `sptr` is 16-byte aligned and holds at least `vc * 12` bytes.
            let dst = unsafe { std::slice::from_raw_parts_mut(sptr.cast::<[f32; 3]>(), vc) };
            decode_format16_vertices_into(&hdr, vsrc, vc, eff_stride as usize, dst);
            staging_used += bytes;
            staging_chunks |= 1u32 << chunk;
            (sh, soff, 12, 0u64)
        } else {
            let dropped = BLAS_DROPPED_FMTS.fetch_add(1, Ordering::Relaxed);
            if dropped < 8 {
                tracing::warn!(vertex_format = g.tris.vertex_format, stride, "rt: unsupported BLAS vertex format dropped");
            }
            continue;
        };

        let (ihandle, ioff, itype, icount) = if g.tris.index_buffer_va != 0 && g.tris.index_count > 0 {
            if g.tris.index_format == 53 {
                let tris = (g.tris.index_count as usize) / 3;
                if !is_readable(g.tris.index_buffer_va, 12) {
                    continue;
                }
                let hdr = unsafe {
                    std::slice::from_raw_parts(g.tris.index_buffer_va as *const u8, 12)
                };
                let blocks = (u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) & 0x1FFFF) as usize;
                let words = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
                let Some(est) = 12usize
                    .checked_add(blocks.saturating_mul(16))
                    .and_then(|v| v.checked_add(words.checked_mul(4)?))
                    .and_then(|v| v.checked_add(tris.checked_mul(6)?.max(1024)))
                else {
                    continue;
                };
                if !is_readable(g.tris.index_buffer_va, est) {
                    continue;
                }
                let isrc = unsafe {
                    std::slice::from_raw_parts(g.tris.index_buffer_va as *const u8, est)
                };
                let idx_count = tris * 3;
                let bytes = (idx_count * 2).max(16);
                let Some((sh, soff, sptr, chunk)) = alloc_staging(m, bytes) else {
                    continue;
                };
                // SAFETY: `sptr` is 16-byte aligned and holds at least `idx_count * 2` bytes.
                let dst = unsafe { std::slice::from_raw_parts_mut(sptr.cast::<u16>(), idx_count) };
                if !decode_format53_indices_into(isrc, tris, g.tris.vertex_count as usize, swap_corners, dst) {
                    continue;
                }
                staging_used += bytes;
                staging_chunks |= 1u32 << chunk;
                (sh, soff, 1u64, idx_count as u64)
            } else {
                let (it, esz) = match g.tris.index_format {
                    57 => (1u64, 2u64), // R16_UINT
                    42 => (2u64, 4u64), // R32_UINT
                    _ => continue,
                };
                let ibytes = u64::from(g.tris.index_count).saturating_mul(esz).max(esz);
                if let Some(iplace) = super::memory::translate(g.tris.index_buffer_va, ibytes) {
                    (iplace.handle, iplace.offset, it, u64::from(g.tris.index_count))
                } else if is_readable(g.tris.index_buffer_va, ibytes as usize)
                    && let Some((sh, soff, sptr, chunk)) = alloc_staging(m, ibytes as usize)
                {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            g.tris.index_buffer_va as *const u8,
                            sptr,
                            ibytes as usize,
                        );
                    }
                    staging_used += ibytes as usize;
                    staging_chunks |= 1u32 << chunk;
                    (sh, soff, it, u64::from(g.tris.index_count))
                } else {
                    continue;
                }
            }
        } else {
            (0, 0, 0, 0)
        };
        let (thandle, toff) = if g.tris.transform3x4_va != 0 {
            if let Some(tplace) = super::memory::translate(g.tris.transform3x4_va, 48) {
                (tplace.handle, tplace.offset)
            } else if is_readable(g.tris.transform3x4_va, 48)
                && let Some((sh, soff, sptr, chunk)) = alloc_staging(m, 48)
            {
                unsafe {
                    std::ptr::copy_nonoverlapping(g.tris.transform3x4_va as *const u8, sptr, 48);
                }
                staging_used += 48;
                staging_chunks |= 1u32 << chunk;
                (sh, soff)
            } else {
                (0, 0)
            }
        } else {
            (0, 0)
        };
        geoms.push(RtGeomDesc {
            vertex_buf: vhandle,
            vertex_offset: voff,
            vertex_stride: vstride,
            vertex_count: u64::from(g.tris.vertex_count),
            index_buf: ihandle,
            index_offset: ioff,
            index_count: icount,
            index_type: itype,
            transform_buf: thandle,
            transform_offset: toff,
            opaque: u64::from(g.flags & 3),
            vertex_format: vfmt,
        });
    }
    if geoms.is_empty() {
        BLAS_CPU_US.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        return None;
    }
    let allow_refit = (d.inputs.flags & BUILD_FLAG_ALLOW_UPDATE) != 0;
    let perform_update = (d.inputs.flags & BUILD_FLAG_PERFORM_UPDATE) != 0;
    BLAS_CPU_US.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some((
        PreparedBlas {
            dest_va: d.dest_va,
            geoms,
            allow_refit,
            perform_update,
        },
        staging_used,
        staging_chunks,
    ))
}

/// Phase 2 of two-phase non-blocking BLAS compaction: polls `rt_event` without
/// blocking and, when the previous query CB has finished, compacts all BLASes
/// that reclaim >= 4 KiB in a single async command buffer on `rt_queue`.
fn poll_pending_compactions(m: &super::Metal) {
    let mut state = pending_compact().lock().unwrap_or_else(|e| e.into_inner());
    if state.items.is_empty() {
        return;
    }
    if m.rt_event_signaled() < state.sig {
        return;
    }
    let Some(buf_cpu) = state.buf.as_ref().map(|b| b.cpu) else {
        state.items.clear();
        return;
    };
    let items = std::mem::take(&mut state.items);
    let mut jobs: Vec<RtCompactJob> = Vec::with_capacity(items.len());
    let mut job_indices: Vec<usize> = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        // SAFETY: `buf_cpu` holds `COMPACT_BATCH_MAX` `u64` entries and the
        // GPU write signaled `state.sig` before we reached here.
        let compact_sz = unsafe { *buf_cpu.add(idx) };
        if compact_sz > 0 && compact_sz + 4096 < item.orig_size {
            jobs.push(RtCompactJob {
                src_handle: item.orig_handle,
                compact_size: compact_sz,
                dst_handle: 0,
                gpu_resource_id: 0,
                ok: 0,
            });
            job_indices.push(idx);
        }
    }
    drop(state);

    let copied = !jobs.is_empty() && m.rt_compact_copy(&mut jobs, false);
    let mut retired: Vec<Arc<AccelLease>> = Vec::new();
    let mut discard: Vec<Handle> = Vec::new();
    {
        let mut map = blas_map().write().unwrap_or_else(|e| e.into_inner());
        // Mark every queried BLAS `compacted = true` so entries with < 4 KiB
        // savings are not re-queried on future frames.
        for item in &items {
            if let Some(entry) = map.get_mut(&item.va)
                && entry.blas.handle == item.orig_handle
                && entry.epoch.load(Ordering::Acquire) == item.orig_epoch
            {
                entry.compacted = true;
            }
        }
        if copied {
            for (job, item_idx) in jobs.iter().zip(job_indices.iter().copied()) {
                if job.ok == 0 || job.dst_handle == 0 {
                    continue;
                }
                let item = &items[item_idx];
                if let Some(entry) = map.get_mut(&item.va)
                    && entry.blas.handle == item.orig_handle
                    && entry.epoch.load(Ordering::Acquire) == item.orig_epoch
                {
                    let old_sz = entry.blas.size;
                    let new_sz = job.compact_size;
                    let new_blas = Blas {
                        handle: job.dst_handle,
                        gpu_resource_id: job.gpu_resource_id,
                        size: new_sz,
                    };
                    let new_lease = Arc::new(AccelLease(new_blas.handle));
                    let new_ep = NEXT_BLAS_EPOCH.fetch_add(1, Ordering::Relaxed);
                    entry.blas = new_blas;
                    let old_lease = std::mem::replace(&mut entry.lease, new_lease);
                    entry.epoch.store(new_ep, Ordering::Release);
                    BLAS_TOTAL_BYTES
                        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                            Some(cur.saturating_sub(old_sz).saturating_add(new_sz))
                        })
                        .ok();
                    BLAS_COMPACTED.fetch_add(1, Ordering::Relaxed);
                    retired.push(old_lease);
                } else {
                    discard.push(job.dst_handle);
                }
            }
        }
    }
    for h in discard {
        super::memory::bury_view(h);
    }
    if !retired.is_empty() {
        RETIRED_BLAS_CURR
            .get_or_init(|| Mutex::new(Vec::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(retired);
    }
}

/// Phase 1 of two-phase non-blocking BLAS compaction: enqueues one async
/// `writeCompactedAccelerationStructureSize` CB if no compaction batch is in flight.
fn enqueue_compaction_query(m: &super::Metal, candidates: Vec<PendingCompactItem>) {
    if candidates.is_empty() {
        return;
    }
    let mut state = pending_compact().lock().unwrap_or_else(|e| e.into_inner());
    if !state.items.is_empty() {
        return;
    }
    if state.buf.is_none() {
        let Some(buf) = m.new_buffer(COMPACT_BATCH_MAX * 8) else {
            return;
        };
        state.buf = Some(CompactSizeBuf {
            handle: buf.handle,
            cpu: buf.cpu as *mut u64,
        });
    }
    let buf = state.buf.as_ref().unwrap();
    let buf_handle = buf.handle;
    // Zero the readback slots before submitting so a GPU error on the query CB
    // (which still bumps `rt_event`) cannot expose stale sizes from an earlier batch.
    for i in 0..candidates.len().min(COMPACT_BATCH_MAX) {
        // SAFETY: `buf.cpu` holds `COMPACT_BATCH_MAX` `u64` entries and no query CB is in flight.
        unsafe { *buf.cpu.add(i) = 0 };
    }
    let handles: Vec<Handle> = candidates.iter().map(|c| c.orig_handle).collect();
    if let Some(sig) = m.rt_compact_query(&handles, buf_handle, 0, false) {
        state.sig = sig;
        state.items = candidates;
    }
}

fn shadow_build_tlas(m: &super::Metal, d: &D3d12BuildDesc) {
    let t0 = std::time::Instant::now();
    if d.inputs.data == 0 {
        return;
    }
    let n = d.inputs.num_descs as usize;
    let table_bytes = if d.inputs.descs_layout == 1 {
        n.saturating_mul(8)
    } else {
        n.saturating_mul(std::mem::size_of::<D3d12InstanceDesc>())
    };
    if !is_readable(d.inputs.data, table_bytes) {
        return;
    }

    // Complete any finished async compaction query before scanning instances
    // so compacted BLASes are immediately picked up by this TLAS.
    if blas_compact_enabled() {
        poll_pending_compactions(m);
    }

    struct TlasScratch {
        blas_handles: Vec<u64>,
        blas_handle_epochs: Vec<(u64, u64)>,
        blas_index: HashMap<u64, u32>,
        metal_insts: Vec<MetalInstanceDesc>,
        instance_contribs: Vec<u32>,
    }
    thread_local! {
        static TLAS_SCRATCH: RefCell<TlasScratch> = RefCell::new(TlasScratch {
            blas_handles: Vec::new(),
            blas_handle_epochs: Vec::new(),
            blas_index: HashMap::default(),
            metal_insts: Vec::new(),
            instance_contribs: Vec::new(),
        });
    }
    let tlas_gen = TLAS_BUILT.load(Ordering::Relaxed);
    TLAS_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.blas_handles.clear();
        scratch.blas_handle_epochs.clear();
        scratch.blas_index.clear();
        scratch.metal_insts.clear();
        scratch.metal_insts.reserve(n);
        scratch.instance_contribs.clear();
        scratch.instance_contribs.reserve(n);
        let TlasScratch {
            blas_handles,
            blas_handle_epochs,
            blas_index,
            metal_insts,
            instance_contribs,
        } = &mut *scratch;
        let mut matched_insts = 0u64;
        let budget = blas_budget_bytes();
        let mut blas_leases: Vec<Arc<AccelLease>> = Vec::new();
        let mut compact_candidates: Vec<PendingCompactItem> = Vec::new();
        let (need_count_evict, need_byte_evict) = {
            let cur_bytes = BLAS_TOTAL_BYTES.load(Ordering::Relaxed);
            // Proactively compact static BLASes once memory reaches 64 MiB so
            // outdoor traversal stays tight in Apple Silicon's SLC/L2 cache.
            let want_compact = blas_compact_enabled()
                && cur_bytes >= (64u64 << 20)
                && pending_compact()
                    .try_lock()
                    .is_ok_and(|st| st.items.is_empty());
            let map = blas_map().read().unwrap_or_else(|e| e.into_inner());
            let aliases = blas_alias().read().unwrap_or_else(|e| e.into_inner());
            for i in 0..n {
                let inst = unsafe {
                    if d.inputs.descs_layout == 1 {
                        let ptr = *(d.inputs.data as *const *const D3d12InstanceDesc).add(i);
                        if ptr.is_null() || !is_readable(ptr as u64, std::mem::size_of::<D3d12InstanceDesc>()) {
                            metal_insts.push(MetalInstanceDesc::default());
                            instance_contribs.push(0);
                            continue;
                        }
                        *ptr
                    } else {
                        *(d.inputs.data as *const D3d12InstanceDesc).add(i)
                    }
                };
                let mask = ((inst.id_and_mask >> 24) & 0xFF) as u8;
                if mask == 0 || inst.blas_va == 0 {
                    metal_insts.push(MetalInstanceDesc::default());
                    instance_contribs.push(0);
                    continue;
                }
                let resolved_va = aliases.get(&inst.blas_va).copied().unwrap_or(inst.blas_va);
                let Some(entry) = map.get(&resolved_va) else {
                    metal_insts.push(MetalInstanceDesc::default());
                    instance_contribs.push(0);
                    continue;
                };
                entry.last_used_tlas.store(tlas_gen, Ordering::Relaxed);
                let blas = &entry.blas;
                let ep = entry.epoch.load(Ordering::Acquire);
                if want_compact
                    && !entry.refittable
                    && !entry.compacted
                    && blas.size >= (32 << 10)
                    && compact_candidates.len() < COMPACT_BATCH_MAX
                    && !compact_candidates.iter().any(|c| c.va == resolved_va)
                {
                    compact_candidates.push(PendingCompactItem {
                        va: resolved_va,
                        orig_handle: blas.handle,
                        orig_size: blas.size,
                        orig_epoch: ep,
                        _lease: Arc::clone(&entry.lease),
                    });
                }
                matched_insts += 1;
                let idx = *blas_index.entry(blas.handle).or_insert_with(|| {
                    let id = blas_handles.len() as u32;
                    blas_handles.push(blas.handle);
                    blas_handle_epochs.push((blas.handle, ep));
                    blas_leases.push(Arc::clone(&entry.lease));
                    id
                });
                let inst_flags = (inst.contrib_and_flags >> 24) & 0xF;
                let inst_contrib = inst.contrib_and_flags & 0x00FF_FFFF;
                let user_id = inst.id_and_mask & 0x00FF_FFFF;
                metal_insts.push(MetalInstanceDesc::from_d3d12_row_major(
                    inst.transform,
                    mask,
                    idx,
                    inst_flags,
                    user_id,
                ));
                instance_contribs.push(inst_contrib);
            }
            (map.len() > 4096 && tlas_gen > 2400, cur_bytes > budget)
        };
        if !compact_candidates.is_empty() {
            enqueue_compaction_query(m, compact_candidates);
        }
        // Evict oldest unleased BLASes whenever byte budget is exceeded (down
        // to 80% of cap) or when a huge stale safety threshold is hit.
        // Filtering `Arc::strong_count(&e.lease) == 1` guarantees no live or
        // static-skipped TLAS can ever reference an evicted BLAS.
        if need_count_evict || need_byte_evict {
            let mut evicted: Vec<Arc<AccelLease>> = Vec::new();
            let mut evicted_vas: Vec<u64> = Vec::new();
            let mut freed_bytes = 0u64;
            let mut map = blas_map().write().unwrap_or_else(|e| e.into_inner());
            if need_count_evict {
                let cutoff = tlas_gen - 2400;
                map.retain(|&va, e| {
                    if e.last_used_tlas.load(Ordering::Relaxed) < cutoff && Arc::strong_count(&e.lease) == 1 {
                        evicted.push(Arc::clone(&e.lease));
                        evicted_vas.push(va);
                        freed_bytes = freed_bytes.saturating_add(e.blas.size);
                        false
                    } else {
                        true
                    }
                });
            }
            let remaining = BLAS_TOTAL_BYTES.load(Ordering::Relaxed).saturating_sub(freed_bytes);
            if remaining > budget {
                let target = (budget * 4) / 5;
                let snapshot: Vec<(u64, u64, u64)> = map
                    .iter()
                    .filter(|(_, e)| Arc::strong_count(&e.lease) == 1)
                    .map(|(&va, e)| (va, e.last_used_tlas.load(Ordering::Relaxed), e.blas.size))
                    .collect();
                for va in select_evictable_blases(&snapshot, tlas_gen, remaining, target) {
                    if let Some(e) = map.remove(&va) {
                        evicted.push(e.lease);
                        evicted_vas.push(va);
                        freed_bytes = freed_bytes.saturating_add(e.blas.size);
                    }
                }
            }
            drop(map);
            if !evicted_vas.is_empty()
                && let Some(aliases) = BLAS_ALIAS.get()
            {
                let mut a = aliases.write().unwrap_or_else(|e| e.into_inner());
                a.retain(|k, v| !evicted_vas.contains(k) && !evicted_vas.contains(v));
            }
            if freed_bytes > 0 {
                BLAS_TOTAL_BYTES
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                        Some(cur.saturating_sub(freed_bytes))
                    })
                    .ok();
            }
            if !evicted.is_empty() {
                RETIRED_BLAS_CURR
                    .get_or_init(|| Mutex::new(Vec::new()))
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(evicted);
            }
        }
        if blas_handles.is_empty() {
            return;
        }
        // Trim trailing inactive dummy slots (`mask == 0`) while preserving
        // exact `InstanceIndex` for every live instance.
        while metal_insts.last().is_some_and(|inst| inst.mask == 0) {
            metal_insts.pop();
            instance_contribs.pop();
        }
        if metal_insts.is_empty() {
            return;
        }
        // Skip bit-identical TLAS rebuilds when instances, transforms, masks,
        // instance contributions, and all referenced BLAS handles + epochs match.
        let fp_hash = TlasFingerprint::compute_hash(metal_insts, blas_handle_epochs, instance_contribs);
        if skip_static_tlas_enabled() {
            let guard = tlas_map().lock().unwrap_or_else(|e| e.into_inner());
            if let Some(prev) = guard.get(&d.dest_va)
                && prev
                    .fingerprint
                    .as_ref()
                    .is_some_and(|fp| fp.matches(fp_hash, metal_insts, blas_handle_epochs, instance_contribs))
            {
                let hdr_va = prev.header_gpu_va;
                drop(guard);
                rt::register_tlas_header(d.dest_va, hdr_va);
                TLAS_SKIPPED.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        let byte_len = (metal_insts.len() * std::mem::size_of::<MetalInstanceDesc>()).max(64);
        let Some((sh, soff, sptr, tlas_chunk)) = alloc_tlas_staging(m, byte_len) else {
            return;
        };
        unsafe {
            std::ptr::copy_nonoverlapping(
                metal_insts.as_ptr().cast::<u8>(),
                sptr,
                metal_insts.len() * std::mem::size_of::<MetalInstanceDesc>(),
            );
        }
        // Always build fresh TLASes without `MTLAccelerationStructureUsageRefit`
        // so Apple Silicon produces a tighter top-level BVH.
        if let Some(tlas) = m.rt_build_tlas(
            sh,
            soff,
            metal_insts.len() as u64,
            blas_handles,
            instance_contribs,
            false,
            false,
        ) {
            stamp_tlas_staging(tlas.tlas_sig, 1u32 << tlas_chunk);
            TLAS_BUILT.fetch_add(1, Ordering::Relaxed);
            TLAS_INSTS_TOTAL.fetch_add(n as u64, Ordering::Relaxed);
            TLAS_MATCHED_TOTAL.fetch_add(matched_insts, Ordering::Relaxed);
            rt::register_tlas_header(d.dest_va, tlas.header_gpu_va);
            let lease = Arc::new(TlasLease {
                handle: tlas.handle,
                header_handle: tlas.header_handle,
                _blas_leases: blas_leases,
            });
            let entry = TlasEntry {
                header_gpu_va: tlas.header_gpu_va,
                lease,
                fingerprint: Some(TlasFingerprint {
                    hash: fp_hash,
                    insts: metal_insts.clone(),
                    blas_handle_epochs: blas_handle_epochs.clone(),
                    contribs: instance_contribs.clone(),
                }),
            };
            let replaced_tlas = tlas_map()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(d.dest_va, entry);
            // Advance the two-generation TLAS and BLAS retirement rings before
            // replaced leases enter `GRAVE`. Any lease still cloned into another
            // live or copied `TlasEntry` stays alive until all holders drop it.
            let tprev = RETIRED_TLAS_PREV.get_or_init(|| Mutex::new(Vec::new()));
            let tcurr = RETIRED_TLAS_CURR.get_or_init(|| Mutex::new(Vec::new()));
            let mut to_drop_tlas = Vec::new();
            {
                let mut tp = tprev.lock().unwrap_or_else(|e| e.into_inner());
                let mut tc = tcurr.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(old) = replaced_tlas {
                    tc.push(old.lease);
                }
                std::mem::swap(&mut *tp, &mut to_drop_tlas);
                std::mem::swap(&mut *tp, &mut *tc);
            }
            drop(to_drop_tlas);
            let prev = RETIRED_BLAS_PREV.get_or_init(|| Mutex::new(Vec::new()));
            let curr = RETIRED_BLAS_CURR.get_or_init(|| Mutex::new(Vec::new()));
            let mut to_drop = Vec::new();
            {
                let mut p = prev.lock().unwrap_or_else(|e| e.into_inner());
                let mut c = curr.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::swap(&mut *p, &mut to_drop);
                std::mem::swap(&mut *p, &mut *c);
            }
            drop(to_drop);
        }
    });
    TLAS_CPU_US.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_format16_quantized_vertices() {
        let header: [u32; 8] = [
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            3.0f32.to_bits(),
            2, // identity swizzle (p0, p1, p2)
            0.5f32.to_bits(),
            0.25f32.to_bits(),
            1.0f32.to_bits(),
            0,
        ];
        // q = [10, 20, 30] -> d0 = (10 << 8) | (20 & 0xFF), d1 = (30 << 16) | (20 >> 8)
        let d0: u32 = (10 << 8) | 20;
        let d1: u32 = 30 << 16;
        let mut verts = Vec::new();
        verts.extend_from_slice(&d0.to_le_bytes());
        verts.extend_from_slice(&d1.to_le_bytes());
        let out = decode_format16_vertices(&header, &verts, 1, 8);
        assert_eq!(out, vec![[6.0, 7.0, 33.0]]);
    }

    #[test]
    fn decodes_format53_packed_indices() {
        let mut src = Vec::new();
        src.extend_from_slice(&1u32.to_le_bytes()); // 1 block
        src.extend_from_slice(&1u32.to_le_bytes()); // 1 triangle word
        src.extend_from_slice(&0u32.to_le_bytes()); // pad
        // Block record 0 (16 bytes): base = 0
        src.extend_from_slice(&[0u8; 16]);
        // Triangle 0: block 0, corners (0, 1, 2)
        let tri: u32 = 0 | (1 << 7) | (2 << 14);
        src.extend_from_slice(&tri.to_le_bytes());
        // 16-bit index table: [10, 20, 30]
        for idx in [10u16, 20, 30] {
            src.extend_from_slice(&idx.to_le_bytes());
        }
        assert_eq!(decode_format53_indices(&src, 1, 64, false), Some(vec![10, 20, 30]));
        assert_eq!(decode_format53_indices(&src, 1, 64, true), Some(vec![30, 20, 10]));
        // Out-of-bounds vertex index must degenerate the triangle cleanly.
        assert_eq!(decode_format53_indices(&src, 1, 25, false), Some(vec![0, 0, 0]));
    }

    #[test]
    fn tlas_fingerprint_detects_instance_and_blas_epoch_changes() {
        let m = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let insts = vec![MetalInstanceDesc::from_d3d12_row_major(m, 0xFF, 0, 4, 7)];
        let epochs = vec![(100u64, 1u64)];
        let contribs = vec![3u32];
        let h = TlasFingerprint::compute_hash(&insts, &epochs, &contribs);
        let fp = TlasFingerprint {
            hash: h,
            insts: insts.clone(),
            blas_handle_epochs: epochs.clone(),
            contribs: contribs.clone(),
        };
        assert!(fp.matches(h, &insts, &epochs, &contribs));

        // Refitted BLAS bumps epoch -> must NOT match.
        let epochs2 = vec![(100u64, 2u64)];
        let h2 = TlasFingerprint::compute_hash(&insts, &epochs2, &contribs);
        assert!(!fp.matches(h2, &insts, &epochs2, &contribs));

        // Moved instance transform -> must NOT match.
        let m2 = [[1.0, 0.0, 0.0, 0.5], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let insts2 = vec![MetalInstanceDesc::from_d3d12_row_major(m2, 0xFF, 0, 4, 7)];
        let h3 = TlasFingerprint::compute_hash(&insts2, &epochs, &contribs);
        assert!(!fp.matches(h3, &insts2, &epochs, &contribs));
    }

    #[test]
    fn select_evictable_blases_enforces_byte_budget_oldest_first() {
        let entries = [
            (0x1000, 50, 500),
            (0x2000, 10, 400),
            (0x3000, 20, 400),
            (0x4000, 100, 900), // current TLAS gen -> must NOT be evicted
        ];
        let picked = select_evictable_blases(&entries, 100, 2200, 1500);
        assert_eq!(picked, vec![0x2000, 0x3000]);
    }

    #[test]
    fn accel_lease_keeps_blas_alive_while_referenced_by_tlas() {
        let lease = Arc::new(AccelLease(0));
        let weak = Arc::downgrade(&lease);
        let blas_entry = BlasEntry {
            blas: Blas { handle: 0, gpu_resource_id: 0, size: 4096 },
            lease: Arc::clone(&lease),
            refittable: false,
            compacted: false,
            epoch: AtomicU64::new(1),
            last_used_tlas: AtomicU64::new(1),
        };
        let tlas_entry = TlasEntry {
            header_gpu_va: 0,
            lease: Arc::new(TlasLease {
                handle: 0,
                header_handle: 0,
                _blas_leases: vec![Arc::clone(&blas_entry.lease)],
            }),
            fingerprint: None,
        };
        drop(lease);
        assert_eq!(Arc::strong_count(&blas_entry.lease), 2);
        let mut ring_prev = vec![blas_entry.lease];
        ring_prev.clear();
        assert!(weak.upgrade().is_some(), "AccelLease must stay alive while TlasEntry references it");
        drop(tlas_entry);
        assert!(weak.upgrade().is_none(), "AccelLease must drop once all TlasEntry references are gone");
    }

    #[test]
    fn tlas_lease_keeps_copied_tlas_alive_after_source_overwrite() {
        let mut map: HashMap<u64, TlasEntry> = HashMap::default();
        let blas_lease = Arc::new(AccelLease(0));
        let blas_weak = Arc::downgrade(&blas_lease);
        let tlas_lease = Arc::new(TlasLease {
            handle: 0,
            header_handle: 0,
            _blas_leases: vec![blas_lease],
        });
        let tlas_weak = Arc::downgrade(&tlas_lease);
        map.insert(
            0x1000,
            TlasEntry {
                header_gpu_va: 0xAA00,
                lease: tlas_lease,
                fingerprint: None,
            },
        );
        let (hdr, replaced) = copy_tlas_entry(&mut map, 0x2000, 0x1000).expect("copy");
        assert_eq!(hdr, 0xAA00);
        assert!(replaced.is_none());
        // Overwrite source TLAS at 0x1000 with a new TLAS.
        map.insert(
            0x1000,
            TlasEntry {
                header_gpu_va: 0xBB00,
                lease: Arc::new(TlasLease {
                    handle: 0,
                    header_handle: 0,
                    _blas_leases: Vec::new(),
                }),
                fingerprint: None,
            },
        );
        assert!(tlas_weak.upgrade().is_some(), "copied TLAS VA must keep old TlasLease alive");
        assert!(blas_weak.upgrade().is_some(), "copied TLAS VA must keep referenced BLAS lease alive");
        map.remove(&0x2000);
        assert!(tlas_weak.upgrade().is_none());
        assert!(blas_weak.upgrade().is_none());
    }

    #[test]
    fn native_vertex_format_maps_all_standard_dxgi_rt_formats() {
        assert_eq!(native_vertex_format(6), Some((0, 12)));
        assert_eq!(native_vertex_format(2), Some((0, 16)));
        assert_eq!(native_vertex_format(10), Some((1, 8)));
        assert_eq!(native_vertex_format(13), Some((2, 8)));
        assert_eq!(native_vertex_format(11), Some((3, 8)));
        assert_eq!(native_vertex_format(34), Some((5, 4)));
        assert_eq!(native_vertex_format(37), Some((6, 4)));
        assert_eq!(native_vertex_format(35), Some((7, 4)));
        assert_eq!(native_vertex_format(16), None);
    }

    #[test]
    fn chunked_staging_ring_waits_only_when_reusing_stamped_chunk() {
        let mut backing = vec![0u8; 4 * 64];
        let mut ring = ChunkedStagingRing::<4> {
            handle: 7,
            cpu: backing.as_mut_ptr(),
            chunk_size: 64,
            cur_chunk: 0,
            chunk_off: 0,
            chunk_sig: [0; 4],
        };
        let mut waited = Vec::new();
        for chunk in 0..4usize {
            let (_, off, _, c) = ring.alloc(48, |s| waited.push(s)).expect("alloc");
            assert_eq!(c, chunk);
            assert_eq!(off, (chunk * 64) as u64);
            ring.stamp_mask(chunk as u64 + 10, 1u32 << c);
        }
        assert!(waited.is_empty(), "fresh chunks must not wait");
        let (_, off, _, c0) = ring.alloc(48, |s| waited.push(s)).expect("wrap to chunk 0");
        assert_eq!(c0, 0);
        assert_eq!(off, 0);
        assert_eq!(waited, vec![10], "wrapping to chunk 0 must wait only for chunk 0's signal");
        // Multi-chunk batch + interleaved allocation still stamps every chunk in the mask.
        let (_, _, _, c1) = ring.alloc(48, |s| waited.push(s)).expect("chunk 1");
        let (_, _, _, c2) = ring.alloc(48, |s| waited.push(s)).expect("chunk 2");
        ring.stamp_mask(99, (1u32 << c0) | (1u32 << c1));
        assert_eq!(ring.chunk_sig[c0], 99);
        assert_eq!(ring.chunk_sig[c1], 99);
        assert_eq!(ring.chunk_sig[c2], 0, "unrelated chunk must remain unstamped");
    }

    #[test]
    fn preserve_reverse_aliases_keeps_copied_blas_when_source_rebuilt() {
        let mut map: HashMap<u64, BlasEntry> = HashMap::default();
        let mut aliases: HashMap<u64, u64> = HashMap::default();
        let mk = |sz| BlasEntry {
            blas: Blas { handle: 0, gpu_resource_id: sz, size: sz },
            lease: Arc::new(AccelLease(0)),
            refittable: false,
            compacted: false,
            epoch: AtomicU64::new(1),
            last_used_tlas: AtomicU64::new(1),
        };
        // Build A at 0x1000, copy to 0x2000 and 0x3000, then overwrite 0x1000 with B.
        map.insert(0x1000, mk(111));
        aliases.insert(0x2000, 0x1000);
        aliases.insert(0x3000, 0x1000);
        let replaced = map.insert(0x1000, mk(222));
        let retired = preserve_reverse_aliases(&mut map, &mut aliases, 0x1000, replaced);
        assert!(retired.is_none(), "old BLAS must transfer to alias owner, not retire");
        assert_eq!(map[&0x1000].blas.size, 222);
        let owner_2000 = aliases.get(&0x2000).copied().unwrap_or(0x2000);
        let owner_3000 = aliases.get(&0x3000).copied().unwrap_or(0x3000);
        assert_eq!(map[&owner_2000].blas.size, 111);
        assert_eq!(map[&owner_3000].blas.size, 111);
    }

    #[test]
    fn sanitize_float3_replaces_sentinel_and_nonfinite_vertices_with_nan() {
        let verts: [[f32; 3]; 3] = [
            [1.0, 2.0, 3.0],
            [1.0e6, 1.0e6, 1.0e6],
            [f32::INFINITY, 0.0, 0.0],
        ];
        let raw = unsafe {
            std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), std::mem::size_of_val(&verts))
        };
        assert_eq!(count_invalid_float3_vertices(raw, 3, 12), 2);
        let mut out = [[0.0f32; 3]; 3];
        sanitize_float3_vertices_into(raw, 3, 12, &mut out);
        assert_eq!(out[0], [1.0, 2.0, 3.0]);
        assert!(out[1].iter().all(|v| v.is_nan()));
        assert!(out[2].iter().all(|v| v.is_nan()));

        // Stride-16 fast path with NaN, -Inf, negative sentinel, and boundary valid value.
        let verts16: [[f32; 4]; 4] = [
            [99_999.5, -99_999.5, 0.0, 1.0],
            [f32::NAN, 0.0, 0.0, 1.0],
            [0.0, f32::NEG_INFINITY, 0.0, 1.0],
            [0.0, 0.0, -SENTINEL_COORD_LIMIT, 1.0],
        ];
        // SAFETY: `verts16` is plain `f32` POD bytes valid for `size_of_val`.
        let raw16 = unsafe {
            std::slice::from_raw_parts(verts16.as_ptr().cast::<u8>(), std::mem::size_of_val(&verts16))
        };
        assert_eq!(count_invalid_float3_vertices(raw16, 4, 16), 3);
        let mut out16 = [[0.0f32; 3]; 4];
        sanitize_float3_vertices_into(raw16, 4, 16, &mut out16);
        assert_eq!(out16[0], [99_999.5, -99_999.5, 0.0]);
        assert!(out16[1].iter().all(|v| v.is_nan()));
        assert!(out16[2].iter().all(|v| v.is_nan()));
        assert!(out16[3].iter().all(|v| v.is_nan()));
    }
}
