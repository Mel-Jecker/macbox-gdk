//! Hardware ray tracing on Apple Silicon Metal (`MTLAccelerationStructure` +
//! `IRRaytracingAccelerationStructureGPUHeader` for `metal-shaderconverter`
//! DXIL `RayQuery`).

#![allow(dead_code)]

use std::sync::{OnceLock, RwLock};
use crate::fx::FxHashMap;

use super::bridge::{Call, RtBlasJob, RtBuildArgs, RtCompactJob, RtGeomDesc, RtPrebuildArgs};
use super::{Handle, Metal};

/// `MTLAccelerationStructureUserIDInstanceDescriptor` (68 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MetalInstanceDesc {
    /// 4 columns × 3 rows (column-major 3×4 affine transform).
    pub(crate) transform: [[f32; 3]; 4],
    pub(crate) options: u32,
    pub(crate) mask: u32,
    pub(crate) intersection_function_table_offset: u32,
    pub(crate) acceleration_structure_index: u32,
    pub(crate) user_id: u32,
}

impl MetalInstanceDesc {
    /// Converts a row-major D3D12 3×4 transform (`[[f32; 4]; 3]`) into Metal's
    /// column-major `MTLPackedFloat4x3` layout with 24-bit `InstanceID`.
    pub(crate) fn from_d3d12_row_major(
        m: [[f32; 4]; 3],
        mask: u8,
        blas_index: u32,
        d3d12_flags: u32,
        user_id: u32,
    ) -> Self {
        Self {
            transform: [
                [m[0][0], m[1][0], m[2][0]],
                [m[0][1], m[1][1], m[2][1]],
                [m[0][2], m[1][2], m[2][2]],
                [m[0][3], m[1][3], m[2][3]],
            ],
            // D3D12 instance flags bits 0..3 match Metal MTLAccelerationStructureInstanceOptions:
            // bit 0: DisableTriangleCulling, bit 1: FrontFacingCCW, bit 2: Opaque, bit 3: NonOpaque.
            // Metal forbids setting both Opaque and NonOpaque simultaneously.
            options: {
                let f = d3d12_flags & 0xF;
                if (f & 0xC) == 0xC { f & !0xC } else { f }
            },
            mask: u32::from(mask),
            intersection_function_table_offset: 0,
            acceleration_structure_index: blas_index,
            user_id: user_id & 0x00FF_FFFF,
        }
    }

    /// Bit-exact comparison (including float bit patterns) for static TLAS skip detection.
    #[inline]
    pub(crate) fn bits_eq(&self, other: &Self) -> bool {
        self.options == other.options
            && self.mask == other.mask
            && self.intersection_function_table_offset == other.intersection_function_table_offset
            && self.acceleration_structure_index == other.acceleration_structure_index
            && self.user_id == other.user_id
            && self
                .transform
                .iter()
                .flatten()
                .zip(other.transform.iter().flatten())
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

/// Prebuild size query result from `[MTLDevice accelerationStructureSizesWithDescriptor:]`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RtPrebuild {
    pub(crate) as_size: u64,
    pub(crate) build_scratch: u64,
    pub(crate) update_scratch: u64,
}

/// A built Metal bottom-level acceleration structure (BLAS).
#[derive(Debug)]
pub(crate) struct Blas {
    pub(crate) handle: Handle,
    pub(crate) gpu_resource_id: u64,
    pub(crate) size: u64,
}

/// A built Metal top-level acceleration structure (TLAS) plus its 64-byte
/// `IRRaytracingAccelerationStructureGPUHeader` buffer for DXIL `RayQuery`.
#[derive(Debug)]
pub(crate) struct Tlas {
    pub(crate) handle: Handle,
    pub(crate) header_handle: Handle,
    pub(crate) header_gpu_va: u64,
    pub(crate) gpu_resource_id: u64,
    pub(crate) size: u64,
    pub(crate) tlas_sig: u64,
}

/// Registry mapping title virtual addresses of built TLAS/BLAS structures to
/// their Metal `IRRaytracingAccelerationStructureGPUHeader` GPU VA so
/// `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE` descriptor slots
/// bind directly to hardware acceleration structures.
static RTAS_HEADERS: OnceLock<RwLock<FxHashMap<u64, u64>>> = OnceLock::new();

fn rtas_map() -> &'static RwLock<FxHashMap<u64, u64>> {
    RTAS_HEADERS.get_or_init(|| RwLock::new(FxHashMap::default()))
}

pub(crate) fn register_tlas_header(title_va: u64, header_gpu_va: u64) {
    if title_va != 0 && header_gpu_va != 0 {
        let changed = {
            let mut map = rtas_map().write().unwrap_or_else(|e| e.into_inner());
            map.insert(title_va, header_gpu_va) != Some(header_gpu_va)
        };
        if changed {
            crate::descriptor::metal::update_rtas_slots(title_va, header_gpu_va);
        }
    }
}

pub(crate) fn lookup_tlas_header(title_va: u64) -> Option<u64> {
    if title_va == 0 {
        return None;
    }
    rtas_map()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&title_va)
        .copied()
}

pub(crate) fn unregister_tlas_header(title_va: u64) {
    if title_va != 0 {
        rtas_map()
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&title_va);
    }
}

/// Returns the GPU VA of a valid 0-instance Metal TLAS header so unbound
/// dim-11 RTAS SRV slots miss cleanly in hardware `RayQuery` instead of
/// triggering `kIOGPUCommandBufferCallbackErrorInvalidResource`.
pub(crate) fn null_tlas_header_va() -> Option<u64> {
    static NULL_TLAS: OnceLock<Option<u64>> = OnceLock::new();
    *NULL_TLAS.get_or_init(|| {
        let m = crate::metal::metal()?;
        if !m.supports_raytracing() {
            return None;
        }
        let ibuf = m.new_buffer(128)?;
        let tlas = m.rt_build_tlas(ibuf.handle, 0, 0, &[], &[], true, false)?;
        let va = tlas.header_gpu_va;
        // Keep `tlas` + `ibuf` alive for process lifetime.
        std::mem::forget(tlas);
        let _ = ibuf;
        Some(va)
    })
}

impl Metal {
    /// Returns true if the host Metal device supports hardware ray tracing.
    pub(crate) fn supports_raytracing(&self) -> bool {
        static SUPPORTED: OnceLock<bool> = OnceLock::new();
        *SUPPORTED.get_or_init(|| {
            let mut a = RtPrebuildArgs {
                kind: 1,
                count: 1,
                ..Default::default()
            };
            let _ = unsafe { self.bridge.call(Call::RtPrebuild, &mut a) };
            a.supported != 0
        })
    }

    pub(crate) fn rt_prebuild_blas(&self, geoms: &[RtGeomDesc], allow_refit: bool) -> Option<RtPrebuild> {
        let mut a = RtPrebuildArgs {
            kind: 0,
            count: geoms.len() as u64,
            geoms_ptr: geoms.as_ptr() as u64,
            flags: if allow_refit { 2 } else { 0 },
            ..Default::default()
        };
        if unsafe { self.bridge.call(Call::RtPrebuild, &mut a) } != 0 || a.ok == 0 {
            return None;
        }
        Some(RtPrebuild {
            as_size: a.as_size,
            build_scratch: a.build_scratch,
            update_scratch: a.update_scratch,
        })
    }

    pub(crate) fn rt_prebuild_tlas(&self, instance_count: u64, allow_refit: bool) -> Option<RtPrebuild> {
        let mut a = RtPrebuildArgs {
            kind: 1,
            count: instance_count,
            flags: if allow_refit { 2 } else { 0 },
            ..Default::default()
        };
        if unsafe { self.bridge.call(Call::RtPrebuild, &mut a) } != 0 || a.ok == 0 {
            return None;
        }
        Some(RtPrebuild {
            as_size: a.as_size,
            build_scratch: a.build_scratch,
            update_scratch: a.update_scratch,
        })
    }

    pub(crate) fn rt_build_blas(
        &self,
        geoms: &[RtGeomDesc],
        sync: bool,
        allow_refit: bool,
    ) -> Option<Blas> {
        let mut a = RtBuildArgs {
            kind: 0,
            count: geoms.len() as u64,
            geoms_ptr: geoms.as_ptr() as u64,
            flags: u64::from(sync) | (u64::from(allow_refit) << 1),
            ..Default::default()
        };
        if unsafe { self.bridge.call(Call::RtBuild, &mut a) } != 0 || a.ok == 0 || a.handle == 0 {
            return None;
        }
        Some(Blas {
            handle: a.handle,
            gpu_resource_id: a.gpu_resource_id,
            size: a.as_size,
        })
    }

    pub(crate) fn rt_refit_blas(
        &self,
        handle: u64,
        geoms: &[RtGeomDesc],
        sync: bool,
    ) -> bool {
        let mut a = RtBuildArgs {
            kind: 0,
            count: geoms.len() as u64,
            geoms_ptr: geoms.as_ptr() as u64,
            flags: u64::from(sync) | 2 | 4,
            handle,
            ..Default::default()
        };
        unsafe { self.bridge.call(Call::RtBuild, &mut a) == 0 && a.ok != 0 }
    }

    /// Encodes a batch of BLAS builds/refits into a single command buffer and
    /// encoder on `rt_queue` with one `rt_event` signal, returning the signal
    /// value on success.
    pub(crate) fn rt_build_blas_batch(&self, jobs: &mut [RtBlasJob], sync: bool) -> Option<u64> {
        if jobs.is_empty() {
            return None;
        }
        let mut a = RtBuildArgs {
            kind: 4,
            count: jobs.len() as u64,
            geoms_ptr: jobs.as_mut_ptr() as u64,
            flags: u64::from(sync),
            ..Default::default()
        };
        if unsafe { self.bridge.call(Call::RtBuild, &mut a) } == 0 && a.ok != 0 {
            Some(a.as_size)
        } else {
            None
        }
    }

    /// Phase 1 of non-blocking BLAS compaction: enqueues one command buffer on
    /// `rt_queue` that writes compacted sizes (8 bytes each) for `handles` into
    /// `size_buf` at `offset`, returning the `rt_event` serial to poll.
    pub(crate) fn rt_compact_query(
        &self,
        handles: &[Handle],
        size_buf: Handle,
        offset: u64,
        sync: bool,
    ) -> Option<u64> {
        if handles.is_empty() {
            return None;
        }
        let mut a = RtBuildArgs {
            kind: 2,
            instance_buf: size_buf,
            instance_offset: offset,
            blas_handles_ptr: handles.as_ptr() as u64,
            blas_count: handles.len() as u64,
            flags: u64::from(sync),
            ..Default::default()
        };
        if unsafe { self.bridge.call(Call::RtBuild, &mut a) } != 0 || a.ok == 0 {
            return None;
        }
        Some(a.as_size)
    }

    /// Phase 2 of non-blocking BLAS compaction: allocates compact acceleration
    /// structures and copies all `jobs` in one command buffer on `rt_queue`.
    pub(crate) fn rt_compact_copy(&self, jobs: &mut [RtCompactJob], sync: bool) -> bool {
        if jobs.is_empty() {
            return false;
        }
        let mut a = RtBuildArgs {
            kind: 3,
            count: jobs.len() as u64,
            geoms_ptr: jobs.as_mut_ptr() as u64,
            flags: u64::from(sync),
            ..Default::default()
        };
        unsafe { self.bridge.call(Call::RtBuild, &mut a) == 0 && a.ok != 0 }
    }

    /// Non-blocking poll of `rt_event.signaledValue`.
    pub(crate) fn rt_event_signaled(&self) -> u64 {
        let mut a = RtBuildArgs {
            kind: 5,
            flags: 0,
            ..Default::default()
        };
        if unsafe { self.bridge.call(Call::RtBuild, &mut a) } != 0 || a.ok == 0 {
            return 0;
        }
        a.as_size
    }

    /// Waits only for `rt_event` (async BLAS queue) to reach `target`.
    pub(crate) fn rt_wait_blas(&self, target: u64) {
        if target == 0 {
            return;
        }
        let mut a = RtBuildArgs {
            kind: 5,
            flags: 2,
            count: target,
            ..Default::default()
        };
        let _ = unsafe { self.bridge.call(Call::RtBuild, &mut a) };
    }

    /// Waits only for `rt_tlas_event` (TLAS builds on main queue) to reach `target`.
    pub(crate) fn rt_wait_tlas(&self, target: u64) {
        if target == 0 {
            return;
        }
        let mut a = RtBuildArgs {
            kind: 5,
            flags: 4,
            count: target,
            ..Default::default()
        };
        let _ = unsafe { self.bridge.call(Call::RtBuild, &mut a) };
    }

    /// Waits for in-flight BLAS (`rt_event`) and TLAS (`rt_tlas_event`) work to
    /// complete.
    #[allow(dead_code)]
    pub(crate) fn rt_wait_idle(&self) {
        let mut a = RtBuildArgs {
            kind: 5,
            flags: 1,
            ..Default::default()
        };
        let _ = unsafe { self.bridge.call(Call::RtBuild, &mut a) };
    }

    pub(crate) fn rt_build_tlas(
        &self,
        instance_buf: Handle,
        instance_offset: u64,
        instance_count: u64,
        blas_handles: &[u64],
        instance_contribs: &[u32],
        sync: bool,
        allow_refit: bool,
    ) -> Option<Tlas> {
        let contrib_ptr = if instance_contribs.len() as u64 == instance_count && instance_count > 0 {
            instance_contribs.as_ptr() as u64
        } else {
            0
        };
        let mut a = RtBuildArgs {
            kind: 1,
            count: instance_count,
            instance_buf,
            instance_offset,
            blas_handles_ptr: blas_handles.as_ptr() as u64,
            blas_count: blas_handles.len() as u64,
            contrib_ptr,
            flags: u64::from(sync) | (u64::from(allow_refit) << 1),
            ..Default::default()
        };
        if unsafe { self.bridge.call(Call::RtBuild, &mut a) } != 0
            || a.ok == 0
            || a.handle == 0
            || a.header_handle == 0
            || a.header_gpu_va == 0
        {
            return None;
        }
        Some(Tlas {
            handle: a.handle,
            header_handle: a.header_handle,
            header_gpu_va: a.header_gpu_va,
            gpu_resource_id: a.gpu_resource_id,
            size: a.as_size,
            tlas_sig: a.count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_hardware_blas_tlas_build_and_gpu_header() {
        let m = crate::metal::metal().expect("Metal backend must be initialized");
        assert!(
            m.supports_raytracing(),
            "Apple Silicon GPU must report supportsRaytracing"
        );

        // Single triangle in XY plane at z = 2.0.
        let verts: [[f32; 3]; 3] = [[-1.0, -1.0, 2.0], [3.0, -1.0, 2.0], [-1.0, 3.0, 2.0]];
        let vbuf = m.new_buffer(64).expect("vertex buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                verts.as_ptr().cast::<u8>(),
                vbuf.cpu as *mut u8,
                std::mem::size_of_val(&verts),
            );
        }

        let geom = RtGeomDesc {
            vertex_buf: vbuf.handle,
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 3,
            opaque: 1,
            ..Default::default()
        };

        let pb_blas = m
            .rt_prebuild_blas(&[geom], false)
            .expect("rt_prebuild_blas");
        assert!(pb_blas.as_size > 0);
        let blas = m
            .rt_build_blas(&[geom], true, false)
            .expect("rt_build_blas");
        assert!(blas.gpu_resource_id != 0);
        assert!(blas.size > 0);

        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let inst = MetalInstanceDesc::from_d3d12_row_major(identity, 0xFF, 0, 4, 0);
        let ibuf = m.new_buffer(128).expect("instance buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const inst).cast::<u8>(),
                ibuf.cpu as *mut u8,
                std::mem::size_of::<MetalInstanceDesc>(),
            );
        }

        let pb_tlas = m.rt_prebuild_tlas(1, false).expect("rt_prebuild_tlas");
        assert!(pb_tlas.as_size > 0);
        let tlas = m
            .rt_build_tlas(ibuf.handle, 0, 1, &[blas.handle], &[0x12345], true, false)
            .expect("rt_build_tlas");
        assert!(tlas.gpu_resource_id != 0);
        assert!(tlas.header_gpu_va != 0);

        register_tlas_header(0x1234_0000, tlas.header_gpu_va);
        assert_eq!(lookup_tlas_header(0x1234_0000), Some(tlas.header_gpu_va));
        unregister_tlas_header(0x1234_0000);
        assert_eq!(lookup_tlas_header(0x1234_0000), None);

        m.release(tlas.header_handle);
        m.release(tlas.handle);
        m.release(blas.handle);
        m.release(ibuf.handle);
        m.release(vbuf.handle);
    }

    #[cfg(macbox_dxc_metal)]
    #[test]
    fn metal_hardware_rayquery_hits_triangle() {
        const RAYQUERY_DXIL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-rayquery.dxil"));
        let m = crate::metal::metal().expect("Metal backend must be initialized");
        assert!(m.supports_raytracing());

        // Single triangle in XY plane at z = 2.0 covering (0, 0).
        let verts: [[f32; 3]; 3] = [[-1.0, -1.0, 2.0], [3.0, -1.0, 2.0], [-1.0, 3.0, 2.0]];
        let vbuf = m.new_buffer(64).expect("vertex buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                verts.as_ptr().cast::<u8>(),
                vbuf.cpu as *mut u8,
                std::mem::size_of_val(&verts),
            );
        }
        let geom = RtGeomDesc {
            vertex_buf: vbuf.handle,
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 3,
            opaque: 1,
            ..Default::default()
        };
        let blas = m.rt_build_blas(&[geom], true, false).expect("blas");

        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let inst = MetalInstanceDesc::from_d3d12_row_major(identity, 0xFF, 0, 4, 0);
        let ibuf = m.new_buffer(128).expect("instance buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const inst).cast::<u8>(),
                ibuf.cpu as *mut u8,
                std::mem::size_of::<MetalInstanceDesc>(),
            );
        }
        const TEST_CONTRIB: u32 = 0x12345;
        let tlas = m
            .rt_build_tlas(ibuf.handle, 0, 1, &[blas.handle], &[TEST_CONTRIB], true, false)
            .expect("tlas");

        // Output buffer (16 bytes) and 2-entry ResourceDescriptorHeap (48 bytes).
        let out_buf = m.new_buffer(64).expect("output buffer");
        let heap = m.new_buffer(64).expect("descriptor heap");
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Entry {
            gpu: u64,
            view: u64,
            metadata: u64,
        }
        let entries = [
            // Slot 0: IRDescriptorTableSetAccelerationStructure(entry, tlas.header_gpu_va)
            Entry {
                gpu: tlas.header_gpu_va,
                view: 0,
                metadata: 0,
            },
            // Slot 1: RWByteAddressBuffer (64 bytes)
            Entry {
                gpu: out_buf.gpu,
                view: 0,
                metadata: 64,
            },
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                entries.as_ptr().cast::<u8>(),
                heap.cpu as *mut u8,
                std::mem::size_of_val(&entries),
            );
        }

        let pipe = m
            .compute_pipeline(RAYQUERY_DXIL, false)
            .expect("metal-shaderconverter must compile cs_6_6 RayQuery");
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipe.handle, [2, 1, 1], (heap.handle, 0), &[], [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit RayQuery");
        m.wait(serial, std::time::Duration::from_secs(5));

        let words = unsafe { std::slice::from_raw_parts(out_buf.cpu as *const u32, 8) };
        let hit0 = words[0];
        let t0 = f32::from_bits(words[1]);
        let contrib0 = words[2];
        let hit1 = words[4];
        assert_eq!(hit0, 1, "ray 0 at (0,0,0)->+Z must hit triangle at z=2");
        assert!((t0 - 2.0).abs() < 1e-4, "expected t=2.0, got {t0}");
        assert_eq!(
            contrib0, TEST_CONTRIB,
            "CommittedInstanceContributionToHitGroupIndex must read addressOfInstanceContributions"
        );
        assert_eq!(hit1, 0, "ray 1 at (10,10,0)->+Z must miss");

        m.release(pipe.handle);
        m.release(heap.handle);
        m.release(out_buf.handle);
        m.release(tlas.header_handle);
        m.release(tlas.handle);
        m.release(blas.handle);
        m.release(ibuf.handle);
        m.release(vbuf.handle);
    }

    #[test]
    fn metal_blas_batch_and_two_phase_async_compaction() {
        let Some(m) = crate::metal::metal() else { return };
        if !m.supports_raytracing() {
            return;
        }
        // 1024-triangle grid so compaction has real BVH slack to reclaim.
        let mut verts: Vec<[f32; 3]> = Vec::with_capacity(1024 * 3);
        for i in 0..1024u32 {
            let x = (i & 31) as f32;
            let y = (i >> 5) as f32;
            verts.push([x, y, 2.0]);
            verts.push([x + 0.8, y, 2.0]);
            verts.push([x, y + 0.8, 2.0]);
        }
        let vbytes = verts.len() * std::mem::size_of::<[f32; 3]>();
        let vbuf = m.new_buffer(vbytes).expect("vertex buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), vbuf.cpu as *mut u8, vbytes);
        }
        // Native Half3 (fmt 1), Short3Normalized (fmt 2), UShort3Normalized (fmt 3) buffers.
        let half_verts: [[u16; 4]; 3] = [
            [0xBC00, 0xBC00, 0x4000, 0], // (-1, -1, 2)
            [0x4200, 0xBC00, 0x4000, 0], // ( 3, -1, 2)
            [0xBC00, 0x4200, 0x4000, 0], // (-1,  3, 2)
        ];
        let hbuf = m.new_buffer(64).expect("half3 buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                half_verts.as_ptr().cast::<u8>(),
                hbuf.cpu as *mut u8,
                std::mem::size_of_val(&half_verts),
            );
        }
        let snorm_verts: [[i16; 4]; 3] = [
            [-32767, -32767, 0, 0],
            [32767, -32767, 0, 0],
            [-32767, 32767, 0, 0],
        ];
        let sbuf = m.new_buffer(64).expect("short3norm buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                snorm_verts.as_ptr().cast::<u8>(),
                sbuf.cpu as *mut u8,
                std::mem::size_of_val(&snorm_verts),
            );
        }
        let unorm_verts: [[u16; 4]; 3] = [
            [0, 0, 65535, 0],
            [65535, 0, 65535, 0],
            [0, 65535, 65535, 0],
        ];
        let ubuf = m.new_buffer(64).expect("ushort3norm buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                unorm_verts.as_ptr().cast::<u8>(),
                ubuf.cpu as *mut u8,
                std::mem::size_of_val(&unorm_verts),
            );
        }
        let g_grid = [RtGeomDesc {
            vertex_buf: vbuf.handle,
            vertex_stride: 12,
            vertex_count: verts.len() as u64,
            opaque: 1,
            vertex_format: 0,
            ..Default::default()
        }];
        let g_half = [RtGeomDesc {
            vertex_buf: hbuf.handle,
            vertex_stride: 8,
            vertex_count: 3,
            opaque: 1,
            vertex_format: 1,
            ..Default::default()
        }];
        let g_snorm = [RtGeomDesc {
            vertex_buf: sbuf.handle,
            vertex_stride: 8,
            vertex_count: 3,
            opaque: 1,
            vertex_format: 2,
            ..Default::default()
        }];
        let g_unorm = [RtGeomDesc {
            vertex_buf: ubuf.handle,
            vertex_stride: 8,
            vertex_count: 3,
            opaque: 1,
            vertex_format: 3,
            ..Default::default()
        }];
        let mut jobs = [
            RtBlasJob { geoms_ptr: g_grid.as_ptr() as u64, geom_count: 1, ..Default::default() },
            RtBlasJob { geoms_ptr: g_half.as_ptr() as u64, geom_count: 1, ..Default::default() },
            RtBlasJob { geoms_ptr: g_snorm.as_ptr() as u64, geom_count: 1, ..Default::default() },
            RtBlasJob { geoms_ptr: g_unorm.as_ptr() as u64, geom_count: 1, ..Default::default() },
        ];
        let batch_sig = m
            .rt_build_blas_batch(&mut jobs, true)
            .expect("batched BLAS build must succeed");
        m.rt_wait_blas(batch_sig);
        for job in &jobs {
            assert_eq!(job.ok, 1);
            assert_ne!(job.handle, 0);
            assert_ne!(job.gpu_resource_id, 0);
        }

        // Two-phase compaction on the 1024-triangle grid BLAS.
        let sz_buf = m.new_buffer(64).expect("compact size buffer");
        let sig = m
            .rt_compact_query(&[jobs[0].handle], sz_buf.handle, 0, true)
            .expect("rt_compact_query");
        assert!(m.rt_event_signaled() >= sig);
        let compact_sz = unsafe { *(sz_buf.cpu as *const u64) };
        assert!(compact_sz > 0, "compacted size must be non-zero");
        if compact_sz + 4096 < jobs[0].as_size {
            let mut cjobs = [RtCompactJob {
                src_handle: jobs[0].handle,
                compact_size: compact_sz,
                ..Default::default()
            }];
            assert!(m.rt_compact_copy(&mut cjobs, true), "rt_compact_copy");
            assert_eq!(cjobs[0].ok, 1);
            assert_ne!(cjobs[0].dst_handle, 0);
            assert!(compact_sz < jobs[0].as_size);
            m.release(cjobs[0].dst_handle);
        }

        m.release(sz_buf.handle);
        for job in &jobs {
            m.release(job.handle);
        }
        m.release(ubuf.handle);
        m.release(sbuf.handle);
        m.release(hbuf.handle);
        m.release(vbuf.handle);
    }

    #[cfg(macbox_dxc_metal)]
    #[test]
    fn metal_rayquery_short3norm_with_row_major_transform3x4() {
        const RAYQUERY_DXIL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-rayquery.dxil"));
        let m = crate::metal::metal().expect("Metal backend must be initialized");
        assert!(m.supports_raytracing());

        // Short3Normalized triangle at z = 0 covering (-1..1, -1..1).
        let snorm_verts: [[i16; 4]; 3] = [
            [-32767, -32767, 0, 0],
            [32767, -32767, 0, 0],
            [-32767, 32767, 0, 0],
        ];
        let vbuf = m.new_buffer(64).expect("snorm vertex buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                snorm_verts.as_ptr().cast::<u8>(),
                vbuf.cpu as *mut u8,
                std::mem::size_of_val(&snorm_verts),
            );
        }
        // Row-major D3D12 Transform3x4: scale XY by 2, translate Z by +2.0.
        // If Metal mistakenly treated this as column-major, ray (0,0,0)->+Z would
        // miss or hit the wrong depth.
        let xform_row_major: [[f32; 4]; 3] = [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 2.0],
        ];
        let tbuf = m.new_buffer(64).expect("transform buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                xform_row_major.as_ptr().cast::<u8>(),
                tbuf.cpu as *mut u8,
                std::mem::size_of_val(&xform_row_major),
            );
        }
        let geom = RtGeomDesc {
            vertex_buf: vbuf.handle,
            vertex_stride: 8,
            vertex_count: 3,
            transform_buf: tbuf.handle,
            transform_offset: 0,
            opaque: 1,
            vertex_format: 2, // Short3Normalized
            ..Default::default()
        };
        let blas = m.rt_build_blas(&[geom], true, false).expect("snorm+xform blas");

        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let inst = MetalInstanceDesc::from_d3d12_row_major(identity, 0xFF, 0, 4, 0);
        let ibuf = m.new_buffer(128).expect("instance buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const inst).cast::<u8>(),
                ibuf.cpu as *mut u8,
                std::mem::size_of::<MetalInstanceDesc>(),
            );
        }
        let tlas = m
            .rt_build_tlas(ibuf.handle, 0, 1, &[blas.handle], &[77], true, false)
            .expect("tlas");

        let out_buf = m.new_buffer(64).expect("output buffer");
        let heap = m.new_buffer(64).expect("descriptor heap");
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Entry {
            gpu: u64,
            view: u64,
            metadata: u64,
        }
        let entries = [
            Entry { gpu: tlas.header_gpu_va, view: 0, metadata: 0 },
            Entry { gpu: out_buf.gpu, view: 0, metadata: 64 },
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                entries.as_ptr().cast::<u8>(),
                heap.cpu as *mut u8,
                std::mem::size_of_val(&entries),
            );
        }
        let pipe = m.compute_pipeline(RAYQUERY_DXIL, false).expect("rayquery pipeline");
        let mut s = crate::metal::Stream::default();
        s.dispatch(pipe.handle, [2, 1, 1], (heap.handle, 0), &[], [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        m.wait(serial, std::time::Duration::from_secs(5));

        let words = unsafe { std::slice::from_raw_parts(out_buf.cpu as *const u32, 8) };
        let hit0 = words[0];
        let t0 = f32::from_bits(words[1]);
        let hit1 = words[4];
        assert_eq!(hit0, 1, "Short3Normalized + row-major Transform3x4 must hit at z=2");
        assert!((t0 - 2.0).abs() < 1e-3, "expected t=2.0 from row-major Z+2 transform, got {t0}");
        assert_eq!(hit1, 0, "miss ray must still miss");

        m.release(pipe.handle);
        m.release(heap.handle);
        m.release(out_buf.handle);
        m.release(tlas.header_handle);
        m.release(tlas.handle);
        m.release(blas.handle);
        m.release(ibuf.handle);
        m.release(tbuf.handle);
        m.release(vbuf.handle);
    }

    #[test]
    fn direct_msl_rayquery_opaque_and_candidate_run_on_hardware() {
        let m = crate::metal::metal().expect("Metal backend must be initialized");
        assert!(m.supports_raytracing());

        // Single triangle in XY plane at z = 2.0 covering (0, 0).
        let verts: [[f32; 3]; 3] = [[-1.0, -1.0, 2.0], [3.0, -1.0, 2.0], [-1.0, 3.0, 2.0]];
        let vbuf = m.new_buffer(64).expect("vertex buffer");
        // SAFETY: `verts` is POD `f32` data fitting inside the 64-byte shared buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                verts.as_ptr().cast::<u8>(),
                vbuf.cpu as *mut u8,
                std::mem::size_of_val(&verts),
            );
        }
        let geom = RtGeomDesc {
            vertex_buf: vbuf.handle,
            vertex_offset: 0,
            vertex_stride: 12,
            vertex_count: 3,
            opaque: 1,
            ..Default::default()
        };
        let blas = m.rt_build_blas(&[geom], true, false).expect("blas");

        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        const TEST_USER_ID: u32 = 0x54321;
        const TEST_CONTRIB: u32 = 0x12345;
        let inst = MetalInstanceDesc::from_d3d12_row_major(identity, 0xFF, 0, 0, TEST_USER_ID);
        let ibuf = m.new_buffer(128).expect("instance buffer");
        // SAFETY: `inst` is a 68-byte repr(C) struct fitting inside the 128-byte buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const inst).cast::<u8>(),
                ibuf.cpu as *mut u8,
                std::mem::size_of::<MetalInstanceDesc>(),
            );
        }
        let tlas = m
            .rt_build_tlas(ibuf.handle, 0, 1, &[blas.handle], &[TEST_CONTRIB], true, false)
            .expect("tlas");

        let out_buf = m.new_buffer(64).expect("output buffer");
        let heap = m.new_buffer(64).expect("descriptor heap");
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Entry {
            gpu: u64,
            view: u64,
            metadata: u64,
        }
        let entries = [
            Entry { gpu: tlas.header_gpu_va, view: 0, metadata: 0 },
            Entry { gpu: out_buf.gpu, view: 0, metadata: 64 },
        ];
        // SAFETY: `entries` is 48 bytes fitting inside the 64-byte heap buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                entries.as_ptr().cast::<u8>(),
                heap.cpu as *mut u8,
                std::mem::size_of_val(&entries),
            );
        }

        for candidate_loop in [false, true] {
            // SAFETY: zero output buffer before each GPU dispatch.
            unsafe { std::ptr::write_bytes(out_buf.cpu as *mut u8, 0, 64) };
            let msl = gdk_shader::emit::synthetic_rayquery_msl_for_test(candidate_loop)
                .expect("direct MSL rayquery emit");
            let pipe = m
                .compute_pipeline_msl(&msl, [2, 1, 1])
                .expect("direct MSL rayquery pipeline compile");
            let mut s = crate::metal::Stream::default();
            s.dispatch(pipe.handle, [2, 1, 1], (heap.handle, 0), &[], [1, 1, 1]);
            let serial = m.submit(&mut s).expect("submit");
            m.wait(serial, std::time::Duration::from_secs(5));
            // SAFETY: GPU completed; `out_buf.cpu` holds 8 u32s (2 threads x 4 dwords).
            let words = unsafe { std::slice::from_raw_parts(out_buf.cpu as *const u32, 8) };
            let hit0 = words[0];
            let t0 = f32::from_bits(words[1]);
            let contrib0 = words[2];
            let uid0 = words[3];
            let hit1 = words[4];
            let t1 = f32::from_bits(words[5]);
            assert_eq!(hit0, 1, "candidate_loop={candidate_loop}: ray 0 must hit");
            assert!(
                (t0 - 2.0).abs() < 1e-3,
                "candidate_loop={candidate_loop}: expected t=2.0, got {t0}"
            );
            assert_eq!(contrib0, TEST_CONTRIB, "candidate_loop={candidate_loop}: contrib mismatch");
            assert_eq!(uid0, TEST_USER_ID, "candidate_loop={candidate_loop}: user_id mismatch");
            assert_eq!(hit1, 0, "candidate_loop={candidate_loop}: ray 1 must miss");
            assert!(
                (t1 + 1.0).abs() < 1e-3,
                "candidate_loop={candidate_loop}: miss expected -1.0, got {t1}"
            );
            m.release(pipe.handle);
        }

        m.release(heap.handle);
        m.release(out_buf.handle);
        m.release(tlas.header_handle);
        m.release(tlas.handle);
        m.release(blas.handle);
        m.release(ibuf.handle);
        m.release(vbuf.handle);
    }
}
