#!/bin/sh
# Helper executed by tools/macos/metal-bridge.sh to emit Metal 4 pipeline hint
# and compiler/archive helpers ("pipe" -> mtl4_pipeline.h).
if [ "$1" = "pipe" ]; then
cat <<'MTL4_PIPE_OBJC'
static int req_tpg_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("MACBOX_METAL_REQ_TPG");
        on = !(e && (strcmp(e, "0") == 0 || strcasecmp(e, "off") == 0));
    }
    return on;
}

static int compute_fwd_progress_mode(void)
{
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("MACBOX_METAL_FWD_PROGRESS");
        if (!e || !e[0] || strcmp(e, "0") == 0 || strcasecmp(e, "auto") == 0) mode = 0;
        else if (strcmp(e, "1") == 0 || strcasecmp(e, "weak") == 0) mode = 1;
        else if (strcmp(e, "2") == 0 || strcasecmp(e, "simd") == 0) mode = 2;
        else mode = 0;
    }
    return mode;
}

static int compute_contention_relief_mode(void)
{
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("MACBOX_METAL_CONTENTION_RELIEF");
        if (!e || !e[0] || strcmp(e, "0") == 0 || strcasecmp(e, "auto") == 0) mode = 0;
        else if (strcmp(e, "1") == 0 || strcasecmp(e, "none") == 0) mode = 1;
        else mode = 0;
    }
    return mode;
}

static unsigned compute_hint_tag(void)
{
    return (unsigned)((req_tpg_enabled() ? 1u : 0u)
        | ((unsigned)compute_fwd_progress_mode() << 1)
        | ((unsigned)compute_contention_relief_mode() << 3));
}

static void apply_compute_hints(id desc, u64 tx, u64 ty, u64 tz, int is_dxil)
{
    if (!desc) return;
    if (is_dxil && req_tpg_enabled() && tx > 0 && ty > 0 && tz > 0 && tx * ty * tz <= 1024) {
        if (@available(macOS 26.0, *)) {
            if ([desc respondsToSelector:@selector(setRequiredThreadsPerThreadgroup:)]) {
                MTLSize sz = MTLSizeMake((NSUInteger)tx, (NSUInteger)ty, (NSUInteger)tz);
                ((void (*)(id, SEL, MTLSize))objc_msgSend)(desc, @selector(setRequiredThreadsPerThreadgroup:), sz);
            }
        }
    }
    if (@available(macOS 27.0, *)) {
        int fwd = compute_fwd_progress_mode();
        if (fwd != 0 && [desc respondsToSelector:@selector(setForwardProgressUsage:)]) {
            ((void (*)(id, SEL, NSInteger))objc_msgSend)(desc, @selector(setForwardProgressUsage:), (NSInteger)fwd);
        }
        int cr = compute_contention_relief_mode();
        if (cr != 0 && [desc respondsToSelector:@selector(setContentionRelief:)]) {
            ((void (*)(id, SEL, NSInteger))objc_msgSend)(desc, @selector(setContentionRelief:), (NSInteger)cr);
        }
    }
}

static void apply_mesh_req_tpg(id desc, u64 tx, u64 ty, u64 tz)
{
    if (!desc || !req_tpg_enabled() || tx == 0 || ty == 0 || tz == 0 || tx * ty * tz > 1024) return;
    if (@available(macOS 26.0, *)) {
        if ([desc respondsToSelector:@selector(setRequiredThreadsPerMeshThreadgroup:)]) {
            MTLSize sz = MTLSizeMake((NSUInteger)tx, (NSUInteger)ty, (NSUInteger)tz);
            ((void (*)(id, SEL, MTLSize))objc_msgSend)(desc, @selector(setRequiredThreadsPerMeshThreadgroup:), sz);
        }
    }
}

static int mtl4_compiler_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("MACBOX_METAL_MTL4_COMPILER");
        if (e && (strcmp(e, "0") == 0 || strcasecmp(e, "off") == 0)) {
            on = 0;
        } else {
            on = 0;
#if MACBOX_HAVE_MTL4
            if (@available(macOS 26.0, *)) {
                // MTLGPUFamilyMetal4 = 5002
                if (device && [device supportsFamily:(MTLGPUFamily)5002]) on = 1;
            }
#endif
        }
    }
    return on;
}

static int binary_archives_enabled(void);
static int archive_write_enabled(void);

static u64 mtl4_flush_batch(void)
{
    static u64 batch = 0;
    if (!batch) {
        const char *e = getenv("MACBOX_METAL_MTL4_FLUSH_BATCH");
        long def = prebuild_mode() ? 512 : 256;
        long v = (e && e[0]) ? strtol(e, NULL, 10) : def;
        if (v < 1) v = 1;
        if (v > 4096) v = 4096;
        batch = (u64)v;
    }
    return batch;
}

static int mtl4_pick_slot(int kind)
{
    if (!mtl4_double_buffered) return 0;
    if (prebuild_mode() && mtl4_slot_count > 2) {
        int n = mtl4_slot_count;
        uint32_t base = atomic_fetch_add_explicit(&mtl4_rr[kind], 1, memory_order_relaxed);
        for (int i = 0; i < n; i++) {
            int s = (int)((base + (uint32_t)i) % (uint32_t)n);
            if (!atomic_load_explicit(&mtl4_slot_flush_queued[kind][s], memory_order_acquire)) {
                return s;
            }
        }
        return (int)(base % (uint32_t)n);
    }
    return atomic_load_explicit(&mtl4_active_slot[kind], memory_order_acquire);
}

static int init_mtl4_compilers(int with_serializers)
{
#if MACBOX_HAVE_MTL4
    if (@available(macOS 26.0, *)) {
        static const char *const k_labels[ARCHIVE_KINDS] = {
            "macbox-mtl4-render", "macbox-mtl4-compute", "macbox-mtl4-mesh", "macbox-mtl4-geom"
        };
        int slots = !with_serializers ? 1 : (prebuild_mode() ? MTL4_SLOTS : 2);
        for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
            atomic_store(&mtl4_active_slot[kind], 0);
            for (int s = 0; s < MTL4_SLOTS; s++) {
                pthread_rwlock_init(&mtl4_slot_rwlock[kind][s], NULL);
                atomic_store(&mtl4_slot_dirty[kind][s], 0);
                atomic_store(&mtl4_slot_flush_queued[kind][s], 0);
                mtl4_compilers[kind][s] = nil;
                mtl4_serializers[kind][s] = nil;
            }
        }
        for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
            for (int s = 0; s < slots; s++) {
                NSError *err = nil;
                id<MTL4PipelineDataSetSerializer> ser = nil;
                if (with_serializers) {
                    MTL4PipelineDataSetSerializerDescriptor *sd = [MTL4PipelineDataSetSerializerDescriptor new];
                    sd.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
                    ser = [device newPipelineDataSetSerializerWithDescriptor:sd];
                }
                MTL4CompilerDescriptor *cd = [MTL4CompilerDescriptor new];
                cd.label = [NSString stringWithFormat:@"%s-%d", k_labels[kind], s];
                cd.pipelineDataSetSerializer = ser;
                id<MTL4Compiler> comp = [device newCompilerWithDescriptor:cd error:&err];
                if (!comp) {
                    fprintf(stderr, "macbox_metal: MTL4Compiler(%s-%d) creation failed (%s); falling back to Metal 3\n",
                            k_labels[kind], s, err.localizedDescription.UTF8String ?: "?");
                    for (int j = 0; j <= kind; j++) {
                        for (int k = 0; k < MTL4_SLOTS; k++) {
                            mtl4_compilers[j][k] = nil;
                            mtl4_serializers[j][k] = nil;
                        }
                    }
                    mtl4_double_buffered = 0;
                    mtl4_slot_count = 1;
                    return 0;
                }
                mtl4_compilers[kind][s] = comp;
                mtl4_serializers[kind][s] = ser;
            }
        }
        mtl4_slot_count = slots;
        mtl4_double_buffered = (slots > 1) ? 1 : 0;
        return 1;
    }
#else
    (void)with_serializers;
#endif
    mtl4_double_buffered = 0;
    mtl4_slot_count = 1;
    return 0;
}

static int use_mtl4_archive_kind(int kind)
{
    return binary_archives_enabled() && kind >= 0 && kind < ARCHIVE_KINDS
        && read_mtl4_archives_by_kind[kind].count > 0;
}

#if MACBOX_HAVE_MTL4
API_AVAILABLE(macos(26.0))
static id<MTLComputePipelineState> mtl4_lookup_compute_archive(MTL4ComputePipelineDescriptor *d4)
{
    NSArray *arcs = read_mtl4_archives_by_kind[ARCHIVE_KIND_COMPUTE];
    NSUInteger n = arcs.count;
    if (!n) return nil;
    NSUInteger start = atomic_load_explicit(&mtl4_last_hit_shard[ARCHIVE_KIND_COMPUTE], memory_order_relaxed);
    if (start >= n) start = 0;
    for (NSUInteger off = 0; off < n; off++) {
        NSUInteger idx = (start + off) % n;
        id<MTL4Archive> arc = arcs[idx];
        id<MTLComputePipelineState> pso = [arc newComputePipelineStateWithDescriptor:d4 error:nil];
        if (pso) {
            if (idx != start) atomic_store_explicit(&mtl4_last_hit_shard[ARCHIVE_KIND_COMPUTE], idx, memory_order_relaxed);
            return pso;
        }
    }
    return nil;
}

API_AVAILABLE(macos(26.0))
static id<MTLRenderPipelineState> mtl4_lookup_render_archive(int kind, MTL4PipelineDescriptor *d4)
{
    if (kind < 0 || kind >= ARCHIVE_KINDS) return nil;
    NSArray *arcs = read_mtl4_archives_by_kind[kind];
    NSUInteger n = arcs.count;
    if (!n) return nil;
    NSUInteger start = atomic_load_explicit(&mtl4_last_hit_shard[kind], memory_order_relaxed);
    if (start >= n) start = 0;
    for (NSUInteger off = 0; off < n; off++) {
        NSUInteger idx = (start + off) % n;
        id<MTL4Archive> arc = arcs[idx];
        id<MTLRenderPipelineState> pso = [arc newRenderPipelineStateWithDescriptor:d4 error:nil];
        if (pso) {
            if (idx != start) atomic_store_explicit(&mtl4_last_hit_shard[kind], idx, memory_order_relaxed);
            return pso;
        }
    }
    return nil;
}
#endif
MTL4_PIPE_OBJC
exit 0
fi
echo "usage: $0 pipe" >&2
exit 2
