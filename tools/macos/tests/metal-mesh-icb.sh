#!/bin/sh
# Check the actual GPU compactor's ranges without submitting any draws.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-mesh.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
{
    cat <<'SRC'
#import <Metal/Metal.h>
#include <assert.h>
typedef uint64_t u64;
static id<MTLDevice> device;
SRC
    sed -n '/^struct mesh_icb_bind {/,/^};/p; /^static const char \*MESH_ICB_SOURCE =/,/^    "}\\n";/p; /^static u64 mesh_icb_min_batch(/,/^}/p; /^static id<MTLComputePipelineState> mesh_icb_pipeline(/,/^}/p; /^static int mesh_icb_job(/,/^}/p; /^static id<MTLIndirectCommandBuffer> mesh_icb_for_slot(/,/^}/p; /^struct clamp_job {/,/^};/p' "$root/metal-bridge.sh"
    cat <<'SRC'
int main(void) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        id<MTLComputePipelineState> pack = mesh_icb_pipeline();
        assert(pack);
        u64 op[16] = {3, 1, 0, 12, 64, 0, 0, 0, 32, 1, 1};
        assert(mesh_icb_job(op));
        op[4] = 0;
        assert(!mesh_icb_job(op));
        op[4] = 1;
        assert(mesh_icb_job(op));
        op[0] = 4;
        assert(!mesh_icb_job(op));
        assert(!mesh_icb_for_slot(-1, 128) && !mesh_icb_for_slot(0, 16385));
        id<MTLIndirectCommandBuffer> icb = mesh_icb_for_slot(0, 384);
        assert(icb && mesh_icb_for_slot(0, 256) == icb);
        id<MTLBuffer> buf = [device newBufferWithLength:8192 options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> queue = [device newCommandQueue];
        for (unsigned step = 0; step < 40; step++) {
            uint8_t *base = buf.contents;
            memset(base, 0, buf.length);
            MTLResourceID rid = icb.gpuResourceID;
            memcpy(base + 8, &rid, sizeof(rid));
            struct clamp_job *jobs = (void *)(base + 16);
            struct mesh_icb_bind *binds = (void *)(base + 16 + 3 * sizeof(struct clamp_job));
            memset(binds, 0, 3 * sizeof(struct mesh_icb_bind));
            uint32_t single = step % 2;
            unsigned expected[3] = {0};
            for (unsigned j = 0; j < 3; j++) {
                jobs[j] = (struct clamp_job){ .out_off = 1536 * (j + 1), .kind = 3, .records = single ? 1 : 99,
                    .widest = 1 | (1 << 16), .vertices = 1, ._pad = j * 128 + 1 };
                uint32_t *xyz = (void *)(base + jobs[j].out_off);
                xyz[-1] = 123;
                if (single) xyz[-4] = j * 128;
                for (unsigned k = 0; k < jobs[j].records; k++) {
                    if ((step + j) % 7 && (k + j + step) % 5) {
                        xyz[3 * k] = k + 1;
                        expected[j]++;
                    }
                }
            }
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> c = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            [c setComputePipelineState:pack];
            [c setBuffer:buf offset:16 atIndex:0];
            [c setBuffer:buf offset:0 atIndex:1];
            [c setBuffer:buf offset:8 atIndex:2];
            [c useResource:icb usage:MTLResourceUsageWrite];
            [c setBytes:&single length:sizeof(single) atIndex:3];
            [c setBuffer:buf offset:16 + 3 * sizeof(struct clamp_job) atIndex:4];
            [c dispatchThreads:MTLSizeMake(single ? 3 : 96, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [c endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);
            for (unsigned j = 0; j < 3; j++) {
                uint32_t *xyz = (void *)(base + jobs[j].out_off);
                assert(xyz[-4] == 128 * j && xyz[-3] == (single ? 0 : expected[j]) && xyz[-1] == 123);
            }
        }
    }
}
SRC
} | xcrun clang -Wall -Wextra -Werror -fobjc-arc -framework Metal -framework Foundation -x objective-c - -o "$tmp/check"
MTL_DEBUG_LAYER=1 MACBOX_METAL_MESH_ICB=1 "$tmp/check"
echo "120 GPU mesh jobs passed"
