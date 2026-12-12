#!/bin/sh
# Run the bridge kernel directly, including oversized inputs that should
# never be submitted as real draws. Check the first byte after the output.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-clamp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
{
    cat <<'SRC'
#import <Metal/Metal.h>
#include <assert.h>
typedef uint64_t u64;
SRC
    sed -n '/^static u64 clamp_record_bytes(/,/^}/p; /^static int direct_dispatch(/,/^}/p; /^static const char \*CLAMP_SOURCE =/,/^    "}\\n";/p; /^struct clamp_job {/,/^};/p' "$root/metal-bridge.sh"
    cat <<'SRC'
int main(void) {
    @autoreleasepool {
        u64 op[] = {2, 1, 0, 12, 1, 0};
        assert(direct_dispatch(op, 3) && !direct_dispatch(op, 0));
        op[5] = 1;
        assert(!direct_dispatch(op, 3));
        op[5] = 0; op[4] = 2;
        assert(!direct_dispatch(op, 3));
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(CLAMP_SOURCE) options:nil error:&err];
        if (!lib) NSLog(@"%@", err);
        assert(lib);
        id<MTLComputePipelineState> pipe = [dev newComputePipelineStateWithFunction:
            [lib newFunctionWithName:@"clamp_batch"] error:&err];
        assert(pipe && pipe.threadExecutionWidth == 32);
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLBuffer> buf = [dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
        uint32_t *p = buf.contents;
        // A full tile of maximum costs sums to 2^32. Two records fit.
        // Also check a partial second tile, and a count ending inside it.
        for (unsigned kind = 0; kind < 6; kind++) for (unsigned large = 0; large <= 1; large++) {
            memset(p, 0, buf.length);
            unsigned words = (unsigned)clamp_record_bytes(kind) / 4;
            assert(words == (kind < 2 ? 5 : kind < 4 ? 3 : 8));
            unsigned records = large ? 64 : 77;
            p[1] = large ? 64 : 69;
            struct clamp_job *job = (void *)(p + 4);
            *job = (struct clamp_job){ .in_gpu = buf.gpuAddress + 256, .count_gpu = buf.gpuAddress + 4,
                .out_off = 4096, .kind = kind, .stride = 20, .records = records, .counted = 1,
                .widest = 1u << 20, .vertices = 3 };
            for (unsigned i = 0; i < records; i++) {
                uint32_t *a = p + 64 + 5*i;
                a[0] = large ? (kind == 2 ? 1u << 20 : 1u << 24) : i + 1;
                a[1] = large && kind != 2 ? 4 : 1;
                a[2] = 1;
            }
            uint32_t *out = p + 1024;
            memset(out, 0xff, (records * words + 1) * 4);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
            [c setComputePipelineState:pipe];
            for (unsigned i = 0; i < 3; i++) [c setBuffer:buf offset:i ? 0 : 16 atIndex:i];
            [c dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [c endEncoding]; [cb commit]; [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);
            assert(out[records * words] == UINT32_MAX);
            unsigned accepted = large ? (kind == 3 ? 16 : 2) : 69;
            for (unsigned i = 0; i < records; i++) {
                uint32_t *r = out + i * words;
                assert(r[0] == (i >= accepted ? 0 : !large ? i+1 :
                    kind == 3 ? 65535u : kind == 2 ? 1u << 20 : 1u << 24));
                if (kind >= 4) assert((r[5] != 0) == (i < accepted));
                if (i >= p[1]) for (unsigned j = 0; j < words; j++) assert(!r[j]);
            }
            if (large) assert(p[0] == (kind == 3 ? 16u * 65535 * 128 : 1u << 27));
        }
    }
}
SRC
} | xcrun clang -Wall -Wextra -Werror -fobjc-arc -framework Metal -framework Foundation -x objective-c - -o "$tmp/check"
"$tmp/check"
echo "metal clamp tests passed"
