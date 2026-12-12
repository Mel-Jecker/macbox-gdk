#!/bin/sh
# Exercise the bridge helpers on synthetic Metal buffers without launching Wine.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-scratch-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
{
    cat <<'SRC'
#import <Metal/Metal.h>
#include <assert.h>
typedef uint64_t u64;
SRC
    sed -n '/^struct detile_batch_meta {/p; /^static int scratch_best_fit(/,/^}/p; /^static struct detile_batch_meta detile_grid(/,/^}/p' "$root/metal-bridge.sh"
    cat <<'SRC'
int main(void) {
    @autoreleasepool {
        const uint32_t cases[] = {1, 65534, 65535, 65536, 65537, 98304, 131070, 131071, 0x7fffffff};
        for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
            uint32_t rows, tiles = cases[i];
            struct detile_batch_meta m = detile_grid(3, tiles, &rows);
            assert(m.n_jobs == 3 && m.total_tiles == tiles);
            assert(rows && rows <= 65535 && m.grid_w && m.grid_w <= 65535);
            u64 groups = (u64)m.grid_w * rows;
            assert(groups >= tiles && groups - tiles < rows);
            if (tiles == 65536) assert(groups == tiles);
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        assert(device);
        id<MTLBuffer> slots[4] = {nil};
        u64 serials[4] = {1, 2, 3, 0};
        for (int i = 0; i < 3; i++) {
            slots[i] = [device newBufferWithLength:65536u << (2 - i) options:MTLResourceStorageModePrivate];
            assert(slots[i]);
        }
        assert(scratch_best_fit(slots, serials, 4, 65536, 0) == -1);
        assert(scratch_best_fit(slots, serials, 4, 65536, 2) == 1);
        assert(scratch_best_fit(slots, serials, 4, 65536, 3) == 2);
        assert(scratch_best_fit(slots, serials, 4, 65537, 3) == 1);
        assert(scratch_best_fit(slots, serials, 4, 262145, 3) == -1);
    }
}
SRC
} | clang -fobjc-arc -framework Metal -framework Foundation -Wall -Wextra -Werror -x objective-c - -o "$tmp/check"
"$tmp/check"
echo "metal scratch and grid tests passed"
