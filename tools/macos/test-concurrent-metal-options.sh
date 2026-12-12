#!/bin/sh
# Check the bridge's real option helpers for races on their first call.
set -eu
case "${1:-all}" in all|heaps|1|2|overlay|stretch|metalfx|drawable) ;; *) echo "usage: $0 [all|heaps|1|2|overlay|stretch|metalfx|drawable]" >&2; exit 2 ;; esac
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-options-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/probe.m" <<'EOF'
#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static id archive_save_queue;
enum { ARCHIVE_KINDS = 4 };
static NSArray *read_archives_by_kind[ARCHIVE_KINDS];
static _Atomic int fps_overlay_state = -1;
EOF
extract() {
    awk -v name="$1" '
        $0 == "static int " name "(void)" || $0 == "static int " name "(int kind)" || $0 == "static int " name "(uint32_t *out_w, uint32_t *out_h)" || $0 == "static CGSize " name "(CGSize pixels)" { copy = 1 }
        copy { print }
        copy && /^}/ { found = 1; exit }
        END { if (!found) exit 1 }
    ' "$2" >> "$tmp/probe.m"
}
if grep -q '^static int binary_archives_enabled(void)' tools/macos/metal-bridge.sh; then
    extract binary_archives_enabled tools/macos/metal-bridge.sh
fi
extract archive_write_enabled tools/macos/metal-bridge.sh
extract use_binary_archive tools/macos/metal-bridge.sh
extract tight_heaps tools/macos/metal-bridge-submit.sh
extract fps_overlay_enabled tools/macos/metal-bridge.sh
extract present_stretch_enabled tools/macos/metal-bridge.sh
extract present_metalfx_enabled tools/macos/metal-bridge.sh
extract drawable_max_limit tools/macos/metal-bridge.sh
extract clamp_drawable_size tools/macos/metal-bridge.sh
cat >> "$tmp/probe.m" <<'EOF'
static _Atomic int ready, start, failed;
static int expected, which;
static void *worker(void *unused) {
    (void)unused;
    atomic_fetch_add(&ready, 1);
    while (!atomic_load(&start)) { }
    int value = 0;
    if (which == 0) value = tight_heaps();
    else if (which == 1) value = archive_write_enabled();
    else if (which == 2) value = use_binary_archive(0);
    else if (which == 3) value = fps_overlay_enabled();
    else if (which == 4) value = present_stretch_enabled();
    else if (which == 5) value = present_metalfx_enabled();
    else if (which == 6) {
        uint32_t w = 0, h = 0;
        value = drawable_max_limit(&w, &h);
        if (value && (w != 1920 || h != 1080)) atomic_store(&failed, 1);
    }
    if (value != expected) atomic_store(&failed, 1);
    return NULL;
}
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    @autoreleasepool {
        which = atoi(argv[1]); expected = atoi(argv[2]);
        archive_save_queue = [NSObject new]; read_archives_by_kind[0] = @[@1];
        pthread_t threads[32];
        for (int i = 0; i < 32; ++i)
            if (pthread_create(&threads[i], NULL, worker, NULL)) return 2;
        while (atomic_load(&ready) != 32) { }
        atomic_store(&start, 1);
        for (int i = 0; i < 32; ++i) pthread_join(threads[i], NULL);
        if (which == 2 && (use_binary_archive(-1) || use_binary_archive(ARCHIVE_KINDS))) return 3;
        if (which == 6 && expected == 1) {
            CGSize a = clamp_drawable_size(CGSizeMake(3840, 2160));
            CGSize b = clamp_drawable_size(CGSizeMake(5120, 2880));
            CGSize c = clamp_drawable_size(CGSizeMake(1280, 720));
            CGSize d = clamp_drawable_size(CGSizeMake(3024, 1964));
            if (a.width != 1920 || a.height != 1080) return 4;
            if (b.width != 1920 || b.height != 1080) return 5;
            if (c.width != 1280 || c.height != 720) return 6;
            if (d.width != 1663 || d.height != 1080) return 7;
        }
        return atomic_load(&failed);
    }
}
EOF
xcrun clang -O1 -g -fobjc-arc -fblocks -fsanitize=thread -framework Foundation -framework CoreGraphics "$tmp/probe.m" -o "$tmp/probe"
export TSAN_OPTIONS=halt_on_error=1
if [ "${1:-all}" = all ] || [ "$1" = heaps ]; then
    env -u MACBOX_TIGHT_HEAPS "$tmp/probe" 0 0
    MACBOX_TIGHT_HEAPS=1 "$tmp/probe" 0 1
fi
for which in 1 2; do
    if [ "${1:-all}" != all ] && [ "${1:-all}" != "$which" ]; then continue; fi
    env -u MTL_SHADER_VALIDATION "$tmp/probe" "$which" 1
    MTL_SHADER_VALIDATION=1 "$tmp/probe" "$which" 0
    MTL_SHADER_VALIDATION=0 "$tmp/probe" "$which" 0
done
if [ "${1:-all}" = all ] || [ "${1:-all}" = overlay ]; then
    env -u MACBOX_METAL_FPS_OVERLAY "$tmp/probe" 3 1
    MACBOX_METAL_FPS_OVERLAY=0 "$tmp/probe" 3 0
    MACBOX_METAL_FPS_OVERLAY=1 "$tmp/probe" 3 1
    MACBOX_METAL_FPS_OVERLAY=off "$tmp/probe" 3 1
fi
if [ "${1:-all}" = all ] || [ "${1:-all}" = stretch ]; then
    env -u MACBOX_METAL_STRETCH "$tmp/probe" 4 0
    MACBOX_METAL_STRETCH=0 "$tmp/probe" 4 0
    MACBOX_METAL_STRETCH=1 "$tmp/probe" 4 1
    MACBOX_METAL_STRETCH=true "$tmp/probe" 4 0
fi
if [ "${1:-all}" = all ] || [ "${1:-all}" = metalfx ]; then
    env -u MACBOX_PRESENT_METALFX "$tmp/probe" 5 0
    MACBOX_PRESENT_METALFX=0 "$tmp/probe" 5 0
    MACBOX_PRESENT_METALFX=1 "$tmp/probe" 5 1
    MACBOX_PRESENT_METALFX=spatial "$tmp/probe" 5 1
    MACBOX_PRESENT_METALFX=true "$tmp/probe" 5 1
    MACBOX_PRESENT_METALFX=bogus "$tmp/probe" 5 0
fi
if [ "${1:-all}" = all ] || [ "${1:-all}" = drawable ]; then
    env -u MACBOX_DRAWABLE_MAX "$tmp/probe" 6 0
    MACBOX_DRAWABLE_MAX=0 "$tmp/probe" 6 0
    MACBOX_DRAWABLE_MAX=off "$tmp/probe" 6 0
    MACBOX_DRAWABLE_MAX=1920x1080 "$tmp/probe" 6 1
    MACBOX_DRAWABLE_MAX=" 1920 X 1080 " "$tmp/probe" 6 1
    MACBOX_DRAWABLE_MAX=0x1080 "$tmp/probe" 6 0
    MACBOX_DRAWABLE_MAX=-1920x1080 "$tmp/probe" 6 0
    MACBOX_DRAWABLE_MAX=1920x1080x2 "$tmp/probe" 6 0
fi
echo 'Metal option helpers: concurrent initialization passed'
