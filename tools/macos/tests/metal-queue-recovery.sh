#!/bin/sh
# Exercise queue recovery on Metal without hanging the GPU or opening a window.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-queue-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
{
    cat <<'SRC'
#import <Metal/Metal.h>
#include <assert.h>
#include <os/lock.h>
#include <stdatomic.h>
typedef uint64_t u64;
static void teardown_gpu_state(const char *why, int exit, u64 *d, u64 *b, u64 *r)
{
    (void)why; (void)exit; (void)d; (void)b; (void)r;
    abort();
}
SRC
    sed -n '/^static id<MTLSharedEvent> queue_order_event;/p;
        /^static _Atomic int gpu_revoked;/p; /^static _Atomic int gpu_stopping;/p;
        /^static os_unfair_lock shared_event_lock/p;
        /^static int bump_shared_event(/,/^}/p;
        /^static id<MTLEvent> queue_order_fast;/,/^static void teardown_gpu_state(/ { /^static void teardown_gpu_state(/!p; }
        /^static _Atomic int mfx_fg_enabled;/,/^}/p; /^static id<MTLSharedEvent> ap_done_ev;/p;
        /^static int ap_reusable(/,/^}/p; /^static _Atomic u64 \*error_word;/p; /^static void ap_track(/,/^}/p' "$root/metal-bridge.sh"
    cat <<'SRC'
int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        order_recovery_queue = [device newCommandQueue];
        queue_order_event = [device newSharedEvent];
        // A shared event lets the test observe the fast signal on the CPU.
        id<MTLSharedEvent> fast = [device newSharedEvent];
        queue_order_fast = fast;
        ap_done_ev = [device newSharedEvent];
        assert(queue && order_recovery_queue && queue_order_event && fast && ap_done_ev);

        mfx_fg_enabled = 1;
        gpu_error([NSError errorWithDomain:@"test" code:MTLCommandBufferErrorTimeout userInfo:nil]);
        assert(mfx_fg_enabled);
        gpu_error([NSError errorWithDomain:MTLCommandBufferErrorDomain code:MTLCommandBufferErrorTimeout userInfo:nil]);
        assert(!mfx_fg_enabled && !gpu_stopping);

        // A missing signal must release a waiter already encoded on the fast
        // event. Later work uses the shared event and still signals both.
        id<MTLCommandBuffer> before = [queue commandBuffer];
        order_wait(before, 1);
        assert(order_release(1) && order_fault_seen);
        assert([fast waitUntilSignaledValue:1 timeoutMS:1000]);
        assert(queue_order_event.signaledValue == 1 && fast.signaledValue == 1);
        [before commit];
        id<MTLCommandBuffer> after = [queue commandBuffer];
        order_wait(after, 1);
        order_signal(after, 2);
        [after commit];
        assert([queue_order_event waitUntilSignaledValue:2 timeoutMS:1000]);
        assert(fast.signaledValue == 2);

        // A late presenter must leave the slot unavailable. A replacement
        // frame retires the skipped value as well as its own.
        assert(ap_reusable(0, 0) && !ap_reusable(1, 0) && !ap_reusable(1, 2));
        id<MTLCommandBuffer> first = [queue commandBuffer];
        ap_track(first, 0);
        [first commit];
        [first waitUntilCompleted];
        assert(!ap_reusable(1, 0));
        id<MTLCommandBuffer> last = [queue commandBuffer];
        ap_track(last, 2);
        [last commit];
        assert(ap_reusable(2, 1000) && ap_reusable(1, 0) && !ap_reusable(3, 0));
    }
}
SRC
} | clang -fobjc-arc -framework Metal -framework Foundation -Wall -Wextra -Werror -x objective-c - -o "$tmp/check"
"$tmp/check"
echo "metal queue recovery tests passed"
