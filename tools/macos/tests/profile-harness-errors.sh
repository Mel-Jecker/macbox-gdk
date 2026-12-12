#!/bin/sh
# Exercise profile-harness.sh --analyze on synthetic GPU error messages.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-profile-errors.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
fail() { echo "profile-harness-errors: $*" >&2; exit 1; }

e=$(printf '\033')
summary() {
    printf '%s[32m INFO%s[0m %s[2mgdk_gpu::metal%s[0m: metal frame summary %s[3mframe%s[0m%s[2m=%s[0m%s %s[3mfps%s[0m%s[2m=%s[0m30.00 %s[3mgpu_ms%s[0m%s[2m=%s[0m20.0 %s[3mgpu_errors%s[0m%s[2m=%s[0m%s\n' \
        "$e" "$e" "$e" "$e" "$e" "$e" "$e" "$e" "$1" "$e" "$e" "$e" "$e" "$e" "$e" "$e" "$e" "$e" "$e" "$e" "$e" "$2"
}
{
    summary 150 0
    summary 300 3
    summary 450 0
    printf '%s\n' \
        'macbox_metal: command buffer 42 failed: code 3, GPU fault' \
        'macbox_metal: command buffer 43 (compute#1) failed: code 3, GPU fault' \
        'macbox_metal: MetalFX spatial command buffer failed: code 3, GPU fault' \
        'macbox_metal: Insufficient Memory' \
        'macbox_metal: command buffer 44 completed'
} > "$tmp/run.log"

(
    cd "$root"
    CDPATH=. sh tools/macos/profile-harness.sh --analyze "$tmp" > /dev/null
)
[ -f "$tmp/report.md" ] || fail "no report.md written"

grep -q '^## 7\. GPU / Memory Errors (5)$' "$tmp/report.md" \
    || fail "expected five GPU error lines in the report, got: $(grep '^## 7' "$tmp/report.md" || echo 'no errors section')"
grep -q 'frame=300 .*gpu_errors=3' "$tmp/report.md" || fail "the gpu_errors=3 frame summary is not listed"
grep -q 'command buffer 42 failed:' "$tmp/report.md" || fail "the numbered command buffer error is not listed"
grep -q 'command buffer 43 (compute#1) failed:' "$tmp/report.md" || fail "the labelled command buffer error is not listed"
grep -q 'spatial command buffer failed:' "$tmp/report.md" || fail "the MetalFX command buffer error is not listed"
grep -q 'Insufficient Memory' "$tmp/report.md" || fail "the memory error is not listed"
if grep -q 'frame=150 .*gpu_errors=0' "$tmp/report.md"; then
    fail "a frame summary with gpu_errors=0 is listed as an error"
fi
if grep -q 'command buffer 44 completed' "$tmp/report.md"; then
    fail "a successful command buffer is listed as an error"
fi
echo "profile-harness-errors: ok"
