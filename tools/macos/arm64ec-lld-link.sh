#!/bin/sh
# Linker wrapper for `arm64ec-pc-windows-msvc` on macOS using LLVM's `lld-link`
# and the cached Microsoft ARM64EC CRT + Windows 11 SDK import libraries
# (see tools/macos/fetch-arm64ec-sdk.sh).
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SDK_DIR="${MACBOX_ARM64EC_SDK:-$HOME/Library/Caches/macbox-macos-arm64/arm64ec-sdk}"
if [ -n "${MACBOX_LLD_LINK:-}" ]; then
    LLD_LINK="$MACBOX_LLD_LINK"
elif [ -n "${MACBOX_LLVM_MINGW:-}" ] && [ -x "$MACBOX_LLVM_MINGW/bin/lld-link" ]; then
    LLD_LINK="$MACBOX_LLVM_MINGW/bin/lld-link"
elif [ -x "$ROOT/target/llvm-mingw/bin/lld-link" ]; then
    LLD_LINK="$ROOT/target/llvm-mingw/bin/lld-link"
elif [ -x "$HOME/Library/Caches/macbox-macos-arm64/target/llvm-mingw/bin/lld-link" ]; then
    LLD_LINK="$HOME/Library/Caches/macbox-macos-arm64/target/llvm-mingw/bin/lld-link"
elif [ -x /opt/homebrew/opt/lld/bin/lld-link ]; then
    LLD_LINK=/opt/homebrew/opt/lld/bin/lld-link
elif [ -x /opt/homebrew/bin/lld-link ]; then
    LLD_LINK=/opt/homebrew/bin/lld-link
else
    LLD_LINK=lld-link
fi
[ -d "$SDK_DIR/crt/lib/arm64ec" ] || {
    echo "ARM64EC SDK not found at $SDK_DIR: run tools/macos/fetch-arm64ec-sdk.sh first" >&2
    exit 1
}
exec "$LLD_LINK" \
    "/libpath:$SDK_DIR/crt/lib/arm64ec" \
    "/libpath:$SDK_DIR/sdk/lib/ucrt/arm64" \
    "/libpath:$SDK_DIR/sdk/lib/um/arm64" \
    "$@"
