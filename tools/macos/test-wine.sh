#!/bin/sh
# Builds MacBox for Windows (gnullvm) on macOS and runs its tests under Wine.
# Usage: tools/macos/test-wine.sh [cargo test arguments]
# WINE names the wine binary. Cargo splits the runner on spaces, so the
# runner is a wrapper script in a temporary folder without spaces.
set -e
cd "$(dirname "$0")/../.."
ROOT="$PWD"
# Homebrew's rustup is keg-only, so another cargo, such as Homebrew's rust,
# can come first on PATH. That one has no gnullvm standard library, and the
# first build below fails. macbox.sh puts rustup first in the same way.
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
# Unset, WINE is this checkout's own Wine (setup.sh builds it into
# target/wine-cx), else the one behind the space-free link in the cache
# folder (a checkout of its own that ran setup, such as a worktree's main
# checkout), else a wine on PATH. The link names whichever checkout ran
# setup last, a fleet task's too, so this checkout's own comes first.
if [ -z "${WINE:-}" ]; then
    if [ "${MACBOX_WINE_ARM64:-0}" = 1 ]; then
        for wine in "$ROOT/target/wine-arm64/bin/wine" "$HOME/Library/Caches/macbox-macos-arm64/target/wine-arm64/bin/wine"; do
            [ -x "$wine" ] && { WINE="$wine"; break; }
        done
    else
        for wine in "$ROOT/target/wine-cx/bin/wine" "$HOME/Library/Caches/macbox-gdk/target/wine-cx/bin/wine"; do
            [ -x "$wine" ] && { WINE="$wine"; break; }
        done
    fi
fi
WINE="${WINE:-$(command -v wine || true)}"
[ -x "$WINE" ] || { echo "set WINE to a wine binary" >&2; exit 1; }
WINE_IS_ARM64=0
if file "$WINE" 2>/dev/null | grep -q 'arm64'; then
    WINE_IS_ARM64=1
fi
TARGET=x86_64-pc-windows-gnullvm
FIXTURE_TARGET=x86_64-pc-windows-gnullvm
SDK_DIR="${MACBOX_ARM64EC_SDK:-$HOME/Library/Caches/macbox-macos-arm64/arm64ec-sdk}"
if [ -z "${MACBOX_ARM64EC+x}" ] && [ "$WINE_IS_ARM64" = 1 ] \
    && [ -f "$SDK_DIR/crt/lib/arm64ec/msvcrt.lib" ] \
    && [ -d "$(rustc --print sysroot 2>/dev/null)/lib/rustlib/arm64ec-pc-windows-msvc" ]; then
    MACBOX_ARM64EC=1
fi
if [ "${MACBOX_ARM64EC:-0}" = 1 ]; then
    [ "$WINE_IS_ARM64" = 1 ] || {
        echo "MACBOX_ARM64EC=1 requires native ARM64 Wine (set MACBOX_WINE_ARM64=1)" >&2
        exit 1
    }
    [ -f "$SDK_DIR/crt/lib/arm64ec/msvcrt.lib" ] || {
        echo "ARM64EC SDK not found at $SDK_DIR: run tools/macos/fetch-arm64ec-sdk.sh first" >&2
        exit 1
    }
    TARGET=arm64ec-pc-windows-msvc
fi
mkdir -p target/macos
# A wrapper rather than a symlink: some Wine builds find their loader next
# to the path they were started from.
RUNNER_DIR="$(mktemp -d /tmp/macbox-wine.XXXXXX)"
LINK="$RUNNER_DIR/wine"
trap 'rm -f "$LINK" && rmdir "$RUNNER_DIR" || true' EXIT
export WINE
printf '#!/bin/sh\nexec "$WINE" "$@"\n' > "$LINK"
chmod +x "$LINK"
if [ "$WINE_IS_ARM64" = 1 ]; then
    export WINEPREFIX="${WINEPREFIX:-$ROOT/target/wineprefix-arm64}"
    export LMISXH_AKMOCL_EFLAGS="${LMISXH_AKMOCL_EFLAGS:-0}"
    export WINEMSYNC="${WINEMSYNC:-1}"
    export FEX_MULTIBLOCK="${FEX_MULTIBLOCK:-1}"
    export FEX_DISKCACHE="${FEX_DISKCACHE:-1}"
    export FEX_DISABLEL2CACHE="${FEX_DISABLEL2CACHE:-1}"
else
    export WINEPREFIX="${WINEPREFIX:-$ROOT/target/wineprefix}"
fi
export WINEDEBUG="${WINEDEBUG:--all}"
# A new prefix would wait on hidden Mono and Gecko install prompts, and the
# tests need neither. Wine's crash dialog is turned off for the same reason.
export WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}"
export CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_RUNNER="$LINK"
export CARGO_TARGET_ARM64EC_PC_WINDOWS_MSVC_RUNNER="$LINK"
cargo build --quiet --manifest-path tests/fixtures/hle-probe/Cargo.toml \
    --target-dir target/fixtures --target "$FIXTURE_TARGET"
MACBOX_HLE_PROBE="Z:$(printf '%s' "$ROOT" | tr / '\\')\\target\\fixtures\\$FIXTURE_TARGET\\debug\\hle_probe.dll"
export MACBOX_HLE_PROBE
# Tests must not inherit launcher defaults: MACBOX_NULL_PAGE=1
# (a launcher default since) and MACBOX_POINTER_PAGES change what the
# memory tests expect, and memory::tests fail under them.
unset MACBOX_NULL_PAGE MACBOX_POINTER_PAGES MACBOX_DRAIN_BEFORE MACBOX_DRAIN_BEFORE_LOG MACBOX_TEX_FOLLOW_MIN MACBOX_TEX_FOLLOW_NARROW_FRAMES MACBOX_TEX_SKIP_UNNAMED
cargo test --target "$TARGET" "$@"
