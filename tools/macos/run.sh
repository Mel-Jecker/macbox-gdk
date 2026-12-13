#!/bin/sh
# Builds MacBox for Windows and runs it on macOS under CrossOver Wine.
# Defaults to the native Metal backend (MACBOX_GPU=metal) with Apple Silicon
# compatibility switches enabled; any environment variable you set wins.
#
# Usage:
#   tools/macos/run.sh config
#   tools/macos/run.sh inspect /path/to/your/title.exe
#   tools/macos/run.sh run --execute /path/to/your/title.exe
#   MACBOX_GPU=d3d12 tools/macos/run.sh run --execute /path/to/your/title.exe
#
# POSIX paths (/...) in arguments (before `--`) and MACBOX_* path variables
# are converted to Wine Z:\... paths automatically.
# MACBOX_DIAGNOSTICS=1 builds with the diagnostics Cargo feature.
# Like every variable set here, MACBOX_MUTE=1 (silence the title's audio,
# for automated runs) reaches gdk-run.exe through Wine's environment.
set -e
cd "$(dirname "$0")/../.."
ROOT="$PWD"
TARGET=x86_64-pc-windows-gnullvm
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"

d() { eval "[ -n \"\${$1+x}\" ]" || export "$1=$2"; }
winpath() {
    case "$1" in
        /*) printf 'Z:%s' "$1" | tr '/' '\\' ;;
        *)  printf '%s' "$1" ;;
    esac
}

if [ -z "${WINE:-}" ]; then
    if [ "${MACBOX_WINE_ARM64:-0}" = 1 ]; then
        for cand in "$ROOT/target/wine-arm64/bin/wine" "$HOME/Library/Caches/macbox-macos-arm64/target/wine-arm64/bin/wine"; do
            [ -x "$cand" ] && { WINE="$cand"; break; }
        done
    else
        WINE="$ROOT/target/wine-cx/bin/wine"
        [ -x "$WINE" ] || WINE="$HOME/Library/Caches/macbox-gdk/target/wine-cx/bin/wine"
    fi
fi
[ -x "${WINE:-}" ] || { echo "no Wine at ${WINE:-<unset>}: run ./setup.sh (or tools/macos/build-wine-arm64.sh for ARM64) first" >&2; exit 1; }
WINE_IS_ARM64=0
if file "$WINE" 2>/dev/null | grep -q 'arm64'; then
    WINE_IS_ARM64=1
fi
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
WINE_LIB="$(dirname "$WINE")/../lib"

# Default to the native Metal backend and auto-wire its Unix/PE bridge + MSC.
d MACBOX_GPU metal
if [ "$MACBOX_GPU" != metal ]; then
    [ -d "$WINE_LIB/external/D3DMetal.framework" ] || {
        echo "D3DMetal is missing: run ./setup.sh (or use MACBOX_GPU=metal)" >&2
        exit 1
    }
else
    [ -d "$WINE_LIB/external/D3DMetal.framework" ] || [ -f "${MACBOX_MSC_LIB:-}" ] || [ -f /usr/local/lib/libmetalirconverter.dylib ] || {
        echo "Metal shader converter is missing: run ./setup.sh or install standalone Metal Shader Converter (/usr/local/lib/libmetalirconverter.dylib)" >&2
        exit 1
    }
fi

# Build the D3DMetal DXC helper (or use native dxc on PATH) so build-time shader probes work.
if [ -z "${MACBOX_HELPER_DXC:-}" ]; then
    native_dxc=$(command -v dxc 2>/dev/null || true)
    if [ -n "$native_dxc" ] && [ -x "$native_dxc" ]; then
        export MACBOX_HELPER_DXC="$native_dxc"
    fi
fi
if [ -z "${MACBOX_HELPER_DXC:-}" ]; then
    if [ -z "${DXC_LIB:-}" ]; then
        for cand in \
            "$WINE_LIB/external/D3DMetal.framework/Versions/A/Resources/libdxcompiler.dylib" \
            "$ROOT/target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/libdxcompiler.dylib" \
            "$HOME/Library/Caches/macbox-gdk/target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/libdxcompiler.dylib"; do
            [ -f "$cand" ] && { DXC_LIB="$cand"; break; }
        done
    fi
    if [ -n "${DXC_LIB:-}" ] && [ -f "$DXC_LIB" ]; then
        helper="$ROOT/target/dxc-d3dmetal"
        mkdir -p "$ROOT/target"
        if [ ! -x "$helper" ] || [ tools/macos/dxc-d3dmetal.sh -nt "$helper" ]; then
            sh tools/macos/dxc-d3dmetal.sh "$helper" || helper=
        fi
        if [ -n "$helper" ]; then
            export DXC_LIB MACBOX_HELPER_DXC="$helper"
        fi
    fi
fi

if [ "$MACBOX_GPU" = metal ]; then
    BRIDGE="$ROOT/target/metal"
    BRIDGE_ARCH="${MACBOX_BRIDGE_ARCH:-}"
    if [ -z "$BRIDGE_ARCH" ]; then
        if [ "$WINE_IS_ARM64" = 1 ]; then
            BRIDGE_ARCH=arm64
        else
            BRIDGE_ARCH=x86_64
        fi
    fi
    if [ "$BRIDGE_ARCH" = arm64 ]; then
        UNIX_SUB="aarch64-unix"; WIN_SUB="aarch64-windows"
    else
        UNIX_SUB="x86_64-unix"; WIN_SUB="x86_64-windows"
    fi
    STUB="$BRIDGE/$WIN_SUB/macbox_metal.dll"
    UNIX_SO="$BRIDGE/$UNIX_SUB/macbox_metal.so"
    if [ ! -f "$STUB" ] || [ ! -f "$UNIX_SO" ] || [ tools/macos/metal-bridge.sh -nt "$UNIX_SO" ] || [ tools/macos/metal-bridge-submit.sh -nt "$UNIX_SO" ] || [ tools/macos/metal-barrier-batch.sh -nt "$UNIX_SO" ] || [ tools/macos/metal-bridge-fg-auto.sh -nt "$UNIX_SO" ]; then
        if [ "$BRIDGE_ARCH" = arm64 ]; then
            if [ -n "${MACBOX_METAL_CC:-}" ]; then
                CC_WIN="$MACBOX_METAL_CC"
            elif [ -x "$ROOT/target/llvm-mingw/bin/arm64ec-w64-mingw32-clang" ]; then
                CC_WIN="$ROOT/target/llvm-mingw/bin/arm64ec-w64-mingw32-clang"
            elif [ -x "$HOME/Library/Caches/macbox-macos-arm64/target/llvm-mingw/bin/arm64ec-w64-mingw32-clang" ]; then
                CC_WIN="$HOME/Library/Caches/macbox-macos-arm64/target/llvm-mingw/bin/arm64ec-w64-mingw32-clang"
            else
                CC_WIN="arm64ec-w64-mingw32-clang"
            fi
        else
            CC_WIN="${MACBOX_METAL_CC:-${CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER:-$ROOT/tools/macos/gnullvm-cc.sh}}"
        fi
        MACBOX_BRIDGE_ARCH="$BRIDGE_ARCH" sh tools/macos/metal-bridge.sh "$BRIDGE" "$CC_WIN"
    fi
    d MACBOX_METAL_DLL "$(winpath "$STUB")"
    if [ -z "${MACBOX_MSC_LIB:-}" ]; then
        if [ "$BRIDGE_ARCH" = arm64 ] && [ -f /usr/local/lib/libmetalirconverter.dylib ]; then
            export MACBOX_MSC_LIB=/usr/local/lib/libmetalirconverter.dylib
        elif [ -f "$WINE_LIB/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib" ]; then
            export MACBOX_MSC_LIB="$WINE_LIB/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib"
        elif [ -f /usr/local/lib/libmetalirconverter.dylib ]; then
            export MACBOX_MSC_LIB=/usr/local/lib/libmetalirconverter.dylib
        fi
    fi
    d MACBOX_METAL_CACHE "$HOME/Library/Caches/macbox-gdk/metal-cache"
    # The installed CrossOver loader shares Metal's archive scratch directory
    # with other titles. Keep reading warm shards without contributing writes.
    case "$(/bin/realpath "$WINE")" in
        *.app/Contents/SharedSupport/CrossOver/*) d MACBOX_METAL_ARCHIVE_WRITE 0 ;;
    esac
    # 0: Unix SIGSEGV write-watch misses ~93% of descriptor-heap faults,
    # leaving shaders with stale/black textures and repeating frames.
    d MACBOX_UNIX_WATCH 0
    d MACBOX_METAL_RETINA 0
    d MACBOX_METAL_RT_COMPRESS 0
    d MACBOX_METAL_AMORTIZE_VIEW_PRUNE 1
    d MACBOX_METAL_CLEAN_VERIFY 1
    d MACBOX_METAL_BUFFER_CACHE 1
    export WINEDLLPATH="$BRIDGE${WINEDLLPATH:+:$WINEDLLPATH}"
fi

# Auto-tune Metal memory defaults for <=18 GiB Apple Silicon Macs (explicit
# user environment variables always win via `d`). Hardware RayQuery RT is
# opt-in everywhere (MACBOX_METAL_HW_RT=1): on an M3 Max its first generation
# RT hardware made an intro scene's compute ~3.4x slower (83 ms vs 24 ms a
# frame; 47 ms GPU with HW_RT_ALL=0 vs 40 ms off), where M4 measured a small gain.
HOST_RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
HOST_PCORES="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 0)"
if [ "$MACBOX_GPU" = metal ] && [ "${HOST_RAM_BYTES:-0}" -gt 0 ] 2>/dev/null; then
    if [ "$HOST_RAM_BYTES" -le 19327352832 ]; then
        d MACBOX_METAL_MAX_TEX_DIM 128
        d MACBOX_WINDOW_MAX 1280x720
        d MACBOX_METALFX_FG 0
        d MACBOX_SPILL_SHADERS 1
        d MACBOX_METAL_LAZY_CPU_WRAPS 1
        d MACBOX_MLOCK_XMEM 0
        d MACBOX_TIGHT_HEAPS 1
        d MACBOX_TEXTURE_UNUSED_MB 32
        d MACBOX_SPLIT_WRAPS_MB 32
        d MACBOX_DSTORAGE_WORKERS 3
        d MACBOX_PIPELINE_WORKERS 3
    elif [ "${HOST_PCORES:-0}" -gt 0 ] 2>/dev/null; then
        # Scale streaming and shader-compile pools to Apple Silicon P-core
        # count (e.g. 4P+6E M4 -> 4 workers; 8-12P M4 Pro/Max -> 8-10 workers)
        # so bursts saturate P-cores on Pro/Max without starving 4-P-core M4.
        DS_W="$HOST_PCORES"
        [ "$DS_W" -lt 4 ] && DS_W=4
        [ "$DS_W" -gt 8 ] && DS_W=8
        PL_W="$HOST_PCORES"
        [ "$PL_W" -lt 4 ] && PL_W=4
        [ "$PL_W" -gt 10 ] && PL_W=10
        d MACBOX_DSTORAGE_WORKERS "$DS_W"
        d MACBOX_PIPELINE_WORKERS "$PL_W"
    fi
fi
if [ "$MACBOX_GPU" = metal ]; then
    d MACBOX_METAL_LAZY_CPU_WRAPS 0
fi

# Generic Apple Silicon / RDNA2 wave64-to-SIMD32 / DirectStorage compatibility
# defaults (override any switch in your environment).
# macOS 26.x Rosetta cannot resume 32-byte AVX stores across write-guarded
# pages; default fault tracking off below macOS 27 unless explicitly set.
MACOS_MAJOR="$(sw_vers -productVersion 2>/dev/null | cut -d. -f1)"
if [ "${MACOS_MAJOR:-0}" -ge 27 ] 2>/dev/null; then
    d MACBOX_FAULT_TRACKING 1
else
    d MACBOX_FAULT_TRACKING 0
fi
# With fault tracking on (macOS 27+) and the Metal backend, default to the
# picture-safe staged-copy rules (`MACBOX_NMT_PAGES=1`: count, copies and
# views): full write-fault guarding of streaming memory stutters. Set
# MACBOX_NMT_PAGES=0 to guard everything as before.
if [ "$MACBOX_GPU" = metal ] && [ "$MACBOX_FAULT_TRACKING" = 1 ]; then
    d MACBOX_NMT_PAGES 1
fi
d MACBOX_VETTED_PAGES 1
d MACBOX_OPENED_FAULTS 1
d MACBOX_WATCH_RUNS 1
d MACBOX_NMT_COPIES locks
d MACBOX_ALIAS_BUFFERS 1
d MACBOX_COPY_ORDER split
d MACBOX_DSTORAGE_ORDER 1
d MACBOX_DSTORAGE_WORKERS 6
d MACBOX_DSTORAGE_OPTIONS 1
d MACBOX_SCREEN_PASS_WAIT 15
d MACBOX_PRESENT_COMPOSITE 1
d MACBOX_HALVES_LOCAL 1
d MACBOX_HALVES_SHARED_LDS 1
d MACBOX_PAIRED_WAVES 0
d MACBOX_HALVES_LDS_ORDER 1
d MACBOX_HALVES_ORDER 1
d MACBOX_HALVES_EXCHANGE 1
d MACBOX_HALVES_WALK 1
d MACBOX_HALVES_LDS_ROUNDS 1
d MACBOX_HALVES_WHOLE_WAVE 1
d MACBOX_HALVES_GROUP_SKIP 1
d MACBOX_HALVES_COALESCE 1
d MACBOX_HALVES_FAST_FIRST 1
d MACBOX_UAV_SIZE_LEVEL0 1
d MACBOX_CODE_TABLE_LOADS 1
d MACBOX_SHADER_CLEAN 1
d MACBOX_FAST_MATH 1
d MACBOX_FAST_FLUSH 1
d MACBOX_F16_HOST 1
d MACBOX_DESCRIPTOR_AS_DATA 1
d MACBOX_SHADER_OPT 64
d MACBOX_QUAD_SWAP 1
d MACBOX_BVH_BUILDER 1
d MACBOX_DISPATCH_CLAMPS 1
d MACBOX_BATCH_CLAMPS 1
d MACBOX_METAL_BC_CASTS 1
d MACBOX_METAL_FAST_IR nobounds
# Auto-detect Apple M4 with 24 GiB unified memory and apply the verified M4 24 GiB
# runtime defaults (direct single-record indirect compute, graphics-stage nobounds,
# sample NaN-to-zero off, hot-open=2, and 60 Hz frame pacing). Any explicit env var
# wins; other Macs keep the conservative upstream defaults.
HOST_MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
case "$HOST_MEM_BYTES" in ''|*[!0-9]*) HOST_MEM_BYTES=0 ;; esac
HOST_MEM_GIB=$((HOST_MEM_BYTES / 1073741824))
HOST_CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
IS_M4_24G=0
case "$HOST_CHIP" in
    *M4*) [ "$HOST_MEM_GIB" -eq 24 ] && IS_M4_24G=1 ;;
esac
if [ "$IS_M4_24G" -eq 1 ]; then
    d MACBOX_METAL_GRAPHICS_NOBOUNDS 1
    d MACBOX_METAL_SAMPLE_NAN 0
    d MACBOX_METAL_DIRECT_INDIRECT_COMPUTE 3
    d MACBOX_HOT_OPEN 2
    d MACBOX_FRAME_HZ 60
else
    # Apply the GPU work budget to single-record indirect dispatches too.
    d MACBOX_METAL_DIRECT_INDIRECT_COMPUTE 0
fi
# Commit earlier work before each indirect compute dispatch so it never reads
# stale GPU-written arguments (geometry flickering in and out).
d MACBOX_METAL_INDIRECT_COMPUTE_CUT 1
d MACBOX_NULL_PAGE 1
d MACBOX_PLACED_TWIN 1
d MACBOX_VIEW_INLINE all
d MACBOX_INPUT_LATCH 1
d MACBOX_INPUT_REFOCUS 1
d MACBOX_KEYMAP pc
d MACBOX_TEXTURE_BACK 1
d MACBOX_METAL_OPT_CB_STORES 1
d MACBOX_METAL_BUFFER_CACHE 1
# Decommit freed mimalloc arenas promptly under Wine so multi-thread bursts
# (shader translation, descriptor sync, streaming) do not retain gigabytes of
# cold swapped-out Untagged segments over long sessions.
d MIMALLOC_PURGE_DELAY 0
d MIMALLOC_PURGE_DECOMMITS 1
d MIMALLOC_ARENA_EAGER_COMMIT 0
# Pin deferred CPU-only XMem title commits in wired RAM via mlock (with a
# hard host headroom cap) so macOS cannot compress or swap active game memory.
d MACBOX_MLOCK_XMEM 1

# Auto-detect ~/macbox user directory for out-of-tree plugins when present.
if [ -z "${MACBOX_HOME_DIR:-}" ] && [ -d "$HOME/macbox" ]; then
    export MACBOX_HOME_DIR="$HOME/macbox"
fi

# Convert POSIX /... path env vars to Wine Z:\... paths for gdk-run.exe.
for var in MACBOX_GAME_DIR MACBOX_CACHE_DIR MACBOX_DATA_DIR MACBOX_FIDELITYFX_DIR MACBOX_BCPACK_TABLES MACBOX_CONFIG MACBOX_TITLE_HOOKS MACBOX_KEYS_FILE MACBOX_PLUGINS_DIR MACBOX_HOME_DIR; do
    eval "val=\${$var:-}"
    if [ -n "$val" ]; then
        export "$var=$(winpath "$val")"
    fi
done

if [ "${MACBOX_DIAGNOSTICS:-0}" = 1 ]; then
    cargo build --quiet --release -p gdk-run --features diagnostics --target "$TARGET"
else
    cargo build --quiet --release -p gdk-run --target "$TARGET"
fi
metadata=$(cargo metadata --format-version 1 --no-deps)
target_dir=$(printf '%s\n' "$metadata" | /usr/bin/plutil -extract target_directory raw -o - -)

# Keep the default Wine prefix outside the repository so default %LOCALAPPDATA%
# cache/data directories always satisfy MacBox's external-data policy.
if [ "$WINE_IS_ARM64" = 1 ]; then
    export WINEPREFIX="${WINEPREFIX:-$HOME/Library/Caches/macbox-gdk/wineprefix-arm64}"
    d LMISXH_AKMOCL_EFLAGS 0
    d WINEMSYNC 1
    d FEX_MULTIBLOCK 1
    d FEX_DISKCACHE 1
    d FEX_DISABLEL2CACHE 1
    d FEX_DISKCACHEMAXFILESIZE 4294967296
else
    export WINEPREFIX="${WINEPREFIX:-$HOME/Library/Caches/macbox-gdk/wineprefix}"
    d WINEMSYNC 1
    export ROSETTA_ADVERTISE_AVX=1
fi
mkdir -p "$WINEPREFIX"
export WINEDEBUG="${WINEDEBUG:--all}"
export WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d;d3d12,d3d12core,dxgi=b${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}"

# Old GPU-archiver scratch is reclaimed by default. Age-based pruning of
# shared Metal cache variants is opt-in and should only be requested while
# other users are stopped; the newest variant is always preserved.
sh tools/macos/prune-cache.sh

# Convert leading POSIX path arguments (before `--`) to Wine Z:\... paths.
pass_raw=0
count=$#
i=0
while [ "$i" -lt "$count" ]; do
    arg="$1"
    shift
    i=$((i + 1))
    if [ "$pass_raw" -eq 0 ] && [ "$arg" = "--" ]; then
        pass_raw=1
        set -- "$@" "$arg"
    elif [ "$pass_raw" -eq 0 ]; then
        set -- "$@" "$(winpath "$arg")"
    else
        set -- "$@" "$arg"
    fi
done

# Enable macOS Game Mode for the duration of this run (opt-out: MACBOX_GAME_MODE=0)
# when `gamepolicyctl` is available and the user's policy is currently `automatic`,
# restoring `auto` cleanly when the last session exits.
GAMEPOLICYCTL=""
GAME_MODE_SET=0
if [ "${MACBOX_GAME_MODE:-1}" != 0 ]; then
    for cand in \
        "$(command -v gamepolicyctl 2>/dev/null || true)" \
        /Applications/Xcode.app/Contents/Developer/usr/bin/gamepolicyctl \
        /Library/Developer/CommandLineTools/usr/bin/gamepolicyctl
    do
        if [ -n "$cand" ] && [ -x "$cand" ]; then
            GAMEPOLICYCTL="$cand"
            break
        fi
    done
    if [ -n "$GAMEPOLICYCTL" ] \
        && "$GAMEPOLICYCTL" game-mode status 2>/dev/null | grep -qi 'policy is currently automatic'; then
        if "$GAMEPOLICYCTL" game-mode set on >/dev/null 2>&1; then
            GAME_MODE_SET=1
        fi
    fi
fi

# Wine keeps its server and the prefix's service processes (winedevice.exe)
# running after the title has ended. Shut this prefix down when gdk-run
# exits, also on Ctrl-C, SIGTERM or SIGHUP, unless another run of this
# script still uses the prefix. Only this Wine's server for this prefix is
# asked to stop, so other prefixes and Wine installs keep running.
WINESERVER="$(dirname "$WINE")/wineserver"
SESSIONS="$WINEPREFIX/.macbox-sessions"
mkdir -p "$SESSIONS"
: > "$SESSIONS/$$"
WINE_PID=""
end_prefix() {
    trap - EXIT INT TERM HUP
    # Ask the title's Wine process to exit cleanly FIRST so macbox_metal's
    # signal teardown drains in-flight command buffers, bumps MTLSharedEvents,
    # and ends MTLResidencySets BEFORE wineserver -k sends SIGKILL. Hard-killing
    # a process with active Metal residency/events wedges AGXDeviceUserClient in
    # uninterruptible ?E (ghost GPU memory until reboot) on macOS 27.
    if [ -n "$WINE_PID" ] && kill -0 "$WINE_PID" 2> /dev/null; then
        kill -TERM "$WINE_PID" 2> /dev/null || true
        wtries=0
        while kill -0 "$WINE_PID" 2> /dev/null && [ "$wtries" -lt 100 ]; do
            sleep 0.1
            wtries=$((wtries + 1))
        done
    fi
    rm -f "$SESSIONS/$$"
    for session in "$SESSIONS"/*; do
        [ -e "$session" ] || continue
        # A run that is still going keeps the prefix up; a crashed one's
        # file is stale.
        kill -0 "${session##*/}" 2> /dev/null && return 0
        rm -f "$session"
    done
    if [ "$GAME_MODE_SET" = 1 ] && [ -n "$GAMEPOLICYCTL" ]; then
        "$GAMEPOLICYCTL" game-mode set auto >/dev/null 2>&1 || true
    fi
    [ -x "$WINESERVER" ] || return 0
    "$WINESERVER" -k 2> /dev/null || true
    # Wait up to 10 s for the server to be gone.
    "$WINESERVER" -w 2> /dev/null &
    waiter=$!
    tries=0
    while kill -0 "$waiter" 2> /dev/null && [ "$tries" -lt 100 ]; do
        sleep 0.1
        tries=$((tries + 1))
    done
    kill "$waiter" 2> /dev/null || true
}
trap end_prefix EXIT
trap 'end_prefix; exit 129' HUP
trap 'end_prefix; exit 130' INT
trap 'end_prefix; exit 143' TERM

# In the background so a signal reaches the traps while gdk-run runs; the
# terminal stays its input. Wrap with `taskpolicy -l 0 -t 0` (opt-out:
# MACBOX_TASKPOLICY=0) so macOS keeps Wine and title threads on Performance
# cores and does not clamp the P-cluster frequency floor while GPU-bound.
if [ "${MACBOX_TASKPOLICY:-1}" != 0 ] && [ -x /usr/sbin/taskpolicy ]; then
    /usr/sbin/taskpolicy -l 0 -t 0 "$WINE" "$target_dir/$TARGET/release/gdk-run.exe" "$@" <&0 &
else
    "$WINE" "$target_dir/$TARGET/release/gdk-run.exe" "$@" <&0 &
fi
WINE_PID=$!
status=0
wait "$WINE_PID" || status=$?
WINE_PID=""
exit "$status"
