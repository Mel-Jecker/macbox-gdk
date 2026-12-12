#!/bin/sh
# Run the complete synthetic Metal suite and require hardware cases to execute.
set -eu
cd "$(dirname "$0")/../.."
root=$PWD
bridge="$root/target/metal"
if [ -z "${WINE:-}" ]; then
    if [ "${MACBOX_WINE_ARM64:-0}" = 1 ]; then
        for candidate in "$root/target/wine-arm64/bin/wine" "$HOME/Library/Caches/macbox-macos-arm64/target/wine-arm64/bin/wine"; do
            [ -x "$candidate" ] && { WINE=$candidate; break; }
        done
    else
        for candidate in "$root/target/wine-cx/bin/wine" "$HOME/Library/Caches/macbox-gdk/target/wine-cx/bin/wine"; do
            [ -x "$candidate" ] && { WINE=$candidate; break; }
        done
    fi
fi
WINE=${WINE:-$(command -v wine || true)}
[ -x "$WINE" ] || { echo "Set WINE to a Wine executable." >&2; exit 1; }
if file "$WINE" 2>/dev/null | grep -q 'arm64'; then
    UNIX_SUB="aarch64-unix"; WIN_SUB="aarch64-windows"
else
    UNIX_SUB="x86_64-unix"; WIN_SUB="x86_64-windows"
fi
stub="$bridge/$WIN_SUB/macbox_metal.dll"
[ -f "$stub" ] && [ -f "$bridge/$UNIX_SUB/macbox_metal.so" ] || {
    echo "Build the Metal bridge first (expected $bridge/$UNIX_SUB/macbox_metal.so and $stub)." >&2
    exit 1
}
# Wine runs each program as this loader; unsigned, MetalFX temporal cannot run.
loader_app="$(dirname "$WINE")/../lib/wine/$UNIX_SUB/wine.app"
loader="$(dirname "$WINE")/../lib/wine/$UNIX_SUB/wine"
if [ -d "$loader_app" ]; then
    if ! codesign --verify --deep --strict "$loader_app" 2> /dev/null; then
        echo "Wine's loader bundle ($loader_app) has no valid code signature, so MetalFX temporal upscaling cannot run." >&2
        exit 1
    fi
elif [ -f "$loader" ] && ! codesign --verify "$loader" 2> /dev/null; then
    echo "Wine's loader ($loader) has no valid code signature, so MetalFX temporal upscaling cannot run. Run ./setup.sh to sign it." >&2
    exit 1
fi
if [ "$UNIX_SUB" = aarch64-unix ]; then
    : "${LMISXH_AKMOCL_EFLAGS:=0}"
    : "${WINEMSYNC:=1}"
    : "${FEX_MULTIBLOCK:=1}"
    : "${FEX_DISKCACHE:=1}"
    : "${FEX_DISABLEL2CACHE:=1}"
    : "${MACBOX_UNIX_WATCH:=0}"
    : "${WINEPREFIX:=$root/target/wineprefix-arm64}"
    export LMISXH_AKMOCL_EFLAGS WINEMSYNC FEX_MULTIBLOCK FEX_DISKCACHE FEX_DISABLEL2CACHE MACBOX_UNIX_WATCH WINEPREFIX
fi
resources="$(dirname "$WINE")/../lib/external/D3DMetal.framework/Versions/A/Resources"
if [ -z "${MACBOX_MSC_LIB:-}" ]; then
    if [ "$UNIX_SUB" = aarch64-unix ] && [ -f /usr/local/lib/libmetalirconverter.dylib ]; then
        MACBOX_MSC_LIB=/usr/local/lib/libmetalirconverter.dylib
    elif [ -f "$resources/libmetalirconverter.dylib" ]; then
        MACBOX_MSC_LIB="$resources/libmetalirconverter.dylib"
    elif [ -f /usr/local/lib/libmetalirconverter.dylib ]; then
        MACBOX_MSC_LIB=/usr/local/lib/libmetalirconverter.dylib
    fi
fi
[ -f "${MACBOX_MSC_LIB:-}" ] || { echo "Set MACBOX_MSC_LIB to libmetalirconverter.dylib." >&2; exit 1; }
if [ -z "${MACBOX_HELPER_DXC:-}" ]; then
    native_dxc=$(command -v dxc 2>/dev/null || true)
    if [ -n "$native_dxc" ] && [ -x "$native_dxc" ]; then
        MACBOX_HELPER_DXC="$native_dxc"
    else
        if [ -z "${DXC_LIB:-}" ]; then
            for cand in \
                "$resources/libdxcompiler.dylib" \
                "$root/target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/libdxcompiler.dylib" \
                "$HOME/Library/Caches/macbox-gdk/target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/libdxcompiler.dylib"; do
                [ -f "$cand" ] && { DXC_LIB="$cand"; break; }
            done
        fi
        [ -f "${DXC_LIB:-}" ] || { echo "Set MACBOX_HELPER_DXC to dxc or DXC_LIB to libdxcompiler.dylib." >&2; exit 1; }
        MACBOX_HELPER_DXC="$root/target/dxc-d3dmetal"
        sh tools/macos/dxc-d3dmetal.sh "$MACBOX_HELPER_DXC"
        export DXC_LIB
    fi
fi
MACBOX_GPU=metal
MACBOX_METAL_DLL="Z:$(printf '%s' "$stub" | tr / '\\\\')"
WINEDLLPATH="$bridge${WINEDLLPATH:+:$WINEDLLPATH}"
export WINE MACBOX_GPU MACBOX_MSC_LIB MACBOX_METAL_DLL MACBOX_HELPER_DXC WINEDLLPATH

log=$(mktemp)
trap 'rm -f "$log"' EXIT
if ! tools/macos/test-wine.sh -p gdk-gpu --lib metal:: -- --test-threads=1 --nocapture >"$log" 2>&1; then
    cat "$log"
    exit 1
fi
cat "$log"
sh tools/macos/check-metal-log.sh "$log"
# Indirectly bound typed-buffer views can still return the right bytes by
# chance without residency; Shader Validation checks the GPU was told.
if ! MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_DEFAULT_STATE=all MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
    MACBOX_METAL_PER_CB_RESIDENCY=0 MACBOX_METAL_RESIDENCY_DETACH=0 \
    tools/macos/test-wine.sh -p gdk-gpu --lib metal::tests::indirectly_bound_buffer_view_reads_value -- --test-threads=1 --nocapture >"$log" 2>&1; then
    cat "$log"
    exit 1
fi
cat "$log"
if grep -q -e 'SKIPPED' -e 'Invalid Metal usage' "$log" || ! grep -q '^test result: ok\. 1 passed;' "$log"; then
    echo "The indirect buffer view test must pass under Metal Shader Validation." >&2
    exit 1
fi

# GPU validation must see indirectly referenced resources under the default
# residency mode. Run in a fresh process so the bridge reads the test env.
if ! env -u MACBOX_METAL_RESIDENCY_DETACH -u MACBOX_METAL_PER_CB_RESIDENCY MTL_SHADER_VALIDATION=1 \
    tools/macos/test-wine.sh -p gdk-gpu --lib metal::tests::the_binding_contract_runs_on_metal_through_the_converter \
        -- --exact --nocapture >"$log" 2>&1; then
    cat "$log"
    exit 1
fi
cat "$log"
if grep -q 'SKIPPED' "$log" || ! grep -q '^test result: ok\. 1 passed; 0 failed; 0 ignored;' "$log"; then
    echo "The GPU-validation binding test must run without skips." >&2
    exit 1
fi
