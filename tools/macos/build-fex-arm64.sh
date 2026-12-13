#!/bin/zsh
# Reproducibly builds the verified `hadron-plus-perf` FEX ARM64EC translator
# (`libarm64ecfex.dll`) and native ARM64 macOS Unix helpers (`libarm64ecfex.so`,
# `libwow64fex.so`) from clean upstream FEX + the 5 `hadron/` macOS patches +
# 14 verified non-codegen `FEX-darwin` patches + MacBox's FEX patches.
#
# Never touches `build/local/source`, `*.orig`, or `build/hadron-only`.
set -eu

ROOT="${0:A:h:h:h}"
ALIAS="$HOME/Library/Caches/macbox-macos-arm64"
mkdir -p "$ALIAS" "$ROOT/target"
ln -sfn "$ROOT/target" "$ALIAS/target"

FEX_DARWIN="${FEX_DARWIN:-$ALIAS/target/fex-darwin-src}"
OUT="$FEX_DARWIN/build/hadron-plus-perf"
SRC="$OUT/source"
FILTERED_DIR="$OUT/patches-filtered"
LLVM_MINGW="${LLVM_MINGW:-$ALIAS/target/llvm-mingw}"
BREW="${BREW:-/opt/homebrew}"
JOBS="$(sysctl -n hw.ncpu)"

FEX_DARWIN_REPO="${FEX_DARWIN_REPO:-https://github.com/dbc-hbin/FEX-darwin.git}"
FEX_DARWIN_COMMIT="${FEX_DARWIN_COMMIT:-08348006f2362249d5d4957c955bfc3a9e76e0fd}"
FEX_UPSTREAM_REPO="${FEX_UPSTREAM_REPO:-https://github.com/FEX-Emu/FEX.git}"
FEX_UPSTREAM_TAG="${FEX_UPSTREAM_TAG:-FEX-2611}"
FEX_UPSTREAM_COMMIT="${FEX_UPSTREAM_COMMIT:-e3b30dda25342362588ed1096494bea019cde4cd}"

export PATH="$BREW/bin:/usr/bin:/bin:/usr/sbin:/sbin:$LLVM_MINGW/bin"

for tool in cmake ninja git python3; do
    command -v "$tool" > /dev/null 2>&1 || {
        echo "$tool not found on PATH" >&2
        exit 1
    }
done
[[ -x $LLVM_MINGW/bin/arm64ec-w64-mingw32-clang ]] || {
    echo "llvm-mingw not found at $LLVM_MINGW" >&2
    exit 1
}

# 1. Fetch pinned FEX-darwin patch queue if absent.
if [[ ! -f $FEX_DARWIN/Darwin/patches/series ]]; then
    echo "cloning FEX-darwin ($FEX_DARWIN_COMMIT) into $FEX_DARWIN"
    mkdir -p "$FEX_DARWIN"
    git -C "$FEX_DARWIN" init -q
    git -C "$FEX_DARWIN" remote add origin "$FEX_DARWIN_REPO"
    git -C "$FEX_DARWIN" fetch --depth 1 origin "$FEX_DARWIN_COMMIT"
    git -C "$FEX_DARWIN" checkout -q --detach FETCH_HEAD
fi

# 2. Fetch clean upstream FEX commit + tag + the 5 required submodules if absent.
if [[ ! -e $SRC/.git ]]; then
    echo "fetching upstream FEX ($FEX_UPSTREAM_COMMIT) into $SRC"
    mkdir -p "$SRC"
    git -C "$SRC" init -q
    git -C "$SRC" remote add origin "$FEX_UPSTREAM_REPO"
    git -C "$SRC" fetch --no-tags --depth 1 origin \
        "$FEX_UPSTREAM_COMMIT" \
        "refs/tags/${FEX_UPSTREAM_TAG}:refs/tags/${FEX_UPSTREAM_TAG}"
    git -C "$SRC" checkout -q --detach "$FEX_UPSTREAM_COMMIT"
fi
if [[ ! -f $SRC/Source/Common/cpp-optparse/CMakeLists.txt ]]; then
    git -C "$SRC" submodule update --init --depth 1 \
        External/fmt \
        External/range-v3 \
        External/rpmalloc \
        External/unordered_dense \
        External/xxhash \
        Source/Common/cpp-optparse
fi

# 3. Apply the 5 hadron/ + 14 verified non-codegen local/ patches + MacBox perf patch.
#    0041 and 0043 touch WOW64/Module.cpp context from skipped WOW64 patches, so
#    strip Source/Windows/WOW64/ file diffs into $FILTERED_DIR first.
mkdir -p "$FILTERED_DIR"
strip_wow64() {
    local src_patch="$1" dst_patch="$2"
    python3 - "$src_patch" "$dst_patch" <<'PY'
import sys
src, dst = sys.argv[1], sys.argv[2]
with open(src, "r", encoding="utf-8") as f:
    lines = f.readlines()
out = []
skip = False
for line in lines:
    if line.startswith("diff --git "):
        skip = "Source/Windows/WOW64/" in line
    if not skip:
        out.append(line)
with open(dst, "w", encoding="utf-8") as f:
    f.writelines(out)
PY
}

PATCH_ROOT="$FEX_DARWIN/Darwin/patches"
FEX_PATCHES=(
    "$PATCH_ROOT/hadron/0001-Windows-UnixLib-Build-on-macOS.patch"
    "$PATCH_ROOT/hadron/0002-Windows-Use-64K-guard-regions-for-the-call-ret-stack.patch"
    "$PATCH_ROOT/hadron/0003-FEXCore-Use-64K-guard-regions-for-JIT-buffers.patch"
    "$PATCH_ROOT/hadron/0004-Windows-UnixLib-Use-thread_set_x86_64_compat-for-har.patch"
    "$PATCH_ROOT/hadron/0005-Windows-Use-per-thread-W-X-JIT-code-buffers-on-macOS.patch"
    "$PATCH_ROOT/local/bug-fixes/0003-jit-buffer-guard-size.patch"
    "$PATCH_ROOT/local/bug-fixes/0004-shared-jit-buffer-publication.patch"
    "$PATCH_ROOT/local/bug-fixes/0001-effective-hardware-tso-cache-identity.patch"
    "$PATCH_ROOT/local/defaults/0003-hardware-tso-default-enabled.patch"
    "$PATCH_ROOT/local/bug-fixes/0007-disk-cache-file-and-blob-bounds.patch"
    "$PATCH_ROOT/local/bug-fixes/0011-memory-cache-blob-header.patch"
    "$PATCH_ROOT/local/memory-lifetime/0002-disk-cache-owned-work-and-eviction.patch"
    "$PATCH_ROOT/local/optimizations/0001-lookup-l2-allocation.patch"
    "$PATCH_ROOT/local/bug-fixes/0040-callret-invalidation-safety.patch"
    "$PATCH_ROOT/local/bug-fixes/0041-memory-notification-pairing.patch"
    "$PATCH_ROOT/local/memory-lifetime/0003-block-link-arena-lifetime.patch"
    "$PATCH_ROOT/local/bug-fixes/0043-failed-unmap-tracking.patch"
    "$PATCH_ROOT/local/bug-fixes/0044-dep-promotion-lifetime.patch"
    "$PATCH_ROOT/local/optimizations/0003-full-cache-serialization.patch"
    "$ROOT/tools/macos/patches-fex/0001-macos-arm64-perf-codebuffer-readfile-diskcache.patch"
    "$ROOT/tools/macos/patches-fex/0002-fexcore-flush-avx-high-before-side-effects.patch"
)

# If the last patch is already applied, skip the entire patch loop cleanly
# (earlier patches share overlapping context with later ones).
LAST_PATCH="${FEX_PATCHES[-1]}"
if ! patch -d "$SRC" -p1 -R -f -s --dry-run < "$LAST_PATCH" > /dev/null 2>&1; then
    for p in "${FEX_PATCHES[@]}"; do
        [[ -f $p ]] || { echo "missing FEX patch: $p" >&2; exit 1; }
        apply_p="$p"
        case "${p:t}" in
            0041-memory-notification-pairing.patch|0043-failed-unmap-tracking.patch)
                apply_p="$FILTERED_DIR/${p:t}"
                strip_wow64 "$p" "$apply_p"
                ;;
        esac
        patch -d "$SRC" -p1 -R -f -s --dry-run < "$apply_p" > /dev/null 2>&1 && continue
        patch -d "$SRC" -p1 -f -s --dry-run < "$apply_p" > /dev/null 2>&1 || {
            echo "${apply_p:t} does not apply cleanly to $SRC" >&2
            exit 1
        }
        echo "applying ${apply_p:t}"
        patch -d "$SRC" -p1 -f -s < "$apply_p"
    done
fi

# 4. Configure and build ARM64EC PE translator (`libarm64ecfex.dll`).
HOST_PAGE_SIZE="$(getconf PAGESIZE)"
if [[ ! -f $OUT/build-arm64ec/build.ninja ]]; then
    echo "configuring FEX ARM64EC translator"
    cmake -G Ninja -S "$SRC" -B "$OUT/build-arm64ec" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
        -DCMAKE_TOOLCHAIN_FILE="$SRC/Data/CMake/toolchain_mingw.cmake" \
        -DMINGW_TRIPLE=arm64ec-w64-mingw32 \
        -DTUNE_ARCH=generic \
        -DTUNE_CPU=none \
        -DRANGES_NATIVE=OFF \
        -DENABLE_JEMALLOC_GLIBC_ALLOC=OFF \
        -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--section-alignment,$HOST_PAGE_SIZE" \
        -DBUILD_TESTING=OFF \
        -DBUILD_THUNKS=OFF \
        -DBUILD_FEX_LINUX_TESTS=OFF \
        -DBUILD_FEX_MINGW_TESTS=OFF \
        -DBUILD_STEAM_SUPPORT=OFF \
        -DENABLE_LTO=OFF \
        -DENABLE_ASSERTIONS=OFF \
        -DENABLE_WERROR=OFF \
        -DENABLE_STRICT_WERROR=OFF \
        -DENABLE_GDB_SYMBOLS=OFF \
        -DUSE_PDB_DEBUGINFO=OFF
fi
echo "building FEX ARM64EC translator ($JOBS jobs)"
ninja -C "$OUT/build-arm64ec" -j"$JOBS" arm64ecfex

# 5. Configure and build native ARM64 macOS Unix helpers (`libarm64ecfex.so`, `libwow64fex.so`).
if [[ ! -f $OUT/build-unix/build.ninja ]]; then
    echo "configuring FEX macOS UnixLib"
    cmake -G Ninja -S "$SRC/Source/Windows/UnixLib" -B "$OUT/build-unix" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
        -DCMAKE_OSX_ARCHITECTURES=arm64
fi
echo "building FEX macOS UnixLib ($JOBS jobs)"
ninja -C "$OUT/build-unix" -j"$JOBS" arm64ecfex_unixlib wow64fex_unixlib

echo "hadron-plus-perf FEX ready in $OUT"
