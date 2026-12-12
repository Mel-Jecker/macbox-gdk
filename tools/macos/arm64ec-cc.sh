#!/bin/sh
# C/C++ compiler wrapper for `arm64ec-pc-windows-msvc` on macOS (used by cc-rs
# crates such as libmimalloc-sys) via llvm-mingw's `arm64ec-w64-mingw32-clang`.
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
if [ -n "${MACBOX_LLVM_MINGW:-}" ] && [ -x "$MACBOX_LLVM_MINGW/bin/arm64ec-w64-mingw32-clang" ]; then
    BIN="$MACBOX_LLVM_MINGW/bin"
elif [ -x "$ROOT/target/llvm-mingw/bin/arm64ec-w64-mingw32-clang" ]; then
    BIN="$ROOT/target/llvm-mingw/bin"
elif [ -x "$HOME/Library/Caches/macbox-macos-arm64/target/llvm-mingw/bin/arm64ec-w64-mingw32-clang" ]; then
    BIN="$HOME/Library/Caches/macbox-macos-arm64/target/llvm-mingw/bin"
else
    BIN=""
fi

CC_BIN="${BIN:+$BIN/}arm64ec-w64-mingw32-clang"
CXX_BIN="${BIN:+$BIN/}arm64ec-w64-mingw32-clang++"

# libmimalloc-sys wraps static.c in mimalloc-static.cc on *-windows-msvc solely
# for MSVC's lack of C11 <stdatomic.h>. Compile it as pure C11 under Clang so it
# matches gnullvm and avoids pulling in MinGW C++ exception personality symbols.
is_mimalloc=0
is_cpp=0
for a in "$@"; do
    case "$a" in
        *mimalloc-static.cc) is_mimalloc=1 ;;
        -std=c++*|*.cc|*.cpp|*.cxx) is_cpp=1 ;;
    esac
done

for a in "$@"; do
    case "$a" in
        --target=arm64ec-pc-windows-msvc) ;;
        -g) set -- "$@" -gcodeview ;;
        -std=c++*) [ "$is_mimalloc" = 1 ] || set -- "$@" "$a" ;;
        *) set -- "$@" "$a" ;;
    esac
    shift
done

if [ "$is_mimalloc" = 1 ]; then
    exec "$CC_BIN" -Qunused-arguments -x c -std=c11 "$@"
elif [ "$is_cpp" = 1 ]; then
    exec "$CXX_BIN" -Qunused-arguments "$@"
else
    exec "$CC_BIN" -Qunused-arguments "$@"
fi
