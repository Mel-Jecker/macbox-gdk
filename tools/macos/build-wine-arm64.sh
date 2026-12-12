#!/bin/zsh
# Builds upstream Wine 12.0-rc1+ natively for ARM64 macOS (no Rosetta 2) with
# ARM64EC/WoW64 support and stages FEX-darwin translators into target/wine-arm64.
#
# Required environment variables:
#   WINE_SIGNING_IDENTITY    Apple Developer signing identity (codesign -s)
#   WINE_BUNDLE_ID           Explicit App ID matching the provisioning profile
#   WINE_PROVISIONING_PROFILE Path to the .provisionprofile with cross-architecture-support
#
# Optional:
#   WINE_ARM64_REF           Git tag/branch to build (default: wine-12.0-rc1)
#   LLVM_MINGW               Path to llvm-mingw installation
set -eu
ROOT="${0:A:h:h:h}"
PATCHES=("${0:A:h}"/patches-wine12/*.patch(N))

: "${WINE_SIGNING_IDENTITY:?set WINE_SIGNING_IDENTITY to your Apple Developer signing identity}"
: "${WINE_BUNDLE_ID:?set WINE_BUNDLE_ID to the Explicit Bundle ID matching your provisioning profile}"
: "${WINE_PROVISIONING_PROFILE:?set WINE_PROVISIONING_PROFILE to your .provisionprofile path}"
[[ -f $WINE_PROVISIONING_PROFILE ]] || { echo "provisioning profile not found: $WINE_PROVISIONING_PROFILE" >&2; exit 1; }

ALIAS="$HOME/Library/Caches/macbox-macos-arm64"
mkdir -p "$ALIAS" "$ROOT/target"
ln -sfn "$ROOT/target" "$ALIAS/target"

SRC="$ALIAS/target/wine-arm64-src"
OBJ="$ALIAS/target/wine-arm64-build"
PREFIX="$ALIAS/target/wine-arm64"
WINE_ARM64_REF="${WINE_ARM64_REF:-wine-12.0-rc1}"
WINE_ARM64_REPO="${WINE_ARM64_REPO:-https://gitlab.winehq.org/wine/wine.git}"
LLVM_MINGW="${LLVM_MINGW:-$ALIAS/target/llvm-mingw}"
FEX_OUT="$ALIAS/target/fex-darwin-src/build/hadron-plus-perf"
BREW="${BREW:-/opt/homebrew}"
JOBS="$(sysctl -n hw.ncpu)"

[[ -x $LLVM_MINGW/bin/arm64ec-w64-mingw32-clang ]] || {
    echo "llvm-mingw not found at $LLVM_MINGW" >&2
    exit 1
}
if [[ ! -d $SRC ]]; then
    echo "cloning upstream Wine ($WINE_ARM64_REF) into $SRC"
    git clone --branch "$WINE_ARM64_REF" --depth 1 "$WINE_ARM64_REPO" "$SRC"
fi
if [[ ${SKIP_FEX_BUILD:-0} != 1 ]] && {
    [[ ! -f $FEX_OUT/build-arm64ec/Bin/libarm64ecfex.dll ]] || [[ ! -f $FEX_OUT/build-unix/libarm64ecfex.so ]]
}; then
    "${0:A:h}/build-fex-arm64.sh"
fi

# Apply patches idempotently.
for p in $PATCHES; do
    patch -d "$SRC" -p1 -R -f -s --dry-run < "$p" > /dev/null 2>&1 && continue
    patch -d "$SRC" -p1 -f -s --dry-run < "$p" > /dev/null 2>&1 || {
        echo "${p:t} does not apply to $SRC" >&2
        exit 1
    }
    echo "applying ${p:t}"
    patch -d "$SRC" -p1 -f -s < "$p"
done

# Match wine.app's CFBundleIdentifier to the provisioning profile's App ID
# and declare the Games category so macOS Game Mode activates automatically.
PLIST="$SRC/loader/wine_info.plist.in"
if grep -q '<string>org\.winehq\.wine</string>' "$PLIST"; then
    sed -i '' "s|<string>org\.winehq\.wine</string>|<string>${WINE_BUNDLE_ID}</string>|" "$PLIST"
fi
if ! grep -q 'LSApplicationCategoryType' "$PLIST"; then
    sed -i '' 's|</dict>|    <key>LSApplicationCategoryType</key>\
    <string>public.app-category.games</string>\
    <key>LSSupportsGameMode</key>\
    <true/>\
</dict>|' "$PLIST"
fi

export PATH="$BREW/opt/bison/bin:$BREW/opt/flex/bin:$BREW/bin:/usr/bin:/bin:/usr/sbin:/sbin:$LLVM_MINGW/bin"
mkdir -p "$OBJ"
cd "$OBJ"

if [[ ! -f Makefile ]]; then
    echo "configuring native ARM64 Wine"
    CONFIG_SITE=/dev/null "$SRC/configure" \
        --prefix="$PREFIX" \
        --enable-archs=arm64ec,aarch64,i386 \
        --with-mingw=clang \
        CODESIGN_IDENTITY="$WINE_SIGNING_IDENTITY" \
        PROVISIONING_PROFILE="$WINE_PROVISIONING_PROFILE" \
        CC="/usr/bin/clang -arch arm64" CXX="/usr/bin/clang++ -arch arm64" \
        x86_64_CC="$LLVM_MINGW/bin/x86_64-w64-mingw32-clang" \
        i386_CC="$LLVM_MINGW/bin/i686-w64-mingw32-clang" \
        aarch64_CC="$LLVM_MINGW/bin/aarch64-w64-mingw32-clang" \
        arm64ec_CC="$LLVM_MINGW/bin/arm64ec-w64-mingw32-clang" \
        CFLAGS="-g -O2 -I$BREW/include" \
        LDFLAGS="-L$BREW/lib -Wl,-rpath,$BREW/lib" \
        PKG_CONFIG_PATH="$BREW/lib/pkgconfig" \
        --without-gstreamer --without-cups --without-sane --without-krb5 \
        --without-netapi --without-pcap --without-usb --without-v4l2 --without-capi \
        --without-gphoto --without-x --without-wayland --without-pulse --without-alsa \
        --without-oss --without-udev --without-inotify --without-vulkan --without-opencl \
        --without-ffmpeg > configure.log 2>&1 || { tail -30 configure.log; exit 1; }
fi

echo "building native ARM64 Wine ($JOBS jobs)"
make -j"$JOBS" > make.log 2>&1 || { grep -E 'error:|\*\*\*' make.log | head -20; exit 1; }
make install > install.log 2>&1 || { tail -20 install.log; exit 1; }

# Stage FEX-darwin translator DLLs and native ARM64 Unix helpers if built.
if [[ -f $FEX_OUT/build-arm64ec/Bin/libarm64ecfex.dll ]]; then
    echo "staging FEX-darwin translators into $PREFIX"
    install -m 755 "$FEX_OUT/build-arm64ec/Bin/libarm64ecfex.dll" "$PREFIX/lib/wine/aarch64-windows/libarm64ecfex.dll"
    install -m 755 "$FEX_OUT/build-arm64ec/Bin/libarm64ecfex.dll" "$PREFIX/lib/wine/aarch64-windows/xtajit64.dll"
fi
if [[ -f $FEX_OUT/build-wow64/Bin/libwow64fex.dll ]]; then
    install -m 755 "$FEX_OUT/build-wow64/Bin/libwow64fex.dll" "$PREFIX/lib/wine/aarch64-windows/libwow64fex.dll"
    install -m 755 "$FEX_OUT/build-wow64/Bin/libwow64fex.dll" "$PREFIX/lib/wine/aarch64-windows/xtajit.dll"
fi
for helper in libarm64ecfex.so libwow64fex.so; do
    if [[ -f $FEX_OUT/build-unix/$helper ]]; then
        install -m 755 "$FEX_OUT/build-unix/$helper" "$PREFIX/lib/wine/aarch64-unix/$helper"
        codesign -f -s - "$PREFIX/lib/wine/aarch64-unix/$helper" 2>/dev/null || true
    fi
done

# `make install` copies wine.app's contents without sealing the bundle, so
# re-embed the provisioning profile and sign the installed wine.app cleanly.
WINE_APP="$PREFIX/lib/wine/aarch64-unix/wine.app"
if [[ -d $WINE_APP ]]; then
    cp "$WINE_PROVISIONING_PROFILE" "$WINE_APP/Contents/embedded.provisionprofile"
    codesign --force --sign "$WINE_SIGNING_IDENTITY" \
        --entitlements "$SRC/loader/wine_arm64_entitlements.plist" \
        "$WINE_APP"
    codesign --verify --deep --strict "$WINE_APP"
fi

echo "native ARM64 Wine installed in $PREFIX"
