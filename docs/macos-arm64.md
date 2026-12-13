# Native ARM64 Wine 12 + FEX + ARM64EC on Apple Silicon macOS

MacBox GDK can run on Apple Silicon **without Rosetta 2** using upstream **ARM64 Wine 12**, either **FEX (`hadron-plus-perf`)** or Apple's **`CrossArchitecture.framework` (`libcrossarchitecture.dll`)** as the ARM64EC x86-64 translator, MacBox's native **Metal** backend (`MACBOX_GPU=metal`), and an **ARM64EC** build of `gdk-run.exe` (`arm64ec-pc-windows-msvc`).

With this stack:
- **MacBox itself (`gdk-run.exe`)** executes natively on Apple Silicon cores (descriptor sync, texture detiling and hardware ARMv8 AES hashing, inline 64-byte NEON staging copies, `watch::` write tracking, DirectStorage workers, shader translation, and direct ARM64 Metal bridge calls).
- **x86-64 GDK title binaries** execute in-process via FEX (with Apple Silicon Hardware TSO and `MAP_JIT` code buffers) or via Apple's `CrossArchitecture.framework` (`libcrossarchitecture.dll`).
- **Existing CrossOver Rosetta setups are unaffected:** unless `--arm64` / `MACBOX_WINE_ARM64=1` (or an `arm64` `WINE` binary) is selected, `./setup.sh`, `./macbox.sh`, `tools/macos/run.sh`, `tools/macos/test-wine.sh`, and `tools/macos/test-metal.sh` keep using CrossOver x86_64 Wine identically.

| Component | Default (`docs/macos.md`) | Native ARM64 (`--arm64` / `MACBOX_WINE_ARM64=1`) |
|---|---|---|
| Wine host | CrossOver x86_64 Wine (Rosetta 2) | Upstream Wine 12.0-rc1+ (`arm64`, zero Rosetta) |
| x86-64 translation | Rosetta 2 | FEX (`hadron-plus-perf`) or Apple `CrossArchitecture.framework` (`libcrossarchitecture.dll`) |
| `gdk-run.exe` | `x86_64-pc-windows-gnullvm` | `arm64ec-pc-windows-msvc` (auto-enabled; `MACBOX_ARM64EC=0` for x86_64) |
| Metal bridge | `x86_64-unix/macbox_metal.so` | `aarch64-unix/macbox_metal.so` |
| Metal Shader Converter | D3DMetal (`x86_64` only) | Standalone Apple MSC (`/usr/local/lib/libmetalirconverter.dylib`, `arm64`/universal) |

---

## Requirements

- **Apple Silicon Mac** running **macOS 27+** (required by Apple's `com.apple.developer.cross-architecture-support` entitlement for ARM64 Wine + FEX).
- **Apple Game Porting Toolkit 4.0 beta 4+** *(optional, only if using Apple's `CrossArchitecture.framework` instead of FEX)* — downloaded from Apple Developer Downloads; provides `CrossArchitecture.framework`, `libcrossarchitecture.so`, and `libcrossarchitecture.dll`.
- **Apple Developer account** capable of creating an Explicit App ID and macOS App Development provisioning profile (stock macOS 27 AMFI rejects ad-hoc signing for the cross-architecture entitlement).
- **Xcode Command Line Tools** (`/usr/bin/clang`, `codesign`, `security`) and **Homebrew**.

---

## Step-by-Step Setup

### Step 1: Install Homebrew Dependencies

```bash
brew install rustup freetype gnutls sdl2 cmake ninja bison flex msitools llvm lld
```

Ensure `rustup`'s toolchain is on `PATH`:

```bash
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
```

### Step 2: Install Standalone Apple Metal Shader Converter (`arm64`)

D3DMetal's bundled `libmetalirconverter.dylib` is `x86_64`-only and cannot be loaded by an `arm64` process. Download and install Apple's standalone **Metal Shader Converter** package from Apple Developer Downloads so `/usr/local/lib/libmetalirconverter.dylib` is installed, then verify it includes an `arm64` slice:

```bash
file /usr/local/lib/libmetalirconverter.dylib
# Expected: Mach-O universal binary ... or Mach-O 64-bit dynamically linked shared library arm64
```

### Step 3: Install `llvm-mingw` (ARM64EC Cross-Toolchain)

Wine 12, FEX, `libmimalloc-sys`, and the ARM64 Metal bridge stub require an `arm64ec-w64-mingw32` toolchain (Clang 22.1+ with UCRT). Download the `ucrt-macos-universal` release archive from [`mstorsjo/llvm-mingw`](https://github.com/mstorsjo/llvm-mingw/releases) and extract it into `target/llvm-mingw`:

```bash
mkdir -p target/llvm-mingw
tar -xf ~/Downloads/llvm-mingw-*-ucrt-macos-universal.tar.xz \
    --strip-components=1 -C target/llvm-mingw

target/llvm-mingw/bin/arm64ec-w64-mingw32-clang --version
```

*(If you keep `llvm-mingw` elsewhere, pass `LLVM_MINGW=/path/to/llvm-mingw` to the build scripts and `MACBOX_LLVM_MINGW=/path/to/llvm-mingw` when invoking Cargo.)*

### Step 4: Create Your Apple Developer Signing Identity & Provisioning Profile

No Apple Developer credentials, Team IDs, UDIDs, or profiles are committed to this repository — you sign `wine.app` locally with your own identity:

1. **Find your Mac's Provisioning UDID** *(important: on Apple Silicon, register the **Provisioning UDID**, not the legacy Hardware UUID)*:
   ```bash
   system_profiler SPHardwareDataType | awk '/Provisioning UDID/{print $3}'
   ```
2. **Register the device** in Apple Developer → *Certificates, Identifiers & Profiles* → *Devices* using that Provisioning UDID.
3. **Create an Explicit App ID** (for example `com.example.macbox.wine`) and enable **Cross-architecture Compatibility Framework** (`com.apple.developer.cross-architecture-support`).
4. **Create and download a macOS App Development provisioning profile** bound to that App ID, your **Apple Development** signing certificate, and your registered Mac. Save it outside the repo (e.g., `~/.config/macbox-macos/wine-arm64.provisionprofile`).
5. **Verify your signing identity and profile locally before building:**
   ```bash
   # Copy the exact quoted "Apple Development: ..." string from this output:
   security find-identity -v -p codesigning

   # Confirm your Provisioning UDID appears in ProvisionedDevices:
   security cms -D -i ~/.config/macbox-macos/wine-arm64.provisionprofile \
       | grep -A3 ProvisionedDevices
   ```

### Step 5: Build Native ARM64 Wine 12 + FEX (`hadron-plus-perf`)

Run `tools/macos/build-wine-arm64.sh` with your signing details:

```bash
WINE_SIGNING_IDENTITY="Apple Development: Your Name (TEAMID)" \
WINE_BUNDLE_ID="com.example.macbox.wine" \
WINE_PROVISIONING_PROFILE="$HOME/.config/macbox-macos/wine-arm64.provisionprofile" \
tools/macos/build-wine-arm64.sh
```

What this script does automatically:
1. Clones upstream Wine (`WINE_ARM64_REF`, default `wine-12.0-rc1`) into `target/wine-arm64-src` (via the space-free symlink `~/Library/Caches/macbox-macos-arm64/target`).
2. Calls `tools/macos/build-fex-arm64.sh` if FEX is not built yet, which fetches pinned `FEX-darwin` (`0834800`) + clean upstream FEX (`e3b30dda` / `FEX-2611` + 5 submodules), applies the 5 `hadron/` macOS patches + 14 verified non-codegen `local/` patches + `tools/macos/patches-fex/0001-macos-arm64-perf-codebuffer-readfile-diskcache.patch` + `tools/macos/patches-fex/0002-fexcore-flush-avx-high-before-side-effects.patch`, and compiles `libarm64ecfex.dll`, `libarm64ecfex.so`, and `libwow64fex.so`.
3. Applies the Wine 12 patches in `tools/macos/patches-wine12/` (including the `CrossArchitecture.framework` ARM64EC patches), configures Wine with `--enable-archs=arm64ec,aarch64,i386 --with-mingw=clang`, builds, and installs into `target/wine-arm64`.
4. Stages FEX's ARM64EC PE translator and Unix helpers into `target/wine-arm64/lib/wine/aarch64-{windows,unix}/`, embeds your provisioning profile into `wine.app`, and re-signs + verifies `wine.app`.

Smoke-test the finished Wine binary:

```bash
codesign --verify --deep --strict target/wine-arm64/lib/wine/aarch64-unix/wine.app
LMISXH_AKMOCL_EFLAGS=0 WINEMSYNC=1 target/wine-arm64/bin/wine cmd /c "echo native-arm64-wine-ok"
```

### Step 6: Build the Native ARM64 Metal Bridge

```bash
MACBOX_BRIDGE_ARCH=arm64 sh tools/macos/metal-bridge.sh \
    target/metal target/llvm-mingw/bin/arm64ec-w64-mingw32-clang
```

This produces `target/metal/aarch64-unix/macbox_metal.so` (`arm64`) and `target/metal/aarch64-windows/macbox_metal.dll` (ARM64EC Wine builtin stub). *(Pass `WINE_SIGNING_IDENTITY=...` if your environment requires non-ad-hoc signing for `.so` libraries; pass `none` as `WINDOWS_CC` to compile-check the `.so` alone.)*

### Step 7: Set Up Native ARM64EC `gdk-run.exe` Cross-Compilation

Install the prebuilt Rust `arm64ec` target and fetch Microsoft's official ARM64X CRT + Windows 11 SDK import libraries into the local cache outside git (`~/Library/Caches/macbox-macos-arm64/arm64ec-sdk/`):

```bash
rustup target add arm64ec-pc-windows-msvc
tools/macos/fetch-arm64ec-sdk.sh
```

`.cargo/config.toml` automatically wires:
- `tools/macos/arm64ec-lld-link.sh` as linker (passes `/libpath:` for the cached CRT/UCRT/UM ARM64X import libraries to `lld-link`).
- `tools/macos/arm64ec-cc.sh` as C/C++ compiler wrapper (compiles `libmimalloc-sys` as pure C11 via `arm64ec-w64-mingw32-clang`, matching `gnullvm` without pulling in MinGW C++ exception personality symbols).

### Step 8: Run & Verify

```bash
# 1. Verify native ARM64EC gdk-run.exe boots under ARM64 Wine 12:
MACBOX_WINE_ARM64=1 tools/macos/run.sh --version

# 2. Run write-watch & loader unit tests under ARM64 Wine 12 (ARM64EC):
MACBOX_WINE_ARM64=1 tools/macos/test-wine.sh -p gdk-gpu --lib watch:: -- --test-threads=1
MACBOX_WINE_ARM64=1 tools/macos/test-wine.sh -p gdk-loader --lib -- --test-threads=1

# 3. Run the hardware Metal test suite (zero Rosetta):
MACBOX_WINE_ARM64=1 tools/macos/test-metal.sh

# 4. Run a GDK executable via macbox.sh (auto-tuned preset + ARM64 Wine + ARM64EC):
./macbox.sh --arm64 /path/to/your/title.exe

# Or invoke tools/macos/run.sh directly:
MACBOX_WINE_ARM64=1 tools/macos/run.sh run --execute /path/to/your/title.exe --console series-x

# Optional: force x86-64 gdk-run.exe under FEX/CrossArch (keeping ARM64 Wine + ARM64 Metal bridge):
./macbox.sh --arm64 --no-arm64ec /path/to/your/title.exe
```

### Using Apple `CrossArchitecture.framework` Instead of FEX (GPTK 4.0 beta 4+)

Using Apple's `CrossArchitecture.framework` (`libcrossarchitecture.dll`) as Wine 12's ARM64EC translator instead of FEX requires **macOS 27+** and **Apple Game Porting Toolkit 4.0 beta 4+** (from Apple Developer Downloads), which supplies `CrossArchitecture.framework`, `libcrossarchitecture.so`, and `libcrossarchitecture.dll`.

1. **Stage the GPTK 4.0 beta 4 CrossArchitecture files** into your built `target/wine-arm64/` installation, preserving Apple's code signatures (`ditto` or `cp -a`):
   - `CrossArchitecture.framework` → `target/wine-arm64/lib/external/CrossArchitecture.framework` *(matched by `libcrossarchitecture.so`'s `@loader_path/../../external` rpath)*
   - `libcrossarchitecture.so` → `target/wine-arm64/lib/wine/aarch64-unix/libcrossarchitecture.so`
   - `libcrossarchitecture.dll` → `target/wine-arm64/lib/wine/aarch64-windows/libcrossarchitecture.dll`
2. **Select `libcrossarchitecture.dll` in your Wine prefix** (Wine 12's `load_arm64ec_module()` reads the `(Default)` value of `HKLM\Software\Microsoft\Wow64\amd64`):
   ```bash
   # Switch prefix from FEX to Apple CrossArchitecture.framework:
   WINEPREFIX=/path/to/your/wineprefix target/wine-arm64/bin/wine reg add \
     'HKLM\Software\Microsoft\Wow64\amd64' /ve /t REG_SZ /d libcrossarchitecture.dll /f

   # Switch back to FEX at any time:
   WINEPREFIX=/path/to/your/wineprefix target/wine-arm64/bin/wine reg add \
     'HKLM\Software\Microsoft\Wow64\amd64' /ve /t REG_SZ /d xtajit64.dll /f
   ```

Once configured, MacBox supports `CrossArchitecture.framework` out of the box:
- `gdk-gpu::watch::crossarch()` detects `libcrossarchitecture.dll` at runtime (`wine host      native arm64 (CrossArch)` in startup logs).
- `MACBOX_NOP_CLWB` is automatically enabled under `CrossArchitecture.framework` (just like Rosetta 2, where `clwb` faults per write-back loop).
- `wine-ntdll-arm64ec-reset-insimulation.patch` clears stale `InSimulation == 1` state when `ResetToConsistentState` returns under `libcrossarchitecture.dll`, preventing `NtContinue` from branching ARM64 directly to x86-64 code (zero overhead on FEX).
- `wine-ntdll-arm64ec-crossarch-protect-lock.patch` runs `PAGE_READONLY`/`PAGE_READWRITE` `NtProtectVirtualMemory` syscalls outside `libcrossarchitecture.dll`'s global `NotifyMemoryProtect` spinlock, eliminating multi-threaded write-watch lock contention during streaming.

---

## Environment Variables

| Variable | Default / Effect |
|---|---|
| `MACBOX_WINE_ARM64=1` | Select `target/wine-arm64/bin/wine` (or `~/Library/Caches/macbox-macos-arm64/target/wine-arm64/bin/wine`) in `run.sh`, `test-wine.sh`, and `test-metal.sh` |
| `MACBOX_ARM64EC=1\|0` | Auto-enabled when `WINE` is `arm64` and both the cached ARM64EC SDK and `arm64ec-pc-windows-msvc` target exist; set `0` to run x86-64 `gdk-run.exe` under FEX |
| `MACBOX_BRIDGE_ARCH=arm64\|x86_64` | Architecture built by `tools/macos/metal-bridge.sh` (auto-detected from `WINE` in `run.sh`) |
| `MACBOX_ARM64EC_SDK=<dir>` | Override cached ARM64EC SDK path (default `~/Library/Caches/macbox-macos-arm64/arm64ec-sdk`) |
| `MACBOX_LLVM_MINGW=<dir>` | Override `llvm-mingw` root for `arm64ec-cc.sh` / `arm64ec-lld-link.sh` (default `target/llvm-mingw`) |
| `MACBOX_MSC_LIB=<path>` | Override Metal Shader Converter dylib (auto-picks `/usr/local/lib/libmetalirconverter.dylib` on ARM64) |
| `WINE_SIGNING_IDENTITY` / `WINE_BUNDLE_ID` / `WINE_PROVISIONING_PROFILE` | User-supplied Apple Developer signing inputs required by `tools/macos/build-wine-arm64.sh` |
| `LMISXH_AKMOCL_EFLAGS=0` | Auto-set for ARM64 Wine (required by `FEX-darwin` on upstream Wine without the optional carried-EFLAGS patch) |
| `FEX_MULTIBLOCK=1`, `FEX_DISKCACHE=1`, `FEX_DISABLEL2CACHE=1`, `FEX_DISKCACHEMAXFILESIZE=4294967296` | Auto-set for ARM64 Wine; disabling FEX's L2 cache avoids 2,048-page cap thrashing on large executables |
| `MACBOX_UNIX_WATCH=0` | Auto-set in `run.sh` and ARM64 `test-metal.sh` so write-watch faults route through Windows VEH instead of intercepting Wine 12's ARM64 `SIGSEGV` handler |

---

## Architecture & Patch Notes

### Bridge & Runtime Changes
- **Native Unix-side VM & host-memory bridge calls (`ABI 31`):** `tools/macos/metal-bridge.sh`, `tools/macos/metal-bridge-submit.sh`, and `crates/gdk-gpu/src/metal/bridge.rs` add `Call::VmRemap` (`mach_vm_remap`), `Call::VmDetach` (`mmap(MAP_PRIVATE | MAP_FIXED | MAP_ANON)`), `Call::HostMemory` (`sysctlbyname`), and `InitArgs.host_flags` (`arm64` host vs `sysctl.proc_translated`). `MetalPhysicalHeap::alias_view`, `metal_detach_view`, and `release_copies::host::memory()` route through `macbox_metal.so` instead of executing raw x86-64 XNU `syscall` instructions inside PE code.
- **Wine 12 Unix-call dispatcher:** Upstream Wine 12 exports `@ extern -private __wine_unix_call_dispatcher` (a pointer slot in `ntdll.dll` redirected to `__wine_unix_call_arm64ec`) instead of Wine 11's direct `__wine_unix_call` function. `Bridge::load()` tries `__wine_unix_call` first and falls back to dereferencing `__wine_unix_call_dispatcher`.
- **Darwin vs. Rosetta detection (`crates/gdk-gpu/src/watch.rs`):** Splits `wine_darwin()` (all macOS Wine hosts) from `native_arm64_wine()` (`MACBOX_WINE_ARM64=1`, `arm64ec` target, or `IsWow64Process2` returning `IMAGE_FILE_MACHINE_ARM64 = 0xAA64`) and `rosetta()` (`wine_darwin() && !native_arm64_wine()`). Masked-store patching (`stores_need_patching()`) covers both Rosetta (hang) and Wine ARM64EC + FEX (upper 128-bit `YMM` lane dropped on `vpmaskmovd` `PAGE_READONLY` resume).
- **ARM64EC hot paths:**
  - 4-lane hardware ARMv8 AES `hash_bytes_arm64_aes` (`vaeseq_u8`/`vaesmcq_u8`) dispatched via `IsProcessorFeaturePresent(PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE)`, keeping `hash_sub_and_pages` bit-for-bit consistent.
  - Inline 64-byte NEON `copy_nonoverlapping_arm64` for direct-mapped texture staging, avoiding `VCRUNTIME140.dll!memcpy -> ucrtbase.dll!memmove` scalar fallback on misaligned buffers.
  - TEB TLS reads (`ldr {}, [x18, #0x58]` in `gdk-loader/{threads,tls}.rs`), `cntvct_el0` counter reads (`gdk-loader/crash.rs`), `extern "system"` ABI (`gdk-loader/masked.rs`), NEON descriptor write tests (`descriptor/host/split_tests.rs`), ARM64EC sampler inline asm (`profile/sampler.rs`), and a 32-byte x86-64 trampoline slab in `replay/hook.rs` (working around `#[unsafe(naked)]` EC symbol mangling).

### Wine 12 & FEX Patch Queues
- **Wine 12.0-rc1 patches (`tools/macos/patches-wine12/`):**
  - `ntdll-skip-host-mappings.patch`: skip host-mapped regions (e.g. Metal allocations) when scanning for free Wine VA space.
  - `coreaudio-event-timer.patch`: CoreAudio event-driven timer fix.
  - `winemac-metal-functions.patch`: exports the 10-entry `macdrv_functions` table (`dlls/winemac.drv/metal_bridge.c`) so `macbox_metal.so` can attach `CAMetalLayer` to a Wine `HWND` without CrossOver.
  - `wine-msync.patch`: CrossOver's LGPL 2.1+ Mach-semaphore `inproc_sync` backend for `WINEMSYNC=1`.
  - `wine-ntdll-macos-arm64-tso-cpuregs.patch`: enables per-thread Apple Silicon Hardware TSO via `thread_set_x86_64_compat(1)` and populates dynamic ARM64 CPU ID registers + synthesized `CTR_EL0` so FEX detects LSE/LSE2/AFP/RPRES.
  - `wine-ntdll-macos-map-jit.patch`: backs `MEM_EXTENDED_PARAMETER_WINE_UNIX_JIT = 0x80000000` with `MAP_JIT`, eliminating software W^X `SIGBUS`/`SIGSEGV` + `mprotect` TLB shootdowns on FEX JIT buffers.
  - `wine-ntdll-arm64ec-reset-insimulation.patch`: clears stale `InSimulation` after `ResetToConsistentState` for `libcrossarchitecture.dll` exceptions without affecting FEX.
  - `wine-ntdll-arm64ec-crossarch-protect-lock.patch`: avoids holding `libcrossarchitecture.dll`'s global `NotifyMemoryProtect` spinlock across `PAGE_READONLY`/`PAGE_READWRITE` `NtProtectVirtualMemory` syscalls.
- **Reproducible FEX build (`tools/macos/build-fex-arm64.sh` & `tools/macos/patches-fex/`):**
  - Applies only the 5 `hadron/` macOS patches + 14 verified non-codegen `FEX-darwin` `local/` patches (avoiding codegen/IR patches that corrupt `FEX_MULTIBLOCK=1`), plus `0001-macos-arm64-perf-codebuffer-readfile-diskcache.patch`:
    1. Raises `SharedCodeBuffer` from 16 MiB / 128 MiB to **512 MiB initial / 1024 MiB max** to prevent periodic `ClearCodeCache` rollover storms on large executables, and fixes `dc cvau` in `ExitFunctionLink` (`&Record->HostCode`) for >128 MiB indirect jump thunks.
    2. Short-circuits `BTCpu64NotifyReadFile` when `[Address, Address + Size)` does not intersect executable intervals (avoiding global `ThreadCreationMutex` + exclusive `CodeInvalidationMutex` stalls during streaming I/O) and skips `ScopedJITWrite` on empty invalidation ranges.
    3. Re-checks `LookupCache->FindBlock` after `DiskCache::Lookup` hits before `LoadCachedCode` to avoid duplicate allocations on concurrent thread races.
  - Plus `0002-fexcore-flush-avx-high-before-side-effects.patch`:
    - On non-SVE ARM64 hosts (Apple Silicon), FEX stores `YMM0..15` upper 128-bit lanes (`AVXHigh0..15`), `DF`, and `MM0..7` in `CPUState` memory via `RegCache`, while `Core.cpp` only flushed SRA registers (`FlushRegisterCache(true)`) before `_GuestOpcode`. Any `PAGE_READONLY` write-watch fault mid-block reconstructed stale/zero `avx_high[0..15]` and reloaded them on `EXCEPTION_CONTINUE_EXECUTION`, silently corrupting live `YMM` registers (including 256-bit stores/masked stores and scalar faults inside AVX loops).
    - Adds `OpDispatchBuilder::FlushContextWrittenForFault()` before `_GuestOpcode` on instructions that can have side effects (flushing dirty `AVXHigh`/`DF`/`MM` slots to `CPUState` while keeping `RegCache.Cached` warm for in-block reads) and bumps `DiskCache::FormatVersion` (`44 -> 4401`) so pre-fix cached JIT blocks are automatically pruned.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `wine.app` killed immediately by AMFI / `CPProfileManager Code=-212` | Profile uses Hardware UUID instead of Apple Silicon Provisioning UDID, or `wine.app` wasn't re-signed after install | Register the **Provisioning UDID** (`system_profiler SPHardwareDataType`), regenerate profile, re-run `build-wine-arm64.sh` |
| `dlopen(...libmetalirconverter.dylib): incompatible architecture (have 'x86_64', need 'arm64')` | `MACBOX_MSC_LIB` points at D3DMetal's x86_64-only copy | Install Apple's standalone Metal Shader Converter and unset `MACBOX_MSC_LIB` (or set it to `/usr/local/lib/libmetalirconverter.dylib`) |
| `macbox_metal.dll loaded without its unix library` | Missing `arm64` bridge build or stale `x86_64` stub on `MACBOX_METAL_DLL` | Rebuild with `MACBOX_BRIDGE_ARCH=arm64 sh tools/macos/metal-bridge.sh target/metal target/llvm-mingw/bin/arm64ec-w64-mingw32-clang` |
| FEX aborts or hangs at startup on upstream Wine | `LMISXH_AKMOCL_EFLAGS` unset | Export `LMISXH_AKMOCL_EFLAGS=0` (`run.sh`, `test-wine.sh`, `test-metal.sh` set this automatically) |
| Write-watch VEH test faults when `MACBOX_GPU=metal` is active | `MACBOX_UNIX_WATCH` intercepts Wine 12's ARM64 `SIGSEGV` handler | Set `MACBOX_UNIX_WATCH=0` (`run.sh` and ARM64 `test-metal.sh` set this automatically) |
| `ARM64EC SDK not found` when linking `arm64ec-pc-windows-msvc` | Cached Microsoft ARM64X `.lib` files missing | Run `tools/macos/fetch-arm64ec-sdk.sh` (requires `brew install msitools`) |
