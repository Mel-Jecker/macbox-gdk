# MacBox GDK on Apple Silicon macOS

MacBox GDK runs Xbox Series X|S (GDK) executables on Apple Silicon Macs under Rosetta 2 + patched x86_64 CrossOver Wine, translating D3D12.X directly to **Apple Metal** (`MACBOX_GPU=metal`) or via Apple's D3DMetal (`MACBOX_GPU=d3d12`).

## Setup

Run `./setup.sh` from the repository root on macOS 15+ (Apple Silicon):
1. Installs required build tools via Homebrew (`rustup`, `llvm`, `lld`, `mingw-w64`, `bison`, `flex`, `pkgconf`).
2. Installs the pinned Rust toolchain and `x86_64-pc-windows-gnullvm` target.
3. Builds x86_64 dependencies (`tools/macos/build-deps.sh`) and patched CrossOver Wine (`tools/macos/build-crossover-wine.sh`) with SDL2 controller support and the compatibility patches in `tools/macos/patches/` (virtual-memory fixes, `NtQueryDirectoryObject` restart-byte fix, skipping the WASAPI CoreAudio event timer for polling streams, following the macOS default audio output device on live device switches, stopping a spatial audio stream's audio client when a title releases the stream before its objects, and bounds-checking long DWARF symbol names in `dbghelp.dll`).
4. Extracts `D3DMetal.framework` (and `libmetalirconverter.dylib`) from Apple's Game Porting Toolkit `.dmg`.
5. Signs Wine's loader (`bin/wine` and `lib/wine/x86_64-unix/wine`) ad hoc, because MetalFX temporal upscaling needs a process with a valid code signature.
6. Builds `gdk-run.exe`.

To verify the CoreAudio timer patch, run `tools/macos/tests/coreaudio-event-timer.sh`
with MinGW-w64 installed and a default audio output device available. Set
`WINE` to test a specific CrossOver executable. Pass `--expect-unpatched` to
check the original timer counts on an unpatched CrossOver 26.3.0 runtime.

To verify the spatial audio patch, run
`tools/macos/tests/mmdevapi-spatial-stream-release.sh` the same way. On a
Wine without the patch it reports one `audio_client_timer` thread left after
the stream is released.

## Running a GDK Executable

`tools/macos/run.sh` defaults to `MACBOX_GPU=metal`, builds `target/metal` automatically if missing or outdated, wires `MACBOX_METAL_DLL`, `MACBOX_MSC_LIB`, `WINEDLLPATH`, and `MACBOX_METAL_CACHE`, sets Apple Silicon RDNA2/D3D12.X compatibility defaults, keeps the default Wine prefix outside the repository (`~/Library/Caches/macbox-gdk/wineprefix`), and converts POSIX `/...` paths in arguments and `MACBOX_*` variables to Wine `Z:\...` paths:

```bash
# Default (Series S profile, native Metal)
tools/macos/run.sh run --execute /path/to/your/gdk-title/your_title.exe

# Series X profile
tools/macos/run.sh run --execute /path/to/your/gdk-title/your_title.exe --console series-x
```

When MacBox exits, or `run.sh` gets Ctrl-C, SIGTERM or SIGHUP, the script stops its Wine prefix (`wineserver -k` of the same Wine and `WINEPREFIX`), so no `wineserver` or `winedevice.exe` is left behind. A prefix that another `run.sh` still uses stays up; other prefixes and Wine installs are not touched.

To rebuild the native Metal bridge manually:

```bash
sh tools/macos/metal-bridge.sh target/metal tools/macos/gnullvm-cc.sh
```

This builds `target/metal/x86_64-unix/macbox_metal.so` and `target/metal/x86_64-windows/macbox_metal.dll`. If you invoke `gdk-run.exe` directly under Wine without `tools/macos/run.sh`, set `MACBOX_GPU=metal`, `WINEDLLPATH=/path/to/target/metal`, `MACBOX_METAL_DLL=Z:\path\to\target\metal\x86_64-windows\macbox_metal.dll`, and `MACBOX_MSC_LIB=/path/to/libmetalirconverter.dylib`.

## Key Environment Variables

| Variable | Effect |
|---|---|
| `MACBOX_GPU=metal` | Use the native Metal backend (`tools/macos/run.sh` default; set `d3d12` for D3DMetal) |
| `MACBOX_BCPACK_TABLES=<file>` | Optional override path for BCPack constant tables (defaults to bundled format tables) |
| `MACBOX_CACHE_DIR=<dir>` | Override shader/pipeline cache directory (must be outside this repository). At start, MacBox deletes the shader translations of every other translator build in this directory, so give each build you switch between a directory of its own to keep its translations. |
| `MACBOX_SKIP_PIPELINES=<hash,...>` | Leave out pipelines that use these shaders (16-digit hashes), e.g. to drop an effect that renders wrongly. A workaround, not a fix |
| `MACBOX_RATE_PREFIXES=<name>:<period>[:<phase>],...` | Experimental Metal-only cadence for explicitly selected compute dispatches. See below. |
| `MACBOX_DATA_DIR=<dir>` | Override persistent save-data directory (must be outside this repository) |
| `MACBOX_FAULT_TRACKING=0\|1` | Write-watch page tracking (`tools/macos/run.sh` defaults to `1` on macOS 27+ and `0` on macOS 26.x, where Rosetta cannot resume cross-page 32-byte AVX stores) |
| `MACBOX_NMT_PAGES=<rules>` | Fewer guarded pages via staged copy tracking: `count`, `copies`, `views`, `heaps` (picture risk), or `1` = `count,copies,views`. `tools/macos/run.sh` defaults to `1` with fault tracking on (macOS 27+) and the Metal backend; `0`/`off` guards everything as before |
| `MACBOX_HEAP_DEFER_GUARD=0\|1` | Opt-in (default `0`): keeps descriptor-heap 64 KiB pages opened during a frame writable until frame rollover instead of re-guarding on every submission, cutting repeated write-fault and protection-call cycles while rescanning only frame-opened pages |
| `MACBOX_HEAP_DEFER_MAX_SUBMITS=<n>` | Maximum consecutive deferred descriptor-heap syncs before re-guarding when `MACBOX_HEAP_DEFER_GUARD=1` (default `64`; caps rescan cost during non-presenting sequences) |
| `MACBOX_FIDELITYFX_SPATIAL=0` | Disable the native MetalFX stand-in and run the title's own FidelityFX binaries (`DeserializeComputePipelineStateX` currently returns `E_NOTIMPL`; use `MACBOX_FIDELITYFX_METALFX` to choose the upscaler mode) |
| `MACBOX_FIDELITYFX_METALFX=temporal\|spatial\|bilinear` | Select the MetalFX upscaler backend (`temporal` default: `MTLFXTemporalScaler` with Halton jitter; `spatial`: `MTLFXSpatialScaler`; `bilinear`: compute fallback). Temporal needs Wine's loader to have a valid code signature, which `setup.sh` gives it. Without one the bridge uses the spatial scaler and says why, but the title still jitters its frames for temporal, so the image shimmers until `./setup.sh` is run or `spatial` is set |
| `MACBOX_METALFX_FG=1` | MetalFX frame generation (`MTLFXFrameInterpolator`, macOS 26+). It interpolates from the depth and motion vectors the title hands its FidelityFX temporal upscaler, so it only works once the title dispatches that upscaler (`MetalFX upscaling recorded` in the log). Many titles do so only in gameplay; some only under another console profile (`--console series-s`) or another upscaler setting in the title. The log says `MetalFX Frame Generation active` when the first frame is interpolated, and says once if none has been after 60 s of presented frames, and whether the upscaler ran at all. The FPS HUD shows `FG` only while interpolated frames are shown |
| `MACBOX_FG_AUTO=1` | With `MACBOX_METALFX_FG=1`: frame generation for titles that never dispatch their FidelityFX upscaler (their own TAA). It works on render-target *shapes* (size and format), not passes: the scene depth size is, of the depth targets written together with a colour target of their size, the size with the most draws over the last 30 frames (not the largest: UI passes often have an output-size depth target; `fg auto: scene depth size ...` in each report); per frame, the velocity shape is the two-channel 16-bit colour shape of that size (RG16 float/unorm/snorm; RG16 uint/sint, RG32F and RGBA16F as fallbacks, which never top a frame while an RG16 one was written in the last 120 frames) with the most draws summed over every pass writing it, with or without depth, and the depth shape the depth shape of that size with the most draws. A (velocity, depth) shape that tops at least 80% of the last 30 frames is locked (`fg auto: locked ... (top in N of the last 30 frames)`; one topping 80% of the last 120 replaces it, `fg auto: relocked`). Each frame then takes one depth and motion snapshot, right after the pass predicted to be the last one writing the velocity shape (the fewest such passes of the last 8 frames), with the scene depth texture last written (`macbox_metal: fg auto: first snapshot taken ...`; the velocity pass's viewport on change: `fg auto: velocity pass viewport X,Y WxH of WxH (the whole target\|part of the target ...)`, interpolation maps the whole velocity target onto the presented image). After 300 frames, then every 1800, it logs the top 5 candidates (`fg auto: candidate WxH fmt=.. draws=.. passes=.. textures=.. depth=WxH fmt=.. last pass#=.. frames=.. top=.. (%)`, per frame), the passes writing the presented texture (`fg auto: ui presented ...`) and the 15 render-target shapes with the most draws (`fg auto: target ...`); formats are `MTLPixelFormat` values. Camera defaults: near 0.1, far 1000, 60°, no jitter. Default off |
| `MACBOX_FG_AUTO_MV=px\|uv\|ndc[,-]` | `MACBOX_FG_AUTO=1`: motion-vector units of the found velocity target (`uv`: scaled by its width and height; `ndc`: half of them, y flipped; `,-` negates). Unset (default), the bridge calibrates them: for up to the first 60 frames with camera motion after the lock it does not interpolate, compares on a coarse grid the current image against the previous one warped by the motion read in each unit and sign and not at all, and applies the best (`macbox_metal: fg auto: mv calib err zero=.. px=.. ... -> uv,- scale=..`). If the best is not at least 15% below zero motion the target is rejected (`fg auto: rejected`: no frame generation for it; calibrated again after 1800 snapshots, 3 tries). `MACBOX_METALFX_FG_MV_SCALE=<x>,<y>` overrides the scale and skips the calibration |
| `MACBOX_FG_AUTO_DEPTH_REV=0\|1` | `MACBOX_FG_AUTO=1`: depth direction when the depth target's clear was not seen (a clear below 0.5 means reversed depth; default `1`) |
| `MACBOX_FG_AUTO_UI=mask\|off\|zero-motion` | `MACBOX_FG_AUTO=1`, for titles that draw their UI into the presented image. `mask` (default): the presented texture is copied before (or after, `MACBOX_FG_AUTO_UI_PRE`) its first render pass since it was last presented (`fg auto: ui pre-ui target WxH fmt=.. (first writer since its last present: .. draws, with a\|no depth target, by handle\|shape, ...)`, logged on change), the pre-UI images are interpolated, and under the UI mask the interpolated frame shows the newest real frame's final pixel, unwarped. The mask works on 4x4-pixel blocks: a block is UI where the final image differs from the pre-UI image (`MACBOX_FG_AUTO_UI_EPS`); the mask is dilated (`MACBOX_FG_AUTO_UI_DILATE`), held for some real frames after the UI was last seen (`MACBOX_FG_AUTO_UI_HOLD`), covers the black bars of letterboxed and pillarboxed images (`MACBOX_FG_AUTO_UI_BARS`), and is blended over its edge; the interpolator gets zero motion under it (`MACBOX_FG_AUTO_UI_ZM`). Now and then `macbox_metal: fg auto: ui mask coverage X% with the copy before\|after the first pass (other copy: Y%\|not copied), masked Z% (eps=.. dilate=.. px hold=.. frames zero-motion=.. bars=.., ...)` (X: blocks that differ, Z: blocks masked); on change `fg auto: ui black bars top=.. bottom=.. left=.. right=.. px`. `zero-motion`: final images, with zero motion where the previous and current final pixels are the same. `off`: final images as they are |
| `MACBOX_FG_AUTO_UI_PRE=before\|after\|auto` | `MACBOX_FG_AUTO_UI=mask`: the pre-UI copy. `before` (default): the presented texture before its first render pass (titles that make the scene there with compute or a copy, so that their first render pass already draws UI); `after`: as that pass left it (titles whose first render pass is the scene's upscale or resolve). Only that copy is taken. `auto` takes both and leaves `before` only when it differs from the final image over more than 60% of it while `after` differs over less than half of that, for over 2 s, and returns when `before` stays under 30% for 2 s (`fg auto: ui mask now uses the copy ...`); each switch resets the interpolation history, and `before` legitimately covers menus and loading screens, so `auto` may warp those |
| `MACBOX_FG_AUTO_UI_EPS=<0..1>` | `MACBOX_FG_AUTO_UI=mask`: the largest difference of any channel of any pixel of a 4x4 block between the final and the pre-UI image that is not UI (default `0.008`, two 8-bit steps) |
| `MACBOX_FG_AUTO_UI_DILATE=<0..32>` | `MACBOX_FG_AUTO_UI=mask`: grow the UI mask by about this many pixels, rounded to 4-pixel blocks (default `6`, i.e. 2 blocks); `0` also turns off the blended edge |
| `MACBOX_FG_AUTO_UI_HOLD=<0..120>` | `MACBOX_FG_AUTO_UI=mask`: real frames a block stays masked after its UI was last seen, for fading boxes and text (default `8`) |
| `MACBOX_FG_AUTO_UI_ZM=0\|1` | `MACBOX_FG_AUTO_UI=mask`: zero motion under the mask for the interpolator (default `1`) |
| `MACBOX_FG_AUTO_UI_BARS=0\|1` | `MACBOX_FG_AUTO_UI=mask`: mask the black rows at the top and bottom and the black columns at the sides of the final image (default `1`) |
| `MACBOX_METALFX_SHARPNESS=<0..1>` | Optional perceptual RCAS post-upscale sharpening strength (default `0`, or title-requested sharpness when non-zero) |
| `MACBOX_METAL_STRETCH=1` | Stretch presented frame to fill the drawable instead of aspect-preserving letterboxing |
| `MACBOX_DRAWABLE_MAX=<WxH>` | Cap `CAMetalLayer.drawableSize` (preserving aspect ratio) so `--fullscreen` on Retina/4K/5K displays can present at a lower pixel budget (e.g. `1920x1080`) while CoreAnimation hardware-scales it to the panel |
| `MACBOX_DISPLAY_MODE=<WxH[@Hz]>` | Override the DXGI output display mode reported to the title (default `3840x2160@60`; e.g. `1920x1080@120`) |
| `MACBOX_PRESENT_METALFX=1` | Upscale the final presented plane with `MTLFXSpatialScaler` whenever the fitted destination viewport is larger than the presented texture |
| `MACBOX_METAL_RETINA=0` | Keep the Metal layer at scale 1 instead of the window's screen scale (by default the drawable matches the window's pixels on Retina displays, so the picture is not upscaled again by the system) |
| `MACBOX_PIPELINE_SKIP=1` | Skip a draw or dispatch whose pipeline is not compiled within the frame's wait budget, instead of waiting for it (the default). Keeps frames short while a cold cache compiles, but a pass the title draws only once, such as a table at load, then stays missing for the session |
| `MACBOX_COMPUTE_BUDGET_MS=<ms>` | Per-frame wait budget for newly compiled compute pipelines during gameplay; setting it also turns on skipping (`MACBOX_PIPELINE_SKIP=1`). Without a value, skipping uses an adaptive budget of `6` ms on first use when `<= 8` pipelines are queued, else `4` ms |
| `MACBOX_GRAPHICS_BUDGET_MS=<ms>` | Per-frame wait budget for newly compiled graphics pipelines during gameplay; setting it also turns on skipping (`MACBOX_PIPELINE_SKIP=1`). Without a value, skipping uses an adaptive budget of `4` ms on first use when `<= 8` pipelines are queued, else `2` ms |
| `MACBOX_WINDOW_MAX=<WxH>` | Maximum initial window size (e.g. `1280x720`) |
| `MACBOX_FULLSCREEN=1` | Show the title in a borderless window covering the whole display (the one under the pointer at launch, or the one `MACBOX_WINDOW_SECONDARY` names); moved to another display, it covers that one. `MACBOX_WINDOW_MAX` is then ignored. The title's render resolution is unchanged; upscaling and frame generation output at the display's size (`./macbox.sh --fullscreen`) |
| `MACBOX_PRESENT_PLANE=<n>` | Override presented swapchain plane index (Series S multi-plane defaults to plane `0`) |
| `MACBOX_PRESENT_COMPOSITE=0\|1` | Force overlay plane compositing off or on (Series S defaults to `1`) |
| `MACBOX_SCREEN_PASS_WAIT=<sec>` | Wait budget in seconds for full-screen pipelines (default `15`, `0` disables) |
| `MACBOX_BVH_BUILDER=0\|1` | Toggle ray-tracing BVH builder execution (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_TITLE_ARGV=1` | Give the title `argv` = its exe plus the arguments after `--`, in place of MacBox's own command line |
| `MACBOX_PACKAGE_OVERLAY=<dir>` | Opt-in read-only overlay directory layered in front of virtual `G:` drive |
| `MACBOX_METAL_STATS=1\|2\|3` | Hardware Metal profiler (`1`: counters, `2`: GPU pass timings, `3`: per-pipeline compute timing). Profiling adds overhead, particularly at level `3`, and can affect benchmarks. At any level, a `metal frame times` line every 5 s lists each frame's present-to-present time in ms; the `metal frame summary` line always carries their p50/p95/p99, maximum and count over 100 ms |
| `MACBOX_METAL_SAMPLE_ONCE=1` | With Metal stats level 2 or 3, stop bridge profiling after logging the first hardware timing window with at least 15 frames and at least 35 ms of command-buffer time per frame. Unset or `0` keeps profiling continuous. This does not change rendering or other diagnostics. |
| `MACBOX_METAL_ERROR_INFO=1\|2` | GPU error diagnostics (`1`: encoder status and labels; `2`: also splits compute encoders to identify the failing pipeline). Level `2` can significantly reduce performance; disable it when benchmarking and use it only to investigate GPU errors. |
| `MACBOX_METAL_FRAME_TRACE=1` | Log per-present CPU work, pending pipeline requests, and cumulative Metal archive counters |
| `MACBOX_METAL_AMORTIZE_VIEW_PRUNE=1` | Sweep a large placed-texture descriptor cache shard again only after it grows. Frame summaries with Metal stats report the sweep count and combined CPU milliseconds spent sweeping per rendered frame. Off by default; `tools/macos/run.sh` turns it on. |
| `MACBOX_METAL_CLEAN_VERIFY=1\|alternate` | Check previously zero texture pages against zero bytes before computing their hash, and skip upload planning after unchanged rechecks of fully initialized views. `alternate` repeats 30-second off/on/on/off blocks from the first presentation. A summary with `fast_verify_frames` between zero and `verify_frames` spans a transition. `tools/macos/run.sh` sets `1`. |
| `MACBOX_METAL_FPS_OVERLAY=0` | Start with the Metal present FPS HUD overlay off (the key left of 1, `` ` `` / `§`, or `fn+F7` toggles it in game). While frame generation shows interpolated frames, the first row reads `60 FPS FG (30 real) | 33.3 ms`: frames shown, then the title's own frames per second and its frame time; otherwise `30 FPS | 33.3 ms`. The second row reads `CPU % | GPU % | RAM | SYS %` (sampled off the present thread every 500 ms): `GPU %` reads IOKit `IOAccelerator` `Device Utilization %`, `RAM` is this Wine process's `phys_footprint`, and `SYS %` is host non-reclaimable Memory Used (`(internal - purgeable) + wired + compressed` from `HOST_VM_INFO64` using hardware `host_page_size()`) divided by `vm.global_user_wire_limit` (amber `>= 85%`, red `>= 95%`) |
| `MACBOX_METAL_RESIDENCY_DETACH=0\|1` | Attach residency sets to the queue (`0`) or request detached residency (`1`). Normally defaults to `1`; with `MTL_SHADER_VALIDATION=1` it defaults to `0` so validation can see indirect resources. An explicit setting wins; per-command-buffer residency remains separate. |
| `MACBOX_METAL_CACHE=<dir>` | Override sharded `MTLBinaryArchive` cache directory. Each save writes the pipelines made since the last one as a new shard; shards are never rewritten. The log line `pipeline archive: N shards loaded` at start and `archive_hits`/`archive_misses` in each frame summary show whether the cache is used |
| `MACBOX_METAL_ARCHIVE_WRITE=0\\|1` | Read existing pipeline archives without writing new ones (`0`), or allow writes (`1`). `tools/macos/run.sh` defaults to `0` with Wine from an installed CrossOver app bundle. Metal IR caching stays enabled. |
| `MACBOX_METAL_BUFFER_CACHE=0\|1` | 4,096-slot per-thread cache for inline constant and non-typed placed buffer descriptors. Only full single-wrap mappings are reused, within the same frame and unmap epoch. `tools/macos/run.sh` sets `1`. |
| `MACBOX_METAL_MTL4_COMPILER=0\|1` | Use Metal 4 `MTL4Compiler` + `MTL4PipelineDataSetSerializer` / `MTL4Archive` for pipeline compilation and sharded disk caching on macOS 26+ (default `1` on Metal 4 devices, `0` forces Metal 3 `MTLBinaryArchive`). |
| `MACBOX_METAL_MTL4_FLUSH_BATCH=<n>` | Number of new Metal 4 pipelines per serializer slot before an asynchronous shard flush is scheduled (default `32`, range `1`–`4096`). |
| `MACBOX_METAL_REQ_TPG=0\|1` | Pass `requiredThreadsPerThreadgroup` on compute and mesh pipeline descriptors on macOS 26+ (default `1`). |
| `MACBOX_METAL_FWD_PROGRESS=0\|weak\|strong` | Compute pipeline `forwardProgressUsage` hint on macOS 27+ (`0`/unset leaves default, `weak`, `strong`). |
| `MACBOX_METAL_CONTENTION_RELIEF=0\|none\|weak\|strong` | Compute pipeline `contentionRelief` hint on macOS 27+ (`0`/unset leaves default, `none`, `weak`, `strong`). |
| `MACBOX_METAL4_CMD=0\|1` | Opt-in native Metal 4 command encoding (`MTL4CommandQueue`, reusable `MTL4CommandAllocator`/`MTL4CommandBuffer` ring, `MTL4ArgumentTable`, unified compute+blit `MTL4ComputeCommandEncoder`, `MTL4RenderCommandEncoder`, and inline `MTL4FXTemporalScaler`/`MTL4FXSpatialScaler`) on macOS 26+ (default `0`). |
| `MACBOX_MTL4_SYNC_MODE=fence\|queue\|both` | Cross-encoder synchronization mode when `MACBOX_METAL4_CMD=1` (`fence` default, `queue`, or `both`). |
| `MACBOX_METAL_NO_CACHE=1` | Disable the MacBox Metal disk cache |
| `MACBOX_METAL_SERIAL_COMPUTE=0\|direct\|pipeline\|1` | Compute encoder sync mode (default `0`: concurrent, only the title's barriers order dispatches; `direct`: also a barrier on direct compute pipeline switches; `pipeline`: a barrier on every compute pipeline switch; `1`: strict serial) |
| `MACBOX_METAL_CONSERVATIVE=3\|5\|1` | Conservative rasterization emulation: a draw whose pipeline asks for it is repeated at sub-pixel viewport offsets, this many samples per axis (default `3`, half-pixel steps; `5`, quarter-pixel; `1` off). Metal has no conservative rasterization; without it, tile-resolution light binning drops lights from whole screen tiles |
| `MACBOX_METAL_INDIRECT_COMPUTE_CUT=0\|1` | mac: `1` commits earlier Metal work before each indirect compute dispatch (without waiting on the CPU), so the dispatch never reads stale GPU-written arguments, which shows as geometry flickering. `tools/macos/run.sh` defaults to `1`; the bridge's default when unset is `0` (work stays batched). The extra command buffers can cost some performance |
| `MACBOX_METAL_PER_CB_RESIDENCY=0` | Attach `MTLResidencySet` to `MTLCommandQueue` instead of per command buffer via `useResidencySet:` (default per-CB) |
| `MACBOX_PHYSICAL_MAP_STATS=0\|1` | `1`: log a `physical section mapping` line per XMem physical-page section every 5 s while the title maps pages: MiB mapped now, peak and ever mapped, and how many 64 MiB and 256 MiB chunks hold a mapped page now and at peak (default `0`). |
| `MACBOX_METAL_RT_COMPRESS=1` | Omit speculative `MTLTextureUsageShaderWrite` on pure render targets so Apple7–9 GPUs retain lossless TBDR render-target compression |
| `MACBOX_METAL_FAST_IR=nobounds\|nan\|0\|1\|2\|3` | Metal Shader Converter instrumentation level (`tools/macos/run.sh` defaults to `nobounds`: drops per-load bounds checks while keeping NaN-to-zero and position invariance; `nan` (the bridge's default when unset, also `3`) keeps the bounds checks; `1` drops loop-yield / redundant bounds checks while keeping LOD clamps, position invariance, and coherent views) |
| `MACBOX_METAL_BOUNDS_SHADERS=<hash>[,<hash>...]\|*` | Compute shaders (the first 16 hex digits of the BLAKE3 hash of the title's shader container) that keep the converter's bounds checks at any `MACBOX_METAL_FAST_IR` level, for programs that read past a buffer's end and need D3D12's zeros there; `*` = every compute shader |
| `MACBOX_TRANSLATE_CLZERO=0\|1` | Toggle PE load-time translation of AMD `clzero` clear loops on hosts without `CLZERO` (auto-enabled on Rosetta / non-AMD hosts) |
| `MACBOX_REWRITE_TRAPS=0` | Keep emulating trapped AMD-only instructions instead of rewriting each site at its first trap (`monitorx`, `mwaitx`, `rdpru`, single `clwb`, `insertq`; default on) |
| `MACBOX_FAST_MATH=0\|1` | Toggle fast-math lowering in `gdk-shader` (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_FAST_FLUSH=0\|1` | Skip redundant 32-bit denormal flushes in `gdk-shader` (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_FAST_FP=0\|1` | Selective Apple-Silicon-safe fast-math in `gdk-shader`: emits non-strict `arcp`/`nsz`/`contract` flags, same-block `FMad` contraction, and BVH `ray.inv` reuse while protecting NaN/Inf/sign-sensitive bitcasts and comparisons (default `1` on native Metal; `0` restores strict IEEE rounding/contraction and invalidates shader cache key) |
| `MACBOX_MESH_EXACT=0\|1` | Emit exact dynamic mesh vertex/primitive output counts from a dominating block instead of static shader max counts (default `1` on native Metal; `0` falls back to static max counts for debugging mesh output mismatches and invalidates shader cache key) |
| `MACBOX_SHADER_CLEAN=0\|1` | Toggle IR cleanup passes in `gdk-shader` (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_SHADER_DUMP_DIR=<dir>` | Write each translated compute shader once as `<hash>.dxil` (and `<hash>.metal` when MSL was made) to a directory outside the repo, in the format `MACBOX_SHADER_OVERRIDE_DIR` reads back. Keep dumps local: they are derived from title code |
| `MACBOX_UAV_SIZE_LEVEL0=0\|1` | Query mip level 0 for writable image dimensions on Metal (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_AUDIO_FOLLOW_DEFAULT=0` | Pin CoreAudio render streams to the startup `AudioDeviceID` (`kAudioUnitSubType_HALOutput`) instead of following macOS default output changes (`kAudioUnitSubType_DefaultOutput`) |
| `MACBOX_EFFICIENCY_MODE=1` | Keep Windows process power throttling (`PROCESS_POWER_THROTTLING_EXECUTION_SPEED`) instead of opting out of it at startup |
| `MACBOX_PROCESS_PRIORITY=normal\|0` | Keep normal Windows process priority instead of raising it to `ABOVE_NORMAL_PRIORITY_CLASS` |
| `MACBOX_APU_ASYNC=0` | Decode `XApu` Opus commands on the calling thread instead of the default pool of 4 workers, sharded by stream (`MACBOX_APU_WORKERS=<n>` sets the worker count, at most 8) |
| `MACBOX_DSP_ASYNC=0` | Compute `XDsp` mono convolutions on the calling thread instead of the default dedicated DSP worker |
| `MACBOX_AUDIO_PRIORITY=0` | Don't raise audio threads to `THREAD_PRIORITY_HIGHEST` or promote them in macOS scheduling (QoS `USER_INTERACTIVE` for every audio thread, or `THREAD_PRECEDENCE_POLICY` where macOS refuses the QoS request, as it does for Wine threads; plus `THREAD_TIME_CONSTRAINT_POLICY` for the threads that drive `XApu`/`XDsp`) |
| `MACBOX_AUDIO_RT=0` | Keep the audio priority boost but skip `THREAD_TIME_CONSTRAINT_POLICY` (real-time scheduling) for the threads that drive `XApu`/`XDsp` |
| `MACBOX_MUTE=1` | Silence the title's audio output, for automated runs (`./macbox.sh --mute`). Every WASAPI render buffer the process hands back is played as silence (`AUDCLNT_BUFFERFLAGS_SILENT`); streams and their timing stay as without it. The session volume is not used, because Wine's Core Audio driver applies it to the output device's own volume. The log says `the title's audio output is silenced` when it is in place |
| `MACBOX_AUDIO_DIAG=1` | Log, every 2.5 s, the audio mixer rate (`XApuGetResultCount` calls per second), Opus and DSP timings, and whether audio threads were promoted |
| `MACBOX_WALK_PARTIAL=auto\|all\|<hashes>` | Opt-in partial wave64 walk opening for cross-lane reads when a full exact walk fails |
| `MACBOX_ATOMIC_LOCKS=0\|1` | 64-bit image atomics run under emulated locks (default `1` under Wine). `0` uses Metal's native `RG32` texture atomics on Apple9+ GPUs, which the converter builds only for `umax`/`umin`: programs with other 64-bit image atomics (signed min/max, add, and/or/xor, cmpswap) then never run, and what they draw (often distant geometry and foliage) flickers or goes missing |
| `MACBOX_TEXTURE_BACK=0\|1` | Copy GPU-written water height/displacement textures back to CPU memory so water physics works (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_TEXTURE_BACK_GRACE=<frames>` | Frames a texture the title mapped to read stays copied back after its last read map closes (default `120`); a later read map first catches it up |
| `MACBOX_MOUSE_PAD=0\|1` | Native AppKit mouse-to-gamepad look (`Click window` to capture & hide cursor, `LMB` = RT, `RMB` = LT, `Scroll` = LB/RB, `Esc` / `F8` releases; default `1`) |
| `MACBOX_MOUSE_SENS=<float>` | Mouse-to-right-stick sensitivity per delta unit (default `0.025`, range `0.001`–`1.0`) |
| `MACBOX_KEYS=<spec>` | Timed key presses (`<sec>:<Key>[:<hold_sec>],...`, e.g. `16:Enter:0.4`) |
| `MACBOX_KEYS_FILE=<path>` | Timed key presses read from a file in the `MACBOX_KEYS` format (commas or new lines). Each change to the file starts its timing again, so a script can drive a running title without focusing its window. |
| `MACBOX_LOG=<level>` | Log verbosity (`warn`, `info`, `debug`) |
| `MACBOX_DIAGNOSTICS=1` | Build `tools/macos/run.sh` with the `diagnostics` Cargo feature |

## Unattended Benchmarks

Script menu navigation and movement with `MACBOX_KEYS`. Each comma-separated entry uses
`seconds:key:hold`, measured in seconds from the first input poll. Omit `hold` for a
0.2 second press. Keys can be letters, digits, `Enter`, `Esc`, `Tab`, `Back`, or the arrow
names `Up`, `Down`, `Left` and `Right`. Scripted input works without window focus.

```sh
MACBOX_KEYS='25:Enter:0.6,40:Enter:0.6,55:W:2.0' \
  sh tools/macos/profile-harness.sh --stats 2 --duration 180 \
  --out /tmp/macbox-bench -- /path/to/title.exe
```

For a longer sequence, set `MACBOX_KEYS_FILE=/tmp/macbox-keys.txt` on the same command.
Put one entry per line or use commas. The file schedule is added to any inline schedule.
MacBox checks the file every 100 ms while polling input and restarts its schedule when it
detects a change. Replace the file to send another sequence during a run.

The harness enables info logging and writes combined output to `run.log`. Adjust the
input timing for the scene and reuse the saved starting state and sequence across runs.
Summarise a finished log with:

```sh
tools/macos/bench-summary.sh /tmp/macbox-bench/run.log
tools/macos/bench-summary.sh /tmp/macbox-bench/run.log --since 1800 --json
tools/macos/bench-summary.sh /tmp/macbox-bench/run.log --since 2026-01-01T00:01:30Z
```

`--since` starts at a 1-based line number or the first log timestamp at or after the
given UTC time. The first frame summary, FG pacing report and FG flow batch at or after
the cutoff are skipped because their samples can span warm-up. Use `--since 1` to
include the entire file. Shader cache misses count logged translation misses from the
cutoff. The GPU error count is cumulative, so the filtered summary subtracts the count
from the skipped frame summary.

Run length covers the reported frame windows. The tool estimates their durations from
frame count and mean frame time, falling back to timestamps and then the nominal
five-second period for older logs. FPS mean and median use the reported window rates.
The estimated 1% low is 1000 divided by the mean of the windows' p99 frame times in ms.
The estimated 0.1% low uses the same conversion after estimating each window's p99.9
90% of the way from p99 to its worst frame. These estimates depend on the distribution
within each window. Frame and GPU means average the window values. The frame maximum
uses the worst individual frame reported and the GPU maximum uses the highest window
average. The stall count sums the reported `over_100ms` counts.

FG pacing totals preserve the bridge's real, interpolated and paced-real buckets.
Glass mean and 1% low average the reported FG windows. FG flow GPU time is weighted by
the number of passes per batch, and its maximum is the highest pass time reported.

`MACBOX_RATE_PREFIXES` is unset by default. Each entry matches an embedded
shader debug-name prefix (case-sensitive), or a substring when prefixed with
`*`. The first matching entry wins. Periods must be at least 2; phases are
reduced modulo the period and default to a deterministic offset based on the
shader digest. Invalid entries are ignored. Matching direct and indirect
Metal compute dispatches run when the logical frame of the queue submission satisfies
`frame % period == phase`. If no frame waits have been observed, they run as
usual. Unmatched dispatches, graphics, builder work, untracked title-memory
writes, depth-twin work, and non-dispatch commands are not removed.

Use only with work whose outputs are known to remain valid across skipped
frames. Skipping initialization, per-frame outputs, or required producers
can cause incorrect rendering or GPU faults. This is not a general-purpose
performance preset.

## Controllers & Keyboard/Mouse

On the Metal backend, MacBox uses macOS Game Controller for native gamepad
input and Core Haptics for rumble, including DualShock 4 controllers that
expose haptic actuators. `MACBOX_PAD_RUMBLE=0` disables controller vibration.
A title profile (`MACBOX_TITLE_HOOKS`) with a `[pad_effects]` section also passes
the title's adaptive trigger and light bar effects on to a DualSense;
`MACBOX_PAD_EFFECTS=0` leaves them out.

Wine is built with SDL2 (`tools/macos/build-deps.sh`). Wireless Xbox controllers work out of the box. For DualShock 4 / DualSense controllers, if HID input conflicts with SDL2, disable hidraw in the Wine prefix registry (`HKLM\System\CurrentControlSet\Services\WineBus` → `DisableHidraw = 1`).

A Wine built without SDL2 (on macOS, only the IOHID bus) lists a DualSense as a plain HID gamepad, and XInput then has no pad. MacBox reads DualSense and DualSense Edge pads through HID itself in that case: an XInput slot with no pad takes the next such pad (cross A, circle B, square X, triangle Y, options Menu, create and the touchpad View; no rumble). `MACBOX_HID_PADS=0` turns this off.

When no physical controller is connected, keyboard + mouse drive a virtual Xbox gamepad:
- **Left stick:** `W` / `A` / `S` / `D`
- **Right stick (camera/aim):** Click inside the game window to capture & hide the cursor for native relative mouse-look (`Esc`, `F8`, or losing focus releases), or `I` / `J` / `K` / `L`
- **Triggers:** `Right Click` / `Z` (LT), `Left Click` / `C` (RT)
- **Shoulders:** `Scroll Up` / `Q` (LB), `Scroll Down` / `E` (RB)
- **Buttons:** `Space` / `Enter` (A), `Esc` / `Backspace` (B), `X` (X), `Y` (Y), `F` / `H` (LS / RS), `Tab` (Menu), `V` (View), Arrow keys (D-pad)

## Scripted Gameplay Benchmarks

Use `tools/macos/play-bench.sh` to replay input and benchmark a title on the native
Metal backend. Pass an explicit executable path and any `macbox.sh run` options
after `--`.

```sh
tools/macos/play-bench.sh --out /tmp/macbox-play-example \
  --scenario tools/macos/scenarios/roam-forward.txt --loop \
  --menu-presses 5 --menu-gap 4 --warmup 10 --duration 30 \
  -- --mute /path/to/title.exe
```

The runner starts `macbox.sh run` with info logging by default and waits up to
180 seconds for the first `metal frame summary`. Set `--ready-line` to a literal
substring of the desired startup log line, and use `--ready-timeout` to allow for
a slow build or cold start. After readiness, the runner presses `--menu-key`
(`Enter` by default) five times at four-second intervals. Adjust
`--menu-presses` and `--menu-gap` for the starting menu, or use
`--menu-presses 0` to skip the phase.

The scenario starts after the menu phase and continues through warm-up and
measurement. Scenario entries use `seconds:key[:hold]`, one per line or
comma-separated. The sample `menu-confirm.txt` sends two confirmation presses.
`roam-forward.txt` uses the left stick to move and the right stick to turn.
`camera-pan.txt` alternates horizontal and vertical right-stick pans with idle
intervals, keeping the left stick centered for frame interpolation checks.
`--loop` repeats the sequence after the last key is released. For exploratory
runs, `--seed N` adds repeatable left- and right-stick holds after the scripted
pass, or between passes when looping. Retries replay the same schedule. Use
the same saved starting state when comparing runs.

For unattended roaming or driving, add `--stuck-recover` to sample the largest visible window
owned by the current launch whose owner name matches `--window-owner` (case-insensitive substring,
default `wine`). During warm-up and measurement, the runner captures the window
every `--stuck-interval` seconds (default 4) and compares the mean absolute
luma difference between consecutive captures downscaled to 64×36. Two
consecutive differences below `--stuck-threshold` (default 2.0 on a 0–255 scale)
pause the scenario for a 1.5-second `S` hold and a one-second turn, alternating
`A` and `D` on successive recoveries. The scenario then resumes where it paused.

On macOS, grant the terminal app Screen Recording permission in System Settings
under Privacy & Security. If capture is unavailable, the runner warns and
continues. Each attempt writes the difference series to `attempt-N.stuck.csv`.
The successful run's summary includes the recovery count and mean difference.
The output directory's `tmp/` holds at most the two most recent captures.
Keep the output directory outside the source tree when enabling recovery.

An early launcher exit, an unhandled exception in the log, or 20 seconds
without a `metal frame summary` after readiness fails the attempt.
`--freeze-timeout` changes the frame watchdog, and `--retries` sets the number
of additional attempts (one by default). The runner returns a nonzero status
if all attempts fail. Use a duration long enough for at least two frame
summaries, which normally arrive about every five seconds.

Each attempt keeps its full combined output in `attempt-N.log` and, once
measurement starts, saves the measurement window in `attempt-N.measure.log`.
On success, the runner prints statistics when `bench-summary.sh` is available.
It skips the first batch of each metric because it can include warm-up frames.
Without the summary tool, it prints the measurement log path.
`--out` takes a new directory. If omitted, the runner prints the temporary
directory where it saved the logs.

## Running Tests Under Wine

```bash
# Host-native unit tests and static asset/compliance policy
cargo test --workspace
cargo xtask policy

# Synthetic Metal GPU backend tests under Wine
tools/macos/test-metal.sh
```

The Metal test runner requires the local bridge, Wine, a shader compiler and Apple's Metal Shader Converter. It checks the full test count and reports missing hardware cases as failures. Set `WINE` for a custom Wine build; its `lib/wine/x86_64-unix/wine` loader must have a valid code signature (an ad hoc one, `codesign -f -s -`, is enough), or the runner stops. For a separately installed toolkit, set `DXC_LIB` and `MACBOX_MSC_LIB` to its compiler and converter libraries.

To check Wine's NT object-directory enumeration under Rosetta, run the synthetic probe:

```bash
tools/macos/tests/query-directory.sh
```

The probe checks continuation, end-of-directory, and restart when the Windows x64 caller leaves a nonzero padding byte next to the restart flag.
