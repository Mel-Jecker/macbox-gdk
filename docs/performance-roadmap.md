# Performance & Stability Roadmap

This document tracks the current Metal / Apple Silicon performance bottlenecks, open PRs and issues, and the phased optimization plan for MacBox GDK. It is written so contributors can pick up any phase independently, avoid known regressions, and verify changes against a reproducible benchmark baseline.

> **Contributor rule:** All code, tests, comments, and docs must remain strictly title-agnostic and comply with [asset-policy.md](asset-policy.md) and [CONTRIBUTING.md](../CONTRIBUTING.md). Never add commercial title names, hardcoded shader hashes, captures, or media links.

---

## 1. Current Baseline & Where Frame Time Goes

Measured on an Apple M4 Pro (24 GiB unified memory, `balanced` preset, warm shader cache, `--stats 2`) on the current `main` baseline (`b0e7b4e`):

| Metric | Prior `main` (`ad5a9a3`) | Current (`b0e7b4e`) | Delta |
|---|---:|---:|---:|
| **GPU Command Buffer Wall (avg)** | `52.75 ms` | **`43.46 ms`** *(heavy: `50.5 ms`, light: `41.4 ms`)* | **`-9.29 ms`** |
| **Compute (`title + mix`)** | `35.99 ms` | **`29.44 ms`** | **`-6.55 ms`** |
| **Render (`color` / `depth`)** | `13.09 ms` / `2.78 ms` | **`10.91 ms`** / `2.88 ms` | **`-2.18 ms`** color |
| **Compute Barriers / frame** | `609` | **`469`** | **`-140`** |
| **CPU Encode / GPU Gap** | `8.92 ms` / `0.93 ms` | `8.82 ms` / `0.9–5.9 ms` | GPU-bound (`~98%`) |
| **Native Present FPS** | `17.75` (`min 16.9`) | **`19.58`** *(up to `20.0` locked)* | **`+10.3%`** |
| **HUD FPS (with MetalFX FG)** | `35.6` (`min 29.9`) | **`36.2`** *(up to `40.0` locked)* | Stable `0–2` dips `<10` |
| **Metal Residency (`res` / `dev`)** | `11.99` / `13.94 GiB` | `11.93` / `13.94 GiB` | Flat |

### Key Bottlenecks Today
1. **Primary ceiling — GPU Compute (`29.4 ms`, ~67% of GPU wall):**
   - `~25.5 ms` sits inside `multi` compute encoders (`~2,000` dispatches/frame, `~469` compute barriers/frame).
   - Because steady-state gameplay is ~98% GPU-bound (`gpu_gap ~ 0.9 ms`), **cutting GPU compute time is the only way to push native FPS from `~20` toward `25–30` (`50–60` FG FPS).**
2. **Secondary ceiling — GPU Render (`10.9 ms` color + `2.9 ms` depth, ~31% of GPU wall):**
   - Default RT lossless compression (`MACBOX_METAL_RT_COMPRESS=1`) and omitting unnecessary `MTLTextureUsagePixelFormatView` (`MACBOX_METAL_RT_NO_PFV=1`) already cut `2.2 ms`.
3. **Dynamic / streaming hitches (camera rotation & fast movement — Issues `#76`, `#75`):**
   - In steady idle scenes CPU overhead is hidden behind the GPU, but during rapid streaming bursts synchronous texture detiling (`upload_ms`), `GUARDS` write-lock contention (`crates/gdk-gpu/src/watch.rs`), and `mprotect` (`protection_ms`) still produce `100–365 ms` frame spikes.
4. **Stability gate — Intermittent `kIOGPUCommandBufferCallbackErrorPageFault` (Issue `#94`):**
   - Still observed intermittently on macOS 27.2.1; a second fault in quick succession causes macOS to revoke GPU submissions for the process. Any new optimization must maintain `gpu_errors == 0`.

### What the GPU waits on (hardware counters)

Measured on an Apple M4 Pro (20-core GPU, 48 GiB), `balanced` preset, Series S profile, 1280x720 rendered and upscaled to 1080p, about 45-51 ms of GPU time a frame. Instruments, Metal System Trace with the GPU counter set "Performance Limiters", 4.5 s in a static indoor scene, averaged over busy samples:

| Counter | Compute phases | Fragment phases |
|---|---:|---:|
| Last Level Cache Limiter | `87%` | `79%` |
| MMU Limiter | `50%` | `40%` |
| ALU Utilization | `21%` | `15%` |
| F32 Limiter | `14%` | `11%` |
| Integer and Conditional Limiter | `36%` | `22%` |
| Compute Shader Launch Limiter | `41%` | — |
| Total Occupancy (scheduler target) | `30%` (`60%`) | `27%` (`76%`) |
| Register L1 read / write | `134` / `145` GB/s | `45` / `51` GB/s |
| Stack L1 read / write | `57` / `34` GB/s | `71` / `65` GB/s |
| Buffer L1 read | `33` GB/s | `21` GB/s |
| DRAM bandwidth (`GPU Bandwidth`) | `75` GB/s | `65` GB/s |

- **The GPU waits on the memory hierarchy, not on arithmetic.** The ALUs run at about a fifth of their capacity, while traffic between the cores' L1 and the last level cache (about 250-300 GB/s) is the limit. DRAM bandwidth is far from its limit.
- **Most of that traffic is registers and stack, not the title's data.** About 40% of L1 traffic is register spill and fill (registers live in L1 on Apple GPUs) and stack (per-thread local memory: spilled values and locally indexed arrays). Buffer reads are about 30 GB/s, texture reads limit at only 2-4%.
- **Occupancy is low** (`27-30%` against a scheduler target of `60-76%`), which fits high register use.
- **Integer work and compute launches are high:** integer and conditional instructions limit at `36%` in compute (address and descriptor arithmetic, lane masks), and launches limit at `41%`. Most compute time sits in pipelines with 32-thread groups.
- So the next GPU wins are in the translated shaders' register pressure and stack use (Phase 2B), not in barriers or encoder splits. Neither the indirect-dispatch encoder split (`107` splits a frame, replaced by an in-encoder barrier) nor turning #80's typed barrier domains off changed GPU time measurably in in-session A/B runs.
- The wave64 cross-half exchange through threadgroup memory (`MACBOX_HALVES_EXCHANGE`) costs about `3 ms` of compute a frame, but turning it off breaks lighting and shadows. The pipelines with threadgroup memory keep their time without it: that memory is the title's own.

### Register use of the most expensive compute shaders

Measured on the same title and scene, with `--stats 3`. Compute time spreads over about 600 pipelines. The most expensive single pipeline takes about `1.8 ms` a frame, and the 20 most expensive together about `15 ms` of `42 ms` compute. Their translated code, compiled for the M1 generation (the method is in section 5), shows:

| Measure | Result |
|---|---|
| Pipelines at the register limit (`r123`) | 9 of 20, 8 of them with spill instructions |
| Spill instructions, largest shaders | `1,300-1,900` each, 5 shaders |
| Compare-and-select instructions | `25-45%` of all instructions |
| Float multiply and add | `2-27%` of all instructions |

- **Four of the five heaviest spillers are one large shader in four variants** (about 17k console instructions, 450 branches, 140 texture samples). On the console it already uses all 128 VGPRs, so it spills on Apple GPUs however it is translated.
- **Where the selects come from**, in the DXIL of the 20 shaders after optimization (68k selects): the zero test of `v_mul_legacy_f32` `27%`, writes under a guard (EXEC narrowed inside a block) `20%`, lane masks rebuilt as booleans `14%`, `v_cndmask_b32` itself `7.5%`, exact min/max and denormal flush about `7%`.
- **Experiments that did not pay off:**
  - A plain multiply for `v_mul_legacy_f32` is not exact where `0 × Inf` or `0 × NaN` occurs. It made two shaders 13 times slower (NaN loop conditions run to the loop limit) and shadows flicker. All other pipelines kept their time: the exact form costs almost nothing.
  - Simplifying `v_cndmask_b32` masks with the block's reach condition: `-0.9%` instructions, spills unchanged.
  - Guarded writes without any merge (an upper bound, with wrong results): spills `-16%` over the 20 shaders, almost all of it in one shader of about `0.7 ms` a frame. Merging once per register at the end of a guarded run instead of once per write would cut the merges from about 15.9k to 9.4k, a gain of tenths of a millisecond.
- So these shaders hold no large translation overhead. The register pressure that the counters show is mostly the title's own.

---

## 2. Phased Optimization Plan

### Phase 1 — Low-Hanging GPU & Descriptor Wins (Quick Isolation Tests)
- **1A. Measure `MACBOX_FAST_IR=nobounds_force` on Apple 9 (M4 family):**
  - Issue `#78` added an automatic `nobounds -> nan` fallback for `gpu_family < 1010` in `tools/macos/metal-bridge.sh` to prevent GPU hangs on Apple 7/8/9.
  - Benchmark `nobounds_force` vs `nan` on Apple 9 to quantify the exact `ms` cost of bounds checks in AIR. If safe on Apple 9 (or a specific macOS version), narrow the auto-fallback to Apple 7/8 (`gpu_family < 1009`) only; otherwise keep `nan` as the safe default.
- **1B. Evaluate PR `#81` (GPU `ShadowTyped` SRV refresh) standalone:**
  - Offloads `ShadowTyped` descriptor-range refreshes from CPU (`sync/ranges` currently `~8–10 ms`) onto GPU with UAV gating.
  - Must be tested **standalone** (without PR `#80`'s barrier regression) to verify zero `PageFault`s, zero visual corruption, and net CPU/GPU impact.

### Phase 2 — Attacking the `25.5 ms` GPU Compute Wall (Main FPS Push)
- **2A. Run `--stats 3` per-pipeline GPU profiling:**
  - Use `tools/macos/profile-harness.sh --stats 3` to break open the `multi` compute bucket and rank the top 10 individual compute pipelines by GPU `ms/frame`, dispatch count, threadgroup size, and binary size.
  - At `MACBOX_METAL_STATS>=2`, `gdk-gpu` logs `profile_id=<id> shader=<hash>` for every compute pipeline it builds through the bridge; the harness joins these to `gpu_hot/frame`, so the report's hot-pipeline table names the translated shader behind each id. Keep those hashes in local reports only (never in code, docs, or PRs).
- **2B. Title-agnostic `gdk-shader` IR & lowering passes (`crates/gdk-shader/src/emit/`):**
  - Target the dominant patterns revealed by `--stats 3`:
    - **VGPR & spill reduction:** Tighter live-range / register pressure in `bitcode/opt.rs` and `lower.rs` (avoiding 2× register inflation in paired-wave / wave64 lowering).
    - **Uniform / loop-invariant hoisting:** Expand safe LICM in `emit/bitcode/opt.rs` (preserving the `#73` guard that blocks speculative hoisting of descriptor/resource loads out of conditional loop blocks).
    - **Hardware-friendly control flow & lockstep skips:** Build on `MACBOX_HALVES_GROUP_SKIP` (`emit/walk.rs`, `emit/lockstep.rs`) to skip dead wave/group bodies without extra threadgroup barriers where wave-uniform masks suffice.
    - **BVH / traversal micro-optimizations:** Build on `emit/lower/bvh.rs` (`ty < 6` header load guard) to trim redundant memory fetches in software/hybrid traversal shaders.
- **2C. Compute barrier reduction (`crates/gdk-gpu/src/list/metal.rs`, `tools/macos/metal-bridge-submit.sh`):**
  - Currently `~469` compute barriers/frame (`~360` resource-narrowed, `~84` scope-narrowed).
  - Investigate eliminating redundant barriers where consecutive dispatches only read immutable buffers/textures or write disjoint tracked GPU ranges, **while strictly preserving resource-handle narrowing (`bar_res`)** (see Lessons Learned below).

### Phase 3 — Eliminating Streaming & Camera-Rotation Hitches (Issues `#76`, `#75`)
- **3A. Fix and re-benchmark PR `#86` (Batched zero-copy & paged GPU compute detiling):**
  - PR `#86` already cut CPU `detile` to `0.46 ms`, but failed with `kIOGPUCommandBufferCallbackErrorPageFault` because `acquire_detile_pool` allocated `detile_ring_buf` and `detile_jobs_buf` via `[device newBufferWithLength:options:]` without registering them in the `MTLResidencySet`.
  - **Fix required:** Call `make_resident(...)` on pool buffers on creation (and `unmake_resident(...)` when evicted/replaced), ensure all indirectly-addressed `src` and page-table (`pt`) buffers referenced by `gpuAddress` inside `detile_jobs_buf` are guaranteed resident for the command buffer's lifetime, and re-verify `0` `PageFault`s under sustained streaming.
- **3B. Reduce `GUARDS` lock contention & `protection_ms` (`crates/gdk-gpu/src/watch.rs`):**
  - Profile `title_memory_remapped` vs concurrent write-fault lock waits (`top=[...W, ...R]`).
  - Note: Increasing sequential write-fault read-ahead beyond 4 pages already regressed (`+14%` guard waits, `+11%` `mprotect_ms`) and is ruled out. Focus instead on finer-grained stripe locking, batching adjacent `mprotect` ranges, and avoiding redundant re-guards on hot streaming pages.

### Phase 4 — GPU Stability & Visual Correctness (Issues `#94`, `#61`, `#77`)
- **4A. Root-cause intermittent `PageFault` (Issue `#94`):**
  - Run extended stress sessions with `MACBOX_METAL_ERROR_INFO=2` (encoder labels + execution status from PR `#96`) to capture the exact faulting encoder/resource.
  - Audit wrap eviction / `MACBOX_METAL_RESIDENCY_DETACH` / late-entry lifetime races where an in-flight command buffer can reference a recently unmapped or detached allocation.
- **4B. Generic GPU-side cross-CB ordering (`MTLSharedEvent`) for flicker/mosaic artifacts (Issue `#61`):**
  - Replace any CPU-side command-buffer drain waits with a GPU-side `MTLSharedEvent` signal at the end of CB *N* and wait at the start of CB *N+1* when cross-CB ordering is required — preserving frame time without stalling the CPU.
- **4C. Intermittent texture corruption (Issue `#77`):**
  - Audit stand-in buffer swaps and async texture upload completion ordering in `crates/gdk-gpu/src/metal/texture.rs`.

---

## 3. Open PR & Issue Triage Map

### Open PRs
| PR | Phase | Status & Notes |
|---|---|---|
| **`#81`** GPU `ShadowTyped` SRV refresh | Phase 1B | Test standalone against `b0e7b4e` (no `#80`). |
| **`#86`** Paged GPU compute detiling | Phase 3A | Held pending `make_resident` fix in `acquire_detile_pool` + indirect buffer residency. |
| **`#80`** Scoped typed-buffer UAV barriers | Phase 2C | Held — `exact = !emit_typed` dropped `bar_res` `408 → 144` and regressed compute `+2.2 ms`. Needs a design that keeps resource-handle narrowing when no typed view aliases the buffer. |
| **`#85`** HW RT TLAS skip & BLAS compaction | Deferred | Only impacts `MACBOX_METAL_RT=1`; revisit when benchmarking HW RT. |
| **`#82`** Offline pipeline prebuild & archive pool | Deferred | Startup/warmup QoL; rebase onto split `metal-bridge-submit.sh`. |
| **`#88`** Dual-backend frame snapshots | Deferred | Diagnostic tool for visual diffs (`#61`/`#77`). |
| **`#89`** Native ARM64 Wine 12 + FEX + ARM64EC | Deferred | Major CPU toolchain milestone (`+5k` lines); evaluate separately after GPU FPS work. |

### Open Issues
| Issue | Phase | Summary |
|---|---|---|
| **`#76`**, **`#75`** | Phase 3 | Camera-rotation & warm-cache host hitches (`upload_ms`, `GUARDS`, `protection_ms`). |
| **`#94`** | Phase 4A | Intermittent `kIOGPUCommandBufferCallbackErrorPageFault` & GPU revocation on repeat fault. |
| **`#61`** | Phase 4B | Shadow mosaic & far-object flicker. |
| **`#77`** | Phase 4C | Intermittent green/colourised textures. |
| **`#74`** | Deferred | MetalFX temporal page-fault on specific macOS builds (bilinear clean). |
| **`#62`** | Deferred | 3 `test-metal.sh` failures specific to GPTK 4.0 beta 3 (136/136 pass on CrossOver D3DMetal). |

---

## 4. Lessons Learned (Do Not Repeat)

1. **Never bundle multiple unbenchmarked GPU PRs at once:** Bundling `#90 + #80 + #72 + #86` masked a `-9 ms` win inside `#90 + #72b/c` behind a `+2.2 ms` barrier regression (`#80`), a render-pass merge regression (`#72a`), and 14 `PageFault`s (`#86`). Isolate and benchmark one change at a time.
2. **Preserve `bar_res` (resource-narrowed compute barriers):** Falling back from `memoryBarrierWithResources` to full-scope `memoryBarrierWithScope` + deferred texture invalidations costs `+2+ ms` on Apple Silicon.
3. **Preserve `rmerge` (render-pass merging):** Restricting `K_END_PASS` lookahead dropped `rmerge` from `1.2–5.0` to `0.0` and increased render barriers `8×`.
4. **Every GPU-accessed `MTLBuffer` must be resident:** Any pooled or indirectly-addressed (`gpuAddress`) buffer under `MTLResidencySet` without `make_resident` will trigger `kIOGPUCommandBufferCallbackErrorPageFault`.
5. **Keep `tools/macos/metal-bridge.sh` and `tools/macos/metal-bridge-submit.sh` under 512 KiB each:** Required by `xtask/src/policy.rs`. Always build the bridge with `tools/macos/gnullvm-cc.sh`, never raw `x86_64-w64-mingw32-gcc`.

---

## 5. Contributor Verification & Benchmark Workflow

Before opening or merging any performance PR:

```sh
# 1. Asset policy, workspace tests, and strict clippy
cargo xtask policy
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# 2. Rebuild Metal bridge and run the full live hardware Metal test suite
sh tools/macos/metal-bridge.sh target/metal tools/macos/gnullvm-cc.sh
sh tools/macos/test-metal.sh

# 3. Pre-build release gdk-run.exe before timing any profile run
cargo build --release -p gdk-run --target x86_64-pc-windows-gnullvm

# 4. Run a warm-cache autonomous benchmark (pass your external MACBOX_DATA_DIR)
MACBOX_DATA_DIR=/path/outside/repo/data \
MACBOX_KEYS="25:Enter:0.6,40:Enter:0.6,55:Enter:0.6,70:Enter:0.6,90:Enter:0.6" \
  sh tools/macos/profile-harness.sh --stats 2 --duration 180 --out /tmp/macbox-bench
```

To compare builds on fixed, repeatable scenes, keep each scene outside the repository as `<scene>/data.clean` (a save, copied over the data dir before every run) plus an optional `<scene>/keys` (a `MACBOX_KEYS` spec that walks the title from its menus into the world), then:

```sh
# 5. Windowed, stats 2, two runs per scene; one Markdown table per build
sh tools/macos/bench-scenes.sh --scenes /path/outside/repo/scenes --data-dir /path/outside/repo/data \
  --label base --out /tmp/macbox-bench -- --preset high /path/to/title.exe
```

Run each build the same way and compare the tables. Average FPS hides camera cuts and streaming, so also look at `worst ms` and `stalls >100ms`. Runs of one scene can disagree (one runs with a much slower GPU wall for the same draws+mesh), so compare only runs that agree with their repeats.

Separate runs can disagree by a few fps because the GPU clock drops when the thermal pressure level reaches "heavy". Compare at equal `HEAT`, and alternate the builds or variants run by run.

To see what limits the GPU, record a few seconds with Instruments ("Metal System Trace", recording target "All Processes", GPU counter set "Performance Limiters"), save the trace, and read its counters without the GUI:

```sh
xcrun xctrace export --input run.trace --toc
xcrun xctrace export --input run.trace \
  --xpath '/trace-toc/run[@number="1"]/data/table[@schema="gpu-counter-value"]' > counters.xml
```

To see the register use and spills of translated compute shaders without running the title:

1. Translate the shader containers and keep the DXIL: `MACBOX_EMIT_DUMP=<dir> sh tools/macos/run.sh translate --list <containers>`.
2. Convert each DXIL file to a metallib with `libmetalirconverter.dylib` from the D3DMetal framework. The library is x86_64 only, so build the converting tool with `-arch x86_64`.
3. Compile the metallib for the M1 generation: `xcrun metal-tt -arch applegpu_g13g -o shader.bin pipeline.mtlp-json shader.metallib`, where the `.mtlp-json` file names the compute function.
4. Disassemble `shader.bin` with the open-source `applegpu` disassembler (`compiler_explorer.py`), and count the highest register, the spill instructions and the instruction mix.

The disassembler knows only the M1 instruction set, so the counts are relative. Compare two translations of the same shaders with them, not absolute numbers. Metal's `maxTotalThreadsPerThreadgroup` is no register measure here: the converter fixes it to the shader's group size.

The counter names are in the `gpu-counter-info` table. Do not profile a captured `.gputrace` of a full frame in Xcode on a machine near its memory limit: the replay can hang the GPU.

**Acceptance criteria for merging a performance change:**
- All unit, clippy, policy, and live `test-metal.sh` checks pass (`0` failures, `0` skips).
- Warm-cache (`cached=false == 0`) autonomous benchmark shows measurable improvement in `CB wall`, `p95`/`p99` frame time, or `res`/`dev` memory **with `gpu_errors == 0`**.
