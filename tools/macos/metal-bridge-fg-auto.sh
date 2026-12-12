#!/bin/sh
# Prints the part of the Metal bridge (tools/macos/metal-bridge.sh) that
# serves MACBOX_FG_AUTO=1: UI handling and motion-unit calibration for frame
# interpolation from a render pass's own velocity target. metal-bridge.sh
# prints it inline where the frame-interpolation state is
# declared; it is kept apart because metal-bridge.sh is at the repository's
# file size limit. Objective-C, in a shell script for the same reason as
# metal-bridge.sh: the asset policy allows shell scripts but not C files.
cat <<'OBJC'
// `MACBOX_FG_AUTO=1` (`K_FG_SNAPSHOT`, `K_FG_PREUI`): what the snapshots of
// a render pass's own velocity target need beyond the upscaler path's.
//
// UI (`MACBOX_FG_AUTO_UI=mask|off|zero-motion`, default mask): a title that
// draws its UI into the presented image would have it warped by the
// interpolator. `mask` interpolates the pre-UI images and shows the real
// frame's final pixel (the newest real frame, unwarped) wherever the UI mask
// is set. `K_FG_PREUI` gives two pre-UI copies of the presented texture
// around its first render pass since it was last presented: as it was before
// that pass ("before", default: the scene, when compute or a copy made it and
// the first render pass already draws UI) and as that pass left it ("after":
// the scene, when a render pass upscales or resolves it);
// `MACBOX_FG_AUTO_UI_PRE=before|after|auto` picks one (only that copy is
// taken). `auto` takes both and falls back from "before" to "after" only when
// "before" differs from the final image over more than 60% of it while
// "after" differs over less than half that, for more than 2 s, and back when
// "before" stays below 30% for 2 s (`fg_pre_update`); every switch resets the
// interpolation history.
//
// The mask (`fg_ui_prepare`), on 4x4-pixel blocks: a block is UI where any
// channel of any of its pixels differs between the final and the pre-UI image
// by more than `MACBOX_FG_AUTO_UI_EPS` (default 0.008, two 8-bit steps); it is
// dilated by `MACBOX_FG_AUTO_UI_DILATE` pixels (default 6, rounded to blocks)
// and held for `MACBOX_FG_AUTO_UI_HOLD` real frames after it was last seen
// (default 8), so text edges, translucent boxes and fading UI are not warped.
// Black rows at the top and bottom and black columns at the sides of the
// final image (letterbox and pillarbox bars, `MACBOX_FG_AUTO_UI_BARS=0` turns
// this off) are masked too. The interpolator gets zero motion under the mask
// (`MACBOX_FG_AUTO_UI_ZM=0` turns this off), and the mask's edge is blended
// over a few pixels. `zero-motion` interpolates the final images with zero
// motion wherever the previous and the current final pixel are the same.
// `off` interpolates the final images as they are.
//
// Motion units (`SNAP_CALIBRATE`, when `MACBOX_FG_AUTO_MV` is unset): while
// calibrating no frame is interpolated; each present compares, on a coarse
// grid, the current image against the previous one warped by the motion read
// as pixels, UV or NDC, each either sign, and not warped at all. Frames where
// the camera moves count; after `FG_CAL_FRAMES` of them the hypothesis with the
// least error is applied, unless it is not `FG_CAL_GAIN` better than zero
// motion: then the target is rejected (frame generation stays off for it) and
// calibrated again after `FG_CAL_RETRY` snapshots, `FG_CAL_TRIES` times in all.
static int fg_ui_mode(void)
{
    static int m = -1;
    if (m < 0) {
        const char *e = getenv("MACBOX_FG_AUTO_UI");
        m = 0;
        if (e && (!strcasecmp(e, "off") || !strcmp(e, "0") || !strcasecmp(e, "none"))) m = 1;
        else if (e && (!strcasecmp(e, "zero-motion") || !strcasecmp(e, "zero") || !strcasecmp(e, "zm"))) m = 2;
    }
    return m;
}
static const char *const fg_ui_mode_names[3] = { "mask", "off", "zero-motion" };

static float fg_ui_eps(void)
{
    static float v = -1.0f;
    if (v < 0.0f) {
        const char *e = getenv("MACBOX_FG_AUTO_UI_EPS");
        float x = e ? strtof(e, NULL) : 0.008f;
        v = (isfinite(x) && x >= 0.0f && x <= 1.0f) ? x : 0.008f;
    }
    return v;
}

// An integer `MACBOX_FG_AUTO_UI_*` switch in [lo, hi], else `def`.
static int fg_ui_env_int(const char *name, int def, int lo, int hi)
{
    const char *e = getenv(name);
    if (!e || !*e) return def;
    char *end = NULL;
    long x = strtol(e, &end, 10);
    return (end && end != e && x >= lo && x <= hi) ? (int)x : def;
}

// Mask dilation in 4x4 blocks (`MACBOX_FG_AUTO_UI_DILATE`, pixels).
static int fg_ui_radius(void)
{
    static int r = -1;
    if (r < 0) r = (fg_ui_env_int("MACBOX_FG_AUTO_UI_DILATE", 6, 0, 32) + 2) / 4;
    return r;
}

// Real frames a block stays UI after it was last seen (`MACBOX_FG_AUTO_UI_HOLD`).
static int fg_ui_hold(void)
{
    static int h = -1;
    if (h < 0) h = fg_ui_env_int("MACBOX_FG_AUTO_UI_HOLD", 8, 0, 120);
    return h;
}

// Zero motion under the mask (`MACBOX_FG_AUTO_UI_ZM`, default 1).
static int fg_ui_zm(void)
{
    static int z = -1;
    if (z < 0) z = fg_ui_env_int("MACBOX_FG_AUTO_UI_ZM", 1, 0, 1);
    return z;
}

// Mask black bars (`MACBOX_FG_AUTO_UI_BARS`, default 1).
static int fg_ui_bars_on(void)
{
    static int b = -1;
    if (b < 0) b = fg_ui_env_int("MACBOX_FG_AUTO_UI_BARS", 1, 0, 1);
    return b;
}

// The current snapshot came from `K_FG_SNAPSHOT`, and is a calibration one.
static int fg_snap_auto;
static _Atomic int fg_snap_cal;
// The frame's pre-UI copies (`K_FG_PREUI`), under `submit_lock`: [0] after
// the presented texture's first render pass, [1] before it; the texture they
// were copied from (0: pair with any presented texture).
static id<MTLTexture> fg_preui_tex[2];
static u64 fg_preui_w[2], fg_preui_h[2], fg_preui_fmt[2], fg_preui_usage[2];
static int fg_preui_valid[2];
static uintptr_t fg_preui_src[2];
static u64 fg_preui_missing;
// What `fg_prev_color` holds: 0 a final image, 1 the "after" pre-UI image,
// 2 the "before" one.
static int fg_prev_kind;
// Which pre-UI copy the mask uses: 0 after, 1 before (`fg_pre_update`).
static _Atomic int fg_pre_use = 1;
static const char *const fg_pre_names[2] = { "after", "before" };
// Interpolated-and-masked output and the real frame's final image, per async slot.
static id<MTLTexture> fg_comp_ring[2];
static u64 fg_comp_w[2], fg_comp_h[2], fg_comp_fmt[2], fg_comp_usage[2];
static id<MTLTexture> fg_fin_ring[2];
static u64 fg_fin_w[2], fg_fin_h[2], fg_fin_fmt[2], fg_fin_usage[2];
static id<MTLTexture> fg_motion_zm;
static u64 fg_zm_w, fg_zm_h, fg_zm_fmt, fg_zm_usage;

#define FG_CAL_GW 64
#define FG_CAL_GH 36
#define FG_CAL_SLOTS 8
#define FG_CAL_FRAMES 60
#define FG_CAL_MIN_FRAMES 20
#define FG_CAL_MAX_FRAMES 900
#define FG_CAL_RETRY 1800
#define FG_CAL_TRIES 3
#define FG_CAL_GAIN 0.85
static os_unfair_lock fg_cal_lock = OS_UNFAIR_LOCK_INIT;
// 0 none yet, 1 calibrating, 2 chosen, 3 rejected.
static int fg_cal_state;
static float fg_cal_sx = 1.0f, fg_cal_sy = 1.0f;
static double fg_cal_err[7];
static u64 fg_cal_moving, fg_cal_frames, fg_cal_rejected_snaps;
static int fg_cal_tries, fg_cal_waiting_said;
static const char *const fg_cal_names[7] = { "zero", "px", "px,-", "uv", "uv,-", "ndc", "ndc,-" };
static id<MTLBuffer> fg_cal_buf;
static u64 fg_cal_seq;
// Per mask (64 slots): [0] blocks differing from the used copy, [1] from
// the other copy, [2] blocks masked (dilated, held, bars).
#define FG_UI_SLOTS 64u
#define FG_UI_CNT 4u
// Per slot: whether each block row ([0, 1024)) and column ([1024, 2048)) of
// the final image has a pixel that is not black.
#define FG_UI_LIT 2048u
static id<MTLBuffer> fg_mask_cnt, fg_ui_lit, fg_ui_barbuf;
static u64 fg_mask_seq;
// `MACBOX_FG_AUTO_UI_PRE=auto`: since when the switch condition holds (ns, 0 not).
static os_unfair_lock fg_pre_lock = OS_UNFAIR_LOCK_INIT;
static u64 fg_pre_since;
// The mask's blocks: detected this frame, the mask (R8), and per block the
// real frames left to hold it (private buffer).
static id<MTLTexture> fg_ui_det, fg_ui_mask;
static u64 fg_ui_det_w, fg_ui_det_h, fg_ui_det_fmt, fg_ui_det_usage;
static u64 fg_ui_mask_w, fg_ui_mask_h, fg_ui_mask_fmt, fg_ui_mask_usage;
static id<MTLBuffer> fg_ui_age;
static u64 fg_ui_age_n;
static int fg_ui_age_fresh;
// `fg_ui_prepare` encoded this frame's mask (under `submit_lock`).
static int fg_ui_armed;
// Bars last logged (pixels: top, bottom, left, right).
static os_unfair_lock fg_ui_bar_lock = OS_UNFAIR_LOCK_INIT;
static uint32_t fg_ui_bar_said[4];

static id<MTLComputePipelineState> fg_cal_pso, fg_zm_pso;
static id<MTLComputePipelineState> fg_ui_detect_pso, fg_ui_bars_pso, fg_ui_hold_pso, fg_ui_zero_pso;
static id<MTLFunction> fg_mask_vs, fg_mask_fs;
static int fg_auto_lib_failed;
static struct { u64 fmt; __strong id<MTLRenderPipelineState> pipe; } fg_mask_pipes[4];

static int fg_auto_lib(void)
{
    if (fg_cal_pso && fg_zm_pso && fg_mask_vs && fg_mask_fs) return 1;
    if (fg_auto_lib_failed || !device) return 0;
    static NSString *const src =
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"struct FgCalArgs { uint gw; uint gh; uint mw; uint mh; uint cw; uint ch; uint base; uint pad; };\n"
        @"static inline float lum(float4 c) { return dot(c.rgb, float3(0.299f, 0.587f, 0.114f)); }\n"
        @"kernel void fg_cal(texture2d<float, access::sample> cur [[texture(0)]],\n"
        @"                   texture2d<float, access::sample> prev [[texture(1)]],\n"
        @"                   texture2d<float, access::read> mv [[texture(2)]],\n"
        @"                   constant FgCalArgs &a [[buffer(0)]],\n"
        @"                   device float *out [[buffer(1)]],\n"
        @"                   uint2 gid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    if (gid.x >= a.gw || gid.y >= a.gh) return;\n"
        @"    constexpr sampler s(coord::pixel, filter::linear, address::clamp_to_edge);\n"
        @"    float2 msz = float2(a.mw, a.mh);\n"
        @"    float2 mp = (float2(gid) + 0.5f) / float2(a.gw, a.gh) * msz;\n"
        @"    uint2 mpi = min(uint2(mp), uint2(a.mw - 1u, a.mh - 1u));\n"
        @"    float2 m = mv.read(mpi).xy;\n"
        @"    if (!isfinite(m.x) || !isfinite(m.y)) m = float2(0.0f);\n"
        @"    float2 c2m = float2(a.cw, a.ch) / msz;\n"
        @"    float2 cp = mp * c2m;\n"
        @"    float2 sc[3] = { float2(1.0f), msz, float2(0.5f * msz.x, -0.5f * msz.y) };\n"
        @"    float2 taps[5] = { float2(0.0f), float2(3.0f, 0.0f), float2(-3.0f, 0.0f), float2(0.0f, 3.0f), float2(0.0f, -3.0f) };\n"
        @"    float lc[5];\n"
        @"    for (int t = 0; t < 5; t++) lc[t] = lum(cur.sample(s, cp + taps[t]));\n"
        @"    uint o = a.base + (gid.y * a.gw + gid.x) * 8u;\n"
        @"    for (int k = 0; k < 7; k++) {\n"
        @"        float2 d = float2(0.0f);\n"
        @"        if (k > 0) d = ((k & 1) ? 1.0f : -1.0f) * m * sc[(k - 1) / 2] * c2m;\n"
        @"        float e = 0.0f;\n"
        @"        for (int t = 0; t < 5; t++) e += fabs(lc[t] - lum(prev.sample(s, cp + taps[t] + d)));\n"
        @"        out[o + uint(k)] = e;\n"
        @"    }\n"
        @"    out[o + 7u] = (fabs(m.x) > 1e-6f || fabs(m.y) > 1e-6f) ? 1.0f : 0.0f;\n"
        @"}\n"
        @"struct FgZmArgs { uint mw; uint mh; uint cw; uint ch; float eps; uint pad0; uint pad1; uint pad2; };\n"
        @"kernel void fg_zero_static(texture2d<float, access::read> prev [[texture(0)]],\n"
        @"                           texture2d<float, access::read> cur [[texture(1)]],\n"
        @"                           texture2d<float, access::read> mv [[texture(2)]],\n"
        @"                           texture2d<float, access::write> out [[texture(3)]],\n"
        @"                           constant FgZmArgs &a [[buffer(0)]],\n"
        @"                           uint2 gid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    if (gid.x >= a.mw || gid.y >= a.mh) return;\n"
        @"    float2 c2m = float2(a.cw, a.ch) / float2(a.mw, a.mh);\n"
        @"    uint2 cp = min(uint2((float2(gid) + 0.5f) * c2m), uint2(a.cw - 1u, a.ch - 1u));\n"
        @"    float3 d = fabs(prev.read(cp).rgb - cur.read(cp).rgb);\n"
        @"    float4 m = mv.read(gid);\n"
        @"    if (max(d.r, max(d.g, d.b)) <= a.eps) m.xy = float2(0.0f);\n"
        @"    out.write(m, gid);\n"
        @"}\n"
        @"struct FgUiArgs { float eps; uint has_alt; uint hold; uint bw; uint bh; uint radius; uint fresh; uint bars; };\n"
        @"static inline float maxc(float3 v) { return max(v.r, max(v.g, v.b)); }\n"
        @"kernel void fg_ui_detect(texture2d<float, access::read> fin [[texture(0)]],\n"
        @"                         texture2d<float, access::read> pre [[texture(1)]],\n"
        @"                         texture2d<float, access::read> alt [[texture(2)]],\n"
        @"                         texture2d<float, access::write> det [[texture(3)]],\n"
        @"                         constant FgUiArgs &a [[buffer(0)]],\n"
        @"                         device atomic_uint *cnt [[buffer(1)]],\n"
        @"                         device uint *lit [[buffer(2)]],\n"
        @"                         uint2 gid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    bool ui = false, ui2 = false;\n"
        @"    if (gid.x < a.bw && gid.y < a.bh) {\n"
        @"        uint2 hi = uint2(fin.get_width() - 1u, fin.get_height() - 1u);\n"
        @"        float dm = 0.0f, da = 0.0f, l = 0.0f;\n"
        @"        for (uint y = 0u; y < 4u; y++)\n"
        @"            for (uint x = 0u; x < 4u; x++) {\n"
        @"                uint2 p = min(gid * 4u + uint2(x, y), hi);\n"
        @"                float3 f = fin.read(p).rgb;\n"
        @"                dm = max(dm, maxc(fabs(f - pre.read(p).rgb)));\n"
        @"                if (a.has_alt != 0u) da = max(da, maxc(fabs(f - alt.read(p).rgb)));\n"
        @"                l = max(l, maxc(f));\n"
        @"            }\n"
        @"        ui = dm > a.eps;\n"
        @"        ui2 = da > a.eps;\n"
        @"        det.write(float4(ui ? 1.0f : 0.0f), gid);\n"
        @"        if (a.bars != 0u && l > 0.012f) { lit[gid.y] = 1u; lit[1024u + gid.x] = 1u; }\n"
        @"    }\n"
        @"    uint n = simd_sum(ui ? 1u : 0u), n2 = simd_sum(ui2 ? 1u : 0u);\n"
        @"    if (simd_is_first()) {\n"
        @"        if (n) atomic_fetch_add_explicit(&cnt[0], n, memory_order_relaxed);\n"
        @"        if (n2) atomic_fetch_add_explicit(&cnt[1], n2, memory_order_relaxed);\n"
        @"    }\n"
        @"}\n"
        @"kernel void fg_ui_bars(constant FgUiArgs &a [[buffer(0)]],\n"
        @"                       device const uint *lit [[buffer(2)]],\n"
        @"                       device uint *bars [[buffer(3)]],\n"
        @"                       uint tid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    if (tid != 0u) return;\n"
        @"    uint t = 0u, b = a.bh, l = 0u, r = a.bw;\n"
        @"    if (a.bars != 0u) {\n"
        @"        while (t < a.bh && lit[t] == 0u) t++;\n"
        @"        while (b > t && lit[b - 1u] == 0u) b--;\n"
        @"        while (l < a.bw && lit[1024u + l] == 0u) l++;\n"
        @"        while (r > l && lit[1024u + r - 1u] == 0u) r--;\n"
        @"        if (t > 0u && t + 2u < b) t++;\n"
        @"        if (b < a.bh && b > t + 2u) b--;\n"
        @"        if (l > 0u && l + 2u < r) l++;\n"
        @"        if (r < a.bw && r > l + 2u) r--;\n"
        @"    }\n"
        @"    bars[0] = t; bars[1] = b; bars[2] = l; bars[3] = r;\n"
        @"}\n"
        @"kernel void fg_ui_hold(texture2d<float, access::read> det [[texture(0)]],\n"
        @"                       texture2d<float, access::write> mask [[texture(1)]],\n"
        @"                       constant FgUiArgs &a [[buffer(0)]],\n"
        @"                       device atomic_uint *cnt [[buffer(1)]],\n"
        @"                       device const uint *bars [[buffer(3)]],\n"
        @"                       device uint *age [[buffer(4)]],\n"
        @"                       uint2 gid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    bool on = false;\n"
        @"    if (gid.x < a.bw && gid.y < a.bh) {\n"
        @"        int r = int(a.radius);\n"
        @"        int2 hi = int2(int(a.bw) - 1, int(a.bh) - 1);\n"
        @"        bool hit = false;\n"
        @"        for (int dy = -r; dy <= r && !hit; dy++)\n"
        @"            for (int dx = -r; dx <= r && !hit; dx++)\n"
        @"                hit = det.read(uint2(clamp(int2(gid) + int2(dx, dy), int2(0), hi))).r > 0.5f;\n"
        @"        uint i = gid.y * a.bw + gid.x;\n"
        @"        uint g = a.fresh != 0u ? 0u : age[i];\n"
        @"        g = hit ? a.hold + 1u : (g > 0u ? g - 1u : 0u);\n"
        @"        age[i] = g;\n"
        @"        bool bar = gid.y < bars[0] || gid.y >= bars[1] || gid.x < bars[2] || gid.x >= bars[3];\n"
        @"        on = g > 0u || bar;\n"
        @"        mask.write(float4(on ? 1.0f : 0.0f), gid);\n"
        @"    }\n"
        @"    uint n = simd_sum(on ? 1u : 0u);\n"
        @"    if (simd_is_first() && n) atomic_fetch_add_explicit(&cnt[2], n, memory_order_relaxed);\n"
        @"}\n"
        @"struct FgUiZArgs { uint mw; uint mh; uint cw; uint ch; };\n"
        @"kernel void fg_ui_zero(texture2d<float, access::read> mv [[texture(0)]],\n"
        @"                       texture2d<float, access::read> mask [[texture(1)]],\n"
        @"                       texture2d<float, access::write> out [[texture(2)]],\n"
        @"                       constant FgUiZArgs &a [[buffer(0)]],\n"
        @"                       uint2 gid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    if (gid.x >= a.mw || gid.y >= a.mh) return;\n"
        @"    float2 c2b = float2(a.cw, a.ch) / float2(a.mw, a.mh) * 0.25f;\n"
        @"    uint2 hi = uint2(mask.get_width() - 1u, mask.get_height() - 1u);\n"
        @"    float4 m = mv.read(gid);\n"
        @"    float2 lo = float2(gid) * c2b, up = (float2(gid) + 1.0f) * c2b;\n"
        @"    uint2 b0 = min(uint2(lo), hi), b1 = min(uint2(max(up - 0.001f, lo)), hi);\n"
        @"    bool on = false;\n"
        @"    for (uint y = b0.y; y <= b1.y && !on; y++)\n"
        @"        for (uint x = b0.x; x <= b1.x && !on; x++) on = mask.read(uint2(x, y)).r > 0.5f;\n"
        @"    if (on) m.xy = float2(0.0f);\n"
        @"    out.write(m, gid);\n"
        @"}\n"
        @"struct FgMaskArgs { uint soft; uint pad0; uint pad1; uint pad2; };\n"
        @"vertex float4 fg_mask_vertex(uint vid [[vertex_id]]) {\n"
        @"    float2 p = float2((vid << 1) & 2, vid & 2);\n"
        @"    return float4(p * 2.0f - 1.0f, 0.0f, 1.0f);\n"
        @"}\n"
        @"fragment float4 fg_mask_fragment(float4 pos [[position]],\n"
        @"                                 texture2d<float, access::read> interp [[texture(0)]],\n"
        @"                                 texture2d<float, access::read> fin [[texture(1)]],\n"
        @"                                 texture2d<float> mask [[texture(2)]],\n"
        @"                                 constant FgMaskArgs &a [[buffer(0)]])\n"
        @"{\n"
        @"    uint2 p = uint2(pos.xy);\n"
        @"    constexpr sampler s(coord::pixel, filter::linear, address::clamp_to_edge);\n"
        @"    uint2 hi = uint2(mask.get_width() - 1u, mask.get_height() - 1u);\n"
        @"    float m = a.soft != 0u ? mask.sample(s, pos.xy * 0.25f).r : mask.read(min(p / 4u, hi)).r;\n"
        @"    if (m <= 0.0f) return interp.read(p);\n"
        @"    if (m >= 1.0f) return fin.read(p);\n"
        @"    return mix(interp.read(p), fin.read(p), m);\n"
        @"}\n";
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    id<MTLFunction> cal = lib ? [lib newFunctionWithName:@"fg_cal"] : nil;
    id<MTLFunction> zm = lib ? [lib newFunctionWithName:@"fg_zero_static"] : nil;
    fg_cal_pso = cal ? [device newComputePipelineStateWithFunction:cal error:&err] : nil;
    fg_zm_pso = zm ? [device newComputePipelineStateWithFunction:zm error:&err] : nil;
    id<MTLFunction> ud = lib ? [lib newFunctionWithName:@"fg_ui_detect"] : nil;
    id<MTLFunction> ub = lib ? [lib newFunctionWithName:@"fg_ui_bars"] : nil;
    id<MTLFunction> uh = lib ? [lib newFunctionWithName:@"fg_ui_hold"] : nil;
    id<MTLFunction> uz = lib ? [lib newFunctionWithName:@"fg_ui_zero"] : nil;
    fg_ui_detect_pso = ud ? [device newComputePipelineStateWithFunction:ud error:&err] : nil;
    fg_ui_bars_pso = ub ? [device newComputePipelineStateWithFunction:ub error:&err] : nil;
    fg_ui_hold_pso = uh ? [device newComputePipelineStateWithFunction:uh error:&err] : nil;
    fg_ui_zero_pso = uz ? [device newComputePipelineStateWithFunction:uz error:&err] : nil;
    fg_mask_vs = lib ? [lib newFunctionWithName:@"fg_mask_vertex"] : nil;
    fg_mask_fs = lib ? [lib newFunctionWithName:@"fg_mask_fragment"] : nil;
    fg_cal_buf = [device newBufferWithLength:sizeof(float) * 8 * FG_CAL_GW * FG_CAL_GH * FG_CAL_SLOTS
                                     options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    fg_mask_cnt = [device newBufferWithLength:sizeof(uint32_t) * FG_UI_CNT * FG_UI_SLOTS
                                      options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    fg_ui_lit = [device newBufferWithLength:sizeof(uint32_t) * FG_UI_LIT * FG_UI_SLOTS
                                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    fg_ui_barbuf = [device newBufferWithLength:sizeof(uint32_t) * 4 * FG_UI_SLOTS
                                       options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!fg_cal_pso || !fg_zm_pso || !fg_mask_vs || !fg_mask_fs || !fg_cal_buf || !fg_mask_cnt
        || !fg_ui_detect_pso || !fg_ui_bars_pso || !fg_ui_hold_pso || !fg_ui_zero_pso || !fg_ui_lit || !fg_ui_barbuf) {
        fg_auto_lib_failed = 1;
        fprintf(stderr, "macbox_metal: fg auto: helper shaders failed: %s\n", err.localizedDescription.UTF8String ?: "?");
        return 0;
    }
    make_resident(fg_cal_buf);
    make_resident(fg_mask_cnt);
    make_resident(fg_ui_lit);
    make_resident(fg_ui_barbuf);
    // Bound directly, but keep the residency sets clean for the present()
    // paths that call this after their own commit.
    commit_residency_added(0, NULL, NULL, NULL, NULL, NULL);
    return 1;
}

static id<MTLRenderPipelineState> fg_mask_pipe(MTLPixelFormat f)
{
    if (!fg_auto_lib()) return nil;
    for (int i = 0; i < 4; i++)
        if (fg_mask_pipes[i].pipe && fg_mask_pipes[i].fmt == (u64)f) return fg_mask_pipes[i].pipe;
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = fg_mask_vs;
    d.fragmentFunction = fg_mask_fs;
    d.colorAttachments[0].pixelFormat = f;
    NSError *e = nil;
    id<MTLRenderPipelineState> p = [device newRenderPipelineStateWithDescriptor:d error:&e];
    if (!p) {
        static int said;
        if (!said++) fprintf(stderr, "macbox_metal: fg auto: ui mask pipeline failed for format %lu: %s\n",
                             (unsigned long)f, e.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    static int next;
    fg_mask_pipes[next].fmt = (u64)f;
    fg_mask_pipes[next].pipe = p;
    next = (next + 1) & 3;
    return p;
}

static void fg_cal_clear_locked(void)
{
    for (int k = 0; k < 7; k++) fg_cal_err[k] = 0.0;
    fg_cal_moving = 0;
    fg_cal_frames = 0;
    fg_cal_waiting_said = 0;
}

// A calibrating `K_FG_SNAPSHOT`: the state for this snapshot (`reset`: the
// first of a newly locked target) and, once chosen, the motion scale.
static int fg_cal_snapshot(int reset, float *sx, float *sy)
{
    os_unfair_lock_lock(&fg_cal_lock);
    if (reset || fg_cal_state == 0) {
        fg_cal_state = 1;
        fg_cal_tries = 1;
        fg_cal_clear_locked();
    }
    if (fg_cal_state == 3 && ++fg_cal_rejected_snaps >= FG_CAL_RETRY && fg_cal_tries < FG_CAL_TRIES) {
        fg_cal_state = 1;
        fg_cal_tries++;
        fg_cal_clear_locked();
        fprintf(stderr, "macbox_metal: fg auto: mv calib again (try %d of %d)\n", fg_cal_tries, FG_CAL_TRIES);
    }
    int st = fg_cal_state;
    *sx = st == 2 ? fg_cal_sx : 1.0f;
    *sy = st == 2 ? fg_cal_sy : 1.0f;
    os_unfair_lock_unlock(&fg_cal_lock);
    return st;
}

// One calibration frame's grid (`fg_cal`), on its command buffer's completion.
static void fg_cal_result(const float *v, NSUInteger mw, NSUInteger mh)
{
    const NSUInteger points = FG_CAL_GW * FG_CAL_GH;
    double e[7] = { 0 };
    NSUInteger moving = 0;
    for (NSUInteger i = 0; i < points; i++) {
        for (int k = 0; k < 7; k++) e[k] += (double)v[i * 8 + (NSUInteger)k];
        if (v[i * 8 + 7] > 0.5f) moving++;
    }
    for (int k = 0; k < 7; k++) e[k] /= (double)points;
    os_unfair_lock_lock(&fg_cal_lock);
    if (fg_cal_state != 1) {
        os_unfair_lock_unlock(&fg_cal_lock);
        return;
    }
    fg_cal_frames++;
    // The camera moved: motion in at least 5% of the grid, and the images differ.
    if (moving * 20 >= points && isfinite(e[0]) && e[0] >= 0.01) {
        fg_cal_moving++;
        for (int k = 0; k < 7; k++) fg_cal_err[k] += e[k];
    }
    int decide = fg_cal_moving >= FG_CAL_FRAMES
        || (fg_cal_frames >= FG_CAL_MAX_FRAMES && fg_cal_moving >= FG_CAL_MIN_FRAMES);
    if (!decide) {
        if (fg_cal_frames >= FG_CAL_MAX_FRAMES && !fg_cal_waiting_said) {
            fg_cal_waiting_said = 1;
            fprintf(stderr, "macbox_metal: fg auto: mv calib waiting for camera motion (%llu of %d moving frames after %llu)\n",
                    (unsigned long long)fg_cal_moving, FG_CAL_FRAMES, (unsigned long long)fg_cal_frames);
        }
        os_unfair_lock_unlock(&fg_cal_lock);
        return;
    }
    int best = 1;
    for (int k = 2; k < 7; k++)
        if (fg_cal_err[k] < fg_cal_err[best]) best = k;
    double n = (double)fg_cal_moving;
    char errs[256];
    int at = 0;
    for (int k = 0; k < 7 && at < (int)sizeof(errs); k++)
        at += snprintf(errs + at, sizeof(errs) - (size_t)at, "%s%s=%.4f", k ? " " : "", fg_cal_names[k], fg_cal_err[k] / n);
    double gain = fg_cal_err[0] > 0.0 ? 1.0 - fg_cal_err[best] / fg_cal_err[0] : 0.0;
    float sign = (best & 1) ? 1.0f : -1.0f;
    float sx = 1.0f, sy = 1.0f;
    switch ((best - 1) / 2) {
    case 1: sx = (float)mw; sy = (float)mh; break;
    case 2: sx = 0.5f * (float)mw; sy = -0.5f * (float)mh; break;
    default: break;
    }
    if (fg_cal_err[best] <= FG_CAL_GAIN * fg_cal_err[0]) {
        fg_cal_state = 2;
        fg_cal_sx = sign * sx;
        fg_cal_sy = sign * sy;
        fprintf(stderr, "macbox_metal: fg auto: mv calib err %s (%llu moving of %llu frames) -> %s scale=%.1f,%.1f (%.0f%% below zero motion)\n",
                errs, (unsigned long long)fg_cal_moving, (unsigned long long)fg_cal_frames, fg_cal_names[best],
                fg_cal_sx, fg_cal_sy, gain * 100.0);
    } else {
        fg_cal_state = 3;
        fg_cal_rejected_snaps = 0;
        fprintf(stderr, "macbox_metal: fg auto: mv calib err %s (%llu moving of %llu frames) -> %s\n",
                errs, (unsigned long long)fg_cal_moving, (unsigned long long)fg_cal_frames, fg_cal_names[best]);
        fprintf(stderr, "macbox_metal: fg auto: rejected: the best motion reading (%s) is only %.0f%% below zero motion "
                "(needs %.0f%%); frame generation stays off for this target%s\n",
                fg_cal_names[best], gain * 100.0, (1.0 - FG_CAL_GAIN) * 100.0,
                fg_cal_tries < FG_CAL_TRIES ? ", calibrating again later" : "");
    }
    os_unfair_lock_unlock(&fg_cal_lock);
}

// Encodes one calibration frame: `cur` against `prev` warped by `mv`.
// Returns 1 when it encoded and updated `fence` (a later encoder of `cb`
// that writes `prev` or `cur` must wait for it), 0 when it encoded nothing.
static int fg_cal_encode(id<MTLCommandBuffer> cb, id<MTLTexture> cur, id<MTLTexture> prev, id<MTLTexture> mv)
{
    if (!cur || !prev || !mv || !fg_auto_lib()) return 0;
    if ((cur.usage & MTLTextureUsageShaderRead) == 0 || (prev.usage & MTLTextureUsageShaderRead) == 0) return 0;
    NSUInteger slot = (NSUInteger)(fg_cal_seq++ % FG_CAL_SLOTS);
    uint32_t base = (uint32_t)(slot * 8 * FG_CAL_GW * FG_CAL_GH);
    uint32_t args[8] = { FG_CAL_GW, FG_CAL_GH, (uint32_t)mv.width, (uint32_t)mv.height,
                         (uint32_t)cur.width, (uint32_t)cur.height, base, 0 };
    // The first encoder of the present command buffer, after its wait on
    // `queue_order_event`: no cross-command-buffer `fence` wait.
    id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
    [c setComputePipelineState:fg_cal_pso];
    [c setTexture:cur atIndex:0];
    [c setTexture:prev atIndex:1];
    [c setTexture:mv atIndex:2];
    [c setBytes:args length:sizeof(args) atIndex:0];
    [c setBuffer:fg_cal_buf offset:0 atIndex:1];
    [c dispatchThreadgroups:MTLSizeMake((FG_CAL_GW + 7) / 8, (FG_CAL_GH + 7) / 8, 1)
      threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [c updateFence:fence];
    [c endEncoding];
    id<MTLBuffer> buf = fg_cal_buf;
    NSUInteger mw = mv.width, mh = mv.height;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status == MTLCommandBufferStatusCompleted)
            fg_cal_result((const float *)buf.contents + base, mw, mh);
    }];
    return 1;
}

// `MACBOX_FG_AUTO_UI=zero-motion`: `mv` with zero motion where `prev` and
// `cur` agree, into `out`.
static int fg_zm_encode(id<MTLCommandBuffer> cb, id<MTLTexture> prev, id<MTLTexture> cur, id<MTLTexture> mv, id<MTLTexture> out)
{
    if (!prev || !cur || !mv || !out || !fg_auto_lib()) return 0;
    struct { uint32_t mw, mh, cw, ch; float eps; uint32_t pad[3]; } args = {
        (uint32_t)mv.width, (uint32_t)mv.height, (uint32_t)cur.width, (uint32_t)cur.height, 1.0f / 512.0f, { 0, 0, 0 }
    };
    id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
    [c waitForFence:fence];
    [c setComputePipelineState:fg_zm_pso];
    [c setTexture:prev atIndex:0];
    [c setTexture:cur atIndex:1];
    [c setTexture:mv atIndex:2];
    [c setTexture:out atIndex:3];
    [c setBytes:&args length:sizeof(args) atIndex:0];
    [c dispatchThreadgroups:MTLSizeMake((mv.width + 15) / 16, (mv.height + 15) / 16, 1)
      threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [c updateFence:fence];
    [c endEncoding];
    return 1;
}

// `MACBOX_FG_AUTO_UI_PRE`: 0 after, 1 before (default), -1 auto.
static int fg_pre_forced(void)
{
    static int m = -2;
    if (m == -2) {
        const char *e = getenv("MACBOX_FG_AUTO_UI_PRE");
        m = 1;
        if (e && !strcasecmp(e, "after")) m = 0;
        else if (e && !strcasecmp(e, "auto")) m = -1;
    }
    return m;
}

// The pre-UI copy to interpolate for presented texture `src`: 0 none, 1 the
// "after" copy, 2 the "before" one; `*alt` the other copy's index (or -1),
// measured alongside. A copy pairs with `src` only if it was taken from it.
static int fg_preui_pick(id<MTLTexture> src, int *alt)
{
    *alt = -1;
    if (!src) return 0;
    int ok[2];
    for (int i = 0; i < 2; i++)
        ok[i] = fg_preui_valid[i] && fg_preui_tex[i] && fg_preui_w[i] == (u64)src.width
            && fg_preui_h[i] == (u64)src.height && fg_preui_fmt[i] == (u64)src.pixelFormat
            && (fg_preui_src[i] == 0 || fg_preui_src[i] == (uintptr_t)(__bridge void *)src);
    int forced = fg_pre_forced();
    int want = forced >= 0 ? forced : atomic_load_explicit(&fg_pre_use, memory_order_relaxed);
    int use = ok[want] ? want : (ok[1 - want] ? 1 - want : -1);
    if (use < 0) return 0;
    if (ok[1 - use]) *alt = 1 - use;
    return use + 1;
}

static void fg_preui_clear(void)
{
    fg_preui_valid[0] = 0;
    fg_preui_valid[1] = 0;
}

// `MACBOX_FG_AUTO_UI_PRE=auto`: a measured mask, the share of blocks that
// differ from copy `kind` (0 after, 1 before), `used`, and from the other,
// `other` (< 0: not measured). Leaves "before" only when it is clearly
// broken (over 60%, "after" under half of it) for over 2 s, and comes back
// when "before" stays under 30% for 2 s: each switch resets the
// interpolation history, and "before" covers menus and loading screens.
static void fg_pre_update(int kind, double used, double other)
{
    if (fg_pre_forced() >= 0) return;
    double c[2];
    c[kind] = used;
    c[1 - kind] = other;
    if (c[0] < 0.0 || c[1] < 0.0) return;
    u64 now = now_ns();
    os_unfair_lock_lock(&fg_pre_lock);
    int cur = atomic_load_explicit(&fg_pre_use, memory_order_relaxed), next = cur;
    int cond = cur == 1 ? (c[1] > 0.60 && c[0] < 0.5 * c[1]) : (c[1] < 0.30);
    if (!cond) fg_pre_since = 0;
    else if (!fg_pre_since) fg_pre_since = now;
    else if (now - fg_pre_since > 2000000000ull) {
        next = 1 - cur;
        fg_pre_since = 0;
    }
    if (next != cur) atomic_store_explicit(&fg_pre_use, next, memory_order_relaxed);
    os_unfair_lock_unlock(&fg_pre_lock);
    if (next != cur) {
        static _Atomic int said;
        if (atomic_fetch_add(&said, 1) < 32)
            fprintf(stderr, "macbox_metal: fg auto: ui mask now uses the copy %s the first pass (after=%.1f%% before=%.1f%% for over 2 s)\n",
                    fg_pre_names[next], c[0] * 100.0, c[1] * 100.0);
    }
}

// `MACBOX_FG_AUTO_UI=mask`, before the interpolator: this frame's UI mask
// from the final image `fin` against pre-UI copy `pre` (`kind` 1 after, 2
// before; `alt`, or nil, the other copy, measured for the log), dilated,
// held and with the black bars (see the top), and in `*motion` the motion
// to interpolate with: `mv`, or a copy of it with zero motion under the mask
// (`mv_usage`: the interpolator's motion texture usage). 0: no mask.
static int fg_ui_prepare(id<MTLCommandBuffer> cb, id<MTLTexture> fin, id<MTLTexture> pre, id<MTLTexture> alt, int kind,
                         id<MTLTexture> mv, MTLTextureUsage mv_usage, NSMutableArray *retain, id<MTLTexture> *motion)
{
    fg_ui_armed = 0;
    *motion = mv;
    if (!fin || !pre || fin.width != pre.width || fin.height != pre.height || kind < 1 || kind > 2 || !fg_auto_lib())
        return 0;
    if (alt && (alt.width != fin.width || alt.height != fin.height)) alt = nil;
    NSUInteger bw = (fin.width + 3) / 4, bh = (fin.height + 3) / 4;
    MTLTextureUsage bu = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> det = mfx_ensure_private_tex(&fg_ui_det, &fg_ui_det_w, &fg_ui_det_h, &fg_ui_det_fmt, &fg_ui_det_usage,
                                                bw, bh, MTLPixelFormatR8Unorm, bu, retain);
    id<MTLTexture> mask = mfx_ensure_private_tex(&fg_ui_mask, &fg_ui_mask_w, &fg_ui_mask_h, &fg_ui_mask_fmt, &fg_ui_mask_usage,
                                                 bw, bh, MTLPixelFormatR8Unorm, bu, retain);
    if (!fg_ui_age || fg_ui_age_n != (u64)(bw * bh)) {
        if (fg_ui_age) {
            [retain addObject:fg_ui_age];
            unmake_resident(fg_ui_age);
        }
        fg_ui_age = [device newBufferWithLength:sizeof(uint32_t) * bw * bh
                                        options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
        if (fg_ui_age) make_resident(fg_ui_age);
        fg_ui_age_n = (u64)(bw * bh);
        fg_ui_age_fresh = 1;
    }
    id<MTLTexture> zm = nil;
    if (mv && fg_ui_zm())
        zm = mfx_ensure_private_tex(&fg_motion_zm, &fg_zm_w, &fg_zm_h, &fg_zm_fmt, &fg_zm_usage,
                                    mv.width, mv.height, mv.pixelFormat, bu | mv_usage, retain);
    if (!det || !mask || !fg_ui_age) return 0;
    commit_residency_added(0, NULL, NULL, NULL, NULL, NULL);
    u64 seq = ++fg_mask_seq;
    uint32_t slot = (uint32_t)(seq % FG_UI_SLOTS);
    uint32_t *cnt = (uint32_t *)fg_mask_cnt.contents + slot * FG_UI_CNT;
    memset(cnt, 0, sizeof(uint32_t) * FG_UI_CNT);
    int bars = fg_ui_bars_on() && bw <= 1024 && bh <= 1024;
    if (bars) memset((uint32_t *)fg_ui_lit.contents + slot * FG_UI_LIT, 0, sizeof(uint32_t) * FG_UI_LIT);
    struct { float eps; uint32_t has_alt, hold, bw, bh, radius, fresh, bars; } args = {
        fg_ui_eps(), alt ? 1u : 0u, (uint32_t)fg_ui_hold(), (uint32_t)bw, (uint32_t)bh,
        (uint32_t)fg_ui_radius(), fg_ui_age_fresh ? 1u : 0u, bars ? 1u : 0u
    };
    fg_ui_age_fresh = 0;
    NSUInteger cnt_off = sizeof(uint32_t) * FG_UI_CNT * slot;
    NSUInteger lit_off = sizeof(uint32_t) * FG_UI_LIT * slot;
    NSUInteger bar_off = sizeof(uint32_t) * 4 * slot;
    MTLSize tg = MTLSizeMake(16, 16, 1), grid = MTLSizeMake((bw + 15) / 16, (bh + 15) / 16, 1);
    id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
    [c waitForFence:fence];
    [c setBytes:&args length:sizeof(args) atIndex:0];
    [c setBuffer:fg_mask_cnt offset:cnt_off atIndex:1];
    [c setBuffer:fg_ui_lit offset:lit_off atIndex:2];
    [c setBuffer:fg_ui_barbuf offset:bar_off atIndex:3];
    [c setBuffer:fg_ui_age offset:0 atIndex:4];
    [c setComputePipelineState:fg_ui_detect_pso];
    [c setTexture:fin atIndex:0];
    [c setTexture:pre atIndex:1];
    [c setTexture:alt ? alt : pre atIndex:2];
    [c setTexture:det atIndex:3];
    [c dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [c memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
    [c setComputePipelineState:fg_ui_bars_pso];
    [c dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [c memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [c setComputePipelineState:fg_ui_hold_pso];
    [c setTexture:det atIndex:0];
    [c setTexture:mask atIndex:1];
    [c dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    if (zm) {
        [c memoryBarrierWithScope:MTLBarrierScopeTextures];
        struct { uint32_t mw, mh, cw, ch; } za = { (uint32_t)mv.width, (uint32_t)mv.height, (uint32_t)fin.width, (uint32_t)fin.height };
        [c setComputePipelineState:fg_ui_zero_pso];
        [c setBytes:&za length:sizeof(za) atIndex:0];
        [c setTexture:mv atIndex:0];
        [c setTexture:mask atIndex:1];
        [c setTexture:zm atIndex:2];
        [c dispatchThreadgroups:MTLSizeMake((mv.width + 15) / 16, (mv.height + 15) / 16, 1) threadsPerThreadgroup:tg];
        *motion = zm;
    }
    [c updateFence:fence];
    [c endEncoding];
    fg_ui_armed = 1;

    id<MTLBuffer> cntb = fg_mask_cnt, barb = fg_ui_barbuf;
    double blocks = (double)bw * (double)bh;
    float eps = fg_ui_eps();
    u64 missing = fg_preui_missing;
    int say = seq == 1 || seq % 600 == 0, has_alt = alt != nil, k = kind - 1;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status != MTLCommandBufferStatusCompleted) return;
        const uint32_t *n = (const uint32_t *)cntb.contents + slot * FG_UI_CNT;
        double used = (double)n[0] / blocks;
        double other = has_alt ? (double)n[1] / blocks : -1.0;
        double masked = (double)n[2] / blocks;
        fg_pre_update(k, used, other);
        const uint32_t *br = (const uint32_t *)barb.contents + slot * 4;
        uint32_t px[4] = { br[0] * 4u, (uint32_t)(bh - br[1]) * 4u, br[2] * 4u, (uint32_t)(bw - br[3]) * 4u };
        if (bars) {
            static _Atomic int bar_lines;
            os_unfair_lock_lock(&fg_ui_bar_lock);
            int change = 0;
            for (int i = 0; i < 4; i++) {
                int was = fg_ui_bar_said[i] > 0, is = px[i] > 0;
                int d = (int)px[i] - (int)fg_ui_bar_said[i];
                if (was != is || d > 16 || d < -16) change = 1;
            }
            if (change) memcpy(fg_ui_bar_said, px, sizeof(px));
            os_unfair_lock_unlock(&fg_ui_bar_lock);
            if (change && atomic_fetch_add(&bar_lines, 1) < 32)
                fprintf(stderr, "macbox_metal: fg auto: ui black bars top=%u bottom=%u left=%u right=%u px (masked, zero motion under them; masked frame %llu)\n",
                        px[0], px[1], px[2], px[3], (unsigned long long)seq);
        }
        static _Atomic int lines;
        if (!say || atomic_fetch_add(&lines, 1) >= 64) return;
        char o[48] = "not copied";
        if (has_alt) snprintf(o, sizeof(o), "%.1f%%", other * 100.0);
        fprintf(stderr, "macbox_metal: fg auto: ui mask coverage %.1f%% with the copy %s the first pass (%s: %s), masked %.1f%% "
                "(eps=%.3f dilate=%d px hold=%d frames zero-motion=%d bars=%d, masked frame %llu, %llu frames without a pre-UI image)\n",
                used * 100.0, fg_pre_names[k], fg_pre_names[1 - k], o, masked * 100.0, eps, fg_ui_radius() * 4, fg_ui_hold(),
                fg_ui_zm(), bars, (unsigned long long)seq, (unsigned long long)missing);
    }];
    return 1;
}

// `MACBOX_FG_AUTO_UI=mask`, after the interpolator: `out` = the interpolated
// pre-UI image `interp` with the real frame's final image `fin` under the
// mask `fg_ui_prepare` made (blended over its edge when it is dilated).
static int fg_ui_composite(id<MTLCommandBuffer> cb, id<MTLTexture> interp, id<MTLTexture> fin, id<MTLTexture> out)
{
    if (!fg_ui_armed || !interp || !fin || !out || !fg_ui_mask || out.width != fin.width || out.height != fin.height)
        return 0;
    fg_ui_armed = 0;
    id<MTLRenderPipelineState> pipe = fg_mask_pipe(out.pixelFormat);
    if (!pipe) return 0;
    struct { uint32_t soft, pad[3]; } args = { fg_ui_radius() > 0 ? 1u : 0u, { 0, 0, 0 } };
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = out;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:rp];
    [r waitForFence:fence beforeStages:MTLRenderStageFragment];
    [r setRenderPipelineState:pipe];
    [r setFragmentTexture:interp atIndex:0];
    [r setFragmentTexture:fin atIndex:1];
    [r setFragmentTexture:fg_ui_mask atIndex:2];
    [r setFragmentBytes:&args length:sizeof(args) atIndex:0];
    [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [r updateFence:fence afterStages:MTLRenderStageFragment];
    [r endEncoding];
    return 1;
}
OBJC
