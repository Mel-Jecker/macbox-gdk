//! Data-driven runtime hooks loaded from an external TOML profile (`MACBOX_TITLE_HOOKS`).
//!
//! Keeps title-specific addresses, prologue signatures, and graphics preset tables
//! outside the codebase while verifying the executable's BLAKE3 digest and every
//! function prologue byte-for-byte before installing detours.

#[cfg(windows)]
use std::path::Path;
#[cfg(windows)]
use std::sync::OnceLock;
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};

#[cfg(windows)]
use gdk_core::title_hooks::PresetConfig;
#[cfg(any(windows, test))]
use gdk_core::title_hooks::{FieldPatch, TitleHooksFile};

#[cfg(any(windows, test))]
const RENDER_GRID: i32 = 16;

/// Parses a symbolic upscaler mode or numeric ratio (`0.25..=1.0`).
/// Returns `None` when left to the title's stock calculation (`"off"` / `"stock"`).
#[cfg(any(windows, test))]
fn parse_upscaler_scale(raw: &str) -> Option<f32> {
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "" | "off" | "stock" | "default" => None,
        "native" | "dlaa" => Some(1.0),
        "ultra-quality" | "ultra_quality" | "ultraquality" => Some(0.77),
        "quality" => Some(2.0 / 3.0),
        "balanced" => Some(0.58),
        "performance" | "perf" => Some(0.5),
        "ultra-performance" | "ultra_performance" | "ultraperformance" => Some(1.0 / 3.0),
        _ => s.parse::<f32>().ok().filter(|&v| (0.25..=1.0).contains(&v)),
    }
}

/// Parses `"WxH"` (e.g. `"1280x720"`) into `(width, height)`.
#[cfg(any(windows, test))]
fn parse_resolution(raw: &str) -> Option<(u32, u32)> {
    let s = raw.trim();
    if matches!(s, "" | "off" | "stock" | "default") {
        return None;
    }
    let (w, h) = s.split_once(['x', 'X'])?;
    let w: u32 = w.trim().parse().ok()?;
    let h: u32 = h.trim().parse().ok()?;
    ((640..=7680).contains(&w) && (360..=4320).contains(&h)).then_some((w, h))
}

/// Computes the 2 MiB-aligned UI memory pool size for two 3840x2160 legacy UI
/// surfaces plus two `w x h` RGBA8 64 KiB-tiled (`128x128` px/tile) UI targets.
#[cfg(any(windows, test))]
fn ui_pool_bytes_for(w: u32, h: u32) -> u32 {
    let surface_64k = |(width, height): (u32, u32)| -> u64 {
        u64::from(width.div_ceil(128)) * u64::from(height.div_ceil(128)) * 65_536
    };
    let total = surface_64k((3840, 2160)) * 2 + surface_64k((w, h)) * 2;
    total.next_multiple_of(2 << 20) as u32
}

/// Computes the 16-pixel-aligned internal render size for `(out_w, out_h)`.
#[cfg(any(windows, test))]
fn grid_render_size(out_w: i32, out_h: i32, scale: f32) -> (i32, i32) {
    let scale = f64::from(scale);
    let side = |output: i32| -> i32 {
        let lines = (f64::from(output) * scale / f64::from(RENDER_GRID) + 0.5).floor() as i32;
        lines.min((output / RENDER_GRID).max(1)).max(1) * RENDER_GRID
    };
    (side(out_w), side(out_h))
}

/// Applies typed field overrides into a settings block buffer of `block_len` bytes.
#[cfg(any(windows, test))]
#[allow(clippy::too_many_arguments)]
fn apply_fields_to_slice(
    buf: &mut [u8],
    fields: &[FieldPatch],
    output_res: Option<(u32, u32)>,
    output_offsets: Option<[usize; 2]>,
    legacy_ui_offsets: Option<[usize; 3]>,
    frame_rate: Option<u32>,
    frame_rate_offsets: &[usize],
    lod_scale: Option<f32>,
    lod_field_offset: Option<usize>,
) -> Vec<String> {
    let mut applied = Vec::new();
    for f in fields {
        let label = if f.name.is_empty() {
            format!("+{:#x}", f.offset)
        } else {
            f.name.clone()
        };
        if let Some(v) = f.bool_val
            && let Some(slot) = buf.get_mut(f.offset)
        {
            *slot = u8::from(v);
            applied.push(format!("{label}={v}"));
        } else if let Some(v) = f.u32_val
            && let Some(slot) = buf.get_mut(f.offset..f.offset + 4)
        {
            slot.copy_from_slice(&v.to_le_bytes());
            applied.push(format!("{label}={v}"));
        } else if let Some(v) = f.i32_val
            && let Some(slot) = buf.get_mut(f.offset..f.offset + 4)
        {
            slot.copy_from_slice(&v.to_le_bytes());
            applied.push(format!("{label}={v}"));
        } else if let Some(v) = f.f32_val
            && let Some(slot) = buf.get_mut(f.offset..f.offset + 4)
        {
            slot.copy_from_slice(&v.to_le_bytes());
            applied.push(format!("{label}={v:.2}"));
        }
    }
    if let (Some((w, h)), Some([w_off, h_off])) = (output_res, output_offsets)
        && w_off + 4 <= buf.len()
        && h_off + 4 <= buf.len()
    {
        buf[w_off..w_off + 4].copy_from_slice(&w.to_le_bytes());
        buf[h_off..h_off + 4].copy_from_slice(&h.to_le_bytes());
        applied.push(format!("output={w}x{h}"));
        // Sub-4K output requires the legacy 4K UI overlay layout to match the
        // patched UI memory pool size and prevent UI pool slack assertions.
        if (w, h) != (3840, 2160)
            && let Some([flag_off, lw_off, lh_off]) = legacy_ui_offsets
            && flag_off < buf.len()
            && lw_off + 4 <= buf.len()
            && lh_off + 4 <= buf.len()
        {
            buf[flag_off] = 1;
            buf[lw_off..lw_off + 4].copy_from_slice(&3840u32.to_le_bytes());
            buf[lh_off..lh_off + 4].copy_from_slice(&2160u32.to_le_bytes());
            applied.push("legacy_ui=3840x2160".to_owned());
        }
    }
    if let Some(fps) = frame_rate {
        for &off in frame_rate_offsets {
            if let Some(slot) = buf.get_mut(off..off + 4) {
                slot.copy_from_slice(&fps.to_le_bytes());
            }
        }
        if !frame_rate_offsets.is_empty() {
            applied.push(format!("frame_rate={fps}"));
        }
    }
    if let Some(lod) = lod_scale
        && let Some(off) = lod_field_offset
        && let Some(slot) = buf.get_mut(off..off + 4)
    {
        slot.copy_from_slice(&lod.to_le_bytes());
        applied.push(format!("lod_scale={lod:.2}"));
    }
    applied
}

/// Routes the built-in temporal upscaler mode (`6`) to the FidelityFX/MetalFX
/// path (`7`) whenever the title's upscaler capability mask reports support
/// (`0x40`), enabling MetalFX upscaling and `upscaler_scale` on Series X.
#[cfg(any(windows, test))]
fn map_upscaler_pick_mode(picked: u32, caps: u8) -> u32 {
    if picked == 6 && (caps & 0x40) != 0 {
        7
    } else {
        picked
    }
}

#[cfg(windows)]
struct ActiveState {
    block_size: usize,
    fields: Vec<FieldPatch>,
    output_res: Option<(u32, u32)>,
    output_offsets: Option<[usize; 2]>,
    legacy_ui_offsets: Option<[usize; 3]>,
    frame_rate: Option<u32>,
    frame_rate_offsets: Vec<usize>,
    lod_scale: Option<f32>,
    lod_field_offset: Option<usize>,
}

#[cfg(windows)]
static STATE: OnceLock<ActiveState> = OnceLock::new();
#[cfg(windows)]
static ORIG_PICK_MODE: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static UPSCALER_CAPS_ADDR: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static ORIG_RENDER_SIZE: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static ORIG_SETTINGS_APPLY: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static ORIG_SETTINGS_ASK: AtomicUsize = AtomicUsize::new(0);

#[cfg(windows)]
static UPSCALER_SCALE_BITS: AtomicU32 = AtomicU32::new(0);
#[cfg(windows)]
static TEXTURE_DROP: AtomicU32 = AtomicU32::new(0);
#[cfg(windows)]
static LOD_SCALE_ADDR: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static LOD_WANT_BITS: AtomicU32 = AtomicU32::new(0);

#[cfg(windows)]
static LOGGED_PICK_MODE: AtomicBool = AtomicBool::new(false);
#[cfg(windows)]
static LOGGED_RENDER_SIZE: AtomicBool = AtomicBool::new(false);
#[cfg(windows)]
static LOGGED_SETTINGS_APPLY: AtomicBool = AtomicBool::new(false);
#[cfg(windows)]
static LOGGED_STOCK_BLOCK: AtomicBool = AtomicBool::new(false);
#[cfg(windows)]
static LOGGED_LOD_HOLD: AtomicU8 = AtomicU8::new(0);

#[cfg(windows)]
fn hold_lod_scale_once() {
    let want = LOD_WANT_BITS.load(Ordering::Relaxed);
    let addr = LOD_SCALE_ADDR.load(Ordering::Relaxed);
    if want == 0 || addr == 0 {
        return;
    }
    // SAFETY: `addr` points to a valid `f32` global inside the mapped `.data` section
    // verified by BLAKE3 image hash prior to starting title threads.
    let was = unsafe { (addr as *const u32).read_volatile() };
    if was == want {
        return;
    }
    // SAFETY: Same 32-bit aligned `.data` global written atomically at 32-bit width.
    unsafe { (addr as *mut u32).write_volatile(want) };
    let count = LOGGED_LOD_HOLD.fetch_add(1, Ordering::Relaxed);
    if count < 8 {
        tracing::info!(
            wanted = f32::from_bits(want),
            clobbered = f32::from_bits(was),
            "title-hooks: restored world lod_scale after title overwrite"
        );
    }
}

#[cfg(windows)]
extern "system" fn hook_upscaler_pick_mode() -> u32 {
    type Original = extern "system" fn() -> u32;
    // SAFETY: Stored by `gdk_loader::detour::detour` before patching the target entry.
    let original: Original =
        unsafe { std::mem::transmute(ORIG_PICK_MODE.load(Ordering::Acquire)) };
    let picked = original();
    let caps_addr = UPSCALER_CAPS_ADDR.load(Ordering::Relaxed);
    let caps = if caps_addr != 0 {
        // SAFETY: `caps_addr` points to the verified upscaler capability byte in the mapped image.
        unsafe { (caps_addr as *const u8).read_volatile() }
    } else {
        0
    };
    let answered = map_upscaler_pick_mode(picked, caps);
    if !LOGGED_PICK_MODE.swap(true, Ordering::Relaxed) {
        println!(
            "title-hooks    upscaler pick mode: {picked} -> {answered} (caps={caps:#x})"
        );
    }
    answered
}

#[cfg(windows)]
extern "system" fn hook_fsr_render_size(
    fsr: usize,
    width: *mut i32,
    height: *mut i32,
    out_width: i32,
    out_height: i32,
) -> i32 {
    type Original = extern "system" fn(usize, *mut i32, *mut i32, i32, i32) -> i32;
    // SAFETY: Stored by `gdk_loader::detour::detour` before patching the target entry.
    let original: Original =
        unsafe { std::mem::transmute(ORIG_RENDER_SIZE.load(Ordering::Acquire)) };
    let ret = original(fsr, width, height, out_width, out_height);
    let bits = UPSCALER_SCALE_BITS.load(Ordering::Relaxed);
    if bits == 0 || width.is_null() || height.is_null() || out_width <= 0 || out_height <= 0 {
        return ret;
    }
    let scale = f32::from_bits(bits);
    let (w, h) = grid_render_size(out_width, out_height, scale);
    // SAFETY: `width` and `height` were just written by `original`.
    unsafe {
        width.write(w);
        height.write(h);
    }
    if !LOGGED_RENDER_SIZE.swap(true, Ordering::Relaxed) {
        println!(
            "title-hooks    upscaler render size: {out_width}x{out_height} -> {w}x{h} (scale={scale:.3})"
        );
    }
    h
}

#[cfg(windows)]
extern "system" fn hook_settings_apply(manager: usize, block: *mut u8, flag: u32) -> u64 {
    if !block.is_null()
        && let Some(st) = STATE.get()
    {
        // SAFETY: `block` points to the title's mutable settings struct (`st.block_size` bytes)
        // owned by the calling thread during `settings_apply`.
        let slice = unsafe { std::slice::from_raw_parts_mut(block, st.block_size) };
        // Log the title's unmodified settings block slice (+0x4A0..+0x628) once before
        // applying overrides so presets can be bisected against stock console defaults.
        if !LOGGED_STOCK_BLOCK.swap(true, Ordering::Relaxed) {
            let end = slice.len().min(0x628);
            let words: Vec<String> = (0x4A0..end)
                .step_by(4)
                .map(|off| {
                    let w = u32::from_le_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]]);
                    format!("{off:#x}={w:#x}")
                })
                .collect();
            println!("title-hooks    stock block {}", words.join(" "));
        }
        let summary = apply_fields_to_slice(
            slice,
            &st.fields,
            st.output_res,
            st.output_offsets,
            st.legacy_ui_offsets,
            st.frame_rate,
            &st.frame_rate_offsets,
            st.lod_scale,
            st.lod_field_offset,
        );
        if !LOGGED_SETTINGS_APPLY.swap(true, Ordering::Relaxed) && !summary.is_empty() {
            println!(
                "title-hooks    applied {} graphics overrides ({})",
                summary.len(),
                summary.join(", ")
            );
        }
    }
    hold_lod_scale_once();
    type Original = extern "system" fn(usize, *mut u8, u32) -> u64;
    // SAFETY: Stored by `gdk_loader::detour::detour` before patching the target entry.
    let original: Original =
        unsafe { std::mem::transmute(ORIG_SETTINGS_APPLY.load(Ordering::Acquire)) };
    original(manager, block, flag)
}

#[cfg(windows)]
extern "system" fn hook_settings_needs_update(manager: usize) -> u64 {
    hold_lod_scale_once();
    type Original = extern "system" fn(usize) -> u64;
    // SAFETY: Stored by `gdk_loader::detour::detour` before patching the target entry.
    let original: Original =
        unsafe { std::mem::transmute(ORIG_SETTINGS_ASK.load(Ordering::Acquire)) };
    original(manager)
}

#[cfg(windows)]
extern "system" fn hook_stream_band(
    d2: f32,
    thresholds: *const f32,
    n: u32,
    scale: f32,
) -> u32 {
    let x = d2 * scale;
    let i = if n == 0 || thresholds.is_null() {
        0
    } else {
        // SAFETY: The title passes `n` float thresholds when `n > 0`.
        let list = unsafe { std::slice::from_raw_parts(thresholds, n as usize) };
        list.iter().position(|&t| t > x).unwrap_or(n as usize)
    };
    let band = 3u32.saturating_sub(i as u32);
    band.saturating_sub(TEXTURE_DROP.load(Ordering::Relaxed))
}

/// Loads `MACBOX_TITLE_HOOKS` if set and installs verified runtime detours before
/// title threads start. Safe no-op when unset, set to `0`/`off`, or when the
/// executable hash does not match the profile's `blake3`.
#[cfg(windows)]
pub fn install(
    image_hash_hex: &str,
    image_base: usize,
    image_size: usize,
    series_s: bool,
    spawn_threads: bool,
) {
    let Some(path_os) = std::env::var_os("MACBOX_TITLE_HOOKS") else {
        return;
    };
    let path_str = path_os.to_string_lossy();
    if matches!(path_str.trim(), "" | "0" | "off" | "false") {
        return;
    }
    let preset_env = std::env::var("MACBOX_TITLE_PRESET").ok();
    if preset_env
        .as_deref()
        .is_some_and(|p| matches!(p.trim(), "off" | "0" | "false" | "none"))
    {
        println!("title-hooks    disabled via MACBOX_TITLE_PRESET=off");
        return;
    }
    let path = Path::new(&path_os);
    let bytes = match gdk_gpu::read_file(path) {
        Ok(b) => b,
        Err(e) => {
            tracing::warn!(path = %path.display(), %e, "title-hooks: could not read hook config");
            return;
        }
    };
    let text = match String::from_utf8(bytes) {
        Ok(t) => t,
        Err(e) => {
            tracing::warn!(path = %path.display(), %e, "title-hooks: invalid UTF-8 in hook config");
            return;
        }
    };
    let cfg = match TitleHooksFile::parse_toml(&text) {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(path = %path.display(), %e, "title-hooks: TOML parse error");
            return;
        }
    };
    if !cfg.blake3.trim().eq_ignore_ascii_case(image_hash_hex.trim()) {
        tracing::warn!(
            expected = cfg.blake3,
            actual = image_hash_hex,
            "title-hooks: executable BLAKE3 mismatch, skipping hooks"
        );
        return;
    }

    let preset_name = preset_env
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .or_else(|| cfg.default_preset.clone())
        .unwrap_or_else(|| "perf".to_owned());
    let preset = cfg.presets.get(&preset_name).cloned().unwrap_or_else(|| {
        tracing::warn!(preset = %preset_name, "title-hooks: preset not found in TOML, using empty defaults");
        PresetConfig::default()
    });

    let mut output_res = match std::env::var("MACBOX_OUTPUT_RES") {
        Ok(v) if !v.trim().is_empty() => parse_resolution(&v),
        _ => preset.output_resolution.map(|[w, h]| (w, h)),
    };
    let scale_opt = match std::env::var("MACBOX_UPSCALER_SCALE") {
        Ok(v) if !v.trim().is_empty() => parse_upscaler_scale(&v),
        _ => preset.upscaler_scale.as_deref().and_then(parse_upscaler_scale),
    };
    let frame_rate = std::env::var("MACBOX_FRAME_RATE")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&fps| (15..=240).contains(&fps))
        .or(preset.frame_rate);
    let tex_drop = std::env::var("MACBOX_TEXTURE_DROP")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&d| d <= 3)
        .or(preset.texture_drop)
        .unwrap_or(0);
    let lod_scale = std::env::var("MACBOX_LOD_SCALE")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|&v| (0.1..=4.0).contains(&v))
        .or(preset.lod_scale);

    let mut installed = Vec::new();

    // Patch UI memory pool size whenever output_res differs from stock console size
    // (Series S stock = 1920x1080, Series X stock = 3840x2160) so the title's
    // UI pool slack assertion never trips on custom output sizes.
    if let Some((w, h)) = output_res {
        let is_stock = (series_s && (w, h) == (1920, 1080)) || (!series_s && (w, h) == (3840, 2160));
        if !is_stock {
            let ui_patch = if series_s {
                cfg.ui_pool_series_s.as_ref()
            } else {
                cfg.ui_pool_series_x.as_ref()
            };
            let patched = if let Some(p) = ui_patch
                && p.stock.len() == 5
                && (p.rva as usize) + 5 <= image_size
            {
                let pool_bytes = ui_pool_bytes_for(w, h).to_le_bytes();
                let replacement = [p.stock[0], pool_bytes[0], pool_bytes[1], pool_bytes[2], pool_bytes[3]];
                if gdk_loader::patch_code(image_base as u64, p.rva, &p.stock, &replacement) {
                    installed.push(format!(
                        "ui_pool({}MiB)@{:#x}",
                        ui_pool_bytes_for(w, h) >> 20,
                        p.rva
                    ));
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !patched {
                tracing::warn!(
                    width = w,
                    height = h,
                    "title-hooks: UI pool patch failed or missing; keeping stock output resolution to avoid UI pool assert"
                );
                output_res = None;
            }
        }
    }

    if let Some(scale) = scale_opt {
        UPSCALER_SCALE_BITS.store(scale.to_bits(), Ordering::Relaxed);
    }
    TEXTURE_DROP.store(tex_drop, Ordering::Relaxed);
    if let (Some(lod), Some(rva)) = (lod_scale, cfg.lod_scale_rva)
        && rva + 4 <= image_size
    {
        LOD_SCALE_ADDR.store(image_base + rva, Ordering::Relaxed);
        LOD_WANT_BITS.store(lod.to_bits(), Ordering::Relaxed);
    }

    let _ = STATE.set(ActiveState {
        block_size: cfg.settings_block_size,
        fields: preset.fields,
        output_res,
        output_offsets: cfg.output_size_offsets,
        legacy_ui_offsets: cfg.legacy_ui_offsets,
        frame_rate,
        frame_rate_offsets: cfg.frame_rate_field_offsets,
        lod_scale,
        lod_field_offset: cfg.lod_scale_field_offset,
    });

    if scale_opt.is_some()
        && let Some(site) = &cfg.upscaler_pick_mode
        && let Some(caps_rva) = cfg.upscaler_caps_rva
        && site.rva + site.entry.len() <= image_size
        && caps_rva < image_size
    {
        UPSCALER_CAPS_ADDR.store(image_base + caps_rva, Ordering::Relaxed);
        // SAFETY: Verified by BLAKE3 hash and prologue signature before any title threads run.
        match unsafe {
            gdk_loader::detour::detour(
                image_base,
                image_size,
                image_base + site.rva,
                &site.entry,
                &site.rip_relative,
                hook_upscaler_pick_mode as *const () as usize,
                &ORIG_PICK_MODE,
            )
        } {
            Ok(()) => installed.push(format!("pick_mode@{:#x}", site.rva)),
            Err(e) => tracing::warn!(rva = format_args!("{:#x}", site.rva), %e, "title-hooks: pick_mode detour failed"),
        }
    }

    if scale_opt.is_some()
        && let Some(site) = &cfg.upscaler_render_size
        && site.rva + site.entry.len() <= image_size
    {
        // SAFETY: Verified by BLAKE3 hash and prologue signature before any title threads run.
        match unsafe {
            gdk_loader::detour::detour(
                image_base,
                image_size,
                image_base + site.rva,
                &site.entry,
                &site.rip_relative,
                hook_fsr_render_size as *const () as usize,
                &ORIG_RENDER_SIZE,
            )
        } {
            Ok(()) => installed.push(format!("render_size@{:#x}", site.rva)),
            Err(e) => tracing::warn!(rva = format_args!("{:#x}", site.rva), %e, "title-hooks: render_size detour failed"),
        }
    }

    if let Some(site) = &cfg.settings_apply
        && site.rva + site.entry.len() <= image_size
    {
        // SAFETY: Verified by BLAKE3 hash and prologue signature before any title threads run.
        match unsafe {
            gdk_loader::detour::detour(
                image_base,
                image_size,
                image_base + site.rva,
                &site.entry,
                &site.rip_relative,
                hook_settings_apply as *const () as usize,
                &ORIG_SETTINGS_APPLY,
            )
        } {
            Ok(()) => installed.push(format!("settings_apply@{:#x}", site.rva)),
            Err(e) => tracing::warn!(rva = format_args!("{:#x}", site.rva), %e, "title-hooks: settings_apply detour failed"),
        }
    }

    let mut ask_hooked = false;
    if LOD_WANT_BITS.load(Ordering::Relaxed) != 0
        && let Some(site) = &cfg.settings_needs_update
        && site.rva + site.entry.len() <= image_size
    {
        // SAFETY: Verified by BLAKE3 hash and prologue signature before any title threads run.
        match unsafe {
            gdk_loader::detour::detour(
                image_base,
                image_size,
                image_base + site.rva,
                &site.entry,
                &site.rip_relative,
                hook_settings_needs_update as *const () as usize,
                &ORIG_SETTINGS_ASK,
            )
        } {
            Ok(()) => {
                ask_hooked = true;
                installed.push(format!("lod_hold@{:#x}", site.rva));
            }
            Err(e) => tracing::warn!(rva = format_args!("{:#x}", site.rva), %e, "title-hooks: settings_needs_update detour failed"),
        }
    }
    if LOD_WANT_BITS.load(Ordering::Relaxed) != 0 && !ask_hooked && spawn_threads {
        let _ = std::thread::Builder::new()
            .name("macbox-lod-hold".into())
            .spawn(|| loop {
                hold_lod_scale_once();
                std::thread::sleep(std::time::Duration::from_millis(500));
            });
        installed.push("lod_hold@thread".to_owned());
    }

    if tex_drop > 0
        && let Some(site) = &cfg.stream_band
        && site.rva + site.entry.len() <= image_size
    {
        // SAFETY: Verified by BLAKE3 hash and prologue signature before any title threads run.
        match unsafe {
            gdk_loader::detour::replace(
                image_base,
                image_size,
                image_base + site.rva,
                &site.entry,
                hook_stream_band as *const () as usize,
            )
        } {
            Ok(()) => installed.push(format!("stream_band(-{tex_drop})@{:#x}", site.rva)),
            Err(e) => tracing::warn!(rva = format_args!("{:#x}", site.rva), %e, "title-hooks: stream_band replace failed"),
        }
    }

    if let Some(effects) = cfg.pad_effects
        && crate::pad_effects::install(image_base, image_size, effects)
    {
        installed.push(format!("pad_effects@{:#x}", effects.slot_rva));
    }
    println!(
        "title-hooks    preset={preset_name}, output={:?}, scale={:?}, fps={:?}, tex_drop={tex_drop}, lod={:?}, hooks=[{}]",
        output_res,
        scale_opt,
        frame_rate,
        lod_scale,
        installed.join(", ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_render_size_and_ui_pool_calculations_are_exact() {
        assert_eq!(
            grid_render_size(1280, 720, parse_upscaler_scale("quality").unwrap()),
            (848, 480)
        );
        assert_eq!(
            grid_render_size(1920, 1080, parse_upscaler_scale("performance").unwrap()),
            (960, 544)
        );
        assert_eq!(
            grid_render_size(1664, 936, parse_upscaler_scale("balanced").unwrap()),
            (960, 544)
        );
        assert_eq!(ui_pool_bytes_for(1920, 1080), 0x0520_0000);
        assert_eq!(ui_pool_bytes_for(1280, 720), 0x0480_0000);
        assert_eq!(ui_pool_bytes_for(1664, 936), 0x04E0_0000);
        assert_eq!(parse_resolution("1280x720"), Some((1280, 720)));
        assert!(parse_upscaler_scale("off").is_none());
    }

    #[test]
    fn toml_preset_patches_typed_fields_and_output_size_in_settings_block() {
        let fake_hash = "ab".repeat(32);
        let doc = format!(
            r#"
blake3 = "{fake_hash}"
default_preset = "perf"
settings_block_size = 0x6F8
output_size_offsets = [0x654, 0x658]
legacy_ui_offsets = [0x638, 0x63C, 0x640]
lod_scale_rva = 0x1000
lod_scale_field_offset = 0x524
frame_rate_field_offsets = [0x660, 0x49C]
upscaler_caps_rva = 0x2000

[upscaler_pick_mode]
rva = 0x1800
entry = [0x48, 0x83, 0xEC, 0x28, 0x80, 0x3D, 0x01, 0x02, 0x03, 0x04, 0x00]
rip_relative = [6]

[presets.perf]
output_resolution = [1280, 720]
upscaler_scale = "quality"
frame_rate = 60
texture_drop = 1
lod_scale = 0.65
fields = [
  {{ name = "gi", offset = 0x4A8, i32_val = 0 }},
  {{ name = "motion_blur", offset = 0x56C, bool_val = false }},
  {{ name = "grass_lod", offset = 0x518, f32_val = 0.5 }},
]
"#
        );
        let parsed = TitleHooksFile::parse_toml(&doc).unwrap();
        assert_eq!(parsed.upscaler_caps_rva, Some(0x2000));
        assert_eq!(parsed.upscaler_pick_mode.as_ref().unwrap().rip_relative, vec![6]);
        let p = &parsed.presets["perf"];
        let mut block = vec![0xFFu8; parsed.settings_block_size];
        let applied = apply_fields_to_slice(
            &mut block,
            &p.fields,
            p.output_resolution.map(|[w, h]| (w, h)),
            parsed.output_size_offsets,
            parsed.legacy_ui_offsets,
            p.frame_rate,
            &parsed.frame_rate_field_offsets,
            p.lod_scale,
            parsed.lod_scale_field_offset,
        );
        assert_eq!(applied.len(), 7);
        assert_eq!(u32::from_le_bytes(block[0x654..0x658].try_into().unwrap()), 1280);
        assert_eq!(u32::from_le_bytes(block[0x658..0x65C].try_into().unwrap()), 720);
        assert_eq!(block[0x638], 1);
        assert_eq!(u32::from_le_bytes(block[0x63C..0x640].try_into().unwrap()), 3840);
        assert_eq!(u32::from_le_bytes(block[0x640..0x644].try_into().unwrap()), 2160);
        assert_eq!(i32::from_le_bytes(block[0x4A8..0x4AC].try_into().unwrap()), 0);
        assert_eq!(block[0x56C], 0);
        assert_eq!(f32::from_le_bytes(block[0x518..0x51C].try_into().unwrap()), 0.5);
        assert_eq!(u32::from_le_bytes(block[0x660..0x664].try_into().unwrap()), 60);
        assert_eq!(map_upscaler_pick_mode(6, 0x40), 7);
        assert_eq!(map_upscaler_pick_mode(6, 0x00), 6);
        assert_eq!(map_upscaler_pick_mode(7, 0x40), 7);
    }
}
