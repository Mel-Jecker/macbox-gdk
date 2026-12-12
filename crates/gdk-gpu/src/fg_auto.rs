//! mac: frame generation without the title's upscaler, `MACBOX_FG_AUTO=1`.
//!
//! MetalFX Frame Interpolation (`MACBOX_METALFX_FG=1`) needs the scene's
//! depth and motion vectors. Normally they come from the FidelityFX temporal
//! upscaler the title dispatches; a title that resolves its own TAA never
//! hands them over. This finds them in the title's render passes instead, by
//! target *shape* (size and format), not by pass: the scene depth size is,
//! of the depth targets written together with a colour target of their size,
//! the size with the most draws over the last [`LOCK_WINDOW`] frames (not the
//! largest: UI passes often have a depth target at the output size); per
//! frame, the velocity shape is the two-channel 16-bit colour shape of that
//! size with the most draws in the frame (summed over every pass that writes
//! it, with or without depth), and the depth shape the depth shape of that
//! size with the most draws. A (velocity, depth) shape that is the frame's top
//! one in at least [`LOCK_SHARE_NUM`]/[`LOCK_SHARE_DEN`] of the last
//! [`LOCK_WINDOW`] frames is locked. Each frame then takes one snapshot
//! (`Stream::fg_snapshot`), after the pass that is the last one writing the
//! velocity shape as far as the recent frames tell (the fewest such passes
//! of the last [`VEL_HISTORY`] frames), with the scene depth texture last
//! written; the snapshot runs on the GPU right after that pass, before later
//! passes can reuse aliased memory.
//!
//! Titles that draw their UI into the presented image get pre-UI copies
//! (`Stream::fg_preui`, `MACBOX_FG_AUTO_UI=mask`, the default) of the
//! presented texture around its first render pass since that texture was
//! last presented: one as that pass left it (the scene's upscale or resolve,
//! when a render pass makes it) and one as it was before that pass began
//! (the scene, when a compute pass or a copy made it and the first render
//! pass already draws UI). "First" is per texture and present, not per
//! frame number: the title's frame counter starts the next frame while the
//! last one's passes are still being recorded, so a frame-number boundary can
//! fall between the scene's pass and the UI's. The bridge interpolates the
//! pre-UI images of the copy whose difference to the final image looks like
//! UI and shows the current real frame's pixels wherever its final image
//! differs from that pre-UI image (the UI).
//!
//! It logs (`fg auto:`) the top candidates and every render-target shape
//! with its draws after [`FIRST_REPORT`] frames and then every
//! [`REPORT_EVERY`] frames, so one run identifies the velocity target even
//! when the heuristic misses it. Strictly title-agnostic: shapes and formats
//! only, no hashes.

// Only the Metal command lists (Windows builds) call in; host tests cover
// the heuristic.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};

/// `MTLPixelFormat` values the heuristic looks at.
pub(crate) mod fmt {
    pub(crate) const RG16_UNORM: u64 = 60;
    pub(crate) const RG16_SNORM: u64 = 62;
    pub(crate) const RG16_UINT: u64 = 63;
    pub(crate) const RG16_SINT: u64 = 64;
    pub(crate) const RG16_FLOAT: u64 = 65;
    pub(crate) const RG32_FLOAT: u64 = 105;
    pub(crate) const RGBA16_FLOAT: u64 = 115;
}

/// Frames the lock looks back over.
pub(crate) const LOCK_WINDOW: usize = 30;
/// Frames a relock looks back over.
pub(crate) const RELOCK_WINDOW: usize = 120;
/// The share of the window a shape must top: 4/5.
pub(crate) const LOCK_SHARE_NUM: usize = 4;
pub(crate) const LOCK_SHARE_DEN: usize = 5;
/// Frames whose velocity pass counts predict the last velocity pass.
pub(crate) const VEL_HISTORY: usize = 8;
/// Frames (with render passes) before the first report.
pub(crate) const FIRST_REPORT: u64 = 300;
/// Frames between later reports.
pub(crate) const REPORT_EVERY: u64 = 1800;
/// Most reports per run.
const MAX_REPORTS: u32 = 16;
/// Most `ui pre-ui target` lines per run.
const MAX_PREUI_LINES: u32 = 16;
/// `fg auto: velocity pass viewport` lines at most.
const MAX_VIEWPORT_LINES: u32 = 16;
/// Frames without a pass into a presented texture (by handle) before
/// passes into a texture of the presented shape count as its writers.
const PRESENT_SHAPE_FALLBACK: u64 = 120;

/// Whether `MACBOX_FG_AUTO=1`.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("MACBOX_FG_AUTO")
            .ok()
            .is_some_and(|v| !matches!(v.trim(), "" | "0" | "off" | "false"))
    })
}

/// How UI drawn into the presented image is kept out of interpolation
/// (`MACBOX_FG_AUTO_UI`; the bridge reads the same variable).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UiMode {
    /// Interpolate pre-UI images, show the real frame's UI pixels (default).
    Mask,
    /// Interpolate the final images as they are.
    Off,
    /// Interpolate the final images with zero motion where the previous and
    /// the current final pixel are the same (the bridge alone).
    ZeroMotion,
}

/// Parses `MACBOX_FG_AUTO_UI`.
pub(crate) fn parse_ui_mode(v: Option<&str>) -> UiMode {
    match v.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("off" | "0" | "none") => UiMode::Off,
        Some("zero-motion" | "zero" | "zm") => UiMode::ZeroMotion,
        _ => UiMode::Mask,
    }
}

fn ui_mode() -> UiMode {
    static M: OnceLock<UiMode> = OnceLock::new();
    *M.get_or_init(|| parse_ui_mode(std::env::var("MACBOX_FG_AUTO_UI").ok().as_deref()))
}

/// A render-pass attachment as the heuristic sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Target {
    /// The whole texture's handle (not a view).
    pub(crate) handle: u64,
    pub(crate) w: u32,
    pub(crate) h: u32,
    /// `MTLPixelFormat`.
    pub(crate) fmt: u64,
    /// Level 0 of a single-sample, single-slice 2D texture rendered whole:
    /// a snapshot can read it.
    pub(crate) plain: bool,
}

/// A render pass that ended.
#[derive(Clone, Debug, Default)]
pub(crate) struct Pass {
    pub(crate) colors: Vec<Target>,
    pub(crate) depth: Option<Target>,
    /// The depth clear value when the pass clears depth.
    pub(crate) depth_clear: Option<f32>,
    pub(crate) draws: u32,
    /// The first viewport (x, y, width, height) when the pass ended.
    pub(crate) viewport: Option<[f32; 4]>,
}

/// The snapshot a locked velocity pass ends with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Snap {
    pub(crate) depth: u64,
    pub(crate) motion: u64,
    pub(crate) size: [u32; 2],
    /// Motion vectors to pixels (`MACBOX_FG_AUTO_MV`).
    pub(crate) mv_scale: [f32; 2],
    /// near, far, vertical field of view (degrees), delta time (0: measured).
    pub(crate) camera: [f32; 4],
    /// [`SNAP_DEPTH_REVERSED`], [`SNAP_RESET`], [`SNAP_UNORM_MV`],
    /// [`SNAP_CALIBRATE`].
    pub(crate) flags: u64,
}

/// A pre-UI copy of the presented texture (`Stream::fg_preui`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PreUi {
    pub(crate) texture: u64,
    pub(crate) size: [u32; 2],
    /// [`PREUI_BEFORE`], [`PREUI_BY_SHAPE`].
    pub(crate) flags: u64,
}

/// The copy is of the texture before the pass begins (else after it ends).
pub(crate) const PREUI_BEFORE: u64 = 1;
/// The texture was found by shape, not as a presented one: the bridge pairs
/// the copy with whatever is presented.
pub(crate) const PREUI_BY_SHAPE: u64 = 2;

/// What a pass that ended should be followed by.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Actions {
    pub(crate) snap: Option<Snap>,
    pub(crate) preui: Option<PreUi>,
}

/// Depth is reversed (1 near, 0 far).
pub(crate) const SNAP_DEPTH_REVERSED: u64 = 1;
/// The first snapshot of a (re)locked shape: reset interpolation history
/// (and the bridge's motion calibration).
pub(crate) const SNAP_RESET: u64 = 2;
/// Motion is unsigned normalized: decode `v * 2 - 1` first.
pub(crate) const SNAP_UNORM_MV: u64 = 4;
/// The motion units are unknown (`MACBOX_FG_AUTO_MV` unset): the bridge
/// calibrates them against the presented images and ignores `mv_scale`.
pub(crate) const SNAP_CALIBRATE: u64 = 8;

/// A (colour, depth) shape: sizes and formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub(crate) cw: u32,
    pub(crate) ch: u32,
    pub(crate) cfmt: u64,
    pub(crate) dw: u32,
    pub(crate) dh: u32,
    pub(crate) dfmt: u64,
}

impl std::fmt::Display for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}x{} fmt={} depth={}x{} fmt={}",
            self.cw, self.ch, self.cfmt, self.dw, self.dh, self.dfmt
        )
    }
}

/// 2 for two-channel 16-bit float/unorm/snorm, 1 for other velocity-like
/// formats, `None` for the rest.
pub(crate) fn tier(format: u64) -> Option<u32> {
    match format {
        fmt::RG16_FLOAT | fmt::RG16_UNORM | fmt::RG16_SNORM => Some(2),
        fmt::RG16_UINT | fmt::RG16_SINT | fmt::RG32_FLOAT | fmt::RGBA16_FLOAT => Some(1),
        _ => None,
    }
}

/// Motion-vector units (`MACBOX_FG_AUTO_MV=px|uv|ndc[,-]`; unset: the
/// bridge calibrates them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Units {
    Pixels,
    Uv,
    Ndc,
}

/// Parses `MACBOX_FG_AUTO_MV`: units and whether to negate.
pub(crate) fn parse_units(v: Option<&str>) -> (Units, bool) {
    let v = v.map(str::trim).unwrap_or("");
    let (unit, rest) = v.split_once(',').unwrap_or((v, ""));
    let negate = rest.trim() == "-" || unit.ends_with('-');
    let unit = unit.trim_end_matches('-').trim().to_ascii_lowercase();
    let units = match unit.as_str() {
        "px" | "pixel" | "pixels" => Units::Pixels,
        "ndc" | "clip" => Units::Ndc,
        _ => Units::Uv,
    };
    (units, negate)
}

/// The scale that turns motion in `units` into pixels of a `w` x `h` target.
pub(crate) fn mv_scale(units: Units, negate: bool, w: u32, h: u32) -> [f32; 2] {
    let (w, h) = (w as f32, h as f32);
    let s = match units {
        Units::Pixels => [1.0, 1.0],
        Units::Uv => [w, h],
        // NDC y points up, pixel y down.
        Units::Ndc => [0.5 * w, -0.5 * h],
    };
    if negate { [-s[0], -s[1]] } else { s }
}

/// `MACBOX_FG_AUTO_MV`, when set.
fn env_units() -> Option<(Units, bool)> {
    static U: OnceLock<Option<(Units, bool)>> = OnceLock::new();
    *U.get_or_init(|| {
        let v = std::env::var("MACBOX_FG_AUTO_MV")
            .ok()
            .filter(|v| !v.trim().is_empty())?;
        Some(parse_units(Some(&v)))
    })
}

/// `MACBOX_FG_AUTO_DEPTH_REV=0|1`, used when no depth clear was seen.
fn env_depth_reversed() -> Option<bool> {
    static D: OnceLock<Option<bool>> = OnceLock::new();
    *D.get_or_init(|| {
        match std::env::var("MACBOX_FG_AUTO_DEPTH_REV")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("1") => Some(true),
            Some("0") => Some(false),
            _ => None,
        }
    })
}

#[derive(Default, Clone, Copy)]
struct CandStat {
    frames: u64,
    top: u64,
    draws: u64,
    passes: u64,
    handles: u64,
    last_pass: u32,
    tier: u32,
}

#[derive(Default, Clone, Copy)]
struct TargetStat {
    draws: u64,
    passes: u64,
}

/// A pass of the frame being gathered.
struct Seen {
    colors: Vec<Target>,
    depth: Option<(u32, u32, u64)>,
    draws: u32,
    ordinal: u32,
}

/// What [`Detector::finish_frame`] decided, for logging.
#[derive(Debug, PartialEq)]
pub(crate) enum Event {
    /// Locked a shape that topped `n` of the last [`LOCK_WINDOW`] frames.
    Locked(Key, usize),
    /// Replaced the lock: (old, new, frames of the last [`RELOCK_WINDOW`]).
    Relocked(Key, Key, usize),
    /// The pre-UI copy's target: size, format, pass ordinal, the pass's
    /// draws, whether it was found by handle (else by shape), and whether
    /// the pass has a depth target.
    PreUi(u32, u32, u64, u32, u32, bool, bool),
    /// The snapshotted velocity pass's viewport (x, y, width, height;
    /// `None`: none set) and the velocity target's size.
    Viewport(Option<[i32; 4]>, u32, u32),
}

/// The presented texture's per-frame writers, for the report.
#[derive(Default, Clone, Copy)]
struct UiStat {
    frames: u64,
    passes: u64,
    draws: u64,
    /// First passes since a present, and their draws.
    firsts: u64,
    first_draws: u64,
}

/// The detection state (one per process, [`pass_ended`]).
#[derive(Default)]
pub(crate) struct Detector {
    frame: u64,
    ordinal: u32,
    passes: Vec<Seen>,
    frames_seen: u64,
    win_frames: u64,
    win_first: u64,
    cand: HashMap<Key, CandStat>,
    targets: HashMap<(u32, u32, u64, bool), TargetStat>,
    reports: u32,
    /// The frame's top shape, newest last ([`RELOCK_WINDOW`] at most).
    history: VecDeque<Option<Key>>,
    /// Per frame (newest last, [`LOCK_WINDOW`] at most): draws per depth
    /// size of the passes that write a depth target together with a colour
    /// target of its size. The scene depth size is the one with the most.
    depth_sizes: VecDeque<HashMap<(u32, u32), u64>>,
    /// Per frame (newest last, [`RELOCK_WINDOW`] at most): whether a tier-2
    /// (two-channel 16-bit) shape was written at the scene depth size.
    tier2_frames: VecDeque<bool>,
    /// The scene depth size of the last frame, for the report.
    scene: Option<(u32, u32)>,
    locked: Option<Key>,
    depth_clears: HashMap<u64, f32>,
    reset_next: bool,
    snaps: u64,
    /// Passes writing the locked velocity shape in the last frames.
    vel_hist: VecDeque<u32>,
    vel_count: u32,
    snapped: bool,
    /// The scene depth texture last written (locked depth shape).
    depth_tex: Option<Target>,
    /// The presented textures (handles, newest last) and their shape.
    present_handles: VecDeque<u64>,
    present_shape: Option<(u32, u32, u64)>,
    /// `frames_seen` when a pass last wrote a presented texture by handle.
    present_by_handle_at: u64,
    /// Presented textures (or, by shape, textures of their shape) a pass
    /// with draws wrote since they were last presented (by shape: since the
    /// frame began): the next pass into one is not its first.
    preui_written: Vec<u64>,
    /// What the last `ui pre-ui target` line said (no pass ordinal: it
    /// moves with the frame boundary).
    preui_last: Option<(u32, u32, u64, u32, bool, bool)>,
    preui_lines: u32,
    /// What the last `velocity pass viewport` line said.
    viewport_last: Option<Option<[i32; 4]>>,
    viewport_lines: u32,
    pending: Vec<Event>,
    ui_frame: UiStat,
    ui: UiStat,
}

impl Detector {
    /// The locked shape.
    #[cfg(test)]
    pub(crate) fn locked(&self) -> Option<Key> {
        self.locked
    }

    /// Notes a depth clear of texture `handle` (for the depth direction).
    pub(crate) fn note_depth_clear(&mut self, handle: u64, value: f32) {
        if self.depth_clears.len() > 4096 {
            self.depth_clears.clear();
        }
        self.depth_clears.insert(handle, value);
    }

    /// Notes the texture a present showed.
    pub(crate) fn presented(&mut self, handle: u64, w: u32, h: u32, format: u64) {
        if self.present_shape != Some((w, h, format)) {
            self.present_handles.clear();
            self.preui_written.clear();
            self.present_shape = Some((w, h, format));
        }
        self.preui_written.retain(|&t| t != handle);
        if !self.present_handles.contains(&handle) {
            if self.present_handles.len() >= 4 {
                self.present_handles.pop_front();
            }
            self.present_handles.push_back(handle);
        }
    }

    /// Whether `c` is the presented texture (by handle; by shape when no
    /// pass has written one by handle for a while, as when the title copies
    /// its final image into the presented texture).
    fn is_present(&self, c: &Target) -> Option<bool> {
        let shape = self.present_shape?;
        if !c.plain || (c.w, c.h, c.fmt) != shape {
            return None;
        }
        if self.present_handles.contains(&c.handle) {
            return Some(true);
        }
        (self.frames_seen.saturating_sub(self.present_by_handle_at) > PRESENT_SHAPE_FALLBACK)
            .then_some(false)
    }

    /// Records a pass that ended in `frame`; returns what it should end
    /// with, and what the frame before it decided.
    pub(crate) fn pass_ended(
        &mut self,
        frame: u64,
        pass: &Pass,
    ) -> (Actions, Vec<Event>, Option<String>) {
        let mut report = None;
        if frame != self.frame {
            report = self.finish_frame();
            self.frame = frame;
            self.ordinal = 0;
        }
        self.ordinal += 1;
        if let (Some(d), Some(v)) = (pass.depth, pass.depth_clear) {
            self.note_depth_clear(d.handle, v);
        }
        if pass.draws > 0 && self.passes.len() < 4096 {
            self.passes.push(Seen {
                colors: pass.colors.clone(),
                depth: pass.depth.map(|d| (d.w, d.h, d.fmt)),
                draws: pass.draws,
                ordinal: self.ordinal,
            });
        }
        let actions = Actions {
            snap: self.snap_for(pass),
            preui: self.preui_for(pass),
        };
        (actions, std::mem::take(&mut self.pending), report)
    }

    /// A render pass into `colors` is about to begin: the copy of a
    /// presented texture it is the first to write, as it is before the pass.
    pub(crate) fn pass_begins(&mut self, colors: &[Target]) -> Option<PreUi> {
        if self.locked.is_none() || ui_mode() != UiMode::Mask {
            return None;
        }
        let (c, by_handle) = colors
            .iter()
            .find_map(|c| self.is_present(c).map(|b| (*c, b)))?;
        if self.preui_written.contains(&c.handle) {
            return None;
        }
        Some(PreUi {
            texture: c.handle,
            size: [c.w, c.h],
            flags: PREUI_BEFORE | if by_handle { 0 } else { PREUI_BY_SHAPE },
        })
    }

    fn snap_for(&mut self, pass: &Pass) -> Option<Snap> {
        let key = self.locked?;
        if pass.draws == 0 {
            return None;
        }
        if let Some(d) = pass
            .depth
            .filter(|d| d.plain && (d.w, d.h, d.fmt) == (key.dw, key.dh, key.dfmt))
        {
            self.depth_tex = Some(d);
        }
        let motion = *pass
            .colors
            .iter()
            .find(|c| c.plain && (c.w, c.h, c.fmt) == (key.cw, key.ch, key.cfmt))?;
        self.vel_count += 1;
        let expected = self.vel_hist.iter().copied().min().unwrap_or(1).max(1);
        if self.snapped || self.vel_count < expected {
            return None;
        }
        let depth = self.depth_tex?;
        self.snapped = true;
        let reversed = match self.depth_clears.get(&depth.handle) {
            Some(&v) => v < 0.5,
            None => env_depth_reversed().unwrap_or(true),
        };
        let mut flags = 0;
        if reversed {
            flags |= SNAP_DEPTH_REVERSED;
        }
        if std::mem::take(&mut self.reset_next) {
            flags |= SNAP_RESET;
        }
        if motion.fmt == fmt::RG16_UNORM {
            flags |= SNAP_UNORM_MV;
        }
        let mv_scale = match env_units() {
            Some((units, negate)) => mv_scale(units, negate, motion.w, motion.h),
            None => {
                flags |= SNAP_CALIBRATE;
                [1.0, 1.0]
            }
        };
        self.snaps += 1;
        let vp = pass.viewport.map(|v| v.map(|x| x.round() as i32));
        if self.viewport_last != Some(vp) {
            self.viewport_last = Some(vp);
            if self.viewport_lines < MAX_VIEWPORT_LINES {
                self.viewport_lines += 1;
                self.pending.push(Event::Viewport(vp, motion.w, motion.h));
            }
        }
        Some(Snap {
            depth: depth.handle,
            motion: motion.handle,
            size: [motion.w, motion.h],
            mv_scale,
            camera: [0.1, 1000.0, 60.0, 0.0],
            flags,
        })
    }

    fn preui_for(&mut self, pass: &Pass) -> Option<PreUi> {
        if pass.draws == 0 {
            return None;
        }
        let (c, by_handle) = pass
            .colors
            .iter()
            .find_map(|c| self.is_present(c).map(|b| (*c, b)))?;
        if by_handle {
            self.present_by_handle_at = self.frames_seen;
        }
        self.ui_frame.passes += 1;
        self.ui_frame.draws += u64::from(pass.draws);
        if self.preui_written.contains(&c.handle) {
            return None;
        }
        if self.preui_written.len() >= 64 {
            self.preui_written.remove(0);
        }
        self.preui_written.push(c.handle);
        self.ui_frame.firsts += 1;
        self.ui_frame.first_draws += u64::from(pass.draws);
        if self.locked.is_none() || ui_mode() != UiMode::Mask {
            return None;
        }
        let depth = pass.depth.is_some();
        let now = (c.w, c.h, c.fmt, pass.draws, by_handle, depth);
        if self.preui_last != Some(now) {
            self.preui_last = Some(now);
            if self.preui_lines < MAX_PREUI_LINES {
                self.preui_lines += 1;
                self.pending.push(Event::PreUi(
                    c.w,
                    c.h,
                    c.fmt,
                    self.ordinal,
                    pass.draws,
                    by_handle,
                    depth,
                ));
            }
        }
        Some(PreUi {
            texture: c.handle,
            size: [c.w, c.h],
            flags: if by_handle { 0 } else { PREUI_BY_SHAPE },
        })
    }

    /// Snapshots handed out so far.
    pub(crate) fn snaps(&self) -> u64 {
        self.snaps
    }

    /// Where the depth direction of the locked shape's snapshots comes from.
    pub(crate) fn depth_source(&self, handle: u64) -> &'static str {
        if self.depth_clears.contains_key(&handle) {
            "clear"
        } else if env_depth_reversed().is_some() {
            "env"
        } else {
            "default"
        }
    }

    /// The shape topping most of the last `window` frames, and in how many.
    fn top_of(&self, window: usize) -> Option<(Key, usize)> {
        let mut n: HashMap<Key, usize> = HashMap::new();
        for k in self.history.iter().rev().take(window).flatten() {
            *n.entry(*k).or_default() += 1;
        }
        n.into_iter()
            .max_by_key(|&(k, c)| (c, std::cmp::Reverse((k.cfmt, k.cw, k.dfmt))))
    }

    /// Scores the frame gathered so far; queues lock decisions and returns
    /// a report when one is due.
    pub(crate) fn finish_frame(&mut self) -> Option<String> {
        // The velocity passes of the frame that ended predict the next.
        if self.locked.is_some() {
            if self.vel_count > 0 {
                if self.vel_hist.len() >= VEL_HISTORY {
                    self.vel_hist.pop_front();
                }
                self.vel_hist.push_back(self.vel_count);
            }
            self.vel_count = 0;
            self.snapped = false;
        }
        // Textures of the presented shape that are not presented ones are
        // never presented: their first pass is the frame's.
        let shown = &self.present_handles;
        self.preui_written.retain(|t| shown.contains(t));
        let ui = std::mem::take(&mut self.ui_frame);
        if ui.passes > 0 {
            self.ui.frames += 1;
            self.ui.passes += ui.passes;
            self.ui.draws += ui.draws;
            self.ui.firsts += ui.firsts;
            self.ui.first_draws += ui.first_draws;
        }
        let passes = std::mem::take(&mut self.passes);
        if passes.is_empty() {
            return None;
        }
        self.frames_seen += 1;
        if self.win_frames == 0 {
            self.win_first = self.frames_seen;
        }
        self.win_frames += 1;
        for p in &passes {
            for c in &p.colors {
                let t = self.targets.entry((c.w, c.h, c.fmt, false)).or_default();
                t.draws += u64::from(p.draws);
                t.passes += 1;
            }
            if let Some((w, h, f)) = p.depth {
                let t = self.targets.entry((w, h, f, true)).or_default();
                t.draws += u64::from(p.draws);
                t.passes += 1;
            }
        }
        // The scene depth size: of the depth targets written together with
        // a colour target of their size (depth-only passes such as shadow
        // maps do not count), the size with the most draws over the last
        // frames. Not the frame's largest: UI passes often have a depth target
        // at the output size, larger than the scene's.
        let mut sizes: HashMap<(u32, u32), u64> = HashMap::new();
        for p in &passes {
            if let Some((w, h, _)) = p
                .depth
                .filter(|&(w, h, _)| p.colors.iter().any(|c| (c.w, c.h) == (w, h)))
            {
                *sizes.entry((w, h)).or_default() += u64::from(p.draws);
            }
        }
        if self.depth_sizes.len() >= LOCK_WINDOW {
            self.depth_sizes.pop_front();
        }
        self.depth_sizes.push_back(sizes);
        let mut total: HashMap<(u32, u32), u64> = HashMap::new();
        for f in &self.depth_sizes {
            for (&k, &d) in f {
                *total.entry(k).or_default() += d;
            }
        }
        let largest = total
            .into_iter()
            .max_by_key(|&((w, h), d)| (d, u64::from(w) * u64::from(h)))
            .map(|(k, _)| k);
        self.scene = largest;
        let mut winner = None;
        if let Some((lw, lh)) = largest {
            // Depth shapes of the scene size by draws.
            let mut depths: HashMap<u64, u64> = HashMap::new();
            // Velocity-like colour shapes of the scene size: draws, passes,
            // last pass, distinct textures.
            let mut colors: HashMap<u64, (u64, u64, u32, Vec<u64>)> = HashMap::new();
            for p in &passes {
                if let Some((_, _, f)) = p.depth.filter(|&(w, h, _)| (w, h) == (lw, lh)) {
                    *depths.entry(f).or_default() += u64::from(p.draws);
                }
                for c in &p.colors {
                    if (c.w, c.h) != (lw, lh) || tier(c.fmt).is_none() {
                        continue;
                    }
                    let e = colors.entry(c.fmt).or_default();
                    e.0 += u64::from(p.draws);
                    e.1 += 1;
                    e.2 = p.ordinal;
                    if !e.3.contains(&c.handle) {
                        e.3.push(c.handle);
                    }
                }
            }
            if let Some((&dfmt, _)) = depths
                .iter()
                .max_by_key(|&(&f, &d)| (d, std::cmp::Reverse(f)))
            {
                let mut best: Option<(Key, (u32, u64))> = None;
                for (&cfmt, &(draws, passes_n, last, ref handles)) in &colors {
                    let t = tier(cfmt).unwrap_or(0);
                    let key = Key {
                        cw: lw,
                        ch: lh,
                        cfmt,
                        dw: lw,
                        dh: lh,
                        dfmt,
                    };
                    let c = self.cand.entry(key).or_default();
                    c.frames += 1;
                    c.draws += draws;
                    c.passes += passes_n;
                    c.handles += handles.len() as u64;
                    c.last_pass = last;
                    c.tier = t;
                    let score = (t, draws);
                    if best.is_none_or(|(bk, bs)| score > bs || (score == bs && cfmt < bk.cfmt)) {
                        best = Some((key, score));
                    }
                }
                winner = best.map(|(k, _)| k);
            }
        }
        // A fallback format (tier 1) never tops a frame while a two-channel
        // 16-bit shape was written at the scene size in recent frames: that
        // frame simply did without it.
        let tier2 = winner.is_some_and(|k| tier(k.cfmt) == Some(2));
        if self.tier2_frames.len() >= RELOCK_WINDOW {
            self.tier2_frames.pop_front();
        }
        self.tier2_frames.push_back(tier2);
        if !tier2 && self.tier2_frames.iter().any(|&t| t) {
            winner = None;
        }
        if let Some(k) = winner {
            self.cand.entry(k).or_default().top += 1;
        }
        if self.history.len() >= RELOCK_WINDOW {
            self.history.pop_front();
        }
        self.history.push_back(winner);
        let share = |n: usize, window: usize| n * LOCK_SHARE_DEN >= window * LOCK_SHARE_NUM;
        match self.locked {
            None if self.history.len() >= LOCK_WINDOW => {
                if let Some((k, n)) = self
                    .top_of(LOCK_WINDOW)
                    .filter(|&(_, n)| share(n, LOCK_WINDOW))
                {
                    self.lock(k);
                    self.pending.push(Event::Locked(k, n));
                }
            }
            Some(l) if self.history.len() >= RELOCK_WINDOW => {
                if let Some((k, n)) = self
                    .top_of(RELOCK_WINDOW)
                    .filter(|&(k, n)| k != l && share(n, RELOCK_WINDOW))
                {
                    self.lock(k);
                    self.pending.push(Event::Relocked(l, k, n));
                }
            }
            _ => {}
        }
        let due = self.frames_seen == FIRST_REPORT
            || (self.frames_seen > FIRST_REPORT
                && (self.frames_seen - FIRST_REPORT).is_multiple_of(REPORT_EVERY));
        (due && self.reports < MAX_REPORTS).then(|| {
            self.reports += 1;
            let r = self.report();
            self.cand.clear();
            self.targets.clear();
            self.ui = UiStat::default();
            self.win_frames = 0;
            r
        })
    }

    fn lock(&mut self, k: Key) {
        self.locked = Some(k);
        self.reset_next = true;
        self.vel_hist.clear();
        self.vel_count = 0;
        self.snapped = false;
        self.depth_tex = None;
    }

    /// The report over the frames since the last one.
    fn report(&self) -> String {
        use std::fmt::Write;
        let n = self.win_frames.max(1);
        let mut s = String::new();
        let _ = writeln!(
            s,
            "fg auto: report {} over frames {}..{} ({} frames), locked: {}",
            self.reports,
            self.win_first,
            self.frames_seen,
            self.win_frames,
            self.locked
                .map_or_else(|| "none".to_string(), |k| k.to_string())
        );
        if let Some((w, h)) = self.scene {
            let mut total: HashMap<(u32, u32), u64> = HashMap::new();
            for f in &self.depth_sizes {
                for (&k, &d) in f {
                    *total.entry(k).or_default() += d;
                }
            }
            let mut top: Vec<_> = total.into_iter().collect();
            top.sort_by_key(|&((w, h), d)| (std::cmp::Reverse(d), w, h));
            let n = self.depth_sizes.len().max(1) as u64;
            let list: Vec<String> = top
                .iter()
                .take(4)
                .map(|&((w, h), d)| format!("{w}x{h}={}", d / n))
                .collect();
            let _ = writeln!(
                s,
                "fg auto: scene depth size {w}x{h} (draws/frame with a same-size colour target, last {} frames: {})",
                self.depth_sizes.len(),
                list.join(" ")
            );
        }
        if self.locked.is_some() {
            let _ = writeln!(
                s,
                "fg auto: locked velocity passes/frame (last {}): {:?}, snapshots so far {}",
                VEL_HISTORY, self.vel_hist, self.snaps
            );
        }
        let mut cands: Vec<_> = self.cand.iter().collect();
        cands.sort_by_key(|(k, c)| {
            (
                std::cmp::Reverse(c.top),
                std::cmp::Reverse(c.tier),
                std::cmp::Reverse(c.draws),
                k.cfmt,
                k.cw,
            )
        });
        if cands.is_empty() {
            let _ = writeln!(
                s,
                "fg auto: no candidate (no velocity-like colour target at the scene depth size)"
            );
        }
        for (k, c) in cands.iter().take(5) {
            let f = c.frames.max(1);
            let _ = writeln!(
                s,
                "fg auto: candidate {}x{} fmt={} draws={} passes={:.1} textures={:.1} depth={}x{} fmt={} last pass#={} frames={} top={} ({}%) tier={}",
                k.cw,
                k.ch,
                k.cfmt,
                c.draws / f,
                c.passes as f64 / f as f64,
                c.handles as f64 / f as f64,
                k.dw,
                k.dh,
                k.dfmt,
                c.last_pass,
                c.frames,
                c.top,
                c.top * 100 / n,
                c.tier
            );
        }
        if let Some((w, h, f)) = self.present_shape {
            let u = self.ui;
            let uf = u.frames.max(1);
            let _ = writeln!(
                s,
                "fg auto: ui presented {}x{} fmt={} ({} textures) written in {} frames: passes/frame={:.1} draws/frame={:.1} first writers since a present/frame={:.2} their draws={:.1} (by {})",
                w,
                h,
                f,
                self.present_handles.len(),
                u.frames,
                u.passes as f64 / uf as f64,
                u.draws as f64 / uf as f64,
                u.firsts as f64 / uf as f64,
                u.first_draws as f64 / u.firsts.max(1) as f64,
                if self.frames_seen.saturating_sub(self.present_by_handle_at)
                    > PRESENT_SHAPE_FALLBACK
                {
                    "shape"
                } else {
                    "handle"
                }
            );
        }
        let mut targets: Vec<_> = self.targets.iter().collect();
        targets.sort_by_key(|((w, h, f, d), t)| (std::cmp::Reverse(t.draws), *w, *h, *f, *d));
        for ((w, h, f, d), t) in targets.iter().take(15) {
            let _ = writeln!(
                s,
                "fg auto: target {}x{} fmt={} {} draws/frame={} passes/frame={:.1}",
                w,
                h,
                f,
                if *d { "depth" } else { "color" },
                t.draws / n,
                t.passes as f64 / n as f64
            );
        }
        s.pop();
        s
    }
}

static DETECTOR: Mutex<Option<Detector>> = Mutex::new(None);

/// Notes a depth clear outside a render pass the detector sees.
pub(crate) fn note_depth_clear(handle: u64, value: f32) {
    let mut d = DETECTOR.lock().unwrap_or_else(|e| e.into_inner());
    d.get_or_insert_with(Detector::default)
        .note_depth_clear(handle, value);
}

/// Notes the texture a present showed (`MTLPixelFormat` `format`).
pub(crate) fn presented(handle: u64, w: u32, h: u32, format: u64) {
    let mut d = DETECTOR.lock().unwrap_or_else(|e| e.into_inner());
    d.get_or_insert_with(Detector::default)
        .presented(handle, w, h, format);
}

/// A render pass into `colors` is about to begin: the pre-UI copy to take
/// before it, if any.
pub(crate) fn pass_begins(colors: &[Target]) -> Option<PreUi> {
    let mut d = DETECTOR.lock().unwrap_or_else(|e| e.into_inner());
    d.get_or_insert_with(Detector::default).pass_begins(colors)
}

/// Records a pass that ended while frame `frame` was recorded; returns the
/// commands to append after it.
pub(crate) fn pass_ended(frame: u64, pass: &Pass) -> Actions {
    let mut d = DETECTOR.lock().unwrap_or_else(|e| e.into_inner());
    let d = d.get_or_insert_with(Detector::default);
    let (actions, events, report) = d.pass_ended(frame, pass);
    if let Some(r) = report {
        for line in r.lines() {
            tracing::info!("{line}");
        }
    }
    for e in events {
        match e {
            Event::Locked(k, n) => {
                tracing::info!("fg auto: locked {k} (top in {n} of the last {LOCK_WINDOW} frames)");
            }
            Event::Relocked(old, k, n) => {
                tracing::info!(
                    "fg auto: relocked {k} (was {old}; top in {n} of the last {RELOCK_WINDOW} frames)"
                );
            }
            Event::Viewport(vp, w, h) => match vp {
                Some([x, y, vw, vh]) if (x, y, vw, vh) == (0, 0, w as i32, h as i32) => {
                    tracing::info!("fg auto: velocity pass viewport {x},{y} {vw}x{vh} of {w}x{h} (the whole target; logged again on change)");
                }
                Some([x, y, vw, vh]) => {
                    tracing::info!(
                        "fg auto: velocity pass viewport {x},{y} {vw}x{vh} of {w}x{h} (part of the target: interpolation maps the whole target onto the presented image; logged again on change)"
                    );
                }
                None => tracing::info!("fg auto: velocity pass viewport unset ({w}x{h} target)"),
            },
            Event::PreUi(w, h, f, pass, draws, by_handle, depth) => {
                tracing::info!(
                    "fg auto: ui pre-ui target {w}x{h} fmt={f} (first writer since its last present: {draws} draws, {} depth target, by {}, pass#={pass} of the frame; copied before and after it; logged again on change)",
                    if depth { "with a" } else { "no" },
                    if by_handle { "handle" } else { "shape" }
                );
            }
        }
    }
    if let Some(s) = actions.snap
        && d.snaps() == 1
    {
        let units = match env_units() {
            Some((u, neg)) => format!("{u:?}{} (MACBOX_FG_AUTO_MV)", if neg { ",-" } else { "" }),
            None => "calibrated by the bridge".to_string(),
        };
        tracing::info!(
            "fg auto: first snapshot {}x{} depth_rev={} ({}) mv={} scale={:.1},{:.1} unorm={} ui={:?} (MACBOX_METALFX_FG_MV_SCALE overrides the scale)",
            s.size[0],
            s.size[1],
            s.flags & SNAP_DEPTH_REVERSED != 0,
            d.depth_source(s.depth),
            units,
            s.mv_scale[0],
            s.mv_scale[1],
            s.flags & SNAP_UNORM_MV != 0,
            ui_mode()
        );
    }
    actions
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(handle: u64, w: u32, h: u32, fmt: u64) -> Target {
        Target {
            handle,
            w,
            h,
            fmt,
            plain: true,
        }
    }

    /// A synthetic deferred frame: velocity written in several passes,
    /// mostly without depth; a G-buffer pass with depth and RGBA16F; UI
    /// passes into the presented texture.
    fn frame(d: &mut Detector, f: u64, with_velocity: bool) -> Vec<Actions> {
        let shadow = Pass {
            colors: vec![],
            depth: Some(t(1, 4096, 4096, 252)),
            depth_clear: Some(1.0),
            draws: 400,
            viewport: None,
        };
        let gbuf = Pass {
            colors: vec![t(2, 2560, 1440, 70), t(4, 2560, 1440, fmt::RGBA16_FLOAT)],
            depth: Some(t(5, 2560, 1440, 260)),
            depth_clear: Some(0.0),
            draws: 900,
            viewport: None,
        };
        let vel_a = Pass {
            colors: vec![t(3, 2560, 1440, fmt::RG16_FLOAT)],
            depth: None,
            depth_clear: None,
            draws: 300,
            viewport: None,
        };
        let vel_b = Pass {
            colors: vec![t(3, 2560, 1440, fmt::RG16_FLOAT)],
            depth: Some(t(5, 2560, 1440, 260)),
            depth_clear: None,
            draws: 200,
            viewport: None,
        };
        let resolve = Pass {
            colors: vec![t(6, 3840, 2160, 70)],
            depth: None,
            depth_clear: None,
            draws: 1,
            viewport: None,
        };
        let ui = Pass {
            colors: vec![t(6, 3840, 2160, 70)],
            depth: None,
            depth_clear: None,
            draws: 4,
            viewport: None,
        };
        let mut out = vec![d.pass_ended(f, &shadow).0, d.pass_ended(f, &gbuf).0];
        if with_velocity {
            out.push(d.pass_ended(f, &vel_a).0);
            out.push(d.pass_ended(f, &vel_b).0);
        }
        out.push(d.pass_ended(f, &resolve).0);
        out.push(d.pass_ended(f, &ui).0);
        d.presented(6, 3840, 2160, 70);
        out
    }

    #[test]
    fn locks_by_shape_and_snaps_once_after_the_last_velocity_pass() {
        let mut d = Detector::default();
        d.presented(6, 3840, 2160, 70);
        let mut f = 0;
        // 30 frames, 4 of them without velocity: 26 of 30 is enough.
        for i in 0..LOCK_WINDOW as u64 {
            f += 1;
            let s = frame(&mut d, f, i % 8 != 3);
            assert!(s.iter().all(|a| a.snap.is_none() && a.preui.is_none()));
        }
        assert!(d.locked().is_none());
        // The next frame finishes the 30th and locks.
        f += 1;
        let s = frame(&mut d, f, true);
        let k = d.locked().expect("locked");
        assert_eq!(
            (k.cw, k.ch, k.cfmt, k.dfmt),
            (2560, 1440, fmt::RG16_FLOAT, 260)
        );
        // No history yet: the first velocity pass snapshots.
        let snaps: Vec<_> = s.iter().filter_map(|a| a.snap).collect();
        assert_eq!(snaps.len(), 1);
        assert_eq!(
            (snaps[0].depth, snaps[0].motion, snaps[0].size),
            (5, 3, [2560, 1440])
        );
        assert_ne!(snaps[0].flags & SNAP_DEPTH_REVERSED, 0);
        assert_ne!(snaps[0].flags & SNAP_RESET, 0);
        assert_ne!(snaps[0].flags & SNAP_CALIBRATE, 0);
        // The pre-UI copy after the resolve, not after the UI pass.
        assert_eq!(
            s[4].preui,
            Some(PreUi {
                texture: 6,
                size: [3840, 2160],
                flags: 0
            })
        );
        assert!(s[5].preui.is_none());
        // Before the resolve begins, a copy of the texture as it is.
        let pre = d.pass_begins(&[t(6, 3840, 2160, 70)]).expect("written since the present");
        assert!(pre.flags & PREUI_BEFORE != 0);
        // Later frames: once, after the second (last) velocity pass.
        f += 1;
        let s = frame(&mut d, f, true);
        assert!(s[2].snap.is_none());
        let snap = s[3].snap.expect("after the last velocity pass");
        assert_eq!(snap.flags & SNAP_RESET, 0);
        assert!(d.pending.is_empty());
    }

    /// A synthetic frame with UI passes that carry an output-size depth
    /// target (larger than the scene's), a tall shadow atlas, velocity in
    /// passes without depth, RGBA16F in the G-buffer pass with depth, and
    /// frames without velocity. Locks RG16F at the scene size, never
    /// RGBA16F.
    #[test]
    fn output_size_ui_depth_does_not_hide_the_scene() {
        let mut d = Detector::default();
        d.presented(6, 3840, 2160, 70);
        let shadow = Pass { colors: vec![], depth: Some(t(1, 2048, 8192, 250)), depth_clear: Some(1.0), draws: 600, viewport: None };
        let gbuf = Pass {
            colors: vec![t(2, 2560, 1440, 70), t(4, 2560, 1440, fmt::RGBA16_FLOAT)],
            depth: Some(t(5, 2560, 1440, 260)),
            depth_clear: Some(0.0),
            draws: 1800,
            viewport: None,
        };
        let vel = Pass { colors: vec![t(3, 2560, 1440, fmt::RG16_FLOAT)], depth: None, depth_clear: None, draws: 100, viewport: None };
        let resolve = Pass { colors: vec![t(6, 3840, 2160, 70)], depth: None, depth_clear: None, draws: 1, viewport: None };
        let ui = Pass {
            colors: vec![t(6, 3840, 2160, 70)],
            depth: Some(t(7, 3840, 2160, 260)),
            depth_clear: Some(0.0),
            draws: 4,
            viewport: None,
        };
        let mut f = 0;
        let mut snaps = 0;
        for i in 0..(LOCK_WINDOW as u64 + 10) {
            f += 1;
            let mut passes = vec![&shadow, &gbuf];
            // Velocity in 9 of 10 frames, in up to 12 passes.
            if i % 10 != 4 {
                for _ in 0..(1 + i % 12) {
                    passes.push(&vel);
                }
            }
            passes.push(&resolve);
            passes.push(&ui);
            for p in passes {
                snaps += usize::from(d.pass_ended(f, p).0.snap.is_some());
            }
        }
        let k = d.locked().expect("locked");
        assert_eq!((k.cw, k.ch, k.cfmt, k.dw, k.dh, k.dfmt), (2560, 1440, fmt::RG16_FLOAT, 2560, 1440, 260));
        assert!(snaps > 0);
        assert_eq!(d.scene, Some((2560, 1440)));
    }

    /// The title's frame counter moves on between the presented texture's
    /// first pass and its UI pass: the copy still follows the first pass
    /// since the present, never the UI pass.
    #[test]
    fn the_first_writer_is_per_present_not_per_frame_number() {
        let mut d = Detector::default();
        d.presented(6, 3840, 2160, 70);
        let vel = Pass {
            colors: vec![t(3, 2560, 1440, fmt::RG16_FLOAT)],
            depth: Some(t(5, 2560, 1440, 260)),
            depth_clear: Some(0.0),
            draws: 300,
            viewport: None,
        };
        let resolve = Pass { colors: vec![t(6, 3840, 2160, 70)], depth: None, depth_clear: None, draws: 1, viewport: None };
        let ui = Pass { colors: vec![t(6, 3840, 2160, 70)], depth: Some(t(7, 3840, 2160, 260)), depth_clear: None, draws: 1, viewport: None };
        let mut f = 0;
        for _ in 0..=LOCK_WINDOW {
            f += 1;
            d.pass_ended(f, &vel);
            d.pass_ended(f, &resolve);
            d.pass_ended(f, &ui);
            d.presented(6, 3840, 2160, 70);
        }
        assert!(d.locked().is_some());
        for _ in 0..4 {
            f += 1;
            d.pass_ended(f, &vel);
            assert!(d.pass_begins(&resolve.colors).is_some_and(|p| p.flags == PREUI_BEFORE));
            assert!(d.pass_ended(f, &resolve).0.preui.is_some_and(|p| p.flags == 0));
            // The next frame begins here.
            f += 1;
            assert!(d.pass_begins(&ui.colors).is_none());
            assert!(d.pass_ended(f, &ui).0.preui.is_none());
            d.presented(6, 3840, 2160, 70);
        }
    }

    #[test]
    fn needs_four_fifths_of_the_window() {
        let mut d = Detector::default();
        let mut f = 0;
        for i in 0..(3 * LOCK_WINDOW) as u64 {
            f += 1;
            // Velocity in only 2 of 3 frames.
            frame(&mut d, f, i % 3 != 0);
        }
        assert!(d.locked().is_none());
    }

    #[test]
    fn most_drawn_depth_size_decides() {
        let mut d = Detector::default();
        // Larger, with a velocity-like colour target too, but few draws.
        let small = Pass {
            colors: vec![t(10, 3840, 2160, fmt::RG16_FLOAT)],
            depth: Some(t(11, 3840, 2160, 252)),
            depth_clear: None,
            draws: 10,
            viewport: None,
        };
        let big = Pass {
            colors: vec![t(12, 1280, 720, fmt::RG16_UNORM)],
            depth: Some(t(13, 1280, 720, 252)),
            depth_clear: Some(1.0),
            draws: 500,
            viewport: None,
        };
        for f in 1..=(LOCK_WINDOW as u64 + 1) {
            d.pass_ended(f, &small);
            d.pass_ended(f, &big);
        }
        let k = d.locked().expect("locked");
        assert_eq!((k.cw, k.cfmt), (1280, fmt::RG16_UNORM));
        // Frame LOCK_WINDOW + 1 snapshotted already; the next one again.
        let (a, _, _) = d.pass_ended(LOCK_WINDOW as u64 + 2, &big);
        let s = a.snap.expect("snap");
        assert_eq!(s.flags & SNAP_DEPTH_REVERSED, 0);
        assert_ne!(s.flags & SNAP_UNORM_MV, 0);
    }

    #[test]
    fn relocks_when_another_shape_tops_the_long_window() {
        let mut d = Detector::default();
        let a = Pass {
            colors: vec![t(1, 1280, 720, fmt::RG16_FLOAT)],
            depth: Some(t(2, 1280, 720, 252)),
            depth_clear: None,
            draws: 10,
            viewport: None,
        };
        let b = Pass {
            colors: vec![t(3, 1280, 720, fmt::RG16_SNORM)],
            depth: Some(t(2, 1280, 720, 252)),
            depth_clear: None,
            draws: 50,
            viewport: None,
        };
        let mut f = 0;
        for _ in 0..=LOCK_WINDOW {
            f += 1;
            d.pass_ended(f, &a);
        }
        assert_eq!(d.locked().map(|k| k.cfmt), Some(fmt::RG16_FLOAT));
        for _ in 0..RELOCK_WINDOW {
            f += 1;
            d.pass_ended(f, &a);
            d.pass_ended(f, &b);
        }
        assert_eq!(d.locked().map(|k| k.cfmt), Some(fmt::RG16_SNORM));
    }

    #[test]
    fn report_lists_candidates_and_targets() {
        let mut d = Detector::default();
        let mut text = None;
        for f in 1..=(FIRST_REPORT + 1) {
            let pass = Pass {
                colors: vec![t(3, 1280, 720, fmt::RG16_FLOAT), t(4, 1280, 720, 115)],
                depth: Some(t(5, 1280, 720, 260)),
                depth_clear: None,
                draws: 100,
                viewport: None,
            };
            let (_, _, r) = d.pass_ended(f, &pass);
            if r.is_some() {
                text = r;
            }
        }
        let text = text.expect("a report at the first report frame");
        assert!(
            text.contains("fg auto: candidate 1280x720 fmt=65 draws=100 passes=1.0 textures=1.0 depth=1280x720 fmt=260 last pass#=1"),
            "{text}"
        );
        assert!(
            text.contains("fg auto: target 1280x720 fmt=115 color draws/frame=100"),
            "{text}"
        );
    }

    #[test]
    fn units_parse_and_scale() {
        assert_eq!(parse_units(None), (Units::Uv, false));
        assert_eq!(parse_units(Some("px")), (Units::Pixels, false));
        assert_eq!(parse_units(Some("ndc,-")), (Units::Ndc, true));
        assert_eq!(parse_units(Some("uv-")), (Units::Uv, true));
        assert_eq!(mv_scale(Units::Uv, false, 100, 50), [100.0, 50.0]);
        assert_eq!(mv_scale(Units::Ndc, true, 100, 50), [-50.0, 25.0]);
        assert_eq!(mv_scale(Units::Pixels, true, 100, 50), [-1.0, -1.0]);
        assert_eq!(parse_ui_mode(None), UiMode::Mask);
        assert_eq!(parse_ui_mode(Some("zero-motion")), UiMode::ZeroMotion);
        assert_eq!(parse_ui_mode(Some("off")), UiMode::Off);
    }
}
