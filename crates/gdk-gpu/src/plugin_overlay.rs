//! Thread-safe RGBA8 overlay compositor for user-supplied MacBox plugins.
//!
//! Plugins draw into their own logical layer using either lightweight
//! immediate primitives ([`draw_rect`], [`draw_text`]) or full CPU-rasterized
//! RGBA8 surfaces ([`blit_rgba`], e.g. from Dear ImGui) and publish frames
//! atomically with [`commit`]. When no plugin has registered an overlay,
//! [`is_active`] is a single relaxed atomic load and adds zero cost to present.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Maximum supported overlay canvas dimension (bounds memory usage cleanly).
const MAX_DIM: u32 = 4096;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);
static DRAWABLE_W: AtomicU32 = AtomicU32::new(1280);
static DRAWABLE_H: AtomicU32 = AtomicU32::new(720);

#[derive(Clone, Debug)]
enum Op {
    Rect { x: f32, y: f32, w: f32, h: f32, rgba: u32 },
    Text { x: f32, y: f32, text: String, rgba: u32, scale: f32 },
    Blit { w: u32, h: u32, pixels: Vec<u8> },
}

#[derive(Default)]
struct Layer {
    _name: String,
    staging: Vec<Op>,
    committed: Vec<Op>,
}

#[derive(Default)]
struct State {
    layers: BTreeMap<u64, Layer>,
    generation: u64,
    canvas_w: u32,
    canvas_h: u32,
    canvas_gen: u64,
    canvas: Vec<u8>,
}

fn state() -> &'static Mutex<State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(State::default()))
}

/// Fast-path check called on every Metal present.
#[inline]
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Updates the current window/drawable size reported to plugins.
pub fn set_drawable_size(w: u32, h: u32) {
    if w > 0 && h > 0 {
        DRAWABLE_W.store(w.min(MAX_DIM), Ordering::Relaxed);
        DRAWABLE_H.store(h.min(MAX_DIM), Ordering::Relaxed);
    }
}

/// Returns the current drawable `(width, height)` in pixels.
pub fn drawable_size() -> (u32, u32) {
    (DRAWABLE_W.load(Ordering::Relaxed), DRAWABLE_H.load(Ordering::Relaxed))
}

/// Registers a new plugin overlay layer and returns its non-zero handle.
pub fn register(name: &str) -> u64 {
    let handle = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    s.layers.insert(handle, Layer { _name: name.to_owned(), staging: Vec::new(), committed: Vec::new() });
    ACTIVE.store(true, Ordering::Release);
    handle
}

/// Unregisters a plugin overlay layer and marks the composite dirty.
pub fn unregister(handle: u64) {
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    if s.layers.remove(&handle).is_some() {
        s.generation = s.generation.wrapping_add(1).max(1);
    }
    if s.layers.is_empty() {
        s.canvas.clear();
        s.canvas.shrink_to_fit();
        s.canvas_w = 0;
        s.canvas_h = 0;
        ACTIVE.store(false, Ordering::Release);
    }
}

/// Clears the staging draw list for `handle`.
pub fn clear(handle: u64) {
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(layer) = s.layers.get_mut(&handle) {
        layer.staging.clear();
    }
}

/// Queues a filled RGBA rectangle (`0xRRGGBBAA`) in drawable pixel coordinates.
pub fn draw_rect(handle: u64, x: f32, y: f32, w: f32, h: f32, rgba: u32) {
    if !(x.is_finite() && y.is_finite() && w.is_finite() && h.is_finite()) || w <= 0.0 || h <= 0.0 {
        return;
    }
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(layer) = s.layers.get_mut(&handle) {
        layer.staging.push(Op::Rect { x, y, w, h, rgba });
    }
}

/// Queues bitmap text (`0xRRGGBBAA`) in drawable pixel coordinates.
pub fn draw_text(handle: u64, x: f32, y: f32, text: &str, rgba: u32, scale: f32) {
    if text.is_empty() || !(x.is_finite() && y.is_finite() && scale.is_finite()) || scale <= 0.0 {
        return;
    }
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(layer) = s.layers.get_mut(&handle) {
        layer.staging.push(Op::Text {
            x,
            y,
            text: text.to_owned(),
            rgba,
            scale: scale.clamp(0.5, 8.0),
        });
    }
}

/// Queues a full RGBA8 image blit (e.g. a CPU-rasterized Dear ImGui surface).
pub fn blit_rgba(handle: u64, w: u32, h: u32, rgba_pixels: &[u8], stride_bytes: u32) {
    if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM {
        return;
    }
    let row_bytes = (w as usize).saturating_mul(4);
    let stride = stride_bytes as usize;
    if stride < row_bytes {
        return;
    }
    let needed = stride.saturating_mul(h as usize - 1).saturating_add(row_bytes);
    if rgba_pixels.len() < needed {
        return;
    }
    let mut packed = Vec::with_capacity(row_bytes * h as usize);
    for y in 0..h as usize {
        let off = y * stride;
        packed.extend_from_slice(&rgba_pixels[off..off + row_bytes]);
    }
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(layer) = s.layers.get_mut(&handle) {
        layer.staging.push(Op::Blit { w, h, pixels: packed });
    }
}

/// Publishes the staging draw list for `handle` to the live composite.
pub fn commit(handle: u64) {
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(layer) = s.layers.get_mut(&handle) {
        layer.committed = std::mem::take(&mut layer.staging);
        s.generation = s.generation.wrapping_add(1).max(1);
    }
}

/// Snapshot of the composited RGBA8 overlay ready for GPU upload.
pub struct CompositeSnapshot<'a> {
    pub width: u32,
    pub height: u32,
    pub generation: u64,
    pub has_content: bool,
    pub pixels: &'a [u8],
}

/// Runs `f` with the composited RGBA8 canvas for `(width, height)`, rasterizing
/// only when `generation` or dimensions changed since the last present.
pub fn with_composite<R>(width: u32, height: u32, last_gen: u64, f: impl FnOnce(Option<CompositeSnapshot<'_>>) -> R) -> R {
    let w = width.clamp(1, MAX_DIM);
    let h = height.clamp(1, MAX_DIM);
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    if s.layers.is_empty() {
        return f(None);
    }
    let has_content = s.layers.values().any(|l| !l.committed.is_empty());
    if !has_content {
        return f(Some(CompositeSnapshot {
            width: w,
            height: h,
            generation: s.generation,
            has_content: false,
            pixels: &[],
        }));
    }
    let need_raster = s.canvas_w != w || s.canvas_h != h || s.canvas_gen != s.generation;
    if need_raster {
        let len = (w as usize) * (h as usize) * 4;
        s.canvas.resize(len, 0);
        s.canvas.fill(0);
        let mut ops: Vec<Op> = Vec::new();
        for layer in s.layers.values() {
            ops.extend(layer.committed.iter().cloned());
        }
        for op in &ops {
            match op {
                Op::Rect { x, y, w: rw, h: rh, rgba } => {
                    raster_rect(&mut s.canvas, w, h, *x, *y, *rw, *rh, *rgba);
                }
                Op::Text { x, y, text, rgba, scale } => {
                    raster_text(&mut s.canvas, w, h, *x, *y, text, *rgba, *scale);
                }
                Op::Blit { w: bw, h: bh, pixels } => {
                    raster_blit(&mut s.canvas, w, h, *bw, *bh, pixels);
                }
            }
        }
        s.canvas_w = w;
        s.canvas_h = h;
        s.canvas_gen = s.generation;
    }
    let generation = s.generation;
    let pixels = if generation == last_gen && !need_raster { &[][..] } else { &s.canvas[..] };
    f(Some(CompositeSnapshot { width: w, height: h, generation, has_content: true, pixels }))
}

#[inline]
fn blend_pixel(dst: &mut [u8], sr: u8, sg: u8, sb: u8, sa: u8) {
    if sa == 0 {
        return;
    }
    if sa == 255 || dst[3] == 0 {
        dst[0] = sr;
        dst[1] = sg;
        dst[2] = sb;
        dst[3] = sa;
        return;
    }
    let a = sa as u32;
    let inv = 255 - a;
    let da = dst[3] as u32;
    let out_a = a + ((da * inv + 127) / 255);
    if out_a == 0 {
        return;
    }
    dst[0] = (((sr as u32) * a + (dst[0] as u32) * ((da * inv + 127) / 255)) / out_a) as u8;
    dst[1] = (((sg as u32) * a + (dst[1] as u32) * ((da * inv + 127) / 255)) / out_a) as u8;
    dst[2] = (((sb as u32) * a + (dst[2] as u32) * ((da * inv + 127) / 255)) / out_a) as u8;
    dst[3] = out_a.min(255) as u8;
}

#[allow(clippy::too_many_arguments)]
fn raster_rect(buf: &mut [u8], cw: u32, ch: u32, x: f32, y: f32, rw: f32, rh: f32, rgba: u32) {
    let x0 = (x.floor() as i64).clamp(0, cw as i64) as u32;
    let y0 = (y.floor() as i64).clamp(0, ch as i64) as u32;
    let x1 = ((x + rw).ceil() as i64).clamp(0, cw as i64) as u32;
    let y1 = ((y + rh).ceil() as i64).clamp(0, ch as i64) as u32;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let sr = ((rgba >> 24) & 0xff) as u8;
    let sg = ((rgba >> 16) & 0xff) as u8;
    let sb = ((rgba >> 8) & 0xff) as u8;
    let sa = (rgba & 0xff) as u8;
    for py in y0..y1 {
        let row = (py as usize) * (cw as usize) * 4;
        for px in x0..x1 {
            let idx = row + (px as usize) * 4;
            blend_pixel(&mut buf[idx..idx + 4], sr, sg, sb, sa);
        }
    }
}

fn raster_blit(buf: &mut [u8], cw: u32, ch: u32, bw: u32, bh: u32, src: &[u8]) {
    let copy_w = cw.min(bw) as usize;
    let copy_h = ch.min(bh) as usize;
    for py in 0..copy_h {
        let dst_row = py * (cw as usize) * 4;
        let src_row = py * (bw as usize) * 4;
        for px in 0..copy_w {
            let si = src_row + px * 4;
            let di = dst_row + px * 4;
            blend_pixel(&mut buf[di..di + 4], src[si], src[si + 1], src[si + 2], src[si + 3]);
        }
    }
}

/// Minimal 5x7 uppercase/ASCII bitmap glyph lookup (rows packed in low 5 bits).
fn glyph_5x7(ch: u8) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        b'0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        b'1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        b'3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        b'4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        b'5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        b'6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        b'7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        b'8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        b'9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        b'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        b'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        b'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        b'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        b'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        b'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        b'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        b'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        b'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        b'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        b'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        b'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        b'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        b'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        b'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        b'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        b'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        b'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        b'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        b'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        b'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        b'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        b'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        b'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        b',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        b':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        b'-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        b'+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        b'/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        b'[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        b']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        b'(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        b')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        b'=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        b'!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        b'_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        b' ' => [0x00; 7],
        _ => [0x0E, 0x11, 0x02, 0x04, 0x04, 0x00, 0x04],
    }
}

#[allow(clippy::too_many_arguments)]
fn raster_text(buf: &mut [u8], cw: u32, ch: u32, x: f32, y: f32, text: &str, rgba: u32, scale: f32) {
    let step = (scale.round() as u32).max(1);
    let mut cx = x;
    let mut cy = y;
    for b in text.bytes() {
        if b == b'\n' {
            cx = x;
            cy += (9 * step) as f32;
            continue;
        }
        let g = glyph_5x7(b);
        for (row, &bits) in g.iter().enumerate() {
            for col in 0..5u32 {
                if (bits & (1u8 << (4 - col))) != 0 {
                    raster_rect(
                        buf,
                        cw,
                        ch,
                        cx + (col * step) as f32,
                        cy + (row as u32 * step) as f32,
                        step as f32,
                        step as f32,
                        rgba,
                    );
                }
            }
        }
        cx += (6 * step) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_rect_text_blit_and_unregister_lifecycle() {
        let h = register("test-plugin");
        assert!(is_active());
        draw_rect(h, 2.0, 2.0, 4.0, 4.0, 0xFF00_00FF);
        draw_text(h, 8.0, 2.0, "HI", 0x00FF_00FF, 1.0);
        commit(h);

        let mut gen1 = 0;
        with_composite(32, 16, 0, |snap| {
            let s = snap.expect("active layer");
            assert!(s.has_content);
            assert_eq!(s.pixels.len(), 32 * 16 * 4);
            // Red rect pixel at (3, 3)
            let p = &s.pixels[(3 * 32 + 3) * 4..(3 * 32 + 3) * 4 + 4];
            assert_eq!(p, &[255, 0, 0, 255]);
            // Green text pixel at (8, 2) ('H' top-left)
            let t = &s.pixels[(2 * 32 + 8) * 4..(2 * 32 + 8) * 4 + 4];
            assert_eq!(t, &[0, 255, 0, 255]);
            gen1 = s.generation;
        });

        // Unchanged generation skips returning pixels.
        with_composite(32, 16, gen1, |snap| {
            let s = snap.expect("active layer");
            assert!(s.has_content);
            assert!(s.pixels.is_empty());
        });

        // Full RGBA blit (e.g. ImGui software surface).
        clear(h);
        let mut src = vec![0u8; 4 * 4 * 4];
        src[0..4].copy_from_slice(&[10, 20, 30, 255]);
        blit_rgba(h, 4, 4, &src, 16);
        commit(h);
        with_composite(32, 16, gen1, |snap| {
            let s = snap.expect("active layer");
            assert_eq!(&s.pixels[0..4], &[10, 20, 30, 255]);
        });

        unregister(h);
    }
}
