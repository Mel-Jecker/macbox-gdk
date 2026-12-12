//! A title's pad effects beyond the two motors, passed on to the host's
//! controller: adaptive triggers and the light (`MACBOX_TITLE_HOOKS`,
//! `[pad_effects]`; `MACBOX_PAD_EFFECTS=0` leaves them out).
//!
//! A title built for several consoles may build such effects on each of them
//! and hand them, as a list, to an apply function of the platform's, reached
//! through a pointer in its data. Where the console's pad has no such parts
//! that function drops them. The profile names the pointer's slot and the
//! function it holds in this build; the slot is pointed at [`apply`], which
//! calls the original and then reads the list.
//!
//! The list is `{ objects, count }`. An object starts with its vtable, whose
//! second method returns its kind; its target is at `+8` (2 and 3 the left
//! and right trigger, 4 the light; 0 and 1 are the motors, which reach the
//! pad as rumble already) and its values are the bytes from `+0x10`. Trigger
//! kinds: 2 off, 3 feedback (position, strength), 4 weapon (start, end,
//! strength), 5 vibration (position, amplitude, frequency), 7 feedback by
//! position (ten strengths), 8 slope (start, end, start strength, end
//! strength), 9 vibration by position (frequency, ten amplitudes). Positions
//! count 0 to 9, strengths and amplitudes 0 to 8, the frequency is in Hz.
//! Light kinds: 1 a colour (red, green, blue), 2 the pad's own colour again.
//! The layout and the kinds are the ones larp's `gameinput/playstation.rs`
//! and `ps5_trigger.rs` read (GPL-3.0).
//!
//! The host side is `gdk_gpu::metal_gamepad_effect`: GameController's
//! adaptive triggers and light, which take every value as 0 to 1.

/// A host effect: the bridge's kind and its values.
#[cfg(any(windows, test))]
type Effect = (u32, [f64; 12]);

/// The highest position, strength and frequency a title's effect counts to.
#[cfg(any(windows, test))]
const POSITIONS: f64 = 9.0;
#[cfg(any(windows, test))]
const STRENGTHS: f64 = 8.0;
#[cfg(any(windows, test))]
const HERTZ: f64 = 255.0;

/// The light a title's "reset" effect puts back.
#[cfg(any(windows, test))]
const LIGHT_DEFAULT: [u8; 3] = [0, 0, 0x40];

/// The host effect for a trigger effect of `kind` with the values `v`, `None`
/// for a kind that is not a trigger's.
#[cfg(any(windows, test))]
fn trigger(kind: i32, v: &[u8; 16]) -> Option<Effect> {
    let position = |b: u8| f64::from(b.min(9)) / POSITIONS;
    let strength = |b: u8| f64::from(b.min(8)) / STRENGTHS;
    let hertz = |b: u8| f64::from(b) / HERTZ;
    let mut out = [0.0; 12];
    let host = match kind {
        2 => 0,
        3 => {
            out[0] = position(v[0]);
            out[1] = strength(v[1]);
            if v[1] == 0 { 0 } else { 1 }
        }
        4 => {
            out[0] = position(v[0]);
            out[1] = position(v[1]);
            out[2] = strength(v[2]);
            if v[2] == 0 { 0 } else { 2 }
        }
        5 => {
            out[0] = position(v[0]);
            out[1] = strength(v[1]);
            out[2] = hertz(v[2]);
            if v[1] == 0 || v[2] == 0 { 0 } else { 3 }
        }
        7 => {
            for (to, &from) in out.iter_mut().zip(&v[..10]) {
                *to = strength(from);
            }
            if v[..10].iter().all(|&s| s == 0) { 0 } else { 4 }
        }
        8 => {
            out[0] = position(v[0]);
            out[1] = position(v[1]);
            out[2] = strength(v[2]);
            out[3] = strength(v[3]);
            if v[2] == 0 && v[3] == 0 { 0 } else { 6 }
        }
        9 => {
            out[0] = hertz(v[0]);
            for (to, &from) in out[1..11].iter_mut().zip(&v[1..11]) {
                *to = strength(from);
            }
            if v[0] == 0 || v[1..11].iter().all(|&a| a == 0) { 0 } else { 5 }
        }
        _ => return None,
    };
    if host == 0 {
        out = [0.0; 12];
    }
    Some((host, out))
}

/// The host colour for a light effect of `kind`, `None` for any other kind.
#[cfg(any(windows, test))]
fn light(kind: i32, v: &[u8; 16]) -> Option<Effect> {
    let rgb = match kind {
        1 => [v[0], v[1], v[2]],
        2 => LIGHT_DEFAULT,
        _ => return None,
    };
    let mut out = [0.0; 12];
    for (to, from) in out.iter_mut().zip(rgb) {
        *to = f64::from(from) / 255.0;
    }
    Some((0, out))
}

/// The host target (0 left trigger, 1 right trigger, 2 light) and effect for
/// a title's effect, `None` for the motors and for kinds not known.
#[cfg(any(windows, test))]
fn host_effect(target: u32, kind: i32, v: &[u8; 16]) -> Option<(usize, Effect)> {
    match target {
        2 => trigger(kind, v).map(|e| (0, e)),
        3 => trigger(kind, v).map(|e| (1, e)),
        4 => light(kind, v).map(|e| (2, e)),
        _ => None,
    }
}

#[cfg(windows)]
mod host {
    use std::ffi::c_void;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use gdk_core::title_hooks::PadEffects;

    use super::{Effect, host_effect};

    static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
    static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
    static IMAGE_SIZE: AtomicUsize = AtomicUsize::new(0);

    /// An effect is sent again after this long, so a pad that connects later
    /// (or again) takes what the title last set.
    const RESEND: Duration = Duration::from_secs(2);

    /// What each host target was last sent, and when.
    static SENT: Mutex<[Option<(Effect, Instant)>; 3]> = Mutex::new([None; 3]);
    /// The kinds and targets already logged.
    static SEEN: Mutex<Vec<(i32, u32)>> = Mutex::new(Vec::new());

    fn off() -> bool {
        std::env::var("MACBOX_PAD_EFFECTS").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"))
    }

    /// Points the profile's slot at [`apply`] if it holds the function the
    /// profile names. Before any title thread runs.
    pub(crate) fn install(image_base: usize, image_size: usize, effects: PadEffects) -> bool {
        if off() {
            return false;
        }
        let (Ok(slot), true) = (
            u32::try_from(effects.slot_rva),
            effects.slot_rva.saturating_add(size_of::<usize>()) <= image_size && effects.apply_rva < image_size,
        ) else {
            tracing::warn!("title-hooks: the pad effects slot is outside the image");
            return false;
        };
        let original = image_base + effects.apply_rva;
        IMAGE_BASE.store(image_base, Ordering::Relaxed);
        IMAGE_SIZE.store(image_size, Ordering::Relaxed);
        ORIGINAL.store(original, Ordering::Release);
        let hook = apply as *const () as usize;
        if !gdk_loader::patch_code(image_base as u64, slot, &original.to_le_bytes(), &hook.to_le_bytes()) {
            ORIGINAL.store(0, Ordering::Release);
            tracing::warn!("title-hooks: the pad effects slot does not hold this build's apply function");
            return false;
        }
        true
    }

    /// In the slot's place: the title's own apply, then its list is read.
    extern "system" fn apply(pad: *mut c_void, list: *const c_void) -> u8 {
        let original = ORIGINAL.load(Ordering::Acquire);
        if original == 0 {
            return 0;
        }
        // SAFETY: the function the slot held until `install` replaced it.
        let original: extern "system" fn(*mut c_void, *const c_void) -> u8 = unsafe { std::mem::transmute(original) };
        let result = original(pad, list);
        // SAFETY: the title's list; `capture` checks what it reads from it.
        unsafe { capture(list) };
        result
    }

    /// Sends each trigger and light effect of the title's list to the host.
    unsafe fn capture(list: *const c_void) {
        if list.is_null() {
            return;
        }
        let (base, size) = (IMAGE_BASE.load(Ordering::Relaxed), IMAGE_SIZE.load(Ordering::Relaxed));
        let in_image = |address: usize, len: usize| address >= base && address.saturating_add(len) <= base + size;
        // SAFETY: the list is a pointer and a count.
        let objects = unsafe { std::ptr::read_unaligned(list.cast::<*const *const c_void>()) };
        // SAFETY: as above.
        let count = unsafe { std::ptr::read_unaligned(list.cast::<u8>().add(8).cast::<u32>()) };
        if objects.is_null() || count == 0 || count > 64 {
            return;
        }
        for index in 0..count as usize {
            // SAFETY: `count` pointers.
            let object = unsafe { std::ptr::read_unaligned(objects.add(index)) };
            if object.is_null() {
                continue;
            }
            // The objects are the title's allocations; their vtable and its
            // methods are in the image.
            // SAFETY: an object starts with its vtable.
            let vtable = unsafe { std::ptr::read_unaligned(object.cast::<usize>()) };
            if !in_image(vtable, 16) {
                continue;
            }
            // SAFETY: checked to lie in the image.
            let getter = unsafe { std::ptr::read_unaligned((vtable as *const usize).add(1)) };
            if !in_image(getter, 1) {
                continue;
            }
            // SAFETY: the object's own method, on the title's thread.
            let kind = unsafe {
                let getter: extern "system" fn(*const c_void) -> i32 = std::mem::transmute(getter);
                getter(object)
            };
            // SAFETY: the target and the values follow the vtable.
            let target = unsafe { std::ptr::read_unaligned(object.cast::<u8>().add(8).cast::<u32>()) };
            // SAFETY: as above.
            let values = unsafe { std::ptr::read_unaligned(object.cast::<u8>().add(0x10).cast::<[u8; 16]>()) };
            note(kind, target, &values);
            if let Some((to, effect)) = host_effect(target, kind, &values) {
                send(to, effect);
            }
        }
    }

    /// Hands `effect` to the host unless `to` was sent the same lately.
    fn send(to: usize, effect: Effect) {
        let now = Instant::now();
        {
            let mut sent = SENT.lock().unwrap_or_else(|e| e.into_inner());
            if sent[to].is_some_and(|(last, at)| last == effect && now.duration_since(at) < RESEND) {
                return;
            }
            sent[to] = Some((effect, now));
        }
        gdk_gpu::metal_gamepad_effect(to as u32, effect.0, effect.1);
    }

    /// One log line for each kind and target the title sends.
    fn note(kind: i32, target: u32, values: &[u8; 16]) {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() < 64 && !seen.contains(&(kind, target)) {
            seen.push((kind, target));
            tracing::info!(
                kind,
                target,
                values = ?&values[..11],
                "pad effects: first effect of this kind for this target (0/1 motors, 2/3 left/right trigger, 4 light)"
            );
        }
    }
}

#[cfg(windows)]
pub(crate) use host::install;

#[cfg(test)]
mod tests {
    use super::*;

    fn values(bytes: &[u8]) -> [u8; 16] {
        let mut v = [0u8; 16];
        v[..bytes.len()].copy_from_slice(bytes);
        v
    }

    #[test]
    fn trigger_effects_become_host_kinds_with_values_from_zero_to_one() {
        assert_eq!(trigger(2, &values(&[7, 7, 7])), Some((0, [0.0; 12])));
        let (kind, v) = trigger(3, &values(&[9, 8])).unwrap();
        assert_eq!((kind, v[0], v[1]), (1, 1.0, 1.0));
        let (kind, v) = trigger(4, &values(&[2, 6, 4])).unwrap();
        assert_eq!(kind, 2);
        assert!((v[0] - 2.0 / 9.0).abs() < 1e-12 && (v[1] - 6.0 / 9.0).abs() < 1e-12);
        assert_eq!(v[2], 0.5);
        let (kind, v) = trigger(5, &values(&[4, 8, 51])).unwrap();
        assert_eq!((kind, v[1], v[2]), (3, 1.0, 0.2));
        let (kind, v) = trigger(7, &values(&[0, 0, 0, 2, 3, 5, 5, 3, 2, 2])).unwrap();
        assert_eq!((kind, v[3], v[5], v[9], v[10]), (4, 0.25, 0.625, 0.25, 0.0));
        let (kind, v) = trigger(8, &values(&[0, 7, 1, 8])).unwrap();
        assert_eq!((kind, v[2], v[3]), (6, 0.125, 1.0));
        let (kind, v) = trigger(9, &values(&[40, 0, 0, 0, 0, 0, 0, 0, 2, 8, 0])).unwrap();
        assert_eq!((kind, v[8], v[9], v[10]), (5, 0.25, 1.0, 0.0));
        assert!((v[0] - 40.0 / 255.0).abs() < 1e-12);
    }

    #[test]
    fn an_effect_with_nothing_to_feel_is_off() {
        assert_eq!(trigger(3, &values(&[4, 0])), Some((0, [0.0; 12])));
        assert_eq!(trigger(4, &values(&[2, 6, 0])), Some((0, [0.0; 12])));
        assert_eq!(trigger(5, &values(&[4, 8, 0])), Some((0, [0.0; 12])));
        assert_eq!(trigger(7, &values(&[0; 10])), Some((0, [0.0; 12])));
        assert_eq!(trigger(9, &values(&[0, 8, 8, 8])), Some((0, [0.0; 12])));
        assert_eq!(trigger(6, &values(&[1, 2, 3])), None);
    }

    #[test]
    fn values_past_the_scale_are_held_to_it() {
        let (_, v) = trigger(3, &values(&[200, 200])).unwrap();
        assert_eq!((v[0], v[1]), (1.0, 1.0));
    }

    #[test]
    fn targets_choose_the_trigger_or_the_light() {
        let feedback = values(&[5, 3]);
        assert_eq!(host_effect(2, 3, &feedback).map(|(to, _)| to), Some(0));
        assert_eq!(host_effect(3, 3, &feedback).map(|(to, _)| to), Some(1));
        assert_eq!(host_effect(0, 3, &feedback), None);
        assert_eq!(host_effect(1, 3, &feedback), None);
        let (to, (_, colour)) = host_effect(4, 1, &values(&[255, 0, 51])).unwrap();
        assert_eq!((to, colour[0], colour[1], colour[2]), (2, 1.0, 0.0, 0.2));
        let (_, (_, colour)) = host_effect(4, 2, &values(&[9, 9, 9])).unwrap();
        assert_eq!((colour[0], colour[1]), (0.0, 0.0));
        assert!((colour[2] - 64.0 / 255.0).abs() < 1e-12);
        assert_eq!(host_effect(4, 3, &feedback), None);
    }
}
