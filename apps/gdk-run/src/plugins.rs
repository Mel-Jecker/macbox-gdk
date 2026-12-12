#![cfg_attr(not(windows), allow(dead_code))]

//! Out-of-tree user plugin DLL loader and C ABI v1 host (`docs/plugins.md`).
//!
//! Scans user-supplied plugin folders strictly outside the MacBox repository:
//! 1. `<root>/plugins/*.dll` (MacBox-wide plugins)
//! 2. `<root>/titles/<TITLE_ID_HEX>/plugins/*.dll` (per-title plugins)
//!
//! `<root>` is resolved from `MACBOX_PLUGINS_DIR`, else `MACBOX_HOME_DIR`
//! (auto-populated by `tools/macos/run.sh` when `~/macbox` exists), else
//! `%USERPROFILE%/macbox` / `$HOME/macbox` if present. Set `MACBOX_PLUGINS=0`
//! to disable plugin loading altogether.

#[cfg(windows)]
use std::ffi::CString;
use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};

/// Matches `MACBOX_PLUGIN_API_VERSION` in `docs/plugins.md`.
#[cfg_attr(not(windows), allow(dead_code))]
pub const MACBOX_PLUGIN_API_VERSION: u32 = 1;

const MACBOX_LOG_ERROR: u32 = 0;
const MACBOX_LOG_WARN: u32 = 1;
const MACBOX_LOG_INFO: u32 = 2;

/// C ABI v1 table passed to `macbox_plugin_init(const MacboxPluginApi *api)`.
/// Layout must match `docs/plugins.md` byte-for-byte.
#[repr(C)]
#[cfg_attr(not(windows), allow(dead_code))]
pub struct MacboxPluginApi {
    pub api_version: u32,
    pub struct_size: u32,
    pub title_id: u32,
    pub _reserved: u32,
    pub title_base: *mut c_void,
    pub title_size: usize,
    pub title_name: *const c_char,
    pub plugins_root: *const c_char,
    pub log: unsafe extern "C" fn(level: u32, plugin: *const c_char, msg: *const c_char),
    pub overlay_register: unsafe extern "C" fn(name: *const c_char) -> u64,
    pub overlay_unregister: unsafe extern "C" fn(handle: u64),
    pub overlay_clear: unsafe extern "C" fn(handle: u64),
    pub overlay_rect: unsafe extern "C" fn(handle: u64, x: f32, y: f32, w: f32, h: f32, rgba: u32),
    pub overlay_text: unsafe extern "C" fn(
        handle: u64,
        x: f32,
        y: f32,
        text: *const c_char,
        rgba: u32,
        scale: f32,
    ),
    pub overlay_blit_rgba: unsafe extern "C" fn(
        handle: u64,
        w: u32,
        h: u32,
        rgba_pixels: *const u8,
        stride_bytes: u32,
    ),
    pub overlay_commit: unsafe extern "C" fn(handle: u64),
    pub overlay_get_size: unsafe extern "C" fn(out_w: *mut u32, out_h: *mut u32),
}

// SAFETY: `MacboxPluginApi` holds immutable pointers to static C strings and
// thread-safe function pointers once constructed.
// SAFETY: `MacboxPluginApi` only holds immutable C pointers and thread-safe function pointers
// whose backing allocations live for the entire process lifetime in `LoadedPlugins`.
unsafe impl Send for MacboxPluginApi {}
// SAFETY: All function pointers and pointed-to strings in `MacboxPluginApi` are immutable and thread-safe.
unsafe impl Sync for MacboxPluginApi {}

/// Returns `false` when `MACBOX_PLUGINS` explicitly disables plugin loading.
pub fn enabled_from(val: Option<&str>) -> bool {
    !matches!(
        val.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Resolves the user plugins root directory without touching the repository.
pub fn resolve_plugins_root(
    plugins_dir: Option<&Path>,
    home_dir: Option<&Path>,
    user_home: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(dir) = plugins_dir.filter(|p| !p.as_os_str().is_empty()) {
        return Some(dir.to_path_buf());
    }
    if let Some(dir) = home_dir.filter(|p| !p.as_os_str().is_empty())
        && dir.is_dir()
    {
        return Some(dir.to_path_buf());
    }
    if let Some(home) = user_home.filter(|p| !p.as_os_str().is_empty()) {
        let candidate = home.join("macbox");
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    None
}

fn collect_dlls_in(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_dll = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("dll"));
        if is_dll {
            found.push(path);
        }
    }
    found.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    out.extend(found);
}

/// Discovers plugin DLLs under `root` in deterministic load order:
/// global `<root>/plugins/*.dll` first, then `<root>/titles/<TITLE_ID_HEX>/plugins/*.dll`.
///
/// Refuses any root or DLL path inside the MacBox repository.
pub fn discover_plugin_dlls(root: &Path, title_id: u32) -> Result<Vec<PathBuf>, String> {
    gdk_core::policy::ensure_outside_repo(root).map_err(|e| e.to_string())?;

    let mut raw = Vec::new();
    collect_dlls_in(&root.join("plugins"), &mut raw);
    if title_id != 0 {
        let upper = format!("{title_id:08X}");
        let upper_dir = root.join("titles").join(&upper).join("plugins");
        collect_dlls_in(&upper_dir, &mut raw);
        let lower = format!("{title_id:08x}");
        if lower != upper {
            let lower_dir = root.join("titles").join(&lower).join("plugins");
            if lower_dir != upper_dir && lower_dir.is_dir() {
                // Avoid double-loading on case-insensitive filesystems.
                let same = std::fs::canonicalize(&upper_dir)
                    .ok()
                    .zip(std::fs::canonicalize(&lower_dir).ok())
                    .is_some_and(|(a, b)| a == b);
                if !same {
                    collect_dlls_in(&lower_dir, &mut raw);
                }
            }
        }
    }

    let mut verified = Vec::with_capacity(raw.len());
    for dll in raw {
        match gdk_core::policy::ensure_outside_repo(&dll) {
            Ok(()) => verified.push(dll),
            Err(e) => tracing::warn!(path = %dll.display(), error = %e, "refusing plugin DLL inside repo"),
        }
    }
    Ok(verified)
}

unsafe extern "C" fn abi_log(level: u32, plugin: *const c_char, msg: *const c_char) {
    let plugin = if plugin.is_null() {
        "plugin"
    } else {
        // SAFETY: C ABI caller guarantees a valid NUL-terminated string when non-null.
        unsafe { CStr::from_ptr(plugin) }.to_str().unwrap_or("plugin")
    };
    let msg = if msg.is_null() {
        ""
    } else {
        // SAFETY: C ABI caller guarantees a valid NUL-terminated string when non-null.
        unsafe { CStr::from_ptr(msg) }.to_str().unwrap_or("<non-utf8>")
    };
    match level {
        MACBOX_LOG_ERROR => tracing::error!(target: "macbox_plugin", plugin, "{msg}"),
        MACBOX_LOG_WARN => tracing::warn!(target: "macbox_plugin", plugin, "{msg}"),
        MACBOX_LOG_INFO => tracing::info!(target: "macbox_plugin", plugin, "{msg}"),
        _ => tracing::debug!(target: "macbox_plugin", plugin, "{msg}"),
    }
}

unsafe extern "C" fn abi_overlay_register(name: *const c_char) -> u64 {
    let name = if name.is_null() {
        "plugin"
    } else {
        // SAFETY: C ABI caller guarantees a valid NUL-terminated string when non-null.
        unsafe { CStr::from_ptr(name) }.to_str().unwrap_or("plugin")
    };
    gdk_gpu::plugin_overlay::register(name)
}

unsafe extern "C" fn abi_overlay_unregister(handle: u64) {
    gdk_gpu::plugin_overlay::unregister(handle);
}

unsafe extern "C" fn abi_overlay_clear(handle: u64) {
    gdk_gpu::plugin_overlay::clear(handle);
}

unsafe extern "C" fn abi_overlay_rect(handle: u64, x: f32, y: f32, w: f32, h: f32, rgba: u32) {
    gdk_gpu::plugin_overlay::draw_rect(handle, x, y, w, h, rgba);
}

unsafe extern "C" fn abi_overlay_text(
    handle: u64,
    x: f32,
    y: f32,
    text: *const c_char,
    rgba: u32,
    scale: f32,
) {
    if text.is_null() {
        return;
    }
    // SAFETY: C ABI caller guarantees `text` is a valid NUL-terminated string (non-null checked above).
    if let Ok(s) = unsafe { CStr::from_ptr(text) }.to_str() {
        gdk_gpu::plugin_overlay::draw_text(handle, x, y, s, rgba, scale);
    }
}

unsafe extern "C" fn abi_overlay_blit_rgba(
    handle: u64,
    w: u32,
    h: u32,
    rgba_pixels: *const u8,
    stride_bytes: u32,
) {
    if rgba_pixels.is_null() || w == 0 || h == 0 {
        return;
    }
    let row_bytes = (w as usize).saturating_mul(4);
    let stride = stride_bytes as usize;
    if stride < row_bytes {
        return;
    }
    let Some(total) = stride
        .checked_mul(h as usize - 1)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return;
    };
    // Cap at 4096x4096x4 (64 MiB) to match `plugin_overlay::MAX_DIM`.
    if total > 4096 * 4096 * 4 {
        return;
    }
    // SAFETY: C ABI caller guarantees `rgba_pixels` points to at least `total` readable bytes.
    let pixels = unsafe { std::slice::from_raw_parts(rgba_pixels, total) };
    gdk_gpu::plugin_overlay::blit_rgba(handle, w, h, pixels, stride_bytes);
}

unsafe extern "C" fn abi_overlay_commit(handle: u64) {
    gdk_gpu::plugin_overlay::commit(handle);
}

unsafe extern "C" fn abi_overlay_get_size(out_w: *mut u32, out_h: *mut u32) {
    let (w, h) = gdk_gpu::plugin_overlay::drawable_size();
    if !out_w.is_null() {
        // SAFETY: C ABI caller guarantees `out_w` is valid and aligned for writing when non-null.
        unsafe { *out_w = w };
    }
    if !out_h.is_null() {
        // SAFETY: C ABI caller guarantees `out_h` is valid and aligned for writing when non-null.
        unsafe { *out_h = h };
    }
}

/// Holds loaded plugin handles and invokes their optional shutdown hooks on exit.
#[cfg_attr(not(windows), allow(dead_code))]
pub struct LoadedPlugins {
    #[cfg(windows)]
    entries: Vec<LoadedPlugin>,
    #[cfg(windows)]
    _api_keepalive: Option<Box<ApiKeepalive>>,
}

#[cfg(windows)]
struct LoadedPlugin {
    path: PathBuf,
    module: *mut c_void,
    shutdown: Option<unsafe extern "C" fn()>,
}

#[cfg(windows)]
struct ApiKeepalive {
    _title_name: CString,
    _plugins_root: CString,
    api: MacboxPluginApi,
}

impl LoadedPlugins {
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn empty() -> Self {
        Self {
            #[cfg(windows)]
            entries: Vec::new(),
            #[cfg(windows)]
            _api_keepalive: None,
        }
    }

    /// Calls each plugin's optional `macbox_plugin_shutdown()` in reverse load order.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn shutdown(&mut self) {
        #[cfg(windows)]
        {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn FreeLibrary(module: *mut c_void) -> i32;
            }
            for entry in self.entries.drain(..).rev() {
                if let Some(shutdown_fn) = entry.shutdown {
                    tracing::debug!(plugin = %entry.path.display(), "calling macbox_plugin_shutdown");
                    // SAFETY: `shutdown_fn` was resolved from `macbox_plugin_shutdown` in this live module.
                    unsafe { shutdown_fn() };
                }
                if !entry.module.is_null() {
                    // SAFETY: `entry.module` is a valid HMODULE returned by `LoadLibraryW` and freed once.
                    unsafe { FreeLibrary(entry.module) };
                }
            }
        }
    }
}

/// Scans configured user plugin directories, loads every `.dll` via `LoadLibraryW`,
/// and invokes its optional `macbox_plugin_init(const MacboxPluginApi *)`.
#[cfg(windows)]
pub fn load_and_init(
    title_id: u32,
    title_base: usize,
    title_size: usize,
    title_name: &str,
) -> LoadedPlugins {
    use std::os::windows::ffi::OsStrExt;

    if !enabled_from(std::env::var("MACBOX_PLUGINS").ok().as_deref()) {
        println!("plugins        disabled (MACBOX_PLUGINS=0)");
        return LoadedPlugins::empty();
    }

    let plugins_dir = std::env::var_os("MACBOX_PLUGINS_DIR").map(PathBuf::from);
    let home_dir = std::env::var_os("MACBOX_HOME_DIR").map(PathBuf::from);
    let user_home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from);

    let Some(root) = resolve_plugins_root(
        plugins_dir.as_deref(),
        home_dir.as_deref(),
        user_home.as_deref(),
    ) else {
        return LoadedPlugins::empty();
    };

    let dlls = match discover_plugin_dlls(&root, title_id) {
        Ok(list) => list,
        Err(err) => {
            tracing::warn!(root = %root.display(), "{err}");
            eprintln!("plugins        skipped: {err}");
            return LoadedPlugins::empty();
        }
    };

    if dlls.is_empty() {
        return LoadedPlugins::empty();
    }

    let c_title_name = CString::new(title_name.replace('\0', "")).unwrap_or_default();
    let c_plugins_root = CString::new(root.to_string_lossy().replace('\0', "")).unwrap_or_default();
    let mut keepalive = Box::new(ApiKeepalive {
        _title_name: c_title_name,
        _plugins_root: c_plugins_root,
        api: MacboxPluginApi {
            api_version: MACBOX_PLUGIN_API_VERSION,
            struct_size: std::mem::size_of::<MacboxPluginApi>() as u32,
            title_id,
            _reserved: 0,
            title_base: title_base as *mut c_void,
            title_size,
            title_name: std::ptr::null(),
            plugins_root: std::ptr::null(),
            log: abi_log,
            overlay_register: abi_overlay_register,
            overlay_unregister: abi_overlay_unregister,
            overlay_clear: abi_overlay_clear,
            overlay_rect: abi_overlay_rect,
            overlay_text: abi_overlay_text,
            overlay_blit_rgba: abi_overlay_blit_rgba,
            overlay_commit: abi_overlay_commit,
            overlay_get_size: abi_overlay_get_size,
        },
    });
    keepalive.api.title_name = keepalive._title_name.as_ptr();
    keepalive.api.plugins_root = keepalive._plugins_root.as_ptr();

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(filename: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, proc_name: *const c_char) -> *mut c_void;
        fn GetLastError() -> u32;
    }

    let mut entries = Vec::with_capacity(dlls.len());
    for dll in dlls {
        let wide: Vec<u16> = dll
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is a valid NUL-terminated UTF-16 path.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            // SAFETY: Win32 `GetLastError` is always safe to call after a failed Win32 API.
            let err = unsafe { GetLastError() };
            tracing::warn!(plugin = %dll.display(), win32_err = err, "LoadLibraryW failed");
            eprintln!("plugin         failed to load {} (Win32 error {err})", dll.display());
            continue;
        }
        // SAFETY: `module` is a valid HMODULE and the export name is a NUL-terminated C string.
        let init_ptr = unsafe { GetProcAddress(module, c"macbox_plugin_init".as_ptr()) };
        // SAFETY: `module` is a valid HMODULE and the export name is a NUL-terminated C string.
        let shutdown_ptr = unsafe { GetProcAddress(module, c"macbox_plugin_shutdown".as_ptr()) };
        let shutdown = if shutdown_ptr.is_null() {
            None
        } else {
            // SAFETY: Plugin ABI defines `macbox_plugin_shutdown` as `extern "C" fn()`.
            Some(unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn()>(shutdown_ptr) })
        };
        if !init_ptr.is_null() {
            // SAFETY: Plugin ABI defines `macbox_plugin_init` as `extern "C" fn(*const MacboxPluginApi)`.
            let init_fn: unsafe extern "C" fn(*const MacboxPluginApi) =
                unsafe { std::mem::transmute(init_ptr) };
            // SAFETY: `keepalive.api` remains pinned in `LoadedPlugins` for the plugin's lifetime.
            unsafe { init_fn(&keepalive.api as *const MacboxPluginApi) };
        }
        println!(
            "plugin         loaded {} ({})",
            dll.file_name().and_then(|n| n.to_str()).unwrap_or("?"),
            if init_ptr.is_null() { "DllMain only" } else { "macbox_plugin_init" }
        );
        entries.push(LoadedPlugin {
            path: dll,
            module,
            shutdown,
        });
    }

    LoadedPlugins {
        entries,
        _api_keepalive: Some(keepalive),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("macbox-plugin-test-{tag}-{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn enabled_flag_parses_kill_switches() {
        assert!(enabled_from(None));
        assert!(enabled_from(Some("1")));
        assert!(enabled_from(Some("true")));
        assert!(!enabled_from(Some("0")));
        assert!(!enabled_from(Some("false")));
        assert!(!enabled_from(Some("OFF")));
    }

    #[test]
    fn root_resolution_priority() {
        let dir = unique_temp_dir("priority");
        let explicit = dir.join("explicit");
        let home_macbox = dir.join("home").join("macbox");
        std::fs::create_dir_all(&home_macbox).unwrap();

        assert_eq!(
            resolve_plugins_root(Some(&explicit), Some(&home_macbox), Some(&dir.join("home"))),
            Some(explicit.clone())
        );
        assert_eq!(
            resolve_plugins_root(None, Some(&home_macbox), Some(&dir.join("home"))),
            Some(home_macbox.clone())
        );
        assert_eq!(
            resolve_plugins_root(None, None, Some(&dir.join("home"))),
            Some(home_macbox.clone())
        );
        assert_eq!(resolve_plugins_root(None, None, Some(&dir.join("missing"))), None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn discovers_global_then_per_title_dlls_sorted() {
        let root = unique_temp_dir("discover");
        let global_dir = root.join("plugins");
        let title_dir = root.join("titles").join("1234ABCD").join("plugins");
        let other_dir = root.join("titles").join("DEADBEEF").join("plugins");
        std::fs::create_dir_all(&global_dir).unwrap();
        std::fs::create_dir_all(&title_dir).unwrap();
        std::fs::create_dir_all(&other_dir).unwrap();

        std::fs::write(global_dir.join("b_global.dll"), b"").unwrap();
        std::fs::write(global_dir.join("a_global.DLL"), b"").unwrap();
        std::fs::write(global_dir.join("readme.txt"), b"").unwrap();
        std::fs::write(title_dir.join("z_title.dll"), b"").unwrap();
        std::fs::write(title_dir.join("c_title.dll"), b"").unwrap();
        std::fs::write(other_dir.join("wrong_title.dll"), b"").unwrap();

        let found = discover_plugin_dlls(&root, 0x1234_ABCD).unwrap();
        let names: Vec<String> = found
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["a_global.DLL", "b_global.dll", "c_title.dll", "z_title.dll"]);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn refuses_plugins_root_inside_repo() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        let inside = repo_root.join("plugins");
        assert!(discover_plugin_dlls(&inside, 0x1234_5678).is_err());
    }

    #[test]
    fn abi_struct_layout_is_expected_size() {
        // 4*u32 (16) + 4 pointers/usize (32) + 9 fn pointers (72) = 120 bytes on 64-bit
        if std::mem::size_of::<usize>() == 8 {
            assert_eq!(std::mem::size_of::<MacboxPluginApi>(), 120);
        }
    }

    #[test]
    fn abi_overlay_trampolines_round_trip() {
        // SAFETY: All pointers passed below are valid NUL-terminated literals or local stack buffers.
        unsafe {
            abi_log(MACBOX_LOG_INFO, c"test".as_ptr(), c"hello".as_ptr());
            let mut w = 0u32;
            let mut h = 0u32;
            abi_overlay_get_size(&mut w, &mut h);
            assert!(w > 0 && h > 0);
            let handle = abi_overlay_register(c"abi-test".as_ptr());
            assert_ne!(handle, 0);
            abi_overlay_clear(handle);
            abi_overlay_rect(handle, 1.0, 2.0, 8.0, 8.0, 0xFF00_00FF);
            abi_overlay_text(handle, 4.0, 4.0, c"HI".as_ptr(), 0xFFFF_FFFF, 1.0);
            let px = [0x10u8, 0x20, 0x30, 0xFF, 0x40, 0x50, 0x60, 0xFF];
            abi_overlay_blit_rgba(handle, 2, 1, px.as_ptr(), 8);
            abi_overlay_commit(handle);
            abi_overlay_unregister(handle);
        }
    }
}
