# MacBox Plugin DLL Loader & Overlay API

MacBox supports loading user-supplied Windows DLL plugins from outside the
repository, giving plugin authors a clean, title-agnostic injection point and
a present-time RGBA8 overlay API (suitable for lightweight HUDs or full
CPU-rasterized Dear ImGui UIs).

## Directory Layout

Plugins live strictly **outside** the `macbox-gdk` repository in a user
directory:

```text
~/macbox/
├── plugins/                     # Global plugins (loaded for every title)
│   └── my-global-plugin.dll
└── titles/
    └── <TITLE_ID_HEX>/          # 8-digit uppercase hex title ID
        └── plugins/             # Per-title plugins
            └── my-title-plugin.dll
```

### Environment Variables

| Variable | Effect |
|---|---|
| `MACBOX_PLUGINS_DIR=<path>` | Explicit plugin root directory (overrides auto-detected `~/macbox`). |
| `MACBOX_PLUGINS=0` | Disables all plugin discovery and loading. |

When `MACBOX_PLUGINS_DIR` is unset, `tools/macos/run.sh` automatically passes
`~/macbox` if that directory exists. Any plugin path inside the `macbox-gdk`
repository is refused.

## Load Timing & Lifecycle

1. MacBox maps the title executable and its title DLLs and binds all imports.
2. Before the title's main thread starts, MacBox scans `<root>/plugins/*.dll`
   followed by `<root>/titles/<TITLE_ID_HEX>/plugins/*.dll` (sorted
   alphabetically) and loads each DLL via `LoadLibraryW`.
3. If the DLL exports `macbox_plugin_init`, MacBox invokes it with a pointer to
   `MacboxPluginApi` (see the C ABI header below), providing
   `title_base`, `title_size`, `title_id`, `log`, and the `overlay_*`
   functions.
4. On clean title exit, MacBox calls optional `macbox_plugin_shutdown()` in
   reverse load order.

## Overlay API (Primitives & Dear ImGui)

The overlay API is thread-safe and composites cleanly over the game frame (and
any title UI overlay, including under MetalFX Frame Generation) on Metal
present:

- **Lightweight HUDs:** Call `overlay_clear`, `overlay_rect`, `overlay_text`,
  then `overlay_commit`.
- **Dear ImGui / custom UI:** Render your ImGui draw lists into a CPU RGBA8
  buffer (e.g., via a software rasterizer) sized to `overlay_get_size(&w, &h)`,
  then push it via `overlay_blit_rgba(handle, w, h, pixels, w * 4)` +
  `overlay_commit(handle)`.

When no plugin registers an overlay, the present path incurs zero extra
allocations or draw calls.

## C / C++ Plugin Header (`macbox_plugin.h`)

Save the following standalone header alongside your out-of-tree plugin source
(headers are kept in docs rather than committed as `.h` files to respect
MacBox's strict asset policy):

```c
#ifndef MACBOX_PLUGIN_H
#define MACBOX_PLUGIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MACBOX_PLUGIN_API_VERSION 1u

/* Log severity levels for MacboxPluginApi::log */
#define MACBOX_LOG_ERROR 0u
#define MACBOX_LOG_WARN  1u
#define MACBOX_LOG_INFO  2u
#define MACBOX_LOG_DEBUG 3u

/* Helper to pack 8-bit R, G, B, A into 0xRRGGBBAA */
#define MACBOX_RGBA(r, g, b, a) \
    ((((uint32_t)(r) & 0xFFu) << 24) | (((uint32_t)(g) & 0xFFu) << 16) | \
     (((uint32_t)(b) & 0xFFu) << 8)  |  ((uint32_t)(a) & 0xFFu))

typedef struct MacboxPluginApi {
    uint32_t api_version;         /* MACBOX_PLUGIN_API_VERSION (1) */
    uint32_t struct_size;         /* sizeof(MacboxPluginApi) */
    uint32_t title_id;            /* 32-bit title ID from manifest (0 if unknown) */
    uint32_t _reserved;
    void    *title_base;          /* Mapped base address of the title executable */
    size_t   title_size;          /* Mapped size of the title image in bytes */
    const char *title_name;       /* UTF-8 title executable filename */
    const char *plugins_root;     /* UTF-8 plugins root directory path */

    /* Log a UTF-8 message through MacBox's tracing logger. */
    void (*log)(uint32_t level, const char *plugin, const char *msg);

    /* Thread-safe overlay API composited over the frame on Metal present. */
    uint64_t (*overlay_register)(const char *name);
    void (*overlay_unregister)(uint64_t handle);
    void (*overlay_clear)(uint64_t handle);
    void (*overlay_rect)(uint64_t handle, float x, float y, float w, float h, uint32_t rgba);
    void (*overlay_text)(uint64_t handle, float x, float y, const char *text, uint32_t rgba, float scale);
    void (*overlay_blit_rgba)(uint64_t handle, uint32_t w, uint32_t h, const uint8_t *rgba_pixels, uint32_t stride_bytes);
    void (*overlay_commit)(uint64_t handle);
    void (*overlay_get_size)(uint32_t *out_w, uint32_t *out_h);
} MacboxPluginApi;

typedef void (*MacboxPluginInitFn)(const MacboxPluginApi *api);
typedef void (*MacboxPluginShutdownFn)(void);

#ifdef __cplusplus
}
#endif

#endif /* MACBOX_PLUGIN_H */
```
