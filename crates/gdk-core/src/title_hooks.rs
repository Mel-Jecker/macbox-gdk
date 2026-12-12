//! Data-driven runtime title hook profile schema (`MACBOX_TITLE_HOOKS`).

use std::collections::BTreeMap;

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct HookSite {
    pub rva: usize,
    pub entry: Vec<u8>,
    #[serde(default)]
    pub rip_relative: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct UiPoolPatch {
    pub rva: u32,
    pub stock: Vec<u8>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FieldPatch {
    #[serde(default)]
    pub name: String,
    pub offset: usize,
    #[serde(default)]
    pub bool_val: Option<bool>,
    #[serde(default)]
    pub u32_val: Option<u32>,
    #[serde(default)]
    pub i32_val: Option<i32>,
    #[serde(default)]
    pub f32_val: Option<f32>,
}

/// Where a title hands over the pad effects it builds (adaptive triggers,
/// the light): the slot that holds the pointer to its per-platform apply
/// function, and the function the slot points at in this build.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct PadEffects {
    pub slot_rva: usize,
    pub apply_rva: usize,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct PresetConfig {
    #[serde(default)]
    pub output_resolution: Option<[u32; 2]>,
    #[serde(default)]
    pub upscaler_scale: Option<String>,
    #[serde(default)]
    pub frame_rate: Option<u32>,
    #[serde(default)]
    pub texture_drop: Option<u32>,
    #[serde(default)]
    pub lod_scale: Option<f32>,
    #[serde(default)]
    pub fields: Vec<FieldPatch>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TitleHooksFile {
    pub blake3: String,
    #[serde(default)]
    pub default_preset: Option<String>,
    #[serde(default = "default_block_size")]
    pub settings_block_size: usize,
    #[serde(default)]
    pub output_size_offsets: Option<[usize; 2]>,
    #[serde(default)]
    pub legacy_ui_offsets: Option<[usize; 3]>,
    #[serde(default)]
    pub ui_pool_series_s: Option<UiPoolPatch>,
    #[serde(default)]
    pub ui_pool_series_x: Option<UiPoolPatch>,
    #[serde(default)]
    pub pad_effects: Option<PadEffects>,
    #[serde(default)]
    pub lod_scale_rva: Option<usize>,
    #[serde(default)]
    pub lod_scale_field_offset: Option<usize>,
    #[serde(default)]
    pub frame_rate_field_offsets: Vec<usize>,
    #[serde(default)]
    pub upscaler_pick_mode: Option<HookSite>,
    #[serde(default)]
    pub upscaler_caps_rva: Option<usize>,
    #[serde(default)]
    pub upscaler_render_size: Option<HookSite>,
    #[serde(default)]
    pub settings_apply: Option<HookSite>,
    #[serde(default)]
    pub settings_needs_update: Option<HookSite>,
    #[serde(default)]
    pub stream_band: Option<HookSite>,
    #[serde(default)]
    pub presets: BTreeMap<String, PresetConfig>,
}

fn default_block_size() -> usize {
    0x6F8
}

impl TitleHooksFile {
    pub fn parse_toml(text: &str) -> Result<Self, toml::de::Error> {
        toml::from_str(text)
    }
}
