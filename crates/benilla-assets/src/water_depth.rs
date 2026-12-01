//! Shared water settings and image binding, independent of world streaming.
use bevy::prelude::*;
use bevy::render::render_resource::ShaderType;

/// The enhanced water module's uniform (binding 104, `WaterParams` in `enhanced_water.wgsl`).
/// Field order is the shader's; change the two together.
#[derive(ShaderType, Clone, Copy, Debug, PartialEq)]
pub struct WaterUniform {
    /// x = quality (0 Classic, 1 Enhanced, 2 High); y = wave energy (ocean 1.0, ADT inland 0.18,
    /// WMO pools 0.12); z = the pinned capture time; w = clock enable (0 on a deterministic run).
    pub mode: Vec4,
    /// x = which renderer (0 ADT MCLQ, 1 WMO exterior, 2 WMO interior); y = ocean; z = fullbright.
    pub lane: Vec4,
    /// Reflection endpoints, linear RGB from the dome's resolved LightIntBand 2 / 6.
    pub sky_zenith: Vec4,
    pub sky_horizon: Vec4,
    /// xyz toward the visible sun by day, the white moon by night; w = 0 sun, 1 moon.
    pub celestial: Vec4,
    /// MONKEY (planar water): x = 1 while [`WaterMirrorImage`] holds this frame's mirrored view;
    /// y = the mirror plane's height (Bevy Y). Zero: the High tier marches its screen-space rays.
    /// MONKEY (bugfix B021): z = 1 while the camera eye is submerged (any tier above Classic).
    /// MONKEY (forever water): w = 1 when High reflects the scenery (`WaterReflections` 1 or 2).
    pub mirror: Vec4,
    /// MONKEY (water W3): the live tunables (`WaterTune`, file named by `WOW_WATER_TUNE`).
    /// a = (sun_gain, glint_scale, sun_disk_deg, env_gain); b = (sigma_gain, scatter_gain,
    /// foam_gain, refl_ssr); c = (exposure, sky_gain, rough_gain, type_override); d = spare.
    pub tune_a: Vec4,
    pub tune_b: Vec4,
    pub tune_c: Vec4,
    pub tune_d: Vec4,
    /// MONKEY (water W4-A): e = (disp_gain, water_path (0 forever, 1 w3), MONKEY (water W4-C)
    /// wake_gain, spare). d.w = wake_damp (read on the CPU only).
    pub tune_e: Vec4,
    /// MONKEY (water W5): f = (sea_gain, sea_chop, sea_foam, spare): the open sea's wave gain
    /// (lakes keep `wave_gain`), its vertex choppiness and its crest-foam weight.
    pub tune_f: Vec4,
}

impl Default for WaterUniform {
    fn default() -> Self {
        Self {
            mode: Vec4::new(0.0, 0.0, 0.0, 1.0),
            lane: Vec4::ZERO,
            sky_zenith: Vec4::ZERO,
            sky_horizon: Vec4::ZERO,
            celestial: Vec3::Y.extend(0.0),
            mirror: Vec4::ZERO,
            tune_a: WaterTune::DEFAULT.a,
            tune_b: WaterTune::DEFAULT.b,
            tune_c: WaterTune::DEFAULT.c,
            tune_d: WaterTune::DEFAULT.d,
            tune_e: WaterTune::DEFAULT.e,
            tune_f: WaterTune::DEFAULT.f,
        }
    }
}

/// MONKEY (water W5): the open-sea wave gain, vertex choppiness and fold-foam weight defaults.
pub const SEA_GAIN_DEFAULT: f32 = 1.0;
pub const SEA_CHOP_DEFAULT: f32 = 0.4;
pub const SEA_FOAM_DEFAULT: f32 = 0.5;

/// MONKEY (water W4-D): `wake_gain`'s default (the surface-wake field's slope gain).
pub const WAKE_GAIN_DEFAULT: f32 = 0.3;

/// MONKEY (water W3): the compiled defaults and the parsed values of the water tune file.
/// Keys (`key = value`, `#` starts a comment): `sun_gain`, `glint_scale`, `sun_disk_deg`,
/// `env_gain`, `sigma_gain`, `scatter_gain`, `foam_gain`, `refl_ssr`, `exposure`, `sky_gain`,
/// `rough_gain`, `type_override` (a LiquidType id from the shader's table; 0 = automatic),
/// `sun_sat`, `wave_gain`, `swell_gain`; MONKEY (water W4-A): `disp_gain` (Forever's vertex
/// displacement gain, 1.0) and `water_path` (`forever` default | `w3`; env `WOW_WATER_PATH`);
/// MONKEY (water W4-C): `wake_gain` (the surface-wake field's slope gain, 1.0; 0 = off) and
/// `wake_damp` (its decay rate, 1/s, 0.8); MONKEY (water W5): `sea_gain` (the open sea's wave
/// gain, 1.0), `sea_chop` (its horizontal vertex displacement, 0.4) and `sea_foam` (its fold-foam
/// weight, 0.5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterTune {
    pub a: Vec4,
    pub b: Vec4,
    pub c: Vec4,
    pub d: Vec4,
    /// MONKEY (water W4-A): (disp_gain, water_path, wake_gain (W4-C), spare).
    pub e: Vec4,
    /// MONKEY (water W5): (sea_gain, sea_chop, sea_foam, spare).
    pub f: Vec4,
}

impl WaterTune {
    pub const DEFAULT: WaterTune = WaterTune {
        // Tuned 2026-11-13 against Forever side by side (Crystal Lake, Westfall coast and shore):
        // glint 0.12, in-scatter 0.35, sun colour saturation 0.35 (d.x).
        a: Vec4::new(1.0, 0.12, 0.53, 1.0),
        b: Vec4::new(1.0, 0.35, 1.0, 0.0),
        c: Vec4::new(1.0, 1.0, 1.0, 0.0),
        // d = (sun_sat, wave_gain, swell_gain, wake_damp (MONKEY water W4-C)).
        d: Vec4::new(0.35, 0.3, 0.0, 0.8),
        // MONKEY (water W4-A): e = (disp_gain, water_path, spare, spare). `disp_gain` is Forever's
        // vertex-displacement gain (VS 7552022 b0[19].y, a runtime value not recovered: 1.0);
        // `water_path` 0 = Forever's shaders translated line for line, 1 = the W3 composite.
        // MONKEY (water W4-C): e.z = `wake_gain`, the surface-wake field's slope gain.
        // MONKEY (water W4-D): default 0.3, matched against Forever by day (2026-11-15): its swimmer
        // barely stirs the surface, and 1.0 read as a stone dropped in a pond.
        e: Vec4::new(1.0, 0.0, WAKE_GAIN_DEFAULT, 0.0),
        // MONKEY (water W5, 2026-11-21, owner: "Forever looks like actual physical waves"): the
        // open sea no longer takes the lakes' 0.3 `wave_gain`. `sea_gain` 1.0 = the calibrated
        // spectrum (Hs ~1.3 yd, RMS slope ~0.17 in fine weather, Cox-Munk's real 8 m/s sea), ramped
        // in from `wave_gain` over the first yards of depth; `sea_chop` 0.4 scales the sea's
        // horizontal vertex displacement so crests sharpen without folding through themselves;
        // `sea_foam` 0.5 weights the sea's fold foam (about 1.7x the shipped crest foam).
        f: Vec4::new(SEA_GAIN_DEFAULT, SEA_CHOP_DEFAULT, SEA_FOAM_DEFAULT, 0.0),
    };

    /// The compiled defaults with `WOW_WATER_PATH` (`forever` | `w3`) applied.
    pub fn defaults() -> WaterTune {
        static PATH: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let mut t = WaterTune::DEFAULT;
        t.e.y = *PATH.get_or_init(|| {
            std::env::var("WOW_WATER_PATH")
                .ok()
                .and_then(|v| parse_path(&v))
                .unwrap_or(0.0)
        });
        t
    }

    /// The defaults with every `key = value` line of `text` applied; unknown keys and unparsable
    /// values are ignored (a half-edited file never breaks the water).
    pub fn parse(text: &str) -> WaterTune {
        let mut t = WaterTune::defaults();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            if key.trim() == "water_path" {
                if let Some(v) = parse_path(value) {
                    t.e.y = v;
                }
                continue;
            }
            let Ok(v) = value.trim().parse::<f32>() else {
                continue;
            };
            if !v.is_finite() {
                continue;
            }
            match key.trim() {
                "sun_gain" => t.a.x = v,
                "glint_scale" => t.a.y = v,
                "sun_disk_deg" => t.a.z = v,
                "env_gain" => t.a.w = v,
                "sigma_gain" => t.b.x = v,
                "scatter_gain" => t.b.y = v,
                "foam_gain" => t.b.z = v,
                "refl_ssr" => t.b.w = if v != 0.0 { 1.0 } else { 0.0 },
                "exposure" => t.c.x = v,
                "sky_gain" => t.c.y = v,
                "rough_gain" => t.c.z = v,
                "type_override" => t.c.w = v.max(0.0).round(),
                "sun_sat" => t.d.x = v,
                "wave_gain" => t.d.y = v,
                "swell_gain" => t.d.z = v,
                "disp_gain" => t.e.x = v,
                // MONKEY (water W4-C): the surface-wake field.
                "wake_gain" => t.e.z = v.max(0.0),
                "wake_damp" => t.d.w = v.max(0.0),
                // MONKEY (water W5): the open sea.
                "sea_gain" => t.f.x = v.max(0.0),
                "sea_chop" => t.f.y = v.clamp(0.0, 2.0),
                "sea_foam" => t.f.z = v.max(0.0),
                _ => {}
            }
        }
        t
    }
}

/// `forever` / `0` -> 0, `w3` / `1` -> 1.
fn parse_path(v: &str) -> Option<f32> {
    match v.trim().to_ascii_lowercase().as_str() {
        "forever" | "0" => Some(0.0),
        "w3" | "1" => Some(1.0),
        _ => None,
    }
}

/// MONKEY (water W3): the tune file's watcher. `WOW_WATER_TUNE` unset (or the file missing) keeps
/// the compiled defaults and costs one `Option` test per frame; a set path is stat'ed at most once
/// a second and re-read only when its modification time changes.
#[derive(Resource)]
pub struct WaterTuneFile {
    path: Option<std::path::PathBuf>,
    mtime: Option<std::time::SystemTime>,
    checked: Option<std::time::Instant>,
    pub tune: WaterTune,
}

impl Default for WaterTuneFile {
    fn default() -> Self {
        Self::at(
            std::env::var_os("WOW_WATER_TUNE")
                .filter(|v| !v.is_empty())
                .map(std::path::PathBuf::from),
        )
    }
}

impl WaterTuneFile {
    pub fn at(path: Option<std::path::PathBuf>) -> Self {
        Self {
            path,
            mtime: None,
            checked: None,
            tune: WaterTune::defaults(),
        }
    }

    /// True when the tune changed on this call (the caller republishes it to the materials).
    pub fn poll(&mut self) -> bool {
        let Some(path) = self.path.as_ref() else {
            return false;
        };
        let now = std::time::Instant::now();
        if self
            .checked
            .is_some_and(|c| now.duration_since(c).as_secs_f32() < 1.0)
        {
            return false;
        }
        self.checked = Some(now);
        let mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok();
        if mtime == self.mtime {
            return false;
        }
        self.mtime = mtime;
        let tune = match mtime {
            Some(_) => match std::fs::read_to_string(path) {
                Ok(text) => WaterTune::parse(&text),
                Err(_) => return false,
            },
            None => WaterTune::defaults(),
        };
        let changed = tune != self.tune;
        self.tune = tune;
        info!(
            "MONKEY water tune {}: sun_gain {} glint_scale {} sun_disk_deg {} env_gain {} sigma_gain {} scatter_gain {} foam_gain {} refl_ssr {} exposure {} sky_gain {} rough_gain {} type_override {} sun_sat {} wave_gain {} swell_gain {} disp_gain {} water_path {} sea_gain {} sea_chop {} sea_foam {}",
            if mtime.is_some() { "loaded" } else { "file gone, defaults" },
            tune.a.x, tune.a.y, tune.a.z, tune.a.w, tune.b.x, tune.b.y, tune.b.z, tune.b.w,
            tune.c.x, tune.c.y, tune.c.z, tune.c.w, tune.d.x, tune.d.y, tune.d.z, tune.e.x,
            if tune.e.y > 0.5 { "w3" } else { "forever" },
            tune.f.x, tune.f.y, tune.f.z
        );
        changed
    }
}

/// 0 = Classic, 1 = Enhanced, 2 = High (Enhanced + screen-space reflection of the scenery).
#[derive(Resource, Clone, Copy, PartialEq)]
pub struct WaterQuality(pub u8);

/// MONKEY (planar water): High, the `waterQuality` row's own default (`VideoConfig`), so the
/// frame before the first bridge publish draws what the bridge then publishes.
impl Default for WaterQuality {
    fn default() -> Self {
        Self(2)
    }
}

/// MONKEY (planar water): how the High tier reflects the scenery. MONKEY (forever water): 0 = the
/// sky only (WoW Forever reflects its sky cubemap and nothing else; the shipped default, 2026-11-09);
/// 1 = planar (the scene rendered again, mirrored about the water plane near the camera,
/// `liquid/mirror.rs`, with the screen-space march as its fallback); 2 = the screen-space march
/// only. 1 and 2 are dev switches (`WOW_WATER_REFLECT`), there is no player option.
#[derive(Resource, Clone, Copy, PartialEq, Debug)]
pub struct WaterReflections(pub u8);

// MONKEY (water W3, owner 2026-11-14 "Make planar the default"): planar mirror by default on the
// High tier (Forever's own screen also mirrors scenery); 0 sky-only and 2 screen-space stay as
// `WOW_WATER_REFLECT` dev switches.
impl Default for WaterReflections {
    fn default() -> Self {
        Self(1)
    }
}

/// MONKEY (planar water): the mirrored view's colour, rendered by the mirror camera before the
/// world camera; the water samples it at its own (flipped) screen position.
#[derive(Resource, Clone)]
pub struct WaterMirrorImage(pub Handle<Image>);

impl FromWorld for WaterMirrorImage {
    fn from_world(world: &mut World) -> Self {
        use bevy::{asset::RenderAssetUsages, render::render_resource::*};
        let mut image = Image::new_fill(
            Extent3d::default(),
            TextureDimension::D2,
            &[0u8; 8],
            TextureFormat::Rgba16Float,
            RenderAssetUsages::default(),
        );
        image.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING
            | TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::COPY_DST;
        image.data = None;
        Self(world.resource_mut::<Assets<Image>>().add(image))
    }
}

/// The world view's opaque depth, resolved to a sampleable R32Float image.
#[derive(Resource, Clone)]
pub struct WaterDepthImage(pub Handle<Image>);

impl FromWorld for WaterDepthImage {
    fn from_world(world: &mut World) -> Self {
        use bevy::{asset::RenderAssetUsages, render::render_resource::*};
        let mut image = Image::new_fill(
            Extent3d::default(),
            TextureDimension::D2,
            &0f32.to_le_bytes(),
            TextureFormat::R32Float,
            RenderAssetUsages::default(),
        );
        image.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING
            | TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::COPY_DST;
        // Render-only: no CPU copy, so a resize does not allocate (and upload) a screen of zeros.
        image.data = None;
        Self(world.resource_mut::<Assets<Image>>().add(image))
    }
}

/// The world view's opaque COLOUR, copied right after the main opaque pass (the frame as it stood
/// before any water drew), for the enhanced water's refraction. `Rgba16Float`: a load and a store,
/// never filtered, so the copy is exact whatever the view target's own format is.
#[derive(Resource, Clone)]
pub struct WaterColourImage(pub Handle<Image>);

impl FromWorld for WaterColourImage {
    fn from_world(world: &mut World) -> Self {
        use bevy::{asset::RenderAssetUsages, render::render_resource::*};
        let mut image = Image::new_fill(
            Extent3d::default(),
            TextureDimension::D2,
            &[0u8; 8],
            TextureFormat::Rgba16Float,
            RenderAssetUsages::default(),
        );
        image.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING
            | TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::COPY_DST;
        // Render-only: no CPU copy, so a resize does not allocate (and upload) a screen of zeros.
        image.data = None;
        Self(world.resource_mut::<Assets<Image>>().add(image))
    }
}

// ── MONKEY (forever water): the FFT wave layers and the painted foam ───────────────────────────

/// The FFT layers' grid size (texels per side), layer count and mip count (64 .. 1).
pub const WATER_FFT_N: u32 = 64;
pub const WATER_FFT_LAYERS: u32 = 7;
pub const WATER_FFT_MIPS: u32 = 7;
/// MONKEY (water W4-A): each FFT layer writes Forever's three derived maps (compute 7568063 and
/// its input), as three sets of array layers: set 0 (layers 0..7) = slope x, slope z, slope
/// variance (0 at level 0, accumulated by the mips), |grad h_smooth|^2 (prepass `t5`); set 1
/// (7..14) = the two Jacobian foam sets (f1, f2, f1, f1) (prepass `t6`); set 2 (14..21) = the
/// choppy displacement x, z, the height h and the smoothed height (vertex `t2`).
pub const WATER_FFT_SETS: u32 = 3;
pub const WATER_FFT_ARRAY: u32 = WATER_FFT_LAYERS * WATER_FFT_SETS;

/// A repeating, trilinear sampler: the FFT layers and the foam masks tile the world.
fn tiling_sampler() -> bevy::image::ImageSampler {
    use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
    ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        address_mode_w: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 8,
        ..Default::default()
    })
}

/// MONKEY (forever water): the live FFT wave layers (`benilla-world` `liquid/fft.rs`), MONKEY
/// (water W4-A) three array layers each ([`WATER_FFT_SETS`]), with a full mip chain. Created empty (the GPU
/// zero-fills it, a flat sea) and written in place every frame by the render world, so the material
/// bind groups that hold it never change.
#[derive(Resource, Clone)]
pub struct WaterFftImage(pub Handle<Image>);

impl FromWorld for WaterFftImage {
    fn from_world(world: &mut World) -> Self {
        use bevy::{asset::RenderAssetUsages, render::render_resource::*};
        let mut image = Image::new_fill(
            Extent3d {
                width: WATER_FFT_N,
                height: WATER_FFT_N,
                depth_or_array_layers: WATER_FFT_ARRAY,
            },
            TextureDimension::D2,
            &[0u8; 8],
            TextureFormat::Rgba16Float,
            RenderAssetUsages::RENDER_WORLD,
        );
        image.data = None;
        image.texture_descriptor.mip_level_count = WATER_FFT_MIPS;
        image.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
        image.texture_view_descriptor = Some(TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });
        image.sampler = tiling_sampler();
        Self(world.resource_mut::<Assets<Image>>().add(image))
    }
}

/// MONKEY (water W4-B): WoW Forever's per-tile depth / shore map (its water VS `t3`), built at
/// runtime from the terrain and the liquid heights (`benilla-world` `liquid/shore.rs`). Texels per
/// ADT tile side: 256 cells of 2.083 yd (half a terrain cell, so every texel lands on a terrain fan
/// vertex or edge midpoint), stored vertex-aligned as 257 so neighbouring tiles share their edge
/// texels and bilinear filtering is seamless.
pub const WATER_SHORE_RES: u32 = 256;
pub const WATER_SHORE_SIDE: u32 = WATER_SHORE_RES + 1;
/// Resident tile maps (one array layer each, after the table layer 0).
pub const WATER_SHORE_TILES: u32 = 32;
/// Array layers: layer 0 is the 64 x 64 tile table (`.r` = the tile's layer, 0 = none), then the
/// tile maps (`.r` = signed shore distance yd, + over water, `.g` = water depth yd).
pub const WATER_SHORE_LAYERS: u32 = WATER_SHORE_TILES + 1;

/// MONKEY (water W4-B): the depth / shore array ([`WATER_SHORE_LAYERS`] x `Rg16Float`, one mip).
/// Created empty (the GPU zero-fills it: an empty table, so no tile has a map) and written in place
/// by the render world, so the material bind groups that hold it never change. The shader samples
/// it with the FFT's sampler (109) at level 0, its UVs kept inside the tile's texel centres.
#[derive(Resource, Clone)]
pub struct WaterShoreImage(pub Handle<Image>);

impl FromWorld for WaterShoreImage {
    fn from_world(world: &mut World) -> Self {
        use bevy::{asset::RenderAssetUsages, render::render_resource::*};
        let mut image = Image::new_fill(
            Extent3d {
                width: WATER_SHORE_SIDE,
                height: WATER_SHORE_SIDE,
                depth_or_array_layers: WATER_SHORE_LAYERS,
            },
            TextureDimension::D2,
            &[0u8; 4],
            TextureFormat::Rg16Float,
            RenderAssetUsages::RENDER_WORLD,
        );
        image.data = None;
        image.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
        image.texture_view_descriptor = Some(TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });
        Self(world.resource_mut::<Assets<Image>>().add(image))
    }
}

/// MONKEY (water W4-C): the surface-wake field's grid: [`WAKE_N`]² cells of [`WAKE_DX`] yd (64 yd)
/// round the camera, a torus fixed to the world (`benilla-world` `liquid/wake.rs`).
pub const WAKE_N: u32 = 256;
pub const WAKE_DX: f32 = 0.25;

/// MONKEY (water W4-C): the surface-wake field, `(h, dh/dx, dh/dz, laplacian)` in Bevy world X/Z,
/// `Rgba16Float`, one mip. Created empty (zero-filled: still water) and written in place by the
/// render world's compute pass, so the material bind groups never change (it gains
/// `STORAGE_BINDING` once, when the field first runs). Sampled with the FFT's sampler (109).
#[derive(Resource, Clone)]
pub struct WaterWakeImage(pub Handle<Image>);

impl FromWorld for WaterWakeImage {
    fn from_world(world: &mut World) -> Self {
        use bevy::{asset::RenderAssetUsages, render::render_resource::*};
        let mut image = Image::new_fill(
            Extent3d {
                width: WAKE_N,
                height: WAKE_N,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            &[0u8; 8],
            TextureFormat::Rgba16Float,
            RenderAssetUsages::RENDER_WORLD,
        );
        image.data = None;
        image.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
        image.sampler = tiling_sampler();
        Self(world.resource_mut::<Assets<Image>>().add(image))
    }
}

/// MONKEY (forever water): the six painted foam masks, one array layer each, in
/// [`crate::forever_foam::FOAM_LAYERS`] order (high, mid, low, rim, depth, river). `R8Unorm`, full
/// mip chain, repeat-sampled. Painted masks (not distributed here) or the
/// procedural stand-in is chosen by the `forever-foam` feature (`forever_foam.rs`).
#[derive(Resource, Clone)]
pub struct WaterFoamImage(pub Handle<Image>);

impl FromWorld for WaterFoamImage {
    fn from_world(world: &mut World) -> Self {
        let mut image = crate::forever_foam::foam_image();
        image.sampler = tiling_sampler();
        Self(world.resource_mut::<Assets<Image>>().add(image))
    }
}

#[cfg(test)]
mod tune_tests {
    use super::*;

    #[test]
    fn empty_text_is_the_defaults() {
        assert_eq!(WaterTune::parse(""), WaterTune::DEFAULT);
        assert_eq!(WaterUniform::default().tune_a, WaterTune::DEFAULT.a);
    }

    #[test]
    fn keys_land_in_their_lanes() {
        let t = WaterTune::parse(
            "sun_gain = 2.5
glint_scale=0.1 # note
# env_gain = 9
exposure = 0.8
refl_ssr = 1
             type_override = 1288
bogus = 3
foam_gain = abc
",
        );
        assert_eq!(t.a, Vec4::new(2.5, 0.1, 0.53, 1.0));
        assert_eq!(t.b, Vec4::new(1.0, 0.35, 1.0, 1.0));
        assert_eq!(t.c, Vec4::new(0.8, 1.0, 1.0, 1288.0));
    }

    #[test]
    fn disp_gain_and_the_path_switch() {
        let t = WaterTune::parse("disp_gain = 0.5
water_path = w3
");
        assert_eq!(t.e.x, 0.5);
        assert_eq!(t.e.y, 1.0);
        let t = WaterTune::parse("water_path = forever
water_path = bogus
");
        assert_eq!(t.e.y, 0.0);
        assert_eq!(WaterTune::DEFAULT.e, Vec4::new(1.0, 0.0, WAKE_GAIN_DEFAULT, 0.0));
    }

    // MONKEY (water W4-C)
    #[test]
    fn wake_keys() {
        let t = WaterTune::parse("wake_gain = 0
wake_damp = 1.5
");
        assert_eq!(t.e.z, 0.0);
        assert_eq!(t.d.w, 1.5);
        assert_eq!(WaterTune::parse("wake_gain = -2").e.z, 0.0);
        assert_eq!(WaterTune::DEFAULT.d.w, 0.8);
    }

    // MONKEY (water W5)
    #[test]
    fn sea_keys() {
        let t = WaterTune::parse("sea_gain = 0.6
sea_chop = 9
sea_foam = -1
");
        assert_eq!(t.f, Vec4::new(0.6, 2.0, 0.0, 0.0));
        assert_eq!(
            WaterTune::DEFAULT.f,
            Vec4::new(SEA_GAIN_DEFAULT, SEA_CHOP_DEFAULT, SEA_FOAM_DEFAULT, 0.0)
        );
        assert_eq!(WaterUniform::default().tune_f, WaterTune::DEFAULT.f);
    }
}
