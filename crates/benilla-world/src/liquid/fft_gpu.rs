//! MONKEY (water W2): the FFT wave layers on the GPU, N by the water quality.
//!
//! WoW Forever's FFT size is a quality setting, 128..1024 (compute 7568043). Ours ran at 64 on
//! the CPU (`fft.rs`). This is the compute twin (`liquid/water_fft.wgsl`): the same seven
//! FFTTile layers, the same Phillips spectrum, packed transforms, Jacobian foam and box-filtered
//! mip chain, written straight into [`benilla_assets::WaterFftImage`] (resized to N x N x 21 with
//! `log2 N + 1` mips), so the water shader reads it unchanged. Its tiles sample by UV, so N only
//! adds the short waves of the long sea tiles (a 512 yd tile at 64 stops at 16 yd waves, at 512 at
//! 2 yd); the lake tiles already reach their small-wave damping at 64.
//!
//! N: Enhanced 256, High 512; `WOW_WATER_FFT=64|128|256|512` overrides it and `=cpu` keeps the
//! CPU path, which is also the fallback wherever compute or an `Rgba16Float` storage texture is
//! unavailable. Nothing CPU-side samples the wave field (the vertex swell is the analytic
//! `waves.rs`; the push, the leaves and the flow read `LiquidFlowField`), so no read-back is
//! needed. The spectrum is drawn from a stateless hash (the CPU path's SplitMix64 stream stays),
//! so the GPU field is a different (equally Forever-shaped) sea than the CPU one.
//!
//! Main world: no new system (the Classic trap, `WATER.md`): `scene_depth::update_water_depth`
//! picks N, resizes the image and publishes the steps ([`WaterFftGpu`]). Render world: one
//! system in `PrepareResources` records and submits the passes for a new generation.

use std::num::NonZeroU64;
use std::sync::Arc;

use bevy::prelude::*;
use bevy::render::extract_resource::ExtractResource;
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::*;
use bevy::render::renderer::{RenderAdapter, RenderDevice, RenderQueue};
use bevy::render::texture::GpuImage;
use bevy::shader::ShaderDefVal;

use benilla_assets::{WATER_FFT_ARRAY, WATER_FFT_LAYERS, WATER_FFT_MIPS, WATER_FFT_N};

use super::fft::{
    FftTile, WaveWind, COUNTER_WIND, FFT_GRAVITY, FFT_TILES, FFT_WIND_DIR, SMALL_WAVE_L2,
    SPECTRUM_SCALE,
};

/// The largest N the compute path builds (a line of N in one workgroup, N/2 threads).
pub(crate) const MAX_GPU_N: u32 = 512;
/// The most steps one generation records: the frozen clock's foam warm-up plus the frame.
const MAX_STEPS: usize = 128;
/// The dynamic-offset stride of the step uniform (wgpu's default alignment).
const STEP_STRIDE: u64 = 256;

/// N for a water tier: 0 = the CPU path (N 64). `env` is `WOW_WATER_FFT`.
pub(crate) fn choose_n(quality: u8, env: Option<&str>, gpu_ok: impl Fn(u32) -> bool) -> u32 {
    let want = match env.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("cpu") => return 0,
        Some(v) => match v.parse::<u32>() {
            Ok(n) if n.is_power_of_two() && (64..=MAX_GPU_N).contains(&n) => n,
            _ => default_n(quality),
        },
        None => default_n(quality),
    };
    if gpu_ok(want) {
        want
    } else {
        0
    }
}

fn default_n(quality: u8) -> u32 {
    if quality >= 2 {
        512
    } else {
        256
    }
}

/// `WOW_WATER_FFT`, read once.
pub(crate) fn env_n() -> Option<&'static str> {
    static ENV: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    ENV.get_or_init(|| std::env::var("WOW_WATER_FFT").ok())
        .as_deref()
}

/// `WOW_WATER_FFT_LIVE=1`: advance the layers every frame even under a capture's frozen clock, so
/// `WOW_FPS_PROBE` measures their per-frame cost.
pub(crate) fn live_override() -> bool {
    static LIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LIVE.get_or_init(|| std::env::var("WOW_WATER_FFT_LIVE").as_deref() == Ok("1"))
}

/// `WOW_WATER_FFT_REPEAT=k` (cost probe): record the frame's step `k` times (the same `(t, dt)`),
/// so the per-step GPU cost shows above a vsync floor: `(frame(k) - frame(1)) / (k - 1)`.
pub(crate) fn repeat_for_probe(steps: Vec<[f32; 2]>) -> Vec<[f32; 2]> {
    static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let k = *K.get_or_init(|| {
        std::env::var("WOW_WATER_FFT_REPEAT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
    });
    if k <= 1 || steps.len() != 1 {
        return steps;
    }
    let one = steps[0];
    vec![[one[0], 0.0]; k.min(MAX_STEPS) - 1]
        .into_iter()
        .chain(std::iter::once(one))
        .collect()
}

/// Whether this adapter can run the compute path at `n`.
pub(crate) fn gpu_supported(adapter: &RenderAdapter, device: &RenderDevice, n: u32) -> bool {
    let caps = adapter.get_downlevel_capabilities();
    let storage = adapter
        .get_texture_format_features(TextureFormat::Rgba16Float)
        .allowed_usages
        .contains(TextureUsages::STORAGE_BINDING);
    let l = device.limits();
    let threads = n / 2;
    caps.flags.contains(DownlevelFlags::COMPUTE_SHADERS)
        && storage
        && l.max_compute_workgroup_size_x >= threads
        && l.max_compute_invocations_per_workgroup >= threads
        && l.max_compute_workgroup_storage_size >= 8 * FIELDS * n
        && u64::from(l.max_storage_buffer_binding_size) >= spec_bytes(n)
        && u64::from(l.min_uniform_buffer_offset_alignment) <= STEP_STRIDE
}

fn mips_of(n: u32) -> u32 {
    n.trailing_zeros() + 1
}

/// MONKEY (water W4-A): the packed complex fields per layer, Forever's 7568058 pair:
/// `Dx + i Dz` and `h + i h_s` (`water_fft.wgsl`).
const FIELDS: u32 = 2;

fn spec_bytes(n: u32) -> u64 {
    u64::from(FIELDS) * u64::from(WATER_FFT_LAYERS) * u64::from(n) * u64::from(n) * 8
}

fn foam_bytes(n: u32) -> u64 {
    u64::from(WATER_FFT_LAYERS) * u64::from(n) * u64::from(n) * 8
}

/// Shape the FFT image for `n` (0 = the CPU path's 64 x 64, 7 mips). Returns whether it changed.
pub(crate) fn shape_image(image: &mut Image, n: u32) -> bool {
    let (size, mips, storage) = if n == 0 {
        (WATER_FFT_N, WATER_FFT_MIPS, false)
    } else {
        (n, mips_of(n), true)
    };
    let d = &mut image.texture_descriptor;
    let mut usage = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
    if storage {
        usage |= TextureUsages::STORAGE_BINDING;
    }
    if d.size.width == size && d.mip_level_count == mips && d.usage == usage {
        return false;
    }
    d.size = Extent3d {
        width: size,
        height: size,
        depth_or_array_layers: WATER_FFT_ARRAY,
    };
    d.mip_level_count = mips;
    d.usage = usage;
    image.data = None;
    true
}

/// Main world -> render world: the GPU path's order for this frame.
#[derive(Resource, Clone, ExtractResource)]
pub(crate) struct WaterFftGpu {
    pub image: Handle<Image>,
    /// 0 = the CPU path.
    pub n: u32,
    /// `(t, dt)` per step, in order; the last one is the frame.
    pub steps: Arc<Vec<[f32; 2]>>,
    pub generation: u64,
    pub shader: Handle<Shader>,
    /// MONKEY (wind 2): the shared wind's wave gains and heading, written into the tile rows with
    /// every generation (the spectrum is rebuilt from them each step).
    pub wind: WaveWind,
}

/// The steps for water time `t`, as `fft::WaterFftState::advance` would compute them, or `None`
/// when a frozen clock already holds `t`. `last` and `frozen_at` are that state's clocks.
pub(crate) fn steps_for(
    t: f32,
    frozen: bool,
    last: &mut Option<f32>,
    frozen_at: &mut Option<f32>,
) -> Option<Vec<[f32; 2]>> {
    if frozen {
        if *frozen_at == Some(t) {
            return None;
        }
        *frozen_at = Some(t);
    }
    let dt = match (frozen, *last) {
        (true, _) => 0.0,
        (false, Some(l)) => (t - l).clamp(0.0, 0.1),
        (false, None) => 0.0,
    };
    *last = Some(t);
    let mut steps = Vec::new();
    if frozen {
        // The CPU path's warm-up: 6 s of foam at 20 Hz before the frozen instant.
        let (seconds, rate) = (super::fft::WARM_SECONDS, super::fft::WARM_RATE);
        let n = (seconds * rate) as i32;
        for s in (1..=n).rev() {
            steps.push([t - s as f32 / rate, 1.0 / rate]);
        }
    }
    steps.push([t, dt]);
    steps.truncate(MAX_STEPS);
    Some(steps)
}

/// The FFT shader with the Rust constants spliced in.
pub(crate) fn shader_source() -> String {
    let f = |v: f32| format!("{v:e}");
    include_str!("water_fft.wgsl")
        .replace("{{GRAVITY}}", &f(FFT_GRAVITY))
        .replace("{{WIND_DIR}}", &f(FFT_WIND_DIR))
        .replace("{{COUNTER_WIND}}", &f(COUNTER_WIND))
        .replace("{{SMALL_WAVE_L2}}", &f(SMALL_WAVE_L2))
        .replace("{{SPECTRUM_SCALE}}", &f(SPECTRUM_SCALE))
}

/// The tile rows the shader reads: per layer `[size, A, wind, exp]`, `[chop, set 0]`, `[set 1,
/// heading]`. MONKEY (wind 2): `A` and `chop` take the wind's gains and the spare slot of the last
/// row carries the spectrum heading (it was the constant `WIND_DIR`).
/// MONKEY (water W5): the gains are per set (`WaveWind::for_layer`: the sea, the sheltered lakes)
/// and the spectrum wind speed takes the wind's gain (the spectrum is rebuilt every step from the
/// same hashed phases, so an easing sea state grows the waves without a pop).
fn tile_rows(tiles: &[FftTile], wave: WaveWind) -> Vec<[f32; 4]> {
    tiles
        .iter()
        .enumerate()
        .flat_map(|(i, t)| {
            let [a, b] = t.foam;
            let (height, chop, wind) = wave.for_layer(i);
            [
                [t.size, t.amplitude * height * height, t.wind * wind, t.align_exp],
                [t.chop * chop, a[0], a[1], a[2]],
                [b[0], b[1], b[2], wave.heading],
            ]
        })
        .collect()
}

// ── Render world ───────────────────────────────────────────────────────────────────────────

struct Pipelines {
    n: u32,
    ids: [CachedComputePipelineId; 5],
}

struct Buffers {
    n: u32,
    spec: Buffer,
    foam: Buffer,
    steps: Buffer,
    tiles: Buffer,
}

#[derive(Default)]
pub(crate) struct GpuFftLocal {
    pipelines: Option<Pipelines>,
    buffers: Option<Buffers>,
    last: u64,
}

fn main_layout() -> BindGroupLayoutDescriptor {
    let buffer = |binding, ty, dynamic, min| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty,
            has_dynamic_offset: dynamic,
            min_binding_size: min,
        },
        count: None,
    };
    BindGroupLayoutDescriptor::new(
        "water fft",
        &[
            buffer(0, BufferBindingType::Uniform, true, NonZeroU64::new(16)),
            buffer(1, BufferBindingType::Uniform, false, NonZeroU64::new(21 * 16)),
            buffer(2, BufferBindingType::Storage { read_only: false }, false, None),
            buffer(3, BufferBindingType::Storage { read_only: false }, false, None),
            BindGroupLayoutEntry {
                binding: 4,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::StorageTexture {
                    access: StorageTextureAccess::WriteOnly,
                    format: TextureFormat::Rgba16Float,
                    view_dimension: TextureViewDimension::D2Array,
                },
                count: None,
            },
        ],
    )
}

fn mip_layout() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor::new(
        "water fft mip",
        &[
            BindGroupLayoutEntry {
                binding: 5,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: false },
                    view_dimension: TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 6,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::StorageTexture {
                    access: StorageTextureAccess::WriteOnly,
                    format: TextureFormat::Rgba16Float,
                    view_dimension: TextureViewDimension::D2Array,
                },
                count: None,
            },
        ],
    )
}

fn queue_pipelines(cache: &PipelineCache, shader: &Handle<Shader>, n: u32) -> Pipelines {
    let defs = vec![
        ShaderDefVal::UInt("FFT_N".into(), n),
        ShaderDefVal::UInt("FFT_HALF".into(), n / 2),
        ShaderDefVal::UInt("FFT_LOG2".into(), n.trailing_zeros()),
        ShaderDefVal::UInt("FFT_FN".into(), FIELDS * n),
    ];
    let make = |entry: &'static str, layout: BindGroupLayoutDescriptor| {
        cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(format!("water fft {entry} {n}").into()),
            layout: vec![layout],
            push_constant_ranges: vec![],
            shader: shader.clone(),
            shader_defs: defs.clone(),
            entry_point: Some(entry.into()),
            zero_initialize_workgroup_memory: false,
        })
    };
    Pipelines {
        n,
        ids: [
            make("spectrum", main_layout()),
            make("fft_rows", main_layout()),
            make("fft_cols", main_layout()),
            make("finalize", main_layout()),
            make("downsample", mip_layout()),
        ],
    }
}

fn make_buffers(device: &RenderDevice, n: u32) -> Buffers {
    let storage = |label, size| {
        device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    };
    let rows = tile_rows(&FFT_TILES, WaveWind::CALM);
    Buffers {
        n,
        spec: storage("water fft spectrum", spec_bytes(n)),
        foam: storage("water fft foam", foam_bytes(n)),
        steps: device.create_buffer(&BufferDescriptor {
            label: Some("water fft steps"),
            size: STEP_STRIDE * MAX_STEPS as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        tiles: device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("water fft tiles"),
            contents: bytemuck::cast_slice(&rows),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST, // MONKEY (wind 2)
        }),
    }
}

/// Render world (`PrepareResources`): run a new generation's passes into the FFT image.
pub(crate) fn run_water_fft_gpu(
    order: Option<Res<WaterFftGpu>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    cache: Res<PipelineCache>,
    images: Res<RenderAssets<GpuImage>>,
    mut local: Local<GpuFftLocal>,
) {
    let Some(order) = order else { return };
    let n = order.n;
    if n == 0 || order.generation == local.last || order.steps.is_empty() {
        return;
    }
    let Some(gpu) = images.get(&order.image) else {
        return;
    };
    // The image is re-prepared a frame after it is reshaped: wait for the new one.
    if gpu.texture.width() != n || gpu.texture.mip_level_count() != mips_of(n) {
        return;
    }
    if local.pipelines.as_ref().is_none_or(|p| p.n != n) {
        local.pipelines = Some(queue_pipelines(&cache, &order.shader, n));
    }
    if local.buffers.as_ref().is_none_or(|b| b.n != n) {
        local.buffers = Some(make_buffers(&device, n));
    }
    let ids = local.pipelines.as_ref().unwrap().ids;
    let Some(p) = ids
        .iter()
        .map(|id| cache.get_compute_pipeline(*id))
        .collect::<Option<Vec<_>>>()
    else {
        return; // still compiling: try again next frame
    };
    local.last = order.generation;
    let b = local.buffers.as_ref().unwrap();
    let mut bytes = vec![0u8; STEP_STRIDE as usize * order.steps.len()];
    for (i, s) in order.steps.iter().enumerate() {
        let o = i * STEP_STRIDE as usize;
        bytes[o..o + 8].copy_from_slice(bytemuck::cast_slice(s));
    }
    queue.write_buffer(&b.steps, 0, &bytes);
    // MONKEY (wind 2): this generation's wind gains and heading.
    queue.write_buffer(
        &b.tiles,
        0,
        bytemuck::cast_slice(&tile_rows(&FFT_TILES, order.wind)),
    );

    let view = |mip: u32| {
        gpu.texture.create_view(&TextureViewDescriptor {
            label: Some("water fft mip"),
            dimension: Some(TextureViewDimension::D2Array),
            base_mip_level: mip,
            mip_level_count: Some(1),
            ..default()
        })
    };
    let mip0 = view(0);
    let main = device.create_bind_group(
        "water fft",
        &cache.get_bind_group_layout(&main_layout()),
        &BindGroupEntries::sequential((
            BufferBinding {
                buffer: &b.steps,
                offset: 0,
                size: NonZeroU64::new(16),
            },
            b.tiles.as_entire_binding(),
            b.spec.as_entire_binding(),
            b.foam.as_entire_binding(),
            &mip0,
        )),
    );
    let mips = mips_of(n);
    let views: Vec<TextureView> = (0..mips).map(view).collect();
    let mip_groups: Vec<BindGroup> = (1..mips as usize)
        .map(|m| {
            device.create_bind_group(
                "water fft mip",
                &cache.get_bind_group_layout(&mip_layout()),
                &[
                    BindGroupEntry {
                        binding: 5,
                        resource: BindingResource::TextureView(&views[m - 1]),
                    },
                    BindGroupEntry {
                        binding: 6,
                        resource: BindingResource::TextureView(&views[m]),
                    },
                ],
            )
        })
        .collect();

    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("water fft"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("water fft"),
            timestamp_writes: None,
        });
        let groups = n.div_ceil(8);
        for i in 0..order.steps.len() {
            pass.set_bind_group(0, &main, &[(i as u64 * STEP_STRIDE) as u32]);
            pass.set_pipeline(p[0]);
            pass.dispatch_workgroups(groups, groups, WATER_FFT_LAYERS);
            pass.set_pipeline(p[1]);
            pass.dispatch_workgroups(n, 1, WATER_FFT_LAYERS);
            pass.set_pipeline(p[2]);
            pass.dispatch_workgroups(n, 1, WATER_FFT_LAYERS);
            pass.set_pipeline(p[3]);
            pass.dispatch_workgroups(groups, groups, WATER_FFT_LAYERS);
        }
        pass.set_pipeline(p[4]);
        for (m, group) in mip_groups.iter().enumerate() {
            let size = (n >> (m + 1)).max(1);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(size.div_ceil(8), size.div_ceil(8), WATER_FFT_ARRAY);
        }
    }
    queue.submit([encoder.finish()]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn n_follows_the_tier_the_override_and_the_adapter() {
        let yes = |_| true;
        assert_eq!(choose_n(1, None, yes), 256);
        assert_eq!(choose_n(2, None, yes), 512);
        assert_eq!(choose_n(2, Some("64"), yes), 64);
        assert_eq!(choose_n(1, Some("128"), yes), 128);
        assert_eq!(choose_n(1, Some("cpu"), yes), 0);
        // Not a power of two, or out of range: the tier's.
        assert_eq!(choose_n(1, Some("300"), yes), 256);
        assert_eq!(choose_n(1, Some("1024"), yes), 256);
        // No compute: the CPU fallback.
        assert_eq!(choose_n(2, None, |_| false), 0);
    }

    #[test]
    fn the_image_takes_the_shape_of_n() {
        let mut image = Image::default();
        assert!(shape_image(&mut image, 256));
        assert_eq!(image.texture_descriptor.size.width, 256);
        assert_eq!(image.texture_descriptor.mip_level_count, 9);
        assert_eq!(
            image.texture_descriptor.size.depth_or_array_layers,
            WATER_FFT_ARRAY
        );
        assert!(image
            .texture_descriptor
            .usage
            .contains(TextureUsages::STORAGE_BINDING));
        assert!(!shape_image(&mut image, 256));
        assert!(shape_image(&mut image, 0));
        assert_eq!(image.texture_descriptor.size.width, WATER_FFT_N);
        assert_eq!(image.texture_descriptor.mip_level_count, WATER_FFT_MIPS);
    }

    #[test]
    fn a_frozen_clock_warms_once_and_a_live_one_steps() {
        let (mut last, mut frozen_at) = (None, None);
        let s = steps_for(5.0, true, &mut last, &mut frozen_at).unwrap();
        assert_eq!(s.len(), 121);
        assert_eq!(s.last().unwrap(), &[5.0, 0.0]);
        assert!(steps_for(5.0, true, &mut last, &mut frozen_at).is_none());
        let (mut last, mut frozen_at) = (None, None);
        assert_eq!(
            steps_for(1.0, false, &mut last, &mut frozen_at).unwrap(),
            vec![[1.0, 0.0]]
        );
        assert_eq!(
            steps_for(1.05, false, &mut last, &mut frozen_at).unwrap()[0][1],
            1.05 - 1.0
        );
    }

    #[test]
    fn the_shader_takes_every_constant() {
        let src = shader_source();
        assert!(!src.contains("{{"), "an unspliced constant");
        assert_eq!(tile_rows(&FFT_TILES, WaveWind::CALM).len(), 21);
    }

    /// MONKEY (wind 2): calm rows are the shipped tile rows plus the heading; a gale scales A, chop.
    #[test]
    fn the_wind_scales_the_tile_rows_and_calm_is_unchanged() {
        let calm = tile_rows(&FFT_TILES, WaveWind::CALM);
        for (i, t) in FFT_TILES.iter().enumerate() {
            assert_eq!(calm[3 * i][1], t.amplitude);
            assert_eq!(calm[3 * i + 1][0], t.chop);
            assert_eq!(calm[3 * i + 2][3], FFT_WIND_DIR);
        }
        let gale = tile_rows(&FFT_TILES, WaveWind::for_gain(3.0, 20.0));
        assert!(gale[1] > calm[1] && gale[4] > calm[4]);
        // MONKEY (water W5): the sea's A and wind speed grow more than the sheltered lake's.
        let sea = 3 * super::super::fft::FFT_SEA_FIRST;
        assert!(gale[sea][1] > 1.6 * calm[sea][1], "height x3^0.25 -> A x1.73");
        assert!(gale[sea][2] > 1.6 * calm[sea][2], "wind x3^0.45");
        assert!(gale[0][1] / calm[0][1] < gale[sea][1] / calm[sea][1]);
        assert!(gale[0][2] / calm[0][2] < gale[sea][2] / calm[sea][2]);
        assert!(gale[5][3] > FFT_WIND_DIR, "the heading follows the veer");
    }
}
