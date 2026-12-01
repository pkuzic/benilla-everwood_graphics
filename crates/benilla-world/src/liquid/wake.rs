//! MONKEY (water W4-C): surface wakes - a ripple height field the Enhanced/High water reads.
//!
//! A 2D wave equation on a [`WAKE_N`]² grid of [`WAKE_DX`]-yard cells (64 yd) that follows the
//! world camera on the water plane. The grid is a torus fixed to the world: world cell `c` lives in
//! texel `c mod N`, so the camera moving needs no copy - the texels whose world cell changed (the
//! strip the window just entered) read as still water ([`wrap_cell`]). It steps at a fixed
//! [`WAKE_RATE`] on the GPU (`liquid/water_wake.wgsl`, three rotating height buffers), damped by the
//! tune key `wake_damp`, and each step writes `(h, dh/dx, dh/dz, laplacian)` into
//! [`benilla_assets::WaterWakeImage`], which `enhanced_water.wgsl` samples at the fragment's world
//! XZ (`water_wake`) and adds to the surface slope, scaled by `wake_gain`. No read-back.
//!
//! Injection: `water_fx`'s emitter, which already classifies every wading/swimming unit (the
//! avatar on its movement flags, streamed units on their motion), feeds one [`WakeSource`] per
//! unit in water per frame: its motion segment, a forcing that grows with speed (a fast swimmer
//! draws a Mach V: the field's waves run at [`WAKE_C`], slower than a swimmer), a small
//! oscillation while standing (rings) and a one-shot kick on the step-in crossing and on plugin
//! splashes. While the field runs, Enhanced/High retire the foam-sprite wakes (Classic keeps them).
//!
//! Main world: no new system (WATER.md's Classic trap): `scene_depth::update_water_depth` calls
//! [`update`]. Render world: [`run_water_wake_gpu`] in `PrepareResources`, after the FFT.
//!
//! Dev: `WOW_WAKE_DEMO=x,y,dirx,diry,speed` (WoW coords; speed yd/s, 0 = a standing wader) adds a
//! dummy swimmer that ends at `(x, y)` after moving along `dir`; a frozen capture warms the field
//! [`DEMO_WARM_SECONDS`] once, a live run (`WOW_WATER_FFT_LIVE=1` under a probe) loops it.

use std::num::NonZeroU64;
use std::sync::Arc;

use bevy::prelude::*;
use bevy::render::extract_resource::ExtractResource;
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::*;
use bevy::render::renderer::{RenderAdapter, RenderDevice, RenderQueue};
use bevy::render::texture::GpuImage;
use bevy::shader::ShaderDefVal;

use benilla_assets::{WAKE_DX, WAKE_N};

/// Steps per second.
pub(crate) const WAKE_RATE: f32 = 60.0;
/// The field's wave speed (yd/s): a 4.7 yd/s swimmer's Mach V has a half-angle of ~20 degrees,
/// close to a real Kelvin wake's 19.5.
pub(crate) const WAKE_C: f32 = 1.6;
/// The most steps one live frame records (a slow frame drops the rest of its backlog).
const MAX_FRAME_STEPS: usize = 8;
/// The demo's frozen-capture warm-up.
pub(crate) const DEMO_WARM_SECONDS: f32 = 6.0;
/// The most steps one generation records (the warm-up plus one).
const MAX_STEPS: usize = (DEMO_WARM_SECONDS * WAKE_RATE) as usize + 8;
/// The most segments one generation carries.
const MAX_SEGS: usize = 4096;
/// The dynamic-offset stride of the step uniform.
const STEP_STRIDE: u64 = 256;
/// The step record's size (12 four-byte fields, `Step` in the shader).
const STEP_BYTES: u64 = 48;
/// Seconds with no source after which the field stops stepping (it has decayed to nothing).
const QUIET_SECONDS: f32 = 10.0;

/// Forcing per yd/s of swim speed (yd/s of surface push).
const PUSH_PER_SPEED: f32 = 0.15;
/// The standing oscillation's forcing amplitude (yd/s) and frequency (Hz).
const BOB_FORCE: f32 = 0.35;
const BOB_HZ: f32 = 1.3;
/// The one-shot kick (yd of displacement) of a step-in crossing or a splash, per unit scale.
const KICK_YD: f32 = 0.12;
/// A unit's push radius per unit scale (yd).
const BODY_RADIUS: f32 = 0.6;
/// A unit moving farther than this in one frame teleported: no segment across the jump.
const TELEPORT_YD: f32 = 3.0;

/// One unit's push on the field this frame, in Bevy world XZ.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WakeSource {
    /// Where the unit was at the previous frame and is now.
    pub a: Vec2,
    pub b: Vec2,
    pub radius: f32,
    /// Steady forcing (yd/s) while it moves.
    pub push: f32,
    /// Oscillating forcing amplitude (yd/s) and phase (rad), a wader's rings.
    pub bob: f32,
    pub phase: f32,
    /// One-shot displacement (yd), applied on the frame's first step.
    pub kick: f32,
}

/// The frame's sources, filled by `water_fx` (Update) and drained by [`update`] (Last). `live`:
/// the field runs (Enhanced+, compute available, `wake_gain > 0`), so the sprite wakes retire.
#[derive(Resource, Default)]
pub struct WaterWakeSources {
    pub(crate) list: Vec<WakeSource>,
    pub(crate) live: bool,
}

impl WaterWakeSources {
    /// Whether the field runs: Enhanced/High then retire the foam-sprite wakes.
    pub(crate) fn live(&self) -> bool {
        self.live
    }

    /// One unit in water this frame: `prev`/`pos` Bevy positions, `depth` feet below the surface,
    /// `gate` the emitter's depth gate, `stepped_in` the wade-depth crossing.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn feed_unit(
        &mut self,
        prev: Option<Vec3>,
        pos: Vec3,
        dt: f32,
        depth: f32,
        gate: f32,
        scale: f32,
        stepped_in: bool,
        phase: f32,
    ) {
        if let Some(s) = unit_source(prev, pos, dt, depth, gate, scale, stepped_in, phase) {
            if self.list.len() < 256 {
                self.list.push(s);
            }
        }
    }

    /// A splash ring at `at` (Bevy), `size` its radius (yd).
    pub(crate) fn feed_splash(&mut self, at: Vec3, size: f32) {
        if self.list.len() < 256 && at.is_finite() && size.is_finite() {
            let p = Vec2::new(at.x, at.z);
            self.list.push(WakeSource {
                a: p,
                b: p,
                radius: size.clamp(0.4, 3.0),
                push: 0.0,
                bob: 0.0,
                phase: 0.0,
                kick: KICK_YD * 1.5,
            });
        }
    }
}

/// The source law: how hard a unit at `depth` under the surface, moving from `prev` to `pos` in
/// `dt`, pushes. `None` when it is dry or too deep to stir the surface.
#[allow(clippy::too_many_arguments)]
pub(crate) fn unit_source(
    prev: Option<Vec3>,
    pos: Vec3,
    dt: f32,
    depth: f32,
    gate: f32,
    scale: f32,
    stepped_in: bool,
    phase: f32,
) -> Option<WakeSource> {
    let b = Vec2::new(pos.x, pos.z);
    let mut a = prev.map_or(b, |p| Vec2::new(p.x, p.z));
    if !a.is_finite() || !b.is_finite() || a.distance(b) > TELEPORT_YD {
        a = b;
    }
    // In the water at all (ankle deep), and near enough the surface to stir it.
    let wet = smoothstep(0.05, 0.3, depth) * (1.0 - smoothstep(0.6 * gate, gate, depth));
    if wet <= 0.0 && !stepped_in {
        return None;
    }
    let speed = a.distance(b) / dt.max(1e-4);
    let s = scale.clamp(0.4, 3.0);
    Some(WakeSource {
        a,
        b,
        radius: BODY_RADIUS * s,
        push: PUSH_PER_SPEED * speed.min(12.0) * wet,
        bob: BOB_FORCE * wet * (1.0 - smoothstep(0.5, 2.0, speed)),
        phase,
        kick: if stepped_in { KICK_YD * s } else { 0.0 },
    })
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The world cell a coordinate falls in.
pub(crate) fn cell_of(x: f32) -> i32 {
    (x / WAKE_DX).floor() as i32
}

/// The texel world cell `cell` lives in.
pub(crate) fn texel_of(cell: i32, n: i32) -> i32 {
    cell.rem_euclid(n)
}

/// The world cell texel `i` stands for in the window centred on cell `c`: the one of `i + k N`
/// within `[c - N/2, c + N/2)`. The shader's `wrap_cell`.
pub(crate) fn wrap_cell(i: i32, c: i32, n: i32) -> i32 {
    let r = (i - c).rem_euclid(n);
    c + if r >= n / 2 { r - n } else { r }
}

/// Whether texel `i` keeps its height when the window moves from `old` to `new` (both cell
/// centres, one axis): it still stands for the same world cell. The rest start as still water.
pub(crate) fn texel_kept(i: i32, old: i32, new: i32, n: i32) -> bool {
    wrap_cell(i, old, n) == wrap_cell(i, new, n)
}

/// The push weight of a source segment `a..b` of radius `r` at point `p`: a raised cosine of the
/// distance to the segment. The shader's `segment_weight`.
pub(crate) fn segment_weight(p: Vec2, a: Vec2, b: Vec2, r: f32) -> f32 {
    let ab = b - a;
    let l2 = ab.length_squared();
    let t = if l2 > 1e-12 {
        ((p - a).dot(ab) / l2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let d = p.distance(a + ab * t);
    if d >= r {
        0.0
    } else {
        0.5 + 0.5 * (std::f32::consts::PI * d / r).cos()
    }
}

/// Steps for a frame of `dt` seconds with `acc` left over: `(steps, new acc)`.
pub(crate) fn plan_steps(acc: f32, dt: f32) -> (usize, f32) {
    let step = 1.0 / WAKE_RATE;
    let acc = acc + dt.clamp(0.0, 0.25);
    let n = (acc / step + 1e-3).floor() as usize;
    if n > MAX_FRAME_STEPS {
        (MAX_FRAME_STEPS, 0.0)
    } else {
        (n, (acc - n as f32 * step).max(0.0))
    }
}

/// The wave constants for `wake_damp` (1/s): (velocity keep, height keep, Courant^2) per step.
pub(crate) fn step_constants(damp: f32) -> (f32, f32, f32) {
    let dt = 1.0 / WAKE_RATE;
    let d = damp.max(0.0);
    let courant = WAKE_C * dt / WAKE_DX;
    ((-d * dt).exp(), (-0.25 * d * dt).exp(), courant * courant)
}

/// `WOW_WAKE_DEMO=x,y,dirx,diry,speed`: the dummy swimmer (WoW coords).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WakeDemo {
    pub end: Vec2,
    pub dir: Vec2,
    pub speed: f32,
}

impl WakeDemo {
    pub(crate) fn parse(v: &str) -> Option<WakeDemo> {
        let f: Vec<f32> = v
            .split(',')
            .map(|s| s.trim().parse::<f32>())
            .collect::<Result<_, _>>()
            .ok()?;
        if f.len() != 5 || f.iter().any(|v| !v.is_finite()) {
            return None;
        }
        // WoW (x, y) -> Bevy (x, z) = (-y, -x).
        let end = Vec2::new(-f[1], -f[0]);
        let dir = Vec2::new(-f[3], -f[2]).normalize_or(Vec2::X);
        Some(WakeDemo {
            end,
            dir,
            speed: f[4].max(0.0),
        })
    }

    /// Where the dummy is `age` seconds before its end point (a live run loops it over 12 yd).
    pub(crate) fn at(&self, age: f32) -> Vec2 {
        self.end - self.dir * self.speed * age
    }

    /// A live run's position at clock `t`: back and forth along a 12 yd run ending at `end`.
    fn live_at(&self, t: f32) -> Vec2 {
        if self.speed <= 0.0 {
            return self.end;
        }
        let period = 12.0 / self.speed;
        self.at(period - t.rem_euclid(period))
    }

    fn env() -> Option<WakeDemo> {
        static D: std::sync::OnceLock<Option<WakeDemo>> = std::sync::OnceLock::new();
        *D.get_or_init(|| std::env::var("WOW_WAKE_DEMO").ok().and_then(|v| WakeDemo::parse(&v)))
    }

    fn source(&self, a: Vec2, b: Vec2) -> WakeSource {
        WakeSource {
            a,
            b,
            radius: BODY_RADIUS,
            push: PUSH_PER_SPEED * self.speed.min(12.0),
            bob: BOB_FORCE * (1.0 - smoothstep(0.5, 2.0, self.speed)),
            phase: 0.0,
            kick: 0.0,
        }
    }
}

/// One GPU step: the window centre (cells) and its segments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WakeStep {
    pub center: IVec2,
    pub seg_start: u32,
    pub seg_count: u32,
}

/// Main world -> render world: the steps to run this frame.
#[derive(Resource, Clone, ExtractResource)]
pub(crate) struct WaterWakeGpu {
    pub image: Handle<Image>,
    pub shader: Handle<Shader>,
    pub steps: Arc<Vec<WakeStep>>,
    /// Two rows per segment: (ax, az, bx, bz), (radius, displacement yd this step, 0, 0).
    pub segs: Arc<Vec<[f32; 4]>>,
    /// (velocity keep, height keep, Courant^2).
    pub constants: [f32; 3],
    pub generation: u64,
}

/// The main world's clock for the field.
#[derive(Resource, Default)]
pub(crate) struct WakeState {
    acc: f32,
    /// Steps run since start (the oscillation clock).
    clock: u64,
    quiet: f32,
    shaped: bool,
    warmed: bool,
    demo_last: Option<Vec2>,
}

/// Append one step's segments for `sources`, sub-step `s` of `count`.
fn push_step_segments(
    segs: &mut Vec<[f32; 4]>,
    sources: &[WakeSource],
    s: usize,
    count: usize,
    t: f32,
) -> u32 {
    let dt = 1.0 / WAKE_RATE;
    let mut n = 0;
    for src in sources {
        if segs.len() + 2 > MAX_SEGS * 2 {
            break;
        }
        let f0 = s as f32 / count as f32;
        let f1 = (s + 1) as f32 / count as f32;
        let a = src.a.lerp(src.b, f0);
        let b = src.a.lerp(src.b, f1);
        let bob = src.bob * (std::f32::consts::TAU * BOB_HZ * t + src.phase).sin();
        let mut amount = (src.push + bob) * dt;
        if s == 0 {
            amount += src.kick;
        }
        if amount == 0.0 {
            continue;
        }
        segs.push([a.x, a.y, b.x, b.y]);
        segs.push([src.radius, amount, 0.0, 0.0]);
        n += 1;
    }
    n
}

/// Whether this adapter can run the field (compute + an `Rgba16Float` storage texture).
pub(crate) fn wake_supported(adapter: &RenderAdapter) -> bool {
    adapter
        .get_downlevel_capabilities()
        .flags
        .contains(DownlevelFlags::COMPUTE_SHADERS)
        && adapter
            .get_texture_format_features(TextureFormat::Rgba16Float)
            .allowed_usages
            .contains(TextureUsages::STORAGE_BINDING)
}

/// Called by `update_water_depth` every frame. Returns whether the image was reshaped (rebind the
/// liquid materials).
#[allow(clippy::too_many_arguments)]
pub(crate) fn update(
    state: &mut WakeState,
    gpu: &mut WaterWakeGpu,
    sources: &mut WaterWakeSources,
    images: &mut Assets<Image>,
    supported: bool,
    quality: u8,
    in_view: bool,
    camera: Option<Vec3>,
    dt: f32,
    clock_t: f32,
    frozen: bool,
    gain: f32,
    damp: f32,
) -> bool {
    let list = std::mem::take(&mut sources.list);
    sources.live = supported && quality >= 1 && gain > 0.0;
    let Some(camera) = camera else { return false };
    if !sources.live || !in_view {
        return false;
    }
    let mut reshaped = false;
    if !state.shaped {
        state.shaped = true;
        if let Some(image) = images.get_mut(&gpu.image) {
            image.texture_descriptor.usage |= TextureUsages::STORAGE_BINDING;
            reshaped = true;
        }
        info!("MONKEY water: surface wakes on the GPU, {WAKE_N}² x {WAKE_DX} yd");
    }
    let center = IVec2::new(cell_of(camera.x), cell_of(camera.z));
    let mut steps = Vec::new();
    let mut segs = Vec::new();
    let demo = WakeDemo::env();
    if frozen {
        // A capture: only the demo moves, warmed once.
        if let (Some(d), false) = (demo, state.warmed) {
            state.warmed = true;
            let count = (DEMO_WARM_SECONDS * WAKE_RATE) as usize;
            for s in 0..count {
                let age0 = (count - s) as f32 / WAKE_RATE;
                let age1 = (count - s - 1) as f32 / WAKE_RATE;
                let src = d.source(d.at(age0), d.at(age1));
                let t = s as f32 / WAKE_RATE;
                let start = (segs.len() / 2) as u32;
                let n = push_step_segments(&mut segs, &[src], 0, 1, t);
                steps.push(WakeStep {
                    center,
                    seg_start: start,
                    seg_count: n,
                });
            }
        }
    } else {
        let mut list = list;
        if let Some(d) = demo {
            let b = d.live_at(clock_t);
            let a = state.demo_last.replace(b).unwrap_or(b);
            let a = if a.distance(b) > TELEPORT_YD { b } else { a };
            list.push(d.source(a, b));
        }
        state.quiet = if list.is_empty() {
            state.quiet + dt
        } else {
            0.0
        };
        let (count, acc) = plan_steps(state.acc, dt);
        state.acc = acc;
        if state.quiet < QUIET_SECONDS {
            for s in 0..count {
                let t = (state.clock + s as u64) as f32 / WAKE_RATE;
                let start = (segs.len() / 2) as u32;
                let n = push_step_segments(&mut segs, &list, s, count, t);
                steps.push(WakeStep {
                    center,
                    seg_start: start,
                    seg_count: n,
                });
            }
            state.clock += count as u64;
        }
    }
    steps.truncate(MAX_STEPS);
    if !steps.is_empty() {
        gpu.steps = Arc::new(steps);
        gpu.segs = Arc::new(segs);
        let (keep, relax, k) = step_constants(damp);
        gpu.constants = [keep, relax, k];
        gpu.generation += 1;
    }
    reshaped
}

/// The sim shader with the grid constants spliced in.
pub(crate) fn shader_source() -> String {
    include_str!("water_wake.wgsl")
        .replace("{{WAKE_N}}", &format!("{WAKE_N}"))
        .replace("{{WAKE_DX}}", &format!("{WAKE_DX:e}"))
}

// ── Render world ───────────────────────────────────────────────────────────────────────────

struct Gpu {
    pipelines: [CachedComputePipelineId; 2],
    heights: [Buffer; 3],
    steps: Buffer,
    segs: Buffer,
}

#[derive(Default)]
pub(crate) struct WakeLocal {
    gpu: Option<Gpu>,
    last: u64,
    /// The rotation: buffer `(r + 1) % 3` holds the latest heights, `r % 3` the ones before.
    rot: usize,
    /// The window centre the latest heights stand for.
    center: Option<IVec2>,
}

fn layout() -> BindGroupLayoutDescriptor {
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
        "water wake",
        &[
            buffer(0, BufferBindingType::Uniform, true, NonZeroU64::new(STEP_BYTES)),
            buffer(1, BufferBindingType::Storage { read_only: true }, false, None),
            buffer(2, BufferBindingType::Storage { read_only: true }, false, None),
            buffer(3, BufferBindingType::Storage { read_only: true }, false, None),
            buffer(4, BufferBindingType::Storage { read_only: false }, false, None),
            BindGroupLayoutEntry {
                binding: 5,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::StorageTexture {
                    access: StorageTextureAccess::WriteOnly,
                    format: TextureFormat::Rgba16Float,
                    view_dimension: TextureViewDimension::D2,
                },
                count: None,
            },
        ],
    )
}

fn make_gpu(device: &RenderDevice, cache: &PipelineCache, shader: &Handle<Shader>) -> Gpu {
    let make = |entry: &'static str| {
        cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(format!("water wake {entry}").into()),
            layout: vec![layout()],
            push_constant_ranges: vec![],
            shader: shader.clone(),
            shader_defs: vec![ShaderDefVal::UInt("WAKE_GROUPS".into(), WAKE_N.div_ceil(8))],
            entry_point: Some(entry.into()),
            zero_initialize_workgroup_memory: false,
        })
    };
    let height = |i: usize| {
        device.create_buffer(&BufferDescriptor {
            label: Some(["water wake h0", "water wake h1", "water wake h2"][i]),
            size: u64::from(WAKE_N * WAKE_N) * 4,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    };
    Gpu {
        pipelines: [make("wake_step"), make("wake_finalize")],
        heights: [height(0), height(1), height(2)],
        steps: device.create_buffer(&BufferDescriptor {
            label: Some("water wake steps"),
            size: STEP_STRIDE * (MAX_STEPS as u64 + 1),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        segs: device.create_buffer(&BufferDescriptor {
            label: Some("water wake segments"),
            size: (MAX_SEGS as u64) * 32,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
    }
}

/// One step record's bytes (`Step` in `water_wake.wgsl`).
fn step_bytes(center: IVec2, prev: IVec2, start: u32, count: u32, c: [f32; 3]) -> [u8; 48] {
    let mut out = [0u8; 48];
    let words: [u32; 12] = [
        center.x as u32,
        center.y as u32,
        prev.x as u32,
        prev.y as u32,
        start,
        count,
        c[0].to_bits(),
        c[1].to_bits(),
        c[2].to_bits(),
        0,
        0,
        0,
    ];
    out.copy_from_slice(bytemuck::cast_slice(&words));
    out
}

/// Render world (`PrepareResources`): run a new generation's steps and write the field image.
pub(crate) fn run_water_wake_gpu(
    order: Option<Res<WaterWakeGpu>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    cache: Res<PipelineCache>,
    images: Res<RenderAssets<GpuImage>>,
    mut local: Local<WakeLocal>,
) {
    let Some(order) = order else { return };
    if order.generation == local.last || order.steps.is_empty() {
        return;
    }
    let Some(image) = images.get(&order.image) else {
        return;
    };
    // The image gains STORAGE a frame before its new texture is prepared: wait for it.
    if !image.texture.usage().contains(TextureUsages::STORAGE_BINDING) {
        return;
    }
    let local = &mut *local;
    if local.gpu.is_none() {
        local.gpu = Some(make_gpu(&device, &cache, &order.shader));
    }
    let gpu = local.gpu.as_ref().unwrap();
    let (Some(step), Some(fin)) = (
        cache.get_compute_pipeline(gpu.pipelines[0]),
        cache.get_compute_pipeline(gpu.pipelines[1]),
    ) else {
        return; // still compiling
    };
    local.last = order.generation;
    let steps = &order.steps;
    let last_center = steps.last().unwrap().center;
    // Unknown history: a centre far away clears every texel on the first step.
    let mut prev = local
        .center
        .unwrap_or(last_center + IVec2::splat(WAKE_N as i32 * 4));
    let mut bytes = vec![0u8; STEP_STRIDE as usize * (steps.len() + 1)];
    for (i, s) in steps.iter().enumerate() {
        let o = i * STEP_STRIDE as usize;
        bytes[o..o + 48].copy_from_slice(&step_bytes(
            s.center,
            prev,
            s.seg_start,
            s.seg_count,
            order.constants,
        ));
        prev = s.center;
    }
    // The finalize record: the window as the last step left it.
    let o = steps.len() * STEP_STRIDE as usize;
    bytes[o..o + 48].copy_from_slice(&step_bytes(last_center, last_center, 0, 0, order.constants));
    queue.write_buffer(&gpu.steps, 0, &bytes);
    if !order.segs.is_empty() {
        let n = order.segs.len().min(MAX_SEGS * 2);
        queue.write_buffer(&gpu.segs, 0, bytemuck::cast_slice(&order.segs[..n]));
    }
    let view = image.texture.create_view(&TextureViewDescriptor {
        label: Some("water wake field"),
        dimension: Some(TextureViewDimension::D2),
        base_mip_level: 0,
        mip_level_count: Some(1),
        ..default()
    });
    let layout = cache.get_bind_group_layout(&layout());
    // Rotation r: prev = h[r], cur = h[r + 1], next = h[r + 2].
    let groups: Vec<BindGroup> = (0..3)
        .map(|r| {
            device.create_bind_group(
                "water wake",
                &layout,
                &BindGroupEntries::sequential((
                    BufferBinding {
                        buffer: &gpu.steps,
                        offset: 0,
                        size: NonZeroU64::new(STEP_BYTES),
                    },
                    gpu.segs.as_entire_binding(),
                    gpu.heights[r % 3].as_entire_binding(),
                    gpu.heights[(r + 1) % 3].as_entire_binding(),
                    gpu.heights[(r + 2) % 3].as_entire_binding(),
                    &view,
                )),
            )
        })
        .collect();
    let mut rot = local.rot;
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("water wake"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("water wake"),
            timestamp_writes: None,
        });
        let g = WAKE_N.div_ceil(8);
        pass.set_pipeline(step);
        for i in 0..steps.len() {
            pass.set_bind_group(0, &groups[rot % 3], &[(i as u64 * STEP_STRIDE) as u32]);
            pass.dispatch_workgroups(g, g, 1);
            rot = (rot + 1) % 3;
        }
        pass.set_pipeline(fin);
        pass.set_bind_group(
            0,
            &groups[rot % 3],
            &[(steps.len() as u64 * STEP_STRIDE) as u32],
        );
        pass.dispatch_workgroups(g, g, 1);
    }
    queue.submit([encoder.finish()]);
    local.rot = rot;
    local.center = Some(last_center);
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: i32 = WAKE_N as i32;

    #[test]
    fn the_window_wraps_round_its_centre() {
        // Every texel stands for exactly one cell in [c - N/2, c + N/2).
        for c in [-1000, -3, 0, 7, 129, 70000] {
            let mut cells: Vec<i32> = (0..N).map(|i| wrap_cell(i, c, N)).collect();
            cells.sort();
            assert_eq!(cells.first(), Some(&(c - N / 2)));
            assert_eq!(cells.last(), Some(&(c + N / 2 - 1)));
            cells.dedup();
            assert_eq!(cells.len(), N as usize);
            for i in 0..N {
                assert_eq!(texel_of(wrap_cell(i, c, N), N), i);
            }
        }
        assert_eq!(cell_of(-0.01), -1);
        assert_eq!(cell_of(WAKE_DX * 3.5), 3);
    }

    #[test]
    fn a_scroll_keeps_the_overlap_and_clears_the_entered_strip() {
        let (old, new) = (100, 103);
        let kept = (0..N).filter(|&i| texel_kept(i, old, new, N)).count();
        assert_eq!(kept, (N - 3) as usize);
        // The cleared texels are exactly the three cells the window just entered.
        let mut entered: Vec<i32> = (0..N)
            .filter(|&i| !texel_kept(i, old, new, N))
            .map(|i| wrap_cell(i, new, N))
            .collect();
        entered.sort();
        assert_eq!(entered, vec![new + N / 2 - 3, new + N / 2 - 2, new + N / 2 - 1]);
        // A jump past the whole window clears everything.
        assert!((0..N).all(|i| !texel_kept(i, 0, N * 4, N)));
        // No move keeps everything.
        assert!((0..N).all(|i| texel_kept(i, -7, -7, N)));
    }

    #[test]
    fn the_push_is_a_capsule_with_a_soft_rim() {
        let (a, b) = (Vec2::ZERO, Vec2::new(4.0, 0.0));
        assert_eq!(segment_weight(Vec2::new(2.0, 0.0), a, b, 0.5), 1.0);
        assert!((segment_weight(Vec2::new(2.0, 0.25), a, b, 0.5) - 0.5).abs() < 1e-5);
        assert_eq!(segment_weight(Vec2::new(2.0, 0.5), a, b, 0.5), 0.0);
        // Past the ends it is the end discs.
        assert_eq!(segment_weight(Vec2::new(4.6, 0.0), a, b, 0.5), 0.0);
        assert!(segment_weight(Vec2::new(-0.2, 0.0), a, b, 0.5) > 0.6);
        // A standing source is a disc.
        assert_eq!(segment_weight(Vec2::new(0.0, 0.0), a, a, 0.5), 1.0);
    }

    #[test]
    fn sources_follow_speed_depth_and_teleports() {
        let p0 = Vec3::new(0.0, 0.0, 0.0);
        let p1 = Vec3::new(0.08, 0.0, 0.0); // 4.8 yd/s at 60 fps
        let swim = unit_source(Some(p0), p1, 1.0 / 60.0, 1.5, 4.06, 1.0, false, 0.0).unwrap();
        assert!((swim.push - PUSH_PER_SPEED * 4.8).abs() < 1e-3);
        assert_eq!(swim.bob, 0.0);
        assert_eq!(swim.kick, 0.0);
        let stand = unit_source(Some(p0), p0, 1.0 / 60.0, 0.6, 4.06, 1.0, false, 0.0).unwrap();
        assert_eq!(stand.push, 0.0);
        assert!(stand.bob > 0.0);
        // Dry, and too deep: nothing.
        assert!(unit_source(Some(p0), p1, 1.0 / 60.0, 0.0, 4.06, 1.0, false, 0.0).is_none());
        assert!(unit_source(Some(p0), p1, 1.0 / 60.0, 4.5, 4.06, 1.0, false, 0.0).is_none());
        // A step-in kicks even at the crossing depth.
        let kick = unit_source(None, p0, 1.0 / 60.0, 0.8, 4.06, 2.0, true, 0.0).unwrap();
        assert!((kick.kick - KICK_YD * 2.0).abs() < 1e-6);
        // A teleport is no segment.
        let far = Vec3::new(10.0, 0.0, 0.0);
        let t = unit_source(Some(p0), far, 1.0 / 60.0, 1.0, 4.06, 1.0, false, 0.0).unwrap();
        assert_eq!(t.a, t.b);
        assert_eq!(t.push, 0.0);
    }

    #[test]
    fn steps_run_at_a_fixed_rate_and_split_the_motion() {
        let (n, acc) = plan_steps(0.0, 1.0 / 30.0);
        assert_eq!(n, 2);
        assert!(acc.abs() < 1e-4);
        let (n, acc) = plan_steps(0.0, 1.0 / 144.0);
        assert_eq!(n, 0);
        let (n, _) = plan_steps(acc, 1.0 / 144.0 * 2.0);
        assert_eq!(n, 1);
        // A hitch drops its backlog.
        assert_eq!(plan_steps(0.0, 0.5), (MAX_FRAME_STEPS, 0.0));
        // Two sub-steps share the frame's segment end to end.
        let src = WakeSource {
            a: Vec2::ZERO,
            b: Vec2::new(1.0, 0.0),
            radius: 0.5,
            push: 1.0,
            bob: 0.0,
            phase: 0.0,
            kick: 0.25,
        };
        let mut segs = Vec::new();
        assert_eq!(push_step_segments(&mut segs, &[src], 0, 2, 0.0), 1);
        assert_eq!(push_step_segments(&mut segs, &[src], 1, 2, 0.0), 1);
        assert_eq!(segs[0], [0.0, 0.0, 0.5, 0.0]);
        assert_eq!(segs[2], [0.5, 0.0, 1.0, 0.0]);
        // The kick lands on the first sub-step only.
        assert!((segs[1][1] - (1.0 / WAKE_RATE + 0.25)).abs() < 1e-6);
        assert!((segs[3][1] - 1.0 / WAKE_RATE).abs() < 1e-6);
    }

    #[test]
    fn the_wave_is_stable_and_damped() {
        let (keep, relax, k) = step_constants(0.8);
        assert!(k < 0.5, "Courant^2 {k} past the 2D stability limit");
        assert!(keep < 1.0 && keep > 0.98);
        assert!(relax < 1.0 && relax > keep);
        assert_eq!(step_constants(0.0).0, 1.0);
    }

    #[test]
    fn the_demo_parses_wow_coords_and_ends_where_asked() {
        let d = WakeDemo::parse("-9528.4, -359.9, 1, 0, 4.7").unwrap();
        assert_eq!(d.end, Vec2::new(359.9, 9528.4));
        // WoW +X is Bevy -Z.
        assert_eq!(d.dir, Vec2::new(0.0, -1.0));
        assert_eq!(d.at(0.0), d.end);
        assert!((d.at(1.0) - Vec2::new(359.9, 9533.1)).length() < 1e-2);
        assert!(WakeDemo::parse("1,2,3").is_none());
        assert!(WakeDemo::parse("1,2,3,4,x").is_none());
    }

    #[test]
    fn the_shader_takes_every_constant() {
        assert!(!shader_source().contains("{{"));
        assert_eq!(step_bytes(IVec2::new(-1, 2), IVec2::ZERO, 3, 4, [1.0; 3]).len() as u64, STEP_BYTES);
    }
}
