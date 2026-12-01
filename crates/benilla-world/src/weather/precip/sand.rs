//! MONKEY (storms): the sandstorm's blowing sand, a wrap box of fine grains around the camera that
//! hug the ground (most within a yard or two of it, a few airborne to ~12 yd), carried by the
//! gusting sand wind. Each grain is a soft dot stretched along its screen-plane velocity, as a
//! shutter smears it, in a lit dust tint. A grain leaving the box wraps to the far (upwind) side,
//! where the reach fade hides the jump. Population `SAND_LIGHT_MAX·light` in a faint sandstorm up
//! to [`SAND_MAX`] in a heavy one (both already carry the `weatherDensity` extras gain). Drawn on
//! the flake texture by [`push_sand`].

use avian3d::prelude::{SpatialQuery, SpatialQueryFilter};
use bevy::prelude::*;

use crate::particles::buffer::EffectVertex;

use super::pool::HeightCache;
use super::rand01;
use super::render::FlakeView;

/// The box half-extent and the draw reach, yd: grains fade out over the last 8 yd.
const HALF_XZ: f32 = 28.0;
pub(super) const SAND_REACH: f32 = 28.0;
/// The tallest grain height above the ground, and the height law's exponent (low-biased).
const H_MAX: f32 = 12.0;
const H_POW: f32 = 2.4;
/// Populations at heavy 1 and at light 1 (heavy 0).
const SAND_MAX: usize = 5200;
const SAND_LIGHT_MAX: usize = 700;
const GROW_PER_FRAME: usize = 260;
const SHRINK_PER_FRAME: usize = 120;
/// Fade-in after (re)birth, seconds.
const FADE_IN: f32 = 0.4;
/// Wind response `base + span·r`; low grains drag (×[`GROUND_DRAG`] at the ground).
const K_BASE: f32 = 0.75;
const K_SPAN: f32 = 0.5;
const GROUND_DRAG: f32 = 0.6;
/// Vertical bob amplitude, yd/s, and the grain's own height drift rate.
const BOB: f32 = 0.7;
/// The shutter smear, seconds of travel; the grain's world half-width and minimum pixel width.
const SHUTTER_S: f32 = 0.06;
const HALF_W: f32 = 0.012;
const MIN_PX: f32 = 0.8;
/// Peak alpha, light → heavy.
const ALPHA: (f32, f32) = (0.35, 0.7);

pub(super) struct Grain {
    pos: Vec3,
    /// Height above the ground under it.
    h: f32,
    k: f32,
    phase: f32,
    age: f32,
    /// The ground under the grain and the cell it was sampled for.
    ground: f32,
    cell: (i32, i32),
    /// Brightness variation 0.8..1.15.
    tone: f32,
}

#[derive(Default)]
pub(super) struct SandField {
    grains: Vec<Grain>,
    t: f32,
}

impl SandField {
    pub(super) fn len(&self) -> usize {
        self.grains.len()
    }
}

fn new_grain(
    rng: &mut u32,
    cam: Vec3,
    ground: &mut impl FnMut(f32, f32) -> f32,
) -> Grain {
    let x = cam.x + (rand01(rng) - 0.5) * 2.0 * HALF_XZ;
    let z = cam.z + (rand01(rng) - 0.5) * 2.0 * HALF_XZ;
    let g = ground(x, z);
    let h = 0.05 + H_MAX * rand01(rng).powf(H_POW);
    Grain {
        pos: Vec3::new(x, g + h, z),
        h,
        k: K_BASE + K_SPAN * rand01(rng),
        phase: rand01(rng) * std::f32::consts::TAU,
        age: 0.0,
        ground: g,
        cell: HeightCache::key(x, z),
        tone: 0.8 + 0.35 * rand01(rng),
    }
}

/// One sand frame. `light`/`heavy` are the extras-gained factors.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_sand(
    field: &mut SandField,
    light: f32,
    heavy: f32,
    wind: Vec3,
    heights: &mut HeightCache,
    spatial: &SpatialQuery,
    filter: &SpatialQueryFilter,
    rng: &mut u32,
    dt: f32,
    cam: Vec3,
    cast_plane: f32,
) {
    field.t = (field.t + dt) % 3600.0;
    let target = ((SAND_LIGHT_MAX as f32 * light.clamp(0.0, 1.0))
        .max(SAND_MAX as f32 * heavy.clamp(0.0, 1.0)))
    .round() as usize;
    if target == 0 {
        field.grains.clear();
        return;
    }
    if field.grains.len() > target {
        let keep = target.max(field.grains.len().saturating_sub(SHRINK_PER_FRAME));
        field.grains.truncate(keep);
    }
    let mut ground = |x: f32, z: f32| heights.ground_y(x, z, cast_plane, spatial, filter);
    let grow = target.saturating_sub(field.grains.len()).min(GROW_PER_FRAME);
    for _ in 0..grow {
        field.grains.push(new_grain(rng, cam, &mut ground));
    }
    let t = field.t;
    let span = 2.0 * HALF_XZ;
    for g in &mut field.grains {
        let drag = GROUND_DRAG + (1.0 - GROUND_DRAG) * (g.h / 2.0).clamp(0.0, 1.0);
        let planar = wind * (g.k * drag)
            + Vec3::new((t * 2.3 + g.phase).sin(), 0.0, (t * 1.9 + g.phase * 1.3).cos()) * 0.4;
        g.pos.x += planar.x * dt;
        g.pos.z += planar.z * dt;
        g.h = (g.h + (t * 1.7 + g.phase * 2.1).sin() * BOB * dt).clamp(0.03, H_MAX + 1.0);
        g.age += dt;
        let rel = g.pos - cam;
        let rx = (rel.x + HALF_XZ).rem_euclid(span) - HALF_XZ;
        let rz = (rel.z + HALF_XZ).rem_euclid(span) - HALF_XZ;
        if (rx - rel.x).abs() > 1e-3 || (rz - rel.z).abs() > 1e-3 {
            g.pos.x = cam.x + rx;
            g.pos.z = cam.z + rz;
            g.age = 0.0;
            g.h = 0.05 + H_MAX * rand01(rng).powf(H_POW);
        }
        let cell = HeightCache::key(g.pos.x, g.pos.z);
        if cell != g.cell {
            g.cell = cell;
            g.ground = ground(g.pos.x, g.pos.z);
        }
        g.pos.y = g.ground + g.h;
    }
}

/// The streaks: camera-relative quads on the flake draw. `color` is the lit dust tint.
pub(super) fn push_sand(
    out: &mut Vec<EffectVertex>,
    field: &SandField,
    wind: Vec3,
    heavy: f32,
    color: [f32; 3],
    view: &FlakeView,
) {
    let peak = ALPHA.0 + (ALPHA.1 - ALPHA.0) * heavy.clamp(0.0, 1.0);
    let t = field.t;
    for g in &field.grains {
        let to = g.pos - view.eye;
        let z = to.dot(view.forward);
        if z <= 0.1 {
            continue;
        }
        let d = to.length();
        let alpha = (g.age / FADE_IN).clamp(0.0, 1.0)
            * super::super::snow::smoothstep(0.5, 1.6, d)
            * (1.0 - super::super::snow::smoothstep(SAND_REACH - 8.0, SAND_REACH, d))
            * peak;
        if alpha <= 0.004 {
            continue;
        }
        let drag = GROUND_DRAG + (1.0 - GROUND_DRAG) * (g.h / 2.0).clamp(0.0, 1.0);
        let vel = wind * (g.k * drag) + Vec3::Y * ((t * 1.7 + g.phase * 2.1).sin() * BOB);
        let half = HALF_W.max(MIN_PX * z * view.world_per_px);
        let v_perp = vel - view.forward * vel.dot(view.forward);
        let along = v_perp.try_normalize().unwrap_or(view.right);
        let side = along.cross(view.forward).normalize_or(view.up);
        let half_len = half + 0.5 * v_perp.length() * SHUTTER_S;
        let a = along * half_len;
        let b = side * half;
        let alpha = alpha * (half / half_len).sqrt().max(0.35);
        let c = color.map(|v| v * g.tone);
        for (pos, uv) in [
            (to - b - a, [0.0, 1.0]),
            (to + b - a, [1.0, 1.0]),
            (to + b + a, [1.0, 0.0]),
            (to - b + a, [0.0, 0.0]),
        ] {
            out.push(EffectVertex {
                pos: pos.to_array(),
                uv,
                color: [c[0], c[1], c[2], alpha],
            });
        }
    }
}
