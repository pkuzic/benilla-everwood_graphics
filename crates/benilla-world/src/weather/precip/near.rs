//! MONKEY (blizzard): the near-field snow layer: up to [`NEAR_MAX`] large flakes in a box that
//! wraps around the camera, so a blizzard has flakes rushing past the lens the reference's
//! 14-px-at-best point sprites never give. World-anchored (the camera moves through them), carried
//! by the same gusting wind as the far field; a flake that reaches the ground (or a roof: the
//! height cache is a max from above) respawns at the box top, one leaving a side wraps to the
//! other side, where the render's reach fade has it invisible. Drawn on the snow draw by
//! [`super::render::push_near_flakes`].

use avian3d::prelude::{SpatialQuery, SpatialQueryFilter};
use bevy::prelude::*;

use super::pool::HeightCache;
use super::rand01;

/// The draw's reach, yd: flakes fade out over the last 2 yd of it.
pub(super) const NEAR_REACH: f32 = 9.0;
/// The wrap box: ±9 yd across, 7 yd above to 9 yd below the eye.
const NEAR_HALF_XZ: f32 = 9.0;
const NEAR_TOP: f32 = 7.0;
const NEAR_BOTTOM: f32 = -9.0;
/// The population at blizzard 1 (weatherDensity 3); each is one quad on the snow draw.
const NEAR_MAX: usize = 2800;
/// New flakes per frame while the population grows, and the most dropped per frame shrinking.
const NEAR_GROW_PER_FRAME: usize = 120;
const NEAR_SHRINK_PER_FRAME: usize = 40;
/// A (re)born flake fades in over this many seconds.
const NEAR_FADE_IN: f32 = 0.35;
/// Fall speed `base + span·r` yd/s, times the storm's `1 + 0.8·storm` like the far field.
const NEAR_VY_BASE: f32 = 3.0;
const NEAR_VY_SPAN: f32 = 3.5;
const NEAR_STORM_FALL: f32 = 0.8;
/// Wind response `base + span·r`.
const NEAR_K_BASE: f32 = 0.85;
const NEAR_K_SPAN: f32 = 0.3;
/// Flutter amplitude, yd/s.
const NEAR_FLUTTER: f32 = 0.6;

pub(super) struct NearFlake {
    pos: Vec3,
    vy: f32,
    k: f32,
    phase: f32,
    age: f32,
    land_y: f32,
}

#[derive(Default)]
pub(super) struct NearField {
    flakes: Vec<NearFlake>,
    t: f32,
}

impl NearField {
    pub(super) fn flakes(&self) -> &[NearFlake] {
        &self.flakes
    }

    pub(super) fn len(&self) -> usize {
        self.flakes.len()
    }

    fn velocity(&self, f: &NearFlake, wind: Vec3) -> Vec3 {
        let flutter = Vec3::new(
            (self.t * 1.7 + f.phase).sin(),
            0.0,
            (self.t * 1.3 + f.phase * 1.7).cos(),
        ) * NEAR_FLUTTER;
        wind * f.k + Vec3::Y * f.vy + flutter
    }

    /// A flake's `(position, velocity, fade-in)` for the draw; `None` while hidden.
    pub(super) fn sample(&self, f: &NearFlake, wind: Vec3) -> Option<(Vec3, Vec3, f32)> {
        if f.pos.y < f.land_y {
            return None;
        }
        Some((
            f.pos,
            self.velocity(f, wind),
            (f.age / NEAR_FADE_IN).clamp(0.0, 1.0),
        ))
    }
}

/// One near-field frame. `extra` is the blizzard factor with the extras gain (the population),
/// `storm` the raw factor (the fall speed).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_near(
    near: &mut NearField,
    extra: f32,
    storm: f32,
    wind: Vec3,
    heights: &mut HeightCache,
    spatial: &SpatialQuery,
    filter: &SpatialQueryFilter,
    rng: &mut u32,
    dt: f32,
    cam: Vec3,
    cast_plane: f32,
) {
    near.t = (near.t + dt) % 3600.0;
    let target = (NEAR_MAX as f32 * extra.clamp(0.0, 1.0)).round() as usize;
    if target == 0 {
        near.flakes.clear();
        return;
    }
    if near.flakes.len() > target {
        let keep = target.max(near.flakes.len().saturating_sub(NEAR_SHRINK_PER_FRAME));
        near.flakes.truncate(keep);
    }
    let fall = 1.0 + NEAR_STORM_FALL * storm;
    let ground = |x: f32, z: f32, heights: &mut HeightCache| {
        heights.ground_y(x, z, cast_plane, spatial, filter)
    };
    let grow = target
        .saturating_sub(near.flakes.len())
        .min(NEAR_GROW_PER_FRAME);
    for _ in 0..grow {
        let pos = cam
            + Vec3::new(
                (rand01(rng) - 0.5) * 2.0 * NEAR_HALF_XZ,
                NEAR_BOTTOM + rand01(rng) * (NEAR_TOP - NEAR_BOTTOM),
                (rand01(rng) - 0.5) * 2.0 * NEAR_HALF_XZ,
            );
        let land_y = ground(pos.x, pos.z, heights);
        near.flakes.push(NearFlake {
            pos,
            vy: -(NEAR_VY_BASE + NEAR_VY_SPAN * rand01(rng)) * fall,
            k: NEAR_K_BASE + NEAR_K_SPAN * rand01(rng),
            phase: rand01(rng) * std::f32::consts::TAU,
            age: 0.0,
            land_y,
        });
    }
    let t = near.t;
    let span = 2.0 * NEAR_HALF_XZ;
    for f in &mut near.flakes {
        let flutter = Vec3::new((t * 1.7 + f.phase).sin(), 0.0, (t * 1.3 + f.phase * 1.7).cos())
            * NEAR_FLUTTER;
        f.pos += (wind * f.k + Vec3::Y * f.vy + flutter) * dt;
        f.age += dt;
        // Sideways out of the box: wrap to the far side (any distance, so a teleport re-centres).
        let rel = f.pos - cam;
        let rx = (rel.x + NEAR_HALF_XZ).rem_euclid(span) - NEAR_HALF_XZ;
        let rz = (rel.z + NEAR_HALF_XZ).rem_euclid(span) - NEAR_HALF_XZ;
        if (rx - rel.x).abs() > 1e-3 || (rz - rel.z).abs() > 1e-3 {
            f.pos.x = cam.x + rx;
            f.pos.z = cam.z + rz;
            f.age = 0.0;
            f.land_y = ground(f.pos.x, f.pos.z, heights);
        }
        // Landed, under the box or blown above it: reborn at the top.
        let ry = f.pos.y - cam.y;
        if f.pos.y < f.land_y || !(NEAR_BOTTOM..=NEAR_TOP + 2.0).contains(&ry) {
            f.pos = cam
                + Vec3::new(
                    (rand01(rng) - 0.5) * span,
                    NEAR_TOP - rand01(rng) * 1.5,
                    (rand01(rng) - 0.5) * span,
                );
            f.vy = -(NEAR_VY_BASE + NEAR_VY_SPAN * rand01(rng)) * fall;
            f.age = 0.0;
            f.land_y = ground(f.pos.x, f.pos.z, heights);
        }
    }
}
