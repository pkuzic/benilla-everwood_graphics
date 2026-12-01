//! MONKEY (weather 4): rain up close. The drops within [`NEAR_R`] of the eye draw as short
//! motion-blurred water droplets instead of the reference's Mod2x streaks (which keep the rest of
//! the field): a glassy body (a bright fresnel rim over a darker refracting core whose belly holds
//! the sky, baked in `ambient::textures::rain_droplet`), tinted from the fog colour and the scene
//! light, plus an additive specular glint from the sun or moon and the strongest nearby lamps.
//! The effect stream has no copy of the scene colour, so the refraction is this fake.
//!
//! Medium and heavy rain also throw splash crowns where drops land near the eye: 4-6 tiny
//! droplets flung up and out plus a small expanding ripple ring, 0.15-0.3 s each, only on
//! surfaces open to the sky (the shelter grid). The counts follow the rain's grade and the
//! `weatherDensity` gain (the drop field itself is already scaled by it), and are capped.

use bevy::math::Vec3;

use crate::lighting::ResolvedPointLight;
use crate::particles::buffer::EffectVertex;

use super::pool::{Drop, Patter};
use super::rand01;

/// Drops nearer than this (yd) draw as droplets; the streaks skip the ones nearer than
/// [`STREAK_SKIP_R`], so the two overlap in a soft band.
pub(super) const NEAR_R: f32 = 11.0;
pub(super) const STREAK_SKIP_R: f32 = 8.5;
/// The most droplets drawn per frame.
const NEAR_CAP: usize = 900;
/// A droplet's half-width and its blurred half-length (yd).
const DROP_HALF_W: f32 = 0.026;
const DROP_HALF_LEN: f32 = 0.2;
/// The glint dot's half-size (yd) and the reach of a lamp's glint (its range × this).
const GLINT_HALF: f32 = 0.014;
const LAMP_REACH: f32 = 1.2;

/// Splash crowns: the spawn radius (yd), the share of nearby landings that throw one at the top
/// grade, the live cap, and the droplets per crown.
const CROWN_R: f32 = 14.0;
const CROWN_SHARE: f32 = 0.2;
const CROWN_CAP: usize = 240;
const CROWN_DROPS: usize = 6;
/// Gravity on the flung droplets, yd/s².
const GRAVITY: f32 = 10.7;

/// One splash crown.
#[derive(Clone, Copy)]
pub(super) struct Crown {
    pos: Vec3,
    age: f32,
    life: f32,
    n: u8,
    vel: [Vec3; CROWN_DROPS],
    size: f32,
}

/// Spawns crowns at this frame's new rain landings near the eye: `grade` is 0 (light rain, none)
/// .. 1 (heavy); `open(p)` is 1 under open sky, 0 under a roof.
pub(super) fn spawn_crowns(
    crowns: &mut Vec<Crown>,
    patters: &[Patter],
    dt: f32,
    eye: Vec3,
    grade: f32,
    rng: &mut u32,
    open: impl Fn(Vec3) -> f32,
) {
    if grade <= 0.0 {
        return;
    }
    let share = CROWN_SHARE * grade;
    for p in patters {
        if crowns.len() >= CROWN_CAP {
            break;
        }
        // Landed this frame (their age has just been stepped once).
        if p.age > dt * 1.01 + 1e-4 {
            continue;
        }
        if (p.pos - eye).length_squared() > CROWN_R * CROWN_R || rand01(rng) >= share {
            continue;
        }
        if open(p.pos + Vec3::Y * 0.4) < 0.5 {
            continue;
        }
        let n = 4 + (rand01(rng) * 3.0) as usize;
        let mut vel = [Vec3::ZERO; CROWN_DROPS];
        let a0 = rand01(rng) * std::f32::consts::TAU;
        for (k, v) in vel.iter_mut().enumerate().take(n.min(CROWN_DROPS)) {
            let a = a0 + k as f32 / n as f32 * std::f32::consts::TAU + (rand01(rng) - 0.5) * 0.6;
            let h = 0.5 + 0.7 * rand01(rng);
            *v = Vec3::new(a.cos() * h, 1.0 + 0.9 * rand01(rng), a.sin() * h);
        }
        crowns.push(Crown {
            pos: p.pos,
            age: 0.0,
            life: 0.15 + 0.15 * rand01(rng),
            n: n.min(CROWN_DROPS) as u8,
            vel,
            size: 0.8 + 0.4 * rand01(rng),
        });
    }
}

pub(super) fn step_crowns(crowns: &mut Vec<Crown>, dt: f32) {
    crowns.retain_mut(|c| {
        c.age += dt;
        c.age < c.life
    });
}

/// The light a droplet catches at `p`: the sun or moon (`sky`, gamma 0..1) and the nearby lamps.
fn glint_at(p: Vec3, sky: Vec3, lamps: &[ResolvedPointLight]) -> Vec3 {
    let mut g = sky;
    for l in lamps {
        let reach = (l.range * LAMP_REACH).max(1.0);
        let d = p.distance(l.position);
        if d < reach {
            let f = 1.0 - d / reach;
            g += (l.color / l.color.max_element().max(1.0)) * (f * f * 1.6);
        }
    }
    g.min(Vec3::splat(1.6))
}

/// The view terms the near layer needs.
pub(super) struct NearView {
    pub(super) eye: Vec3,
    pub(super) right: Vec3,
    pub(super) up: Vec3,
    /// The droplet body tint (gamma): fog colour leaned toward the scene light.
    pub(super) tint: Vec3,
    /// The sun/moon glint colour (gamma).
    pub(super) sky_glint: Vec3,
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The near droplets (camera-relative quads, alpha blend) and, into `glints`, their specular dots
/// (camera-relative quads, additive). `tilt` is the streak law's slant of the anti-velocity.
pub(super) fn push_near_drops(
    out: &mut Vec<EffectVertex>,
    glints: &mut Vec<EffectVertex>,
    drops: &[Drop],
    tilt: bevy::math::Quat,
    view: &NearView,
    lamps: &[ResolvedPointLight],
    // MONKEY (rain types): drizzle droplets are thin, short and faint; heavy ones long and fat.
    look: &super::look::RainLook,
) {
    let mut n = 0usize;
    for d in drops {
        if n >= NEAR_CAP {
            break;
        }
        let rel = d.pos - view.eye;
        let dist = rel.length();
        if dist >= NEAR_R || dist < 0.2 {
            continue;
        }
        n += 1;
        let alpha = smoothstep(0.25, 0.9, dist) * (1.0 - smoothstep(NEAR_R - 2.0, NEAR_R, dist))
            * look.alpha;
        if alpha <= 0.01 {
            continue;
        }
        let anti_vel = tilt * -d.vel.normalize_or(Vec3::NEG_Y);
        let to_cam = (-rel).normalize_or(Vec3::Z);
        let side = to_cam.cross(anti_vel).normalize_or(view.right) * (DROP_HALF_W * look.width);
        let head = rel;
        let tail = rel + anti_vel * (2.0 * DROP_HALF_LEN * look.len);
        let light = glint_at(d.pos, view.sky_glint, lamps);
        let c = (view.tint + light * 0.25).min(Vec3::splat(1.0));
        // Perimeter order (bl, br, tr, tl): the head at v = 1, the blurred tail at v = 0.
        for (pos, uv) in [
            (head - side, [0.0, 1.0]),
            (head + side, [1.0, 1.0]),
            (tail + side, [1.0, 0.0]),
            (tail - side, [0.0, 0.0]),
        ] {
            out.push(EffectVertex {
                pos: pos.to_array(),
                uv,
                color: [c.x, c.y, c.z, alpha],
            });
        }
        // The glint: a small hot dot near the head, as strong as the light it catches.
        let lum = light.max_element();
        if lum > 0.05 {
            let at = head + anti_vel * (DROP_HALF_LEN * 0.35) + side * 0.4;
            let (r, u) = (view.right * GLINT_HALF, view.up * GLINT_HALF);
            let g = (light / lum.max(1.0)).min(Vec3::ONE);
            let a = (alpha * lum.min(1.0) * 0.9).min(1.0);
            for (pos, uv) in [
                (at - r - u, [0.0, 1.0]),
                (at + r - u, [1.0, 1.0]),
                (at + r + u, [1.0, 0.0]),
                (at - r + u, [0.0, 0.0]),
            ] {
                glints.push(EffectVertex {
                    pos: pos.to_array(),
                    uv,
                    color: [g.x, g.y, g.z, a],
                });
            }
        }
    }
}

/// The splash crowns: the flung droplets (camera-relative dots, alpha) and the ripple rings
/// (camera-relative flat quads, alpha) into `rings`.
pub(super) fn push_crowns(
    dots: &mut Vec<EffectVertex>,
    rings: &mut Vec<EffectVertex>,
    crowns: &[Crown],
    view: &NearView,
) {
    // Water reads neutral: the tint's hue mostly traded for a cool grey of its brightness.
    let grey = Vec3::new(0.92, 0.96, 1.0) * view.tint.max_element();
    let c = (view.tint.lerp(grey, 0.6) * 1.2 + view.sky_glint * 0.2).min(Vec3::splat(1.0));
    for k in crowns {
        let t = (k.age / k.life).clamp(0.0, 1.0);
        let fade = 1.0 - smoothstep(0.55, 1.0, t);
        let base = k.pos - view.eye;
        // Droplets on their arcs.
        let half = 0.015 * k.size;
        let (r, u) = (view.right * half, view.up * half);
        for v in k.vel.iter().take(usize::from(k.n)) {
            let p = base + *v * k.age - Vec3::Y * (0.5 * GRAVITY * k.age * k.age);
            if p.y < base.y {
                continue;
            }
            for (pos, uv) in [
                (p - r - u, [0.0, 1.0]),
                (p + r - u, [1.0, 1.0]),
                (p + r + u, [1.0, 0.0]),
                (p - r + u, [0.0, 0.0]),
            ] {
                dots.push(EffectVertex {
                    pos: pos.to_array(),
                    uv,
                    color: [c.x, c.y, c.z, 0.9 * fade],
                });
            }
        }
        // The ripple ring, flat on the ground, growing.
        let rad = (0.08 + 0.42 * t.sqrt()) * k.size;
        let center = base + Vec3::Y * 0.02;
        let (x, z) = (Vec3::X * rad, Vec3::Z * rad);
        let a = 0.7 * (1.0 - t);
        for (pos, uv) in [
            (center - x + z, [0.0, 1.0]),
            (center + x + z, [1.0, 1.0]),
            (center + x - z, [1.0, 0.0]),
            (center - x - z, [0.0, 0.0]),
        ] {
            rings.push(EffectVertex {
                pos: pos.to_array(),
                uv,
                color: [c.x, c.y, c.z, a],
            });
        }
    }
}
