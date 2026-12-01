//! MONKEY (ambient): the camera-local particle layers on the shared effect stream, after the
//! precipitation's pattern (`crate::weather::precip`): fixed pools that wrap around the camera,
//! simulated in `Update`, pushed as camera-relative quads in `PostUpdate`.
//!
//! - Ground fog: wide, low, upright-billboard puffs on the terrain heightfield, drifting with the
//!   shared wind, coloured from the live fog colour (warm at dawn) and the scene ambient.
//! - Ash: grey flakes falling and fluttering (lit), plus orange embers rising (additive).
//! - Dust: red motes blown sideways by the wind (lit).
//! - Leaves: tumbling 3-D quads, more in gusts, lying and fading where they land. Ashenvale and
//!   Feralas mostly use the game's own `particles\leaf64.blp`; the rest a procedural white leaf
//!   tinted per palette.
//!
//! Each pool's visible share follows `strength · weatherDensity gain` per index with a soft edge,
//! so a strength change fades particles in and out instead of popping. Nothing is simulated while
//! a layer's share is zero.

use bevy::prelude::*;

use crate::lighting::WowLighting;
use crate::particles::buffer::{
    begin_effect_frame, EffectBlend, EffectDrawSpec, EffectFog, EffectLighting, EffectQuads,
    EffectVertex,
};
use crate::view::WorldCamera;
use crate::wind::WindField;
use crate::world_point::TerrainHeights;

use super::{textures, AmbientState, AmbientTick, LeafPalette};

// ===== Pool sizes and fields =====
const FOG_MAX: usize = 150;
const FOG_HALF: f32 = 60.0;
const ASH_MAX: usize = 650;
const ASH_HALF: f32 = 36.0;
const EMBER_MAX: usize = 90;
const EMBER_HALF: f32 = 30.0;
const DUST_MAX: usize = 450;
const DUST_HALF: f32 = 36.0;
const LEAF_MAX: usize = 240;
const LEAF_HALF: f32 = 22.0;

/// The sprite textures; the stream withholds a draw until its texture loads.
#[derive(Resource)]
struct AmbientAssets {
    puff: Handle<Image>,
    dot: Handle<Image>,
    flake: Handle<Image>,
    leaf: Handle<Image>,
    /// The game's green leaf (`particles\leaf64.blp`, 64², 8-bit alpha).
    game_leaf: Handle<Image>,
}

#[derive(Clone, Copy, Default)]
struct Puff {
    pos: Vec3,
    ground: f32,
    half_w: f32,
    half_h: f32,
    drift: Vec2,
    age: f32,
    live: bool,
}

#[derive(Clone, Copy, Default)]
struct Mote {
    pos: Vec3,
    vel: Vec3,
    ground: f32,
    age: f32,
    life: f32,
    size: f32,
    phase: f32,
    spin: f32,
    color: [f32; 3],
    live: bool,
}

#[derive(Clone, Copy, Default)]
struct Leaf {
    pos: Vec3,
    fall: f32,
    sway_axis: Vec2,
    sway_amp: f32,
    sway_freq: f32,
    spin_axis: Vec3,
    spin: f32,
    yaw: f32,
    size: f32,
    age: f32,
    /// Seconds since landing, `None` while falling.
    landed: Option<f32>,
    rot: Quat,
    color: [f32; 3],
    game_tex: bool,
    live: bool,
}

#[derive(Resource)]
struct AmbientPools {
    fog: Vec<Puff>,
    ash: Vec<Mote>,
    embers: Vec<Mote>,
    dust: Vec<Mote>,
    leaves: Vec<Leaf>,
    rng: u32,
    /// The round-robin cursor for the ash ground refresh.
    ground_cursor: usize,
    clock: f32,
}

impl Default for AmbientPools {
    fn default() -> Self {
        Self {
            fog: vec![Puff::default(); FOG_MAX],
            ash: vec![Mote::default(); ASH_MAX],
            embers: vec![Mote::default(); EMBER_MAX],
            dust: vec![Mote::default(); DUST_MAX],
            leaves: vec![Leaf::default(); LEAF_MAX],
            rng: 0x2545_F491,
            ground_cursor: 0,
            clock: 0.0,
        }
    }
}

fn rand01(rng: &mut u32) -> f32 {
    let mut x = *rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *rng = x;
    (x >> 8) as f32 / (1u32 << 24) as f32
}

fn rand_range(rng: &mut u32, lo: f32, hi: f32) -> f32 {
    lo + (hi - lo) * rand01(rng)
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The visible share of pool index `i` for a float active count: a one-index soft edge.
fn share(active: f32, i: usize) -> f32 {
    (active - i as f32).clamp(0.0, 1.0)
}

/// Wraps `v` into `[center − half, center + half)`; true when it moved.
fn wrap(v: &mut f32, center: f32, half: f32) -> bool {
    let d = *v - center;
    if d >= half {
        *v -= 2.0 * half * ((d + half) / (2.0 * half)).floor();
        true
    } else if d < -half {
        *v += 2.0 * half * ((half - d) / (2.0 * half)).floor();
        true
    } else {
        false
    }
}

fn setup_ambient(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut images: ResMut<Assets<Image>>,
    existing: Option<Res<AmbientAssets>>,
) {
    if existing.is_some() {
        return;
    }
    commands.insert_resource(AmbientAssets {
        puff: images.add(textures::fog_puff()),
        dot: images.add(textures::glow_dot()),
        flake: images.add(textures::ash_flake()),
        leaf: images.add(textures::leaf()),
        game_leaf: asset_server.load("mpq://particles/leaf64.blp"),
    });
    commands.insert_resource(AmbientPools::default());
}

fn ground_at(heights: &TerrainHeights, p: Vec3, fallback: f32) -> f32 {
    heights.under(p).unwrap_or(fallback)
}

#[allow(clippy::too_many_arguments)] // a Bevy system's full input set
fn simulate_ambient(
    time: Res<Time>,
    state: Res<AmbientState>,
    wind: Option<Res<WindField>>,
    heights: TerrainHeights,
    cam: Query<&GlobalTransform, With<WorldCamera>>,
    mut pools: Option<ResMut<AmbientPools>>,
) {
    let Some(pools) = pools.as_deref_mut() else {
        return;
    };
    let Ok(cam_tf) = cam.single() else { return };
    let dt = time.delta_secs().min(0.1);
    if dt <= 0.0 || state.indoors {
        return;
    }
    pools.clock += dt;
    let clock = pools.clock;
    let cam_pos = cam_tf.translation();
    let gain = state.density_gain;
    let sample = wind.as_deref().map(|w| w.sample).unwrap_or_default();
    let wdir = Vec3::new(sample.dir.x, 0.0, sample.dir.y);
    let gust = sample.gust.clamp(0.0, 1.0);
    let AmbientPools {
        fog,
        ash,
        embers,
        dust,
        leaves,
        rng,
        ground_cursor,
        ..
    } = pools;

    // ===== Ground fog =====
    let fog_active = FOG_MAX as f32 * gain.max(0.35) * state.fog;
    if fog_active > 0.0 {
        let drift = wdir * (0.5 + 0.6 * gust);
        for (i, p) in fog.iter_mut().enumerate() {
            if share(fog_active, i) <= 0.0 {
                p.live = false;
                continue;
            }
            if !p.live {
                p.live = true;
                p.pos = cam_pos
                    + Vec3::new(
                        rand_range(rng, -FOG_HALF, FOG_HALF),
                        0.0,
                        rand_range(rng, -FOG_HALF, FOG_HALF),
                    );
                // MONKEY (ambient 3): banks 16-30 yd wide and 3.6-6.4 yd tall, sitting on the
                // ground; the dense body hugs the first two yards.
                p.half_w = rand_range(rng, 8.0, 15.0);
                p.half_h = rand_range(rng, 1.8, 3.2);
                p.drift = Vec2::new(rand_range(rng, -0.3, 0.3), rand_range(rng, -0.3, 0.3));
                p.age = 0.0;
                p.ground = ground_at(&heights, p.pos, cam_pos.y - 2.0);
            }
            p.age += dt;
            p.pos.x += (drift.x + p.drift.x) * dt;
            p.pos.z += (drift.z + p.drift.y) * dt;
            let wrapped = wrap(&mut p.pos.x, cam_pos.x, FOG_HALF)
                | wrap(&mut p.pos.z, cam_pos.z, FOG_HALF);
            let g = ground_at(&heights, p.pos, p.ground);
            if wrapped {
                p.age = 0.0;
                p.ground = g;
            } else {
                // Eased so a puff glides over a step in the heightfield.
                p.ground += (g - p.ground) * (dt * 2.0).min(1.0);
            }
            // The quad's bottom edge just under the ground: its feathered foot meets the terrain
            // and the dense body (the texture's low ellipse) hugs the first yard or two.
            p.pos.y = p.ground + p.half_h * 0.92;
        }
    } else {
        fog.iter_mut().for_each(|p| p.live = false);
    }

    // ===== Ash flakes =====
    let ash_active = ASH_MAX as f32 * gain * state.ash;
    if ash_active > 0.0 {
        let n = ash.len();
        // Refresh an eighth of the grounds per frame.
        for k in 0..n / 8 {
            let i = (*ground_cursor + k) % n;
            if ash[i].live {
                ash[i].ground = ground_at(&heights, ash[i].pos, ash[i].ground);
            }
        }
        *ground_cursor = (*ground_cursor + n / 8) % n;
        let push = wdir * (0.6 + 1.6 * gust);
        for (i, m) in ash.iter_mut().enumerate() {
            if share(ash_active, i) <= 0.0 && !m.live {
                continue;
            }
            let respawn = !m.live || m.pos.y < m.ground || m.pos.y < cam_pos.y - 18.0;
            if respawn {
                if share(ash_active, i) <= 0.0 {
                    m.live = false;
                    continue;
                }
                m.live = true;
                m.pos = cam_pos
                    + Vec3::new(
                        rand_range(rng, -ASH_HALF, ASH_HALF),
                        rand_range(rng, 4.0, 26.0),
                        rand_range(rng, -ASH_HALF, ASH_HALF),
                    );
                m.vel = Vec3::new(0.0, -rand_range(rng, 0.45, 1.1), 0.0);
                m.size = rand_range(rng, 0.06, 0.13);
                m.phase = rand_range(rng, 0.0, std::f32::consts::TAU);
                m.spin = rand_range(rng, -2.0, 2.0);
                m.age = 0.0;
                m.ground = ground_at(&heights, m.pos, cam_pos.y - 30.0);
                let g = rand_range(rng, 0.3, 0.5);
                m.color = [g, g * 0.97, g * 0.94];
            }
            m.age += dt;
            let flutter = Vec3::new(
                (clock * 1.3 + m.phase).sin(),
                0.0,
                (clock * 1.1 + m.phase * 1.7).cos(),
            ) * 0.35;
            m.pos += (m.vel + push + flutter) * dt;
            if wrap(&mut m.pos.x, cam_pos.x, ASH_HALF) | wrap(&mut m.pos.z, cam_pos.z, ASH_HALF)
            {
                m.ground = ground_at(&heights, m.pos, m.ground);
            }
        }
    } else {
        ash.iter_mut().for_each(|m| m.live = false);
    }

    // ===== Embers =====
    let ember_active = EMBER_MAX as f32 * gain.max(0.35) * state.ash;
    if ember_active > 0.0 {
        let push = wdir * (0.8 + 1.5 * gust);
        for (i, m) in embers.iter_mut().enumerate() {
            if !m.live || m.age >= m.life {
                if share(ember_active, i) <= 0.0 {
                    m.live = false;
                    continue;
                }
                m.live = true;
                let mut p = cam_pos
                    + Vec3::new(
                        rand_range(rng, -EMBER_HALF, EMBER_HALF),
                        0.0,
                        rand_range(rng, -EMBER_HALF, EMBER_HALF),
                    );
                p.y = ground_at(&heights, p, cam_pos.y - 2.0) + rand_range(rng, 0.0, 2.5);
                m.pos = p;
                m.vel = Vec3::new(0.0, rand_range(rng, 0.5, 1.6), 0.0);
                m.life = rand_range(rng, 5.0, 9.0);
                m.size = rand_range(rng, 0.045, 0.09);
                m.phase = rand_range(rng, 0.0, std::f32::consts::TAU);
                m.age = 0.0;
                m.color = [1.0, rand_range(rng, 0.35, 0.6), rand_range(rng, 0.05, 0.15)];
            }
            m.age += dt;
            let jitter = Vec3::new(
                (clock * 2.3 + m.phase).sin(),
                0.0,
                (clock * 1.9 + m.phase * 1.3).cos(),
            ) * 0.5;
            m.pos += (m.vel + push + jitter) * dt;
            wrap(&mut m.pos.x, cam_pos.x, EMBER_HALF);
            wrap(&mut m.pos.z, cam_pos.z, EMBER_HALF);
        }
    } else {
        embers.iter_mut().for_each(|m| m.live = false);
    }

    // ===== Dust motes =====
    let dust_active = DUST_MAX as f32 * gain * state.dust;
    if dust_active > 0.0 {
        let push = wdir * (2.0 + 3.5 * gust);
        for (i, m) in dust.iter_mut().enumerate() {
            if !m.live {
                if share(dust_active, i) <= 0.0 {
                    continue;
                }
                m.live = true;
                let mut p = cam_pos
                    + Vec3::new(
                        rand_range(rng, -DUST_HALF, DUST_HALF),
                        0.0,
                        rand_range(rng, -DUST_HALF, DUST_HALF),
                    );
                m.ground = ground_at(&heights, p, cam_pos.y - 2.0);
                p.y = m.ground + rand_range(rng, 0.2, 12.0);
                m.pos = p;
                m.size = rand_range(rng, 0.07, 0.16);
                m.phase = rand_range(rng, 0.0, std::f32::consts::TAU);
                m.age = 0.0;
                let r = rand_range(rng, 0.5, 0.7);
                m.color = [r, r * 0.45, r * 0.3];
            }
            m.age += dt;
            let bob = Vec3::new(0.0, (clock * 0.9 + m.phase).sin() * 0.3, 0.0);
            m.pos += (push + bob) * dt;
            if wrap(&mut m.pos.x, cam_pos.x, DUST_HALF) | wrap(&mut m.pos.z, cam_pos.z, DUST_HALF)
            {
                // A wrapped mote re-enters at the far edge: re-seat its height and fade it in.
                if share(dust_active, i) <= 0.0 {
                    m.live = false;
                    continue;
                }
                let g = ground_at(&heights, m.pos, m.ground);
                m.pos.y = g + (m.pos.y - m.ground).clamp(0.2, 12.0);
                m.ground = g;
                m.age = 0.0;
            }
        }
    } else {
        dust.iter_mut().for_each(|m| m.live = false);
    }

    // ===== Leaves =====
    let leaf_active = LEAF_MAX as f32 * gain.max(0.35) * state.leaves * (0.7 + 0.6 * gust);
    if leaf_active > 0.0 || leaves.iter().any(|l| l.live) {
        let push = wdir * (0.4 + 2.4 * gust);
        for (i, l) in leaves.iter_mut().enumerate() {
            let done = l.landed.is_some_and(|t| t > LEAF_REST_S);
            // MONKEY (ambient 3): a leaf far above or below the eye never lands near it (a forced
            // layer spawns during the loading screen, at the pre-world camera height, and those
            // leaves then fell for minutes out of sight while the xz wrap kept them "live"):
            // respawn it around the camera.
            let lost = l.live && l.landed.is_none() && (l.pos.y - cam_pos.y).abs() > 45.0;
            if !l.live || done || lost {
                if share(leaf_active, i) <= 0.0 {
                    l.live = false;
                    continue;
                }
                l.live = true;
                let mut p = cam_pos
                    + Vec3::new(
                        rand_range(rng, -LEAF_HALF, LEAF_HALF),
                        0.0,
                        rand_range(rng, -LEAF_HALF, LEAF_HALF),
                    );
                p.y = ground_at(&heights, p, cam_pos.y - 2.0) + rand_range(rng, 3.0, 13.0);
                l.pos = p;
                l.fall = rand_range(rng, 0.7, 1.3);
                let a = rand_range(rng, 0.0, std::f32::consts::TAU);
                l.sway_axis = Vec2::new(a.cos(), a.sin());
                l.sway_amp = rand_range(rng, 0.4, 1.0);
                l.sway_freq = rand_range(rng, 0.7, 1.4);
                l.spin_axis = Vec3::new(
                    rand_range(rng, -1.0, 1.0),
                    rand_range(rng, -0.4, 0.4),
                    rand_range(rng, -1.0, 1.0),
                )
                .normalize_or(Vec3::X);
                l.spin = rand_range(rng, 2.0, 5.0) * if rand01(rng) < 0.5 { -1.0 } else { 1.0 };
                l.yaw = rand_range(rng, 0.0, std::f32::consts::TAU);
                l.size = rand_range(rng, 0.22, 0.34);
                l.age = 0.0;
                l.landed = None;
                let (color, game) = leaf_color(state.leaf_palette, rng);
                l.color = color;
                l.game_tex = game;
            }
            l.age += dt;
            match l.landed.as_mut() {
                Some(t) => *t += dt,
                None => {
                    let s = (l.age * l.sway_freq * std::f32::consts::TAU).sin() * l.sway_amp;
                    let sway = Vec3::new(l.sway_axis.x, 0.0, l.sway_axis.y) * s;
                    // Faster sideways while a sway swings, like a falling leaf's glide.
                    let fall = l.fall * (0.6 + 0.4 * (1.0 - s.abs() / l.sway_amp.max(0.01)));
                    l.pos += (push + sway - Vec3::Y * fall) * dt;
                    l.rot = Quat::from_axis_angle(l.spin_axis, l.spin * l.age)
                        * Quat::from_rotation_y(l.yaw);
                    if wrap(&mut l.pos.x, cam_pos.x, LEAF_HALF)
                        | wrap(&mut l.pos.z, cam_pos.z, LEAF_HALF)
                    {
                        l.age = 0.0; // fade in again at the far edge
                    }
                    let g = ground_at(&heights, l.pos, cam_pos.y - 40.0);
                    if l.pos.y <= g + 0.03 {
                        l.pos.y = g + 0.03;
                        l.landed = Some(0.0);
                        l.rot = Quat::from_rotation_y(l.yaw)
                            * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
                    }
                }
            }
        }
    }
}

/// A landed leaf lies this long (seconds), fading over the last [`LEAF_FADE_S`].
const LEAF_REST_S: f32 = 6.0;
const LEAF_FADE_S: f32 = 3.0;

/// A leaf's tint and whether it uses the game's green leaf texture.
fn leaf_color(palette: LeafPalette, rng: &mut u32) -> ([f32; 3], bool) {
    const AUTUMN: [[f32; 3]; 5] = [
        [0.95, 0.55, 0.15],
        [0.85, 0.30, 0.10],
        [0.95, 0.78, 0.25],
        [0.60, 0.35, 0.15],
        [0.78, 0.45, 0.12],
    ];
    const PALE: [[f32; 3]; 4] = [
        [0.78, 0.74, 0.56],
        [0.66, 0.66, 0.52],
        [0.82, 0.80, 0.68],
        [0.60, 0.58, 0.45],
    ];
    const GOLD: [[f32; 3]; 3] = [[0.88, 0.74, 0.26], [0.72, 0.76, 0.26], [0.56, 0.68, 0.22]];
    // The game leaf is a dark teal green; a warm over-unity tint pulls it toward leaf green-gold.
    const GAME: [[f32; 3]; 3] = [[1.5, 1.35, 1.0], [1.8, 1.5, 0.9], [1.3, 1.3, 1.1]];
    let pick = |n: usize, rng: &mut u32| ((rand01(rng) * n as f32) as usize).min(n - 1);
    match palette {
        LeafPalette::Autumn => (AUTUMN[pick(AUTUMN.len(), rng)], false),
        LeafPalette::Pale => (PALE[pick(PALE.len(), rng)], false),
        LeafPalette::GreenGold => {
            if rand01(rng) < 0.7 {
                (GAME[pick(GAME.len(), rng)], true)
            } else {
                (GOLD[pick(GOLD.len(), rng)], false)
            }
        }
    }
}

/// The scene's matte light on the CPU, as the effect shader's `EFFECT_LIT` computes it (N = world
/// up), floored so a sprite never goes black at night. The ambient draws are unlit on the GPU, like
/// the precipitation's, and carry this in their vertex colour instead.
fn scene_light(l: &WowLighting, floor: f32) -> Vec3 {
    let to_sun = -l.sun_dir.normalize_or(Vec3::NEG_Y);
    let lit = Vec3::from(l.ambient) + Vec3::from(l.diffuse) * to_sun.y.max(0.0);
    lit.clamp(Vec3::ZERO, Vec3::ONE).max(Vec3::splat(floor))
}

/// The ground-fog tint: a pale mist lit by the scene (a cool white times the scene light's
/// brightness, floored so it still reads as mist at night), nudged toward the live fog colour so
/// dawn stays warm and Duskwood stays blue.
/// MONKEY (ambient 3): the old tint (`fog × 1.25 + lit × 0.3`) followed the fog colour, which in a
/// dark zone is nearly the scene's own colour, so the banks vanished against it.
fn fog_tint(l: &WowLighting) -> Vec3 {
    let f = Vec3::from(l.fog_color);
    let lit = scene_light(l, 0.32);
    let bright = lit.max_element().max(f.max_element() * 1.3).clamp(0.32, 0.92);
    let mist = Vec3::new(0.86, 0.9, 0.96) * bright;
    (mist * 0.72 + f * 0.38 + Vec3::splat(0.03)).clamp(Vec3::ZERO, Vec3::ONE)
}

/// Pushes one quad, camera-relative, perimeter order (bl, br, tr, tl).
fn quad(out: &mut Vec<EffectVertex>, c: Vec3, r: Vec3, u: Vec3, color: [f32; 4]) {
    for (pos, uv) in [
        (c - r - u, [0.0, 1.0]),
        (c + r - u, [1.0, 1.0]),
        (c + r + u, [1.0, 0.0]),
        (c - r + u, [0.0, 0.0]),
    ] {
        out.push(EffectVertex {
            pos: pos.to_array(),
            uv,
            color,
        });
    }
}

#[allow(clippy::too_many_arguments)] // a Bevy system's full input set
fn push_ambient(
    pools: Option<Res<AmbientPools>>,
    assets: Option<Res<AmbientAssets>>,
    state: Res<AmbientState>,
    lighting: Res<WowLighting>,
    cam: Query<(Entity, &GlobalTransform), With<WorldCamera>>,
    mut quads: ResMut<EffectQuads>,
    // `WOW_AMBIENT_DUMP`: the 1 s log timer.
    time: Res<Time>,
    images: Res<Assets<Image>>,
    mut dump_acc: Local<f32>,
) {
    let (Some(pools), Some(assets)) = (pools, assets) else {
        return;
    };
    let v_start = quads.verts.len();
    if state.indoors {
        return;
    }
    let Ok((cam_entity, cam_tf)) = cam.single() else {
        return;
    };
    let eye = cam_tf.translation();
    let right = cam_tf.right().as_vec3();
    let up = cam_tf.up().as_vec3();
    let gain = state.density_gain;
    let clock = pools.clock;
    // Unlit on the GPU, like the precipitation's draws (`weather::precip::push_precip`): the light
    // is folded into the vertex colours above a floor, so night never multiplies a sprite to black.
    let spec = |texture: &Handle<Image>, blend: EffectBlend, fog: EffectFog| EffectDrawSpec {
        cam: cam_entity,
        texture: texture.id(),
        blend,
        fog,
        lighting: EffectLighting::None,
        anchor: eye,
        bias: 0.0,
        raster_bias: 0,
        raster_slope: 0.0,
        cam_relative: true,
        no_depth_test: false,
        main_entity: Entity::PLACEHOLDER,
        light: None,
        clip: None,
    };

    // ===== Ground fog: upright billboards turning about world up =====
    let fog_active = FOG_MAX as f32 * gain.max(0.35) * state.fog;
    if fog_active > 0.0 {
        let flat_right = right.with_y(0.0).normalize_or(Vec3::X);
        let c = fog_tint(&lighting);
        let start = quads.begin();
        for (i, p) in pools.fog.iter().enumerate() {
            if !p.live {
                continue;
            }
            let rel = p.pos - eye;
            let d = rel.length();
            let a = FOG_ALPHA
                * share(fog_active, i)
                * smoothstep(0.0, 4.0, p.age)
                * smoothstep(2.0, 9.0, d)
                * (1.0 - smoothstep(FOG_HALF - 16.0, FOG_HALF, d));
            if a <= 0.003 {
                continue;
            }
            quad(
                &mut quads.verts,
                rel,
                flat_right * p.half_w,
                Vec3::Y * p.half_h,
                [c.x, c.y, c.z, a],
            );
        }
        quads.commit_quads(
            start,
            spec(&assets.puff, EffectBlend::Alpha, EffectFog::Scene),
        );
    }

    // ===== Ash flakes (lit) and dust motes (lit) =====
    let mote_light = scene_light(&lighting, 0.3);
    let motes = |out: &mut Vec<EffectVertex>, list: &[Mote], active: f32, half: f32, alpha: f32| {
        for (i, m) in list.iter().enumerate() {
            if !m.live {
                continue;
            }
            let rel = m.pos - eye;
            let d = rel.length();
            let a = alpha
                * share(active, i)
                * smoothstep(0.0, 1.5, m.age)
                * smoothstep(0.4, 1.5, d)
                * (1.0 - smoothstep(half * 0.7, half, d));
            if a <= 0.003 {
                continue;
            }
            // Spin in the screen plane so the ragged flakes tumble.
            let (s, c) = (m.spin * clock + m.phase).sin_cos();
            let r = (right * c + up * s) * m.size;
            let u = (up * c - right * s) * m.size;
            let c = Vec3::from(m.color) * mote_light;
            quad(out, rel, r, u, [c.x, c.y, c.z, a]);
        }
    };
    let ash_active = ASH_MAX as f32 * gain * state.ash;
    if ash_active > 0.0 {
        let start = quads.begin();
        motes(&mut quads.verts, &pools.ash, ash_active, ASH_HALF, 0.9);
        quads.commit_quads(
            start,
            spec(&assets.flake, EffectBlend::Alpha, EffectFog::Scene),
        );
    }
    let dust_active = DUST_MAX as f32 * gain * state.dust;
    if dust_active > 0.0 {
        let start = quads.begin();
        motes(&mut quads.verts, &pools.dust, dust_active, DUST_HALF, 0.55);
        quads.commit_quads(
            start,
            spec(&assets.dot, EffectBlend::Alpha, EffectFog::Scene),
        );
    }

    // ===== Embers (additive, unlit) =====
    let ember_active = EMBER_MAX as f32 * gain.max(0.35) * state.ash;
    if ember_active > 0.0 {
        let start = quads.begin();
        for (i, m) in pools.embers.iter().enumerate() {
            if !m.live {
                continue;
            }
            let rel = m.pos - eye;
            let d = rel.length();
            let life_t = (m.age / m.life.max(0.01)).clamp(0.0, 1.0);
            let flicker = 0.6 + 0.4 * (m.age * 9.0 + m.phase).sin();
            let a = share(ember_active, i)
                * smoothstep(0.0, 0.15, life_t)
                * (1.0 - smoothstep(0.6, 1.0, life_t))
                * flicker
                * smoothstep(0.3, 1.0, d)
                * (1.0 - smoothstep(EMBER_HALF * 0.7, EMBER_HALF, d));
            if a <= 0.003 {
                continue;
            }
            quad(
                &mut quads.verts,
                rel,
                right * m.size,
                up * m.size,
                [m.color[0], m.color[1], m.color[2], a],
            );
        }
        quads.commit_quads(
            start,
            spec(&assets.dot, EffectBlend::Add, EffectFog::Black),
        );
    }

    // ===== Leaves (lit), two draws by texture =====
    if pools.leaves.iter().any(|l| l.live) {
        let leaf_light = scene_light(&lighting, 0.35);
        // MONKEY (ambient 3): a tumbling leaf flashes as its face turns to the sun (either side).
        let to_sun = -lighting.sun_dir.normalize_or(Vec3::NEG_Y);
        let sun_rgb = Vec3::from(lighting.diffuse).clamp(Vec3::ZERO, Vec3::ONE);
        for (game, tex) in [(false, &assets.leaf), (true, &assets.game_leaf)] {
            let start = quads.begin();
            for l in pools.leaves.iter() {
                if !l.live || l.game_tex != game {
                    continue;
                }
                let rel = l.pos - eye;
                let d = rel.length();
                let rest = l
                    .landed
                    .map_or(1.0, |t| 1.0 - smoothstep(LEAF_REST_S - LEAF_FADE_S, LEAF_REST_S, t));
                // The share gates only the spawn: a leaf in the air finishes its fall, so a
                // lull thins the leaves out by attrition, never by popping.
                let a = smoothstep(0.0, 1.5, l.age)
                    * rest
                    * smoothstep(0.3, 1.2, d)
                    * (1.0 - smoothstep(LEAF_HALF * 0.75, LEAF_HALF, d));
                if a <= 0.003 {
                    continue;
                }
                let r = l.rot * Vec3::X * l.size;
                let u = l.rot * Vec3::Y * (l.size * 1.15);
                quad(
                    &mut quads.verts,
                    rel,
                    r,
                    u,
                    {
                        let facing = (l.rot * Vec3::Z).dot(to_sun).abs();
                        let glint = facing * facing * facing * 0.55;
                        let c = (Vec3::from(l.color) * (leaf_light + sun_rgb * glint))
                            .min(Vec3::splat(1.6));
                        [c.x, c.y, c.z, a]
                    },
                );
            }
            quads.commit_quads(
                start,
                spec(tex, EffectBlend::Alpha, EffectFog::Scene),
            );
        }
    }

    if super::dump_enabled() && super::dump_tick(&mut dump_acc, time.delta_secs()) {
        info!(
            "ambient particles: live fog {} ash {} embers {} dust {} leaves {} (falling {}); {} quads pushed; game leaf texture {}",
            pools.fog.iter().filter(|p| p.live).count(),
            pools.ash.iter().filter(|m| m.live).count(),
            pools.embers.iter().filter(|m| m.live).count(),
            pools.dust.iter().filter(|m| m.live).count(),
            pools.leaves.iter().filter(|l| l.live).count(),
            pools.leaves.iter().filter(|l| l.live && l.landed.is_none()).count(),
            (quads.verts.len() - v_start) / 4,
            if images.contains(&assets.game_leaf) { "loaded" } else { "NOT loaded" },
        );
    }
}

/// The ground fog puff's peak alpha; many overlap, so each is thin.
const FOG_ALPHA: f32 = 0.5;

pub(super) fn register(app: &mut App) {
    app.add_systems(
        Update,
        (
            setup_ambient,
            simulate_ambient
                .after(setup_ambient)
                .after(AmbientTick)
                .after(crate::wind::WindTick),
        ),
    )
    .add_systems(PostUpdate, push_ambient.after(begin_effect_frame));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_keeps_points_in_the_box() {
        let mut v = 105.0;
        assert!(wrap(&mut v, 0.0, 50.0));
        assert!((-50.0..50.0).contains(&v), "{v}");
        let mut v = -260.0;
        assert!(wrap(&mut v, 10.0, 50.0));
        assert!((-40.0..60.0).contains(&v), "{v}");
        let mut v = 3.0;
        assert!(!wrap(&mut v, 0.0, 50.0));
    }

    #[test]
    fn share_is_a_soft_edge() {
        assert_eq!(share(10.5, 9), 1.0);
        assert!((share(10.5, 10) - 0.5).abs() < 1e-6);
        assert_eq!(share(10.5, 11), 0.0);
    }

    #[test]
    fn procedural_textures_have_full_mip_chains() {
        let img = textures::leaf();
        assert_eq!(img.texture_descriptor.mip_level_count, 7);
        let len: usize = (0..7).map(|l| (64usize >> l).pow(2) * 4).sum();
        assert_eq!(img.data.as_ref().unwrap().len(), len);
    }
}
