//! MONKEY (floating leaves): leaves fall from the trees that overhang water, land on the surface,
//! lie flat on it and drift downstream with the authored current ([`LiquidFlowField::flow_at`]);
//! on still water they sit, wander a hand's width and slowly turn. Each floats 20 to 40 s and fades
//! out, or fades at once when the current carries it against a bank (out of the water).
//!
//! benilla had no falling-leaf system before this (no ambient/weather leaf emitter, and the M2
//! tree models of the 1.12 data carry no leaf particle emitters that could be queried), so this is
//! a dedicated lightweight system rather than a hook into the M2 particle sim: a fixed pool of
//! [`MAX_LEAVES`] records allocated once, simulated on the CPU, drawn as flat quads into the shared
//! effect stream ([`EffectQuads`]) with a small procedural leaf atlas built at startup.
//!
//! **Where leaves come from.** Every [`TREE_SCAN_PERIOD`] s the M2 tree placements within
//! [`SCAN_RADIUS`] of the camera are collected (`Placements::monkey_leaf_trees`, classified by
//! model name, [`leaf_tree_path`]) and kept only when water lies under their canopy. Leaves spawn
//! under those canopies, over water only, at a rate proportional to the number of such trees
//! ([`SPAWN_PER_TREE`], capped at [`SPAWN_MAX_RATE`]). A teleport (or the first trees found) runs a
//! short prewarm so a fresh view already shows leaves on the water.
//!
//! **Gates.** Enhanced and High water only: at `Classic` the pool is emptied and nothing is pushed,
//! so the Classic frame is the frame it was before this module existed. `WOW_NO_LEAVES` turns it
//! off; `WOW_LEAVES_LOG=1` prints a 1 Hz census.
//!
//! **Known limits.** Inland water has no vertex swell, so a leaf bobs on a small private sine; on
//! the open sea it does not follow the CPU swell mirror (`waves.rs`). WMO pools are not floated on
//! (outdoor ADT liquid only). Leaves fall straight down a fluttering line: no wind drift yet.

use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

use crate::particles::buffer::{
    begin_effect_frame, EffectBlend, EffectDrawSpec, EffectFog, EffectLighting, EffectQuads,
    EffectVertex,
};
use crate::particles::emit::rand01;
use crate::view::WorldCamera;

use super::flow::LiquidFlowField;
use super::query::{water_surface_at, LiquidClaim, WaterChunkInfo};
use super::spatial::WaterIndex;

/// The pool size: never more leaves than this, alive or falling.
pub(crate) const MAX_LEAVES: usize = 256;
/// A floating leaf's life on the water, seconds, uniform in this range.
const FLOAT_LIFE: (f32, f32) = (20.0, 40.0);
/// Fade-in after spawning and fade-out at the end of the life, seconds.
const FADE_IN: f32 = 0.5;
const FADE_OUT: f32 = 2.5;
/// Fade when the leaf is carried out of the water (against a bank), seconds.
const LEAVE_FADE: f32 = 1.2;
/// Falling speed, yd/s, uniform in this range; and the flutter sway amplitude, yd.
const FALL_SPEED: (f32, f32) = (0.8, 1.4);
const SWAY_AMP: f32 = 0.7;
/// A leaf still falling after this long has missed (it is dropped).
const MAX_FALL_TIME: f32 = 25.0;
/// A landing counts only on a surface within this of the one found under the spawn point, yd.
const LANDING_TOLERANCE: f32 = 1.5;
/// The share of the current a leaf takes (a little drag), and its own wander, yd/s.
const FLOW_FOLLOW: f32 = 0.92;
const WANDER: f32 = 0.06;
/// The slow turn of a leaf on still water, rad/s (max), and the extra turn per unit turbulence.
const STILL_SPIN: f32 = 0.25;
const TURB_SPIN: f32 = 1.2;
/// The bob on the surface: amplitude yd, angular frequency rad/s; and the lift above the surface.
const BOB_AMP: f32 = 0.025;
const BOB_W: f32 = 1.6;
const LIFT: f32 = 0.03;
/// A leaf's quad edge, yd.
const LEAF_EDGE: (f32, f32) = (0.40, 0.65);
/// The flow field is sampled for one leaf every this many frames (staggered).
const FLOW_EVERY: u32 = 4;

/// Trees are collected this often, within this radius of the camera, at most this many.
const TREE_SCAN_PERIOD: f32 = 2.0;
const SCAN_RADIUS: f32 = 120.0;
const MAX_TREES: usize = 384;
/// The canopy reach around a trunk at placement scale 1, yd, and the spawn height above water.
const CANOPY_REACH: f32 = 9.0;
const SPAWN_HEIGHT: (f32, f32) = (3.0, 10.0);
/// Spawns per second per water tree, and the cap on the total rate.
const SPAWN_PER_TREE: f32 = 0.8;
const SPAWN_MAX_RATE: f32 = 6.0;
/// The prewarm a fresh view runs: total seconds and step.
const PREWARM_SECONDS: f32 = 30.0;
const PREWARM_STEP: f32 = 0.25;
/// A one-frame camera move this long is a teleport: the pool is emptied and re-warmed.
const TELEPORT: f32 = 100.0;
/// Leaves further than this from the eye are not drawn.
const DRAW_DIST: f32 = 110.0;

/// Leaf tints, gamma RGB: summer greens to autumn yellows and browns.
const TINTS: [[f32; 3]; 6] = [
    [0.42, 0.52, 0.18],
    [0.55, 0.58, 0.20],
    [0.74, 0.62, 0.20],
    [0.78, 0.46, 0.14],
    [0.55, 0.34, 0.15],
    [0.36, 0.44, 0.16],
];

/// Is this M2 a leafy tree (by its file name)? Plant families without falling leaves, dead and
/// burnt trees, stumps and logs are not.
pub(crate) fn leaf_tree_path(path: &str) -> bool {
    let name = path
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(path)
        .to_ascii_lowercase();
    if !name.contains("tree") {
        return false;
    }
    ![
        "treehut", "stump", "log", "facade", "fallen", "dead", "burnt", "burned", "bare", "snow",
        "palm", "street", "house",
    ]
    .iter()
    .any(|t| name.contains(t))
}

/// The world a leaf lives in: water heights and the current, in Bevy axes.
pub(crate) trait LeafWorld {
    /// The water surface height (Bevy Y) under a Bevy XZ, `None` where it is dry.
    fn surface(&self, xz: Vec2) -> Option<f32>;
    /// The current at a Bevy XZ: velocity in Bevy XZ yd/s, and turbulence 0..1.
    fn flow(&self, xz: Vec2) -> (Vec2, f32);
}

/// A WoW-XY current (`LiquidFlowField::flow_at`) in Bevy XZ: `wow_to_bevy` maps WoW `(x, y, z)` to
/// Bevy `(-y, z, -x)`, so a velocity `(vx, vy)` becomes `(-vy, -vx)`.
pub(crate) fn wow_flow_to_bevy(v: Vec2) -> Vec2 {
    Vec2::new(-v.y, -v.x)
}

/// A Bevy XZ position as WoW XY (`bevy_to_wow`: `(-z, -x, y)`).
pub(crate) fn bevy_xz_to_wow(xz: Vec2) -> Vec2 {
    Vec2::new(-xz.y, -xz.x)
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
enum LeafState {
    #[default]
    Dead,
    Falling,
    Floating,
}

#[derive(Clone, Copy, Default, Debug)]
struct Leaf {
    state: LeafState,
    /// Bevy world position: falling, the sway's centre line; floating, the rest point on the
    /// surface (no bob, no lift).
    pos: Vec3,
    fall_speed: f32,
    sway_dir: Vec2,
    sway_w: f32,
    phase: f32,
    /// The water height found under the spawn point.
    landing_y: f32,
    yaw: f32,
    spin: f32,
    /// Seconds since spawning (falling) or landing (floating).
    age: f32,
    /// The floating life.
    life: f32,
    /// Seconds into the leave-the-water fade; negative while still afloat.
    leaving: f32,
    /// The last sampled current (Bevy XZ yd/s) and turbulence.
    flow: Vec2,
    turb: f32,
    edge: f32,
    cell: u8,
    tint: u8,
}

impl Leaf {
    /// Where the sway puts a falling leaf at clock `t` (Bevy XZ).
    fn sway_xz(&self, t: f32) -> Vec2 {
        self.pos.xz() + self.sway_dir * (SWAY_AMP * (self.phase + t * self.sway_w).sin())
    }

    /// The draw weight: fade-in, end-of-life fade, leave-the-water fade.
    fn alpha(&self) -> f32 {
        match self.state {
            LeafState::Dead => 0.0,
            LeafState::Falling => (self.age / FADE_IN).clamp(0.0, 1.0),
            LeafState::Floating => {
                let end = ((self.life - self.age) / FADE_OUT).clamp(0.0, 1.0);
                let leave = if self.leaving >= 0.0 {
                    1.0 - (self.leaving / LEAVE_FADE).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                end * leave
            }
        }
    }
}

/// One water tree: its trunk base (Bevy world) and canopy reach (yd).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LeafTree {
    pub base: Vec3,
    pub reach: f32,
}

/// The pool and its spawner state.
#[derive(Resource)]
pub(crate) struct FloatingLeaves {
    leaves: Vec<Leaf>,
    rng: u32,
    /// The field's own clock (seconds of simulation).
    clock: f32,
    frame: u32,
    trees: Vec<LeafTree>,
    /// Candidate trees from the last scan, before the water test; reused.
    scan: Vec<(Vec3, f32)>,
    scan_in: f32,
    /// The last scan's `(placements, M2s in the radius)`, for the census.
    scan_stats: (usize, usize),
    spawn_debt: f32,
    last_eye: Option<Vec3>,
    warm: bool,
    off: bool,
    /// `WOW_WATER=0|1|2`, the run's tier override. `liquid::scene_depth` applies it to
    /// [`benilla_assets::WaterQuality`] only in `Last`, after the video bridge has re-written the
    /// setting in `Update`, so an `Update` reader sees the setting, not the override.
    tier_override: Option<u8>,
    log: bool,
    log_at: f64,
    /// The leaf atlas, built on first use: a Classic run never adds it (no asset, no id shift).
    atlas: Option<Handle<Image>>,
}

impl Default for FloatingLeaves {
    fn default() -> Self {
        Self {
            leaves: vec![Leaf::default(); MAX_LEAVES],
            rng: 0x1eaf_5eed,
            clock: 0.0,
            frame: 0,
            trees: Vec::with_capacity(MAX_TREES),
            scan: Vec::with_capacity(MAX_TREES * 4),
            scan_in: 0.0,
            scan_stats: (0, 0),
            spawn_debt: 0.0,
            last_eye: None,
            warm: false,
            off: std::env::var_os("WOW_NO_LEAVES").is_some(),
            tier_override: std::env::var("WOW_WATER")
                .ok()
                .and_then(|v| v.parse::<u8>().ok())
                .filter(|v| *v <= 2),
            log: std::env::var("WOW_LEAVES_LOG").is_ok_and(|v| v == "1"),
            log_at: 0.0,
            atlas: None,
        }
    }
}

impl FloatingLeaves {
    /// Leaves run on Enhanced and High only, and not when switched off.
    fn active(&self, quality: &benilla_assets::WaterQuality) -> bool {
        !self.off && self.tier_override.unwrap_or(quality.0) >= 1
    }

    fn clear(&mut self) {
        for l in &mut self.leaves {
            l.state = LeafState::Dead;
        }
        self.spawn_debt = 0.0;
    }

    fn count(&self, state: LeafState) -> usize {
        self.leaves.iter().filter(|l| l.state == state).count()
    }

    /// Keep the trees whose canopy overhangs water, from `self.scan`.
    fn keep_water_trees(&mut self, world: &impl LeafWorld) {
        self.trees.clear();
        for &(base, scale) in &self.scan {
            if self.trees.len() == MAX_TREES {
                break;
            }
            let reach = CANOPY_REACH * scale.clamp(0.5, 2.5);
            // The trunk and two rings of six points under the canopy.
            let wet = (0..13).any(|k| {
                let off = if k == 0 {
                    Vec2::ZERO
                } else {
                    let ring = if k <= 6 { reach } else { reach * 0.55 };
                    Vec2::from_angle(k as f32 * std::f32::consts::TAU / 6.0 + 0.5 * (k > 6) as u8 as f32)
                        * ring
                };
                world
                    .surface(base.xz() + off)
                    // A tree far above the water (on a cliff) does not drop leaves into it.
                    .is_some_and(|s| base.y - s < 8.0)
            });
            if wet {
                self.trees.push(LeafTree { base, reach });
            }
        }
    }

    /// Drop one new leaf under a random water tree. False when no tree, no free slot, or the spot
    /// picked is dry.
    fn try_spawn(&mut self, world: &impl LeafWorld) -> bool {
        if self.trees.is_empty() {
            return false;
        }
        let Some(slot) = self.leaves.iter().position(|l| l.state == LeafState::Dead) else {
            return false;
        };
        let rng = &mut self.rng;
        let tree = self.trees[((rand01(rng) * self.trees.len() as f32) as usize)
            .min(self.trees.len() - 1)];
        let r = rand01(rng).sqrt() * tree.reach;
        let xz = tree.base.xz() + Vec2::from_angle(rand01(rng) * std::f32::consts::TAU) * r;
        let Some(surface) = world.surface(xz) else {
            return false;
        };
        let height = SPAWN_HEIGHT.0 + rand01(rng) * (SPAWN_HEIGHT.1 - SPAWN_HEIGHT.0);
        let leaf = Leaf {
            state: LeafState::Falling,
            pos: Vec3::new(xz.x, surface + height, xz.y),
            fall_speed: FALL_SPEED.0 + rand01(rng) * (FALL_SPEED.1 - FALL_SPEED.0),
            sway_dir: Vec2::from_angle(rand01(rng) * std::f32::consts::TAU),
            sway_w: 2.6 + rand01(rng) * 2.4,
            phase: rand01(rng) * std::f32::consts::TAU,
            landing_y: surface,
            yaw: rand01(rng) * std::f32::consts::TAU,
            spin: (rand01(rng) * 2.0 - 1.0) * 2.0,
            age: 0.0,
            life: FLOAT_LIFE.0 + rand01(rng) * (FLOAT_LIFE.1 - FLOAT_LIFE.0),
            leaving: -1.0,
            flow: Vec2::ZERO,
            turb: 0.0,
            edge: LEAF_EDGE.0 + rand01(rng) * (LEAF_EDGE.1 - LEAF_EDGE.0),
            cell: (rand01(rng) * 4.0) as u8 & 3,
            tint: ((rand01(rng) * TINTS.len() as f32) as usize).min(TINTS.len() - 1) as u8,
        };
        self.leaves[slot] = leaf;
        true
    }

    /// Spawn this step's share of new leaves (a few attempts each, as a spot can be dry).
    fn spawn(&mut self, dt: f32, world: &impl LeafWorld) {
        let rate = (self.trees.len() as f32 * SPAWN_PER_TREE).min(SPAWN_MAX_RATE);
        self.spawn_debt = (self.spawn_debt + rate * dt).min(8.0);
        while self.spawn_debt >= 1.0 {
            self.spawn_debt -= 1.0;
            // A canopy only partly over water: a few tries to find a wet spot under it.
            for _ in 0..8 {
                if self.try_spawn(world) {
                    break;
                }
            }
        }
    }

    /// Advance every leaf by `dt`.
    fn step(&mut self, dt: f32, world: &impl LeafWorld) {
        self.clock += dt;
        self.frame = self.frame.wrapping_add(1);
        let t = self.clock;
        let frame = self.frame;
        for (i, leaf) in self.leaves.iter_mut().enumerate() {
            match leaf.state {
                LeafState::Dead => {}
                LeafState::Falling => {
                    leaf.age += dt;
                    leaf.pos.y -= leaf.fall_speed * dt;
                    leaf.yaw += leaf.spin * dt;
                    if leaf.pos.y <= leaf.landing_y {
                        let xz = leaf.sway_xz(t);
                        match world.surface(xz) {
                            Some(s) if (s - leaf.landing_y).abs() < LANDING_TOLERANCE => {
                                leaf.state = LeafState::Floating;
                                leaf.pos = Vec3::new(xz.x, s, xz.y);
                                leaf.age = 0.0;
                                // The tumble's spin settles into a slow turn on the water.
                                leaf.spin = leaf.spin.signum() * STILL_SPIN * (0.3 + 0.7 * (leaf.phase / std::f32::consts::TAU));
                                let (f, turb) = world.flow(xz);
                                leaf.flow = f;
                                leaf.turb = turb;
                            }
                            _ => leaf.state = LeafState::Dead,
                        }
                    } else if leaf.age > MAX_FALL_TIME {
                        leaf.state = LeafState::Dead;
                    }
                }
                LeafState::Floating => {
                    leaf.age += dt;
                    let xz = leaf.pos.xz();
                    if (i as u32).wrapping_add(frame) % FLOW_EVERY == 0 {
                        let (f, turb) = world.flow(xz);
                        leaf.flow = f;
                        leaf.turb = turb;
                    }
                    let wander = Vec2::from_angle(leaf.phase + t * (0.2 + 0.1 * leaf.sway_w))
                        * WANDER;
                    let next = xz + (leaf.flow * FLOW_FOLLOW + wander) * dt;
                    leaf.yaw += leaf.spin * (1.0 + TURB_SPIN / STILL_SPIN * leaf.turb) * dt;
                    if leaf.leaving < 0.0 {
                        match world.surface(next) {
                            Some(s) => leaf.pos = Vec3::new(next.x, s, next.y),
                            // Carried against the bank: it stops there and fades.
                            None => leaf.leaving = 0.0,
                        }
                    } else {
                        leaf.leaving += dt;
                    }
                    if leaf.age >= leaf.life || leaf.leaving >= LEAVE_FADE {
                        leaf.state = LeafState::Dead;
                    }
                }
            }
        }
    }

    /// The drawn corners of one leaf (perimeter order) and its UV cell, at the field's clock.
    fn corners(&self, leaf: &Leaf) -> [Vec3; 4] {
        let t = self.clock;
        let h = leaf.edge * 0.5;
        let (centre, rot) = match leaf.state {
            LeafState::Falling => {
                let xz = leaf.sway_xz(t);
                // The tumble: tilted about its own long axis with the sway.
                let tilt = 0.9 * (leaf.phase + t * leaf.sway_w * 1.3).sin();
                (
                    Vec3::new(xz.x, leaf.pos.y, xz.y),
                    Quat::from_rotation_y(leaf.yaw) * Quat::from_rotation_x(tilt),
                )
            }
            _ => {
                let bob = BOB_AMP * (t * BOB_W + leaf.phase).sin();
                (
                    leaf.pos + Vec3::Y * (LIFT + bob),
                    Quat::from_rotation_y(leaf.yaw),
                )
            }
        };
        let x = rot * Vec3::X * h;
        let z = rot * Vec3::Z * h;
        [centre - x - z, centre + x - z, centre + x + z, centre - x + z]
    }
}

/// The real world: the water index and the flow field.
struct WaterWorld<'a, 'w, 's> {
    index: &'a WaterIndex,
    water: &'a Query<'w, 's, &'static WaterChunkInfo>,
    flow: Option<&'a LiquidFlowField>,
}

impl LeafWorld for WaterWorld<'_, '_, '_> {
    fn surface(&self, xz: Vec2) -> Option<f32> {
        let wow = bevy_xz_to_wow(xz);
        water_surface_at(
            self.index
                .over(wow.x, wow.y)
                .iter()
                .filter_map(|&e| self.water.get(e).ok()),
            [wow.x, wow.y, 0.0],
            LiquidClaim::Outdoors,
        )
    }

    fn flow(&self, xz: Vec2) -> (Vec2, f32) {
        let Some(field) = self.flow else {
            return (Vec2::ZERO, 0.0);
        };
        let (v, turb) = field.flow_at(bevy_xz_to_wow(xz));
        (wow_flow_to_bevy(v), turb)
    }
}

/// The leaf atlas: 2×2 cells of 32×32, white leaves with a darker midrib (the vertex colour tints).
const ATLAS_CELL: usize = 32;

/// Build the procedural atlas texels (RGBA8, gamma).
fn leaf_atlas_texels() -> Vec<u8> {
    let size = ATLAS_CELL * 2;
    let mut px = vec![0u8; size * size * 4];
    // Per cell: (width, tip sharpness, curl).
    let shapes = [(0.42, 0.8, 0.00), (0.30, 1.1, 0.10), (0.50, 0.6, -0.08), (0.36, 0.9, 0.05)];
    for (c, &(width, sharp, curl)) in shapes.iter().enumerate() {
        let (cx, cy) = ((c % 2) * ATLAS_CELL, (c / 2) * ATLAS_CELL);
        for y in 0..ATLAS_CELL {
            for x in 0..ATLAS_CELL {
                // u along the leaf (-1 stem .. 1 tip), v across.
                let u = (y as f32 + 0.5) / ATLAS_CELL as f32 * 2.2 - 1.1;
                let v = (x as f32 + 0.5) / ATLAS_CELL as f32 * 2.0 - 1.0 - curl * u * u;
                let half = width * (1.0 - u * u).max(0.0).powf(sharp);
                let edge = ((half - v.abs()) * 18.0).clamp(0.0, 1.0);
                // A short stem below the blade.
                let stem = if u < -0.85 && u > -1.08 && v.abs() < 0.035 { 1.0 } else { 0.0 };
                let a = edge.max(stem);
                if a <= 0.0 {
                    continue;
                }
                let midrib = 1.0 - 0.25 * (1.0 - (v.abs() / 0.05).min(1.0));
                let veins = 1.0 - 0.08 * ((u * 9.0 - v.abs() * 6.0).sin().abs() < 0.25) as u8 as f32;
                let rim = 0.85 + 0.15 * (1.0 - v.abs() / half.max(1e-3)).clamp(0.0, 1.0);
                let l = (midrib * veins * rim * 255.0) as u8;
                let i = ((cy + y) * size + cx + x) * 4;
                px[i..i + 4].copy_from_slice(&[l, l, l, (a * 255.0) as u8]);
            }
        }
    }
    px
}

/// The atlas image (RGBA8 gamma, sampled raw).
fn leaf_atlas_image() -> Image {
    let size = (ATLAS_CELL * 2) as u32;
    Image::new(
        Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        leaf_atlas_texels(),
        // Not sRGB: the effect lane samples gamma bytes raw.
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    )
}

/// Scan for water trees, spawn, prewarm and advance the pool.
#[allow(clippy::too_many_arguments)]
fn simulate_leaves(
    mut leaves: ResMut<FloatingLeaves>,
    quality: Res<benilla_assets::WaterQuality>,
    placements: Option<Res<crate::terrain_stream::Placements>>,
    index: Res<WaterIndex>,
    water: Query<&'static WaterChunkInfo>,
    flow: Option<Res<LiquidFlowField>>,
    cam: Query<&GlobalTransform, With<WorldCamera>>,
    time: Res<Time>,
    // The tree scan runs on the wall clock: a capture holds the game clock at zero while the
    // scene streams in, and the trees must be found before it is released.
    real: Res<Time<bevy::time::Real>>,
    mut images: ResMut<Assets<Image>>,
) {
    // Classic, or switched off: an empty pool, nothing drawn.
    if !leaves.active(&quality) {
        if leaves.warm || leaves.last_eye.is_some() {
            leaves.clear();
            leaves.warm = false;
            leaves.last_eye = None;
        }
        return;
    }
    let Ok(cam_tf) = cam.single() else {
        return;
    };
    if leaves.atlas.is_none() {
        leaves.atlas = Some(images.add(leaf_atlas_image()));
    }
    let eye = cam_tf.translation();
    let world = WaterWorld {
        index: &index,
        water: &water,
        flow: flow.as_deref(),
    };
    let leaves = &mut *leaves;
    if leaves
        .last_eye
        .is_some_and(|last| last.distance_squared(eye) > TELEPORT * TELEPORT)
    {
        leaves.clear();
        leaves.warm = false;
        leaves.scan_in = 0.0;
    }
    leaves.last_eye = Some(eye);
    let dt = time.delta_secs().min(0.1);
    leaves.scan_in -= real.delta_secs().min(0.5);
    if leaves.scan_in <= 0.0 {
        leaves.scan_in = TREE_SCAN_PERIOD;
        leaves.scan.clear();
        leaves.scan_stats = placements.as_ref().map_or((0, 0), |p| {
            p.monkey_leaf_trees(eye, SCAN_RADIUS, &mut leaves.scan)
        });
        leaves.keep_water_trees(&world);
        if !leaves.warm && !leaves.trees.is_empty() {
            // A fresh view: run the field forward so the water already carries leaves.
            let steps = (PREWARM_SECONDS / PREWARM_STEP) as u32;
            for _ in 0..steps {
                leaves.spawn(PREWARM_STEP, &world);
                leaves.step(PREWARM_STEP, &world);
            }
            leaves.warm = true;
        }
    }
    leaves.spawn(dt, &world);
    leaves.step(dt, &world);

    if leaves.log {
        let now = time.elapsed_secs_f64();
        if now - leaves.log_at >= 1.0 {
            leaves.log_at = now;
            let nearest = leaves
                .leaves
                .iter()
                .filter(|l| l.state == LeafState::Floating)
                .min_by(|a, b| a.pos.distance_squared(eye).total_cmp(&b.pos.distance_squared(eye)))
                .map(|l| benilla_assets::coords::bevy_to_wow(l.pos));
            info!("MONKEY leaves: nearest floating leaf at WoW {nearest:?}");
            info!(
                "MONKEY leaves: {} water trees ({} trees of {} M2s near, {} placements), {} falling, {} floating, dt {:.4}",
                leaves.trees.len(),
                leaves.scan.len(),
                leaves.scan_stats.1,
                leaves.scan_stats.0,
                leaves.count(LeafState::Falling),
                leaves.count(LeafState::Floating),
                dt
            );
        }
    }
}

/// Emit the live leaves into the effect stream as flat quads.
fn push_leaves(
    leaves: Res<FloatingLeaves>,
    quality: Res<benilla_assets::WaterQuality>,
    cam: Query<(Entity, &GlobalTransform), With<WorldCamera>>,
    mut quads: ResMut<EffectQuads>,
) {
    if !leaves.active(&quality) {
        return;
    }
    let Some(atlas) = leaves.atlas.as_ref().map(Handle::id) else {
        return;
    };
    let Ok((cam_entity, cam_tf)) = cam.single() else {
        return;
    };
    let eye = cam_tf.translation();
    let start = quads.begin();
    let cell = 0.5;
    for leaf in &leaves.leaves {
        if leaf.state == LeafState::Dead {
            continue;
        }
        let alpha = leaf.alpha();
        if alpha <= 0.0 || leaf.pos.distance_squared(eye) > DRAW_DIST * DRAW_DIST {
            continue;
        }
        let tint = TINTS[leaf.tint as usize];
        let color = [tint[0], tint[1], tint[2], alpha];
        let (u0, v0) = ((leaf.cell & 1) as f32 * cell, (leaf.cell >> 1) as f32 * cell);
        let c = leaves.corners(leaf);
        for (pos, uv) in [
            (c[0], [u0, v0]),
            (c[1], [u0 + cell, v0]),
            (c[2], [u0 + cell, v0 + cell]),
            (c[3], [u0, v0 + cell]),
        ] {
            quads.verts.push(EffectVertex {
                pos: pos.to_array(),
                uv,
                color,
            });
        }
    }
    quads.commit_quads(
        start,
        EffectDrawSpec {
            cam: cam_entity,
            texture: atlas,
            blend: EffectBlend::Alpha,
            fog: EffectFog::Scene,
            // Lit by the scene against world up: a floating leaf lies flat in the sun.
            lighting: EffectLighting::Scene,
            anchor: eye,
            // Over every water surface (the water's own foam rung), under near-side transparents.
            bias: crate::sky_order::FOAM_BIAS,
            raster_bias: 0,
            raster_slope: 0.0,
            cam_relative: false,
            no_depth_test: false,
            main_entity: Entity::PLACEHOLDER,
            light: None,
            clip: None,
        },
    );
}

pub(super) fn register(app: &mut App) {
    // ONE system in `Update` (the atlas is built inside it): measured 2026-11-09, adding a second
    // `Update` system here re-orders the schedule enough to change the Classic frame (`cmp` of
    // `water-noon` at `WOW_WATER=0`), even though both return at once on Classic.
    app.init_resource::<FloatingLeaves>()
        .add_systems(Update, simulate_leaves.after(crate::view::CameraPoseSet))
        .add_systems(PostUpdate, push_leaves.after(begin_effect_frame));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A test world: water at `height` wherever `wet(xz)` holds, a uniform current.
    struct Pond<F: Fn(Vec2) -> bool> {
        height: f32,
        wet: F,
        flow: Vec2,
        turb: f32,
    }

    impl<F: Fn(Vec2) -> bool> LeafWorld for Pond<F> {
        fn surface(&self, xz: Vec2) -> Option<f32> {
            (self.wet)(xz).then_some(self.height)
        }
        fn flow(&self, _xz: Vec2) -> (Vec2, f32) {
            (self.flow, self.turb)
        }
    }

    fn pond(flow: Vec2) -> Pond<impl Fn(Vec2) -> bool> {
        Pond {
            height: 50.0,
            wet: |_| true,
            flow,
            turb: 0.0,
        }
    }

    fn field_with_tree(world: &impl LeafWorld) -> FloatingLeaves {
        let mut f = FloatingLeaves::default();
        f.off = false;
        f.scan.push((Vec3::new(0.0, 51.0, 0.0), 1.0));
        f.keep_water_trees(world);
        f
    }

    /// Spawn one leaf that lives (almost) forever, so a test sees drift, not the fade.
    fn spawn_immortal(f: &mut FloatingLeaves, world: &impl LeafWorld) {
        assert!(f.try_spawn(world));
        for l in &mut f.leaves {
            if l.state == LeafState::Falling {
                l.life = 1000.0;
            }
        }
    }

    fn run(f: &mut FloatingLeaves, world: &impl LeafWorld, seconds: f32) {
        let steps = (seconds / 0.05) as u32;
        for _ in 0..steps {
            f.step(0.05, world);
        }
    }

    #[test]
    fn a_falling_leaf_lands_flat_on_the_water() {
        let world = pond(Vec2::ZERO);
        let mut f = field_with_tree(&world);
        spawn_immortal(&mut f, &world);
        assert_eq!(f.count(LeafState::Falling), 1);
        run(&mut f, &world, MAX_FALL_TIME - 1.0);
        assert_eq!(f.count(LeafState::Falling), 0);
        assert_eq!(f.count(LeafState::Floating), 1);
        let leaf = f.leaves.iter().find(|l| l.state == LeafState::Floating).unwrap();
        assert_eq!(leaf.pos.y, 50.0, "it rests on the surface");
        // Flat: every drawn corner within the bob and lift of the surface.
        for c in f.corners(leaf) {
            assert!((c.y - 50.0).abs() <= LIFT + BOB_AMP + 1e-4, "corner {c:?} not flat");
        }
    }

    #[test]
    fn a_leaf_falling_onto_dry_ground_is_dropped() {
        // Spawned over water, then the water is gone: the landing check finds no surface.
        let world = pond(Vec2::ZERO);
        let mut f = field_with_tree(&world);
        assert!(f.try_spawn(&world));
        let dry = Pond {
            height: 50.0,
            wet: |_| false,
            flow: Vec2::ZERO,
            turb: 0.0,
        };
        run(&mut f, &dry, MAX_FALL_TIME + 1.0);
        assert_eq!(f.count(LeafState::Floating), 0);
        assert_eq!(f.count(LeafState::Falling), 0);
    }

    #[test]
    fn a_floating_leaf_drifts_with_the_current() {
        let world = pond(Vec2::new(2.0, 0.0));
        let mut f = field_with_tree(&world);
        spawn_immortal(&mut f, &world);
        run(&mut f, &world, MAX_FALL_TIME - 1.0);
        let start = f.leaves.iter().find(|l| l.state == LeafState::Floating).unwrap().pos;
        run(&mut f, &world, 10.0);
        let leaf = f.leaves.iter().find(|l| l.state == LeafState::Floating);
        let Some(leaf) = leaf else {
            // A short life can end inside the ten seconds only if it began late; lives start at 20.
            panic!("the leaf died while drifting");
        };
        let moved = leaf.pos - start;
        // 10 s at 2 yd/s with a 0.92 follow: ~18.4 yd downstream, the wander adds at most 0.6.
        assert!((moved.x - 18.4).abs() < 1.0, "downstream {moved:?}");
        assert!(moved.z.abs() < 1.0, "across {moved:?}");
    }

    #[test]
    fn on_still_water_a_leaf_sits_and_turns() {
        let world = pond(Vec2::ZERO);
        let mut f = field_with_tree(&world);
        spawn_immortal(&mut f, &world);
        run(&mut f, &world, MAX_FALL_TIME - 1.0);
        let before = *f.leaves.iter().find(|l| l.state == LeafState::Floating).unwrap();
        run(&mut f, &world, 15.0);
        let after = f.leaves.iter().find(|l| l.state == LeafState::Floating).unwrap();
        assert!(after.pos.xz().distance(before.pos.xz()) < 1.0, "it wandered too far");
        assert!((after.yaw - before.yaw).abs() > 0.05, "it does not turn");
        assert!((after.yaw - before.yaw).abs() < STILL_SPIN * 15.0 + 1e-3, "it spins too fast");
    }

    #[test]
    fn a_leaf_carried_out_of_the_water_stops_at_the_bank_and_fades() {
        // Water for x < 5 only, current toward +x.
        let world = Pond {
            height: 50.0,
            wet: |xz: Vec2| xz.x < 5.0,
            flow: Vec2::new(2.0, 0.0),
            turb: 0.0,
        };
        let mut f = FloatingLeaves::default();
        f.trees.push(LeafTree {
            base: Vec3::new(-10.0, 51.0, 0.0),
            reach: 1.0,
        });
        spawn_immortal(&mut f, &world);
        let mut reached_bank = false;
        for _ in 0..1200 {
            f.step(0.05, &world);
            let l = f.leaves.iter().find(|l| l.state != LeafState::Dead);
            match l {
                Some(l) => {
                    assert!(l.pos.x < 5.0, "it crossed the bank: {:?}", l.pos);
                    if l.leaving >= 0.0 {
                        reached_bank = true;
                        assert!(l.alpha() < 1.0 || l.leaving == 0.0);
                    }
                }
                None => break,
            }
        }
        assert!(reached_bank, "it never reached the bank");
        assert_eq!(f.count(LeafState::Floating), 0, "it should have faded at the bank");
    }

    #[test]
    fn a_leaf_fades_out_at_the_end_of_its_life() {
        let world = pond(Vec2::ZERO);
        let mut f = field_with_tree(&world);
        assert!(f.try_spawn(&world));
        run(&mut f, &world, MAX_FALL_TIME + FLOAT_LIFE.1 + 1.0);
        assert_eq!(f.count(LeafState::Floating), 0);
        assert_eq!(f.count(LeafState::Falling), 0);
    }

    #[test]
    fn the_pool_is_capped_and_never_reallocates() {
        let world = pond(Vec2::new(1.0, 0.5));
        let mut f = field_with_tree(&world);
        for _ in 0..200 {
            f.trees.push(f.trees[0]);
        }
        let cap = f.leaves.capacity();
        for _ in 0..400 {
            f.spawn(1.0, &world);
            f.step(0.25, &world);
        }
        let live = f.leaves.iter().filter(|l| l.state != LeafState::Dead).count();
        assert!(live <= MAX_LEAVES);
        assert!(live > 0);
        assert_eq!(f.leaves.len(), MAX_LEAVES);
        assert_eq!(f.leaves.capacity(), cap);
    }

    #[test]
    fn only_trees_over_water_are_kept() {
        let world = Pond {
            height: 50.0,
            wet: |xz: Vec2| xz.x > 100.0,
            flow: Vec2::ZERO,
            turb: 0.0,
        };
        let mut f = FloatingLeaves::default();
        f.scan.push((Vec3::new(0.0, 51.0, 0.0), 1.0));
        f.scan.push((Vec3::new(102.0, 51.0, 0.0), 1.0));
        // Over water but on a cliff 20 yd above it.
        f.scan.push((Vec3::new(105.0, 70.0, 0.0), 1.0));
        f.keep_water_trees(&world);
        assert_eq!(f.trees.len(), 1);
        assert_eq!(f.trees[0].base.x, 102.0);
    }

    #[test]
    fn flow_axes_map_from_wow_to_bevy() {
        // WoW +x (north) is Bevy -z; WoW +y (west) is Bevy -x.
        assert_eq!(wow_flow_to_bevy(Vec2::new(1.0, 0.0)), Vec2::new(0.0, -1.0));
        assert_eq!(wow_flow_to_bevy(Vec2::new(0.0, 1.0)), Vec2::new(-1.0, 0.0));
        let p = benilla_assets::coords::wow_to_bevy([123.0, -45.0, 7.0]);
        assert_eq!(bevy_xz_to_wow(p.xz()), Vec2::new(123.0, -45.0));
    }

    #[test]
    fn tree_names_are_classified() {
        assert!(leaf_tree_path("World\\Azeroth\\Elwynn\\PassiveDoodads\\Trees\\ElwynnTree01.m2"));
        assert!(leaf_tree_path("world/generic/trees/oaktree02.m2"));
        assert!(!leaf_tree_path("World\\Azeroth\\Duskwood\\Trees\\DuskwoodDeadTree01.m2"));
        assert!(!leaf_tree_path("World\\Generic\\Stump\\TreeStump01.m2"));
        assert!(!leaf_tree_path("World\\Kalimdor\\Tanaris\\PalmTree01.m2"));
        assert!(!leaf_tree_path("World\\Generic\\Bush01.m2"));
    }

    #[test]
    fn the_atlas_has_four_opaque_leaves() {
        let px = leaf_atlas_texels();
        let size = ATLAS_CELL * 2;
        for c in 0..4 {
            let (cx, cy) = ((c % 2) * ATLAS_CELL, (c / 2) * ATLAS_CELL);
            let centre = ((cy + ATLAS_CELL / 2) * size + cx + ATLAS_CELL / 2) * 4;
            assert!(px[centre + 3] > 200, "cell {c} centre is not leaf");
            let corner = (cy * size + cx) * 4;
            assert_eq!(px[corner + 3], 0, "cell {c} corner is not clear");
        }
    }
}
