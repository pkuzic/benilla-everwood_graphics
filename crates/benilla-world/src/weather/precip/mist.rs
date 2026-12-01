//! The mist companion every precip type owns in the reference (ctor `0x67a5b0`, spawn
//! `0x67a990`, render `0x67ae20`): up to 128 fog-coloured 12×12 puffs streaming through the
//! camera's height band. The near haze of reference rain is not these puffs, invisible within
//! 6 yd, but the scene fog's storm lerp at `min(1, density·4)` (`update_time_lighting`).

use avian3d::prelude::{SpatialQuery, SpatialQueryFilter};
use bevy::prelude::*;

use crate::weather::{WeatherKind, WeatherState};

use super::pool::{HeightCache, CELL};
use super::{rand01, wow_azimuth_to_bevy, WeatherWind};

/// Mist spawn-rate gain `Q` per kind and leg, in `2·max(density − 0.5, 0)·K·Q` nodes/s: rain
/// `0x80ff9c` = 18 / `0x80ffa0` = 38 (`0x6749e0`), snow `0x80732c` = 24 / `0x80ffd8` = 48
/// (`0x6776c0`). Every scalar on these paths is a per-kind pair.
const MIST_Q_RAIN: f32 = if super::SHADER_LEG { 38.0 } else { 18.0 };
const MIST_Q_SNOW: f32 = if super::SHADER_LEG { 48.0 } else { 24.0 };
/// Node capacity, a ctor argument.
pub(super) const MIST_CAP: usize = 128;
/// Half the 12×12 puff quad (a ctor argument).
const MIST_HALF: f32 = 6.0;
/// Puff floor bias, `z = max(ground, seeded z) + 6` (`0x67a990`): the max makes a volume.
const MIST_FLOOR: f32 = 6.0;
/// Placement box: ctor args {44, 44, 25} stored as-is, so the scatter is ±22 × ±22 × ±12.5.
const MIST_EXT_XY: f32 = 44.0;
const MIST_EXT_Z: f32 = 25.0;
/// Each node's polar motion basis in the wind-heading frame (`0x67a990` draws 1–3; rise
/// `0x807a40`, `0x807334`); it is born `1.5·dir` upstream of the camera (`0x80308c`).
const MIST_AZ_BASE: f32 = -1.57;
const MIST_AZ_SCALE: f32 = 0.349;
/// Per-type radius base and span (ctor arguments).
const MIST_R_RAIN: (f32, f32) = (5.0, 1.2);
const MIST_R_SNOW: (f32, f32) = (9.0, 3.0);
const MIST_DIR_Z_BASE: f32 = 0.333_333_34;
const MIST_DIR_Z_SCALE: f32 = 0.033_333_335;
const MIST_PLACE_SCALE: f32 = 1.5;
/// Per-corner alpha `linearstep(6, 18, corner→cam)·trapezoid`, uncapped: a mid-life puff past
/// 18 yd is fully opaque.
const MIST_ALPHA_NEAR: f32 = 6.0;
const MIST_ALPHA_FAR: f32 = 18.0;
/// Node life, draw 8: `round((2.7 ± 0.15)·1024)` ticks of the 1024 Hz weather clock (`0xc62970`).
const MIST_LIFE_BASE: f32 = 2.7;
const MIST_LIFE_SCALE: f32 = 0.3;
/// The fade trapezoid's ramp length in seconds, not an alpha cap.
const MIST_FADE_S: f32 = 0.4;
/// The tail draw (`0x67a990` draw 7), ±1.667: the isotropic `0.5·dt²·tail` term of the advance.
const MIST_TAIL_SCALE: f32 = 3.333_333_3;
/// Below its follow target a node's `tail` grows 5/3 per frame (`0x80655c`, `0x67b421`), a
/// frame-rate-dependent rise-assist in the reference too.
const MIST_TAIL_RISE: f32 = 5.0 / 3.0;
/// The spawn path lookahead (`0x67a7a0`): `min(64, round(planarSpeed·0.96/CELL))` heights, one
/// grid cell apart along the node's heading, about 1 s of travel (≈5 rain, ≈8 snow).
const MIST_LOOKAHEAD_SPEED_S: f32 = 0.96;
const MIST_LOOKAHEAD_MAX: usize = 64;
/// Slope validity (`0x67a8e1`–`0x67a933`): group `m` fails when `s[m+k] − s[m]` exceeds 0.5,
/// 0.75, 1.0 for k = 1, 2, 3; life is cut to `(valid + 1)/count` of itself, so puffs die at walls.
const MIST_SLOPE_1: f32 = 0.5;
const MIST_SLOPE_2: f32 = 0.75;
const MIST_SLOPE_3: f32 = 1.0;
/// The follow's upward per-frame z step cap (`0x67b433`); its exact scalar order is untraced.
const MIST_Z_STEP_CAP: f32 = 3.0;

// ===== MONKEY (blizzard): snow spindrift (snow with the modern look on) =====
/// Spindrift starts at snow density 0.3 (the reference's knee is 0.5), full rate by 1.
const SPIN_KNEE: f32 = 0.3;
/// The rate's blizzard gain: `1 + this·blizzard` times the reference's snow `Q`.
const SPIN_BLIZZARD_RATE: f32 = 2.5;
/// Extra puffs over [`MIST_CAP`] at blizzard 1: the ground drift fills in.
const SPIN_CAP_EXTRA: f32 = 128.0;
/// Puff floor and vertical scatter at blizzard 1 (the reference: 6 and 25): hugging the ground.
const SPIN_FLOOR_BLIZZARD: f32 = 2.5;
const SPIN_EXT_Z_BLIZZARD: f32 = 8.0;
/// The puff's wind response `base + span·r`, and its own random drift, yd/s.
const SPIN_K_BASE: f32 = 0.8;
const SPIN_K_SPAN: f32 = 0.4;
const SPIN_JITTER: f32 = 1.0;
/// The near alpha ramp's start at blizzard 1 (the reference: 6 yd), and the blizzard alpha.
const SPIN_ALPHA_NEAR_BLIZZARD: f32 = 3.0;
const SPIN_ALPHA_BLIZZARD: f32 = 0.75;
/// How far the puff colour leans from the fog colour toward its own brightest channel (whiter
/// at the same brightness, so night spindrift does not glow).
const SPIN_WHITEN: f32 = 0.6;

// ===== MONKEY (storms): sand dust sheets (sand with `WOW_STORMS` on) =====
/// Sand mist rate gain (nodes/s at density 1, before the storm boost) and its density knee.
const SAND_Q: f32 = 40.0;
const SAND_KNEE: f32 = 0.04;
/// The rate's storm gain, `1 + this·storm`, and the extra puffs over [`MIST_CAP`] at storm 1.
const SAND_STORM_RATE: f32 = 3.0;
const SAND_CAP_EXTRA: f32 = 192.0;
/// Puff floor and vertical scatter, light → storm: low rolling sheets.
const SAND_FLOOR: (f32, f32) = (3.0, 1.2);
const SAND_EXT_Z: (f32, f32) = (10.0, 6.0);
/// Near alpha ramp start and the alpha gain, light → storm: faint wisps, then a wall.
const SAND_ALPHA_NEAR: (f32, f32) = (5.0, 2.0);
const SAND_ALPHA: (f32, f32) = (0.35, 0.8);
/// Puff half-size at storm 1 (the reference's 6 calm): billowing sheets.
const SAND_HALF_STORM: f32 = 10.0;
/// The dust tint (gamma) the puff colour leans to from the fog colour, at the fog's brightness.
pub(super) const SAND_TINT: [f32; 3] = [0.78, 0.6, 0.4];
const SAND_TINT_W: f32 = 0.6;

/// MONKEY (blizzard): is this frame's mist the modern spindrift.
fn spindrift(weather: &WeatherState) -> bool {
    weather.blizzard_on && weather.effect_kind == WeatherKind::Snow
}

/// MONKEY (storms): is this frame's mist the sand dust sheets.
fn sanddrift(weather: &WeatherState) -> bool {
    weather.storms_on && weather.effect_kind == WeatherKind::Sand
}

/// MONKEY (storms): the sand look's strength: the storm, with light sand counting a little.
fn sand_b(weather: &WeatherState) -> f32 {
    weather.sand_storm.max(weather.sand_light * 0.25)
}

fn lerp_pair((a, b): (f32, f32), t: f32) -> f32 {
    a + (b - a) * t
}

// ===== MONKEY (rain types): the heavy-rain curtain =====
/// The curtain lowers the rain mist's density knee by this at strength 1, multiplies its rate by
/// `1 + this·veil`, adds this many puffs to the cap, grows the puffs by this much and leans their
/// drift on the rain wind by this share.
const VEIL_KNEE: f32 = 0.2;
const VEIL_RATE: f32 = 1.5;
const VEIL_CAP_EXTRA: f32 = 64.0;
const VEIL_HALF: f32 = 4.0;
const VEIL_WIND: f32 = 0.6;

/// MONKEY (rain types): the rain-curtain strength this frame, 0 outside plain rain.
fn rain_veil(weather: &WeatherState) -> f32 {
    if weather.effect_kind != WeatherKind::Rain || spindrift(weather) || sanddrift(weather) {
        return 0.0;
    }
    super::look::RainLook::of(weather).veil
}

/// MONKEY (blizzard): the node cap this frame.
fn mist_cap(weather: &WeatherState) -> usize {
    let veil = rain_veil(weather);
    if veil > 0.0 {
        MIST_CAP + (VEIL_CAP_EXTRA * veil.min(1.0)).round() as usize
    } else if spindrift(weather) {
        MIST_CAP + (SPIN_CAP_EXTRA * weather.snow_blizzard).round() as usize
    } else if sanddrift(weather) {
        MIST_CAP + (SAND_CAP_EXTRA * weather.sand_storm).round() as usize
    } else {
        MIST_CAP
    }
}

/// One mist puff.
struct MistNode {
    pos: Vec3,
    /// The wind-yawed motion basis, `pos += dt·dir` per frame: `|dir|` yd/s at any frame rate.
    dir: Vec3,
    /// The isotropic `0.5·dt²·tail` term of the advance.
    tail: f32,
    age: f32,
    /// Seconds, cut short at spawn by the slope walk.
    life: f32,
    /// The ground baked per cell at spawn (`0x67a7a0`); the render reads no grid (`0x67ae20`).
    path: Vec<f32>,
    /// Horizontal speed in yd/s; the path index advances `speed·age/CELL`.
    planar_speed: f32,
    /// MONKEY (blizzard): the follow height over the path ([`MIST_FLOOR`] for the reference).
    floor: f32,
}

/// The mist pool; it spawns only above the 0.5 density knee.
#[derive(Default)]
pub(super) struct Mist {
    nodes: Vec<MistNode>,
    budget: f32,
}

impl Mist {
    /// A type change retires the unborn nodes (`0x67b234`); live ones finish their lives.
    pub(super) fn cut(&mut self) {
        self.budget = 0.0;
    }
}

/// The first invalid group's index, which is how many groups before it were valid.
fn first_invalid_group(path: &[f32]) -> Option<usize> {
    let n = path.len();
    for m in 0..n {
        let jump = |k: usize, lim: f32| m + k < n && path[m + k] - path[m] > lim;
        if jump(1, MIST_SLOPE_1) || jump(2, MIST_SLOPE_2) || jump(3, MIST_SLOPE_3) {
            return Some(m);
        }
    }
    None
}

/// The spawn accumulator, `min(acc + dt·rate, MIST_CAP)` (`0x67b141`–`0x67b1aa`): the raw dt
/// (`0xc62510`) with the fraction kept (`0x67b172`, `0x67b261`), so the mist holds through a
/// hitch while the flakes thin. The ceiling, 128 at all three ctor call sites (`0x67a724`:
/// `0x674645`, `0x677448`, `0x679149`), is a spiral guard, never a budget cap.
#[cfg(test)]
fn accrue(budget: f32, rate: f32, dt: f32) -> f32 {
    accrue_capped(budget, rate, dt, MIST_CAP)
}

/// MONKEY (blizzard): the accumulator under the frame's node cap (`MIST_CAP` for the reference).
fn accrue_capped(budget: f32, rate: f32, dt: f32, cap: usize) -> f32 {
    (budget + rate * dt).min(cap as f32)
}

/// The mist's frame: accrue, spawn one node per whole unit, stream, retire. The 0.5 knee sits on
/// the ramped effect density the drop kinematics read (`effect+0xd0`), not the raw wire grade.
pub(super) fn run_mist(
    mist: &mut Mist,
    weather: &WeatherState,
    wind: &WeatherWind,
    heights: &mut HeightCache,
    spatial: &SpatialQuery,
    filter: &SpatialQueryFilter,
    rng: &mut u32,
    dt: f32,
    cam_pos: Vec3,
) {
    // One grid per effect: cast from the drops' spawn plane, since from the camera an indoor ray
    // starts under the ceiling and fills the room, and two planes would thrash the height cache.
    let cast_plane = cam_pos.y
        + match weather.effect_kind {
            WeatherKind::Snow => super::SNOW_Z_OFF,
            _ => super::RAIN_Z_OFF,
        };
    let (q, (r_base, r_span)) = match weather.effect_kind {
        WeatherKind::Snow => (MIST_Q_SNOW, MIST_R_SNOW),
        _ => (MIST_Q_RAIN, MIST_R_RAIN),
    };
    // Sand takes the rain law here; the reference's sand mist has no 0.5 knee, no ×2 and a
    // 15/4.5 radius.
    let spin = spindrift(weather); // MONKEY (blizzard)
    let sand = sanddrift(weather); // MONKEY (storms)
    let b = if spin { weather.snow_blizzard } else { 0.0 };
    let sb = if sand { sand_b(weather) } else { 0.0 };
    let cap = mist_cap(weather);
    let veil = rain_veil(weather); // MONKEY (rain types)
    let rate = if sand {
        // MONKEY (storms): from a faint knee, boosted by the storm.
        ((weather.effect_density - SAND_KNEE) / (1.0 - SAND_KNEE)).max(0.0)
            * weather.density_gain()
            * SAND_Q
            * (1.0 + SAND_STORM_RATE * weather.sand_storm)
    } else if spin {
        // MONKEY (blizzard): from density 0.3, boosted by the blizzard.
        ((weather.effect_density - SPIN_KNEE) / (1.0 - SPIN_KNEE)).max(0.0)
            * weather.density_gain()
            * q
            * (1.0 + SPIN_BLIZZARD_RATE * b)
    } else if weather.effect_kind != WeatherKind::Fine {
        // MONKEY (rain types): the curtain starts thinner and runs thicker.
        2.0 * (weather.effect_density - (0.5 - VEIL_KNEE * veil.min(1.0))).max(0.0)
            * weather.density_gain()
            * q
            * (1.0 + VEIL_RATE * veil)
    } else {
        0.0
    };
    mist.budget = accrue_capped(mist.budget, rate, dt, cap);
    let yaw = wind.mist_yaw();
    let (floor, ext_z) = if sand {
        (lerp_pair(SAND_FLOOR, sb), lerp_pair(SAND_EXT_Z, sb))
    } else {
        (
            MIST_FLOOR + (SPIN_FLOOR_BLIZZARD - MIST_FLOOR) * b,
            MIST_EXT_Z + (SPIN_EXT_Z_BLIZZARD - MIST_EXT_Z) * b,
        )
    };
    while mist.budget >= 1.0 && mist.nodes.len() < cap {
        mist.budget -= 1.0;
        let (dir, mut pos) = if spin || sand {
            // MONKEY (storms): sand rides the sand wind the same way, rising less.
            let gust = if sand { weather.sand_wind } else { weather.snow_wind };
            let lift = if sand { 0.4 } else { 1.0 - 0.7 * b };
            // MONKEY (blizzard): carried by the snow wind, born upwind by half its travel.
            let k = SPIN_K_BASE + SPIN_K_SPAN * rand01(rng);
            let ja = rand01(rng) * std::f32::consts::TAU;
            let rise = MIST_DIR_Z_BASE + (rand01(rng) - 0.5) * MIST_DIR_Z_SCALE;
            let dir = gust * k
                + Vec3::new(ja.cos(), 0.0, ja.sin()) * SPIN_JITTER
                + Vec3::Y * rise * lift;
            let place = Vec3::new(
                (rand01(rng) - 0.5) * MIST_EXT_XY,
                (rand01(rng) - 0.5) * ext_z,
                (rand01(rng) - 0.5) * MIST_EXT_XY,
            );
            let lead = dir.with_y(0.0) * (MIST_LIFE_BASE * 0.5);
            (dir, cam_pos - lead + place)
        } else {
            // A polar motion basis and a box scatter, both in the wind-heading frame (`0x67a990`).
            let az = MIST_AZ_BASE + (rand01(rng) - 0.5) * MIST_AZ_SCALE;
            let radius = r_base + (rand01(rng) - 0.5) * r_span;
            let rise = MIST_DIR_Z_BASE + (rand01(rng) - 0.5) * MIST_DIR_Z_SCALE;
            // MONKEY (rain types): the curtain drifts with the rain wind.
            let dir = yaw * (wow_azimuth_to_bevy(az) * radius + Vec3::Y * rise)
                + weather.rain_wind * (VEIL_WIND * veil.min(1.0));
            let place = yaw
                * Vec3::new(
                    (rand01(rng) - 0.5) * MIST_EXT_XY,
                    (rand01(rng) - 0.5) * MIST_EXT_Z,
                    (rand01(rng) - 0.5) * MIST_EXT_XY,
                );
            (dir, cam_pos - dir * MIST_PLACE_SCALE + place)
        };
        // Over a building the ground is the roof (the grid is a max from above): rooms never fill.
        let ground = heights.ground_y(pos.x, pos.z, cast_plane, spatial, filter);
        pos.y = floor + pos.y.max(ground);
        // The lookahead: bake the path's ground, then cut life at the first slope jump (a wall).
        let planar = Vec3::new(dir.x, 0.0, dir.z);
        let planar_speed = planar.length();
        let n = ((planar_speed * MIST_LOOKAHEAD_SPEED_S / CELL).round() as usize)
            .min(MIST_LOOKAHEAD_MAX);
        let step = if n > 0 {
            planar / planar_speed * CELL
        } else {
            Vec3::ZERO
        };
        let mut path = Vec::with_capacity(n.max(1));
        path.push(ground);
        for m in 1..n {
            let at = pos + step * m as f32;
            path.push(heights.ground_y(at.x, at.z, cast_plane, spatial, filter));
        }
        let mut life = MIST_LIFE_BASE + (rand01(rng) - 0.5) * MIST_LIFE_SCALE;
        if let Some(valid) = first_invalid_group(&path) {
            if valid == 0 {
                continue; // stillborn (`0x67a96c`)
            }
            life *= (valid + 1) as f32 / path.len() as f32;
        }
        mist.nodes.push(MistNode {
            pos,
            dir,
            tail: (rand01(rng) - 0.5) * MIST_TAIL_SCALE,
            age: 0.0,
            life,
            path,
            planar_speed,
            floor,
        });
    }
    for n in &mut mist.nodes {
        n.age += dt;
        // `pos += dt·dir + 0.5·dt²·tail`; the follow target lerps the baked path (+6), and below
        // it the tail grows and z steps up, capped per frame.
        n.pos += n.dir * dt + Vec3::splat(0.5 * dt * dt * n.tail);
        let idx = (n.planar_speed * n.age / CELL).max(0.0);
        let (lo, hi) = (idx.floor() as usize, idx.ceil() as usize);
        let last = n.path.len() - 1;
        let (a, b) = (n.path[lo.min(last)], n.path[hi.min(last)]);
        let target = a + (b - a) * idx.fract() + n.floor;
        if n.pos.y < target {
            n.tail += MIST_TAIL_RISE;
            n.pos.y = (n.pos.y + MIST_Z_STEP_CAP).min(target);
        }
    }
    mist.nodes.retain(|n| n.age < n.life);
}

/// Mist puffs: 12×12 camera-facing quads in the current fog colour (so drawn fog-off), alpha per
/// corner (`0x67add0`, packed at `0x67ae20`) so a quad beside the camera shows its far corners.
pub(super) fn push_mist(
    out: &mut Vec<crate::particles::buffer::EffectVertex>,
    mist: &Mist,
    cam_right: Vec3,
    cam_up: Vec3,
    cam_pos: Vec3,
    fog_color: [f32; 3],
    weather: &WeatherState,
) {
    // MONKEY (storms): sand sheets grow with the storm, come nearer and take the dust tint.
    let sand = sanddrift(weather);
    let sb = if sand { sand_b(weather) } else { 0.0 };
    let veil = rain_veil(weather); // MONKEY (rain types)
    let half = if sand {
        MIST_HALF + (SAND_HALF_STORM - MIST_HALF) * sb
    } else {
        MIST_HALF + VEIL_HALF * veil.min(1.0)
    };
    let r = cam_right * half;
    let u = cam_up * half;
    // MONKEY (blizzard): spindrift is whiter, comes nearer and is a little thinner per puff.
    let spin = spindrift(weather);
    let b = if spin { weather.snow_blizzard } else { 0.0 };
    let (alpha_near, alpha_gain) = if sand {
        (lerp_pair(SAND_ALPHA_NEAR, sb), lerp_pair(SAND_ALPHA, sb))
    } else if veil > 0.0 {
        // MONKEY (rain types): the curtain stays out in the distance and thins in the lulls
        // between a storm's gusts.
        let storm = weather.rain_thunder;
        (
            MIST_ALPHA_NEAR + 4.0 * veil.min(1.0),
            1.0 - 0.2 * storm * (1.0 - weather.wind_gust),
        )
    } else {
        (
            MIST_ALPHA_NEAR + (SPIN_ALPHA_NEAR_BLIZZARD - MIST_ALPHA_NEAR) * b,
            1.0 + (SPIN_ALPHA_BLIZZARD - 1.0) * b,
        )
    };
    let color = if sand {
        let top = fog_color[0].max(fog_color[1]).max(fog_color[2]);
        let tint = SAND_TINT.map(|c| c * top / SAND_TINT[0]);
        [0, 1, 2].map(|i| fog_color[i] + (tint[i] - fog_color[i]) * SAND_TINT_W)
    } else if spin {
        let top = fog_color[0].max(fog_color[1]).max(fog_color[2]);
        fog_color.map(|c| c + (top - c) * SPIN_WHITEN)
    } else {
        fog_color
    };
    for node in mist.nodes.iter() {
        // A wall-bound puff's life was cut at spawn, so this same ramp fades it before the wall.
        let trapezoid = (node.age / MIST_FADE_S).clamp(0.0, 1.0)
            * ((node.life - node.age) / MIST_FADE_S).clamp(0.0, 1.0);
        let c = node.pos;
        // Perimeter order (bl, br, tr, tl).
        for (corner, uv) in [
            (c - r - u, [0.0, 1.0]),
            (c + r - u, [1.0, 1.0]),
            (c + r + u, [1.0, 0.0]),
            (c - r + u, [0.0, 0.0]),
        ] {
            let dist_a = ((corner.distance(cam_pos) - alpha_near)
                / (MIST_ALPHA_FAR - alpha_near))
                .clamp(0.0, 1.0);
            out.push(crate::particles::buffer::EffectVertex {
                pos: corner.to_array(),
                uv,
                color: [color[0], color[1], color[2], dist_a * trapezoid * alpha_gain],
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader leg's 38 nodes/s against the ceiling of [`MIST_CAP`].
    #[test]
    fn a_hitch_keeps_its_mist_backlog_up_to_the_node_capacity() {
        let rate = 2.0 * (1.0 - 0.5) * 1.0 * MIST_Q_RAIN; // full density, weatherDensity 3 → 38/s
        let after = accrue(0.0, rate, 1.0);
        assert!(
            (after - rate).abs() < 1e-3,
            "a 1 s stall owes {rate} nodes, accumulator kept {after}"
        );
        assert_eq!(accrue(0.0, rate, 60.0), MIST_CAP as f32);
        assert!(
            accrue(0.0, rate, 3.0) < MIST_CAP as f32,
            "a 3 s stall must still be carried whole — the binary's ceiling is 3.4 s at this rate"
        );
        // The fraction carries across frames (`0x67b172`).
        let dt = 1.0 / 60.0;
        let (mut budget, mut spawned) = (0.0f32, 0u32);
        for _ in 0..60 {
            budget = accrue(budget, rate, dt);
            while budget >= 1.0 {
                budget -= 1.0;
                spawned += 1;
            }
        }
        assert_eq!(
            spawned, 38,
            "a second at 38 nodes/s must spawn 38, not 30-odd"
        );
    }

    /// The reason `REF_FPS_GAIN` scales the drop rate alone.
    #[test]
    fn mist_throughput_does_not_move_with_the_frame_rate() {
        let rate = 2.0 * (1.0 - 0.5) * 1.0 * MIST_Q_SNOW;
        let over_a_second = |fps: u32| {
            let (mut budget, mut spawned) = (0.0f32, 0u32);
            for _ in 0..fps {
                budget = accrue(budget, rate, 1.0 / fps as f32);
                while budget >= 1.0 {
                    budget -= 1.0;
                    spawned += 1;
                }
            }
            spawned
        };
        assert_eq!(over_a_second(60), 48);
        assert_eq!(over_a_second(30), 48, "half the frames, the same mist");
        assert_eq!(over_a_second(144), 48);
    }

    #[test]
    fn snow_and_rain_mist_gains_are_separate_constants() {
        assert!(
            (MIST_Q_RAIN - 38.0).abs() < 1e-6,
            "rain shader Q = 0x80ffa0"
        );
        assert!(
            (MIST_Q_SNOW - 48.0).abs() < 1e-6,
            "snow shader Q = 0x80ffd8"
        );
        // Only `Q` splits: the knee and the doubling are shared.
        let at = |q: f32, d: f32| 2.0 * (d - 0.5f32).max(0.0) * q;
        assert!((at(MIST_Q_SNOW, 1.0) / at(MIST_Q_RAIN, 1.0) - 48.0 / 38.0).abs() < 1e-6);
        assert_eq!(at(MIST_Q_SNOW, 0.5), 0.0, "the 0.5 knee is shared");
    }

    #[test]
    fn slope_walk_flags_the_wall() {
        assert_eq!(first_invalid_group(&[10.0, 10.2, 10.4, 10.6, 10.8]), None);
        // A wall's roof at sample 2 (+5 yd): m=0 sees s[2]−s[0] = 5 > 0.75 → stillborn.
        assert_eq!(
            first_invalid_group(&[10.0, 10.1, 15.0, 15.0, 15.0]),
            Some(0)
        );
        // The jump at sample 4 of 5: m=1 first sees it via k=3 (s[4]−s[1] > 1.0).
        assert_eq!(
            first_invalid_group(&[10.0, 10.1, 10.2, 10.3, 15.0]),
            Some(1)
        );
        // Gentle rises pass: a sustained slope must stay under ~0.33 yd per cell.
        assert_eq!(first_invalid_group(&[10.0, 10.3, 10.5, 10.7, 10.9]), None);
    }
}
