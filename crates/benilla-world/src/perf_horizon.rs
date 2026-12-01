//! MONKEY (perf P1): terrain horizon occlusion (cvar `monkeyOcclusion`, default 1;
//! `WOW_PERF_OCCLUSION=0` for the session). The reference's horizon term (`0x686000`) was never
//! built here; this is our own conservative version of it, on the CPU, from this frame's camera.
//!
//! **Occluders** are the resident, furnished terrain's MCNK chunks (33⅓ yd) near the camera and
//! 2×2 blocks of them farther out, each reduced to a flat slab at its LOWEST vertex height: the
//! rendered surface is a heightfield interpolating those vertices, so it lies on or above the slab
//! everywhere in the footprint. A chunk with an MCNK hole, a clipped vertex set (a terrain carve) or a
//! partial index list never occludes. The set is rebuilt by the terrain furnisher whenever the
//! resident tile set changes ([`publish_occluders`]).
//!
//! **The horizon** is per azimuth bin ([`BINS`] around the camera) and per distance ring
//! ([`RING_W`] yd): the steepest slab slope `(min_y − eye_y) / t` among occluders whose FAR edge is
//! in that ring or nearer, taking for each slab the slope that holds along its whole footprint
//! (`t` = far edge above the eye, near edge below it). A slab contributes only to bins its
//! inscribed circle covers completely, so every ray in such a bin crosses it.
//!
//! **An occludee** (a bounding sphere) is hidden only when, in every bin its angular extent
//! touches, the horizon of the rings wholly in front of its nearest point is steeper than its own
//! steepest point by [`MARGIN`]. Every bound is taken the safe way (angular widths, the atan
//! approximation's error, sphere extents), so the test can only fail to hide; it never hides a
//! pixel that terrain would not have covered. It is evaluated from this frame's eye, so there is
//! no reprojection lag: an object crossing the ridge line shows the same frame.
//!
//! Off: inside a WMO interior claim (caves, cellars, the portal walk owns it), under the terrain,
//! under the cine LOD lock, with the dev panel's terrain hidden. Shadow casting never reads it.

use std::sync::{Arc, RwLock};

use bevy::math::Vec3;

/// Azimuth bins around the camera (0.70° each).
pub const BINS: usize = 512;
const BIN_W: f32 = std::f32::consts::TAU / BINS as f32;
/// Distance ring width (yd), one MCNK chunk.
pub const RING_W: f32 = 533.333_3 / 16.0;
/// Slope margin an occludee must clear (≈ 0.3° at the horizon).
pub const MARGIN: f32 = 0.005;
/// [`fast_atan2`]'s worst error (rad), with headroom.
const ATAN_EPS: f32 = 0.006;
/// Occludees nearer than this (yd) are never tested: near the camera every object is cheap and
/// the angular extents are wide.
const MIN_TEST_DIST: f32 = 60.0;
/// Terrain cells, the far band and liquid are tested only past this (yd): Bevy's own shadow
/// passes skip a hidden mesh, and the sun-shadow reach stays inside it, so a culled cell never
/// takes a shadow off visible ground.
pub const TERRAIN_TEST_DIST: f32 = 320.0;
/// Chunks (33⅓ yd) within this centre distance, 2×2 blocks beyond.
const CHUNK_RANGE: f32 = 250.0;
const MAX_RINGS: usize = 64;

/// One slab occluder in Bevy space: footprint centre (x, z), half extent, lowest surface height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Occ {
    pub cx: f32,
    pub cz: f32,
    pub half: f32,
    pub min_y: f32,
}

/// The resident terrain's occluders.
#[derive(Default, Debug)]
pub struct OccluderSet {
    pub chunks: Vec<Occ>,
    pub blocks: Vec<Occ>,
    /// Bumped per publish, so a cached horizon knows its inputs moved.
    pub serial: u64,
}

static OCCLUDERS: RwLock<Option<Arc<OccluderSet>>> = RwLock::new(None);
static HORIZON: RwLock<Option<Arc<Horizon>>> = RwLock::new(None);

/// Publish a rebuilt occluder set (the terrain furnisher, on a resident-set change).
pub(crate) fn publish_occluders(mut set: OccluderSet) {
    let mut g = OCCLUDERS.write().unwrap_or_else(|e| e.into_inner());
    set.serial = g.as_ref().map_or(1, |s| s.serial + 1);
    *g = Some(Arc::new(set));
}

/// The published occluder set's serial (0 = none), plus 1 << 63 while the lane is on: a reader
/// caching verdicts across still frames re-derives when either moves.
pub fn occluder_serial() -> u64 {
    let s = OCCLUDERS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |s| s.serial);
    s | (u64::from(crate::perf_cull::occlusion_on()) << 63)
}

/// `atan2(y, x)` within [`ATAN_EPS`] (rational approximation), in `(-π, π]`.
pub fn fast_atan2(y: f32, x: f32) -> f32 {
    use std::f32::consts::{FRAC_PI_2, PI};
    let (ax, ay) = (x.abs(), y.abs());
    if ax == 0.0 && ay == 0.0 {
        return 0.0;
    }
    let (a, swap) = if ay > ax { (ax / ay, true) } else { (ay / ax, false) };
    // atan(a) for a in [0, 1]: |err| < 0.0015 rad.
    let s = a * a;
    let mut r = ((-0.046_496_47 * s + 0.159_314_22) * s - 0.327_622_77) * s * a + a;
    if swap {
        r = FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = PI - r;
    }
    if y < 0.0 {
        -r
    } else {
        r
    }
}

/// The per-frame horizon, `rings × BINS` prefix-max slopes.
#[derive(Debug)]
pub struct Horizon {
    pub eye: Vec3,
    rings: usize,
    h: Vec<f32>,
    serial: u64,
    farclip: f32,
    /// The eye may be anywhere within this many yd of [`Self::eye`]: every bound is taken for the
    /// worst eye in that ball, so one build serves a moving camera until it leaves it.
    slack: f32,
}

/// The per-build eye slack (yd): a walking camera rebuilds only after moving this far (turning
/// never rebuilds: the horizon covers all 360 degrees). Past 60 yd it costs a fraction of a degree.
pub const EYE_SLACK: f32 = 4.0;

/// Upper bound of `asin(x)` for `x` in `[0, 1]`.
fn asin_up(x: f32) -> f32 {
    x.clamp(0.0, 1.0) * std::f32::consts::FRAC_PI_2
}

fn bin_of(a: f32) -> i32 {
    ((a + std::f32::consts::PI) / BIN_W).floor() as i32
}

impl Horizon {
    /// Build from `set` for `eye`; `None` when the eye is under its own chunk's slab (a cave or a
    /// fly camera under the ground: the heightfield argument does not hold).
    pub fn build(set: &OccluderSet, eye: Vec3, farclip: f32) -> Option<Self> {
        Self::build_with_slack(set, eye, farclip, 0.0)
    }

    /// [`Self::build`], valid for any eye within `slack` yd of `eye`.
    pub fn build_with_slack(set: &OccluderSet, eye: Vec3, farclip: f32, slack: f32) -> Option<Self> {
        let s = slack.max(0.0);
        let rings = ((farclip / RING_W).ceil() as usize + 1).clamp(2, MAX_RINGS);
        let mut h = vec![f32::NEG_INFINITY; rings * BINS];
        let chunk_r2 = CHUNK_RANGE * CHUNK_RANGE;
        let push = |o: &Occ, h: &mut Vec<f32>| -> bool {
            let (dx, dz) = (o.cx - eye.x, o.cz - eye.z);
            let d = (dx * dx + dz * dz).sqrt();
            let rad = o.half * std::f32::consts::SQRT_2;
            if d <= rad + 0.5 {
                // The camera stands in (or at) this footprint: an eye under its slab voids the
                // heightfield argument; otherwise it simply occludes nothing.
                let inside = dx.abs() <= o.half && dz.abs() <= o.half;
                return !(inside && eye.y < o.min_y - 0.5);
            }
            // Footprint distances from the worst eye in the slack ball.
            let (near, far) = (d - rad - s, d + rad + s);
            if near <= 0.5 || near > farclip {
                return true;
            }
            // The highest eye gives the shallowest slab slope.
            let num = o.min_y - (eye.y + s);
            let slope = if num > 0.0 { num / far } else { num / near };
            // The inscribed circle's half-angle from the farthest eye is asin(half/(d+s)) >=
            // half/(d+s); a shifted eye also turns the slab's azimuth by up to asin(s/(d-s)).
            let half_w = o.half / (d + s) - asin_up(s / (d - s)) - ATAN_EPS;
            if half_w <= 0.0 {
                return true;
            }
            let az = fast_atan2(dz, dx);
            let pi = std::f32::consts::PI;
            let b0 = ((az - half_w + pi) / BIN_W).ceil() as i32;
            let b1 = ((az + half_w + pi) / BIN_W).floor() as i32 - 1;
            let ring = ((far / RING_W) as usize).min(rings - 1);
            let row = &mut h[ring * BINS..(ring + 1) * BINS];
            for b in b0..=b1 {
                let i = b.rem_euclid(BINS as i32) as usize;
                if row[i] < slope {
                    row[i] = slope;
                }
            }
            true
        };
        for o in &set.chunks {
            let (dx, dz) = (o.cx - eye.x, o.cz - eye.z);
            if dx * dx + dz * dz < chunk_r2 && !push(o, &mut h) {
                return None;
            }
        }
        for o in &set.blocks {
            let (dx, dz) = (o.cx - eye.x, o.cz - eye.z);
            // A block whose centre is in chunk range is covered by its chunks (the camera's own
            // block included); skip it, its min is no better.
            if dx * dx + dz * dz >= chunk_r2 && !push(o, &mut h) {
                return None;
            }
        }
        for r in 1..rings {
            let (prev, cur) = h.split_at_mut(r * BINS);
            let prev = &prev[(r - 1) * BINS..];
            for (c, p) in cur[..BINS].iter_mut().zip(prev) {
                if *c < *p {
                    *c = *p;
                }
            }
        }
        Some(Self {
            eye,
            rings,
            h,
            serial: set.serial,
            farclip,
            slack: s,
        })
    }

    /// Whether terrain wholly hides the sphere `(center, radius)` from [`Self::eye`].
    pub fn hides(&self, center: Vec3, radius: f32) -> bool {
        self.hides_beyond(center, radius, MIN_TEST_DIST)
    }

    /// [`Self::hides`], testing only spheres at least `min_dist` yd away horizontally.
    pub fn hides_beyond(&self, center: Vec3, radius: f32, min_dist: f32) -> bool {
        let s = self.slack;
        let (dx, dz) = (center.x - self.eye.x, center.z - self.eye.z);
        let dh = (dx * dx + dz * dz).sqrt();
        if dh < min_dist.max(MIN_TEST_DIST) {
            return false;
        }
        // Distances and angles from the worst eye in the slack ball.
        let x = radius / (dh - s);
        if x > 0.5 {
            return false;
        }
        // asin(x) <= 1.05 x for x <= 0.5, plus the azimuth an eye shift turns the centre by.
        let half = x * 1.05 + asin_up(s / (dh - s)) + ATAN_EPS;
        let near = dh - radius - s;
        let k = (near / RING_W).floor() as i64 - 1;
        if k < 0 {
            return false;
        }
        let k = (k as usize).min(self.rings - 1);
        // The lowest eye sees the occludee's top steepest.
        let top = center.y + radius - (self.eye.y - s);
        let slope = if top > 0.0 { top / near } else { top / (dh + radius + s) };
        let az = fast_atan2(dz, dx);
        let row = &self.h[k * BINS..(k + 1) * BINS];
        for b in bin_of(az - half)..=bin_of(az + half) {
            if row[b.rem_euclid(BINS as i32) as usize] <= slope + MARGIN {
                return false;
            }
        }
        true
    }
}

/// Rebuild (or keep) this frame's horizon for `eye`: called once per frame by the entity
/// visibility authority, the first reader. `allowed = false` clears it (lane off, camera in a WMO
/// interior, dev terrain hidden, cine lock).
pub(crate) fn update_horizon(eye: Vec3, farclip: f32, allowed: bool) {
    let mut g = HORIZON.write().unwrap_or_else(|e| e.into_inner());
    if !allowed {
        *g = None;
        return;
    }
    let set = OCCLUDERS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let Some(set) = set else {
        *g = None;
        return;
    };
    if let Some(h) = g.as_ref() {
        // MONKEY (perf P1 follow-up): reuse while the eye stays inside the build's slack ball.
        if h.serial == set.serial
            && h.farclip == farclip
            && h.eye.distance_squared(eye) <= h.slack * h.slack
        {
            return;
        }
    }
    let t0 = std::time::Instant::now();
    *g = Horizon::build_with_slack(&set, eye, farclip, EYE_SLACK).map(Arc::new);
    stats::record_build(t0.elapsed());
}

/// MONKEY (perf P1 follow-up): `WOW_PERF_P1_TRACE=1` counters (horizon builds and their time, the
/// entity visibility walks), printed by `apply_model_visibility` every [`stats::EVERY`] frames.
pub mod stats {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub const EVERY: u32 = 256;
    static BUILDS: AtomicU64 = AtomicU64::new(0);
    static BUILD_NS: AtomicU64 = AtomicU64::new(0);
    static WALKS: AtomicU64 = AtomicU64::new(0);
    static WALK_NS: AtomicU64 = AtomicU64::new(0);

    pub fn enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("WOW_PERF_P1_TRACE").is_some())
    }
    pub(crate) fn record_build(d: std::time::Duration) {
        BUILDS.fetch_add(1, Relaxed);
        BUILD_NS.fetch_add(d.as_nanos() as u64, Relaxed);
    }
    pub(crate) fn record_walk(d: std::time::Duration) {
        WALKS.fetch_add(1, Relaxed);
        WALK_NS.fetch_add(d.as_nanos() as u64, Relaxed);
    }
    /// `(builds, build ms, walks, walk ms)` since the last take.
    pub(crate) fn take() -> (u64, f64, u64, f64) {
        (
            BUILDS.swap(0, Relaxed),
            BUILD_NS.swap(0, Relaxed) as f64 / 1e6,
            WALKS.swap(0, Relaxed),
            WALK_NS.swap(0, Relaxed) as f64 / 1e6,
        )
    }
}

/// This frame's horizon if it was built from `eye` (the reader's own camera); a reader whose
/// camera differs (a parented camera's lag, a teleport between schedules) gets none and culls
/// nothing by it.
pub fn horizon_for(eye: Vec3) -> Option<Arc<Horizon>> {
    let g = HORIZON.read().unwrap_or_else(|e| e.into_inner());
    // Any eye inside the build's slack ball is covered by its bounds.
    g.as_ref()
        .filter(|h| h.eye.distance_squared(eye) <= h.slack * h.slack + 0.05 * 0.05)
        .cloned()
}

/// Build the occluders of one tile's chunks into `set`, in Bevy space. `carved` reports a chunk the
/// terrain carve clips (never an occluder).
pub(crate) fn tile_occluders(
    chunks: &[benilla_formats::ChunkMesh],
    carved: &dyn Fn(&benilla_formats::ChunkMesh) -> bool,
    set: &mut OccluderSet,
) {
    // Full MCNK: 145 vertices, 8×8 cells × 4 fan triangles × 3 indices, no holes.
    const FULL_INDICES: usize = 8 * 8 * 4 * 3;
    let mut grid: [Option<Occ>; 256] = [None; 256];
    for (i, c) in chunks.iter().enumerate().take(256) {
        if c.holes != 0 || c.positions.len() != 145 || c.indices.len() != FULL_INDICES {
            continue;
        }
        if carved(c) {
            continue;
        }
        let a = benilla_assets::coords::wow_to_bevy(c.positions[0]);
        let b = benilla_assets::coords::wow_to_bevy(c.positions[144]);
        let min_y = c
            .positions
            .iter()
            .map(|p| p[2])
            .fold(f32::INFINITY, f32::min);
        if !min_y.is_finite() {
            continue;
        }
        let o = Occ {
            cx: (a.x + b.x) * 0.5,
            cz: (a.z + b.z) * 0.5,
            half: ((a.x - b.x).abs().min((a.z - b.z).abs())) * 0.5,
            min_y,
        };
        if o.half < 1.0 {
            continue;
        }
        grid[i] = Some(o);
        set.chunks.push(o);
    }
    // 2×2 blocks, MCIN row-major (index = row·16 + column); all four must occlude.
    for by in 0..8 {
        for bx in 0..8 {
            let ids = [
                (by * 2) * 16 + bx * 2,
                (by * 2) * 16 + bx * 2 + 1,
                (by * 2 + 1) * 16 + bx * 2,
                (by * 2 + 1) * 16 + bx * 2 + 1,
            ];
            let parts: Vec<Occ> = ids.iter().filter_map(|&i| grid[i]).collect();
            if parts.len() != 4 {
                continue;
            }
            let (mut x0, mut x1, mut z0, mut z1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
            let mut min_y = f32::INFINITY;
            for p in &parts {
                x0 = x0.min(p.cx - p.half);
                x1 = x1.max(p.cx + p.half);
                z0 = z0.min(p.cz - p.half);
                z1 = z1.max(p.cz + p.half);
                min_y = min_y.min(p.min_y);
            }
            set.blocks.push(Occ {
                cx: (x0 + x1) * 0.5,
                cz: (z0 + z1) * 0.5,
                half: (x1 - x0).min(z1 - z0) * 0.5,
                min_y,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_atan2_is_within_its_bound() {
        for i in 0..3600 {
            let a = (i as f32 / 3600.0) * std::f32::consts::TAU - std::f32::consts::PI;
            for r in [0.01_f32, 1.0, 500.0] {
                let (y, x) = (a.sin() * r, a.cos() * r);
                let got = fast_atan2(y, x);
                let want = y.atan2(x);
                let mut d = (got - want).abs();
                if d > std::f32::consts::PI {
                    d = std::f32::consts::TAU - d;
                }
                assert!(d < 0.002, "a={a} got={got} want={want}");
            }
        }
    }

    /// A ridge of slabs 200 yd north (Bevy −Z), 50 yd above the eye.
    fn ridge(height: f32) -> OccluderSet {
        let mut set = OccluderSet::default();
        for i in -10..=10 {
            set.chunks.push(Occ {
                cx: i as f32 * RING_W,
                cz: -200.0,
                half: RING_W * 0.5,
                min_y: height,
            });
        }
        set.serial = 1;
        set
    }

    #[test]
    fn a_ridge_hides_what_is_low_behind_it_and_nothing_above_or_in_front() {
        let set = ridge(50.0);
        let h = Horizon::build(&set, Vec3::ZERO, 1497.0).expect("eye above ground");
        // Behind the ridge, low: hidden.
        assert!(h.hides(Vec3::new(0.0, 10.0, -600.0), 5.0));
        // Behind and tall enough to show over it (slope above 50/216): visible.
        assert!(!h.hides(Vec3::new(0.0, 400.0, -600.0), 5.0));
        // In front of the ridge: never.
        assert!(!h.hides(Vec3::new(0.0, -20.0, -150.0), 2.0));
        // Off to the side, beyond the ridge's angular extent: visible.
        assert!(!h.hides(Vec3::new(600.0, 0.0, -100.0), 5.0));
        // Straddling the ridge in distance: never.
        assert!(!h.hides(Vec3::new(0.0, 0.0, -230.0), 40.0));
    }

    #[test]
    fn a_slab_below_the_eye_still_hides_the_valley_floor_beyond_it_only_conservatively() {
        // A plateau 20 yd below the eye; a valley object 80 yd lower, far behind its edge.
        let set = ridge(-20.0);
        let h = Horizon::build(&set, Vec3::ZERO, 1497.0).unwrap();
        // Slope of the slab at its near edge: -20/(200-23.6) = -0.113; the object at -100 and
        // 600 yd: -95/595 = -0.16 -> hidden.
        assert!(h.hides(Vec3::new(0.0, -100.0, -600.0), 5.0));
        // An object at the plateau's own height level far behind: -15/595 = -0.025 -> visible.
        assert!(!h.hides(Vec3::new(0.0, -20.0, -600.0), 5.0));
    }

    #[test]
    fn an_eye_under_its_own_slab_builds_no_horizon() {
        let mut set = OccluderSet::default();
        set.chunks.push(Occ {
            cx: 0.0,
            cz: 0.0,
            half: RING_W * 0.5,
            min_y: 10.0,
        });
        assert!(Horizon::build(&set, Vec3::ZERO, 777.0).is_none());
        assert!(Horizon::build(&set, Vec3::new(0.0, 12.0, 0.0), 777.0).is_some());
    }

    /// A slack build is valid for every eye in its ball: anything it hides stays hidden for an
    /// exact build from sampled eyes in that ball, and the clear case still hides.
    #[test]
    fn a_slack_build_never_hides_what_an_exact_build_from_a_nearby_eye_shows() {
        let set = ridge(50.0);
        let slack = Horizon::build_with_slack(&set, Vec3::ZERO, 1497.0, EYE_SLACK).unwrap();
        assert!(slack.hides(Vec3::new(0.0, 10.0, -600.0), 5.0), "the clear case still hides");
        let eyes = [
            Vec3::new(EYE_SLACK, 0.0, 0.0),
            Vec3::new(-EYE_SLACK, 0.0, 0.0),
            Vec3::new(0.0, EYE_SLACK, 0.0),
            Vec3::new(0.0, -EYE_SLACK, 0.0),
            Vec3::new(0.0, 0.0, EYE_SLACK),
            Vec3::new(0.0, 0.0, -EYE_SLACK),
            Vec3::new(2.3, 2.3, -2.3),
        ];
        let exact: Vec<Horizon> = eyes
            .iter()
            .map(|&e| Horizon::build(&set, e, 1497.0).unwrap())
            .collect();
        let mut hidden = 0;
        for x in (-300..=300).step_by(25) {
            for y in [-40.0_f32, 0.0, 20.0, 40.0, 60.0, 120.0] {
                for z in [-250.0_f32, -300.0, -450.0, -700.0, -1100.0] {
                    let c = Vec3::new(x as f32, y, z);
                    if !slack.hides(c, 4.0) {
                        continue;
                    }
                    hidden += 1;
                    for (e, h) in eyes.iter().zip(&exact) {
                        assert!(h.hides(c, 4.0), "slack hid {c:?} but the eye at {e:?} sees it");
                    }
                }
            }
        }
        assert!(hidden > 10, "the slack build still hides a fair share ({hidden})");
    }

    #[test]
    fn the_cache_serves_a_moving_eye_inside_its_slack_only() {
        let set = ridge(50.0);
        let h = Horizon::build_with_slack(&set, Vec3::ZERO, 1497.0, EYE_SLACK).unwrap();
        let ok = |e: Vec3| h.eye.distance_squared(e) <= h.slack * h.slack + 0.05 * 0.05;
        assert!(ok(Vec3::new(3.9, 0.0, 0.0)));
        assert!(!ok(Vec3::new(4.2, 0.0, 0.0)));
    }

    #[test]
    fn an_empty_horizon_hides_nothing() {
        let h = Horizon::build(&OccluderSet::default(), Vec3::ZERO, 777.0).unwrap();
        assert!(!h.hides(Vec3::new(0.0, -500.0, -700.0), 1.0));
    }
}
