//! MONKEY (perf P1): the long-view-distance culling lane's settings.
//!
//! | cvar | values | default | env override (wins for the session) | what |
//! |---|---|---|---|---|
//! | `monkeyCullSize` | 0 off / scale 0.25..4 | 1 | `WOW_PERF_CULL_SIZE` | size-scaled fade of doodads above 7 yd ([`crate::model_fade::SizeCullLaw`]) |
//! | `monkeyOcclusion` | 0 / 1 | 1 | `WOW_PERF_OCCLUSION` | terrain horizon occlusion of doodads, WMO groups, terrain cells and liquid ([`crate::perf_horizon`]) |
//! | `monkeyZoneFog` | 0 / 1 | 1 | `WOW_PERF_ZONE_FOG` | per-zone fog table ([`crate::lighting::zone_fog`]) and the fog wall: doodads wholly past the scene fog end (solid fog colour) are not drawn |
//!
//! Off is the previous behaviour exactly. The settings are process atomics written by the cvar
//! bridge (`benilla-app` `monkey_gfx::on_cvar_perf`) and read by the systems that already own the
//! inputs (the size law is published by `apply_model_visibility`, which holds the far clip), so the
//! lane adds no system and no new resource conflict to the schedule.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// The lane's default: on in the game, OFF in this crate's unit tests, whose parallel threads share
/// these process atomics (a lighting test publishing a fog wall must not cull another test's
/// doodads). The lane's own tests call the pure functions.
const DEFAULT_ON: bool = !cfg!(test);

/// `monkeyCullSize` as last written (the env override applied); `u32::MAX` = not yet written.
static CULL_SIZE: AtomicU32 = AtomicU32::new(u32::MAX);

/// `WOW_PERF_*` as a number (`off`/`false` = 0, `on`/`true` = 1).
fn env_f32(var: &str) -> Option<f32> {
    let v = std::env::var(var).ok()?;
    let v = v.trim();
    if v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") {
        return Some(0.0);
    }
    if v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") {
        return Some(1.0);
    }
    v.parse::<f32>().ok()
}

fn env_cull_size() -> Option<f32> {
    static ENV: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| env_f32("WOW_PERF_CULL_SIZE"))
}

/// Clamp a scale to the cvar's range: under 0.25 is off.
fn clamp_scale(v: f32) -> f32 {
    let v = if v.is_finite() { v.clamp(0.0, 4.0) } else { 1.0 };
    if v < 0.25 {
        0.0
    } else {
        v
    }
}

/// A `monkeyCullSize` write; the env override, when set, wins for the session.
pub fn set_cull_size(v: f32) {
    CULL_SIZE.store(clamp_scale(env_cull_size().unwrap_or(v)).to_bits(), Relaxed);
}

/// The live size-cull scale (0 = off): the cvar, else the env override, else 1.
pub fn cull_size() -> f32 {
    if !crate::model_fade::size_cull_compiled_on() {
        return 0.0;
    }
    match CULL_SIZE.load(Relaxed) {
        u32::MAX => clamp_scale(env_cull_size().unwrap_or(if DEFAULT_ON { 1.0 } else { 0.0 })),
        bits => f32::from_bits(bits),
    }
}

/// `monkeyZoneFog` as last written; `u32::MAX` = not yet written.
static ZONE_FOG: AtomicU32 = AtomicU32::new(u32::MAX);

fn env_zone_fog() -> Option<bool> {
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| env_f32("WOW_PERF_ZONE_FOG").map(|v| v >= 0.5))
}

/// A `monkeyZoneFog` write; the env override, when set, wins for the session.
pub fn set_zone_fog(v: f32) {
    ZONE_FOG.store(u32::from(env_zone_fog().unwrap_or(v >= 0.5)), Relaxed);
}

/// The per-zone fog table and the fog wall are on (default on).
pub fn zone_fog_on() -> bool {
    match ZONE_FOG.load(Relaxed) {
        u32::MAX => env_zone_fog().unwrap_or(DEFAULT_ON),
        v => v != 0,
    }
}

/// `monkeyOcclusion` as last written; `u32::MAX` = not yet written.
static OCCLUSION: AtomicU32 = AtomicU32::new(u32::MAX);

fn env_occlusion() -> Option<bool> {
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| env_f32("WOW_PERF_OCCLUSION").map(|v| v >= 0.5))
}

/// A `monkeyOcclusion` write; the env override, when set, wins for the session.
pub fn set_occlusion(v: f32) {
    OCCLUSION.store(u32::from(env_occlusion().unwrap_or(v >= 0.5)), Relaxed);
}

/// Terrain horizon occlusion is on (default on).
pub fn occlusion_on() -> bool {
    match OCCLUSION.load(Relaxed) {
        u32::MAX => env_occlusion().unwrap_or(DEFAULT_ON),
        v => v != 0,
    }
}

/// The doodad fog wall in yd (`f32::INFINITY` = none) and whether it is radial (Modern fog) or
/// planar eye depth (Classic), as the shaders measure the fog; published by the light resolve.
static FOG_WALL: AtomicU32 = AtomicU32::new(0x7f80_0000); // +inf
static FOG_WALL_RADIAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static FOG_WALL_GEN: AtomicU32 = AtomicU32::new(0);

/// The wall is quantised up to this step (yd), so the slow `Light.dbc` drift of the fog end does
/// not re-walk every model part each frame. Up is conservative: a later wall draws more.
const FOG_WALL_STEP: f32 = 8.0;
/// Margin past the fog end: survival is exactly 0 there, this only absorbs float and one frame of
/// a lengthening fog.
const FOG_WALL_MARGIN: f32 = 1.02;

/// Publish the scene's fog wall: `end` = the farther of the scene and interior fog ends (the
/// camera-in-WMO crossfade can lengthen the pair the exterior sees), `None` when no wall applies
/// (the lane is off, the dev panel disabled fog).
pub(crate) fn publish_fog_wall(end: Option<f32>, radial: bool) {
    let want = wall_of(end.filter(|_| zone_fog_on()));
    let wall = hold_wall(f32::from_bits(FOG_WALL.load(Relaxed)), want);
    let bits = wall.to_bits();
    let radial_changed = FOG_WALL_RADIAL.swap(radial, Relaxed) != radial;
    if FOG_WALL.swap(bits, Relaxed) != bits || radial_changed {
        FOG_WALL_GEN.fetch_add(1, Relaxed);
    }
}

/// Hysteresis on the published wall: a fog end jittering across an 8 yd step (weather blend, the
/// zone-fog ease, a camera bobbing at a sphere edge) would otherwise flip the wall every frame, and
/// every flip re-walks every model part (the still-scene skip in `apply_model_visibility`). The
/// held wall only ever stays FARTHER than the fog end (conservative: it draws more), up to
/// [`FOG_WALL_HOLD`] yd; nearer than the fog end it rises at once.
fn hold_wall(current: f32, want: f32) -> f32 {
    if !current.is_finite() || !want.is_finite() {
        return want;
    }
    if want <= current && want >= current - FOG_WALL_HOLD {
        current
    } else {
        want
    }
}

/// How far (yd) the held wall may stay past the fog end before it follows it in.
const FOG_WALL_HOLD: f32 = 32.0;

/// The quantised wall for a fog end (`INFINITY` = none).
fn wall_of(end: Option<f32>) -> f32 {
    match end {
        Some(e) if e.is_finite() && e > 0.0 => {
            ((e * FOG_WALL_MARGIN) / FOG_WALL_STEP).ceil() * FOG_WALL_STEP
        }
        _ => f32::INFINITY,
    }
}

/// Bumped when the fog wall moves.
pub fn fog_wall_generation() -> u32 {
    FOG_WALL_GEN.load(Relaxed)
}

/// Whether a bounding sphere lies wholly past the fog wall, where every fogged pixel of it is the
/// fog colour: Classic measures planar eye depth (the far-clip wall's own coordinate), Modern
/// radial distance (`fog_hook.wgsl`). Only for fogged content: an unfogged batch (a lamp glow)
/// must never take it.
pub fn past_fog_wall(
    cam_pos: bevy::math::Vec3,
    cam_fwd: bevy::math::Vec3,
    center: bevy::math::Vec3,
    radius: f32,
) -> bool {
    past(
        f32::from_bits(FOG_WALL.load(Relaxed)),
        FOG_WALL_RADIAL.load(Relaxed),
        cam_pos,
        cam_fwd,
        center,
        radius,
    )
}

fn past(
    wall: f32,
    radial: bool,
    cam_pos: bevy::math::Vec3,
    cam_fwd: bevy::math::Vec3,
    center: bevy::math::Vec3,
    radius: f32,
) -> bool {
    if !wall.is_finite() {
        return false;
    }
    let d = if radial {
        (center - cam_pos).length()
    } else {
        (center - cam_pos).dot(cam_fwd)
    };
    d - radius > wall
}

/// A model part that ignores the fog (`FogPolicy::Off`: lamp glows, some magic): it never takes
/// the fog wall, since it stays visible past the fog end.
#[derive(bevy::prelude::Component, Clone, Copy)]
pub struct Unfogged;

/// Publish this frame's size-cull law; called by the entity visibility authority each frame.
pub(crate) fn publish_size_law(farclip: f32) {
    crate::model_fade::SizeCullLaw {
        scale: cull_size(),
        farclip,
    }
    .publish();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn past_the_wall_is_strictly_beyond_its_nearest_point() {
        use bevy::math::Vec3;
        // Pure: the published atomics stay untouched (parallel tests read them).
        let wall = wall_of(Some(500.0));
        assert_eq!(wall, 512.0, "500 x 1.02 = 510, up to the 8 yd step");
        let fwd = Vec3::NEG_Z;
        let at = |d: f32, r: f32| past(wall, false, Vec3::ZERO, fwd, Vec3::new(0.0, 0.0, -d), r);
        assert!(!at(512.0, 0.0));
        assert!(at(513.0, 0.0));
        assert!(!at(530.0, 20.0), "a straddler stays");
        let aside = Vec3::new(900.0, 0.0, -100.0);
        assert!(!past(wall, false, Vec3::ZERO, fwd, aside, 0.0), "planar: shallow is not past");
        assert!(past(wall, true, Vec3::ZERO, fwd, aside, 0.0), "radial: it is");
        assert!(!past(wall_of(None), true, Vec3::ZERO, fwd, aside, 0.0), "no wall");
    }

    #[test]
    fn the_wall_holds_against_jitter_but_never_stays_nearer_than_the_fog() {
        assert_eq!(hold_wall(520.0, 512.0), 520.0, "a step in: held");
        assert_eq!(hold_wall(520.0, 488.0), 520.0, "still within the hold");
        assert_eq!(hold_wall(520.0, 480.0), 480.0, "past the hold: follows in");
        assert_eq!(hold_wall(520.0, 528.0), 528.0, "farther fog: rises at once");
        assert_eq!(hold_wall(f32::INFINITY, 512.0), 512.0);
        assert_eq!(hold_wall(512.0, f32::INFINITY), f32::INFINITY, "lane off / no fog");
    }

    #[test]
    fn the_scale_clamps_and_small_is_off() {
        assert_eq!(clamp_scale(0.1), 0.0);
        assert_eq!(clamp_scale(0.25), 0.25);
        assert_eq!(clamp_scale(9.0), 4.0);
        assert_eq!(clamp_scale(f32::NAN), 1.0);
    }
}
