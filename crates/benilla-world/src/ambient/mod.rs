//! MONKEY (ambient): zone ambience that is not server weather. Ground fog and morning mist, ash
//! fall with embers, red dust motes, falling leaves and the aurora, each chosen by the player's
//! zone and the server game clock alone, so every client in the same zone at the same game time
//! sees the same thing with no wire change: the per-day and per-night rolls are seeded from the
//! game day count and the zone id, never from a local random.
//!
//! Switches (read once): `WOW_AMBIENT=0` turns every effect off; `WOW_AMBIENT_FOG=0`,
//! `WOW_AMBIENT_ASH=0` (ash, embers and dust), `WOW_AMBIENT_LEAVES=0` and `WOW_AMBIENT_AURORA=0`
//! turn one off; `WOW_AMBIENT_FORCE=fog|ash|dust|leaves|aurora` (comma-separated) forces one on at
//! full strength whatever the zone, clock or weather, for screenshots (forced leaves still need
//! trees nearby and still stop on snow, snowfall and in cold zones: MONKEY weather 4); `WOW_AMBIENT_DUMP=1` logs
//! the state once a second ([`dump_enabled`]). The particle counts scale
//! with the `weatherDensity` CVar through [`WeatherState::density_gain`], like the precipitation.
//!
//! The particles ride the shared effect stream ([`particles`]); the aurora is drawn by the sky
//! dome (`crate::sky`), which reads [`AmbientState::aurora`].

use bevy::prelude::*;

use benilla_assets::{AssetSet, LockRecover, WorldAssets};
use benilla_formats::AreaTableCatalog;

use crate::lighting::WorldTime;
use crate::weather::{WeatherKind, WeatherState, WeatherTick};
use crate::wmo_portal::{CameraInteriorClaim, WmoPvsSet};

mod particles;
pub(crate) mod textures; // MONKEY (weather 4): the bolt and rain sprites live here too

// ===== Zone ids (AreaTable top-level zones) =====
const DUN_MOROGH: u32 = 1;
const BLASTED_LANDS: u32 = 4;
const SWAMP_OF_SORROWS: u32 = 8;
const DUSKWOOD: u32 = 10;
const ELWYNN: u32 = 12;
const ALTERAC_MOUNTAINS: u32 = 36;
const BURNING_STEPPES: u32 = 46;
const SEARING_GORGE: u32 = 51;
const TIRISFAL: u32 = 85;
const ASHENVALE: u32 = 331;
const FERALAS: u32 = 357;
const WINTERSPRING: u32 = 618;

/// The leaf colours a zone drops.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum LeafPalette {
    /// Duskwood / Elwynn: orange, red, gold and brown.
    #[default]
    Autumn,
    /// Ashenvale / Feralas: the game's green leaf with a share of gold.
    GreenGold,
    /// Tirisfal: pale, washed-out straw and grey-green.
    Pale,
}

/// The frame's ambient weights, eased toward their targets; read by the particles and the sky.
#[derive(Resource, Default, Debug, Clone)]
pub struct AmbientState {
    /// The player's top-level zone (`AreaTable` parent), `None` off the terrain or before data.
    pub zone: Option<u32>,
    /// The camera is in a room with no exterior in view: every ground effect hides.
    pub indoors: bool,
    /// Ground fog / morning mist strength, 0..1.
    pub fog: f32,
    /// Ash fall + embers strength, 0..1.
    pub ash: f32,
    /// Red dust motes strength, 0..1.
    pub dust: f32,
    /// Falling-leaf strength, 0..1 (gusts add on top in the particles).
    pub leaves: f32,
    pub leaf_palette: LeafPalette,
    /// Aurora strength, 0..1; the sky draws it (`crate::sky`).
    pub aurora: f32,
    /// The night's aurora seed in 0..1 (curtain orientation and fold phase).
    pub aurora_seed: f32,
    /// The `weatherDensity` spawn gain (0.1..1), copied for the particles.
    pub density_gain: f32,
    /// MONKEY (weather 4): the player stands in a cold area (AreaTable flag or a named cold zone):
    /// no falling leaves there.
    pub cold: bool,
    /// MONKEY (weather 4): snowfall, snow cover or a cold zone stops the leaves: the particles
    /// clear every live leaf at once.
    pub leaves_blocked: bool,
}

/// MONKEY (weather 4): the named cold zones (Dun Morogh, Alterac Mountains, Winterspring,
/// Alterac Valley), as the breath puffs name them, beside the AreaTable cold flag.
const COLD_ZONES: [u32; 4] = [DUN_MOROGH, ALTERAC_MOUNTAINS, WINTERSPRING, 2597];

/// MONKEY (weather 4): snow cover above this (the `wet_a.w` lane) stops the leaves.
const LEAF_SNOW_COVER_MAX: f32 = 0.04;

/// The ambient env switches, read once at plugin build.
#[derive(Resource, Clone, Copy, Debug)]
struct AmbientSwitches {
    fog: bool,
    ash: bool,
    leaves: bool,
    aurora: bool,
    force_fog: bool,
    force_ash: bool,
    force_dust: bool,
    force_leaves: bool,
    force_aurora: bool,
}

impl AmbientSwitches {
    fn from_env() -> Self {
        let on = |k: &str| std::env::var(k).map_or(true, |v| v.trim() != "0");
        let all = on("WOW_AMBIENT");
        let force = std::env::var("WOW_AMBIENT_FORCE")
            .unwrap_or_default()
            .to_ascii_lowercase();
        let forced = |name: &str| force.split([',', ';', ' ']).any(|s| s.trim() == name);
        Self {
            fog: all && on("WOW_AMBIENT_FOG"),
            ash: all && on("WOW_AMBIENT_ASH"),
            leaves: all && on("WOW_AMBIENT_LEAVES"),
            aurora: all && on("WOW_AMBIENT_AURORA"),
            force_fog: all && forced("fog"),
            force_ash: all && forced("ash"),
            force_dust: all && forced("dust"),
            force_leaves: all && forced("leaves"),
            force_aurora: all && forced("aurora"),
        }
    }
}

/// `WOW_AMBIENT_DUMP=1`: once a second the sky logs the ambient state and the aurora value it
/// uploaded (`crate::sky`), and the particles their live counts. Read once.
pub(crate) fn dump_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("WOW_AMBIENT_DUMP").is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0")
    })
}

/// True on the frame a 1 s dump interval elapses; `acc` is the caller's timer.
pub(crate) fn dump_tick(acc: &mut f32, dt: f32) -> bool {
    *acc += dt;
    if *acc >= 1.0 {
        *acc = 0.0;
        true
    } else {
        false
    }
}

/// The shared `AreaTable.dbc` catalog for the parent-zone hop; absent without client data.
#[derive(Resource)]
struct AmbientAreas(AreaTableCatalog);

fn load_areas(mut commands: Commands, assets: Option<Res<WorldAssets>>) {
    let Some(assets) = assets else { return };
    let loaded = {
        let mut chain = assets.chain.lock_recover();
        benilla_formats::load_area_table_catalog(&mut chain)
    };
    match loaded {
        Ok(cat) => commands.insert_resource(AmbientAreas(cat)),
        Err(e) => warn!("ambient: AreaTable failed to load, zone ambience off: {e:#}"),
    }
}

// ===== Deterministic rolls =====

/// A 32-bit integer hash (lowbias32) of a game-day count and a zone: the same on every client.
fn hash2(day: i64, zone: u32, salt: u32) -> u32 {
    let mut x = (day as u32) ^ zone.wrapping_mul(0x9E37_79B1) ^ salt.wrapping_mul(0x85EB_CA77);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

/// [`hash2`] to [0, 1).
fn roll(day: i64, zone: u32, salt: u32) -> f32 {
    (hash2(day, zone, salt) >> 8) as f32 / (1u32 << 24) as f32
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The dawn window by game hour: up from 04:30, full 05:30-07:30, gone by 08:45.
fn dawn(h: f32) -> f32 {
    smoothstep(4.5, 5.5, h) * (1.0 - smoothstep(7.5, 8.75, h))
}

/// The night window by game hour: up from 20:00, full 21:30-04:00, down by 05:30 (dawn takes over).
fn night(h: f32) -> f32 {
    if h >= 12.0 {
        smoothstep(20.0, 21.5, h)
    } else {
        1.0 - smoothstep(4.0, 5.5, h)
    }
}

/// The aurora's window: after dusk (21:00-22:30 up) to before dawn (03:30-04:45 down).
fn aurora_window(h: f32) -> f32 {
    if h >= 12.0 {
        smoothstep(21.0, 22.5, h)
    } else {
        1.0 - smoothstep(3.5, 4.75, h)
    }
}

/// The game day a dawn belongs to and the game night (noon to noon) an hour belongs to.
fn day_ids(day: f64) -> (i64, i64) {
    (day.floor() as i64, (day - 0.5).floor() as i64)
}

/// Per fog zone: (dawn amplitude, night amplitude, chance a given dawn / night has fog).
fn fog_profile(zone: u32) -> Option<(f32, f32, f32)> {
    Some(match zone {
        DUSKWOOD => (1.0, 0.85, 0.85),
        TIRISFAL => (1.0, 0.7, 0.75),
        SWAMP_OF_SORROWS => (1.0, 0.8, 0.85),
        ASHENVALE => (0.8, 0.0, 0.65),
        ELWYNN => (0.4, 0.0, 0.5),
        _ => return None,
    })
}

/// The ground-fog target for a zone at a game time.
fn fog_target(zone: u32, day: f64, h: f32) -> f32 {
    let Some((dawn_amp, night_amp, chance)) = fog_profile(zone) else {
        return 0.0;
    };
    let (day_id, night_id) = day_ids(day);
    let dawn_w = if roll(day_id, zone, 1) < chance {
        dawn_amp * (0.65 + 0.35 * roll(day_id, zone, 2)) * dawn(h)
    } else {
        0.0
    };
    let night_w = if night_amp > 0.0 && roll(night_id, zone, 3) < chance {
        night_amp * (0.6 + 0.4 * roll(night_id, zone, 4)) * night(h)
    } else {
        0.0
    };
    dawn_w.max(night_w)
}

/// Ash / dust targets: always on in their zones, breathing slowly over the game day.
fn ash_targets(zone: u32, day: f64) -> (f32, f32) {
    let (day_id, _) = day_ids(day);
    // Two slow waves (~3.4 h and ~1.3 h of game time) with a seeded phase per day.
    let p = roll(day_id, zone, 5) * std::f32::consts::TAU;
    let t = (day.fract() as f32) * std::f32::consts::TAU;
    let breathe = 0.7 + 0.2 * (t * 7.0 + p).sin() + 0.1 * (t * 18.0 + 2.0 * p).sin();
    match zone {
        BURNING_STEPPES => (breathe, 0.0),
        SEARING_GORGE => (0.8 * breathe, 0.0),
        BLASTED_LANDS => (0.0, breathe),
        _ => (0.0, 0.0),
    }
}

/// The leaf target and palette for a zone: always some, more on some days.
fn leaf_target(zone: u32, day: f64) -> (f32, LeafPalette) {
    let (base, palette) = match zone {
        ASHENVALE => (1.0, LeafPalette::GreenGold),
        FERALAS => (0.8, LeafPalette::GreenGold),
        DUSKWOOD => (0.85, LeafPalette::Autumn),
        ELWYNN => (0.6, LeafPalette::Autumn),
        TIRISFAL => (0.65, LeafPalette::Pale),
        _ => return (0.0, LeafPalette::Autumn),
    };
    let (day_id, _) = day_ids(day);
    (base * (0.6 + 0.4 * roll(day_id, zone, 6)), palette)
}

/// The aurora target and the night's seed: ~60 % of nights in the three cold zones; MONKEY
/// (aurora everywhere): a rare one, 5 % of nights and fainter, in every other zone.
fn aurora_target(zone: u32, day: f64, h: f32) -> (f32, f32) {
    if zone == 0 {
        return (0.0, 0.0);
    }
    let cold = matches!(zone, WINTERSPRING | DUN_MOROGH | ALTERAC_MOUNTAINS);
    let (chance, lo, span) = if cold { (0.6, 0.6, 0.4) } else { (0.05, 0.35, 0.3) };
    let (_, night_id) = day_ids(day);
    let seed = roll(night_id, zone, 8);
    if roll(night_id, zone, 7) >= chance {
        return (0.0, seed);
    }
    let amp = lo + span * roll(night_id, zone, 9);
    (amp * aurora_window(h), seed)
}

/// Eases `v` toward `target` at `rate` per second.
fn ease(v: &mut f32, target: f32, rate: f32, dt: f32) {
    let step = rate * dt;
    *v += (target - *v).clamp(-step, step);
}

#[allow(clippy::too_many_arguments)] // a Bevy system's full input set
fn update_ambient(
    time: Res<Time>,
    switches: Res<AmbientSwitches>,
    areas: Option<Res<AmbientAreas>>,
    area: Option<Res<crate::terrain_stream::CurrentArea>>,
    capture_area: Option<Res<crate::terrain_stream::CaptureCameraArea>>,
    claim: Res<CameraInteriorClaim>,
    world_time: Res<WorldTime>,
    weather: Res<WeatherState>,
    frame: Option<Res<crate::lighting::MonkeyFrame>>,
    mut state: ResMut<AmbientState>,
) {
    let dt = time.delta_secs().min(0.25);
    let leaf_area = area
        .as_deref()
        .and_then(|a| a.0)
        .or_else(|| capture_area.as_deref().and_then(|a| a.0));
    state.zone = match (&areas, leaf_area) {
        (Some(areas), Some(id)) => areas.0.top_zone(id),
        _ => None,
    };
    state.cold = match (&areas, leaf_area) {
        (Some(areas), Some(id)) => {
            areas.0.is_cold(id) || state.zone.is_some_and(|z| COLD_ZONES.contains(&z))
        }
        _ => false,
    };
    state.indoors = crate::wmo_portal::camera_hides_weather(&claim);
    state.density_gain = weather.density_gain();

    let h = (world_time.minute_f / 60.0).rem_euclid(24.0);
    let day = world_time.day;
    let zone = state.zone.unwrap_or(0);

    // Weather suppression: rain/snow/sand thin the ground effects, any overcast hides the aurora.
    let precip = weather.effect_density.clamp(0.0, 1.0);
    let overcast = crate::weather::storm_blend(weather.sky_density);
    let snowing = weather.effect_kind == WeatherKind::Snow;

    let mut fog = if switches.fog {
        fog_target(zone, day, h) * (1.0 - 0.6 * precip)
    } else {
        0.0
    };
    let (mut ash, mut dust) = if switches.ash {
        let (a, d) = ash_targets(zone, day);
        (a, d * (1.0 - 0.5 * precip))
    } else {
        (0.0, 0.0)
    };
    // MONKEY (weather 4): no leaves while it snows, on snow cover, or in a cold zone at all;
    // forced leaves obey this too (and the tree-density rule in the particles).
    let snow_cover = frame.as_deref().map_or(0.0, |f| f.snow);
    let leaf_blocked = snowing || snow_cover > LEAF_SNOW_COVER_MAX || state.cold;
    state.leaves_blocked = leaf_blocked;
    let (mut leaves, mut palette) = if switches.leaves {
        let (l, p) = leaf_target(zone, day);
        (l * (1.0 - 0.6 * precip), p)
    } else {
        (0.0, LeafPalette::Autumn)
    };
    let (mut aurora, mut seed) = if switches.aurora {
        let (a, s) = aurora_target(zone, day, h);
        (a * (1.0 - overcast) * (1.0 - precip), s)
    } else {
        (0.0, 0.0)
    };

    // Forced effects for screenshots: full strength, whatever the zone, clock and weather.
    if switches.force_fog {
        fog = 1.0;
    }
    if switches.force_ash {
        ash = 1.0;
    }
    if switches.force_dust {
        dust = 1.0;
    }
    if switches.force_leaves {
        leaves = 1.0;
        if leaf_target(zone, day).0 <= 0.0 {
            palette = LeafPalette::Autumn;
        }
    }
    if leaf_blocked {
        leaves = 0.0;
    }
    if switches.force_aurora {
        aurora = 1.0;
        if seed == 0.0 {
            seed = 0.37;
        }
    }

    // Zone changes and clock windows ease over ~10-20 s; a forced effect snaps on.
    let rate = 0.08;
    let snap = |forced: bool, v: &mut f32, target: f32| {
        if forced {
            *v = target;
        } else {
            ease(v, target, rate, dt);
        }
    };
    snap(switches.force_fog, &mut state.fog, fog);
    snap(switches.force_ash, &mut state.ash, ash);
    snap(switches.force_dust, &mut state.dust, dust);
    // A snow block takes the leaves away at once (a forced layer included), never by easing.
    snap(switches.force_leaves || leaf_blocked, &mut state.leaves, leaves);
    snap(switches.force_aurora, &mut state.aurora, aurora);
    // The palette flips only while no leaves show, so a zone line never recolours live leaves.
    if state.leaves < 0.02 || switches.force_leaves {
        state.leaf_palette = palette;
    }
    if state.aurora < 0.01 || switches.force_aurora {
        state.aurora_seed = seed;
    }
}

/// The ambient effects: the zone/clock state and the camera-local particle layers.
pub(crate) struct AmbientPlugin;

/// The state update's set: the sky and particles read after it.
#[derive(SystemSet, Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct AmbientTick;

impl Plugin for AmbientPlugin {
    fn build(&self, app: &mut App) {
        let switches = AmbientSwitches::from_env();
        app.insert_resource(switches)
            .init_resource::<AmbientState>()
            .add_systems(Startup, load_areas.after(AssetSet::Open))
            .add_systems(
                Update,
                update_ambient
                    .in_set(AmbientTick)
                    .after(WeatherTick)
                    .after(WmoPvsSet)
                    .after(crate::schedule::WorldStage::Net),
            );
        particles::register(app);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolls_are_deterministic_and_spread() {
        assert_eq!(roll(123, DUSKWOOD, 1), roll(123, DUSKWOOD, 1));
        assert_ne!(roll(123, DUSKWOOD, 1), roll(124, DUSKWOOD, 1));
        let hits = (0..1000).filter(|d| roll(*d, WINTERSPRING, 7) < 0.6).count();
        assert!((520..680).contains(&hits), "~60 % of nights, got {hits}");
    }

    #[test]
    fn fog_peaks_at_dawn_and_is_gone_by_midday() {
        // Find a day with fog in Duskwood.
        let d = (0..100).find(|d| roll(*d, DUSKWOOD, 1) < 0.85).unwrap() as f64;
        assert!(fog_target(DUSKWOOD, d + 0.25, 6.5) > 0.6);
        assert_eq!(fog_target(DUSKWOOD, d + 0.5, 12.0), 0.0);
        // Elwynn: thin and never at night.
        let e = (0..100).find(|d| roll(*d, ELWYNN, 1) < 0.5).unwrap() as f64;
        assert!(fog_target(ELWYNN, e + 0.25, 6.5) <= 0.4);
        assert_eq!(fog_target(ELWYNN, e + 0.95, 23.0), 0.0);
        assert_eq!(fog_target(BURNING_STEPPES, e + 0.25, 6.5), 0.0);
    }

    #[test]
    fn night_ids_span_midnight() {
        let (_, a) = day_ids(10.0 + 22.0 / 24.0);
        let (_, b) = day_ids(11.0 + 3.0 / 24.0);
        assert_eq!(a, b, "one night from evening to the small hours");
    }

    #[test]
    fn aurora_only_in_cold_zones_at_night() {
        // MONKEY (aurora everywhere): elsewhere ~5 % of nights, fainter.
        let rare = (0..2000).filter(|n| aurora_target(DUSKWOOD, *n as f64 + 0.5 + 11.0 / 24.0, 23.0).0 > 0.0).count();
        assert!((40..=160).contains(&rare), "{rare} of 2000 nights");
        assert!((0..2000).all(|n| aurora_target(DUSKWOOD, n as f64 + 0.5 + 11.0 / 24.0, 23.0).0 <= 0.65));
        assert_eq!(aurora_target(DUSKWOOD, 5.95, 12.0).0, 0.0);
        let n = (0..100)
            .find(|n| roll(*n, WINTERSPRING, 7) < 0.6)
            .unwrap() as f64;
        // 23:00 of game day n + 0.5 → night id n.
        let day = n + 0.5 + 11.0 / 24.0;
        assert_eq!(day_ids(day).1 as f64, n);
        assert!(aurora_target(WINTERSPRING, day, 23.0).0 > 0.5);
        assert_eq!(aurora_target(WINTERSPRING, n + 1.0 + 0.5, 12.0).0, 0.0);
    }
}
