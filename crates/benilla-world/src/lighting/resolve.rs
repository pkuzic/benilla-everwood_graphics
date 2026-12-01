//! The per-frame time-of-day resolve: `Light.dbc` sampled at the camera eye for the game clock
//! (the server's, a debug scrub, or the noon fallback) into [`super::WowLighting`], with the scene
//! fog, the camera-in-WMO interior-fog crossfade and the startup seed.

use bevy::prelude::*;

use crate::dev_state::DebugState;
use crate::terrain_stream::SPAWN_XY;
use crate::view::WorldCamera;
use crate::world_map::CurrentMap;
use benilla_assets::coords::bevy_to_wow;
use benilla_assets::{LockRecover, WorldAssets};
use benilla_formats::{Atmosphere, LightCatalog};

use super::{daynight, quantize_glow, ClockSource, GameClock, LightSampler, WowLighting};

/// The scene-fog stage (`0x6cee30`): the pushed pair `end = min(zone end, farclip)` and
/// `start = frac × end`, unclamped. The storm's negative fraction (Elwynn −0.5) floors the near
/// field at `1 − 1/(1−frac)`, about 33% fog at the eye: the constant storm veil.
fn scene_fog(fog_end_raw: f32, fog_start_frac: f32, farclip: f32) -> (f32, f32) {
    let end = fog_end_raw.min(farclip);
    (fog_start_frac * end, end)
}

/// The camera-in-WMO fog crossfade rate, `[0x8115b0] = 0.25`/s: 4 s in and 4 s out
/// (`0x6cefcb`–`0x6cf051`).
const WMO_FOG_RAMP_PER_SEC: f32 = 0.25;

/// The camera-in-WMO interior crossfade, the reference's `[0xce9bdc]`, its fog target staged at
/// `0x6cef43`–`0x6cef62`: in a WMO interior the scene fog, storm veil included, fades toward the
/// building's MFOG fog over 4 s, and the same `t` is the WMO skybox's slot alpha (`crate::skybox`
/// reads [`Self::t`]). The staged fog latches while the camera leaves, so the fade-out starts from
/// the room's fog. A fog-record switch inside a building snaps the staged target; the reference
/// re-arms a lerp there (`0x6cef92`) whose semantics are untraced.
#[derive(Resource, Default)]
pub struct WmoCrossfade {
    t: f32,
    staged: Option<crate::wmo_portal::WmoFogTarget>,
}

impl WmoCrossfade {
    /// The crossfade weight this frame, `[0, 1]`.
    pub fn t(&self) -> f32 {
        self.t
    }
    /// Advances the ramp by `dt` toward `target` and returns the committed `(color, start, end)`,
    /// staged as `end = min(end, farclip)` and `start = end × start_scalar` (`0x6cef56`).
    fn blend(
        &mut self,
        target: Option<crate::wmo_portal::WmoFogTarget>,
        scene_color: [f32; 3],
        scene_start: f32,
        scene_end: f32,
        farclip: f32,
        dt: f32,
    ) -> ([f32; 3], f32, f32) {
        if target.is_some() {
            self.staged = target;
        }
        let dir = if target.is_some() { 1.0 } else { -1.0 };
        self.t = (self.t + dir * WMO_FOG_RAMP_PER_SEC * dt).clamp(0.0, 1.0);
        let Some(s) = self.staged else {
            return (scene_color, scene_start, scene_end);
        };
        if self.t <= 0.0 {
            self.staged = None;
            return (scene_color, scene_start, scene_end);
        }
        let end = s.end.min(farclip);
        let start = end * s.start_scalar;
        let k = self.t;
        let mut color = scene_color;
        for (c, w) in color.iter_mut().zip(s.color) {
            *c += (w - *c) * k;
        }
        (
            color,
            scene_start + (start - scene_start) * k,
            scene_end + (end - scene_end) * k,
        )
    }
}

/// Loads `Light.dbc` into the [`LightSampler`] and seeds [`WowLighting`] with spawn-zone noon for
/// frame 0; without client data it stays default.
pub(super) fn setup_lighting(
    mut commands: Commands,
    world_assets: Option<ResMut<WorldAssets>>,
    view: Res<crate::view::ViewDistance>,
) {
    let Some(world_assets) = world_assets else {
        return;
    };
    let mut chain = world_assets.chain.lock_recover();
    let catalog = match LightCatalog::load(&mut chain) {
        Ok(cat) => Some(cat),
        Err(e) => {
            warn!("Light.dbc unavailable, using neutral daytime lighting: {e:#}");
            None
        }
    };
    // Noon (half-minute 1440), clear and dry, on the area-light blend, not the single-sphere
    // `pick_light` of `sample_noon`.
    let atmo = catalog
        .as_ref()
        .map(|c| {
            c.sample_blended(
                0,
                [SPAWN_XY.0, SPAWN_XY.1, 83.5],
                1440,
                false,
                benilla_formats::Submersion::Dry,
                false,
            )
        })
        .unwrap_or(Atmosphere::DEFAULT);
    if let Some(cat) = catalog {
        commands.insert_resource(LightSampler(cat));
    }
    info!(
        "Elwynn noon lighting from Light.dbc: sun diffuse {:?}, ambient {:?}",
        atmo.sun_diffuse, atmo.ambient
    );
    let (fog_start, fog_end) = scene_fog(atmo.fog_end, atmo.fog_start_frac, view.farclip);
    commands.insert_resource(WowLighting {
        ambient: atmo.ambient,
        diffuse: atmo.sun_diffuse,
        spec: atmo.sun_color,
        sun_dir: daynight::sun_direction(720.0),
        celestial_dir: daynight::celestial_sun_direction(720.0),
        fog_color: atmo.fog_color,
        fog_start,
        fog_end,
        // The camera starts outdoors, so the interior fog equals the scene's.
        wmo_fog_color: atmo.fog_color,
        wmo_fog_start: fog_start,
        wmo_fog_end: fog_end,
        sky: atmo.sky,
        water_river: atmo.water_river,
        water_ocean: atmo.water_ocean,
        water_river_alpha: atmo.water_river_alpha,
        water_ocean_alpha: atmo.water_ocean_alpha,
        glow: quantize_glow(atmo.glow),
        sky_warp: daynight::sky_warp(720.0, atmo.highlight_sky),
        sun_disc_scale: daynight::sun_disc_scale(720.0),
        sun_flare_dn: daynight::sun_flare_dn(720.0),
        moon_dir_white: daynight::moon_direction(720.0),
        moon_disc_scale: daynight::moon_disc_scale(720.0),
        moon_flare_dn: daynight::moon_flare_dn(720.0),
        moon_dir_02: daynight::moon02_state(0.5).0, // day 0, noon
        moon02_disc_scale: daynight::moon02_state(0.5).1,
        star_alpha: daynight::star_alpha(720.0),
        sidn_night: daynight::sidn_night_fraction(720.0),
        celestial_tint: atmo.sun_color,
        cloud_density: atmo.cloud_density,
        cloud_colors: atmo.cloud_colors,
        storm_bcc: 0.0,
        cloud_glow_dir: daynight::celestial_sun_direction(720.0), // noon: the sun
        cloud_glow_track: daynight::cloud_glow_track(720.0),
    });
}

/// The reference's HSV value-only scale (`0x6d1620`: RGB to HSV `0x7bbc80`, V × f, HSV to RGB
/// `0x7bbd60`), used by the ocean depth ramp. With H and S fixed it scales every channel by `f`,
/// so it is exactly a plain multiply. Deviation: no 8-bit repack (`×255 + 512 >> 14`), because
/// this light lane is float end to end.
fn hsv_value_scale(c: [f32; 3], f: f32) -> [f32; 3] {
    [c[0] * f, c[1] * f, c[2] * f]
}

pub(super) fn update_time_lighting(
    world_time: Res<super::WorldTime>,
    sampler: Option<Res<LightSampler>>,
    debug: Res<DebugState>,
    cam: Query<&GlobalTransform, With<WorldCamera>>,
    current_map: Option<Res<CurrentMap>>,
    eye_liquid: crate::liquid::EyeLiquid,
    viewer: Res<crate::view::Viewer>,
    weather: Option<Res<crate::weather::WeatherState>>,
    // MONKEY (fog): paired with the fog-model setting (Modern decouples the fog end from farclip
    // past the reference ceiling); a tuple keeps the system under Bevy's 16-parameter limit.
    // MONKEY (perf P1): + the zone (ambient runs after this resolve, so the read is ordered) and
    // the eased per-zone fog multipliers.
    (view, fog_setting, ambient, mut zone_fog): (
        Res<crate::view::ViewDistance>,
        Res<super::FogModelSetting>,
        Option<Res<crate::ambient::AmbientState>>,
        Local<super::zone_fog::ZoneFogState>,
    ),
    time: Res<Time>,
    wmo_fog: Res<crate::wmo_portal::CameraWmoFog>,
    mut wmo_ramp: ResMut<WmoCrossfade>,
    mut clock: ResMut<GameClock>,
    mut lighting: ResMut<WowLighting>,
    mut last_dump: Local<Option<u32>>,
    mut last_fog_dump: Local<Option<u32>>,
) {
    // `minute` drives the `Light.dbc` sample, the clock and the log; the fractional `minute_f`
    // drives the celestial positions and curves, which would otherwise step once per game minute.
    let (minute, minute_f, source) = if debug.lighting.follow_server_time {
        if world_time.live {
            (world_time.minute, world_time.minute_f, ClockSource::Server)
        } else {
            (
                world_time.minute,
                world_time.minute_f,
                ClockSource::Fallback,
            )
        }
    } else {
        let m = debug.lighting.manual_minute.min(1439);
        (m, m as f32, ClockSource::Manual)
    };
    // moon02's phase clock: the continuous day count, or under the manual scrub the day fraction.
    let day_f: f64 = match debug.lighting.follow_server_time {
        true => world_time.day,
        false => debug.lighting.manual_minute.min(1439) as f64 / 1440.0,
    };
    clock.minute = minute;
    clock.source = source;

    // The area-light blend samples the camera eye, not the character, every frame, as the
    // reference does (`0x6d2d00` reads `DNState+0x18`, stamped from the camera eye at `0x482ea0`).
    // No temporal smoothing, only the blend's spatial falloff; the spawn point stands in until the
    // camera exists.
    let wow_pos = match cam.single() {
        Ok(t) => bevy_to_wow(t.translation()),
        Err(_) => [SPAWN_XY.0, SPAWN_XY.1, 83.5],
    };
    // The map must be the current continent: `Light.dbc` spheres are filtered by continent, and
    // the wrong map falls back to the other continent's global light.
    let map = current_map.as_ref().map_or(0, |m| m.0);
    // Submerged, the underwater `LightParams` (slot 1) replaces the atmosphere for every consumer;
    // the reference switches the active param and draws no overlay.
    let submerged = eye_liquid.submersion();
    // A ghost's atmosphere is `LightParams` slot 4, the death profile (`[0xce9bb0]`), at once.
    let ghost = viewer.ghost;
    // The storm blend: `bcc = min(1, density·4)` (`0x6d4500`) lerps the storm `LightParams` over
    // the clear one, every band at once; a zone without one falls back to its clear param.
    let storm = weather
        .as_ref()
        .map_or(0.0, |w| crate::weather::storm_blend(w.sky_density));
    let mut atmo = sampler
        .as_ref()
        .map(|s| {
            let clear =
                s.0.sample_blended(map, wow_pos, minute * 2, false, submerged, ghost);
            if storm > 0.0 {
                let stormy =
                    s.0.sample_blended(map, wow_pos, minute * 2, true, submerged, ghost);
                clear.lerp(&stormy, storm)
            } else {
                clear
            }
        })
        .unwrap_or(Atmosphere::DEFAULT);
    // MONKEY (perf P1): the per-zone fog multipliers over the sampled fog (identity without a
    // row or with `monkeyZoneFog` 0), before the weather windows narrow it. Not underwater: the
    // underwater param owns the fog there.
    let zone = ambient.as_ref().and_then(|a| a.zone);
    let zone_mul = zone_fog.step(
        crate::perf_cull::zone_fog_on() && !submerged.any(),
        None,
        zone,
        time.delta_secs(),
    );
    zone_mul.apply(&mut atmo, storm);
    let sun_dir = daynight::sun_direction(minute_f);
    let celestial_dir = daynight::celestial_sun_direction(minute_f);

    // MONKEY (blizzard): snow's whiteout over the resolved atmosphere (not underwater, where the
    // underwater param owns everything): cold blue-white fog, a whitened sky, dimmer and greyer
    // sun and ambient. Light snow only tints. All 0 under `WOW_BLIZZARD=0`.
    let (snow_light, whiteout) = match &weather {
        Some(w) if !submerged.any() => (w.snow_light, w.snow_whiteout),
        _ => (0.0, 0.0),
    };
    if snow_light > 0.0 || whiteout > 0.0 {
        snow_atmosphere(&mut atmo, snow_light, whiteout, celestial_dir.y);
    }
    // MONKEY (storms): the dust wall, the heavy-rain darkening and the lightning flash, all 0 under
    // `WOW_STORMS=0` and underwater. Indoors (the interior crossfade) the flash is a faint glow
    // through the windows.
    let (sand_light, sand_heavy, rain_storm, rain_thunder, flash) = match &weather {
        Some(w) if !submerged.any() => (
            w.sand_light,
            w.sand_storm,
            w.rain_storm,
            w.rain_thunder, // MONKEY (rain types)
            w.lightning * (1.0 - STORM_FLASH_INDOOR_CUT * wmo_ramp.t()),
        ),
        _ => (0.0, 0.0, 0.0, 0.0, 0.0),
    };
    if sand_light > 0.0 || sand_heavy > 0.0 {
        sand_atmosphere(&mut atmo, sand_light, sand_heavy, celestial_dir.y);
    }
    if rain_storm > 0.0 {
        rain_storm_atmosphere(&mut atmo, rain_storm, rain_thunder);
    }
    if flash > 0.0 {
        lightning_atmosphere(&mut atmo, flash);
    }

    // Elwynn commits 125/500 clear and −139/278 at full storm (`0x6cee30`): the negative start is
    // the near veil, and the short storm end whites out the middle distance.
    let (fog_start, fog_end) = if fog_setting.modern() {
        // MONKEY (fog): identical up to farclip 777, then the end grows with the view distance.
        super::fog_model::modern_fog_end(atmo.fog_end, atmo.fog_start_frac, view.farclip)
    } else {
        scene_fog(atmo.fog_end, atmo.fog_start_frac, view.farclip)
    };
    // MONKEY (blizzard): the snow fog window, before the interior crossfade stages it.
    let (fog_start, fog_end) = snow_fog(fog_start, fog_end, snow_light, whiteout);
    // MONKEY (storms): the sand fog window.
    let (fog_start, fog_end) = sand_fog(fog_start, fog_end, sand_light, sand_heavy);
    // MONKEY (rain types): heavy rain and thunderstorms shorten the view.
    let (fog_start, fog_end) = rain_fog(fog_start, fog_end, rain_storm, rain_thunder);
    // The interior crossfade is its own triple; the scene fog stays untouched. Submerged, the
    // underwater param owns the fog and the ramp is bypassed, as the reference snaps it for magma
    // and slime inside an MFOG interior (`0x6cef6f`); the reference's MFOG underwater block
    // (`+0x24`, flags 0x100/0x10) is not applied.
    let (wmo_fog_color, wmo_fog_start, wmo_fog_end) = if submerged.any() {
        (atmo.fog_color, fog_start, fog_end)
    } else {
        wmo_ramp.blend(
            wmo_fog.0,
            atmo.fog_color,
            fog_start,
            fog_end,
            view.farclip,
            time.delta_secs(),
        )
    };
    let moon02 = daynight::moon02_state(day_f);
    // The ocean depth ramp, ocean only: ambient (`DNState+0x178`) × `fac1` down to 0.5 (`0x6d28e0`)
    // and diffuse (`+0x174`) × `fac2` down to 0.75 (`0x6d28fe`) over the first 30 yd. The block's
    // fog-colour commit is dead, overwritten from the bands.
    let (fac1, fac2) = submerged
        .ocean_depth_factors(eye_liquid.eye_z())
        .unwrap_or((1.0, 1.0));
    let resolved = WowLighting {
        ambient: hsv_value_scale(atmo.ambient, fac1),
        diffuse: hsv_value_scale(atmo.sun_diffuse, fac2),
        spec: atmo.sun_color, // row 9, the specular colour
        sun_dir,
        celestial_dir,
        fog_color: atmo.fog_color,
        fog_start,
        fog_end,
        wmo_fog_color,
        wmo_fog_start,
        wmo_fog_end,
        sky: atmo.sky,
        // Area-blended like every band (`0x6d30e0` merges all 18 colour rows): a single-sphere pick
        // snaps the tint where a sphere's weight reaches zero.
        water_river: atmo.water_river,
        water_ocean: atmo.water_ocean,
        water_river_alpha: atmo.water_river_alpha,
        water_ocean_alpha: atmo.water_ocean_alpha,
        glow: quantize_glow(atmo.glow),
        sky_warp: daynight::sky_warp(minute_f, atmo.highlight_sky),
        sun_disc_scale: daynight::sun_disc_scale(minute_f),
        sun_flare_dn: daynight::sun_flare_dn(minute_f),
        moon_dir_white: daynight::moon_direction(minute_f),
        moon_disc_scale: daynight::moon_disc_scale(minute_f),
        moon_flare_dn: daynight::moon_flare_dn(minute_f),
        moon_dir_02: moon02.0,
        moon02_disc_scale: moon02.1,
        star_alpha: daynight::star_alpha(minute_f),
        sidn_night: daynight::sidn_night_fraction(minute_f),
        celestial_tint: atmo.sun_color,
        cloud_density: atmo.cloud_density,
        cloud_colors: atmo.cloud_colors,
        // The one `bcc` that also weighted the storm blend above (`0x6d4500`).
        storm_bcc: storm,
        // The sun by day, the white moon by night (`0x6cfb00`).
        cloud_glow_dir: if daynight::cloud_glow_is_sun(minute_f) {
            celestial_dir
        } else {
            daynight::moon_direction(minute_f)
        },
        cloud_glow_track: daynight::cloud_glow_track(minute_f),
    };
    // MONKEY (perf P1): the fog wall the doodad culls read. The farther of the scene and interior
    // ends; radial only for Modern with no interior crossfade (planar depth never exceeds radial
    // distance, so planar is the conservative measure whenever the classic pair can apply).
    crate::perf_cull::publish_fog_wall(
        (!debug.lighting.disable_fog).then(|| resolved.fog_end.max(resolved.wmo_fog_end)),
        fog_setting.modern() && wmo_ramp.t() <= 0.0,
    );
    // Assigned only on a change: the deref marks the resource changed, and readers gate on that.
    if *lighting != resolved {
        *lighting = resolved;
    }
    // `WOW_FOG_DUMP=1` prints the committed scene and interior fog and the ramp `t` once a second;
    // `=frame` prints every frame, which a target flipping frame to frame needs.
    static FOG_DUMP: std::sync::OnceLock<Option<std::ffi::OsString>> = std::sync::OnceLock::new();
    if let Some(mode) = FOG_DUMP.get_or_init(|| std::env::var_os("WOW_FOG_DUMP")) {
        let sec = (mode.as_os_str() != "frame").then(|| time.elapsed_secs() as u32);
        if sec.is_none() || *last_fog_dump != sec {
            *last_fog_dump = sec;
            let b = |c: [f32; 3]| c.map(|v| (v * 255.0).round() as i32);
            eprintln!(
                "[fog] t {:.2} target {:?} scene {:?} {:.0}/{:.0} interior {:?} {:.0}/{:.0}",
                wmo_ramp.t,
                wmo_fog.0,
                b(resolved.fog_color),
                resolved.fog_start,
                resolved.fog_end,
                b(resolved.wmo_fog_color),
                resolved.wmo_fog_start,
                resolved.wmo_fog_end,
            );
        }
    }
    // `WOW_LIGHT_DUMP=1` prints the resolved light once per game minute, led by the map and eye
    // position it sampled, which `benilla-extract lightblend <map> <x> <y> <z> <minute>` replays
    // offline; `=frame` prints every frame, for anything positional.
    static LIGHT_DUMP: std::sync::OnceLock<Option<std::ffi::OsString>> = std::sync::OnceLock::new();
    if let Some(mode) = LIGHT_DUMP.get_or_init(|| std::env::var_os("WOW_LIGHT_DUMP")) {
        let key = (mode.as_os_str() != "frame").then_some(minute);
        if key.is_some() && *last_dump == key {
            return;
        }
        *last_dump = key;
        let b = |c: [f32; 3]| [c[0] * 255.0, c[1] * 255.0, c[2] * 255.0].map(|v| v.round() as i32);
        eprintln!(
            // The tail prints the ocean ramp's factors and the eye depth they came from.
            "[light] map {map} at ({:.1}, {:.1}, {:.1}) minute {minute} ({source:?}) ambient {:?} diffuse {:?} spec {:?} sun_dir {:.3} fog {:?} start/end {:.0}/{:.0} submersion {submerged:?} eye_z {:.1} ocean_fac {:.4}/{:.4}",
            wow_pos[0],
            wow_pos[1],
            wow_pos[2],
            b(resolved.ambient),
            b(resolved.diffuse),
            b(resolved.spec),
            resolved.sun_dir,
            b(resolved.fog_color),
            resolved.fog_start,
            resolved.fog_end,
            eye_liquid.eye_z(),
            fac1,
            fac2,
        );
    }
}

// ===== MONKEY (blizzard): the snow whiteout =====

/// Light snow shortens the fog window by this share.
const SNOW_LIGHT_FOG: f32 = 0.15;
/// The whiteout's fog window at blizzard 1, yd (only ever shortens the zone's).
const WHITEOUT_FOG_END: f32 = 24.0; // owner: a real white-out, ~20-25 yd visibility
const WHITEOUT_FOG_START: f32 = 0.0;
/// The whiteout fog colour by day, in the scene's gamma space, and its night brightness floor.
const WHITEOUT_COLOR: [f32; 3] = [0.72, 0.78, 0.86];
const WHITEOUT_NIGHT: f32 = 0.2;
/// How far the fog colour goes to the whiteout colour at blizzard 1, and in light snow.
const WHITEOUT_COLOR_W: f32 = 0.97;
const SNOW_LIGHT_COLOR_W: f32 = 0.15;
/// Sun and specular, and ambient: dimmed by these shares at blizzard 1 (the sun a little more, so
/// shadows soften with the overcast; the realtime shadow term itself is not touched), and all
/// three desaturated by [`WHITEOUT_DESAT`].
const WHITEOUT_DIM_SUN: f32 = 0.55;
const WHITEOUT_DIM_AMBIENT: f32 = 0.3;
const WHITEOUT_DESAT: f32 = 0.5;
/// How far the sky bands go to the fog colour at blizzard 1, so the dome meets the white wall.
const WHITEOUT_SKY: f32 = 0.98;

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn snow_smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The snow colours over a resolved atmosphere; `sun_y` is the celestial sun's height (night
/// darkens the whiteout colour to [`WHITEOUT_NIGHT`] of its day value).
fn snow_atmosphere(atmo: &mut Atmosphere, light: f32, whiteout: f32, sun_y: f32) {
    let day = snow_smoothstep(-0.12, 0.2, sun_y);
    let bright = WHITEOUT_NIGHT + (1.0 - WHITEOUT_NIGHT) * day;
    let target = WHITEOUT_COLOR.map(|c| c * bright);
    let k = SNOW_LIGHT_COLOR_W * light * (1.0 - whiteout) + WHITEOUT_COLOR_W * whiteout;
    atmo.fog_color = mix3(atmo.fog_color, target, k);
    for band in &mut atmo.sky {
        *band = mix3(*band, atmo.fog_color, WHITEOUT_SKY * whiteout);
    }
    let grey = |c: [f32; 3], dim: f32| {
        let l = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
        mix3(c, [l; 3], WHITEOUT_DESAT * whiteout).map(|v| v * (1.0 - dim * whiteout))
    };
    atmo.ambient = grey(atmo.ambient, WHITEOUT_DIM_AMBIENT);
    atmo.sun_diffuse = grey(atmo.sun_diffuse, WHITEOUT_DIM_SUN);
    atmo.sun_color = grey(atmo.sun_color, WHITEOUT_DIM_SUN);
}

/// The snow fog window: light snow takes [`SNOW_LIGHT_FOG`] off both ends, the whiteout pulls the
/// end toward [`WHITEOUT_FOG_END`] and the start toward [`WHITEOUT_FOG_START`] (from a storm's
/// negative veil start too), never lengthening the zone's own window.
fn snow_fog(start: f32, end: f32, light: f32, whiteout: f32) -> (f32, f32) {
    if light <= 0.0 && whiteout <= 0.0 {
        return (start, end);
    }
    let shorten = 1.0 - SNOW_LIGHT_FOG * light;
    let (start, end) = (start * shorten, end * shorten);
    let end = end + (end.min(WHITEOUT_FOG_END) - end) * whiteout;
    // Both ways: a far start comes in, a storm's negative veil start rises to it.
    let start = start + (WHITEOUT_FOG_START - start) * whiteout;
    (start.min(end - 1.0), end)
}

// ===== MONKEY (storms): sandstorm, heavy rain, lightning =====

/// Light sand shortens the fog window by this share.
const SAND_LIGHT_FOG: f32 = 0.25;
/// The dust wall's fog end at heavy 0.5 and 1 (the curve is `lerp(MID, FULL, ...)` over the
/// heavy band), yd: ~60 yd as the storm builds, ~40 at its worst.
const SAND_FOG_END_MID: f32 = 60.0;
const SAND_FOG_END_FULL: f32 = 40.0;
/// The dust colour by day (gamma) and its night brightness floor; how far the fog goes to it.
const SAND_FOG_COLOR: [f32; 3] = [0.62, 0.48, 0.32];
const SAND_NIGHT: f32 = 0.15;
const SAND_COLOR_W: f32 = 0.95;
const SAND_LIGHT_COLOR_W: f32 = 0.3;
/// The sun through dust: dimmed and warmed at heavy 1; ambient dimmed and warmed less.
const SAND_DIM_SUN: f32 = 0.5;
const SAND_DIM_AMBIENT: f32 = 0.2;
const SAND_WARM: [f32; 3] = [1.0, 0.82, 0.6];
/// How far the sky bands go to the dust at heavy 1.
const SAND_SKY: f32 = 0.92;

/// The heavy-rain storm light: ambient, sun and fog darkened by these shares at heavy 1.
const RAIN_DARK_LIGHT: f32 = 0.2;
const RAIN_DARK_FOG: f32 = 0.15;
/// MONKEY (rain types): the extra storm-light darkening of a thunderstorm, and the rain fog
/// window: heavy rain pulls the fog end in by this share and the start by half of it; a
/// thunderstorm adds its own share (lowest visibility).
const RAIN_DARK_THUNDER: f32 = 0.1;
const RAIN_FOG_HEAVY: f32 = 0.12;
const RAIN_FOG_THUNDER: f32 = 0.15;

/// The lightning flash colour (gamma, cold white-blue) and how far each band goes to it at flash 1.
const FLASH_COLOR: [f32; 3] = [0.82, 0.88, 1.0];
const FLASH_AMBIENT: f32 = 0.75;
// MONKEY (weather 4): the sun term a little stronger, so a close strike's leader visibly lights
// the ground; the sky and cloud lifts softer, as the strike's own glow (`weather::bolt`, a blob
// around the bolt in the sky and cloud shaders) now carries the local light.
const FLASH_DIFFUSE: f32 = 0.55;
const FLASH_SKY: f32 = 0.5;
const FLASH_FOG: f32 = 0.6;
const FLASH_CLOUD: f32 = 0.45;
/// Indoors the flash keeps `1 − this` of its weight (the interior crossfade's `t`).
const STORM_FLASH_INDOOR_CUT: f32 = 0.85;

/// The dust over a resolved atmosphere; `sun_y` darkens it at night.
fn sand_atmosphere(atmo: &mut Atmosphere, light: f32, heavy: f32, sun_y: f32) {
    let day = snow_smoothstep(-0.12, 0.2, sun_y);
    let bright = SAND_NIGHT + (1.0 - SAND_NIGHT) * day;
    let target = SAND_FOG_COLOR.map(|c| c * bright);
    let k = SAND_LIGHT_COLOR_W * light * (1.0 - heavy) + SAND_COLOR_W * heavy;
    atmo.fog_color = mix3(atmo.fog_color, target, k);
    for band in &mut atmo.sky {
        *band = mix3(*band, atmo.fog_color, SAND_SKY * heavy);
    }
    for band in &mut atmo.cloud_colors {
        *band = mix3(*band, atmo.fog_color, SAND_SKY * heavy);
    }
    let warm = |c: [f32; 3], dim: f32| {
        let w = mix3([1.0; 3], SAND_WARM, heavy);
        [0, 1, 2].map(|i| c[i] * w[i] * (1.0 - dim * heavy))
    };
    atmo.ambient = warm(atmo.ambient, SAND_DIM_AMBIENT);
    atmo.sun_diffuse = warm(atmo.sun_diffuse, SAND_DIM_SUN);
    atmo.sun_color = warm(atmo.sun_color, SAND_DIM_SUN);
}

/// The sand fog window: light sand takes [`SAND_LIGHT_FOG`] off both ends; the heavy band pulls
/// the end to 60 → 40 yd and the start to 0, never lengthening the zone's window.
fn sand_fog(start: f32, end: f32, light: f32, heavy: f32) -> (f32, f32) {
    if light <= 0.0 && heavy <= 0.0 {
        return (start, end);
    }
    let shorten = 1.0 - SAND_LIGHT_FOG * light;
    let (start, end) = (start * shorten, end * shorten);
    let wall = SAND_FOG_END_MID + (SAND_FOG_END_FULL - SAND_FOG_END_MID) * heavy;
    let end = end + (end.min(wall) - end) * snow_smoothstep(0.0, 0.5, heavy);
    let start = start + (0.0 - start) * heavy;
    (start.min(end - 1.0), end)
}

/// MONKEY (rain types): the rain fog window: heavy rain (`heavy` 0..1) pulls the end in by 30 %
/// and the start by 15 %, a thunderstorm another 20 % of the end: the lowest visibility. Never
/// lengthens, never inverts the window.
fn rain_fog(start: f32, end: f32, heavy: f32, thunder: f32) -> (f32, f32) {
    if heavy <= 0.0 {
        return (start, end);
    }
    let end2 = end * (1.0 - RAIN_FOG_HEAVY * heavy - RAIN_FOG_THUNDER * thunder * heavy);
    let start2 = start - start.max(0.0) * 0.5 * RAIN_FOG_HEAVY * heavy;
    (start2.min(end2 - 1.0), end2.min(end))
}

/// Heavy rain darkens the storm light a little further.
fn rain_storm_atmosphere(atmo: &mut Atmosphere, heavy: f32, thunder: f32) {
    // MONKEY (rain types): a thunderstorm darkens a little further still.
    let l = 1.0 - RAIN_DARK_LIGHT * heavy - RAIN_DARK_THUNDER * thunder * heavy;
    atmo.ambient = atmo.ambient.map(|c| c * l);
    atmo.sun_diffuse = atmo.sun_diffuse.map(|c| c * l);
    atmo.sun_color = atmo.sun_color.map(|c| c * l);
    atmo.fog_color = atmo.fog_color.map(|c| c * (1.0 - RAIN_DARK_FOG * heavy));
}

/// A lightning frame: ambient, sun, sky, clouds and fog thrown toward the cold flash colour.
fn lightning_atmosphere(atmo: &mut Atmosphere, flash: f32) {
    let f = flash.clamp(0.0, 1.0);
    let lift = |c: [f32; 3], w: f32| {
        let t = FLASH_COLOR.map(|v| v.max(0.0));
        [0, 1, 2].map(|i| c[i].max(c[i] + (t[i] - c[i]) * w * f))
    };
    atmo.ambient = lift(atmo.ambient, FLASH_AMBIENT);
    atmo.sun_diffuse = lift(atmo.sun_diffuse, FLASH_DIFFUSE);
    atmo.fog_color = lift(atmo.fog_color, FLASH_FOG);
    for band in &mut atmo.sky {
        *band = lift(*band, FLASH_SKY);
    }
    for band in &mut atmo.cloud_colors {
        *band = lift(*band, FLASH_CLOUD);
    }
}

#[cfg(test)]
mod storm_tests {
    use super::*;

    #[test]
    fn sand_fog_window() {
        assert_eq!(sand_fog(125.0, 500.0, 0.0, 0.0), (125.0, 500.0));
        let (s, e) = sand_fog(125.0, 500.0, 1.0, 1.0);
        assert!((e - SAND_FOG_END_FULL).abs() < 1e-3, "end {e}");
        assert!(s.abs() < 1e-3, "start {s}");
        // Never lengthens a short zone window.
        let (_, e) = sand_fog(10.0, 30.0, 1.0, 1.0);
        assert!(e <= 30.0);
    }

    #[test]
    fn rain_fog_window() {
        assert_eq!(rain_fog(125.0, 500.0, 0.0, 0.0), (125.0, 500.0));
        let (s, e) = rain_fog(125.0, 500.0, 1.0, 0.0);
        assert!((e - 440.0).abs() < 1e-3 && s < 125.0, "{s} {e}");
        let (_, e) = rain_fog(125.0, 500.0, 1.0, 1.0);
        assert!((e - 365.0).abs() < 1e-3, "storm end {e}");
    }

    #[test]
    fn flash_only_brightens() {
        let mut a = Atmosphere::DEFAULT;
        a.ambient = [0.1, 0.1, 0.1];
        let before = a.ambient;
        lightning_atmosphere(&mut a, 1.0);
        assert!(a.ambient[2] > before[2] + 0.5);
        let mut b = Atmosphere::DEFAULT;
        b.ambient = [0.95, 0.95, 0.95];
        lightning_atmosphere(&mut b, 1.0);
        assert!(b.ambient[0] >= 0.95, "never darkens a bright band");
    }
}

#[cfg(test)]
mod snow_tests {
    use super::*;

    #[test]
    fn snow_fog_window() {
        assert_eq!(snow_fog(125.0, 500.0, 0.0, 0.0), (125.0, 500.0));
        let (s, e) = snow_fog(125.0, 500.0, 1.0, 0.0);
        assert!((e - 425.0).abs() < 1e-3 && (s - 106.25).abs() < 1e-3);
        let (s, e) = snow_fog(-139.0, 278.0, 1.0, 1.0);
        assert!((e - WHITEOUT_FOG_END).abs() < 1e-3, "end {e}");
        assert!((s - WHITEOUT_FOG_START).abs() < 1e-3, "start {s}");
    }
}

/// The clear colour is the row-7 fog colour, so a fully fogged texel at the far plane meets the
/// void behind it without a seam.
pub(super) fn apply_sky_backdrop(
    lighting: Option<Res<WowLighting>>,
    mut clear: ResMut<ClearColor>,
    mut last: Local<Option<[f32; 3]>>,
) {
    let Some(l) = lighting else {
        return;
    };
    if *last == Some(l.fog_color) {
        return;
    }
    *last = Some(l.fog_color);
    // The buffer holds gamma bytes, so the clear writes the DBC value raw (`linear_rgb` converts
    // nothing); the frame's one decode is the FFXGlow combine.
    clear.0 = Color::linear_rgb(l.fog_color[0], l.fog_color[1], l.fog_color[2]);
}

#[cfg(test)]
mod ocean_ramp_tests {
    use super::hsv_value_scale;

    /// A textbook `RGB → HSV → RGB` round trip, the reference's detour written out.
    fn round_trip_v_scale(c: [f32; 3], f: f32) -> [f32; 3] {
        let (r, g, b) = (c[0], c[1], c[2]);
        let max = r.max(g).max(b);
        let min = r.min(g).min(b);
        let v = max;
        let sat = if max == 0.0 { 0.0 } else { (max - min) / max };
        let hue = if max == min {
            0.0
        } else if max == r {
            60.0 * (((g - b) / (max - min)) % 6.0)
        } else if max == g {
            60.0 * ((b - r) / (max - min) + 2.0)
        } else {
            60.0 * ((r - g) / (max - min) + 4.0)
        };
        // V *= f, H and S untouched, as `0x6d1620` does.
        let v = v * f;
        // HSV -> RGB
        let cc = v * sat;
        let x = cc * (1.0 - (((hue / 60.0) % 2.0) - 1.0).abs());
        let m = v - cc;
        let (r1, g1, b1) = match (hue / 60.0).floor() as i32 {
            0 => (cc, x, 0.0),
            1 => (x, cc, 0.0),
            2 => (0.0, cc, x),
            3 => (0.0, x, cc),
            4 => (x, 0.0, cc),
            _ => (cc, 0.0, x),
        };
        [r1 + m, g1 + m, b1 + m]
    }

    /// The value-only scale equals a plain multiply, greys and black (hue undefined) included.
    #[test]
    fn the_hsv_detour_is_a_plain_multiply() {
        let colours = [
            [0.8, 0.4, 0.1],
            [0.1, 0.1, 0.1],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.2, 0.9, 0.55],
            [0.0, 0.3, 0.7],
        ];
        for c in colours {
            for f in [1.0f32, 0.875, 0.75, 0.5] {
                let want = round_trip_v_scale(c, f);
                let got = hsv_value_scale(c, f);
                for i in 0..3 {
                    assert!(
                        (want[i] - got[i]).abs() < 1e-6,
                        "{c:?} × {f}: HSV round trip {want:?} vs multiply {got:?}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wmo_portal::WmoFogTarget;

    /// The 4 s crossfade (`[0x8115b0]` = 0.25/s): the staged fog latches on exit and releases at 0.
    #[test]
    fn wmo_fog_ramp_fades_in_and_out_over_four_seconds() {
        let mut ramp = WmoCrossfade::default();
        let target = WmoFogTarget {
            color: [1.0, 0.5, 0.0],
            end: 194.4,
            start_scalar: 0.25,
        };
        let scene = ([0.2, 0.2, 0.2], -139.0, 278.0);
        // 2 s in: the end is midway between the storm's 278 and the room's 194.4.
        let (_, _, end) = ramp.blend(Some(target), scene.0, scene.1, scene.2, 1100.0, 2.0);
        assert!((ramp.t - 0.5).abs() < 1e-6);
        assert!((end - (278.0 + (194.4 - 278.0) * 0.5)).abs() < 1e-3);
        // 4 s in: the room's fog alone, start = end × scalar.
        let (color, start, end) = ramp.blend(Some(target), scene.0, scene.1, scene.2, 1100.0, 2.0);
        assert!((end - 194.4).abs() < 1e-3);
        assert!((start - 194.4 * 0.25).abs() < 1e-3);
        assert!((color[0] - 1.0).abs() < 1e-6);
        // 2 s out with no target: the latched room fog still blends at half weight.
        let (_, _, end) = ramp.blend(None, scene.0, scene.1, scene.2, 1100.0, 2.0);
        assert!((ramp.t - 0.5).abs() < 1e-6);
        assert!((end - (278.0 + (194.4 - 278.0) * 0.5)).abs() < 1e-3);
        // 4 s out: the scene fog verbatim.
        let (color, start, end) = ramp.blend(None, scene.0, scene.1, scene.2, 1100.0, 2.0);
        assert_eq!((color, start, end), scene);
        let (c2, s2, e2) = ramp.blend(None, scene.0, scene.1, scene.2, 1100.0, 2.0);
        assert_eq!((c2, s2, e2), scene);
        assert!(ramp.staged.is_none(), "latch releases at t = 0");
    }

    /// A record end past the farclip commits the farclip (`0x6cef43` against `[0xce9b94]`), and
    /// the start scales off the clamped end.
    #[test]
    fn wmo_fog_staging_clamps_end_to_farclip() {
        let mut ramp = WmoCrossfade::default();
        let target = WmoFogTarget {
            color: [1.0; 3],
            end: 444.4,
            start_scalar: 0.25,
        };
        let (_, start, end) = ramp.blend(Some(target), [0.0; 3], 0.0, 200.0, 300.0, 4.0);
        assert!((end - 300.0).abs() < 1e-4);
        assert!((start - 75.0).abs() < 1e-4);
    }
}
