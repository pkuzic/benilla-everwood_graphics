//! Weather's visual state, driven by `SMSG_WEATHER`: the two channels of the reference's ramp
//! (`0x67bc70`), each a clamped lerp over `(|Δ|·scale + 0.001)·10` seconds.
//!
//! - Channel A, the effect intensity (scale 1), swings fully in about 10 s. The effect density is
//!   `max((A − 0.25)·4/3, 0)`, so nothing falls below 0.25.
//! - Channel B, the sky density (scale 4), has its endpoints clamped to [0, 0.25] by `SetWeather`
//!   (`0x67baf0`), so it also swings in about 10 s. Lighting turns it into the storm blend
//!   (`0x6d4500`): the overcast leads the rain up and starts clearing at once on the way down.
//!
//! The wire's last byte is 0 for smooth, nonzero for instant: the net handler (`0x48fa5f`) inverts
//! it for `SetWeather`, whose flag is 1 for smooth; vmangos always sends 0. The channels run on
//! real time, like the reference's ms tick (`0x42c010`), so a ramp continues through loading.

use bevy::prelude::*;

use crate::dev_state::DebugState;

mod precip;
mod snow; // MONKEY (blizzard): the snow visibility curve, blizzard factor and gusting wind
mod storm; // MONKEY (storms): sandstorm + thunderstorm factors, storm winds, lightning
mod bolt; // MONKEY (weather 4): the visible lightning bolt and the cloud glow
pub use bolt::LightningGlow;
mod rainbow; // MONKEY (rainbow): a bow after rain, opposite the sun
pub use rainbow::Rainbow;
pub mod shelter; // MONKEY (rainshelter): the rain-occlusion height map the wet lane reads
mod wetness; // MONKEY (wet): surface wetness + the rain-ripple clock -> MonkeyFrame wet0
pub use wetness::{RainSurfaces, Wetness};

/// Rain's forced-fog window, read by the effect lane's `EffectFog::Rain` row.
pub(crate) use precip::{RainLook, RAIN_FOG_END, RAIN_FOG_START};

/// Wire weather types (`SMSG_WEATHER` / vmangos `WeatherType`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum WeatherKind {
    #[default]
    Fine,
    Rain,
    Snow,
    Sand,
}

impl WeatherKind {
    pub(crate) fn from_wire(v: u32) -> Self {
        match v {
            1 => WeatherKind::Rain,
            2 => WeatherKind::Snow,
            3 => WeatherKind::Sand,
            _ => WeatherKind::Fine,
        }
    }
}

/// One ramped channel of the reference's ramp (`0x67bc70`).
#[derive(Clone, Copy, Debug)]
struct Channel {
    from: f32,
    to: f32,
    /// Ramp epoch, seconds (real time).
    start: f64,
    span_scale: f32,
}

impl Channel {
    fn new(span_scale: f32) -> Self {
        Self {
            from: 0.0,
            to: 0.0,
            start: 0.0,
            span_scale,
        }
    }

    fn value(&self, now: f64) -> f32 {
        // The `+ 0.001` sits inside the abs, as in `0x67bc70`.
        let den = ((self.to - self.from) * self.span_scale + 0.001).abs() * 10.0;
        let t = (((now - self.start) as f32) / den).clamp(0.0, 1.0);
        self.from + (self.to - self.from) * t
    }

    /// Ramps toward `target` from the old target, not the current value, as `SetWeather`
    /// (`0x67baf0`) does: a mid-swing retarget jumps back to the previous endpoint.
    fn retarget(&mut self, target: f32, now: f64) {
        self.from = self.to;
        self.to = target;
        self.start = now;
    }

    /// The wire's `instant` flag: jump straight to `target`.
    fn snap(&mut self, target: f32) {
        self.from = target;
        self.to = target;
    }
}

/// The zone weather, the reference's `CMapWeather` manager.
#[derive(Resource)]
pub struct WeatherState {
    /// The latest wire type (`Fine` included).
    pub(crate) kind: WeatherKind,
    /// The type whose effect spawns; it follows every type change at once.
    pub effect_kind: WeatherKind,
    intensity: Channel,
    sky: Channel,
    /// Channel A this frame, for instruments. Consumers take `effect_density`, which also feeds
    /// the mist rate, so mist starts past A = 0.625.
    pub(crate) intensity_a: f32,
    /// The density the active effect spawns at, resolved per frame.
    pub effect_density: f32,
    /// Channel B this frame, the sky density in [0, 0.25].
    pub sky_density: f32,
    /// The `weatherDensity` CVar, 0 to 3, which scales only the rain, snow and mist spawn rates.
    /// Deviation: it defaults to 3 where the reference registers 2, because the precipitation
    /// rates were graded against a reference install running 3.
    pub weather_density: u8,
    /// Bumped on every wire type change, the cut: emission stops at once (`0x67585d`), the open
    /// packet retires and every unreplayed packet is discarded (`0x67575a`). A same-type grade
    /// change does not cut; the rain thins on the ramp.
    pub(crate) cut_seq: u32,
    // ===== MONKEY (blizzard): the modern snow look; all zero under `WOW_BLIZZARD=0` =====
    /// `WOW_BLIZZARD` is not `0`: the snow curve, wind, near field, whiteout and overlay run.
    pub(crate) blizzard_on: bool,
    /// Channel A as seen by snow: A while snow is the effect, else decaying 0.1/s (and never above
    /// A), so the whiteout and wind fade out over a type change instead of snapping.
    snow_a: f32,
    /// The blizzard factor `smoothstep(0.65, 0.95, snow A)` times the `weatherDensity` extras gain.
    pub snow_blizzard: f32,
    /// The scene-fog whiteout weight lighting reads (the blizzard factor).
    pub snow_whiteout: f32,
    /// Light-snow presence `smoothstep(0.25, 0.35, snow A)` times the extras gain: the slight fog
    /// shortening every snowfall gets.
    pub snow_light: f32,
    /// The gusting snow wind, Bevy planar yd/s; zero without snow.
    pub snow_wind: Vec3,
    snow_wind_model: snow::SnowWind,
    // ===== MONKEY (storms): all zero under `WOW_STORMS=0` =====
    /// `WOW_STORMS` is not `0`: the sandstorm, thunderstorm, rain lens and muffled rain run.
    pub storms_on: bool,
    /// Channel A as seen by sand / rain, decaying 0.1/s off type like `snow_a`.
    sand_a: f32,
    rain_a: f32,
    /// The heavy sandstorm factor `smoothstep(0.5, 0.95, sand A)` times the extras gain.
    pub sand_storm: f32,
    /// Light-sand presence `smoothstep(0.25, 0.4, sand A)` times the extras gain.
    pub sand_light: f32,
    /// The gusting sand wind, Bevy planar yd/s; zero without sand.
    pub sand_wind: Vec3,
    sand_wind_model: snow::SnowWind,
    /// The heavy-rain factor `smoothstep(0.62, 0.9, rain A)` times the extras gain.
    pub rain_storm: f32,
    /// The gusting rain wind that slants the streaks, Bevy planar yd/s.
    pub rain_wind: Vec3,
    rain_wind_model: snow::SnowWind,
    /// MONKEY (rain types): the thunderstorm level `smoothstep(THUNDER_A - 0.02, 0.97, A)` while
    /// rain is the effect (0 otherwise and under `WOW_STORMS=0`): lightning, fog and the rain
    /// look read it.
    pub rain_thunder: f32,
    /// MONKEY (rain types): the shared wind field's gust 0..1, for the storm's rain waves.
    pub(crate) wind_gust: f32,
    /// The lightning flash this frame, 0..1 (thunderstorm only).
    pub lightning: f32,
    /// The strike's direction (Bevy, above the horizon).
    pub lightning_dir: Vec3,
    /// Bumped once per thunder clap; the clap's gain 0..1 (1 = close).
    pub thunder_seq: u32,
    pub thunder_gain: f32,
    /// MONKEY (weather 4): bumped once per strike; whether that strike was a sheet flash.
    pub lightning_seq: u32,
    pub lightning_sheet: bool,
    lightning_model: storm::Lightning,
    /// Rain on the camera lens, 0..1: rain outdoors, under open sky, eye not under water. Written
    /// by the precip gate after the interior pass.
    pub lens_rain: f32,
}

/// The `weatherDensity` quality table (`0x67b870`): the spawn-rate gain `K` in `rate = K·P·grade`.
const DENSITY_GAIN: [f32; 4] = [0.1, 0.33, 0.66, 1.0];

impl Default for WeatherState {
    fn default() -> Self {
        Self {
            kind: WeatherKind::Fine,
            effect_kind: WeatherKind::Fine,
            intensity: Channel::new(1.0),
            sky: Channel::new(4.0),
            intensity_a: 0.0,
            effect_density: 0.0,
            sky_density: 0.0,
            weather_density: 3,
            cut_seq: 0,
            blizzard_on: snow::blizzard_enabled(),
            snow_a: 0.0,
            snow_blizzard: 0.0,
            snow_whiteout: 0.0,
            snow_light: 0.0,
            snow_wind: Vec3::ZERO,
            snow_wind_model: snow::SnowWind::new(),
            storms_on: storm::storms_enabled(),
            sand_a: 0.0,
            rain_a: 0.0,
            sand_storm: 0.0,
            sand_light: 0.0,
            sand_wind: Vec3::ZERO,
            sand_wind_model: snow::SnowWind::new(),
            rain_storm: 0.0,
            rain_wind: Vec3::ZERO,
            rain_wind_model: snow::SnowWind::new(),
            rain_thunder: 0.0,
            wind_gust: 0.5,
            lightning: 0.0,
            lightning_dir: Vec3::Y,
            thunder_seq: 0,
            thunder_gain: 0.0,
            lightning_seq: 0,
            lightning_sheet: false,
            lightning_model: storm::Lightning::new(),
            lens_rain: 0.0,
        }
    }
}

impl WeatherState {
    /// Applies one wire update as `SetWeather` (`0x67baf0`); `Fine` targets 0 whatever its grade.
    fn apply(&mut self, kind: WeatherKind, grade: f32, instant: bool, now: f64) {
        let target = if kind == WeatherKind::Fine {
            0.0
        } else {
            grade.clamp(0.0, 1.0)
        };
        // A type change cuts (`0x67585d`): `effect_kind` flips at once, so a rain-to-snow swap
        // starts snow while the old drops fall out.
        if kind != self.kind {
            self.cut_seq = self.cut_seq.wrapping_add(1);
            self.effect_kind = kind;
        }
        self.kind = kind;
        // `SetWeather` clamps both sky endpoints to 0.25 (`0x8029b0`); the full grade here would
        // hold the fog at 100% for most of every downswing.
        let sky_target = target.min(0.25);
        if instant {
            self.intensity.snap(target);
            self.sky.snap(sky_target);
        } else {
            self.intensity.retarget(target, now);
            self.sky.retarget(sky_target, now);
        }
    }

    /// Resolves the frame's published values, as the reference's update driver (`0x67be40`) does.
    fn resolve(&mut self, now: f64) {
        let a = self.intensity.value(now);
        self.intensity_a = a;
        self.effect_density = ((a - 0.25) * (4.0 / 3.0)).max(0.0);
        // MONKEY (blizzard): snow shows from ~0.27 (a light flurry) instead of the 0.25 knee's
        // near-nothing; rain and sand keep the reference curve.
        if self.blizzard_on && self.effect_kind == WeatherKind::Snow {
            self.effect_density = snow::snow_density(a);
        }
        self.sky_density = self.sky.value(now);
    }

    /// MONKEY (blizzard): the snow-only factors and the wind, once per frame after `resolve`.
    fn resolve_snow(&mut self, dt: f32) {
        if !self.blizzard_on {
            return;
        }
        let a = self.intensity_a;
        self.snow_a = if self.effect_kind == WeatherKind::Snow {
            a
        } else {
            (self.snow_a - 0.1 * dt).max(0.0).min(a)
        };
        let gain = snow::extras_gain(self.weather_density);
        self.snow_blizzard = snow::blizzard(self.snow_a) * gain;
        self.snow_whiteout = self.snow_blizzard;
        self.snow_light = snow::light(self.snow_a) * gain;
        self.snow_wind = self.snow_wind_model.update(
            dt,
            snow::snow_density(self.snow_a),
            snow::blizzard(self.snow_a),
            self.snow_a > 0.25,
        );
    }

    /// MONKEY (storms): the sand and heavy-rain factors, their winds and the lightning, once per
    /// frame after `resolve`. Returns `Some(is_sheet)` on a strike frame, for the dump.
    fn resolve_storms(&mut self, dt: f32) -> Option<bool> {
        if !self.storms_on {
            return None;
        }
        let a = self.intensity_a;
        let follow = |prev: f32, on: bool| {
            if on {
                a
            } else {
                (prev - 0.1 * dt).max(0.0).min(a)
            }
        };
        self.sand_a = follow(self.sand_a, self.effect_kind == WeatherKind::Sand);
        self.rain_a = follow(self.rain_a, self.effect_kind == WeatherKind::Rain);
        let gain = snow::extras_gain(self.weather_density);
        let (sand_light, sand_heavy) = (storm::sand_light(self.sand_a), storm::sand_heavy(self.sand_a));
        self.sand_storm = sand_heavy * gain;
        self.sand_light = sand_light * gain;
        self.sand_wind = self.sand_wind_model.step(
            dt,
            (self.sand_a > 0.25).then(|| storm::sand_wind_drive(sand_light, sand_heavy)),
        );
        let rain_heavy = storm::rain_heavy(self.rain_a);
        self.rain_storm = rain_heavy * gain;
        self.rain_wind = self
            .rain_wind_model
            .step(dt, (self.rain_a > 0.25).then(|| storm::rain_wind_drive(rain_heavy)));
        // Lightning keys on the live rain only (a type change stops new strikes at once) and is
        // off at `weatherDensity 0` with the other extras.
        let level = if self.effect_kind == WeatherKind::Rain && a >= storm::THUNDER_A && gain > 0.0
        {
            snow::smoothstep(storm::THUNDER_A - 0.02, 0.97, a)
        } else {
            0.0
        };
        self.rain_thunder = level; // MONKEY (rain types)
        let struck = self.lightning_model.update(dt, level);
        self.lightning = self.lightning_model.flash;
        self.lightning_dir = self.lightning_model.dir;
        self.thunder_seq = self.lightning_model.thunder_seq;
        self.thunder_gain = self.lightning_model.thunder_gain;
        self.lightning_seq = self.lightning_model.strike_seq;
        self.lightning_sheet = self.lightning_model.last_sheet;
        struck
    }

    /// MONKEY (wind 2): lay the three precipitation winds on the shared [`crate::wind::WindField`]:
    /// the models keep their strength (mean, gust and the `weatherDensity`-free physics), the
    /// heading is the field's, so rain, snow and sand slant the way the trees bend and the capes
    /// blow, and the field's gust swells and eases them. Rain is capped at ~25 degrees of slant
    /// (15 yd/s against the ~32 yd/s fall).
    pub(crate) fn align_winds(&mut self, dir: Vec2, gust: f32) {
        self.wind_gust = gust.clamp(0.0, 1.0); // MONKEY (rain types)
        let dir = Vec3::new(dir.x, 0.0, dir.y);
        if !dir.is_finite() || dir.length_squared() < 0.5 {
            return;
        }
        let swell = 0.85 + 0.5 * gust.clamp(0.0, 1.0);
        let aim = |v: Vec3, cap: f32| {
            let m = v.length();
            if m > 1.0e-4 {
                dir * (m * swell).min(cap)
            } else {
                v
            }
        };
        self.snow_wind = aim(self.snow_wind, f32::INFINITY);
        self.sand_wind = aim(self.sand_wind, f32::INFINITY);
        self.rain_wind = aim(self.rain_wind, storm::RAIN_WIND_MAX);
    }

    /// MONKEY (blizzard): the raw blizzard factor (no `weatherDensity` gain), for the physics that
    /// must not change with a quality setting: the fall speed. 0 under `WOW_BLIZZARD=0`.
    pub(crate) fn snow_storm(&self) -> f32 {
        if self.blizzard_on {
            snow::blizzard(self.snow_a)
        } else {
            0.0
        }
    }

    /// MONKEY (rain types): channel A as the rain look sees it: A while rain is the effect, else
    /// decaying 0.1/s so the grade tiers ease out over a type change. 0 under `WOW_STORMS=0`.
    pub(crate) fn rain_grade_a(&self) -> f32 {
        if self.storms_on {
            self.rain_a
        } else {
            0.0
        }
    }

    /// The spawn-rate gain `K` for the current `weather_density`.
    pub(crate) fn density_gain(&self) -> f32 {
        DENSITY_GAIN[usize::from(self.weather_density.min(3))]
    }

    /// The spawn density for one type: the active type's, else 0, so its pool drains by lifetime.
    pub(crate) fn density_for(&self, kind: WeatherKind) -> f32 {
        if self.effect_kind == kind {
            self.effect_density
        } else {
            0.0
        }
    }
}

/// The storm light-blend weight (`0x6d4500`), from the sky density alone with no sun term;
/// lighting lerps the storm `LightParams` over the clear one by it.
pub fn storm_blend(sky_density: f32) -> f32 {
    (sky_density * 4.0).min(1.0)
}

/// The weather tick's set; lighting's resolve runs after it to see this frame's densities.
#[derive(SystemSet, Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct WeatherTick;

/// One step of the `WOW_WEATHER` script: (kind, grade, instant) applied at `at` seconds.
struct EnvStep {
    at: f64,
    kind: u32,
    grade: f32,
    instant: bool,
}

/// Parses `WOW_WEATHER`: `;`-separated steps of `<type>,<grade>[,smooth][@<secs>]`, so
/// `1,0.9999,smooth;0,0,smooth@20` rains at boot and clears at 20 s.
fn parse_env_script(v: &str) -> Vec<EnvStep> {
    v.split(';')
        .filter_map(|seg| {
            let (seg, at) = match seg.rsplit_once('@') {
                Some((s, at)) => (s, at.trim().parse::<f64>().ok()?),
                None => (seg, 0.0),
            };
            let mut parts = seg.split(',');
            Some(EnvStep {
                at,
                kind: parts.next()?.trim().parse().ok()?,
                grade: parts.next()?.trim().parse().ok()?,
                instant: parts.next().map(str::trim) != Some("smooth"),
            })
        })
        .collect()
}

fn weather_tick(
    time: Res<Time<Real>>,
    mut msgs: MessageReader<WeatherMessage>,
    mut state: ResMut<WeatherState>,
    mut debug: ResMut<DebugState>,
    mut env_script: Local<Option<Vec<EnvStep>>>,
    mut dump: Local<Option<bool>>,
    mut next_dump: Local<f64>,
    // MONKEY (wind 2): the shared wind field the precipitation slants with.
    wind: Option<Res<crate::wind::WindField>>,
) {
    let now = time.elapsed_secs_f64();
    // The `WOW_WEATHER` script drives the panel override, so captures and headless runs can
    // force weather without a GM `.wchange`.
    let script = env_script.get_or_insert_with(|| {
        std::env::var("WOW_WEATHER")
            .map(|v| parse_env_script(&v))
            .unwrap_or_default()
    });
    while script.first().is_some_and(|s| s.at <= now) {
        let step = script.remove(0);
        debug.weather.force = true;
        debug.weather.dirty = true;
        debug.weather.kind = step.kind;
        debug.weather.grade = step.grade;
        debug.weather.instant = step.instant;
    }
    // An armed panel override wins and consumes the wire messages, so a zone re-send cannot
    // fight it.
    if debug.weather.force {
        if debug.weather.dirty {
            debug.weather.dirty = false;
            state.apply(
                WeatherKind::from_wire(debug.weather.kind),
                debug.weather.grade,
                debug.weather.instant,
                now,
            );
        }
        msgs.clear();
    } else {
        for m in msgs.read() {
            state.apply(
                WeatherKind::from_wire(m.weather_type),
                m.grade,
                m.instant,
                now,
            );
        }
    }
    state.resolve(now);
    state.resolve_snow(time.delta_secs()); // MONKEY (blizzard)
    let struck = state.resolve_storms(time.delta_secs()); // MONKEY (storms)
    // MONKEY (wind 2): heading and gusts from the shared field.
    if let Some(w) = wind.as_deref() {
        state.align_winds(w.sample.dir, w.sample.gust);
    }

    // `WOW_WEATHER_DUMP=1` prints the live ramp at 1 Hz while a transition is in flight.
    if dump.is_none() {
        *dump = Some(std::env::var("WOW_WEATHER_DUMP").is_ok());
    }
    if *dump == Some(true) {
        if let Some(sheet) = struck {
            println!(
                "[weather] t={now:7.2}s  lightning #{} ({})",
                state.lightning_model.strikes,
                if sheet { "sheet" } else { "strike" },
            );
        }
    }
    if *dump == Some(true)
        && now >= *next_dump
        && ((state.intensity_a - state.intensity.to).abs() > 1e-4
            || (state.sky_density - state.sky.to).abs() > 1e-4
            || state.effect_density > 0.0)
    {
        *next_dump = now + 1.0;
        println!(
            "[weather] t={now:7.2}s  A={:.3}  density={:.3}  B={:.3}  bcc={:.3}  blizzard={:.3}  wind={:.1}  sand={:.2}/{:.2} sandwind={:.1}  rainstorm={:.2} rainwind={:.1}  lens={:.2}",
            state.intensity_a,
            state.effect_density,
            state.sky_density,
            storm_blend(state.sky_density),
            state.snow_blizzard,
            state.snow_wind.length(),
            state.sand_light,
            state.sand_storm,
            state.sand_wind.length(),
            state.rain_storm,
            state.rain_wind.length(),
            state.lens_rain,
        );
    }
}

/// Weather visuals: the state machine and the precipitation pools. The storm light blend is
/// lighting's, read after [`WeatherTick`].
pub(crate) struct WeatherPlugin;

/// The zone's weather command: type, grade and `instant` drive the state machine, and `sound_id`
/// names the sound loop kit. Owned here, so the world runs without a network stack.
#[derive(Message, Clone, Copy)]
pub struct WeatherMessage {
    pub weather_type: u32,
    pub grade: f32,
    /// A SoundEntries loop kit (8533..8558), 0 = clear skies.
    pub sound_id: u32,
    pub instant: bool,
}

impl Plugin for WeatherPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<WeatherState>()
            // Registered where the command is owned.
            .add_message::<WeatherMessage>()
            // After the frame's script calls, whose `weatherDensity` callback writes it.
            .add_systems(
                Update,
                weather_tick
                    .in_set(WeatherTick)
                    .after(crate::schedule::WorldStage::Present),
            );
        precip::register(app);
        bolt::register(app); // MONKEY (weather 4)
        rainbow::register(app); // MONKEY (rainbow)
        wetness::register(app); // MONKEY (wet)
        shelter::register(app); // MONKEY (rainshelter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_script_parses_steps() {
        let s = parse_env_script("1,0.9999,smooth;0,0,smooth@20");
        assert_eq!(s.len(), 2);
        assert_eq!((s[0].kind, s[0].instant, s[0].at), (1, false, 0.0));
        assert!((s[0].grade - 0.9999).abs() < 1e-6);
        assert_eq!((s[1].kind, s[1].instant), (0, false));
        assert!((s[1].at - 20.0).abs() < 1e-9);
        // A bare step is instant at t = 0.
        let s = parse_env_script("2,0.5");
        assert_eq!(s.len(), 1);
        assert!(s[0].instant && s[0].at == 0.0);
    }

    #[test]
    fn channel_a_full_swing_is_ten_seconds() {
        let mut c = Channel::new(1.0);
        c.retarget(1.0, 0.0);
        assert_eq!(c.value(0.0), 0.0);
        let mid = c.value(5.0);
        assert!((mid - 0.5).abs() < 0.01, "midpoint {mid}");
        assert!(c.value(10.02) > 0.999);
        assert_eq!(c.value(20.0), 1.0); // clamped
    }

    /// A full sky swing, 0 to 0.25, also takes about 10 s: the ×4 cancels the quarter span.
    #[test]
    fn sky_swing_is_ten_seconds_and_clears_immediately() {
        let mut s = WeatherState::default();
        s.apply(WeatherKind::Rain, 1.0, true, 0.0);
        s.resolve(0.0);
        assert!((s.sky_density - 0.25).abs() < 1e-6, "knee-clamped target");
        assert!((storm_blend(s.sky_density) - 1.0).abs() < 1e-6);
        s.apply(WeatherKind::Fine, 0.0, false, 100.0);
        s.resolve(105.0);
        assert!(
            (storm_blend(s.sky_density) - 0.5).abs() < 0.02,
            "half-clear at 5 s, got {}",
            storm_blend(s.sky_density)
        );
        s.resolve(110.1);
        assert!(storm_blend(s.sky_density) < 0.01, "clear by ~10 s");
    }

    #[test]
    fn retarget_restarts_from_old_target() {
        let mut c = Channel::new(1.0);
        c.retarget(1.0, 0.0);
        c.retarget(0.0, 5.0); // half-way up, turn around
        let v = c.value(5.0);
        assert!(
            (v - 1.0).abs() < 0.01,
            "restarts at the OLD target, got {v}"
        );
        // A downswing of about 1 takes about 10 s from the retarget.
        assert!(c.value(15.2) < 0.01);
    }

    #[test]
    fn effect_density_knee() {
        let mut s = WeatherState::default();
        s.apply(WeatherKind::Rain, 1.0, true, 0.0);
        s.resolve(0.0);
        assert!((s.effect_density - 1.0).abs() < 1e-5);
        s.apply(WeatherKind::Rain, 0.25, true, 0.0);
        s.resolve(0.0);
        assert_eq!(s.effect_density, 0.0);
        s.apply(WeatherKind::Rain, 0.625, true, 0.0);
        s.resolve(0.0);
        assert!((s.effect_density - 0.5).abs() < 1e-5);
    }

    #[test]
    fn weather_density_gain_table() {
        let mut s = WeatherState::default();
        assert_eq!(s.weather_density, 3);
        assert!((s.density_gain() - 1.0).abs() < 1e-6);
        for (wd, k) in [(0u8, 0.1f32), (1, 0.33), (2, 0.66), (3, 1.0)] {
            s.weather_density = wd;
            assert!((s.density_gain() - k).abs() < 1e-6);
        }
        s.weather_density = 200; // out-of-range setting clamps to the top entry
        assert!((s.density_gain() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn type_change_cuts_same_type_drains() {
        let mut s = WeatherState::default();
        s.apply(WeatherKind::Rain, 1.0, true, 0.0);
        let seq = s.cut_seq;
        // Same type, grade to 0: no cut; the effect drains on the ramp.
        s.apply(WeatherKind::Rain, 0.0, false, 100.0);
        assert_eq!(s.cut_seq, seq);
        assert_eq!(s.effect_kind, WeatherKind::Rain);
        s.resolve(102.0);
        assert!(s.effect_density > 0.5, "mid-drain, still raining");
        // A type change to Fine cuts, and the effect kind flips at once.
        s.apply(WeatherKind::Fine, 0.0, false, 105.0);
        assert_eq!(s.cut_seq, seq + 1);
        assert_eq!(s.effect_kind, WeatherKind::Fine);
        assert_eq!(s.density_for(WeatherKind::Rain), 0.0);
    }

    #[test]
    fn storm_blend_clamp() {
        assert_eq!(storm_blend(0.0), 0.0);
        assert!((storm_blend(0.125) - 0.5).abs() < 1e-6);
        assert_eq!(storm_blend(0.25), 1.0);
        assert_eq!(storm_blend(1.0), 1.0);
    }
}
