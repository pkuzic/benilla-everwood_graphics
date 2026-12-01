//! MONKEY (rainbow): a rainbow after rain.
//!
//! After at least half a minute of real rain, the end of the shower (the rain fading out while the sun
//! is up and not behind thick cloud) rolls a rainbow on most days. The bow stands opposite the sun:
//! the shaders (`sky.wgsl`, `cloud.wgsl`) draw the primary at 40.6-42.4 degrees around the
//! antisolar point (red outside), a faint secondary at 50-53.5 degrees (colours reversed), the
//! brighter sky inside the primary and the darker Alexander band between the two. A sun above
//! ~42 degrees puts the whole bow under the horizon on its own, so midday showers rarely show one.
//!
//! It forms while the last drops fall (~15 s), holds about a minute and a half, then fades over
//! two and a half minutes. Indoors the dome and clouds are hidden, so the bow goes with them.
//!
//! Env: `WOW_RAINBOW=0` turns it off; `WOW_RAINBOW_FORCE=1` shows it at full strength whatever
//! the weather (the sun position still places it); `WOW_RAINBOW_DUMP=1` logs the state once a
//! second.

use bevy::prelude::*;

use super::snow::smoothstep;
use super::{WeatherKind, WeatherState, WeatherTick};

/// The bow's sky uniform, read by the sky dome and the cloud layer.
#[derive(Resource, Default, Clone, Copy, Debug)]
pub struct Rainbow {
    /// Unit direction from the camera to the antisolar point (straight away from the sun).
    pub anti: Vec3,
    /// 0 (none) .. 1 (a bright bow).
    pub strength: f32,
}

impl Rainbow {
    /// `xyz` the antisolar direction, `w` the strength; quantized (1/256 strength steps) so the
    /// slow fade rewrites the materials only per step; zero when off.
    pub fn uniform(&self) -> Vec4 {
        let k = benilla_assets::quantize(self.strength.clamp(0.0, 1.0), 256.0);
        if k <= 0.0 {
            return Vec4::ZERO;
        }
        let q = |v: f32| benilla_assets::quantize(v, 1024.0);
        Vec4::new(q(self.anti.x), q(self.anti.y), q(self.anti.z), k)
    }
}

/// Rain density above this counts as "it is raining"; below `CLEAR` the shower is ending.
const RAINING: f32 = 0.2;
const CLEAR: f32 = 0.12;
/// Seconds of rain that make the air wet enough for a bow.
const WET_S: f32 = 30.0;
/// The bow's envelope after the shower ends, seconds: forms, holds, fades.
const FORM_S: f32 = 15.0;
const HOLD_S: f32 = 90.0;
const FADE_S: f32 = 150.0;
/// Share of eligible shower endings that show a bow.
const CHANCE: f32 = 0.7;

/// The tracker behind [`Rainbow`].
#[derive(Resource, Default, Debug)]
struct RainMemory {
    /// Seconds of rain (capped at `WET_S`); reset once a bow's window has passed.
    wet: f32,
    /// Seconds since the rain dropped under `CLEAR` (`None` while it rains or the air is dry).
    after: Option<f32>,
    /// This shower's roll: whether its ending shows a bow.
    lucky: bool,
    dump_acc: f32,
}

#[derive(Resource, Clone, Copy)]
struct RainbowSwitches {
    on: bool,
    force: bool,
    dump: bool,
}

/// A small hash for the per-shower roll (game day + minute, so both clients of a party agree).
fn roll(day: f64, minute: f32) -> f32 {
    let x = (day.floor() as f32 * 12.9898 + (minute / 10.0).floor() * 78.233).sin() * 43758.547;
    x - x.floor()
}

/// The sun's share of the bow: up, low enough for the arc to clear the horizon, not behind cloud.
fn sun_factor(sun: Vec3, cover: f32) -> f32 {
    let up = smoothstep(0.0, 0.06, sun.y) * (1.0 - smoothstep(0.62, 0.7, sun.y));
    up * (1.0 - 0.85 * cover.clamp(0.0, 1.0))
}

/// The envelope at `t` seconds after the shower: forms, holds, fades.
fn envelope(t: f32) -> f32 {
    smoothstep(0.0, FORM_S, t) * (1.0 - smoothstep(HOLD_S, HOLD_S + FADE_S, t))
}

#[allow(clippy::too_many_arguments)]
fn update_rainbow(
    time: Res<Time>,
    sw: Res<RainbowSwitches>,
    weather: Res<WeatherState>,
    light: Res<crate::lighting::WowLighting>,
    clock: Res<crate::lighting::WorldTime>,
    clouds: Res<crate::clouds::CloudCoverage>,
    mut mem: ResMut<RainMemory>,
    mut bow: ResMut<Rainbow>,
) {
    let dt = time.delta_secs().min(0.25);
    let sun = light.celestial_dir.normalize_or(Vec3::Y);
    bow.anti = -sun;
    if !sw.on {
        bow.strength = 0.0;
        return;
    }
    let rain = if weather.effect_kind == WeatherKind::Rain {
        weather.effect_density
    } else {
        0.0
    };
    if rain > RAINING {
        mem.wet = (mem.wet + dt).min(WET_S);
        mem.after = None;
    } else if rain < CLEAR && mem.wet >= WET_S {
        if mem.after.is_none() {
            mem.lucky = roll(clock.day, clock.minute_f) < CHANCE;
        }
        let t = mem.after.unwrap_or(0.0) + dt;
        mem.after = Some(t);
        if t > HOLD_S + FADE_S {
            mem.wet = 0.0;
            mem.after = None;
        }
    }
    let cover = clouds.coverage(sun * 12.0);
    let target = if sw.force {
        1.0
    } else if mem.lucky {
        mem.after.map_or(0.0, envelope) * sun_factor(sun, cover)
    } else {
        0.0
    };
    // Ease toward the target (~2 s), so a cloud over the sun dims the bow rather than cutting it.
    bow.strength += (target - bow.strength) * (1.0 - (-dt / 2.0).exp());
    if sw.force {
        bow.strength = 1.0;
    }
    if sw.dump {
        mem.dump_acc += dt;
        if mem.dump_acc >= 1.0 {
            mem.dump_acc = 0.0;
            info!(
                "rainbow: rain {:.2} wet {:.0}s after {:?} lucky {} sun.y {:.2} cover {:.2} -> {:.2}",
                rain, mem.wet, mem.after, mem.lucky, sun.y, cover, bow.strength
            );
        }
    }
}

pub(super) fn register(app: &mut App) {
    let on = |k: &str| std::env::var(k).map_or(true, |v| v.trim() != "0");
    let set = |k: &str| std::env::var(k).is_ok_and(|v| v.trim() == "1");
    app.insert_resource(RainbowSwitches {
        on: on("WOW_RAINBOW"),
        force: set("WOW_RAINBOW_FORCE"),
        dump: set("WOW_RAINBOW_DUMP"),
    })
    .init_resource::<RainMemory>()
    .init_resource::<Rainbow>()
    // Joins the consume set: it reads the resolved `WowLighting`.
    .add_systems(
        Update,
        update_rainbow
            .after(WeatherTick)
            .in_set(crate::lighting::LightingConsumeSet),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bow_forms_holds_and_fades() {
        assert_eq!(envelope(0.0), 0.0);
        assert!(envelope(FORM_S) > 0.99);
        assert!(envelope(HOLD_S) > 0.99);
        assert!(envelope(HOLD_S + FADE_S) < 0.01);
    }

    #[test]
    fn no_bow_at_night_or_high_noon() {
        assert_eq!(sun_factor(Vec3::new(0.0, -0.2, 1.0).normalize(), 0.0), 0.0);
        assert_eq!(sun_factor(Vec3::new(0.0, 0.95, 0.3).normalize(), 0.0), 0.0);
        assert!(sun_factor(Vec3::new(0.0, 0.3, 1.0).normalize(), 0.0) > 0.9);
        assert!(sun_factor(Vec3::new(0.0, 0.3, 1.0).normalize(), 1.0) < 0.2);
    }
}
