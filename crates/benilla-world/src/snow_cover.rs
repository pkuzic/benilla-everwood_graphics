//! MONKEY (snow cover): how much fresh snow lies on the ground, 0..1, published in the
//! MonkeyFrame `wet_a.w` lane (`MonkeyFrame::snow`, reserved by the wet lane for this).
//!
//! - It rises while the zone weather snows (`WeatherState::effect_kind == Snow`): a full blizzard
//!   settles toward [`COVER_BLIZZARD`] in about [`RISE_BLIZZARD_S`], light snow toward
//!   [`COVER_LIGHT`] over about [`RISE_LIGHT_S`]; grades between interpolate.
//! - It melts back at [`MELT_S`] per unit of cover once the snow stops (also across a map or zone
//!   change: the new zone's weather simply stops feeding it, so the ground thaws gradually).
//! - Real time, like the weather channels.
//!
//! The receivers (`wet_hook::snow_amount` / `snow_albedo`, called from terrain, static_gx,
//! and wow_model) whiten UP-facing exterior surfaces by it: never walls,
//! never interior batches, never water (a separate pipeline), never characters. Zero = untouched.
//!
//! Knobs: `WOW_SNOW_COVER=0` turns the lane off (writes 0); `WOW_SNOW_COVER_FORCE=<0..1>` pins a
//! fixed cover (screenshots cannot wait minutes for the ramp).
//!
//! Ordering: `weather::wetness` writes `MonkeyFrame::snow = 0` whenever its own row changes; this
//! system runs in [`LightingConsumeSet`] (after the resolve, which the wet tick precedes), so its
//! value always wins, and the packer reads the frame in `PostUpdate`.

use bevy::prelude::*;

use crate::lighting::{LightingConsumeSet, MonkeyFrame};
use crate::weather::{WeatherKind, WeatherState};

/// Cover a long full blizzard settles at.
pub const COVER_BLIZZARD: f32 = 0.85;
/// Cover a long light snowfall settles at.
pub const COVER_LIGHT: f32 = 0.35;
/// Seconds from bare to [`COVER_BLIZZARD`] in a full blizzard.
pub const RISE_BLIZZARD_S: f32 = 240.0;
/// Seconds from bare to [`COVER_LIGHT`] in light snow.
pub const RISE_LIGHT_S: f32 = 480.0;
/// Seconds for a whole unit of cover to melt (0.85 thaws in ~7.5 min).
pub const MELT_S: f32 = 530.0;

/// The integrator's state, readable by anyone (debug panels, captures).
#[derive(Resource, Default, Debug, Clone, Copy)]
pub struct SnowCover {
    pub cover: f32,
}

impl SnowCover {
    /// One step. `heavy` is 0 for light snow .. 1 for a full blizzard; `None` = not snowing.
    pub fn step(&mut self, heavy: Option<f32>, dt: f32) {
        match heavy {
            Some(h) => {
                let h = h.clamp(0.0, 1.0);
                let target = COVER_LIGHT + (COVER_BLIZZARD - COVER_LIGHT) * h;
                let secs = RISE_LIGHT_S + (RISE_BLIZZARD_S - RISE_LIGHT_S) * h;
                if self.cover < target {
                    self.cover = (self.cover + target / secs * dt).min(target);
                } else {
                    // A blizzard easing to a flurry: the excess settles slowly, like a melt.
                    self.cover = (self.cover - dt / MELT_S).max(target);
                }
            }
            None => self.cover = (self.cover - dt / MELT_S).max(0.0),
        }
    }
}

fn env_f32(key: &str) -> Option<f32> {
    std::env::var(key).ok()?.trim().parse().ok()
}

/// `(enabled, forced cover)`, read once.
fn env_knobs() -> (bool, Option<f32>) {
    static ENV: std::sync::OnceLock<(bool, Option<f32>)> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| {
        let on = !matches!(
            std::env::var("WOW_SNOW_COVER").as_deref().map(str::trim),
            Ok("0") | Ok("off") | Ok("false")
        );
        (
            on,
            env_f32("WOW_SNOW_COVER_FORCE").map(|v| v.clamp(0.0, 1.0)),
        )
    })
}

/// How heavy the snow falls now, 0 light .. 1 blizzard, or `None` when it does not snow.
fn snow_grade(state: &WeatherState) -> Option<f32> {
    if state.effect_kind != WeatherKind::Snow || state.effect_density <= 0.0 {
        return None;
    }
    // The spawn density runs ~0.16 at a flurry to 1 at the top grade; the raw blizzard factor
    // (no `weatherDensity` gain: physics, not an extra) pushes the top band to 1.
    let by_density = ((state.effect_density - 0.2) / 0.8).clamp(0.0, 1.0);
    Some(by_density.max(state.snow_storm()))
}

fn snow_cover_tick(
    time: Res<Time<Real>>,
    state: Res<WeatherState>,
    mut cover: ResMut<SnowCover>,
    mut frame: ResMut<MonkeyFrame>,
) {
    let (on, forced) = env_knobs();
    cover.step(snow_grade(&state), time.delta_secs());
    let value = if !on {
        0.0
    } else {
        forced.unwrap_or(cover.cover)
    };
    if frame.snow != value {
        frame.snow = value;
    }
}

pub(crate) struct SnowCoverPlugin;

impl Plugin for SnowCoverPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SnowCover>()
            .add_systems(Update, snow_cover_tick.in_set(LightingConsumeSet));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blizzard_settles_in_about_four_minutes() {
        let mut c = SnowCover::default();
        for _ in 0..(230 * 10) {
            c.step(Some(1.0), 0.1);
        }
        assert!(c.cover > 0.8 && c.cover < COVER_BLIZZARD, "{}", c.cover);
        for _ in 0..(20 * 10) {
            c.step(Some(1.0), 0.1);
        }
        assert_eq!(c.cover, COVER_BLIZZARD);
    }

    #[test]
    fn light_snow_caps_low_and_everything_melts() {
        let mut c = SnowCover::default();
        for _ in 0..(600 * 10) {
            c.step(Some(0.0), 0.1);
        }
        assert_eq!(c.cover, COVER_LIGHT);
        let mut c = SnowCover {
            cover: COVER_BLIZZARD,
        };
        for _ in 0..(460 * 10) {
            c.step(None, 0.1);
        }
        assert_eq!(c.cover, 0.0);
    }
}
