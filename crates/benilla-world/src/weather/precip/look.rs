//! MONKEY (rain types): the rain's per-grade look. The server rolls rain light / medium / heavy
//! and a thunderstorm tops the heavy band; each grade reads as a different kind of rain, not just
//! a denser one. Everything here is a smooth function of channel A (as [`WeatherState`] tracks
//! it), so a change of grade eases through the tiers instead of switching:
//!
//! | tier | A | character |
//! |---|---|---|
//! | light | up to 0.35, gone by 0.6 | drizzle: thin short faint streaks, 65 % fall, wind-led, no crowns |
//! | medium | about 0.6 | the reference look (every factor 1) |
//! | heavy | from 0.62, full at 0.9 | long fat streaks, faster, rain curtain haze, more crowns |
//! | storm | from `THUNDER_A - 0.02`, full at 0.97 | heavy plus gusting sheets that pulse with the wind field |
//!
//! `WOW_STORMS=0` makes the look the medium identity (today's rain exactly). `WOW_RAIN_DUMP=1`
//! prints the live state once a second.

use super::super::snow::smoothstep;
use super::super::storm::{self, THUNDER_A};
use super::super::WeatherState;

/// The tier tables, `[light, medium, heavy, storm]`. Fall speed (the whole velocity, so the
/// slant is kept):
const SPEED: [f32; 4] = [0.65, 1.0, 1.1, 1.2];
/// The share of the rain wind a drop takes: drizzle is led by the breeze.
const PUSH: [f32; 4] = [1.5, 1.0, 1.0, 1.15];
/// The drop spawn rate (the storm's gust pulse rides on its 1.0).
const RATE: [f32; 4] = [0.85, 1.0, 1.05, 1.0];
/// Streak length and half-width, against the reference's 2 yd by 0.05.
const LEN: [f32; 4] = [0.75, 1.0, 1.35, 1.6];
const WIDTH: [f32; 4] = [0.8, 1.0, 1.25, 1.4];
/// The near droplets' alpha.
const ALPHA: [f32; 4] = [0.8, 1.0, 1.0, 1.0];
/// The splash-crown share, against the medium look's.
const CROWNS: [f32; 4] = [0.1, 1.0, 1.6, 2.0];
/// The distant rain curtain (mist veils): 0 none, 1 a full curtain.
const VEIL: [f32; 4] = [0.0, 0.0, 0.45, 0.8];
/// The ripple rate on the ground, against the density's.
const RIPPLES: [f32; 4] = [0.6, 1.0, 1.0, 1.0];
/// The storm's gust pulse on the drop rate: `1 + this·storm·(2·gust − 1)`.
const GUST_PULSE: f32 = 0.12;

/// One frame's rain look: tier weights and the multipliers the rain layers read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RainLook {
    /// Tier weights (light, medium, heavy) summing to 1, and the thunderstorm overlay 0..1.
    pub(crate) w: [f32; 3],
    pub(crate) storm: f32,
    /// Fall speed multiplier.
    pub(crate) speed: f32,
    /// Share of the rain wind a drop takes.
    pub(crate) push: f32,
    /// Drop spawn rate multiplier, the storm's gust pulse included.
    pub(crate) rate: f32,
    /// Streak length and width multipliers (far streaks and near droplets alike).
    pub(crate) len: f32,
    pub(crate) width: f32,
    /// Near-droplet alpha.
    pub(crate) alpha: f32,
    /// Splash-crown share multiplier.
    pub(crate) crowns: f32,
    /// The rain-curtain strength.
    pub(crate) veil: f32,
    /// Ground ripple rate multiplier.
    pub(crate) ripples: f32,
}

impl RainLook {
    /// The reference look: every factor 1.
    pub(crate) const MEDIUM: RainLook = RainLook {
        w: [0.0, 1.0, 0.0],
        storm: 0.0,
        speed: 1.0,
        push: 1.0,
        rate: 1.0,
        len: 1.0,
        width: 1.0,
        alpha: 1.0,
        crowns: 1.0,
        veil: 0.0,
        ripples: 1.0,
    };

    /// The look at channel A `a`, thunderstorm level `storm` and the wind field's `gust` 0..1.
    pub(crate) fn at(a: f32, storm: f32, gust: f32) -> RainLook {
        let light = 1.0 - smoothstep(0.35, 0.6, a);
        let heavy = storm::rain_heavy(a);
        let medium = (1.0 - light - heavy).max(0.0);
        let storm = storm.clamp(0.0, 1.0);
        let pick = |t: &[f32; 4]| {
            let base = light * t[0] + medium * t[1] + heavy * t[2];
            base + (t[3] - base) * storm
        };
        let pulse = 1.0 + GUST_PULSE * storm * (2.0 * gust.clamp(0.0, 1.0) - 1.0);
        RainLook {
            w: [light, medium, heavy],
            storm,
            speed: pick(&SPEED),
            push: pick(&PUSH),
            rate: pick(&RATE) * pulse,
            len: pick(&LEN),
            width: pick(&WIDTH),
            alpha: pick(&ALPHA),
            crowns: pick(&CROWNS),
            veil: pick(&VEIL),
            ripples: pick(&RIPPLES),
        }
    }

    /// This frame's look: the identity when the storm layers are off or it is not raining.
    pub(crate) fn of(weather: &WeatherState) -> RainLook {
        let a = weather.rain_grade_a();
        if a <= 0.0 {
            return RainLook::MEDIUM;
        }
        RainLook::at(a, weather.rain_thunder, weather.wind_gust)
    }
}

/// `WOW_RAIN_DUMP` is set; read once.
pub(super) fn dump_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WOW_RAIN_DUMP").is_ok_and(|v| v.trim() != "0"))
}

/// The dump's tier name for channel A.
pub(super) fn tier_name(a: f32) -> &'static str {
    if a >= THUNDER_A + 0.1 {
        "storm"
    } else if a >= 0.62 {
        "heavy"
    } else if a >= 0.45 {
        "medium"
    } else {
        "light"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn medium_is_the_reference_look() {
        let m = RainLook::at(0.6, 0.0, 0.5);
        assert!((m.speed - 1.0).abs() < 1e-4 && (m.len - 1.0).abs() < 1e-4);
        assert!((m.width - 1.0).abs() < 1e-4 && (m.rate - 1.0).abs() < 1e-4);
        assert_eq!(m.veil, 0.0);
        let between = RainLook::at(0.5, 0.0, 0.5);
        assert!(between.speed < 1.0 && between.speed > 0.65);
    }

    #[test]
    fn light_rain_is_thin_short_slow_and_wind_led() {
        let l = RainLook::at(0.3, 0.0, 0.5);
        assert!((l.speed - 0.65).abs() < 1e-4);
        assert!(l.len < 0.8 && l.width < 0.85 && l.alpha < 0.85);
        assert!(l.push > 1.4 && l.crowns < 0.15 && l.veil == 0.0 && l.ripples < 0.7);
    }

    #[test]
    fn heavy_is_longer_fatter_faster_with_a_curtain() {
        let h = RainLook::at(0.9, 0.0, 0.5);
        assert!(h.len > 1.3 && h.width > 1.2 && h.speed > 1.05);
        assert!(h.veil > 0.44 && h.crowns > 1.5);
    }

    #[test]
    fn a_storm_pulses_with_the_gust_and_tops_the_heavy() {
        let calm = RainLook::at(1.0, 1.0, 0.0);
        let blow = RainLook::at(1.0, 1.0, 1.0);
        assert!(blow.rate > calm.rate, "{} vs {}", blow.rate, calm.rate);
        assert!(blow.rate <= 1.15, "frame cost bounded: {}", blow.rate);
        assert!(calm.len >= 1.6 - 1e-4 && calm.veil >= 0.79);
        // The pulse is only for storms.
        let h = RainLook::at(0.9, 0.0, 1.0);
        assert!((h.rate - RainLook::at(0.9, 0.0, 0.0).rate).abs() < 1e-6);
    }

    #[test]
    fn tiers_are_continuous_in_the_grade() {
        let mut prev = RainLook::at(0.25, 0.0, 0.5);
        let mut a = 0.25;
        while a < 1.0 {
            a += 0.005;
            let s = smoothstep(THUNDER_A - 0.02, 0.97, a);
            let cur = RainLook::at(a, s, 0.5);
            for (x, y, n) in [
                (prev.speed, cur.speed, "speed"),
                (prev.len, cur.len, "len"),
                (prev.width, cur.width, "width"),
                (prev.veil, cur.veil, "veil"),
                (prev.crowns, cur.crowns, "crowns"),
            ] {
                assert!((x - y).abs() < 0.08, "{n} jumps at A={a}: {x} -> {y}");
            }
            let sum: f32 = cur.w.iter().sum();
            assert!((sum - 1.0).abs() < 1e-3, "weights {:?}", cur.w);
            prev = cur;
        }
    }
}
