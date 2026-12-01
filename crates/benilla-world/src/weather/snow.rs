//! MONKEY (blizzard): the modern-client snow look layered on the reference's snow law.
//!
//! - **Visibility**: snow shows from channel A ≈ 0.27 (a light flurry) and scales smoothly to 1,
//!   where the reference's `max((A − 0.25)·4/3, 0)` knee leaves grades under ~0.35 near-empty.
//! - **Blizzard** = `smoothstep(0.65, 0.95, A)`, snow only: the rate boost, the near-field flakes,
//!   the fog whiteout, the spindrift and the screen overlay all key on it.
//! - **Wind**: a gusting planar vector, its base azimuth random per session and wandering slowly,
//!   1–3 yd/s in light snow up to ~14 yd/s (gusts ~19) in a blizzard; flakes ride it.
//!
//! `WOW_BLIZZARD=0` turns all of it off (the 1.12 look exactly); the `weatherDensity` CVar scales
//! the extras (0 none, 1 half, 2 most, 3 full).

use bevy::prelude::*;

/// `WOW_BLIZZARD=0` (or `off`/`false`) disables the modern snow; read once.
pub(super) fn blizzard_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("WOW_BLIZZARD").as_deref().map(str::trim),
            Ok("0") | Ok("off") | Ok("false")
        )
    })
}

pub(super) fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Where a flurry begins: below it nothing falls.
const SNOW_VISIBLE_A: f32 = 0.27;
/// The flurry's floor density once visible, so grade 0.3 already reads as snow.
const SNOW_FLOOR: f32 = 0.12;

/// The snow spawn density for channel A: a soft onset over 0.24..0.30, a 0.12 floor, then linear
/// to 1 at A = 1. A=0.3 → 0.16, 0.5 → 0.40, 0.75 → 0.70, 1 → 1.
pub(super) fn snow_density(a: f32) -> f32 {
    let onset = smoothstep(0.24, 0.30, a);
    let t = ((a - SNOW_VISIBLE_A) / (1.0 - SNOW_VISIBLE_A)).clamp(0.0, 1.0);
    onset * (SNOW_FLOOR + (1.0 - SNOW_FLOOR) * t)
}

/// The blizzard factor, `smoothstep(0.65, 0.95, A)`.
pub(super) fn blizzard(a: f32) -> f32 {
    smoothstep(0.65, 0.95, a)
}

/// Light-snow presence: 0 at 0.25, 1 by 0.35.
pub(super) fn light(a: f32) -> f32 {
    smoothstep(0.25, 0.35, a)
}

/// The `weatherDensity` gain on the extras: 0 off, 1 half, 2 most, 3 full.
pub(super) fn extras_gain(weather_density: u8) -> f32 {
    [0.0, 0.5, 0.8, 1.0][usize::from(weather_density.min(3))]
}

/// Mean wind in light snow (`+ 2·density`) and at blizzard 1, yd/s.
const WIND_CALM: f32 = 1.0;
const WIND_LIGHT_PER_DENSITY: f32 = 2.0;
const WIND_BLIZZARD: f32 = 18.0;
/// Gust depth around the mean: ±30% light, ±50% in a blizzard.
const GUST_LIGHT: f32 = 0.3;
const GUST_BLIZZARD: f32 = 0.3;
/// The three gust periods, seconds (incommensurate, so the pattern never visibly repeats).
const GUST_PERIODS: [f32; 3] = [3.3, 5.1, 8.7];
/// Azimuth wander: ±0.7 rad over ~97 s plus ±0.3 rad over ~41 s.
const WANDER: [(f32, f32); 2] = [(0.7, 97.0), (0.3, 41.0)];
/// The vector's response time to its target, seconds.
const WIND_TAU: f32 = 0.5;

/// The gusting snow wind.
pub(super) struct SnowWind {
    base_az: f32,
    phases: [f32; 4],
    t: f32,
    vel: Vec3,
}

impl SnowWind {
    pub(super) fn new() -> Self {
        // Per-session random: the clock's nanoseconds through a hash mix.
        let mut x = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0x9E37_79B9, |d| d.subsec_nanos() ^ d.as_secs() as u32)
            | 1;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as f32 / (1u32 << 24) as f32 * std::f32::consts::TAU
        };
        Self {
            base_az: next(),
            phases: [next(), next(), next(), next()],
            t: 0.0,
            vel: Vec3::ZERO,
        }
    }

    /// Advances the wind; `density` is the snow spawn density, `blizzard` the raw factor (wind is
    /// physics, not an extra, so `weatherDensity` does not calm it). Returns the Bevy planar vector.
    pub(super) fn update(&mut self, dt: f32, density: f32, blizzard: f32, active: bool) -> Vec3 {
        let light = WIND_CALM + WIND_LIGHT_PER_DENSITY * density;
        let mean = light + (WIND_BLIZZARD - light) * blizzard;
        self.step(
            dt,
            active.then_some((mean, GUST_LIGHT + GUST_BLIZZARD * blizzard, 0.12 * blizzard)),
        )
    }

    /// MONKEY (storms): the shared gust/wander core. `drive = Some((mean yd/s, gust depth, gust
    /// veer rad))` blows, `None` calms; the snow wind and the storm winds (sand, heavy rain) are
    /// separate instances with their own session-random headings.
    pub(super) fn step(&mut self, dt: f32, drive: Option<(f32, f32, f32)>) -> Vec3 {
        if dt <= 0.0 {
            return self.vel;
        }
        // Wrap well inside f32 precision; every period divides nothing exactly, a seam once a day.
        self.t = (self.t + dt) % 86_400.0;
        let target = if let Some((mean, gust, veer)) = drive {
            let tau = std::f32::consts::TAU;
            let n = 0.5 * (tau * self.t / GUST_PERIODS[0] + self.phases[0]).sin()
                + 0.3 * (tau * self.t / GUST_PERIODS[1] + self.phases[1]).sin()
                + 0.2 * (tau * self.t / GUST_PERIODS[2] + self.phases[2]).sin();
            let speed = (mean * (1.0 + gust * n)).max(0.0);
            let az = self.base_az
                + WANDER[0].0 * (tau * self.t / WANDER[0].1 + self.phases[3]).sin()
                + WANDER[1].0 * (tau * self.t / WANDER[1].1 + self.phases[1]).sin()
                + veer * n;
            Vec3::new(az.cos(), 0.0, az.sin()) * speed
        } else {
            Vec3::ZERO
        };
        self.vel += (target - self.vel) * (1.0 - (-dt / WIND_TAU).exp());
        self.vel
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snow_density_curve() {
        assert_eq!(snow_density(0.2), 0.0);
        assert!(snow_density(0.27) > 0.0, "a flurry from 0.27");
        assert!((snow_density(0.3) - 0.156).abs() < 0.01);
        assert!((snow_density(1.0) - 1.0).abs() < 1e-6);
        let mut prev = 0.0;
        for i in 0..=100 {
            let d = snow_density(i as f32 / 100.0);
            assert!(d >= prev, "monotonic");
            prev = d;
        }
    }

    #[test]
    fn blizzard_band() {
        assert_eq!(blizzard(0.6), 0.0);
        assert!((blizzard(0.8) - 0.5).abs() < 1e-6);
        assert_eq!(blizzard(1.0), 1.0);
    }

    #[test]
    fn wind_speeds() {
        let mut w = SnowWind::new();
        let mut max: f32 = 0.0;
        let mut sum = 0.0;
        for _ in 0..6000 {
            let v = w.update(1.0 / 60.0, 1.0, 1.0, true).length();
            max = max.max(v);
            sum += v;
        }
        let mean = sum / 6000.0;
        assert!((10.0..18.0).contains(&mean), "blizzard mean {mean}");
        assert!(max < 30.0, "gust max {max}");
        let mut w = SnowWind::new();
        for _ in 0..600 {
            w.update(1.0 / 60.0, 0.3, 0.0, true);
        }
        let v = w.update(1.0 / 60.0, 0.3, 0.0, true).length();
        assert!(v < 3.0, "light snow wind {v}");
    }
}
