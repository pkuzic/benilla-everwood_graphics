//! MONKEY (storms): the sandstorm and thunderstorm layers over the reference's weather.
//!
//! - **Sand** (wire type 3, which the reference draws as mist alone): `heavy = smoothstep(0.5,
//!   0.95, A)` keys the dust wall (fog, light, overlay, dense streaks), `light = smoothstep(0.25,
//!   0.4, A)` the faint drifting dust every sandstorm gets. A steady strong wind with gusts carries
//!   the streaks and the dust sheets.
//! - **Thunderstorm**: rain at A ≥ [`THUNDER_A`] strikes lightning every 6–25 s (shorter in the
//!   heaviest rain): a close strike is 1–3 flickers over 0.15–0.4 s with thunder 1–6 s later
//!   (louder the sooner); a sheet flash is one dim soft glow with a far rumble. Heavy rain also
//!   gets a gusting wind that slants the streaks.
//!
//! `WOW_STORMS=0` turns all of it off (today's look exactly); `weatherDensity` scales the extras
//! like the blizzard's (0 none, 1 half, 2 most, 3 full).
//!
//! MONKEY (weather 4): a close strike also draws a visible bolt (`super::bolt`) and lights the
//! clouds around its top; a sheet flash only glows a patch of cloud low on the horizon.
//! `WOW_LIGHTNING_FORCE=<seconds>` forces a close strike every that many seconds whatever the
//! weather (for captures).

use bevy::prelude::*;

use super::snow::smoothstep;

/// `WOW_STORMS=0` (or `off`/`false`) disables the storm layers; read once.
pub(super) fn storms_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("WOW_STORMS").as_deref().map(str::trim),
            Ok("0") | Ok("off") | Ok("false")
        )
    })
}

/// The heavy sandstorm factor.
pub(super) fn sand_heavy(a: f32) -> f32 {
    smoothstep(0.5, 0.95, a)
}

/// Light-sand presence: faint drifting dust from A = 0.25, full by 0.4.
pub(super) fn sand_light(a: f32) -> f32 {
    smoothstep(0.25, 0.4, a)
}

/// The heavy-rain factor: storm light, wind and slant. Grade 0.8 → ~0.69, 1.0 → 1.
pub(super) fn rain_heavy(a: f32) -> f32 {
    smoothstep(0.62, 0.9, a)
}

/// Lightning starts at this channel A. MONKEY (rain types): the server's heavy band is 0.80-1.0;
/// its lower half is heavy rain without thunder, its upper half (A >= 0.9) a thunderstorm.
pub(super) const THUNDER_A: f32 = 0.9;

/// The sand wind: `mean = CALM + LIGHT·light + (HEAVY − that)·heavy` yd/s, gust depth and veer.
const SAND_WIND_CALM: f32 = 2.0;
const SAND_WIND_LIGHT: f32 = 4.0;
const SAND_WIND_HEAVY: f32 = 16.0;
const SAND_GUST: f32 = 0.22;
const SAND_GUST_HEAVY: f32 = 0.18;
const SAND_VEER: f32 = 0.1;

/// The sand wind's `(mean, gust, veer)` drive.
pub(super) fn sand_wind_drive(light: f32, heavy: f32) -> (f32, f32, f32) {
    let l = SAND_WIND_CALM + SAND_WIND_LIGHT * light;
    (
        l + (SAND_WIND_HEAVY - l) * heavy,
        SAND_GUST + SAND_GUST_HEAVY * heavy,
        SAND_VEER * heavy,
    )
}

/// The rain wind at heavy 0 and 1, yd/s: under the ~32 yd/s fall, 10 yd/s slants ~17°.
/// MONKEY (wind 2): light rain is breezy (2.5 yd/s, ~4 degrees); the slant caps at 15 yd/s (~25).
const RAIN_WIND_CALM: f32 = 2.5;
pub(super) const RAIN_WIND_MAX: f32 = 15.0;
const RAIN_WIND_HEAVY: f32 = 10.0;
const RAIN_GUST: f32 = 0.4;

/// The rain wind's `(mean, gust, veer)` drive.
pub(super) fn rain_wind_drive(heavy: f32) -> (f32, f32, f32) {
    (
        RAIN_WIND_CALM + (RAIN_WIND_HEAVY - RAIN_WIND_CALM) * heavy,
        RAIN_GUST,
        0.15 * heavy,
    )
}

/// The strike interval at storm level 0 and 1, seconds: `[lo, hi]` uniform.
const STRIKE_GAP_CALM: (f32, f32) = (9.0, 25.0);
const STRIKE_GAP_STORM: (f32, f32) = (6.0, 16.0);
/// The first strike after the storm starts.
const FIRST_STRIKE: (f32, f32) = (3.0, 9.0);
/// Share of strikes that are dim sheet flashes (distant, cloud-to-cloud).
const SHEET_SHARE: f32 = 0.35;

/// MONKEY (weather 4): `WOW_LIGHTNING_FORCE` is set (the bolt then always aims into view).
pub(super) fn forced() -> bool {
    force_period().is_some()
}

/// MONKEY (weather 4): `WOW_LIGHTNING_FORCE=<seconds>`: a forced close strike period; read once.
fn force_period() -> Option<f32> {
    static P: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        std::env::var("WOW_LIGHTNING_FORCE")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|s| *s > 0.0)
            .map(|s| s.max(0.5))
    })
}

/// One flicker: `start` and `dur` on the strike clock, its peak `amp`.
#[derive(Clone, Copy)]
struct Flicker {
    start: f32,
    dur: f32,
    amp: f32,
}

/// The lightning scheduler and its flash envelope.
pub(super) struct Lightning {
    rng: u32,
    /// Seconds until the next strike while the storm is on; `None` = idle (re-armed on start).
    next: Option<f32>,
    clock: f32,
    flickers: Vec<Flicker>,
    /// Pending thunder: (seconds left, gain).
    thunder: Vec<(f32, f32)>,
    /// The flash this frame, 0..1.
    pub(super) flash: f32,
    /// Where the strike is, a Bevy unit direction above the horizon.
    pub(super) dir: Vec3,
    /// Bumped once per thunder clap, which plays at [`Self::thunder_gain`].
    pub(super) thunder_seq: u32,
    pub(super) thunder_gain: f32,
    /// Strikes so far, for the dump.
    pub(super) strikes: u32,
    /// MONKEY (weather 4): bumped on every strike, with whether it was a sheet flash; the bolt
    /// layer builds a new bolt on a close one.
    pub(super) strike_seq: u32,
    pub(super) last_sheet: bool,
    /// `WOW_LIGHTNING_FORCE`: the period and the countdown to the next forced strike.
    force: Option<f32>,
    force_in: f32,
}

impl Lightning {
    pub(super) fn new() -> Self {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0x1234_5679, |d| d.subsec_nanos() ^ 0x5bd1_e995)
            | 1;
        Self {
            rng: seed,
            next: None,
            clock: 0.0,
            flickers: Vec::new(),
            thunder: Vec::new(),
            flash: 0.0,
            dir: Vec3::Y,
            thunder_seq: 0,
            thunder_gain: 0.0,
            strikes: 0,
            strike_seq: 0,
            last_sheet: false,
            force: force_period(),
            force_in: 2.0,
        }
    }

    fn rand(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        (x >> 8) as f32 / (1u32 << 24) as f32
    }

    fn range(&mut self, (lo, hi): (f32, f32)) -> f32 {
        lo + (hi - lo) * self.rand()
    }

    /// Advances the storm by `dt` (real seconds); `level` is 0 (no thunderstorm) to 1. Returns
    /// `Some(is_sheet)` on the frame a strike begins.
    pub(super) fn update(&mut self, dt: f32, level: f32) -> Option<bool> {
        if dt <= 0.0 {
            return None;
        }
        let mut struck = None;
        if level > 0.0 {
            let first = self.range(FIRST_STRIKE);
            let next = self.next.get_or_insert(first);
            *next -= dt;
            if *next <= 0.0 {
                let gap = (
                    STRIKE_GAP_CALM.0 + (STRIKE_GAP_STORM.0 - STRIKE_GAP_CALM.0) * level,
                    STRIKE_GAP_CALM.1 + (STRIKE_GAP_STORM.1 - STRIKE_GAP_CALM.1) * level,
                );
                self.next = Some(self.range(gap));
                struck = Some(self.strike(false));
            }
        } else {
            self.next = None;
        }
        // MONKEY (weather 4): the forced close strike, in any weather.
        if let Some(period) = self.force {
            self.force_in -= dt;
            if self.force_in <= 0.0 {
                self.force_in = period;
                struck = Some(self.strike(true));
            }
        }
        // The flash envelope: a 20 ms attack, then a squared decay over the flicker.
        self.clock += dt;
        let clock = self.clock;
        let mut flash: f32 = 0.0;
        for f in &self.flickers {
            let t = clock - f.start;
            if t < 0.0 || t > f.dur {
                continue;
            }
            let env = if t < 0.02 {
                t / 0.02
            } else {
                let u = (t - 0.02) / (f.dur - 0.02).max(1e-3);
                (1.0 - u) * (1.0 - u)
            };
            flash = flash.max(f.amp * env);
        }
        self.flickers.retain(|f| clock - f.start <= f.dur);
        self.flash = flash;
        // Thunder: the clap fires when its delay runs out.
        let mut fired = None;
        for t in &mut self.thunder {
            t.0 -= dt;
            if t.0 <= 0.0 {
                fired = Some(fired.map_or(t.1, |g: f32| g.max(t.1)));
            }
        }
        self.thunder.retain(|t| t.0 > 0.0);
        if let Some(g) = fired {
            self.thunder_seq = self.thunder_seq.wrapping_add(1);
            self.thunder_gain = g;
        }
        struck
    }

    /// Schedules one strike's flickers and thunder; returns whether it is a sheet flash.
    /// `close` forces a close strike (`WOW_LIGHTNING_FORCE`).
    fn strike(&mut self, close: bool) -> bool {
        self.strikes = self.strikes.wrapping_add(1);
        self.clock = 0.0;
        self.flickers.clear();
        let az = self.rand() * std::f32::consts::TAU;
        let sheet = !close && self.rand() < SHEET_SHARE;
        // MONKEY (weather 4): a sheet flash glows low on the horizon; a close strike's direction
        // is the bolt layer's (it re-aims the glow at the bolt's top).
        let el = if sheet {
            self.range((0.04, 0.22))
        } else {
            self.range((0.25, 0.9))
        };
        self.dir = Vec3::new(az.cos() * el.cos(), el.sin(), az.sin() * el.cos()).normalize();
        self.strike_seq = self.strike_seq.wrapping_add(1);
        self.last_sheet = sheet;
        if sheet {
            let dur = self.range((0.3, 0.6));
            let amp = self.range((0.22, 0.42));
            self.flickers.push(Flicker {
                start: 0.0,
                dur,
                amp,
            });
            let delay = self.range((4.0, 9.0));
            let gain = self.range((0.25, 0.4));
            self.thunder.push((delay, gain));
        } else {
            let total = self.range((0.15, 0.4));
            let n = 1 + (self.rand() * 3.0) as usize; // 1..=3
            let n = n.min(3);
            let slot = total / n as f32;
            for i in 0..n {
                // MONKEY (weather 4): the leader is always near full, so a close strike lights
                // the ground hard for a frame or two.
                let amp = if i == 0 {
                    self.range((0.92, 1.0))
                } else {
                    self.range((0.45, 0.9))
                };
                let start = slot * i as f32 + self.range((0.0, 0.25)) * slot;
                let dur = slot * self.range((0.6, 1.0)) + 0.04;
                self.flickers.push(Flicker { start, dur, amp });
            }
            // Distance 0.3..2 km → 1..6 s; nearer is louder.
            let delay = self.range((1.0, 6.0));
            let gain = 1.0 - 0.55 * (delay - 1.0) / 5.0;
            self.thunder.push((delay, gain));
        }
        sheet
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curves() {
        assert_eq!(sand_heavy(0.4), 0.0);
        assert_eq!(sand_heavy(1.0), 1.0);
        assert!(sand_light(0.3) > 0.0 && sand_light(0.5) == 1.0);
        assert_eq!(rain_heavy(0.5), 0.0);
        assert!(rain_heavy(0.8) > 0.6);
    }

    #[test]
    fn a_storm_strikes_and_thunders_after_the_flash() {
        let mut l = Lightning::new();
        let dt = 1.0 / 60.0;
        let (mut strikes, mut claps, mut peak) = (0, 0, 0.0f32);
        let mut seq = l.thunder_seq;
        for _ in 0..(60 * 120) {
            if l.update(dt, 1.0).is_some() {
                strikes += 1;
            }
            peak = peak.max(l.flash);
            if l.thunder_seq != seq {
                seq = l.thunder_seq;
                claps += 1;
            }
        }
        assert!((5..=25).contains(&strikes), "strikes in 2 min: {strikes}");
        assert!(claps + 1 >= strikes, "every strike thunders ({claps} of {strikes})");
        assert!(peak > 0.7, "a close strike flashes bright: {peak}");
        // Calm: nothing new strikes, the flash dies.
        for _ in 0..(60 * 30) {
            assert!(l.update(dt, 0.0).is_none());
        }
        assert_eq!(l.flash, 0.0);
    }
}
