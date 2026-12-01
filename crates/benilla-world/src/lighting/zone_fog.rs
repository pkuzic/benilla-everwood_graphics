//! MONKEY (perf P1): per-zone fog tuning (cvar `monkeyZoneFog`, default 1; `WOW_PERF_ZONE_FOG=0`
//! for the session). A data table, zone or area id → multipliers on the `Light.dbc` fog the
//! resolve already sampled: the start fraction, the end distance, the colour, and the end under a
//! full storm (on top of the stock storm blend). A zone with no row keeps today's look exactly.
//!
//! The look aimed at is WoW Forever's: open zones see deeper (a later, softer start and a longer
//! end), the gloomy ones close in (Duskwood, the swamps), so the deep look costs nothing where the
//! fog is short. The scene fog end also feeds the doodad cull: anything wholly past it is solid
//! fog colour, so [`crate::perf_cull`]'s fog wall drops it (see `publish_fog_wall`).
//!
//! Tuning without a rebuild: `WOW_ZONE_FOG_FILE=<path>` replaces the table with a text file, one
//! row per line `id start end r g b storm_end` (`#` comments), the same columns as [`ROWS`].
//!
//! Zone changes ease over [`EASE_SECS`] so a border never snaps the fog.

use benilla_formats::Atmosphere;

/// One table row: `id` is an `AreaTable` id, a top zone or a leaf (a leaf row wins).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZoneFogRow {
    pub id: u32,
    /// × the fog start fraction (a negative storm veil is left alone).
    pub start: f32,
    /// × the fog end distance.
    pub end: f32,
    /// × the fog colour, per channel.
    pub rgb: [f32; 3],
    /// × the fog end at full storm, lerped by the storm blend.
    pub storm_end: f32,
}

const fn row(id: u32, start: f32, end: f32, rgb: [f32; 3], storm_end: f32) -> ZoneFogRow {
    ZoneFogRow {
        id,
        start,
        end,
        rgb,
        storm_end,
    }
}

const W: [f32; 3] = [1.0, 1.0, 1.0];

/// The shipped table (AreaTable ids, 1.12). Open lands deeper, gloomy lands closer; the cities
/// keep their authored fog (rows for documentation only).
pub const ROWS: &[ZoneFogRow] = &[
    // Eastern Kingdoms
    row(12, 1.25, 1.35, W, 0.85),                // Elwynn Forest: open fields, deep and soft
    row(40, 1.30, 1.50, [1.02, 1.0, 0.97], 0.85), // Westfall: dry, hazy-warm, very deep
    row(10, 0.60, 0.80, [0.92, 0.94, 1.0], 0.8),  // Duskwood: closes in, colder
    row(44, 1.15, 1.25, W, 0.85),                 // Redridge Mountains
    row(38, 1.10, 1.25, W, 0.85),                 // Loch Modan
    row(1, 1.10, 1.30, W, 0.70),                  // Dun Morogh: clear air, snow closes it hard
    row(85, 0.80, 0.90, W, 0.85),                 // Tirisfal Glades: grey murk
    row(130, 0.80, 0.90, W, 0.85),                // Silverpine Forest
    row(33, 1.0, 1.15, W, 0.8),                   // Stranglethorn Vale
    row(8, 0.50, 0.75, W, 0.8),                   // Swamp of Sorrows: thick
    row(11, 0.60, 0.85, W, 0.8),                  // Wetlands
    row(1519, 1.0, 1.0, W, 1.0),                  // Stormwind City: authored
    // Kalimdor
    row(14, 1.25, 1.40, W, 0.85),                 // Durotar
    row(17, 1.30, 1.50, W, 0.85),                 // The Barrens: endless plain
    row(215, 1.25, 1.40, W, 0.85),                // Mulgore
    row(400, 1.30, 1.50, W, 0.85),                // Thousand Needles
    row(15, 0.50, 0.75, W, 0.8),                  // Dustwallow Marsh
    row(1637, 1.0, 1.0, W, 1.0),                  // Orgrimmar: authored
];

/// Seconds a zone change eases over (to 1/e).
pub const EASE_SECS: f32 = 2.5;

/// The multipliers in force.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZoneFogMul {
    pub start: f32,
    pub end: f32,
    pub rgb: [f32; 3],
    pub storm_end: f32,
}

impl ZoneFogMul {
    pub const IDENTITY: Self = Self {
        start: 1.0,
        end: 1.0,
        rgb: [1.0; 3],
        storm_end: 1.0,
    };

    fn of(r: &ZoneFogRow) -> Self {
        Self {
            start: r.start,
            end: r.end,
            rgb: r.rgb,
            storm_end: r.storm_end,
        }
    }

    /// Apply to a sampled atmosphere: start fraction (positive only), end (× the storm term),
    /// colour (clamped to 1).
    pub fn apply(&self, atmo: &mut Atmosphere, storm: f32) {
        if *self == Self::IDENTITY {
            return;
        }
        if atmo.fog_start_frac > 0.0 {
            atmo.fog_start_frac = (atmo.fog_start_frac * self.start).min(0.95);
        }
        let storm_mul = 1.0 + (self.storm_end - 1.0) * storm.clamp(0.0, 1.0);
        atmo.fog_end *= self.end * storm_mul;
        for (c, m) in atmo.fog_color.iter_mut().zip(self.rgb) {
            *c = (*c * m).clamp(0.0, 1.0);
        }
    }

    /// Ease toward `target` by `dt` seconds.
    fn ease(&mut self, target: &Self, dt: f32) {
        let k = 1.0 - (-dt.max(0.0) / EASE_SECS).exp();
        let lerp = |a: &mut f32, b: f32| *a += (b - *a) * k;
        lerp(&mut self.start, target.start);
        lerp(&mut self.end, target.end);
        lerp(&mut self.storm_end, target.storm_end);
        for (a, b) in self.rgb.iter_mut().zip(target.rgb) {
            lerp(a, b);
        }
        // Settle exactly, so the "no row" case returns to the stock look bit for bit.
        let close = |a: f32, b: f32| (a - b).abs() < 1e-3;
        if close(self.start, target.start)
            && close(self.end, target.end)
            && close(self.storm_end, target.storm_end)
            && self.rgb.iter().zip(target.rgb).all(|(a, b)| close(*a, b))
        {
            *self = *target;
        }
    }
}

/// The resolve's per-frame state (a `Local` of `update_time_lighting`).
pub struct ZoneFogState {
    rows: Vec<ZoneFogRow>,
    cur: ZoneFogMul,
}

impl Default for ZoneFogState {
    fn default() -> Self {
        let rows = std::env::var("WOW_ZONE_FOG_FILE")
            .ok()
            .and_then(|p| match std::fs::read_to_string(&p) {
                Ok(text) => Some(parse_rows(&text)),
                Err(e) => {
                    bevy::log::warn!("WOW_ZONE_FOG_FILE {p}: {e}; using the shipped table");
                    None
                }
            })
            .unwrap_or_else(|| ROWS.to_vec());
        Self {
            rows,
            cur: ZoneFogMul::IDENTITY,
        }
    }
}

/// `id start end r g b storm_end` per line; short lines take the identity for missing columns.
pub fn parse_rows(text: &str) -> Vec<ZoneFogRow> {
    text.lines()
        .filter_map(|l| {
            let l = l.split('#').next().unwrap_or("").trim();
            if l.is_empty() {
                return None;
            }
            let v: Vec<f32> = l
                .split(|c: char| c.is_whitespace() || c == ',')
                .filter(|s| !s.is_empty())
                .filter_map(|s| s.parse().ok())
                .collect();
            let at = |i: usize| v.get(i).copied().unwrap_or(1.0);
            let id = *v.first()?;
            Some(row(id as u32, at(1), at(2), [at(3), at(4), at(5)], at(6)))
        })
        .collect()
}

impl ZoneFogState {
    /// The target for a leaf area and its top zone (a leaf row wins); identity without a row.
    pub fn target(&self, leaf: Option<u32>, zone: Option<u32>) -> ZoneFogMul {
        let find = |id: Option<u32>| id.and_then(|id| self.rows.iter().find(|r| r.id == id));
        find(leaf)
            .or_else(|| find(zone))
            .map_or(ZoneFogMul::IDENTITY, ZoneFogMul::of)
    }

    /// Step the eased multipliers and return them; `on = false` snaps to identity (an exact A/B).
    pub fn step(&mut self, on: bool, leaf: Option<u32>, zone: Option<u32>, dt: f32) -> ZoneFogMul {
        if !on {
            self.cur = ZoneFogMul::IDENTITY;
            return self.cur;
        }
        let target = self.target(leaf, zone);
        self.cur.ease(&target, dt);
        self.cur
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_row_is_the_stock_fog_exactly() {
        let mut s = ZoneFogState {
            rows: ROWS.to_vec(),
            cur: ZoneFogMul::IDENTITY,
        };
        let m = s.step(true, Some(999_999), None, 0.016);
        assert_eq!(m, ZoneFogMul::IDENTITY);
        let mut a = Atmosphere::DEFAULT;
        let before = a.fog_end;
        m.apply(&mut a, 0.0);
        assert_eq!(a.fog_end, before);
    }

    #[test]
    fn a_zone_eases_in_and_a_leaf_row_wins() {
        let mut s = ZoneFogState {
            rows: parse_rows("12 1.2 1.5 1 1 1 0.8\n87 1 2 # leaf\n"),
            cur: ZoneFogMul::IDENTITY,
        };
        let first = s.step(true, Some(5), Some(12), 0.1);
        assert!(first.end > 1.0 && first.end < 1.5, "eases, no snap");
        for _ in 0..200 {
            s.step(true, Some(5), Some(12), 0.1);
        }
        assert_eq!(s.cur.end, 1.5, "settles exactly");
        assert_eq!(s.target(Some(87), Some(12)).end, 2.0);
        assert_eq!(s.step(false, Some(87), Some(12), 0.1), ZoneFogMul::IDENTITY);
    }

    #[test]
    fn the_storm_term_shortens_and_the_veil_is_kept() {
        let m = ZoneFogMul {
            start: 2.0,
            end: 1.5,
            rgb: [1.0; 3],
            storm_end: 0.5,
        };
        let mut a = Atmosphere::DEFAULT;
        a.fog_end = 400.0;
        a.fog_start_frac = -0.5;
        m.apply(&mut a, 1.0);
        assert!((a.fog_end - 300.0).abs() < 1e-3);
        assert_eq!(a.fog_start_frac, -0.5, "a storm veil is not multiplied");
    }
}
