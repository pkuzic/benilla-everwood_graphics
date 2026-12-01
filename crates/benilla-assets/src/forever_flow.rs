//! MONKEY (forever flow): WoW Forever's per-tile river flow maps, the current of the stock world.
//!
//! **Data.** This repository ships no flow maps: the `forever-flow` feature is off, this module
//! has no tiles, and the world's current is the authored MCLQ field (and the sea's drift) alone,
//! so the water works as is. The format below is WoW Forever's per-tile flow maps
//! (`world/liquidflow/<map>/<map>_X_Y.blp`, 256x256 RG, 128 = still, see `THIRD-PARTY.md`)
//! re-encoded into one blob; a build with the feature expects it at
//! `crates/benilla-assets/data/forever_flow/forever_flow.bin`, which is not distributed here.
//!
//! **Encoding.** The blob is `b"EWFL"`, `u32` version 1, `u32` count, then per tile `u16` map id
//! (`Map.dbc`: 0 Azeroth, 1 Kalimdor), `u8` tile x (column, from `-y`), `u8` tile y (row, from
//! `-x`), `u32` length and a 256x256 grey+alpha PNG. Texel row 0 is the tile's north edge, column 0
//! its west edge (the ADT lattice). Grey is the motion toward WoW `+x` (north), alpha toward WoW `+y`
//! (west), both `byte / 128 - 1`, already in WoW axes and already the direction the water moves
//! (Forever's shader decode `v = c * 1.99219 - 1` and its sample-offset sign are applied by the
//! converter). One unit is 50 yd per Forever flow cycle (`G * 99.6094 - 50` in its vertex shader).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Texels per tile side.
pub const FLOW_TEXELS: usize = 256;

/// One decoded tile: `FLOW_TEXELS²` motions `[toward +x, toward +y]` in Forever units (1 = 50 yd
/// per flow cycle), row-major from the north-west corner.
pub struct ForeverFlowTile {
    pub texels: Vec<[f32; 2]>,
}

impl ForeverFlowTile {
    /// The motion at one texel, Forever units, WoW axes.
    pub fn texel(&self, row: usize, col: usize) -> [f32; 2] {
        self.texels[row * FLOW_TEXELS + col]
    }
}

#[cfg(feature = "forever-flow")]
const BLOB: &[u8] = include_bytes!("../data/forever_flow/forever_flow.bin");
#[cfg(not(feature = "forever-flow"))]
const BLOB: &[u8] = &[];

/// `(map, tx, ty)` → the tile's PNG bytes in [`BLOB`].
fn index() -> &'static HashMap<(u32, u32, u32), &'static [u8]> {
    static INDEX: OnceLock<HashMap<(u32, u32, u32), &'static [u8]>> = OnceLock::new();
    INDEX.get_or_init(|| parse_index(BLOB))
}

fn parse_index(blob: &'static [u8]) -> HashMap<(u32, u32, u32), &'static [u8]> {
    let mut out = HashMap::new();
    if blob.len() < 12 || &blob[..4] != b"EWFL" {
        return out;
    }
    let u32_at = |o: usize| u32::from_le_bytes([blob[o], blob[o + 1], blob[o + 2], blob[o + 3]]);
    if u32_at(4) != 1 {
        return out;
    }
    let count = u32_at(8) as usize;
    let mut o = 12;
    for _ in 0..count {
        if o + 8 > blob.len() {
            break;
        }
        let map = u32::from(u16::from_le_bytes([blob[o], blob[o + 1]]));
        let (tx, ty) = (u32::from(blob[o + 2]), u32::from(blob[o + 3]));
        let len = u32_at(o + 4) as usize;
        o += 8;
        if o + len > blob.len() {
            break;
        }
        out.insert((map, tx, ty), &blob[o..o + len]);
        o += len;
    }
    out
}

/// Whether this build carries any Forever flow tile at all.
pub fn available() -> bool {
    !index().is_empty()
}

/// How many tiles a map has (0 for a map Forever never painted, or without the feature).
pub fn tile_count(map: u32) -> usize {
    index().keys().filter(|k| k.0 == map).count()
}

/// The decoded tile `(tx, ty)` of `map`, decoded once and shared; `None` where Forever painted no
/// current (every other tile, and every tile without the feature).
pub fn tile(map: u32, tx: u32, ty: u32) -> Option<Arc<ForeverFlowTile>> {
    static CACHE: OnceLock<Mutex<HashMap<(u32, u32, u32), Arc<ForeverFlowTile>>>> =
        OnceLock::new();
    let key = (map, tx, ty);
    let png = *index().get(&key)?;
    let cache = CACHE.get_or_init(Default::default);
    if let Some(t) = cache.lock().ok()?.get(&key) {
        return Some(t.clone());
    }
    let img = image::load_from_memory_with_format(png, image::ImageFormat::Png)
        .ok()?
        .to_luma_alpha8();
    if img.width() as usize != FLOW_TEXELS || img.height() as usize != FLOW_TEXELS {
        return None;
    }
    let texels = img
        .pixels()
        .map(|p| [f32::from(p.0[0]) / 128.0 - 1.0, f32::from(p.0[1]) / 128.0 - 1.0])
        .collect();
    let t = Arc::new(ForeverFlowTile { texels });
    cache.lock().ok()?.insert(key, t.clone());
    Some(t)
}

/// `Map.dbc` id of a map directory Forever painted (`Azeroth` 0, `Kalimdor` 1), case-insensitive.
pub fn map_id_of_directory(dir: &str) -> Option<u32> {
    if dir.eq_ignore_ascii_case("azeroth") {
        Some(0)
    } else if dir.eq_ignore_ascii_case("kalimdor") {
        Some(1)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_or_foreign_blob_has_no_tiles() {
        assert!(parse_index(&[]).is_empty());
        assert!(parse_index(b"NOPE\x01\0\0\0\0\0\0\0").is_empty());
    }

    #[test]
    fn map_directories() {
        assert_eq!(map_id_of_directory("Azeroth"), Some(0));
        assert_eq!(map_id_of_directory("KALIMDOR"), Some(1));
        assert_eq!(map_id_of_directory("DeadminesInstance"), None);
    }

    /// A build with the data ships both continents, and every tile decodes to a still-or-moving field
    /// with some current in it (the converter drops all-still tiles).
    #[cfg(feature = "forever-flow")]
    #[test]
    fn a_build_with_the_data_carries_both_continents() {
        assert!(tile_count(0) > 40, "Azeroth: {}", tile_count(0));
        assert!(tile_count(1) > 30, "Kalimdor: {}", tile_count(1));
        for &(map, tx, ty) in index().keys() {
            let t = tile(map, tx, ty).expect("decodes");
            assert_eq!(t.texels.len(), FLOW_TEXELS * FLOW_TEXELS);
            let moving = t
                .texels
                .iter()
                .filter(|v| v[0].abs() + v[1].abs() > 0.02)
                .count();
            assert!(moving > 0, "tile {map} {tx} {ty} is still");
        }
    }
}
