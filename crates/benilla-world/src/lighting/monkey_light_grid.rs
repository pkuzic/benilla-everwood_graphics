//! MONKEY (perf 1115 light grid): a camera-centred horizontal grid over the packed EXTERIOR point
//! lights, appended to the room-claim table (the one storage buffer only `static_gx` reads), so
//! `point_light_pick` walks the few lights that can reach a cell instead of all ≤255.
//!
//! Exactness: a light is listed in a cell when its HORIZONTAL distance to the cell's rectangle is
//! ≤ its range. The pick's candidacy is a 3-D `|light − anchor| ≤ range`, which implies the
//! horizontal test, so every light the full walk could accept is in the anchor's list. Lists are in
//! ascending table index (counting sort), so the strictly-less insertion keeps the full walk's tie
//! order: the pick returns the bit-identical selection. INTERIOR fixtures (colour `.w > 0.5`) are
//! left out — the pick skips them before ranking anyway. A list that would overflow the region
//! turns the grid off for that frame (header word 0 = 0 → the shader's unchanged full walk).
//! `WOW_PERF_LIGHT_GRID=0` keeps it off for A/B.
use super::monkey_room_index::MONKEY_TABLE_WORDS;

/// Cells per side.
pub(super) const GRID_N: usize = 28;
/// Cell edge in yards. 28 × 24 = 672 yd span: the packer only keeps lights within 300 yd.
pub(super) const GRID_CELL: f32 = 24.0;
/// Header: [enabled, origin_x bits, origin_z bits, cell bits].
pub(super) const GRID_START: usize = MONKEY_TABLE_WORDS;
pub(super) const GRID_CELLS: usize = GRID_START + 4;
pub(super) const GRID_LIST: usize = GRID_CELLS + GRID_N * GRID_N;
/// List capacity in 8-bit entries (four per word).
pub(super) const GRID_ENTRIES: usize = 24576;
pub(super) const GRID_TABLE_WORDS: usize = GRID_LIST + GRID_ENTRIES / 4;

pub(super) fn grid_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::perf_switch::enabled("WOW_PERF_LIGHT_GRID"))
}

/// Rebuild the grid region of `table` from the packed point rows (`points[2i]` = pos + range,
/// `points[2i+1].w` = lane). Returns the number of list entries written (0 when off).
pub(super) fn monkey_build_grid(
    table: &mut [u32],
    points: &[[f32; 4]],
    count: usize,
    cam_x: f32,
    cam_z: f32,
) -> usize {
    table[GRID_START..GRID_TABLE_WORDS].fill(0);
    // Diagnostic: `WOW_PERF_PICK_VERTEX=1` writes header 2 = no grid AND the Enhanced exterior-WMO
    // fragment keeps its vertex selection (measures what the per-fragment pick costs).
    static PICK_VERTEX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *PICK_VERTEX.get_or_init(|| std::env::var("WOW_PERF_PICK_VERTEX").as_deref() == Ok("1")) {
        table[GRID_START] = 2;
        return 0;
    }
    // Diagnostic: `WOW_PERF_POINTS_OFF=1` writes header 3 = exterior-WMO fragments take no point
    // term at all (measures the evaluation half).
    static POINTS_OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *POINTS_OFF.get_or_init(|| std::env::var("WOW_PERF_POINTS_OFF").as_deref() == Ok("1")) {
        table[GRID_START] = 3;
        return 0;
    }
    if !grid_enabled() || count == 0 || !cam_x.is_finite() || !cam_z.is_finite() {
        return 0;
    }
    let half = (GRID_N / 2) as f32 * GRID_CELL;
    let ox = (cam_x / GRID_CELL).floor() * GRID_CELL - half;
    let oz = (cam_z / GRID_CELL).floor() * GRID_CELL - half;
    let n = GRID_N as i32;
    // Cell span per light, or None when the light cannot be listed exactly (non-finite / huge).
    let span = |i: usize| -> Option<(i32, i32, i32, i32)> {
        let p = points[2 * i];
        if points[2 * i + 1][3] > 0.5 {
            return Some((1, 0, 1, 0)); // interior: empty span, never listed
        }
        let r = p[3];
        if !(r.is_finite() && p[0].is_finite() && p[2].is_finite()) || r < 0.0 || r > 400.0 {
            return None;
        }
        // Cells whose rectangle comes within `r` of the light horizontally (+ a hair of slack:
        // over-listing is harmless, under-listing is not).
        let r = r + 0.01;
        let x0 = (((p[0] - r - ox) / GRID_CELL).floor() as i32).max(0);
        let x1 = (((p[0] + r - ox) / GRID_CELL).floor() as i32).min(n - 1);
        let z0 = (((p[2] - r - oz) / GRID_CELL).floor() as i32).max(0);
        let z1 = (((p[2] + r - oz) / GRID_CELL).floor() as i32).min(n - 1);
        Some((x0, x1, z0, z1))
    };
    let rect_d2 = |i: usize, cx: i32, cz: i32| -> f32 {
        let p = points[2 * i];
        let lx = ox + cx as f32 * GRID_CELL;
        let lz = oz + cz as f32 * GRID_CELL;
        let dx = (lx - p[0]).max(p[0] - (lx + GRID_CELL)).max(0.0);
        let dz = (lz - p[2]).max(p[2] - (lz + GRID_CELL)).max(0.0);
        dx * dx + dz * dz
    };
    let mut counts = vec![0u32; GRID_N * GRID_N];
    let mut total = 0usize;
    for i in 0..count {
        let Some((x0, x1, z0, z1)) = span(i) else {
            return 0;
        };
        let r = points[2 * i][3] + 0.01;
        for cz in z0..=z1 {
            for cx in x0..=x1 {
                if rect_d2(i, cx, cz) <= r * r {
                    counts[cz as usize * GRID_N + cx as usize] += 1;
                    total += 1;
                }
            }
        }
    }
    // `WOW_LIGHT_GRID_DUMP=1`: lights, list entries and the longest cell list, every ~2 s.
    static DUMP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *DUMP.get_or_init(|| std::env::var_os("WOW_LIGHT_GRID_DUMP").is_some()) {
        static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
        let mut last = LAST.lock().unwrap();
        if last.map_or(true, |t| t.elapsed().as_secs_f32() > 2.0) {
            *last = Some(std::time::Instant::now());
            let max = counts.iter().copied().max().unwrap_or(0);
            let nz = counts.iter().filter(|&&c| c > 0).count();
            let maxr = (0..count).map(|i| points[2 * i][3]).fold(0.0f32, f32::max);
            bevy::log::info!("LIGHT_GRID lights={count} entries={total} max_cell={max} cells_nonempty={nz} max_range={maxr:.1} overflow={}", total > GRID_ENTRIES);
        }
    }
    if total > GRID_ENTRIES {
        return 0;
    }
    // Prefix offsets, then fill in ascending light index.
    let mut cursor = vec![0u32; GRID_N * GRID_N];
    let mut off = 0u32;
    for c in 0..GRID_N * GRID_N {
        table[GRID_CELLS + c] = off | (counts[c] << 16);
        cursor[c] = off;
        off += counts[c];
    }
    for i in 0..count {
        let (x0, x1, z0, z1) = span(i).unwrap();
        let r = points[2 * i][3] + 0.01;
        for cz in z0..=z1 {
            for cx in x0..=x1 {
                if rect_d2(i, cx, cz) <= r * r {
                    let c = cz as usize * GRID_N + cx as usize;
                    let e = cursor[c] as usize;
                    cursor[c] += 1;
                    table[GRID_LIST + e / 4] |= (i as u32 & 255) << (8 * (e % 4));
                }
            }
        }
    }
    table[GRID_START] = 1;
    table[GRID_START + 1] = ox.to_bits();
    table[GRID_START + 2] = oz.to_bits();
    table[GRID_START + 3] = GRID_CELL.to_bits();
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every light the full walk could accept for an anchor is in that anchor's cell list.
    #[test]
    fn grid_lists_are_a_superset_in_index_order() {
        let mut pts = vec![[0.0f32; 4]; 512];
        let n = 200;
        let mut s = 12345u32;
        let mut rnd = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1u32 << 24) as f32
        };
        for i in 0..n {
            pts[2 * i] = [rnd() * 500.0 - 250.0, rnd() * 40.0, rnd() * 500.0 - 250.0, 5.0 + rnd() * 45.0];
            pts[2 * i + 1] = [1.0, 1.0, 1.0, if i % 7 == 0 { 1.0 } else { 0.0 }];
        }
        let mut table = vec![0u32; GRID_TABLE_WORDS];
        assert!(monkey_build_grid(&mut table, &pts, n, 3.0, -7.0) > 0);
        let ox = f32::from_bits(table[GRID_START + 1]);
        let oz = f32::from_bits(table[GRID_START + 2]);
        for _ in 0..2000 {
            let a = [rnd() * 600.0 - 300.0, rnd() * 40.0, rnd() * 600.0 - 300.0];
            let cx = ((a[0] - ox) / GRID_CELL).floor() as i32;
            let cz = ((a[2] - oz) / GRID_CELL).floor() as i32;
            if cx < 0 || cz < 0 || cx >= GRID_N as i32 || cz >= GRID_N as i32 {
                continue;
            }
            let rec = table[GRID_CELLS + cz as usize * GRID_N + cx as usize];
            let (o, c) = ((rec & 0xffff) as usize, (rec >> 16) as usize);
            let list: Vec<usize> = (o..o + c)
                .map(|e| ((table[GRID_LIST + e / 4] >> (8 * (e % 4))) & 255) as usize)
                .collect();
            assert!(list.windows(2).all(|w| w[0] < w[1]));
            for i in 0..n {
                let p = pts[2 * i];
                let d2 = (p[0] - a[0]).powi(2) + (p[1] - a[1]).powi(2) + (p[2] - a[2]).powi(2);
                if pts[2 * i + 1][3] < 0.5 && d2 <= p[3] * p[3] {
                    assert!(list.contains(&i), "light {i} missing");
                }
            }
        }
    }
}
