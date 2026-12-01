//! MONKEY (forever flow): dump every ADT tile's MCLQ wet cells to a flat per-tile grid, to line
//! third-party flow maps up against the 1.12 water (`tools` side, Python). One file per tile with
//! liquid, `<out>/<map>_<tx>_<ty>.bin`: 128×128 cells (row 0 = north, col 0 = west, 8 cells per
//! chunk), per cell `u8 nibble` (0xff dry; the majority layer's) then `f32 surface height` (cell
//! mean, NaN when dry), cells row-major. Output is Blizzard data: never commit it.
//! `cargo run -p benilla-formats --example liquid_tile_dump -- <out_dir> [map ...]`

use std::io::Write;

const GRID: usize = 9;
const CELLS: usize = 8;
const SIDE: usize = 16 * CELLS;
const DRY_NIBBLE: u8 = 0x0f;
const HEIGHT_SENTINEL: f32 = 1.0e9;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let out = std::path::PathBuf::from(args.next().expect("usage: <out_dir> [map ...]"));
    let mut maps: Vec<String> = args.collect();
    if maps.is_empty() {
        maps = vec!["Azeroth".into(), "Kalimdor".into()];
    }
    std::fs::create_dir_all(&out)?;
    let data = benilla_formats::wow_data().expect("no WoW install found (set $WOW_DATA)");
    let mut chain = benilla_formats::open_chain(&data)?;
    for map in &maps {
        let tiles = benilla_formats::MapTiles::load(&mut chain, map)?;
        let coords = tiles.existing_in_radius(0.0, 0.0, 32);
        let mut written = 0;
        for (tx, ty) in coords {
            let path = format!("World\\Maps\\{map}\\{map}_{tx}_{ty}.adt");
            let Ok(bytes) = chain.read_file(&path) else {
                continue;
            };
            let mut cur = std::io::Cursor::new(bytes.as_slice());
            let Ok(benilla_adt::ParsedAdt::Root(root)) = benilla_adt::parse_adt(&mut cur) else {
                continue;
            };
            let mut nib = vec![0xffu8; SIDE * SIDE];
            let mut hgt = vec![f32::NAN; SIDE * SIDE];
            let mut any = false;
            let nw = [
                (32.0 - ty as f32) * benilla_formats::TILE_SIZE,
                (32.0 - tx as f32) * benilla_formats::TILE_SIZE,
            ];
            for mcnk in &root.mcnk_chunks {
                // The chunk's own north-west corner places it (row south from -x, col east from -y).
                let [wx, wy, _] = mcnk.header.position;
                let crow = ((nw[0] - wx) / benilla_formats::CHUNK_SIZE).round() as usize;
                let ccol = ((nw[1] - wy) / benilla_formats::CHUNK_SIZE).round() as usize;
                if crow >= 16 || ccol >= 16 {
                    continue;
                }
                for block in &mcnk.liquids {
                    if block.vertices.len() < GRID * GRID {
                        continue;
                    }
                    for r in 0..CELLS {
                        for c in 0..CELLS {
                            let n = block.tile_flags[r * CELLS + c] & 0x0f;
                            if n == DRY_NIBBLE {
                                continue;
                            }
                            let hs = [
                                block.vertices[r * GRID + c].height,
                                block.vertices[r * GRID + c + 1].height,
                                block.vertices[(r + 1) * GRID + c].height,
                                block.vertices[(r + 1) * GRID + c + 1].height,
                            ];
                            let ok: Vec<f32> = hs
                                .into_iter()
                                .filter(|h| h.is_finite() && h.abs() < HEIGHT_SENTINEL)
                                .collect();
                            let i = (crow * CELLS + r) * SIDE + ccol * CELLS + c;
                            nib[i] = n;
                            hgt[i] = if ok.is_empty() {
                                f32::NAN
                            } else {
                                ok.iter().sum::<f32>() / ok.len() as f32
                            };
                            any = true;
                        }
                    }
                }
            }
            if !any {
                continue;
            }
            let mut f = std::fs::File::create(out.join(format!(
                "{}_{tx}_{ty}.bin",
                map.to_lowercase()
            )))?;
            f.write_all(&nib)?;
            for h in &hgt {
                f.write_all(&h.to_le_bytes())?;
            }
            written += 1;
        }
        eprintln!("{map}: {written} tiles with liquid");
    }
    Ok(())
}
