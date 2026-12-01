//! MONKEY (water W4-B): WoW Forever's per-tile depth / shoreline-distance field, built at runtime
//! from the terrain and the liquid heights.
//!
//! Forever's water vertex shader (7552022) samples a per-tile `Texture2DArray` (`t3`, the slice from
//! the tile record) at mip 0: `.r` = the distance to the shore, which drives the rim foam
//! (`sb[80].x * smoothstep(1 - shoreDist / sb[88])^4`), and `.g` = the water depth, which drives the
//! tanh depth weight of every FFT layer (`STATIC-RESOURCE-MAP.md` §2 item 3, §4). Its data ships no
//! such files (only `world/liquidflow/*`), so its client builds them from the terrain; so does this.
//!
//! **Resolution.** 256 texels per ADT tile side, 2.083 yd: half a terrain cell, so every texel lands
//! exactly on a terrain fan vertex (corner or centre) or on the midpoint of a fan edge, and the
//! terrain under it is exact, not resampled. Forever's rim extents are 0.44 to 5 yd per liquid type,
//! so a coarser grid (the 4.17 yd liquid lattice) could not place the band. The map is stored
//! vertex-aligned, 257 x 257 (`benilla_assets::WATER_SHORE_SIDE`): the edge texels of two
//! neighbouring tiles are the same world points, computed from the same data, so bilinear
//! filtering is continuous across the seam.
//!
//! **What a texel holds.** `.g` = water depth = liquid surface - terrain (yd, >= 0; a terrain hole
//! under liquid, a cave mouth, reads as deep, [`DEEP_YD`]). `.r` = the SIGNED distance (yd) to the
//! shoreline, positive over water, negative on land, capped at +-[`SHORE_CAP_YD`]. The shoreline is
//! where the terrain rises through the liquid surface, or where the liquid's wet cells end. Signed,
//! the bilinear zero crossing is the real shoreline to a fraction of a texel.
//!
//! **Distance transform.** Every texel next to a class change is a seed and carries the exact
//! point where the shoreline crosses toward its neighbour (the linear zero of `surface - terrain`
//! along the nearest of its 8 neighbour directions; half a texel at a wet-cell edge).
//! Felzenszwalb & Huttenlocher's exact Euclidean distance transform, run as a feature transform
//! (two separable 1D lower-envelope passes that also keep the nearest site), finds each texel's
//! nearest seed; the distance is then measured to that seed's crossing point (and its seeded
//! neighbours'), so a straight shore comes out exact to the sub-texel. The bake grid carries an
//! apron of
//! [`APRON`] texels (more than the cap) sampled from the 8 neighbouring tiles, so the distance sees
//! land across a seam; a neighbour that is not loaded is unknown (no seeds), and when one streams
//! in or out every wet tile around it is baked again.
//!
//! **Plumbing.** The terrain streamer seats a [`ShoreTileSource`] (a compact copy of the tile's
//! terrain heights and wet liquid cells) on every tile root; [`maintain`], called from
//! `scene_depth::update_water_depth` (no new main-world system: WATER.md, "Classic trap"), tracks
//! them, bakes wet tiles on the async pool (inline on a deterministic capture), hands each a layer of
//! `benilla_assets::WaterShoreImage` and writes the 64 x 64 tile table (layer 0). The render world
//! writes changed layers in place ([`upload_water_shore`]), so bind groups never change. Classic
//! bakes nothing. `enhanced_water.wgsl` reads it in `water_field` (ADT water on the forever path).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use bevy::prelude::*;
use bevy::render::extract_resource::ExtractResource;
use bevy::tasks::futures_lite::future;
use bevy::tasks::{block_on, AsyncComputeTaskPool, Task};

use benilla_assets::{WATER_SHORE_RES, WATER_SHORE_SIDE, WATER_SHORE_TILES};
use benilla_formats::{ChunkMesh, TILE_SIZE};

/// Texels per tile side, and the stored (vertex-aligned) side.
const RES: i64 = WATER_SHORE_RES as i64;
const SIDE: usize = WATER_SHORE_SIDE as usize;
/// Terrain / liquid cells per tile side (8 per chunk, 16 chunks).
const CELLS: usize = 128;
const _: () = assert!(RES as usize == 2 * CELLS);
/// WoW world X/Y of the map's north-west corner, from which tiles and cells count.
const ZERO_POINT: f32 = 32.0 * TILE_SIZE;
const CELL_YD: f32 = TILE_SIZE / CELLS as f32;
/// Yards per texel (2.083).
pub const TEXEL_YD: f32 = TILE_SIZE / WATER_SHORE_RES as f32;
/// The shore distance saturates here (Forever's largest rim extent is 5 yd).
pub const SHORE_CAP_YD: f32 = 32.0;
/// Water over a terrain hole (a cave mouth, a WMO floor we do not sample): deep.
pub const DEEP_YD: f32 = 1000.0;
/// Texels of neighbour data around the tile: more than the cap, so a seam never hides a shore.
pub const APRON: usize = (SHORE_CAP_YD / TEXEL_YD) as usize + 2;
const GRID: usize = SIDE + 2 * APRON;
/// The table layer's side (tiles per map side).
const MAP_TILES: usize = 64;

/// One tile's terrain and liquid, copied at spawn for the bake (a dry tile keeps only its terrain).
pub struct ShoreTile {
    /// ADT tile `(x col, y row)`.
    pub tile: IVec2,
    /// Terrain heights (WoW Z): the outer vertex grid `(CELLS+1)^2` and the cell centres `CELLS^2`,
    /// row-major, rows southward; NaN where no chunk supplied one.
    outer: Vec<f32>,
    inner: Vec<f32>,
    /// Per cell: a terrain hole.
    holes: Vec<bool>,
    /// Per cell, the highest wet water layer's corner heights `[nw, ne, sw, se]` (NaN = dry).
    /// Empty on a tile with no water at all.
    liquid: Vec<[f32; 4]>,
}

impl ShoreTile {
    /// The tile's snapshot from its streamed chunks: water layers only (magma and slime draw no foam).
    pub fn from_chunks(tx: i32, ty: i32, chunks: &[ChunkMesh]) -> Self {
        let tile = IVec2::new(tx, ty);
        let mut out = Self::empty(tile);
        // A vertex's cell coordinate in this tile, from its WoW position.
        let local = |p: [f32; 3]| -> (i64, i64) {
            (
                ((ZERO_POINT - p[1]) / CELL_YD).round() as i64 - i64::from(tx) * CELLS as i64,
                ((ZERO_POINT - p[0]) / CELL_YD).round() as i64 - i64::from(ty) * CELLS as i64,
            )
        };
        for chunk in chunks {
            if chunk.positions.len() != 145 {
                continue;
            }
            let (c0, r0) = local(chunk.positions[0]);
            for r in 0..9i64 {
                for c in 0..9i64 {
                    let (rr, cc) = (r0 + r, c0 + c);
                    if (0..=CELLS as i64).contains(&rr) && (0..=CELLS as i64).contains(&cc) {
                        out.outer[rr as usize * (CELLS + 1) + cc as usize] =
                            chunk.positions[(r * 17 + c) as usize][2];
                    }
                }
            }
            for r in 0..8i64 {
                for c in 0..8i64 {
                    let (rr, cc) = (r0 + r, c0 + c);
                    if (0..CELLS as i64).contains(&rr) && (0..CELLS as i64).contains(&cc) {
                        let i = rr as usize * CELLS + cc as usize;
                        out.inner[i] = chunk.positions[(r * 17 + 9 + c) as usize][2];
                        out.holes[i] = chunk.holes & (1u16 << ((r >> 1) * 4 + (c >> 1))) != 0;
                    }
                }
            }
        }
        for lq in chunks.iter().flat_map(|c| c.liquids.iter()) {
            if lq.kind.is_fullbright() || lq.indices.is_empty() {
                continue;
            }
            let cols = lq.grid[0] as usize;
            let rows = lq.grid[1] as usize;
            if cols < 2 || rows < 2 || lq.positions.len() < cols * rows {
                continue;
            }
            for (k, wet) in lq.wet.iter().enumerate() {
                if !*wet {
                    continue;
                }
                let (cr, cc) = (k / (cols - 1), k % (cols - 1));
                let a = cr * cols + cc;
                let verts = [a, a + 1, a + cols, a + cols + 1];
                let pos = verts.map(|v| lq.positions[v]);
                if pos.iter().any(|p| p[2].abs() > 1.0e9) {
                    continue;
                }
                let cells = pos.map(local);
                let cmin = cells.iter().map(|c| c.0).min().unwrap_or(0);
                let rmin = cells.iter().map(|c| c.1).min().unwrap_or(0);
                if !(0..CELLS as i64).contains(&cmin) || !(0..CELLS as i64).contains(&rmin) {
                    continue;
                }
                let mut corners = [f32::NAN; 4];
                for (p, (c, r)) in pos.iter().zip(cells) {
                    let (dc, dr) = (c - cmin, r - rmin);
                    if (0..=1).contains(&dc) && (0..=1).contains(&dr) {
                        corners[(dc + 2 * dr) as usize] = p[2];
                    }
                }
                if corners.iter().any(|h| h.is_nan()) {
                    continue;
                }
                if out.liquid.is_empty() {
                    out.liquid = vec![[f32::NAN; 4]; CELLS * CELLS];
                }
                let slot = &mut out.liquid[rmin as usize * CELLS + cmin as usize];
                let mean = |c: &[f32; 4]| c.iter().sum::<f32>();
                if slot[0].is_nan() || mean(&corners) > mean(slot) {
                    *slot = corners;
                }
            }
        }
        out
    }

    fn empty(tile: IVec2) -> Self {
        Self {
            tile,
            outer: vec![f32::NAN; (CELLS + 1) * (CELLS + 1)],
            inner: vec![f32::NAN; CELLS * CELLS],
            holes: vec![false; CELLS * CELLS],
            liquid: Vec::new(),
        }
    }

    /// Whether the tile has any water to bake a map for.
    pub fn is_wet(&self) -> bool {
        !self.liquid.is_empty()
    }

    /// The liquid surface at cell `(c, r)` and fraction `(fx, fy)` inside it, if that cell is wet.
    fn surface(&self, c: usize, r: usize, fx: f32, fy: f32) -> Option<f32> {
        let s = self.liquid.get(r * CELLS + c)?;
        if s[0].is_nan() {
            return None;
        }
        Some(
            s[0] * (1.0 - fx) * (1.0 - fy)
                + s[1] * fx * (1.0 - fy)
                + s[2] * (1.0 - fx) * fy
                + s[3] * fx * fy,
        )
    }

    /// The terrain at tile-local texel `(lx, ly)` (0..=RES): exact, since a texel is a fan vertex
    /// or a fan-edge midpoint. `None` in a hole or where no chunk supplied heights.
    fn terrain(&self, lx: i64, ly: i64) -> Option<f32> {
        let w = CELLS + 1;
        let (hx, hy) = ((lx >> 1) as usize, (ly >> 1) as usize);
        // The cells touching the point: all holes means no ground.
        let xs: &[i64] = if lx & 1 == 1 { &[lx >> 1] } else { &[(lx >> 1) - 1, lx >> 1] };
        let ys: &[i64] = if ly & 1 == 1 { &[ly >> 1] } else { &[(ly >> 1) - 1, ly >> 1] };
        let mut solid = false;
        for &cy in ys {
            for &cx in xs {
                if (0..CELLS as i64).contains(&cx) && (0..CELLS as i64).contains(&cy) {
                    solid |= !self.holes[cy as usize * CELLS + cx as usize];
                }
            }
        }
        if !solid {
            return None;
        }
        let h = match (lx & 1, ly & 1) {
            (0, 0) => self.outer[hy * w + hx],
            (1, 1) => self.inner[hy * CELLS + hx],
            (1, 0) => 0.5 * (self.outer[hy * w + hx] + self.outer[hy * w + hx + 1]),
            _ => 0.5 * (self.outer[hy * w + hx] + self.outer[(hy + 1) * w + hx]),
        };
        (!h.is_nan()).then_some(h)
    }
}

/// The streamed tiles a bake may read: the tile and its 8 neighbours.
pub type ShoreWorld = HashMap<IVec2, Arc<ShoreTile>>;

/// What one texel of the bake grid is.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Probe {
    /// No loaded tile covers it.
    Unknown,
    /// No water: land.
    Dry,
    /// Water above or below the ground here: `h` = surface - terrain (> 0 = water).
    Wet { h: f32 },
}

impl Probe {
    fn water(self) -> bool {
        matches!(self, Probe::Wet { h } if h > 0.0)
    }
}

/// The candidate tiles sharing global texel coordinate `g` along one axis (two on a seam line).
fn axis_tiles(g: i64) -> ([i64; 2], usize) {
    let t = g.div_euclid(RES);
    if g.rem_euclid(RES) == 0 {
        ([t, t - 1], 2)
    } else {
        ([t, t], 1)
    }
}

/// The global cells touching global texel `g` along one axis, with the texel's fraction in each.
fn axis_cells(g: i64) -> ([(i64, f32); 2], usize) {
    if g & 1 == 1 {
        ([((g - 1) >> 1, 0.5), (0, 0.0)], 1)
    } else {
        ([((g >> 1) - 1, 1.0), (g >> 1, 0.0)], 2)
    }
}

/// Global texel `(gx, gy)` (texels east and south of the map's corner), preferring `own`'s data on
/// its closed edge, so a tile's own edge texels come from its own terrain.
fn probe(world: &ShoreWorld, own: &ShoreTile, gx: i64, gy: i64) -> Probe {
    let get = |t: IVec2| -> Option<&ShoreTile> {
        if t == own.tile {
            Some(own)
        } else {
            world.get(&t).map(|a| a.as_ref())
        }
    };
    // The liquid surface: the highest wet cell touching the point.
    let mut surface: Option<f32> = None;
    let (cxs, ncx) = axis_cells(gx);
    let (cys, ncy) = axis_cells(gy);
    for &(cy, fy) in &cys[..ncy] {
        for &(cx, fx) in &cxs[..ncx] {
            let t = IVec2::new(
                cx.div_euclid(CELLS as i64) as i32,
                cy.div_euclid(CELLS as i64) as i32,
            );
            let Some(tile) = get(t) else { continue };
            let s = tile.surface(
                cx.rem_euclid(CELLS as i64) as usize,
                cy.rem_euclid(CELLS as i64) as usize,
                fx,
                fy,
            );
            if let Some(s) = s {
                surface = Some(surface.map_or(s, |m: f32| m.max(s)));
            }
        }
    }
    // The terrain: own tile first, then any loaded tile sharing the point.
    let (txs, ntx) = axis_tiles(gx);
    let (tys, nty) = axis_tiles(gy);
    let mut candidates: Vec<IVec2> = Vec::with_capacity(4);
    for &ty in &tys[..nty] {
        for &tx in &txs[..ntx] {
            candidates.push(IVec2::new(tx as i32, ty as i32));
        }
    }
    if let Some(i) = candidates.iter().position(|t| *t == own.tile) {
        candidates.swap(0, i);
    }
    let mut known = false;
    let mut terrain = None;
    for t in candidates {
        let Some(tile) = get(t) else { continue };
        known = true;
        let lx = gx - i64::from(t.x) * RES;
        let ly = gy - i64::from(t.y) * RES;
        if let Some(h) = tile.terrain(lx, ly) {
            terrain = Some(h);
            break;
        }
    }
    if !known {
        return Probe::Unknown;
    }
    match (surface, terrain) {
        (None, _) => Probe::Dry,
        (Some(_), None) => Probe::Wet { h: DEEP_YD },
        (Some(s), Some(t)) => Probe::Wet { h: s - t },
    }
}

/// One exact 1D squared distance transform of a sampled function (Felzenszwalb & Huttenlocher):
/// `out[q] = min_p (q - p)^2 + f[p]` over the finite `f[p]`, and `arg[q]` that `p`; all infinite
/// gives infinity and `usize::MAX`.
fn edt_1d(
    f: &[f64],
    out: &mut [f64],
    arg: &mut [usize],
    v: &mut Vec<usize>,
    z: &mut Vec<f64>,
) {
    v.clear();
    z.clear();
    for (q, &fq) in f.iter().enumerate() {
        if !fq.is_finite() {
            continue;
        }
        let gq = fq + (q * q) as f64;
        loop {
            let Some(&p) = v.last() else {
                v.push(q);
                z.push(f64::NEG_INFINITY);
                break;
            };
            let s = (gq - (f[p] + (p * p) as f64)) / (2.0 * (q - p) as f64);
            if s <= *z.last().expect("paired with v") {
                v.pop();
                z.pop();
                continue;
            }
            v.push(q);
            z.push(s);
            break;
        }
    }
    if v.is_empty() {
        out.fill(f64::INFINITY);
        arg.fill(usize::MAX);
        return;
    }
    let mut k = 0;
    for q in 0..out.len() {
        while k + 1 < v.len() && z[k + 1] < q as f64 {
            k += 1;
        }
        let d = q as f64 - v[k] as f64;
        out[q] = d * d + f[v[k]];
        arg[q] = v[k];
    }
}

/// The 2D squared EDT of `f` (row-major, `w` x `h`) in place, rows then columns; returns each
/// texel's nearest site (`y * w + x`, `usize::MAX` with no site at all).
fn edt_2d(f: &mut [f64], w: usize, h: usize) -> Vec<usize> {
    let (mut v, mut z) = (Vec::new(), Vec::new());
    let n = w.max(h);
    let (mut line, mut out, mut arg) = (vec![0.0; n], vec![0.0; n], vec![0usize; n]);
    // Pass 1: per row, the nearest site's column.
    let mut col = vec![usize::MAX; w * h];
    for y in 0..h {
        let row = &mut f[y * w..(y + 1) * w];
        edt_1d(row, &mut out[..w], &mut arg[..w], &mut v, &mut z);
        row.copy_from_slice(&out[..w]);
        col[y * w..(y + 1) * w].copy_from_slice(&arg[..w]);
    }
    // Pass 2: per column, the nearest row; the site is that row's nearest column.
    let mut site = vec![usize::MAX; w * h];
    for x in 0..w {
        for y in 0..h {
            line[y] = f[y * w + x];
        }
        edt_1d(&line[..h], &mut out[..h], &mut arg[..h], &mut v, &mut z);
        for y in 0..h {
            f[y * w + x] = out[y];
            let r = arg[y];
            if r != usize::MAX {
                site[y * w + x] = r * w + col[r * w + x];
            }
        }
    }
    site
}

/// The 8 neighbour directions.
const DIRS: [(i64, i64); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

/// Bake one tile's map: `SIDE x SIDE` texels of `(signed shore distance yd, water depth yd)`,
/// row-major, rows southward, from the tile and whatever neighbours `world` holds.
pub fn bake(world: &ShoreWorld, own: &ShoreTile) -> Vec<[f32; 2]> {
    let gx0 = i64::from(own.tile.x) * RES - APRON as i64;
    let gy0 = i64::from(own.tile.y) * RES - APRON as i64;
    let mut probes = vec![Probe::Unknown; GRID * GRID];
    for y in 0..GRID {
        for x in 0..GRID {
            probes[y * GRID + x] = probe(world, own, gx0 + x as i64, gy0 + y as i64);
        }
    }
    // Seeds: each texel beside a class change, with its crossing point (texels, relative).
    let inside = |x: i64, y: i64| (0..GRID as i64).contains(&x) && (0..GRID as i64).contains(&y);
    let mut seed = vec![false; GRID * GRID];
    let mut cross = vec![[0.0f64; 2]; GRID * GRID];
    for y in 0..GRID as i64 {
        for x in 0..GRID as i64 {
            let p = probes[(y as usize) * GRID + x as usize];
            if p == Probe::Unknown {
                continue;
            }
            let mut best: Option<(f64, [f64; 2])> = None;
            for (dx, dy) in DIRS {
                let (qx, qy) = (x + dx, y + dy);
                if !inside(qx, qy) {
                    continue;
                }
                let q = probes[qy as usize * GRID + qx as usize];
                if q == Probe::Unknown || q.water() == p.water() {
                    continue;
                }
                let t = match (p, q) {
                    (Probe::Wet { h: hp }, Probe::Wet { h: hq }) => {
                        (f64::from(hp) / f64::from(hp - hq)).clamp(0.0, 1.0)
                    }
                    _ => 0.5,
                };
                let off = [t * dx as f64, t * dy as f64];
                let len = off[0].hypot(off[1]);
                if best.is_none_or(|(b, _)| len < b) {
                    best = Some((len, off));
                }
            }
            if let Some((_, off)) = best {
                let i = y as usize * GRID + x as usize;
                seed[i] = true;
                cross[i] = off;
            }
        }
    }
    let mut f: Vec<f64> = seed
        .iter()
        .map(|s| if *s { 0.0 } else { f64::INFINITY })
        .collect();
    let site = edt_2d(&mut f, GRID, GRID);
    // The distance (texels) from `(x, y)` to the crossing points of seed `s` and its seeded
    // neighbours: the nearest seed's own point, refined where the shore curves.
    let to_shore = |x: usize, y: usize, s: usize| -> f64 {
        let (sx, sy) = ((s % GRID) as i64, (s / GRID) as i64);
        let mut d = f64::INFINITY;
        for (dx, dy) in [(0, 0)].into_iter().chain(DIRS) {
            let (qx, qy) = (sx + dx, sy + dy);
            if !inside(qx, qy) {
                continue;
            }
            let q = qy as usize * GRID + qx as usize;
            if !seed[q] {
                continue;
            }
            let c = cross[q];
            d = d.min((qx as f64 + c[0] - x as f64).hypot(qy as f64 + c[1] - y as f64));
        }
        d
    };
    let mut out = vec![[0.0f32; 2]; SIDE * SIDE];
    for j in 0..SIDE {
        for i in 0..SIDE {
            let (x, y) = (i + APRON, j + APRON);
            let g = y * GRID + x;
            let d = match site[g] {
                usize::MAX => SHORE_CAP_YD,
                s => ((to_shore(x, y, s) as f32) * TEXEL_YD).min(SHORE_CAP_YD),
            };
            let (shore, depth) = match probes[g] {
                Probe::Wet { h } if h > 0.0 => (d, h.min(DEEP_YD)),
                _ => (-d, 0.0),
            };
            out[j * SIDE + i] = [shore, depth];
        }
    }
    out
}

/// The map as the GPU layer's bytes (`Rg16Float`).
fn to_bytes(map: &[[f32; 2]]) -> Vec<u8> {
    let mut b = Vec::with_capacity(map.len() * 4);
    for t in map {
        b.extend_from_slice(&half::f16::from_f32(t[0]).to_le_bytes());
        b.extend_from_slice(&half::f16::from_f32(t[1]).to_le_bytes());
    }
    b
}

/// Seated by the terrain streamer on each tile root: the tile's snapshot for the bake.
#[derive(Component, Clone)]
pub struct ShoreTileSource(pub Arc<ShoreTile>);

impl ShoreTileSource {
    pub fn for_tile(tx: i32, ty: i32, chunks: &[ChunkMesh]) -> Self {
        Self(Arc::new(ShoreTile::from_chunks(tx, ty, chunks)))
    }
}

/// What the render world writes into `benilla_assets::WaterShoreImage`: every live layer (0 = the
/// table) with its version; the render world writes the ones it has not written yet.
#[derive(Resource, Clone, ExtractResource)]
pub(crate) struct WaterShoreUpload {
    pub image: Handle<Image>,
    pub layers: Arc<Vec<(u32, u64, Arc<Vec<u8>>)>>,
}

type BakeTask = Task<(Vec<u8>, f32)>;

struct TileEntry {
    src: Arc<ShoreTile>,
    entity: Entity,
    layer: Option<u32>,
    dirty: bool,
    task: Option<BakeTask>,
}

/// The main-world side: the tracked tiles, their layers and the table.
#[derive(Resource)]
pub(crate) struct ShoreState {
    tiles: HashMap<IVec2, TileEntry>,
    free: Vec<u32>,
    /// Layer 0's 64 x 64 texels (`Rg16Float`): `.r` = the tile's layer, 0 = no map.
    table: Vec<u8>,
    published: HashMap<u32, (u64, Arc<Vec<u8>>)>,
    version: u64,
    bakes: u32,
    bake_ms: f32,
    warned_full: bool,
}

impl Default for ShoreState {
    fn default() -> Self {
        Self {
            tiles: HashMap::new(),
            free: (1..=WATER_SHORE_TILES).rev().collect(),
            table: vec![0; MAP_TILES * MAP_TILES * 4],
            published: HashMap::new(),
            version: 0,
            bakes: 0,
            bake_ms: 0.0,
            warned_full: false,
        }
    }
}

impl ShoreState {
    fn set_table(&mut self, tile: IVec2, layer: u32) {
        if !(0..MAP_TILES as i32).contains(&tile.x) || !(0..MAP_TILES as i32).contains(&tile.y) {
            return;
        }
        let i = (tile.y as usize * MAP_TILES + tile.x as usize) * 4;
        self.table[i..i + 2].copy_from_slice(&half::f16::from_f32(layer as f32).to_le_bytes());
        self.version += 1;
        self.published
            .insert(0, (self.version, Arc::new(self.table.clone())));
    }

    fn mark_around(&mut self, tile: IVec2) {
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(e) = self.tiles.get_mut(&(tile + IVec2::new(dx, dy))) {
                    if e.src.is_wet() {
                        e.dirty = true;
                    }
                }
            }
        }
    }

    fn world_around(&self, tile: IVec2) -> ShoreWorld {
        let mut w = ShoreWorld::new();
        for dy in -1..=1 {
            for dx in -1..=1 {
                let t = tile + IVec2::new(dx, dy);
                if let Some(e) = self.tiles.get(&t) {
                    w.insert(t, e.src.clone());
                }
            }
        }
        w
    }

    /// Lay a finished bake into the tile's layer (taking one if it has none).
    fn land(&mut self, tile: IVec2, bytes: Vec<u8>, ms: f32) {
        let Some(e) = self.tiles.get_mut(&tile) else { return };
        let layer = match e.layer {
            Some(l) => l,
            None => match self.free.pop() {
                Some(l) => {
                    e.layer = Some(l);
                    l
                }
                None => {
                    if !self.warned_full {
                        self.warned_full = true;
                        warn!(
                            "MONKEY water shore: all {WATER_SHORE_TILES} map layers in use; tile \
                             ({}, {}) keeps the stand-in shore",
                            tile.x, tile.y
                        );
                    }
                    return;
                }
            },
        };
        self.version += 1;
        self.published.insert(layer, (self.version, Arc::new(bytes)));
        self.set_table(tile, layer);
        self.bakes += 1;
        self.bake_ms += ms;
        debug!(
            "MONKEY water shore: tile ({}, {}) baked in {ms:.1} ms into layer {layer} ({} bakes, \
             {:.1} ms total)",
            tile.x, tile.y, self.bakes, self.bake_ms
        );
    }
}

fn run_bake(world: ShoreWorld, own: Arc<ShoreTile>) -> (Vec<u8>, f32) {
    let t0 = Instant::now();
    let bytes = to_bytes(&bake(&world, &own));
    (bytes, t0.elapsed().as_secs_f32() * 1000.0)
}

/// Track the seated tiles, bake the wet ones that changed, and publish the layers. Called once a
/// frame from `scene_depth::update_water_depth`; `quality` 0 (Classic) only tracks.
pub(crate) fn maintain(
    state: &mut ShoreState,
    upload: &mut WaterShoreUpload,
    sources: impl Iterator<Item = (Entity, Arc<ShoreTile>)>,
    quality: u8,
    deterministic: bool,
) {
    let seen: HashMap<IVec2, (Entity, Arc<ShoreTile>)> =
        sources.map(|(e, s)| (s.tile, (e, s))).collect();
    let before = state.version;
    // Gone (or replaced by a new root): free the layer, re-bake the wet neighbours.
    let gone: Vec<IVec2> = state
        .tiles
        .iter()
        .filter(|(t, e)| seen.get(t).is_none_or(|(ent, _)| *ent != e.entity))
        .map(|(t, _)| *t)
        .collect();
    for t in gone {
        if let Some(e) = state.tiles.remove(&t) {
            if let Some(l) = e.layer {
                state.free.push(l);
                state.published.remove(&l);
                state.set_table(t, 0);
            }
        }
        state.mark_around(t);
    }
    for (t, (entity, src)) in seen {
        if state.tiles.contains_key(&t) {
            continue;
        }
        state.tiles.insert(
            t,
            TileEntry {
                src,
                entity,
                layer: None,
                dirty: false,
                task: None,
            },
        );
        state.mark_around(t);
    }
    if quality > 0 {
        // Finished bakes.
        let done: Vec<(IVec2, (Vec<u8>, f32))> = state
            .tiles
            .iter_mut()
            .filter_map(|(t, e)| {
                let task = e.task.as_mut()?;
                let r = block_on(future::poll_once(task))?;
                e.task = None;
                Some((*t, r))
            })
            .collect();
        for (t, (bytes, ms)) in done {
            state.land(t, bytes, ms);
        }
        // New bakes for dirty tiles with none running.
        let ready: Vec<IVec2> = state
            .tiles
            .iter()
            .filter(|(_, e)| e.dirty && e.task.is_none())
            .map(|(t, _)| *t)
            .collect();
        for t in ready {
            let world = state.world_around(t);
            let Some(e) = state.tiles.get_mut(&t) else { continue };
            e.dirty = false;
            let own = e.src.clone();
            if deterministic {
                let (bytes, ms) = run_bake(world, own);
                state.land(t, bytes, ms);
            } else {
                e.task = Some(AsyncComputeTaskPool::get().spawn(async move { run_bake(world, own) }));
            }
        }
    }
    if state.version != before {
        let mut layers: Vec<(u32, u64, Arc<Vec<u8>>)> = state
            .published
            .iter()
            .map(|(l, (v, b))| (*l, *v, b.clone()))
            .collect();
        layers.sort_by_key(|l| l.0);
        upload.layers = Arc::new(layers);
    }
}

/// Render world: write every published layer whose version this texture has not seen yet.
pub(crate) fn upload_water_shore(
    queue: Res<bevy::render::renderer::RenderQueue>,
    images: Res<bevy::render::render_asset::RenderAssets<bevy::render::texture::GpuImage>>,
    upload: Option<Res<WaterShoreUpload>>,
    mut written: Local<(Option<bevy::render::render_resource::TextureId>, HashMap<u32, u64>)>,
) {
    use bevy::render::render_resource::{
        Extent3d, Origin3d, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect,
    };
    let Some(upload) = upload else { return };
    let Some(gpu) = images.get(&upload.image) else {
        return;
    };
    if gpu.texture.width() != WATER_SHORE_SIDE {
        return;
    }
    if written.0 != Some(gpu.texture.id()) {
        *written = (Some(gpu.texture.id()), HashMap::new());
    }
    for (layer, version, bytes) in upload.layers.iter() {
        if written.1.get(layer) == Some(version) {
            continue;
        }
        let side = if *layer == 0 { MAP_TILES as u32 } else { WATER_SHORE_SIDE };
        if bytes.len() != (side * side * 4) as usize {
            continue;
        }
        queue.write_texture(
            TexelCopyTextureInfo {
                texture: &gpu.texture,
                mip_level: 0,
                origin: Origin3d {
                    x: 0,
                    y: 0,
                    z: *layer,
                },
                aspect: TextureAspect::All,
            },
            bytes,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(side * 4),
                rows_per_image: Some(side),
            },
            Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            },
        );
        written.1.insert(*layer, *version);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_1d(f: &[f64]) -> Vec<f64> {
        (0..f.len())
            .map(|q| {
                f.iter()
                    .enumerate()
                    .filter(|(_, v)| v.is_finite())
                    .map(|(p, v)| (q as f64 - p as f64).powi(2) + v)
                    .fold(f64::INFINITY, f64::min)
            })
            .collect()
    }

    #[test]
    fn edt_1d_matches_brute_force() {
        let inf = f64::INFINITY;
        for f in [
            vec![inf, inf, 0.0, inf, inf, inf, inf, 0.0, inf, inf],
            vec![0.25, inf, inf, inf, 0.09, inf, inf, inf, inf, 2.0],
            vec![inf; 6],
            vec![3.0, 0.0, 5.0, 0.5, inf, 0.0],
        ] {
            let mut out = vec![0.0; f.len()];
            let mut arg = vec![0usize; f.len()];
            edt_1d(&f, &mut out, &mut arg, &mut Vec::new(), &mut Vec::new());
            let want = brute_1d(&f);
            for (q, (a, b)) in out.iter().zip(&want).enumerate() {
                assert!(
                    (a.is_infinite() && b.is_infinite()) || (a - b).abs() < 1e-9,
                    "{f:?}: {out:?} vs {want:?}"
                );
                if a.is_finite() {
                    let p = arg[q];
                    assert!(((q as f64 - p as f64).powi(2) + f[p] - a).abs() < 1e-9);
                } else {
                    assert_eq!(arg[q], usize::MAX);
                }
            }
        }
    }

    #[test]
    fn edt_2d_is_exact_euclidean() {
        // Known small grid: seeds at (1, 1) and (5, 4) in a 7 x 6 grid.
        let (w, h) = (7usize, 6usize);
        let seeds = [(1usize, 1usize), (5, 4)];
        let mut f = vec![f64::INFINITY; w * h];
        for (x, y) in seeds {
            f[y * w + x] = 0.0;
        }
        let site = edt_2d(&mut f, w, h);
        for y in 0..h {
            for x in 0..w {
                let d2 = |&(sx, sy): &(usize, usize)| {
                    (x as f64 - sx as f64).powi(2) + (y as f64 - sy as f64).powi(2)
                };
                let want = seeds.iter().map(d2).fold(f64::INFINITY, f64::min);
                assert_eq!(f[y * w + x], want, "at ({x}, {y})");
                // The feature transform names a nearest seed.
                let s = site[y * w + x];
                assert_eq!(d2(&(s % w, s / w)), want, "site at ({x}, {y})");
            }
        }
        // A sampled seed adds its own offset: one seed at (3, 2) with f = 0.25.
        let mut f = vec![f64::INFINITY; w * h];
        f[2 * w + 3] = 0.25;
        edt_2d(&mut f, w, h);
        assert_eq!(f[2 * w + 3], 0.25);
        assert_eq!(f[2 * w + 6], 9.25);
        assert_eq!(f[5 * w + 0], 18.25);
    }

    /// A synthetic tile: terrain `ground(east_yd, south_yd)` (yd from the tile's NW corner), water
    /// at `surface` over the cells `wet(col, row)`.
    fn tile(
        tx: i32,
        ty: i32,
        ground: impl Fn(f32, f32) -> f32,
        surface: f32,
        wet: impl Fn(usize, usize) -> bool,
    ) -> ShoreTile {
        let mut t = ShoreTile::empty(IVec2::new(tx, ty));
        for r in 0..=CELLS {
            for c in 0..=CELLS {
                t.outer[r * (CELLS + 1) + c] = ground(c as f32 * CELL_YD, r as f32 * CELL_YD);
            }
        }
        for r in 0..CELLS {
            for c in 0..CELLS {
                t.inner[r * CELLS + c] =
                    ground((c as f32 + 0.5) * CELL_YD, (r as f32 + 0.5) * CELL_YD);
            }
        }
        let mut liquid = vec![[f32::NAN; 4]; CELLS * CELLS];
        let mut any = false;
        for r in 0..CELLS {
            for c in 0..CELLS {
                if wet(c, r) {
                    liquid[r * CELLS + c] = [surface; 4];
                    any = true;
                }
            }
        }
        if any {
            t.liquid = liquid;
        }
        t
    }

    fn at(map: &[[f32; 2]], i: usize, j: usize) -> [f32; 2] {
        map[j * SIDE + i]
    }

    #[test]
    fn a_straight_beach_gives_the_distance_to_the_waterline() {
        // Ground rises eastward through the water at 200.3 yd (not on a texel): water west of it.
        let x0 = 200.3;
        let t = tile(10, 20, |e, _| (e - x0) * 0.2, 0.0, |_, _| true);
        let world = ShoreWorld::new();
        let map = bake(&world, &t);
        for i in [60usize, 80, 90, 95, 96, 97, 100, 110] {
            let east = i as f32 * TEXEL_YD;
            let want = (x0 - east).clamp(-SHORE_CAP_YD, SHORE_CAP_YD);
            let [shore, depth] = at(&map, i, 128);
            assert!((shore - want).abs() < 0.05, "texel {i}: shore {shore} want {want}");
            let want_depth = ((x0 - east) * 0.2).max(0.0);
            assert!((depth - want_depth).abs() < 1e-3, "texel {i}: depth {depth}");
        }
        // Far out the distance saturates.
        assert_eq!(at(&map, 0, 128)[0], SHORE_CAP_YD);
        assert_eq!(at(&map, 256, 128)[0], -SHORE_CAP_YD);
    }

    #[test]
    fn the_edge_of_the_wet_cells_is_a_shore() {
        // Flat ground 5 yd under the surface, water over the western 64 cells only.
        let t = tile(3, 3, |_, _| -5.0, 0.0, |c, _| c < 64);
        let map = bake(&ShoreWorld::new(), &t);
        // Texel 128 is the last wet edge (cell 63's east side); the line sits half a texel east.
        let [s, d] = at(&map, 128, 40);
        assert!((s - 0.5 * TEXEL_YD).abs() < 1e-3, "{s}");
        assert_eq!(d, 5.0);
        assert!((at(&map, 120, 40)[0] - 8.5 * TEXEL_YD).abs() < 1e-3);
        assert!(at(&map, 129, 40)[0] < 0.0);
        assert_eq!(at(&map, 129, 40)[1], 0.0);
    }

    #[test]
    fn open_water_has_no_shore() {
        let t = tile(7, 7, |_, _| -30.0, 0.0, |_, _| true);
        let map = bake(&ShoreWorld::new(), &t);
        assert!(map.iter().all(|t| t[0] == SHORE_CAP_YD && t[1] == 30.0));
    }

    #[test]
    fn the_shore_and_depth_carry_across_a_seam() {
        // A beach that runs across the seam between tiles (10, 20) and (11, 20): the ground rises
        // eastward through the water 6 yd into the eastern tile.
        let x_line = TILE_SIZE + 6.0; // yd east of the western tile's NW corner
        let west = Arc::new(tile(10, 20, |e, _| (e - x_line) * 0.1, 0.0, |_, _| true));
        let east = Arc::new(tile(
            11,
            20,
            |e, _| (e + TILE_SIZE - x_line) * 0.1,
            0.0,
            |_, _| true,
        ));
        let mut world = ShoreWorld::new();
        world.insert(west.tile, west.clone());
        world.insert(east.tile, east.clone());
        let mw = bake(&world, &west);
        let me = bake(&world, &east);
        for j in [0usize, 100, 256] {
            // The shared edge column is the same world texels: identical in both maps.
            assert_eq!(at(&mw, 256, j), at(&me, 0, j), "row {j}");
            // The western tile sees the eastern land: 6 yd at its edge, 6 + 2.08 one in.
            assert!((at(&mw, 256, j)[0] - 6.0).abs() < 0.05);
            assert!((at(&mw, 255, j)[0] - (6.0 + TEXEL_YD)).abs() < 0.05);
            // Depth, sampled across the seam, is continuous: 0.6 yd at the edge either side.
            assert!((at(&mw, 256, j)[1] - 0.6).abs() < 1e-3);
            assert!((at(&me, 1, j)[1] - (0.6 - 0.1 * TEXEL_YD)).abs() < 1e-3);
        }
        // Without the eastern tile the western map sees no land (no false shore at the seam).
        let mut alone = ShoreWorld::new();
        alone.insert(west.tile, west.clone());
        let ma = bake(&alone, &west);
        assert_eq!(at(&ma, 200, 50)[0], SHORE_CAP_YD);
    }

    #[test]
    fn a_hole_under_water_reads_deep() {
        let mut t = tile(5, 5, |_, _| -2.0, 0.0, |_, _| true);
        t.holes[10 * CELLS + 10] = true;
        let map = bake(&ShoreWorld::new(), &t);
        assert_eq!(at(&map, 21, 21)[1], DEEP_YD);
        assert_eq!(at(&map, 30, 30)[1], 2.0);
    }

    #[test]
    fn layers_are_assigned_published_and_freed() {
        let mut state = ShoreState::default();
        let mut upload = WaterShoreUpload {
            image: Handle::default(),
            layers: Default::default(),
        };
        let wet = Arc::new(tile(30, 30, |_, _| -3.0, 0.0, |_, _| true));
        let dry = Arc::new(tile(31, 30, |_, _| 3.0, 0.0, |_, _| false));
        let (ew, ed) = (Entity::from_raw_u32(1).unwrap(), Entity::from_raw_u32(2).unwrap());
        // Classic tracks only.
        maintain(&mut state, &mut upload, [(ew, wet.clone())].into_iter(), 0, true);
        assert!(upload.layers.is_empty());
        maintain(&mut state, &mut upload, [(ew, wet.clone())].into_iter(), 2, true);
        assert_eq!(upload.layers.len(), 2); // the table and one map
        let layer = state.tiles[&IVec2::new(30, 30)].layer.unwrap();
        let ti = (30 * MAP_TILES + 30) * 4;
        let table = &upload.layers[0].2;
        assert_eq!(half::f16::from_le_bytes([table[ti], table[ti + 1]]).to_f32(), layer as f32);
        // A dry neighbour streams in: the wet tile is baked again (its map changes version).
        let v0 = upload.layers[1].1;
        maintain(
            &mut state,
            &mut upload,
            [(ew, wet.clone()), (ed, dry.clone())].into_iter(),
            2,
            true,
        );
        assert!(upload.layers[1].1 > v0);
        assert!(state.tiles[&IVec2::new(31, 30)].layer.is_none());
        // The wet tile unloads: its layer is free and the table forgets it.
        maintain(&mut state, &mut upload, [(ed, dry)].into_iter(), 2, true);
        assert_eq!(upload.layers.len(), 1);
        let table = &upload.layers[0].2;
        assert_eq!(half::f16::from_le_bytes([table[ti], table[ti + 1]]).to_f32(), 0.0);
        assert_eq!(state.free.len(), WATER_SHORE_TILES as usize);
    }
}
