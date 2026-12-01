//! MONKEY (water flow): the authored current field over ADT liquid, for the shader and for the CPU.
//!
//! Data path: `benilla_formats::liquid_flow` reads each MCLQ block's `SWFlowv` slots into
//! [`LiquidMesh::flow`](benilla_formats::LiquidMesh); `surface::spawn_liquids` tags each ADT water
//! surface with a [`LiquidFlowTarget`] (its chunk and its vertex positions) and, when its block
//! carries flow, a [`LiquidFlowSource`]. [`track_flow_sources`] keeps the per-chunk point table in
//! [`LiquidFlowField`]; [`apply_flow_field`] evaluates the contract's field per vertex
//! (the MCLQ flow-slot contract, "Meaning") and writes it into the coarse mesh's TANGENT attribute as
//! `(flow.x, flow.z, turbulence, 1)` in Bevy XZ yd/s. A surface whose field is zero everywhere
//! carries no tangent at all, so stock data draws exactly the meshes (and pipelines) it always did;
//! `liquid.wgsl` reads the tangent under `VERTEX_TANGENTS` and passes it to `enhanced_water`.
//! WMO liquid never gets one (zero flow).
//!
//! **Which points a vertex sees.** The contract says "own chunk + 8 neighbours". A vertex on a
//! chunk edge belongs to both chunks (to four at a corner), so it takes the UNION of their 3×3
//! neighbourhoods: identical to the contract for every interior vertex, and the shared edge vertex
//! gets one value from either side, so the drawn field is continuous across chunk borders whatever
//! the radii.
//!
//! **Streaming.** A neighbour tile may arrive later: when any chunk's points change (a tile with
//! flow loads or unloads) every target whose 5×5 neighbourhood stamp changed is re-evaluated, so
//! border chunks pick their neighbour's current up as soon as it streams in. Stock data never
//! changes the table and this costs nothing.
//!
//! **The stock world's current (MONKEY, forever flow).** A chunk with no authored point near it
//! takes WoW Forever's per-tile flow map (`benilla_assets::forever_flow`, data not distributed here): rivers and
//! streams move, lakes and ponds read still (Forever paints them 128). The terrain streamer seats
//! one [`ForeverFlowSource`] per streamed tile that has a map, so the field holds exactly the
//! streamed tiles' maps. Open sea that neither source moves drifts gently with the wind
//! ([`OCEAN_DRIFT_SPEED`]); a chunk counts as sea when an ocean surface ([`LiquidFlowOcean`]) lies in
//! it. Precedence per vertex: authored MCLQ points (Noggit wins), else Forever, else the sea drift.
//!
//! **Debug.** `WOW_FLOW_DEBUG="x,y,dx,dy,speed,radius[,turbulence]"` (WoW world coords, yd, yd/s;
//! turbulence defaults to 0.3) adds one flow point that every vertex sees, so the look can be
//! verified with no authored tile. `flow_at` sees it too.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use bevy::mesh::VertexAttributeValues;
use bevy::prelude::*;

use benilla_formats::liquid_flow::{evaluate_flow, FlowPoint};
use benilla_formats::{CHUNK_SIZE, TILE_SIZE};

use super::lod::LiquidLod;

/// WoW world X/Y of the map's north-west corner, from which ADT tiles and chunks count.
const ZERO_POINT: f32 = 32.0 * TILE_SIZE;
/// A vertex this close to a chunk line (in chunk units, ~0.03 yd) lies on it.
const EDGE_EPS: f32 = 1.0e-3;
/// The ADT liquid lattice: 8 cells per chunk.
const CELLS_PER_CHUNK: f32 = 8.0;

/// MONKEY (forever flow): seconds per Forever flow cycle. A map unit moves the water 50 yd per cycle
/// (its vertex shader's `G * 99.6094 - 50`); the cycle rate is a runtime constant this build cannot
/// read, so it is set where the Elwynn and Barrens rivers run 1-2 yd/s (map speeds 0.2-0.4).
pub const FOREVER_FLOW_CYCLE_S: f32 = 10.0;
/// Yards per Forever map unit per cycle.
const FOREVER_FLOW_YD: f32 = 50.0;
/// Forever map texels per tile side and their pitch (yd).
const FOREVER_TEXELS: i32 = benilla_assets::forever_flow::FLOW_TEXELS as i32;
const FOREVER_TEXEL_YD: f32 = TILE_SIZE / FOREVER_TEXELS as f32;
/// Below this speed (map units) a Forever texel is still water.
const FOREVER_STILL: f32 = 0.02;
/// MONKEY (forever flow): the open sea's drift (yd/s), along the wave field's wind, with this
/// turbulence: a swimmer in open water is carried slowly; a lake never.
pub const OCEAN_DRIFT_SPEED: f32 = 0.35;
const OCEAN_DRIFT_TURBULENCE: f32 = 0.1;

/// The sea drift in WoW XY yd/s: the FFT wind bearing (Bevy radians from +X toward +Z) turned to
/// WoW axes (`wow.x = -bevy.z`, `wow.y = -bevy.x`).
fn ocean_drift() -> [f32; 2] {
    let w = super::fft::FFT_WIND_DIR;
    [-w.sin() * OCEAN_DRIFT_SPEED, -w.cos() * OCEAN_DRIFT_SPEED]
}

/// The chunk-lattice coordinate of a WoW world position: `x` counts columns east (from `-y`),
/// `y` rows south (from `-x`), fractional.
fn chunk_coord(wow_xy: [f32; 2]) -> Vec2 {
    Vec2::new(
        (ZERO_POINT - wow_xy[1]) / CHUNK_SIZE,
        (ZERO_POINT - wow_xy[0]) / CHUNK_SIZE,
    )
}

/// The chunk containing a WoW world position.
pub fn flow_chunk_of(wow_xy: [f32; 2]) -> IVec2 {
    chunk_coord(wow_xy).floor().as_ivec2()
}

/// The authored current, per chunk. Read [`Self::flow_at`] from any system (floating leaves,
/// pushing swimmers); it matches what the water shader draws.
#[derive(Resource, Default)]
pub struct LiquidFlowField {
    /// Points per chunk, and how many live surfaces (MCLQ layers) supplied them.
    chunks: HashMap<IVec2, (Vec<FlowPoint>, u32)>,
    /// The `WOW_FLOW_DEBUG` point, seen by every vertex.
    debug: Option<FlowPoint>,
    /// MONKEY (forever flow): the streamed tiles' Forever flow maps, by ADT tile `(x col, y row)`,
    /// with the number of live sources seating each.
    forever: HashMap<IVec2, (Arc<benilla_assets::forever_flow::ForeverFlowTile>, u32)>,
    /// MONKEY (forever flow): chunks holding an ocean surface, refcounted per surface.
    ocean: HashMap<IVec2, u32>,
}

impl LiquidFlowField {
    /// The field with the `WOW_FLOW_DEBUG` point, if the variable parses.
    pub fn from_env() -> Self {
        let debug = std::env::var("WOW_FLOW_DEBUG")
            .ok()
            .and_then(|v| parse_debug_point(&v));
        if let Some(p) = debug {
            info!(
                "WOW_FLOW_DEBUG: flow point at ({:.1}, {:.1}) dir ({:.2}, {:.2}) {:.2} yd/s, radius \
                 {:.1} yd, turbulence {:.2}",
                p.pos[0], p.pos[1], p.dir[0], p.dir[1], p.velocity, p.radius, p.amplitude
            );
        }
        Self {
            debug,
            ..Default::default()
        }
    }

    /// A field holding one `WOW_FLOW_DEBUG`-style point (`"x,y,dx,dy,speed,radius[,turbulence]"`),
    /// for tests that need a current without the environment.
    pub fn from_debug_spec(spec: &str) -> Self {
        Self {
            debug: parse_debug_point(spec),
            ..Default::default()
        }
    }

    /// No authored point, no debug point, no Forever map and no sea: every surface is still water.
    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
            && self.debug.is_none()
            && self.forever.is_empty()
            && self.ocean.is_empty()
    }

    /// The current at a horizontal WoW world position: `(velocity yd/s in WoW (x, y), turbulence)`.
    /// Bilinear over the corners of the liquid cell under the point, each evaluated as the mesh
    /// vertex there is, so a CPU consumer sees what the shader shows. Zero where no flow reaches.
    pub fn flow_at(&self, wow_xy: Vec2) -> (Vec2, f32) {
        if self.is_empty() {
            return (Vec2::ZERO, 0.0);
        }
        let c = chunk_coord(wow_xy.to_array()) * CELLS_PER_CHUNK;
        let cell = c.floor();
        let f = c - cell;
        let corner = |dx: f32, dy: f32| {
            // Back from cell units to WoW world.
            let col = (cell.x + dx) / CELLS_PER_CHUNK;
            let row = (cell.y + dy) / CELLS_PER_CHUNK;
            let wow = [ZERO_POINT - row * CHUNK_SIZE, ZERO_POINT - col * CHUNK_SIZE];
            let (v, t) = self.vertex_flow(wow);
            Vec3::new(v[0], v[1], t)
        };
        let top = corner(0.0, 0.0).lerp(corner(1.0, 0.0), f.x);
        let bottom = corner(0.0, 1.0).lerp(corner(1.0, 1.0), f.x);
        let r = top.lerp(bottom, f.y);
        (r.truncate(), r.z)
    }

    /// The contract's field at one liquid vertex: the points of the union of the 3×3
    /// neighbourhoods of every chunk the vertex lies in, plus the debug point.
    pub fn vertex_flow(&self, wow_xy: [f32; 2]) -> ([f32; 2], f32) {
        if self.is_empty() {
            return ([0.0, 0.0], 0.0);
        }
        let c = chunk_coord(wow_xy);
        let lo = |v: f32| {
            let f = v.floor();
            // On the line: the chunk before it holds this vertex too.
            if v - f < EDGE_EPS {
                f as i32 - 1
            } else {
                f as i32
            }
        };
        let hi = |v: f32| {
            let f = v.floor();
            if f + 1.0 - v < EDGE_EPS {
                f as i32 + 1
            } else {
                f as i32
            }
        };
        let (x0, x1) = (lo(c.x) - 1, hi(c.x) + 1);
        let (y0, y1) = (lo(c.y) - 1, hi(c.y) + 1);
        let mut pts: Vec<&FlowPoint> = Vec::new();
        for y in y0..=y1 {
            for x in x0..=x1 {
                if let Some((p, _)) = self.chunks.get(&IVec2::new(x, y)) {
                    pts.extend(p.iter());
                }
            }
        }
        pts.extend(self.debug.iter());
        if !pts.is_empty() {
            return evaluate_flow(pts, wow_xy);
        }
        // MONKEY (forever flow): no authored point near: Forever's map, else the sea's drift (the
        // chunks the vertex lies in, the inner ring of the window above).
        if let Some(v) = self.forever_flow(wow_xy) {
            return v;
        }
        let ocean = (y0 + 1..y1)
            .any(|y| (x0 + 1..x1).any(|x| self.ocean.contains_key(&IVec2::new(x, y))));
        if ocean {
            return (ocean_drift(), OCEAN_DRIFT_TURBULENCE);
        }
        ([0.0, 0.0], 0.0)
    }

    /// MONKEY (forever flow): Forever's current at a WoW position, bilinear between texel centres
    /// (across tile borders; a missing tile reads still), in yd/s, with Forever's own turbulence
    /// measure `|v| / sqrt 2`. `None` where the water is still or no map covers it.
    fn forever_flow(&self, wow_xy: [f32; 2]) -> Option<([f32; 2], f32)> {
        if self.forever.is_empty() {
            return None;
        }
        // Global texel coordinates: column east from -y, row south from -x, centres at +0.5.
        let col = (ZERO_POINT - wow_xy[1]) / FOREVER_TEXEL_YD - 0.5;
        let row = (ZERO_POINT - wow_xy[0]) / FOREVER_TEXEL_YD - 0.5;
        let (c0, r0) = (col.floor(), row.floor());
        let (fc, fr) = (col - c0, row - r0);
        let texel = |r: i32, c: i32| -> Vec2 {
            let tile = IVec2::new(c.div_euclid(FOREVER_TEXELS), r.div_euclid(FOREVER_TEXELS));
            self.forever.get(&tile).map_or(Vec2::ZERO, |(t, _)| {
                Vec2::from(t.texel(
                    r.rem_euclid(FOREVER_TEXELS) as usize,
                    c.rem_euclid(FOREVER_TEXELS) as usize,
                ))
            })
        };
        let (r, c) = (r0 as i32, c0 as i32);
        let top = texel(r, c).lerp(texel(r, c + 1), fc);
        let bottom = texel(r + 1, c).lerp(texel(r + 1, c + 1), fc);
        let v = top.lerp(bottom, fr);
        let speed = v.length();
        if speed < FOREVER_STILL {
            return None;
        }
        let yd = v * (FOREVER_FLOW_YD / FOREVER_FLOW_CYCLE_S);
        Some((
            yd.to_array(),
            (speed * std::f32::consts::FRAC_1_SQRT_2).min(1.0),
        ))
    }

    /// MONKEY (forever flow): seat one streamed tile's Forever map.
    pub(crate) fn add_forever(
        &mut self,
        tile: IVec2,
        map: Arc<benilla_assets::forever_flow::ForeverFlowTile>,
    ) {
        let e = self.forever.entry(tile).or_insert_with(|| (map, 0));
        e.1 += 1;
    }

    /// MONKEY (forever flow): drop one claim on a tile's map; the map goes with the last one.
    pub(crate) fn remove_forever(&mut self, tile: IVec2) {
        if let Some(e) = self.forever.get_mut(&tile) {
            e.1 = e.1.saturating_sub(1);
            if e.1 == 0 {
                self.forever.remove(&tile);
            }
        }
    }

    /// MONKEY (forever flow): an ocean surface lies in `chunk`.
    pub(crate) fn add_ocean(&mut self, chunk: IVec2) {
        *self.ocean.entry(chunk).or_insert(0) += 1;
    }

    /// MONKEY (forever flow): one ocean surface of `chunk` left.
    pub(crate) fn remove_ocean(&mut self, chunk: IVec2) {
        if let Some(n) = self.ocean.get_mut(&chunk) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                self.ocean.remove(&chunk);
            }
        }
    }

    /// A stamp of everything a surface in `chunk` can see (its 5×5 neighbourhood and the debug
    /// point); 0 when that is nothing.
    fn stamp(&self, chunk: IVec2) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let mut any = false;
        for y in -2..=2 {
            for x in -2..=2 {
                if let Some((p, _)) = self.chunks.get(&(chunk + IVec2::new(x, y))) {
                    any = true;
                    (x, y).hash(&mut h);
                    hash_points(p, &mut h);
                }
            }
        }
        if let Some(d) = &self.debug {
            any = true;
            hash_points(std::slice::from_ref(d), &mut h);
        }
        // MONKEY (forever flow): the Forever tiles a 5x5 neighbourhood can touch (a chunk is 1/16
        // of a tile: the tiles of the window's corner chunks) and the sea chunks round it.
        let tile_of = |c: IVec2| IVec2::new(c.x.div_euclid(16), c.y.div_euclid(16));
        let mut seen: Vec<IVec2> = Vec::new();
        for (dx, dy) in [(-2, -2), (2, -2), (-2, 2), (2, 2)] {
            let t = tile_of(chunk + IVec2::new(dx, dy));
            if seen.contains(&t) {
                continue;
            }
            seen.push(t);
            if let Some((map, _)) = self.forever.get(&t) {
                any = true;
                (t.x, t.y, Arc::as_ptr(map) as usize).hash(&mut h);
            }
        }
        for y in -2..=2 {
            for x in -2..=2 {
                if self.ocean.contains_key(&(chunk + IVec2::new(x, y))) {
                    any = true;
                    (1u8, x, y).hash(&mut h);
                }
            }
        }
        if any {
            h.finish() | 1
        } else {
            0
        }
    }

    /// Register one surface's points for its chunk (every MCLQ layer of a chunk carries the same).
    pub(crate) fn add_source(&mut self, chunk: IVec2, points: &[FlowPoint]) {
        let e = self.chunks.entry(chunk).or_insert_with(|| (Vec::new(), 0));
        e.0 = points.to_vec();
        e.1 += 1;
    }

    /// Drop one surface's claim on its chunk; the chunk's points go with the last one.
    pub(crate) fn remove_source(&mut self, chunk: IVec2) {
        if let Some(e) = self.chunks.get_mut(&chunk) {
            e.1 = e.1.saturating_sub(1);
            if e.1 == 0 {
                self.chunks.remove(&chunk);
            }
        }
    }
}

fn hash_points(p: &[FlowPoint], h: &mut impl Hasher) {
    for q in p {
        for v in q.pos.iter().chain(&q.dir).chain(&[q.radius, q.velocity, q.amplitude]) {
            v.to_bits().hash(h);
        }
    }
}

/// `x,y,dx,dy,speed,radius[,turbulence]`.
fn parse_debug_point(s: &str) -> Option<FlowPoint> {
    let v: Vec<f32> = s
        .split(',')
        .map(|t| t.trim().parse::<f32>())
        .collect::<Result<_, _>>()
        .ok()?;
    if v.len() < 6 || v.iter().any(|x| !x.is_finite()) {
        warn!("WOW_FLOW_DEBUG: expected x,y,dx,dy,speed,radius[,turbulence], got {s:?}");
        return None;
    }
    let len = (v[2] * v[2] + v[3] * v[3]).sqrt();
    if len < 0.01 || v[5] <= 0.0 {
        warn!("WOW_FLOW_DEBUG: direction and radius must be non-zero, got {s:?}");
        return None;
    }
    Some(FlowPoint {
        pos: [v[0], v[1], 0.0],
        radius: v[5],
        dir: [v[2] / len, v[3] / len],
        velocity: v[4].clamp(0.0, benilla_formats::liquid_flow::FLOW_MAX_VELOCITY),
        amplitude: v.get(6).copied().unwrap_or(0.3).clamp(0.0, 1.0),
    })
}

/// An ADT water surface's flow inputs: its chunk, its vertex positions (WoW XY, the mesh's own
/// order) and the coarse mesh the field is written into.
#[derive(Component)]
pub(crate) struct LiquidFlowTarget {
    chunk: IVec2,
    wow_xy: Vec<[f32; 2]>,
    mesh: Handle<Mesh>,
    /// The [`LiquidFlowField::stamp`] last written; 0 = nothing (no tangent on the mesh).
    applied: u64,
}

impl LiquidFlowTarget {
    pub(crate) fn new(positions: &[[f32; 3]], mesh: Handle<Mesh>) -> Self {
        Self {
            chunk: surface_chunk(positions),
            wow_xy: positions.iter().map(|p| [p[0], p[1]]).collect(),
            mesh,
            applied: 0,
        }
    }
}

/// An ADT liquid layer that carries authored flow for its chunk.
#[derive(Component)]
pub(crate) struct LiquidFlowSource {
    chunk: IVec2,
    points: Vec<FlowPoint>,
}

impl LiquidFlowSource {
    pub(crate) fn new(positions: &[[f32; 3]], points: &[FlowPoint]) -> Self {
        Self {
            chunk: surface_chunk(positions),
            points: points.to_vec(),
        }
    }
}

/// MONKEY (forever flow): one streamed ADT tile's Forever flow map, seated in the field while the
/// entity lives (the terrain streamer despawns it with the tile).
#[derive(Component)]
pub struct ForeverFlowSource {
    tile: IVec2,
    map: Arc<benilla_assets::forever_flow::ForeverFlowTile>,
}

impl ForeverFlowSource {
    /// The source for tile `(tx, ty)` of the map directory `map_dir`, when Forever painted a
    /// current there (and this build carries the flow data).
    pub fn for_tile(map_dir: Option<&str>, tx: i32, ty: i32) -> Option<Self> {
        let map = benilla_assets::forever_flow::map_id_of_directory(map_dir?)?;
        let t = benilla_assets::forever_flow::tile(
            map,
            u32::try_from(tx).ok()?,
            u32::try_from(ty).ok()?,
        )?;
        Some(Self {
            tile: IVec2::new(tx, ty),
            map: t,
        })
    }
}

/// MONKEY (forever flow): an ocean surface's chunk, for the sea's drift.
#[derive(Component)]
pub(crate) struct LiquidFlowOcean {
    chunk: IVec2,
}

impl LiquidFlowOcean {
    pub(crate) fn new(positions: &[[f32; 3]]) -> Self {
        Self {
            chunk: surface_chunk(positions),
        }
    }
}

/// The chunk an MCLQ surface belongs to, from the middle of its 9×9 grid (never on a chunk line).
fn surface_chunk(positions: &[[f32; 3]]) -> IVec2 {
    let n = positions.len();
    if n == 0 {
        return IVec2::ZERO;
    }
    // The mean of the first and last vertex is the grid's centre for any regular grid.
    let (a, b) = (positions[0], positions[n - 1]);
    flow_chunk_of([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5])
}

pub(super) fn register(app: &mut App) {
    app.insert_resource(LiquidFlowField::from_env())
        .add_systems(Update, (track_flow_sources, apply_flow_field).chain());
}

/// Keep the per-chunk point table in step with the streamed surfaces. Touches the resource (and so
/// triggers a re-evaluation) only when a surface with flow arrives or leaves.
#[allow(clippy::too_many_arguments)]
fn track_flow_sources(
    mut field: ResMut<LiquidFlowField>,
    added: Query<(Entity, &LiquidFlowSource), Added<LiquidFlowSource>>,
    mut removed: RemovedComponents<LiquidFlowSource>,
    mut owners: Local<HashMap<Entity, IVec2>>,
    // MONKEY (forever flow): the streamed tiles' Forever maps and the sea's chunks, the same way.
    forever_added: Query<(Entity, &ForeverFlowSource), Added<ForeverFlowSource>>,
    mut forever_removed: RemovedComponents<ForeverFlowSource>,
    mut forever_owners: Local<HashMap<Entity, IVec2>>,
    ocean_added: Query<(Entity, &LiquidFlowOcean), Added<LiquidFlowOcean>>,
    mut ocean_removed: RemovedComponents<LiquidFlowOcean>,
    mut ocean_owners: Local<HashMap<Entity, IVec2>>,
) {
    for (entity, src) in &forever_added {
        field.add_forever(src.tile, src.map.clone());
        forever_owners.insert(entity, src.tile);
    }
    for entity in forever_removed.read() {
        if let Some(tile) = forever_owners.remove(&entity) {
            field.remove_forever(tile);
        }
    }
    for (entity, src) in &ocean_added {
        field.add_ocean(src.chunk);
        ocean_owners.insert(entity, src.chunk);
    }
    for entity in ocean_removed.read() {
        if let Some(chunk) = ocean_owners.remove(&entity) {
            field.remove_ocean(chunk);
        }
    }
    for (entity, src) in &added {
        field.add_source(src.chunk, &src.points);
        owners.insert(entity, src.chunk);
    }
    for entity in removed.read() {
        if let Some(chunk) = owners.remove(&entity) {
            field.remove_source(chunk);
        }
    }
}

/// Write the field into every surface whose neighbourhood changed (all of them when the table
/// changed, otherwise only the new ones).
fn apply_flow_field(
    field: Res<LiquidFlowField>,
    mut targets: Query<(&mut LiquidFlowTarget, Option<&mut LiquidLod>, Option<&mut Mesh3d>)>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let all = field.is_changed();
    for (mut target, lod, current) in &mut targets {
        if !all && !target.is_added() {
            continue;
        }
        let stamp = field.stamp(target.chunk);
        if stamp == target.applied {
            continue;
        }
        let values: Vec<[f32; 4]> = target
            .wow_xy
            .iter()
            .map(|&xy| {
                let (v, t) = field.vertex_flow(xy);
                // WoW (x north, y west) to Bevy XZ: bevy.x = -wow.y, bevy.z = -wow.x.
                [-v[1], -v[0], t, 1.0]
            })
            .collect();
        let moving = values.iter().any(|v| v[0] != 0.0 || v[1] != 0.0 || v[2] != 0.0);
        let Some(mesh) = meshes.get_mut(&target.mesh) else {
            continue;
        };
        if moving {
            mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, VertexAttributeValues::Float32x4(values));
        } else if mesh.attribute(Mesh::ATTRIBUTE_TANGENT).is_some() {
            mesh.remove_attribute(Mesh::ATTRIBUTE_TANGENT);
        } else {
            target.applied = stamp;
            continue;
        }
        target.applied = stamp;
        // The High near lattice copied the old attributes: drop it, the next pass rebuilds it.
        if let (Some(mut lod), Some(mut current)) = (lod, current) {
            lod.drop_fine(&mut current, &mut meshes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(x: f32, y: f32, dir: [f32; 2], vel: f32, radius: f32) -> FlowPoint {
        FlowPoint {
            pos: [x, y, 0.0],
            radius,
            dir,
            velocity: vel,
            amplitude: 0.5,
        }
    }

    /// The WoW position of a chunk's north-west corner.
    fn chunk_nw(c: IVec2) -> [f32; 2] {
        [
            ZERO_POINT - c.y as f32 * CHUNK_SIZE,
            ZERO_POINT - c.x as f32 * CHUNK_SIZE,
        ]
    }

    #[test]
    fn chunk_lookup_matches_the_lattice() {
        let c = IVec2::new(500, 600);
        let nw = chunk_nw(c);
        assert_eq!(flow_chunk_of([nw[0] - 1.0, nw[1] - 1.0]), c);
        assert_eq!(flow_chunk_of([nw[0] + 1.0, nw[1] + 1.0]), c - IVec2::ONE);
    }

    #[test]
    fn an_empty_field_is_still_water() {
        let f = LiquidFlowField::default();
        assert!(f.is_empty());
        assert_eq!(f.flow_at(Vec2::new(-9500.0, -430.0)), (Vec2::ZERO, 0.0));
        assert_eq!(f.stamp(IVec2::new(3, 3)), 0);
    }

    #[test]
    fn a_point_reaches_only_its_neighbour_chunks() {
        let c = IVec2::new(300, 300);
        let nw = chunk_nw(c);
        let centre = [nw[0] - CHUNK_SIZE * 0.5, nw[1] - CHUNK_SIZE * 0.5];
        let mut f = LiquidFlowField::default();
        // A huge radius: only the neighbourhood rule limits it.
        f.add_source(c, &[point(centre[0], centre[1], [1.0, 0.0], 2.0, 500.0)]);
        // Own chunk and a neighbour see it.
        assert_eq!(f.vertex_flow(centre).0, [2.0, 0.0]);
        let east = [centre[0], centre[1] - CHUNK_SIZE];
        assert_eq!(f.vertex_flow(east).0, [2.0, 0.0]);
        // Two chunks away (interior of chunk c+2) does not.
        let far = [centre[0], centre[1] - 2.0 * CHUNK_SIZE];
        assert_eq!(f.vertex_flow(far).0, [0.0, 0.0]);
    }

    /// The drawn field is continuous across a chunk border: a vertex on the shared edge gets one
    /// value from either surface, and values just inside each side converge to it.
    #[test]
    fn the_field_is_continuous_across_a_chunk_border() {
        let a = IVec2::new(300, 300);
        let b = a + IVec2::new(1, 0); // the chunk east of `a`
        let nw_a = chunk_nw(a);
        let nw_b = chunk_nw(b);
        let mut f = LiquidFlowField::default();
        // Chunk a-1 (west of a) holds a wide point that reaches past the a|b border; chunk b+1
        // holds another. Neither is in the other side's plain 3x3.
        let west = chunk_nw(a - IVec2::new(1, 0));
        f.add_source(
            a - IVec2::new(1, 0),
            &[point(west[0] - 16.0, west[1] - 16.0, [1.0, 0.0], 3.0, 80.0)],
        );
        let east = chunk_nw(b + IVec2::new(1, 0));
        f.add_source(
            b + IVec2::new(1, 0),
            &[point(east[0] - 16.0, east[1] - 16.0, [0.0, 1.0], 1.0, 80.0)],
        );
        // The shared edge's vertices, as each surface's mesh lists them (column 8 of a, column 0
        // of b: the same WoW positions after the lattice snap).
        for row in 0..9 {
            let x = nw_a[0] - row as f32 * CHUNK_SIZE / 8.0;
            let edge_from_a = [x, nw_a[1] - CHUNK_SIZE];
            let edge_from_b = [x, nw_b[1]];
            let (va, ta) = f.vertex_flow(edge_from_a);
            let (vb, tb) = f.vertex_flow(edge_from_b);
            assert!((va[0] - vb[0]).abs() < 1e-4 && (va[1] - vb[1]).abs() < 1e-4);
            assert!((ta - tb).abs() < 1e-4);
            // And `flow_at` a hair either side of the line agrees with the edge value.
            let left = f.flow_at(Vec2::new(x, edge_from_a[1] + 0.01)).0;
            let right = f.flow_at(Vec2::new(x, edge_from_a[1] - 0.01)).0;
            assert!((left - right).length() < 0.02, "row {row}: {left} vs {right}");
            assert!((left - Vec2::from(va)).length() < 0.02);
        }
    }

    #[test]
    fn sources_refcount_and_restamp() {
        let c = IVec2::new(10, 10);
        let mut f = LiquidFlowField::default();
        f.add_source(c, &[point(0.0, 0.0, [1.0, 0.0], 1.0, 10.0)]);
        f.add_source(c, &[point(0.0, 0.0, [1.0, 0.0], 1.0, 10.0)]); // a second MCLQ layer
        let s = f.stamp(c);
        assert_ne!(s, 0);
        assert_ne!(f.stamp(c + IVec2::new(2, 2)), 0, "the 5x5 stamp still sees the chunk");
        assert_eq!(f.stamp(c + IVec2::new(3, 0)), 0);
        f.remove_source(c);
        assert_eq!(f.stamp(c), s, "one layer left");
        f.remove_source(c);
        assert!(f.is_empty());
    }

    /// MONKEY (forever flow): a synthetic Forever tile: still everywhere but a band of rows moving
    /// north at `speed` map units.
    fn forever_tile(rows: std::ops::Range<usize>, speed: f32) -> Arc<benilla_assets::forever_flow::ForeverFlowTile> {
        let n = benilla_assets::forever_flow::FLOW_TEXELS;
        let mut texels = vec![[0.0f32, 0.0]; n * n];
        for r in rows {
            for c in 0..n {
                texels[r * n + c] = [speed, 0.0];
            }
        }
        Arc::new(benilla_assets::forever_flow::ForeverFlowTile { texels })
    }

    /// The WoW position of texel `(row, col)`'s centre in tile `(tx, ty)`.
    fn texel_wow(tx: i32, ty: i32, row: f32, col: f32) -> Vec2 {
        Vec2::new(
            ZERO_POINT - (ty as f32 * FOREVER_TEXELS as f32 + row + 0.5) * FOREVER_TEXEL_YD,
            ZERO_POINT - (tx as f32 * FOREVER_TEXELS as f32 + col + 0.5) * FOREVER_TEXEL_YD,
        )
    }

    #[test]
    fn a_forever_river_carries_and_its_lake_does_not() {
        let mut f = LiquidFlowField::default();
        f.add_forever(IVec2::new(32, 48), forever_tile(100..120, 0.3));
        assert!(!f.is_empty());
        // In the band: 0.3 units = 15 yd per cycle, north (+x).
        let (v, turb) = f.flow_at(texel_wow(32, 48, 110.0, 50.0));
        assert!((v.x - 0.3 * FOREVER_FLOW_YD / FOREVER_FLOW_CYCLE_S).abs() < 1e-4, "{v}");
        assert!(v.y.abs() < 1e-5);
        assert!((turb - 0.3 * std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-4);
        // Still texels (the lake) and other tiles carry nothing.
        assert_eq!(f.flow_at(texel_wow(32, 48, 20.0, 50.0)).0, Vec2::ZERO);
        assert_eq!(f.flow_at(texel_wow(31, 48, 110.0, 50.0)).0, Vec2::ZERO);
        // Seated twice (a re-stream), dropped twice.
        f.add_forever(IVec2::new(32, 48), forever_tile(100..120, 0.3));
        f.remove_forever(IVec2::new(32, 48));
        assert_ne!(f.flow_at(texel_wow(32, 48, 110.0, 50.0)).0, Vec2::ZERO);
        f.remove_forever(IVec2::new(32, 48));
        assert!(f.is_empty());
    }

    #[test]
    fn authored_points_win_over_forever() {
        let mut f = LiquidFlowField::default();
        f.add_forever(IVec2::new(32, 48), forever_tile(0..256, 0.3));
        let at = texel_wow(32, 48, 128.0, 128.0);
        let chunk = flow_chunk_of(at.to_array());
        f.add_source(chunk, &[point(at.x, at.y, [0.0, 1.0], 2.0, 40.0)]);
        let (v, _) = f.flow_at(at);
        assert!(v.x.abs() < 1e-3 && (v.y - 2.0).abs() < 1e-3, "{v}");
        // Three chunks away the authored point is out of every neighbourhood: Forever again.
        let far = at + Vec2::new(-3.5 * CHUNK_SIZE, 0.0);
        assert!(f.flow_at(far).0.x > 1.0);
    }

    #[test]
    fn open_sea_drifts_gently_and_a_lake_chunk_does_not() {
        let mut f = LiquidFlowField::default();
        let sea = IVec2::new(400, 500);
        f.add_ocean(sea);
        let nw = chunk_nw(sea);
        let inside = Vec2::new(nw[0] - CHUNK_SIZE * 0.5, nw[1] - CHUNK_SIZE * 0.5);
        let (v, t) = f.flow_at(inside);
        assert!((v.length() - OCEAN_DRIFT_SPEED).abs() < 1e-4, "{v}");
        assert!(t > 0.0 && t < 0.2);
        // Two chunks away (a lake chunk with no ocean surface) is still.
        assert_eq!(f.flow_at(inside + Vec2::new(-2.0 * CHUNK_SIZE, 0.0)).0, Vec2::ZERO);
        // The drift runs with the wave field's wind: Bevy (cos, sin) of FFT_WIND_DIR.
        let bevy = Vec2::new(-v.y, -v.x).normalize();
        let w = super::super::fft::FFT_WIND_DIR;
        assert!((bevy - Vec2::new(w.cos(), w.sin())).length() < 1e-4);
        f.remove_ocean(sea);
        assert!(f.is_empty());
    }

    #[test]
    fn the_stamp_sees_forever_tiles_and_the_sea() {
        let mut f = LiquidFlowField::default();
        let chunk = IVec2::new(32 * 16 + 8, 48 * 16 + 8);
        assert_eq!(f.stamp(chunk), 0);
        f.add_forever(IVec2::new(32, 48), forever_tile(0..1, 0.3));
        let s = f.stamp(chunk);
        assert_ne!(s, 0);
        f.add_ocean(chunk + IVec2::new(1, 1));
        assert_ne!(f.stamp(chunk), s);
    }

    #[test]
    fn the_debug_variable_parses() {
        let p = parse_debug_point("-9500, -430, 0, 2, 3.5, 40").expect("parses");
        assert_eq!(p.pos[..2], [-9500.0, -430.0]);
        assert_eq!(p.dir, [0.0, 1.0]);
        assert_eq!((p.velocity, p.radius, p.amplitude), (3.5, 40.0, 0.3));
        assert_eq!(parse_debug_point("1,2,1,0,2,10,0.9").unwrap().amplitude, 0.9);
        assert!(parse_debug_point("1,2,3").is_none());
        assert!(parse_debug_point("1,2,0,0,2,10").is_none());
    }
}
