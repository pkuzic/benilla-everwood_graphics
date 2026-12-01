//! Paced tile furnishing: cell meshes are built from a landed tile's decoded chunks
//! ([`chunks_to_mesh`]) a bounded number per frame while live, nearest tile first, so crossing a
//! tile line never uploads a whole row in one frame. While the body is not live (entry, teleport)
//! the cap is off: the loading screen absorbs the burst and waits on furnished tiles. The held
//! inner tiles are never capped: the reference builds an inner chunk with no limit (`0x6986a5`).

use std::time::Instant;

use benilla_assets::{chunks_to_mesh, AdtTile};
use bevy::camera::primitives::MeshAabb;
use bevy::prelude::*;

use super::TerrainStreamer;

/// Chunks furnished per frame while live (four cells): a chunk's mesh costs ~70 µs from asset add
/// to upload, so ~4.5 ms a frame.
const CELL_SPAWN_CAP: usize = 64;

/// A tile's 16×16 chunks furnish as 4×4 cells of 4×4 chunks, one mesh and one draw each: every
/// per-chunk fact is baked per vertex and the material is the tile's. The 133⅓-yd cell matches
/// `static_gx` and the merge lanes.
const CELL_SPAN: usize = 4;
const CELLS_PER_TILE: usize = (16 / CELL_SPAN) * (16 / CELL_SPAN);
const CHUNKS_PER_CELL: usize = CELL_SPAN * CELL_SPAN;

/// Spawns the cell entities of unfurnished tiles, the held inner ones whole, then the rest nearest
/// the focus first, paced while live. Chained after the tile spawn and before
/// `spawn_loaded_placements`.
pub(super) fn furnish_tile_cells(
    mut commands: Commands,
    mut state: ResMut<TerrainStreamer>,
    tiles: Res<Assets<AdtTile>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut activity: ResMut<crate::terrain_stream::StreamActivity>,
    focus: Res<crate::terrain_stream::ViewFocus>,
    // MONKEY (perf P1): the furnished tile set the published horizon occluders were built from.
    mut occ_sig: Local<u64>,
) {
    // MONKEY (perf P1): rebuild the terrain horizon occluders whenever the set of furnished tiles
    // changes (a landing, a release, a map swap: every path changes the signature). Cheap: ~50
    // tiles hashed a frame; the rebuild walks their chunks once.
    sync_horizon_occluders(&state, &tiles, &mut occ_sig);
    let t0 = Instant::now();
    let live = focus.paced;
    // The cap was measured in chunks; a cell is sixteen of them.
    let cap = if live {
        CELL_SPAWN_CAP / CHUNKS_PER_CELL
    } else {
        usize::MAX
    };
    // `WOW_NO_TILE_CELLS=1`: tiles stream without cell entities, but still mark furnished so the
    // loading screen converges.
    let ablated = tile_cells_disabled();

    let focus = state.focus;
    let mut pending: Vec<(bool, i32, (i32, i32))> = state
        .tiles
        .iter()
        .filter(|(_, t)| t.entity.is_some() && !t.furnished)
        .map(|(&(tx, ty), _)| {
            (
                !state.inner.contains(&(tx, ty)),
                (tx - focus.0).abs().max((ty - focus.1).abs()),
                (tx, ty),
            )
        })
        .collect();
    if pending.is_empty() {
        return;
    }
    pending.sort_unstable();

    let mut built = 0usize;
    'tiles: for (outer, _, key) in pending {
        let Some(tile) = state.tiles.get_mut(&key) else {
            continue;
        };
        let (Some(root), Some(material)) = (tile.entity, tile.material.clone()) else {
            continue; // unreachable given the filter above, but never worth a panic
        };
        // Resident for the tile's life; missing only mid-shutdown, which leaves it unfurnished.
        let Some(adt) = tiles.get(&tile.handle) else {
            continue;
        };
        while tile.next_cell < CELLS_PER_TILE {
            if outer && built >= cap {
                break 'tiles;
            }
            let cell = tile.next_cell;
            tile.next_cell += 1;
            if ablated {
                continue;
            }
            // The cell's chunks: MCIN order is row-major, index = row·16 + column.
            let (cy, cx) = (cell / (16 / CELL_SPAN), cell % (16 / CELL_SPAN));
            let parts: Vec<_> = (0..CELL_SPAN)
                .flat_map(|dy| {
                    (0..CELL_SPAN).map(move |dx| (cy * CELL_SPAN + dy) * 16 + cx * CELL_SPAN + dx)
                })
                .filter_map(|i| Some((adt.chunks.get(i)?, adt.shading.get(i)?)))
                .collect();
            // A hole-emptied cell yields no mesh and does not count.
            let Some(mesh) = chunks_to_mesh(&parts) else {
                continue;
            };
            // The Aabb is computed here: the mesh is `RENDER_WORLD`-only, so `calculate_bounds`
            // may find it already extracted, and the exterior cull fails open on a missing Aabb.
            let aabb = mesh.compute_aabb();
            let handle = meshes.add(mesh);
            commands.entity(root).with_children(|cells| {
                let mut cell = cells.spawn((
                    Mesh3d(handle),
                    MeshMaterial3d(material.clone()),
                    Transform::IDENTITY, // cell meshes are in absolute world coords
                    // Exterior scene: from inside a WMO a cell draws only through a portal window
                    // (`0x683bf0`, fed only by the per-window walk `0x682fa0`).
                    crate::exterior_cull::ExteriorScene,
                ));
                if let Some(aabb) = aabb {
                    cell.insert(aabb);
                }
            });
            built += 1;
        }
        tile.furnished = true;
    }
    activity.cells_spawned += built as u32;
    activity.furnish_ms += t0.elapsed().as_secs_f32() * 1000.0;
}

/// MONKEY (perf P1): publish `perf_horizon` occluders for the furnished tiles on a signature change.
fn sync_horizon_occluders(state: &TerrainStreamer, tiles: &Assets<AdtTile>, sig: &mut u64) {
    use std::hash::{Hash, Hasher};
    let mut keys: Vec<((i32, i32), AssetId<AdtTile>)> = state
        .tiles
        .iter()
        .filter(|(_, t)| t.furnished && t.entity.is_some())
        .map(|(&k, t)| (k, t.handle.id()))
        .collect();
    keys.sort_unstable_by_key(|(k, _)| *k);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    keys.hash(&mut h);
    let now = h.finish() | 1;
    if now == *sig {
        return;
    }
    *sig = now;
    // No terrain carve in this build: every furnished chunk may occlude.
    let carved = |_: &benilla_formats::ChunkMesh| false;
    let mut set = crate::perf_horizon::OccluderSet::default();
    for (key, _) in &keys {
        let Some(adt) = state.tiles.get(key).and_then(|t| tiles.get(&t.handle)) else {
            continue;
        };
        crate::perf_horizon::tile_occluders(&adt.chunks, &carved, &mut set);
    }
    crate::perf_horizon::publish_occluders(set);
}

/// `WOW_NO_TILE_CELLS=1` furnishes no cell entities (a dev measurement switch).
fn tile_cells_disabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("WOW_NO_TILE_CELLS").is_some())
}

/// A tile is `furnished` only once its cursor has walked every cell, never when its root exists.
#[cfg(test)]
mod tests {
    /// A fresh 5-tile row (5 × 256 chunks) must furnish within half a second at 60 Hz.
    #[test]
    fn a_fresh_row_furnishes_in_under_half_a_second() {
        let row_cells: usize = 5 * 256;
        let frames = row_cells.div_ceil(super::CELL_SPAWN_CAP);
        assert!(
            frames <= 30,
            "a 5-tile row must land within ~half a second at 60 Hz, got {frames} frames"
        );
    }
}
