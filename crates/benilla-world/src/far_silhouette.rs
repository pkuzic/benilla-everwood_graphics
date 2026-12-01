//! MONKEY (far silhouettes): the skyline past the view distance. The detailed world
//! ends at `farclip` and the WDL ring ([`crate::wdl`]) fills the horizon with hills, so a town
//! seen from afar (Menethil from the Wetlands road) used to vanish at the wall. WoW Forever keeps
//! the big buildings and towers there as flat fog-coloured silhouettes; this is the same.
//!
//! One merged mesh per ADT tile in the WDL window, built from the tile's MODF bounding boxes
//! (`benilla_formats::load_far_wmo_boxes`: no chunk parse, no WMO read, no textures) for every
//! placement with a big enough box. The tile's boxes are read and merged on the compute pool, two
//! tiles in flight. They draw with the WDL material, whose shader (`wdl.wgsl`) already is the law
//! for this band: discard inside `farclip - 33`, the flat fog colour, depth clamped behind the
//! detailed world. So a silhouette never shows through a near building, it only fills what the
//! wall leaves empty, and a box straddling the wall dissolves into the real model.
//!
//! `WOW_PERF_FAR_SILHOUETTE=0` disables the whole pass (nothing is read or drawn).

use std::collections::HashMap;

use bevy::asset::RenderAssetUsages;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy::tasks::futures_lite::future;
use bevy::tasks::{block_on, AsyncComputeTaskPool, Task};

use crate::view::WorldCamera;
use crate::wdl::WdlStreamer;
use crate::world_map::CurrentMap;
use benilla_assets::coords::wow_to_bevy;
use benilla_assets::LockRecover;
use benilla_assets::MapCatalogRes;
use benilla_formats::FarWmoBox;

/// A placement joins the skyline when its longest box edge is at least this many yards: a tower,
/// keep, church or long hall; not a hut, fence or lamp post.
pub(crate) const MIN_SPAN_YD: f32 = 28.0;
/// ...and is skipped past this (a sentinel box, a whole-tile object), so one bad record cannot
/// wall the horizon.
pub(crate) const MAX_SPAN_YD: f32 = 800.0;
/// Tile reads in flight at once.
const MAX_IN_FLIGHT: usize = 2;
/// Chebyshev tile radius, the WDL ring's (the camera's far plane, `CAM_FAR`, is 3000 yd).
const RING_RADIUS: u32 = 5;

/// `WOW_PERF_FAR_SILHOUETTE` (default on), read once: `0` turns the pass off.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::perf_switch::enabled("WOW_PERF_FAR_SILHOUETTE"))
}

pub(crate) struct FarSilhouettePlugin;

impl Plugin for FarSilhouettePlugin {
    fn build(&self, app: &mut App) {
        if !enabled() {
            return;
        }
        // Declared orders, so the pass adds no undeclared ambiguity (`game_plugins::schedule_tests`):
        // - the release lands ahead of the stream chain, as `wdl::release_wdl_ring` does, and
        //   ahead of the stream below;
        // - the stream runs AFTER `WorldStage::Stream` (so after the focus publish, the teleport
        //   snap and `terrain_stream`'s exclusive attach it reads around) and before `Present`,
        //   and after `wdl::stream_wdl` / `release_wdl_ring`, whose `WdlStreamer` it reads;
        // - it reads the camera's `GlobalTransform` (propagated in `PostUpdate`), never the
        //   `Transform` every mover in `Update` writes, and the chain off `WdlStreamer`, so it
        //   shares neither `Transform` nor `WorldAssets` with them.
        app.init_resource::<FarSilhouettes>()
            .add_systems(
                Update,
                (
                    release_far
                        .run_if(crate::schedule::world_left)
                        .after(crate::schedule::WorldStage::Net)
                        .before(crate::schedule::WorldStage::Stream)
                        .before(stream_far),
                    stream_far
                        .run_if(crate::schedule::world_is_live)
                        .after(crate::schedule::WorldStage::Stream)
                        .before(crate::schedule::WorldStage::Present)
                        .after(crate::wdl::stream_wdl)
                        .after(crate::wdl::release_wdl_ring),
                ),
            );
    }
}

/// Merged mesh data of one tile (Bevy-space positions, triangle indices).
type TileGeometry = (Vec<[f32; 3]>, Vec<u32>);

enum Slot {
    Reading(Task<Option<TileGeometry>>),
    /// `None`: no big building in the tile.
    Ready(Option<Entity>),
}

#[derive(Resource, Default)]
struct FarSilhouettes {
    map_id: Option<u32>,
    tiles: HashMap<(u32, u32), Slot>,
}

#[derive(Component)]
struct FarSilhouetteTile;

/// Whether a box is a skyline building (finite, longest edge in `[MIN_SPAN_YD, MAX_SPAN_YD]`).
pub(crate) fn is_skyline(b: &FarWmoBox) -> bool {
    // `f32::max` drops a NaN, so finiteness is checked on the corners, not the folded span.
    if !b.lower.iter().chain(b.upper.iter()).all(|v| v.is_finite()) {
        return false;
    }
    let span = (0..3)
        .map(|i| b.upper[i] - b.lower[i])
        .fold(0.0f32, f32::max);
    (MIN_SPAN_YD..=MAX_SPAN_YD).contains(&span)
}

/// Appends one axis-aligned box (WoW world axes in, Bevy axes out) to the merged buffers: 8 shared
/// corners, 12 triangles. The material draws double-sided, so the winding does not matter.
pub(crate) fn push_box(positions: &mut Vec<[f32; 3]>, indices: &mut Vec<u32>, b: &FarWmoBox) {
    let base = positions.len() as u32;
    for i in 0..8usize {
        let p = [
            if i & 1 == 0 { b.lower[0] } else { b.upper[0] },
            if i & 2 == 0 { b.lower[1] } else { b.upper[1] },
            if i & 4 == 0 { b.lower[2] } else { b.upper[2] },
        ];
        positions.push(wow_to_bevy(p).to_array());
    }
    // Corner index bits: x = 1, y = 2, z = 4. Two triangles per face.
    const FACES: [[u32; 4]; 6] = [
        [0, 1, 3, 2], // z low
        [4, 5, 7, 6], // z high
        [0, 1, 5, 4], // y low
        [2, 3, 7, 6], // y high
        [0, 2, 6, 4], // x low
        [1, 3, 7, 5], // x high
    ];
    for f in FACES {
        for t in [[0usize, 1, 2], [0, 2, 3]] {
            indices.extend(t.iter().map(|&k| base + f[k]));
        }
    }
}

/// The merged geometry of a tile's skyline boxes; `None` when none qualifies.
pub(crate) fn tile_geometry(boxes: &[FarWmoBox]) -> Option<TileGeometry> {
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for b in boxes.iter().filter(|b| is_skyline(b)) {
        // One placement can be listed twice in a tile.
        if seen.insert(b.unique_id) {
            push_box(&mut positions, &mut indices, b);
        }
    }
    (!positions.is_empty()).then_some((positions, indices))
}

#[allow(clippy::too_many_arguments)]
fn stream_far(
    mut commands: Commands,
    mut state: ResMut<FarSilhouettes>,
    wdl: Option<Res<WdlStreamer>>,
    focus: Res<crate::terrain_stream::ViewFocus>,
    camera: Query<&GlobalTransform, With<WorldCamera>>,
    current_map: Option<Res<CurrentMap>>,
    map_catalog: Option<Res<MapCatalogRes>>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let (Some(wdl), Some(current_map), Some(map_catalog)) = (wdl, current_map, map_catalog)
    else {
        return;
    };
    let map_id = focus.map(Some(current_map.0));
    if state.map_id != Some(map_id) {
        for (_, slot) in state.tiles.drain() {
            if let Slot::Ready(Some(e)) = slot {
                commands.entity(e).despawn();
            }
        }
        state.map_id = Some(map_id);
    }
    let Some(dir) = map_catalog.0.directory(map_id) else {
        return;
    };
    let dir = dir.to_string();

    // Finished reads become entities.
    let done: Vec<(u32, u32)> = state
        .tiles
        .iter()
        .filter(|(_, s)| matches!(s, Slot::Reading(t) if t.is_finished()))
        .map(|(k, _)| *k)
        .collect();
    for key in done {
        let Some(Slot::Reading(task)) = state.tiles.remove(&key) else {
            continue;
        };
        let geom = block_on(future::poll_once(task)).flatten();
        let entity = geom.map(|(positions, indices)| {
            let n = positions.len();
            let mut mesh = Mesh::new(
                PrimitiveTopology::TriangleList,
                RenderAssetUsages::default(),
            );
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
            mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 1.0, 0.0]; n]);
            mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.0, 0.0]; n]);
            mesh.insert_indices(Indices::U32(indices));
            commands
                .spawn((
                    Mesh3d(meshes.add(mesh)),
                    MeshMaterial3d(wdl.material()),
                    Transform::IDENTITY,
                    FarSilhouetteTile,
                    crate::exterior_cull::ExteriorScene,
                ))
                .id()
        });
        state.tiles.insert(key, Slot::Ready(entity));
    }

    let center = focus.resolve(camera.single().ok().map(|c| c.translation()));
    let desired = wdl.tiles_in_ring(center[0], center[1], RING_RADIUS);

    // Tiles left behind.
    let stale: Vec<(u32, u32)> = state
        .tiles
        .keys()
        .filter(|c| !desired.contains(c))
        .copied()
        .collect();
    for key in stale {
        if let Some(Slot::Ready(Some(e))) = state.tiles.remove(&key) {
            commands.entity(e).despawn();
        }
        // A `Reading` slot is dropped with its task (cancelled).
    }

    let mut in_flight = state
        .tiles
        .values()
        .filter(|s| matches!(s, Slot::Reading(_)))
        .count();
    for coords in desired {
        if in_flight >= MAX_IN_FLIGHT {
            break;
        }
        if state.tiles.contains_key(&coords) {
            continue;
        }
        let chain = wdl.chain();
        let dir = dir.clone();
        let task = AsyncComputeTaskPool::get().spawn(async move {
            let boxes = {
                let chain = chain.lock_recover();
                benilla_formats::load_far_wmo_boxes(&chain, &dir, coords.0, coords.1).ok()?
            };
            tile_geometry(&boxes)
        });
        state.tiles.insert(coords, Slot::Reading(task));
        in_flight += 1;
    }
}

fn release_far(mut commands: Commands, mut state: ResMut<FarSilhouettes>) {
    for (_, slot) in state.tiles.drain() {
        if let Slot::Ready(Some(e)) = slot {
            commands.entity(e).despawn();
        }
    }
    state.map_id = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bx(id: u32, lo: [f32; 3], hi: [f32; 3]) -> FarWmoBox {
        FarWmoBox {
            unique_id: id,
            lower: lo,
            upper: hi,
        }
    }

    #[test]
    fn only_big_finite_boxes_are_skyline() {
        assert!(is_skyline(&bx(1, [0.0; 3], [10.0, 10.0, 30.0]))); // a tower: tall counts
        assert!(is_skyline(&bx(2, [0.0; 3], [40.0, 5.0, 5.0])));
        assert!(!is_skyline(&bx(3, [0.0; 3], [10.0, 10.0, 10.0]))); // a hut
        assert!(!is_skyline(&bx(4, [0.0; 3], [5000.0, 5.0, 5.0]))); // sentinel
        assert!(!is_skyline(&bx(5, [0.0; 3], [f32::NAN, 5.0, 40.0])));
    }

    #[test]
    fn a_box_is_eight_corners_twelve_triangles_inside_its_bounds() {
        let mut p = Vec::new();
        let mut i = Vec::new();
        push_box(&mut p, &mut i, &bx(1, [10.0, 20.0, 0.0], [40.0, 30.0, 50.0]));
        assert_eq!(p.len(), 8);
        assert_eq!(i.len(), 36);
        assert!(i.iter().all(|&k| (k as usize) < 8));
        // Bevy axes: x = -wow y, y = wow z, z = -wow x.
        for v in &p {
            assert!((-30.0..=-20.0).contains(&v[0]));
            assert!((0.0..=50.0).contains(&v[1]));
            assert!((-40.0..=-10.0).contains(&v[2]));
        }
        // Every triangle lies in one face plane (no twisted corner order).
        for tri in i.chunks(3) {
            let (a, b, c) = (p[tri[0] as usize], p[tri[1] as usize], p[tri[2] as usize]);
            let same = (0..3).any(|ax| a[ax] == b[ax] && b[ax] == c[ax]);
            assert!(same, "triangle spans no face plane");
        }
    }

    #[test]
    fn tile_geometry_merges_dedups_and_filters() {
        let big = bx(7, [0.0; 3], [30.0, 30.0, 30.0]);
        let boxes = [
            big,
            big, // duplicate unique id
            bx(8, [0.0; 3], [5.0, 5.0, 5.0]),
            bx(9, [100.0; 3], [140.0, 110.0, 120.0]),
        ];
        let (p, i) = tile_geometry(&boxes).expect("two skyline boxes");
        assert_eq!((p.len(), i.len()), (16, 72));
        assert!(
            i[36..].iter().all(|&k| k >= 8),
            "second box indexes its own corners"
        );
        assert!(tile_geometry(&[bx(1, [0.0; 3], [2.0; 3])]).is_none());
        assert!(tile_geometry(&[]).is_none());
    }
}
