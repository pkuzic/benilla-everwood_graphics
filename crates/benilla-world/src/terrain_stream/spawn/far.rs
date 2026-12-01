//! MONKEY (farres, perf step 3 A1): far residency. A small streamed doodad (an ADT map doodad or a
//! WMO prop whose bounding radius is at most [`NEVER_FADE_RADIUS`]) is invisible past its fade band
//! (at most 207 yd), its point lights are never packed past `POINT_PACK_RADIUS` (300 yd), and the
//! retained pass (`static_gx`) already holds everything it draws far away. Holding its entity-path
//! half as ECS entities across the whole 1497 yd view only costs main-thread time per entity.
//!
//! So such a placement spawns in two halves. The FAR half is spawned with the placement and lives
//! as long as it does: the retained-pass records and merge blobs (with their fade seeds, so the
//! retained pass still exiles faders to entities inside their band), the collision hulls and welds,
//! and an interior prop's probe-slot carrier. The NEAR half — the entity-path parts, the anim host,
//! billboard cards, emitters, ribbons and the doodad's own point lights — is realised only while the
//! doodad is inside the near ring around the camera ([`REALISE_IN_YD`]) and dropped again once it
//! is past [`DROP_OUT_YD`]; the gap between the two is the hysteresis that stops a camera pacing on
//! the line from churning it.
//!
//! What stays whole, always resident: every WMO root (portal instance, house panes, MOLT and
//! daylight fixtures, liquids, colliders), every doodad above [`NEVER_FADE_RADIUS`] (they size-cull
//! far out or never fade, and a big brazier's fire is seen across a valley), the entity-hosted
//! lane (transport cargo), GameObjects and creatures (server units, another lane entirely).
//!
//! `WOW_PERF_FAR_RESIDENCY=0` restores the whole spawn for every placement. A cine take's LOD lock
//! (every doodad drawn whole, unfaded) realises everything for as long as it holds.

use std::sync::Arc;
use std::time::{Duration, Instant};

use benilla_assets::coords::wow_to_bevy;
use benilla_assets::materials::WowModelMaterial;
use benilla_assets::{M2Model, WmoModel};
use bevy::prelude::*;

use crate::doodad_anim::wants_rig;
use crate::interact::WorldObject;
use crate::lighting::SharedLightBuffer;
use crate::model_fade::NEVER_FADE_RADIUS;
use crate::model_forms::{FormSlices, ModelForms, ModelKey, WANT_SKINNED, WANT_STATIC};
use crate::model_render::ShadeSel;
use crate::view::WorldCamera;
use crate::wmo_portal::WmoGroupVis;

use super::super::{ModelHandle, PlacementKey, Placements, TerrainStreamer, ViewFocus};
use super::assemble::{spawn_model_entities, AssembleMode, SpawnedModel};
use super::fx::{
    emitter_fade, portal_slices, spawn_emitters_for, spawn_lights_for, spawn_ribbons_for,
    PropClaims,
};
use super::prop_light::WmoDoodadInst;
use super::{m2_anim_bound, m2_fade, placement_priority, tag_light_owner, tag_world_object};

/// Horizontal yards from the camera inside which a far doodad's near half is realised: the largest
/// reference fade band ends at 150 + 7 + 50 = 207 yd, the point-light packer stops at 300 yd, and
/// the rest is margin for the camera's travel between scans and the per-frame realise cap.
pub const REALISE_IN_YD: f32 = 340.0;
/// Horizontal yards past which a realised near half is dropped again (the hysteresis band's far
/// edge): a camera pacing on [`REALISE_IN_YD`] never churns a doodad.
pub const DROP_OUT_YD: f32 = 400.0;
/// Camera travel (horizontal yd) between two ring scans while nothing else asks for one.
const RESCAN_STEP_YD: f32 = 8.0;
/// Near halves realised per frame once the focus is paced (uncapped behind the loading cover), and
/// the time budget beside it, as `SPAWN_COUNT_CAP` / `SPAWN_BUDGET` pace the spawner.
const REALISE_CAP: usize = 64;
const REALISE_BUDGET: Duration = Duration::from_millis(2);

/// `WOW_PERF_FAR_RESIDENCY` (default on), read once: `0` spawns every placement whole.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::perf_switch::enabled("WOW_PERF_FAR_RESIDENCY"))
}

/// Whether a doodad of fade `radius` (placement scale applied) spawns in halves: only one whose
/// whole entity-path half is faded out before the near ring.
pub(crate) fn defers(radius: f32) -> bool {
    enabled() && deferrable_radius(radius)
}

/// The radius half of [`defers`], without the switch (tests).
fn deferrable_radius(radius: f32) -> bool {
    radius.is_finite() && radius <= NEVER_FADE_RADIUS
}

/// A far doodad's near-half bookkeeping, on its [`super::super::Placement`] (ADT doodad) or its
/// [`WmoDoodadInst`] (WMO prop).
pub(crate) struct FarDoodad {
    /// Index-parallel with the model's submeshes: `Some(entity-path label)` for each batch the far
    /// half left for the near half (`AssembleMode::Far`).
    deferred: Box<[Option<&'static str>]>,
    /// The MCSH ground shade the far half resolved, reused so both halves shade alike.
    shade: ShadeSel,
    /// An interior prop's probe slot, owned by the far half's carrier; the near half only tags it.
    interior_slot: Option<u16>,
    /// The far half's pick identity, shared by the near half's parts and lights.
    object: Arc<WorldObject>,
    /// The near half's entities while realised (empty otherwise).
    pub(crate) near: Vec<Entity>,
    realised: bool,
}

impl FarDoodad {
    /// The bookkeeping for a far-only spawn of `m`, or `None` when it has no near half at all (no
    /// deferred batch, host, emitter, ribbon or light), which then needs no ring.
    pub(super) fn for_model(
        m: &M2Model,
        deferred: Vec<Option<&'static str>>,
        shade: ShadeSel,
        interior_slot: Option<u16>,
        object: &Arc<WorldObject>,
    ) -> Option<Self> {
        let near = deferred.iter().any(Option::is_some)
            || !m.emitters.is_empty()
            || !m.ribbons.is_empty()
            || m.lights.iter().any(|l| l.spell.is_none() && l.def.casts())
            || crate::doodad_anim::would_spawn_anim_host(m);
        near.then(|| Self {
            deferred: deferred.into_boxed_slice(),
            shade,
            interior_slot,
            object: Arc::clone(object),
            near: Vec::new(),
            realised: false,
        })
    }

    #[cfg(test)]
    fn test(realised: bool) -> Self {
        Self {
            deferred: Box::new([]),
            shade: ShadeSel::Matte,
            interior_slot: None,
            object: Arc::new(WorldObject {
                kind: crate::model_render::ModelKind::Doodad,
                label: String::new(),
                id: 0,
                detail: String::new(),
            }),
            near: Vec::new(),
            realised,
        }
    }

    /// Despawn the near half; the far half stays.
    fn drop_near(&mut self, commands: &mut Commands) -> usize {
        let n = self.near.len();
        for e in self.near.drain(..) {
            commands.entity(e).try_despawn();
        }
        self.realised = false;
        n
    }
}

/// What the ring does with one far doodad this scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ring {
    Realise,
    Drop,
    Hold,
}

/// The ring law: realise inside [`REALISE_IN_YD`] (or always under a LOD lock), drop past
/// [`DROP_OUT_YD`], and between the two keep whatever state the doodad is in.
pub(crate) fn ring_verdict(horiz_yd: f32, realised: bool, lod_locked: bool) -> Ring {
    let inside = lod_locked || horiz_yd <= REALISE_IN_YD;
    let outside = !lod_locked && horiz_yd > DROP_OUT_YD;
    match (realised, inside, outside) {
        (false, true, _) => Ring::Realise,
        (true, _, true) => Ring::Drop,
        _ => Ring::Hold,
    }
}

/// The ring's live counts, for the census (`WOW_ARCH_CENSUS`) and `WOW_FARRES_TRACE=1`.
#[derive(Resource, Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct FarResidencyStats {
    /// Doodads spawned far-only (each with a near half).
    pub far: u32,
    /// Of those, realised now.
    pub realised: u32,
    /// Entities their realised near halves hold now.
    pub near_entities: u32,
    /// Near halves realised / dropped since start.
    pub realised_total: u64,
    pub dropped_total: u64,
    /// Ring scans run since start.
    pub scans: u64,
}

/// The ring's scan state.
#[derive(Default)]
pub(crate) struct RingScan {
    /// Where the camera was at the last scan.
    at: Option<Vec3>,
    lod_locked: bool,
    /// The last scan left work (cap, budget, or a form not yet built): scan again next frame.
    pending: bool,
}

impl RingScan {
    /// Whether this frame must scan: the camera moved a step, the lock flipped, the spawner left
    /// fresh near halves, or the last scan left work.
    fn due(&self, cam: Vec3, lod_locked: bool, fresh: bool) -> bool {
        fresh
            || self.pending
            || lod_locked != self.lod_locked
            || self
                .at
                .is_none_or(|a| a.xz().distance(cam.xz()) >= RESCAN_STEP_YD)
    }
}

/// One doodad the scan wants realised: its distance (nearest first), placement and prop index.
type Want = (f32, PlacementKey, Option<usize>);

/// Horizontal distance from the camera to a far doodad's fade centre.
fn horiz(cam: Vec3, at: Vec3) -> f32 {
    at.xz().distance(cam.xz())
}

/// The scan's verdicts over every placement: drops applied at once (a despawn is cheap), wants
/// returned nearest first. Pure bookkeeping on [`FarDoodad`], so it is tested without assets.
fn scan_ring(
    commands: &mut Commands,
    placements: &mut Placements,
    cam: Vec3,
    lod_locked: bool,
    m2s: &Assets<M2Model>,
    stats: &mut FarResidencyStats,
) -> Vec<Want> {
    let mut want: Vec<Want> = Vec::new();
    let (mut far_n, mut realised_n, mut near_n) = (0u32, 0u32, 0u32);
    for (&key, p) in placements.by_id.iter_mut() {
        if let (Some(f), ModelHandle::M2(h)) = (p.far.as_mut(), &p.model) {
            let at = fade_centre(m2s.get(h), p.transform);
            far_n += 1;
            match ring_verdict(horiz(cam, at), f.realised, lod_locked) {
                Ring::Realise => want.push((horiz(cam, at), key, None)),
                Ring::Drop => {
                    f.drop_near(commands);
                    stats.dropped_total += 1;
                }
                Ring::Hold => {}
            }
            realised_n += u32::from(f.realised);
            near_n += f.near.len() as u32;
        }
        for (i, d) in p.doodads.iter_mut().enumerate() {
            let Some(f) = d.far.as_mut() else { continue };
            let at = fade_centre(m2s.get(&d.handle), d.transform);
            far_n += 1;
            match ring_verdict(horiz(cam, at), f.realised, lod_locked) {
                Ring::Realise => want.push((horiz(cam, at), key, Some(i))),
                Ring::Drop => {
                    f.drop_near(commands);
                    stats.dropped_total += 1;
                }
                Ring::Hold => {}
            }
            realised_n += u32::from(f.realised);
            near_n += f.near.len() as u32;
        }
    }
    want.sort_by(|a, b| a.0.total_cmp(&b.0));
    stats.far = far_n;
    stats.realised = realised_n;
    stats.near_entities = near_n;
    stats.scans += 1;
    want
}

/// The world point a doodad's fade measures to (its placed bbox centre), the ring's anchor; the
/// placement origin while the model is not in the store.
fn fade_centre(m: Option<&M2Model>, transform: Transform) -> Vec3 {
    match m {
        Some(m) => transform.transform_point(m2_fade(&m.bounds, transform.scale.x).1),
        None => transform.translation,
    }
}

/// The render-side resources a near half is assembled with.
type NearAssets<'w> = (
    ResMut<'w, Assets<WowModelMaterial>>,
    Option<Res<'w, SharedLightBuffer>>,
    crate::static_gx::TorchShared<'w>,
    ResMut<'w, ModelForms>,
    ResMut<'w, crate::doodad_anim::UvAnimMaterials>,
    ResMut<'w, crate::doodad_anim::TintAnimMaterials>,
    ResMut<'w, crate::mat_anim_table::MatAnimTable>,
);

/// Realise near halves inside the ring and drop them past it; runs right after the spawner.
#[allow(clippy::too_many_arguments)]
pub(in crate::terrain_stream) fn update_far_residency(
    mut commands: Commands,
    placements: ResMut<Placements>,
    m2s: Res<Assets<M2Model>>,
    wmos: Res<Assets<WmoModel>>,
    near_assets: NearAssets,
    camera: Query<&GlobalTransform, With<WorldCamera>>,
    focus: Res<ViewFocus>,
    streamer: Res<TerrainStreamer>,
    time: Res<Time>,
    mut stats: ResMut<FarResidencyStats>,
    mut scan: Local<RingScan>,
) {
    let Some(cam) = camera.iter().next().map(GlobalTransform::translation) else {
        return;
    };
    // No capture LOD lock in this build: the ring always measures.
    let lod_locked = false;
    if !scan.due(cam, lod_locked, placements.far_fresh) {
        return;
    }
    let (mut materials, shared_light, torch, mut forms, mut uv_reg, mut tint_reg, mut anim_table) =
        near_assets;
    let Some(shared_light) = shared_light else {
        return;
    };
    let Some(torch) = torch.binds() else {
        return;
    };
    let placements = placements.into_inner();
    placements.far_fresh = false;
    scan.at = Some(cam);
    scan.lod_locked = lod_locked;
    scan.pending = false;
    let want = scan_ring(&mut commands, placements, cam, lod_locked, &m2s, &mut stats);
    if want.is_empty() {
        return;
    }
    let cap = if focus.paced { REALISE_CAP } else { usize::MAX };
    let deadline = Instant::now() + REALISE_BUDGET;
    let now = time.elapsed_secs();
    let mut ctx = NearCtx {
        light: &shared_light.0,
        torch: &torch,
        materials: &mut materials,
        forms: &mut forms,
        uv_reg: &mut uv_reg,
        tint_reg: &mut tint_reg,
        anim_table: &mut anim_table,
        now,
    };
    let Placements {
        by_id,
        materials: mat_cache,
        ..
    } = placements;
    let mut done = 0usize;
    for (_, key, prop) in want {
        if done >= cap || (focus.paced && Instant::now() >= deadline) {
            scan.pending = true;
            break;
        }
        let Some(p) = by_id.get_mut(&key) else {
            continue;
        };
        let realised = match prop {
            None => {
                let ModelHandle::M2(h) = &p.model else {
                    continue;
                };
                let (Some(m), Some(far)) = (m2s.get(h), p.far.as_mut()) else {
                    continue;
                };
                let prio = placement_priority(&streamer, p.transform.translation);
                realise_doodad(
                    &mut commands,
                    &mut ctx,
                    mat_cache,
                    m,
                    ModelKey::from(h),
                    prio,
                    p.transform,
                    far,
                    None,
                    &[],
                    None,
                )
            }
            Some(i) => {
                let wmo = match &p.model {
                    ModelHandle::Wmo(h) => wmos.get(h),
                    ModelHandle::M2(_) => None,
                };
                let placement = p.transform;
                let instance = p.portal_instance;
                let Some(d) = p.doodads.get_mut(i) else {
                    continue;
                };
                let Some(m) = m2s.get(&d.handle) else {
                    continue;
                };
                // The prop lane's duplicate guard and room claims, as the spawner builds them.
                let molt_world: Vec<Vec3> = wmo
                    .map(|w| {
                        w.lights
                            .iter()
                            .filter(|l| l.is_omni())
                            .map(|l| placement.transform_point(wow_to_bevy(l.position)))
                            .collect()
                    })
                    .unwrap_or_default();
                let slices = wmo.map(portal_slices).unwrap_or_default();
                let claims = wmo
                    .zip(instance)
                    .map(|(w, inst)| PropClaims::new(w, &slices, placement, inst));
                let prio = placement_priority(&streamer, d.transform.translation);
                let key = ModelKey::from(&d.handle);
                let WmoDoodadInst {
                    transform,
                    groups,
                    far,
                    ..
                } = d;
                let Some(far) = far.as_mut() else { continue };
                realise_doodad(
                    &mut commands,
                    &mut ctx,
                    mat_cache,
                    m,
                    key,
                    prio,
                    *transform,
                    far,
                    Some((instance, &*groups)),
                    &molt_world,
                    claims.as_ref(),
                )
            }
        };
        match realised {
            Some(n) => {
                done += 1;
                stats.realised_total += 1;
                stats.realised += 1;
                stats.near_entities += n as u32;
            }
            None => scan.pending = true, // a form still building: try again next frame
        }
    }
    if std::env::var_os("WOW_FARRES_TRACE").is_some() {
        info!(
            "[farres] far={} realised={} near_entities={} realised_total={} dropped_total={} \
             scans={} this_frame={done} pending={}",
            stats.far,
            stats.realised,
            stats.near_entities,
            stats.realised_total,
            stats.dropped_total,
            stats.scans,
            scan.pending
        );
    }
}

/// The per-scan render context a near half is assembled with.
struct NearCtx<'a> {
    light: &'a bevy::render::render_resource::Buffer,
    torch: &'a benilla_assets::materials::TorchBinds,
    materials: &'a mut Assets<WowModelMaterial>,
    forms: &'a mut ModelForms,
    uv_reg: &'a mut crate::doodad_anim::UvAnimMaterials,
    tint_reg: &'a mut crate::doodad_anim::TintAnimMaterials,
    anim_table: &'a mut crate::mat_anim_table::MatAnimTable,
    now: f32,
}

/// Assemble one far doodad's near half: the same steps, in the same order, as the whole spawn's
/// near steps at the ADT site (`prop` `None`) or the WMO prop site (`prop` = its building's portal
/// instance, if any, and the groups naming it). Returns the near entity count, `None` while a
/// render form is still building.
#[allow(clippy::too_many_arguments)]
fn realise_doodad(
    commands: &mut Commands,
    ctx: &mut NearCtx<'_>,
    mat_cache: &mut crate::model_render::MaterialCache,
    m: &M2Model,
    key: ModelKey,
    priority: i32,
    transform: Transform,
    far: &mut FarDoodad,
    prop: Option<(Option<Entity>, &Arc<[u16]>)>,
    molt_world: &[Vec3],
    claims: Option<&PropClaims<'_>>,
) -> Option<usize> {
    let kinds = WANT_STATIC | if wants_rig(m) { WANT_SKINNED } else { 0 };
    if !ctx.forms.require(key, kinds, priority) {
        return None;
    }
    let (radius, center) = m2_fade(&m.bounds, transform.scale.x);
    let anim_bound = m2_anim_bound(&m.bounds);
    let fade = match prop {
        None => emitter_fade(transform, (radius, center), None, None),
        Some((instance, groups)) => {
            emitter_fade(transform, (radius, center), instance, Some(groups))
        }
    };
    let object = Arc::clone(&far.object);
    let SpawnedModel {
        entities: mut ents,
        host,
        ..
    } = spawn_model_entities(
        commands,
        mat_cache,
        ctx.materials,
        ctx.light,
        ctx.torch,
        &m.submeshes,
        FormSlices {
            stat: ctx.forms.static_meshes(key).unwrap_or(&[]),
            skin: ctx.forms.skinned_meshes(key),
        },
        transform,
        &object,
        far.shade,
        far.interior_slot,
        Some(&fade),
        radius,
        center,
        anim_bound,
        Some((m, ctx.now)),
        ctx.uv_reg,
        ctx.tint_reg,
        ctx.anim_table,
        false, // world-static: not the entity-hosted lane
        None,  // world-static placement: cards bake their world pivot
        None,  // the far half holds the merge and retained-pass batches
        None,
        Some(AssembleMode::Near(&far.deferred)),
    );
    let anim_root = host.as_ref().map(|h| h.root);
    match prop {
        // An ADT doodad: exterior scene, every part but the meshless anim root.
        None => {
            for e in ents.iter().filter(|e| Some(**e) != anim_root) {
                commands
                    .entity(*e)
                    .insert(crate::exterior_cull::ExteriorScene);
            }
        }
        // A prop culls with the rooms that name it, exterior scene with its building.
        Some((Some(instance), groups)) if !groups.is_empty() => {
            for &entity in ents.iter().filter(|e| Some(**e) != anim_root) {
                commands.entity(entity).insert((
                    WmoGroupVis {
                        instance,
                        groups: groups.clone(),
                    },
                    crate::exterior_cull::ExteriorScene,
                ));
            }
        }
        Some(_) => {}
    }
    spawn_emitters_for(
        commands,
        &m.emitters,
        transform,
        host.as_ref(),
        &fade,
        &mut ents,
    );
    spawn_ribbons_for(
        commands,
        &m.ribbons,
        transform,
        host.as_ref(),
        ents.first().copied(),
        &fade,
    );
    let lights_from = ents.len();
    spawn_lights_for(
        commands,
        &m.lights,
        transform,
        // An ADT doodad's glow is ungated; a prop's rides its rooms like its mesh.
        fade.room.as_ref(),
        true,
        molt_world,
        claims,
        &mut ents,
    );
    tag_light_owner(commands, &ents[lights_from..], &object);
    tag_world_object(commands, &ents, &object);
    let n = ents.len();
    far.near = ents;
    far.realised = true;
    Some(n)
}

/// `WOW_ARCH_CENSUS=<t>`: one `[census] far-residency` line beside the archetype table, so the
/// combined-build measurement can read the entity drop.
pub(in crate::terrain_stream) fn log_far_census(
    stats: Res<FarResidencyStats>,
    time: Res<Time>,
    mut at: Local<Option<f32>>,
) {
    let due = *at.get_or_insert_with(|| {
        std::env::var("WOW_ARCH_CENSUS")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(f32::MAX)
    });
    if time.elapsed_secs() < due {
        return;
    }
    *at = Some(f32::MAX);
    eprintln!(
        "[census] far-residency on={} far={} realised={} near_entities={} realised_total={} \
         dropped_total={} scans={} (ring {REALISE_IN_YD}/{DROP_OUT_YD} yd)",
        enabled(),
        stats.far,
        stats.realised,
        stats.near_entities,
        stats.realised_total,
        stats.dropped_total,
        stats.scans,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ring_realises_inside_and_drops_outside_with_hysteresis() {
        // Unrealised: realise only at or inside the inner edge.
        assert_eq!(ring_verdict(0.0, false, false), Ring::Realise);
        assert_eq!(ring_verdict(REALISE_IN_YD, false, false), Ring::Realise);
        assert_eq!(ring_verdict(REALISE_IN_YD + 1.0, false, false), Ring::Hold);
        assert_eq!(ring_verdict(DROP_OUT_YD + 100.0, false, false), Ring::Hold);
        // Realised: hold through the band, drop only past the outer edge.
        assert_eq!(ring_verdict(10.0, true, false), Ring::Hold);
        assert_eq!(ring_verdict(REALISE_IN_YD + 1.0, true, false), Ring::Hold);
        assert_eq!(ring_verdict(DROP_OUT_YD, true, false), Ring::Hold);
        assert_eq!(ring_verdict(DROP_OUT_YD + 0.5, true, false), Ring::Drop);
    }

    #[test]
    fn a_lod_lock_realises_everything_and_drops_nothing() {
        assert_eq!(ring_verdict(5000.0, false, true), Ring::Realise);
        assert_eq!(ring_verdict(5000.0, true, true), Ring::Hold);
    }

    /// A camera pacing back and forth across the inner edge changes nothing after the first
    /// realise: the hysteresis band absorbs the walk.
    #[test]
    fn pacing_on_the_line_never_churns() {
        let mut realised = false;
        let (mut realises, mut drops) = (0, 0);
        for step in 0..200 {
            let d = REALISE_IN_YD + if step % 2 == 0 { -20.0 } else { 40.0 };
            match ring_verdict(d, realised, false) {
                Ring::Realise => {
                    realised = true;
                    realises += 1;
                }
                Ring::Drop => {
                    realised = false;
                    drops += 1;
                }
                Ring::Hold => {}
            }
        }
        assert_eq!((realises, drops), (1, 0));
    }

    /// The ring sits outside everything a small doodad shows: its farthest fade band end and the
    /// point-light packer's reach.
    #[test]
    fn the_ring_covers_the_fade_bands_and_the_light_pack() {
        for r in [0.1_f32, 0.5, 1.0, 2.5, 5.0, NEVER_FADE_RADIUS] {
            let (_, far) = crate::model_fade::fade_band(r).expect("a small doodad fades");
            assert!(
                far + NEVER_FADE_RADIUS < REALISE_IN_YD,
                "radius {r}: band ends at {far}"
            );
            assert_eq!(crate::model_fade::doodad_fade_alpha(r, REALISE_IN_YD), 0.0);
        }
        // `global_light::POINT_PACK_RADIUS` (private there) is 300 yd; a light sits within its
        // doodad's radius of the fade centre.
        assert!(300.0 + NEVER_FADE_RADIUS < REALISE_IN_YD);
        assert!(DROP_OUT_YD > REALISE_IN_YD);
    }

    #[test]
    fn only_small_finite_radii_defer() {
        assert!(deferrable_radius(0.3));
        assert!(deferrable_radius(NEVER_FADE_RADIUS));
        assert!(!deferrable_radius(NEVER_FADE_RADIUS + 0.01));
        assert!(!deferrable_radius(f32::INFINITY)); // a model without bounds
        assert!(!deferrable_radius(f32::NAN));
    }

    #[test]
    fn a_scan_is_due_on_travel_lock_flip_fresh_spawns_or_left_work() {
        let mut s = RingScan::default();
        assert!(s.due(Vec3::ZERO, false, false), "first frame");
        s.at = Some(Vec3::ZERO);
        assert!(
            !s.due(Vec3::new(3.0, 50.0, 3.0), false, false),
            "height is ignored"
        );
        assert!(s.due(Vec3::new(RESCAN_STEP_YD, 0.0, 0.0), false, false));
        assert!(s.due(Vec3::ZERO, true, false), "lock flipped");
        assert!(s.due(Vec3::ZERO, false, true), "fresh near halves");
        s.pending = true;
        assert!(s.due(Vec3::ZERO, false, false), "left work");
    }

    fn with_far(
        placements: &mut Placements,
        key: PlacementKey,
        at: Vec3,
        far: FarDoodad,
        prop: Option<FarDoodad>,
    ) {
        let mut doodads = Vec::new();
        if let Some(pf) = prop {
            doodads.push(WmoDoodadInst {
                handle: Handle::default(),
                transform: Transform::from_translation(at),
                groups: Arc::from([]),
                light: super::super::prop_light::PropLight::Exterior,
                spawned: true,
                far: Some(pf),
            });
        }
        placements.by_id.insert(
            key,
            super::super::super::Placement {
                model: ModelHandle::M2(Handle::default()),
                transform: Transform::from_translation(at),
                entities: Vec::new(),
                spawned: true,
                doodad_set: 0,
                name_set: 0,
                doodads,
                portal_instance: None,
                refs: 1,
                owner: (0, 0),
                map_box: None,
                chunks: Vec::new(),
                root_entities: 0,
                far: Some(far),
            },
        );
    }

    /// The bookkeeping half of realise/drop: the scan wants the near ones nearest first, drops a
    /// realised one past the outer edge (despawning exactly its near entities), and leaves the
    /// placement's own (far-half) entities alone.
    #[test]
    fn a_scan_drops_far_near_halves_and_wants_near_ones_nearest_first() {
        let mut world = World::new();
        let m2s = Assets::<M2Model>::default();
        let mut placements = Placements::default();
        // Realised, now far: its two near entities go, its far-half collider stays.
        let near_a = world.spawn_empty().id();
        let near_b = world.spawn_empty().id();
        let collider = world.spawn_empty().id();
        let mut f = FarDoodad::test(true);
        f.near = vec![near_a, near_b];
        with_far(&mut placements, 1, Vec3::new(1000.0, 0.0, 0.0), f, None);
        placements
            .by_id
            .get_mut(&1)
            .unwrap()
            .entities
            .push(collider);
        // Unrealised, near (100 yd) and nearer (a prop at 20 yd on another placement).
        with_far(
            &mut placements,
            2,
            Vec3::new(100.0, 0.0, 0.0),
            FarDoodad::test(false),
            None,
        );
        with_far(
            &mut placements,
            3,
            Vec3::new(20.0, 0.0, 0.0),
            FarDoodad::test(true),
            Some(FarDoodad::test(false)),
        );
        // Unrealised and in the band: held.
        with_far(
            &mut placements,
            4,
            Vec3::new(370.0, 0.0, 0.0),
            FarDoodad::test(false),
            None,
        );
        let mut stats = FarResidencyStats::default();
        let want = {
            let mut queue = bevy::ecs::world::CommandQueue::default();
            let mut commands = Commands::new(&mut queue, &world);
            let want = scan_ring(
                &mut commands,
                &mut placements,
                Vec3::ZERO,
                false,
                &m2s,
                &mut stats,
            );
            queue.apply(&mut world);
            want
        };
        let keys: Vec<(PlacementKey, Option<usize>)> =
            want.iter().map(|&(_, k, i)| (k, i)).collect();
        assert_eq!(keys, vec![(3, Some(0)), (2, None)], "nearest first");
        assert!(world.get_entity(near_a).is_err() && world.get_entity(near_b).is_err());
        assert!(world.get_entity(collider).is_ok(), "the far half stays");
        let p1 = &placements.by_id[&1];
        assert!(p1
            .far
            .as_ref()
            .is_some_and(|f| !f.realised && f.near.is_empty()));
        assert_eq!(p1.entities, vec![collider]);
        assert_eq!(stats.dropped_total, 1);
        assert_eq!(stats.far, 5);
        assert_eq!(
            stats.realised, 1,
            "placement 3's own half is still realised"
        );
    }

    /// The release path takes the near halves with everything else.
    #[test]
    fn draining_a_placement_takes_its_near_halves() {
        let mut world = World::new();
        let mut placements = Placements::default();
        let own = world.spawn_empty().id();
        let near = world.spawn_empty().id();
        let prop_near = world.spawn_empty().id();
        let mut f = FarDoodad::test(true);
        f.near = vec![near];
        let mut pf = FarDoodad::test(true);
        pf.near = vec![prop_near];
        with_far(&mut placements, 7, Vec3::ZERO, f, Some(pf));
        let p = placements.by_id.get_mut(&7).unwrap();
        p.entities.push(own);
        assert_eq!(
            placements.owned().len(),
            3,
            "the census sees near halves as owned"
        );
        let p = placements.by_id.get_mut(&7).unwrap();
        let mut all = p.drain_entities();
        all.sort();
        let mut expect = vec![own, near, prop_near];
        expect.sort();
        assert_eq!(all, expect);
        assert!(p.far.is_none() && p.doodads[0].far.is_none());
        assert!(placements.owned().is_empty());
    }
}
