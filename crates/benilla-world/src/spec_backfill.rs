//! MONKEY (bbcrash): a late material binding still gets its specialization tick.
//!
//! Bevy 0.18 builds `EntitiesNeedingSpecialization<M>` in `PostUpdate`
//! (`check_entities_needing_specialization::<M>`, ordered only after the asset events), and the
//! render world turns that list into `EntitySpecializationTicks`. An entity whose `Mesh3d` or
//! `MeshMaterial3d<M>` is added after that system ran, yet is made view-visible the same frame
//! (spawned by a `PostUpdate` system whose commands an auto sync point flushes before
//! `CheckVisibility`), reaches `specialize_material_meshes` with a material instance and no tick:
//! `bevy_pbr-0.18.1/src/material.rs:1061` unwraps `None` and the client dies (s49: 3/3 after a
//! `.go` to the Booty Bay docks). The prepass (`prepass/mod.rs:885`) and shadow
//! (`render/light.rs:1856`) specializers unwrap the same table.
//!
//! [`backfill`] runs in `Last`, the main world's final schedule before extraction, and appends to
//! this frame's list every entity whose mesh or material binding changed since its previous run and
//! that the list lacks, so the extraction ticks it like any other. The entities it had to add while
//! they are view-visible are exactly the ones that would have crashed: each is named in a rate-
//! limited warning (`spec-backfill: late binding`) so the spawner can be scheduled properly too.
//! `WOW_SPEC_BACKFILL=0` turns the net off (reproduces the panic).

use std::collections::HashSet;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU32, Ordering};

use bevy::camera::visibility::ViewVisibility;
use bevy::pbr::{EntitiesNeedingSpecialization, Material, MeshMaterial3d};
use bevy::prelude::*;

/// `WOW_SPEC_BACKFILL` (default on), read once: `0` turns the net off.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::perf_switch::enabled("WOW_SPEC_BACKFILL"))
}

/// The `Last` set every [`backfill`] runs in.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct SpecBackfillSet;

/// Registers [`backfill`] for one material type; add it beside that type's `MaterialPlugin`.
pub struct SpecBackfillPlugin<M>(PhantomData<M>);

impl<M> Default for SpecBackfillPlugin<M> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<M: Material> Plugin for SpecBackfillPlugin<M> {
    fn build(&self, app: &mut App) {
        if !enabled() {
            return;
        }
        app.add_systems(Last, backfill::<M>.in_set(SpecBackfillSet));
    }
}

/// Late view-visible bindings seen so far (all material types), for the warning's rate limit.
static LATE_VISIBLE: AtomicU32 = AtomicU32::new(0);

/// Whether the `n`th (1-based) late view-visible binding is logged: the first 16, then every 500th.
fn logs(n: u32) -> bool {
    n <= 16 || n.is_multiple_of(500)
}

/// Appends this frame's late `Mesh3d` / `MeshMaterial3d<M>` bindings to the specialization list.
#[allow(clippy::type_complexity)]
pub fn backfill<M: Material>(
    mut commands: Commands,
    changed: Query<
        (Entity, Option<&ViewVisibility>),
        (
            With<MeshMaterial3d<M>>,
            With<Mesh3d>,
            Or<(Changed<Mesh3d>, Changed<MeshMaterial3d<M>>)>,
        ),
    >,
    needs: Option<ResMut<EntitiesNeedingSpecialization<M>>>,
) {
    let Some(mut needs) = needs else { return };
    if changed.is_empty() {
        return;
    }
    let listed: HashSet<Entity> = needs.entities.iter().copied().collect();
    for (entity, view) in &changed {
        if listed.contains(&entity) {
            continue;
        }
        needs.entities.push(entity);
        if !view.is_some_and(|v| v.get()) {
            continue; // hidden this frame: no instance is extracted, it never reached the unwrap
        }
        let n = LATE_VISIBLE.fetch_add(1, Ordering::Relaxed) + 1;
        if logs(n) {
            let material = std::any::type_name::<M>();
            commands.queue(move |world: &mut World| report(world, entity, material, n));
        }
    }
}

/// One warning naming a late view-visible binding by its markers and components.
fn report(world: &mut World, entity: Entity, material: &'static str, n: u32) {
    let Ok(e) = world.get_entity(entity) else { return };
    let why = e.get::<crate::model_render::EntityPathWhy>().map(|w| w.0);
    let name = e.get::<Name>().map(|n| n.as_str().to_owned());
    let zfill = e.contains::<crate::zfill::ZfillTwinOf>();
    let straddle = e.contains::<crate::straddle::StraddleTwinOf>();
    let parent = e.get::<ChildOf>().map(ChildOf::parent);
    let parent_why = parent
        .and_then(|p| world.get::<crate::model_render::EntityPathWhy>(p))
        .map(|w| w.0);
    let components: Vec<String> = world
        .inspect_entity(entity)
        .map(|it| it.map(|c| c.name().shortname().to_string()).collect())
        .unwrap_or_default();
    let material = material.rsplit("::").next().unwrap_or(material);
    warn!(
        "spec-backfill: late binding #{n} ({material}) {entity}: why={why:?} name={name:?} \
         zfill_twin={zfill} straddle_twin={straddle} parent={parent:?} parent_why={parent_why:?} \
         components=[{}] — ticked here; without this net bevy_pbr material.rs:1061 panics",
        components.join(", ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    type Mat = StandardMaterial;

    /// A stand-in for bevy's `check_entities_needing_specialization`: lists what it sees changed.
    #[allow(clippy::type_complexity)]
    fn early_check(
        q: Query<Entity, (With<MeshMaterial3d<Mat>>, Or<(Changed<Mesh3d>, Changed<MeshMaterial3d<Mat>>)>)>,
        mut needs: ResMut<EntitiesNeedingSpecialization<Mat>>,
    ) {
        needs.entities.clear();
        needs.entities.extend(q.iter());
    }

    #[derive(Resource, Default)]
    struct LateSpawn(bool);

    /// Spawns a bound mesh after the early check, as a `PostUpdate` twin spawner can.
    fn late_spawn(mut commands: Commands, mut once: ResMut<LateSpawn>) {
        if !once.0 {
            once.0 = true;
            commands.spawn((Mesh3d(Handle::default()), MeshMaterial3d::<Mat>(Handle::default())));
        }
    }

    fn app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<EntitiesNeedingSpecialization<Mat>>()
            .init_resource::<LateSpawn>()
            .add_systems(PostUpdate, (early_check, late_spawn).chain())
            .add_systems(Last, backfill::<Mat>);
        app
    }

    fn listed(app: &App) -> usize {
        app.world().resource::<EntitiesNeedingSpecialization<Mat>>().entities.len()
    }

    /// The late spawn is missing from the early list and present once `Last` ran; the next frame
    /// the early check lists it itself and the net adds no duplicate.
    #[test]
    fn a_binding_made_after_the_check_is_listed_by_last() {
        let mut app = app();
        app.update();
        assert_eq!(listed(&app), 1, "the late spawn is listed for this frame's extraction");
        app.update();
        assert_eq!(listed(&app), 1, "listed once, by the early check");
        app.update();
        assert_eq!(listed(&app), 0);
    }

    #[test]
    fn the_warning_rate_limit_keeps_the_first_and_every_500th() {
        assert!(logs(1) && logs(16) && !logs(17) && logs(500) && !logs(501) && logs(1000));
    }
}
