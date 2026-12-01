//! Parking hidden world submeshes: a model part hidden for [`PARK_AFTER_FRAMES`] puts its `Mesh3d`
//! down, leaving every Bevy per-`Mesh3d` sweep, and picks it up once its root is shown again.
//! This runs in `Update` on last frame's verdict, so a re-shown part draws a frame after its
//! election but its `Mesh3d` is back before specialization and the visibility check: inserted
//! after the visibility check on a visible entity, it trips Bevy's `specialize_material_meshes`
//! tick unwrap. Parts on a render layer of their own (a portrait booth's, whose bake window is
//! four frames) never park.

use std::any::TypeId;

use bevy::camera::visibility::VisibilityClass;
use bevy::ecs::world::EntityWorldMut;
use bevy::prelude::*;

use super::ModelPart;

/// Consecutive hidden frames before a part parks, half a second at 60 Hz, so a glance costs
/// nothing.
const PARK_AFTER_FRAMES: u16 = 30;

/// The mesh a parked part put down, restored verbatim on unpark.
#[derive(Component)]
pub struct ParkedMesh(pub Handle<Mesh>);

/// Consecutive frames this part has been hidden (its own or an ancestor's verdict).
#[derive(Component, Default)]
pub struct HiddenFrames(pub u16);

/// MONKEY (farres, perf step 3 A2): the event-driven parker's queue. A part whose propagated
/// verdict turns hidden is stamped with [`HiddenSince`] and queued for the frame it may park; the
/// per-frame cost is the parts whose verdict changed plus the due queue entries, not every
/// resident `ModelPart` (the old sweep fetched five components of each, every frame).
#[derive(Resource, Default)]
pub struct ParkQueue {
    /// Frames this system has run; the clock the deadlines use.
    frame: u32,
    /// `(part, hide stamp)` in stamp order (stamps only grow, so a deque stays sorted).
    due: std::collections::VecDeque<(Entity, u32)>,
}

impl ParkQueue {
    /// Queued entries (tests and the census).
    pub fn len(&self) -> usize {
        self.due.len()
    }
}

/// The frame (of [`ParkQueue`]'s clock) the part's verdict last turned hidden. Kept, never removed,
/// so a toggling part costs no archetype move after its first hide; a queue entry whose stamp no
/// longer matches is stale and dropped.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct HiddenSince(pub u32);

/// `WOW_PERF_PARK_EVENTS=0` restores [`park_hidden_parts`]'s per-frame sweep.
pub(super) fn events_enabled() -> bool {
    crate::perf_switch::enabled("WOW_PERF_PARK_EVENTS")
}

/// The event-driven parker: same verdicts as [`park_hidden_parts`] (a part hidden for
/// [`PARK_AFTER_FRAMES`] consecutive runs parks; a shown part unparks on the run it is seen shown).
#[allow(clippy::type_complexity)]
pub(super) fn park_hidden_parts_events(
    mut commands: Commands,
    mut queue: ResMut<ParkQueue>,
    changed: Query<
        (
            Entity,
            &InheritedVisibility,
            Option<&ParkedMesh>,
            Option<&HiddenSince>,
        ),
        (
            With<ModelPart>,
            Without<bevy::camera::visibility::RenderLayers>,
            Changed<InheritedVisibility>,
        ),
    >,
    due: Query<
        (&InheritedVisibility, &HiddenSince, Option<&Mesh3d>),
        (
            With<ModelPart>,
            Without<bevy::camera::visibility::RenderLayers>,
            Without<ParkedMesh>,
        ),
    >,
) {
    queue.frame = queue.frame.wrapping_add(1);
    let now = queue.frame;
    for (entity, inherited, parked, since) in &changed {
        if inherited.get() {
            if let Some(parked) = parked {
                commands
                    .entity(entity)
                    .insert(Mesh3d(parked.0.clone()))
                    .remove::<ParkedMesh>()
                    .queue(dedup_visibility_class);
            }
            continue;
        }
        if since.is_some_and(|s| s.0 == now) {
            continue;
        }
        commands.entity(entity).insert(HiddenSince(now));
        queue.due.push_back((entity, now));
    }
    // The old sweep counted the first hidden run as 1 and parked on run PARK_AFTER_FRAMES: a part
    // stamped on run `s` parks on run `s + PARK_AFTER_FRAMES - 1`.
    while let Some(&(entity, stamp)) = queue.due.front() {
        if now.wrapping_sub(stamp) < u32::from(PARK_AFTER_FRAMES) - 1 {
            break;
        }
        queue.due.pop_front();
        let Ok((inherited, since, mesh)) = due.get(entity) else {
            continue; // despawned, already parked, or moved onto a render layer
        };
        if since.0 != stamp || inherited.get() {
            continue; // shown (and maybe hidden again: a newer entry owns it) since the stamp
        }
        if let Some(mesh) = mesh {
            commands
                .entity(entity)
                .insert(ParkedMesh(mesh.0.clone()))
                .remove::<Mesh3d>();
        }
    }
}

/// Counts hidden frames, parks the long-hidden and unparks the shown, by last `PostUpdate`'s
/// propagated `InheritedVisibility`. The pre-farres sweep, kept behind `WOW_PERF_PARK_EVENTS=0`.
#[allow(clippy::type_complexity)]
pub(super) fn park_hidden_parts(
    mut commands: Commands,
    mut parts: Query<
        (
            Entity,
            &InheritedVisibility,
            Option<&mut HiddenFrames>,
            Option<&Mesh3d>,
            Option<&ParkedMesh>,
        ),
        (
            With<ModelPart>,
            Without<bevy::camera::visibility::RenderLayers>,
        ),
    >,
) {
    for (entity, inherited, frames, mesh, parked) in &mut parts {
        if inherited.get() {
            if let Some(parked) = parked {
                commands
                    .entity(entity)
                    .insert(Mesh3d(parked.0.clone()))
                    .remove::<ParkedMesh>()
                    // Bevy's `Mesh3d` add hook pushes a `VisibilityClass` entry on every re-add
                    // and `check_visibility` queues an entity once per entry, so each cycle would
                    // draw the part once more; dedup after the hook has run.
                    .queue(dedup_visibility_class);
            }
            if let Some(mut f) = frames {
                if f.0 != 0 {
                    f.0 = 0;
                }
            }
            continue;
        }
        let Some(mut frames) = frames else {
            commands.entity(entity).insert(HiddenFrames(1));
            continue;
        };
        frames.0 = frames.0.saturating_add(1);
        if frames.0 == PARK_AFTER_FRAMES {
            if let Some(mesh) = mesh {
                commands
                    .entity(entity)
                    .insert(ParkedMesh(mesh.0.clone()))
                    .remove::<Mesh3d>();
            }
        }
    }
}

/// Leaves one entry per class in an entity's [`VisibilityClass`].
fn dedup_visibility_class(mut e: EntityWorldMut) {
    if let Some(mut class) = e.get_mut::<VisibilityClass>() {
        let mut seen: Vec<TypeId> = Vec::with_capacity(class.len());
        class.retain(|t| {
            if seen.contains(t) {
                false
            } else {
                seen.push(*t);
                true
            }
        });
    }
}

/// `WOW_NO_MESH_PARK=1` turns parking off.
pub(super) fn enabled() -> bool {
    std::env::var_os("WOW_NO_MESH_PARK").is_none()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world() -> (World, Entity) {
        let mut w = World::new();
        let e = w
            .spawn((
                ModelPart {
                    kind: super::super::ModelKind::Doodad,
                    blend: benilla_formats::ModelBlend::Opaque,
                },
                Mesh3d(Handle::default()),
                InheritedVisibility::HIDDEN,
            ))
            .id();
        (w, e)
    }

    fn run(w: &mut World, n: usize) {
        let mut sys = IntoSystem::into_system(park_hidden_parts);
        sys.initialize(w);
        for _ in 0..n {
            sys.run((), w).unwrap();
            sys.apply_deferred(w);
        }
    }

    #[test]
    fn a_part_parks_after_the_hysteresis_and_unparks_when_shown() {
        let (mut w, e) = world();
        run(&mut w, PARK_AFTER_FRAMES as usize - 1);
        assert!(w.entity(e).contains::<Mesh3d>(), "not yet");
        run(&mut w, 1);
        assert!(!w.entity(e).contains::<Mesh3d>(), "parked");
        assert!(w.entity(e).contains::<ParkedMesh>());
        w.entity_mut(e).insert(InheritedVisibility::VISIBLE);
        run(&mut w, 1);
        assert!(
            w.entity(e).contains::<Mesh3d>(),
            "unparked on the shown frame"
        );
        assert!(!w.entity(e).contains::<ParkedMesh>());
        assert_eq!(w.entity(e).get::<HiddenFrames>().unwrap().0, 0);
    }

    /// The world registers the `Mesh3d` hook and required component as Bevy's plugin does.
    #[test]
    fn an_unparked_part_keeps_one_visibility_class_entry() {
        let mut w = World::new();
        w.register_required_components::<Mesh3d, VisibilityClass>();
        w.register_component_hooks::<Mesh3d>()
            .on_add(bevy::camera::visibility::add_visibility_class::<Mesh3d>);
        let e = w
            .spawn((
                ModelPart {
                    kind: super::super::ModelKind::Doodad,
                    blend: benilla_formats::ModelBlend::Blend,
                },
                Mesh3d(Handle::default()),
                InheritedVisibility::HIDDEN,
            ))
            .id();
        assert_eq!(w.entity(e).get::<VisibilityClass>().unwrap().len(), 1);
        run(&mut w, PARK_AFTER_FRAMES as usize);
        assert!(!w.entity(e).contains::<Mesh3d>(), "parked");
        w.entity_mut(e).insert(InheritedVisibility::VISIBLE);
        run(&mut w, 1);
        assert!(w.entity(e).contains::<Mesh3d>(), "unparked");
        assert_eq!(
            w.entity(e).get::<VisibilityClass>().unwrap().len(),
            1,
            "the re-added Mesh3d's hook pushed a second class entry — the part draws twice"
        );
    }

    /// One event-parker system kept across runs, as the schedule keeps it (a fresh system would
    /// see every part as changed).
    struct Events(Box<dyn System<In = (), Out = ()>>);

    impl Events {
        fn new(w: &mut World) -> Self {
            if !w.contains_resource::<ParkQueue>() {
                w.init_resource::<ParkQueue>();
            }
            let mut sys = IntoSystem::into_system(park_hidden_parts_events);
            sys.initialize(w);
            Self(Box::new(sys))
        }
        fn run(&mut self, w: &mut World, n: usize) {
            for _ in 0..n {
                self.0.run((), w).unwrap();
                self.0.apply_deferred(w);
            }
        }
    }

    /// Runs both parkers over the same visibility script and asserts they park on the same runs.
    #[test]
    fn the_event_parker_matches_the_sweep_run_for_run() {
        // hidden 40, shown 3, hidden 12, shown 1, hidden 35
        let script: Vec<bool> = std::iter::repeat_n(false, 40)
            .chain(std::iter::repeat_n(true, 3))
            .chain(std::iter::repeat_n(false, 12))
            .chain(std::iter::repeat_n(true, 1))
            .chain(std::iter::repeat_n(false, 35))
            .collect();
        let (mut a, ea) = world();
        let (mut b, eb) = world();
        b.init_resource::<ParkQueue>();
        let mut sa = IntoSystem::into_system(park_hidden_parts);
        sa.initialize(&mut a);
        let mut sb = IntoSystem::into_system(park_hidden_parts_events);
        sb.initialize(&mut b);
        for (i, &shown) in script.iter().enumerate() {
            let v = if shown {
                InheritedVisibility::VISIBLE
            } else {
                InheritedVisibility::HIDDEN
            };
            // Only write on a change, as Bevy's propagation does.
            if a.entity(ea).get::<InheritedVisibility>().unwrap().get() != shown {
                a.entity_mut(ea).insert(v);
                b.entity_mut(eb).insert(v);
            }
            sa.run((), &mut a).unwrap();
            sa.apply_deferred(&mut a);
            sb.run((), &mut b).unwrap();
            sb.apply_deferred(&mut b);
            assert_eq!(
                a.entity(ea).contains::<Mesh3d>(),
                b.entity(eb).contains::<Mesh3d>(),
                "run {i}: sweep and event parker disagree"
            );
        }
        assert!(!b.entity(eb).contains::<Mesh3d>(), "parked at the end");
        assert!(
            b.resource::<ParkQueue>().len() <= 1,
            "stale entries drained"
        );
    }

    #[test]
    fn the_event_parker_parks_and_unparks() {
        let (mut w, e) = world();
        let mut ev = Events::new(&mut w);
        ev.run(&mut w, PARK_AFTER_FRAMES as usize - 1);
        assert!(w.entity(e).contains::<Mesh3d>(), "not yet");
        ev.run(&mut w, 1);
        assert!(!w.entity(e).contains::<Mesh3d>(), "parked");
        w.entity_mut(e).insert(InheritedVisibility::VISIBLE);
        ev.run(&mut w, 1);
        assert!(w.entity(e).contains::<Mesh3d>(), "unparked");
        assert!(!w.entity(e).contains::<ParkedMesh>());
        assert_eq!(w.resource::<ParkQueue>().len(), 0);
    }

    #[test]
    fn the_event_parker_skips_a_despawned_part() {
        let (mut w, e) = world();
        let mut ev = Events::new(&mut w);
        ev.run(&mut w, 1);
        w.despawn(e);
        ev.run(&mut w, PARK_AFTER_FRAMES as usize);
        assert_eq!(w.resource::<ParkQueue>().len(), 0);
    }

    #[test]
    fn a_glance_never_parks() {
        let (mut w, e) = world();
        run(&mut w, 10);
        w.entity_mut(e).insert(InheritedVisibility::VISIBLE);
        run(&mut w, 1);
        w.entity_mut(e).insert(InheritedVisibility::HIDDEN);
        run(&mut w, 10);
        assert!(w.entity(e).contains::<Mesh3d>(), "the count restarted");
    }
}
