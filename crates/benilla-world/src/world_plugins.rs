//! [`WorldPlugins`]: the world engine as one plugin group, instruments left to the program. The
//! order is the client's own, so the client and `benilla-worldview` stay diffable.

use avian3d::prelude::*;
use bevy::app::PluginGroupBuilder;
use bevy::prelude::*;

use benilla_assets::materials::{TerrainMaterial, WowModelMaterial};

/// The engine in one group; nothing in it may reach for a server, a player or a UI.
pub struct WorldPlugins;

impl PluginGroup for WorldPlugins {
    fn build(self) -> PluginGroupBuilder {
        PluginGroupBuilder::start::<Self>()
            // The engine's WGSL first: every material below specializes against it, and an
            // unregistered shader fails silently.
            .add(crate::shaders::plugin)
            .add(MaterialPlugin::<TerrainMaterial>::default())
            .add(MaterialPlugin::<WowModelMaterial>::default())
            // MONKEY (bbcrash): a mesh or material bound after bevy's PostUpdate
            // specialization check but drawn the same frame still gets its tick (else
            // `material.rs:1061` panics); StandardMaterial is bevy's own PbrPlugin lane.
            .add(crate::spec_backfill::SpecBackfillPlugin::<TerrainMaterial>::default())
            .add(crate::spec_backfill::SpecBackfillPlugin::<WowModelMaterial>::default())
            .add(crate::spec_backfill::SpecBackfillPlugin::<StandardMaterial>::default())
            // Physics (avian3d): colliders, their BVH and the shape-casts of controller and picker.
            .add_group(PhysicsPlugins::default())
            // No contact pipeline: nothing reads a contact (the player is a shape-cast controller,
            // units carry no colliders), and trimesh pairs against terrain tiles cost whole ticks.
            // The collider BVH the shape-casts ride is `ColliderTreePlugin`'s, kept.
            .disable::<BvhBroadPhasePlugin>()
            // No dynamics either: the world has no dynamic bodies, joints or force consumers, only
            // static colliders and kinematic transports that write `Position` directly, and no
            // `TransformInterpolation` user. Re-enable when a dynamic body enters the world.
            .disable::<ForcePlugin>()
            .disable::<MassPropertyPlugin>()
            .disable::<NarrowPhasePlugin<Collider>>()
            .disable::<JointPlugin>()
            .disable::<PhysicsInterpolationPlugin>()
            // `SolverSchedulePlugin` stays: it owns the step sets every kept system orders on.
            .disable::<SolverBodyPlugin>()
            .disable::<IntegratorPlugin>()
            .disable::<SolverPlugin>()
            .disable::<XpbdSolverPlugin>()
            .disable::<CcdPlugin>()
            .disable::<IslandPlugin>()
            .disable::<IslandSleepingPlugin>()
            .disable::<avian3d::dynamics::solver::joint_graph::JointGraphPlugin<FixedJoint>>()
            .disable::<avian3d::dynamics::solver::joint_graph::JointGraphPlugin<RevoluteJoint>>()
            .disable::<avian3d::dynamics::solver::joint_graph::JointGraphPlugin<PrismaticJoint>>()
            .disable::<avian3d::dynamics::solver::joint_graph::JointGraphPlugin<DistanceJoint>>()
            .disable::<avian3d::dynamics::solver::joint_graph::JointGraphPlugin<SphericalJoint>>()
            .add(WorldFoundation)
            // The per-frame transition order (Input → Stream → Present) by which the loading
            // screen covers a teleport the frame it happens.
            .add(crate::schedule::SchedulePlugin)
            // M2 billboard cards (glow halos, chains), faced to the camera each frame.
            .add(crate::billboard::BillboardPlugin)
            // The ground-fx decal lane, which orders itself on the billboard place set.
            .add(crate::ground_fx::plugin)
            .add(crate::frame_pace::plugin)
            // The skin palette: every rig's joint matrices, skinned in `wow_model.wgsl` in place of
            // Bevy's `SkinnedMesh`.
            .add(crate::rig_palette::plugin)
            // The rig machinery the palette reads: pose evaluation, composition and the global
            // sequences; the game decides which clip plays.
            .add(crate::rig_anim::plugin)
            // The per-instance body tint (a state kit's CharProc-1 colour), on the palette's slot.
            .add(crate::instance_tint::plugin)
            .add(crate::instance_surface::plugin) // MONKEY: zero-default surface slot table.
            .add(crate::instance_snow::plugin) // MONKEY (snow body): zero-default snow slot table.
            // The mat-anim table: each frame's UV and tint samples, so no material is mutated.
            .add(crate::mat_anim_table::plugin)
            // The M2 render lane: render alpha, water far-side twins and depth-prime twins.
            .add(crate::model_fade::plugin)
            .add(crate::model_render::plugin)
            .add(crate::zfill::plugin)
            // The straddle split, beside the two lanes it composes with.
            .add(crate::straddle::plugin)
            // Within-map art residency: the dedup caches expire by distance.
            .add(crate::art_scope::ArtScopePlugin)
            // Opens the patch chain (`AssetSet::Open`), which every other startup runs after.
            .add(crate::assets::AssetPlugin)
            // Map.dbc and the current map, keyed off by the streamers, loading screen and lighting.
            .add(crate::world_map::WorldMapPlugin)
            .add(crate::lighting::LightingPlugin)
            // Sky dome: the Light.dbc gradient backdrop (camera-centred), driven by the lighting.
            // MONKEY (sky): before the sky, whose dome imports its WGSL library.
            .add(crate::sky_fx::SkyFxPlugin)
            .add(crate::sky::SkyPlugin)
            // The WMO skybox, after `SkyPlugin`, whose dome it stands down.
            .add(crate::skybox::SkyboxPlugin)
            // Clouds: the reference's procedural field, glare occlusion and the visible layer.
            .add(crate::clouds::CloudsPlugin)
            // Weather (`SMSG_WEATHER`): the storm light blend and precipitation.
            .add(crate::weather::WeatherPlugin)
            // MONKEY (ambient): zone/game-clock ambience (fog, ash, dust, leaves, aurora).
            .add(crate::ambient::AmbientPlugin)
            // MONKEY (wind): one weather-fed field shared by foliage and future water/cloud lanes.
            .add(crate::wind::WindPlugin)
            // MONKEY (snow cover): fresh snow settling on up-facing ground (MonkeyFrame `snow`).
            .add(crate::snow_cover::SnowCoverPlugin)
            // The sun disc and glow halo (`CSky::Render`).
            .add(crate::sun::SunPlugin)
            // The interior classifier: M2 entities in a WMO room lit off its baked floor colour.
            .add(crate::interior::InteriorPlugin)
            .add(crate::entity_shade::EntityShadePlugin)
            // The world camera's pose, published before the viewer authorities below read it.
            .add(crate::view::ViewPlugin)
            // The WMO portal PVS: groups reachable from the camera's, applied by `model_render`.
            .add(crate::wmo_portal::WmoPortalPlugin)
            // From inside a building, the exterior draws only through the flood's portal windows.
            .add(crate::exterior_cull::ExteriorCullPlugin)
            // Doodad animation: placed M2s loop their first and global sequences while drawn.
            .add(crate::doodad_anim::DoodadAnimPlugin)
            // Ground clutter: the catalog and per-chunk build; the active streamer scatters.
            .add(crate::clutter::ClutterPlugin)
            // Distant low-detail terrain (WDL): the fogged horizon hills beyond the streamed tiles.
            .add(crate::wdl::WdlPlugin)
            // MONKEY (far silhouettes): big WMO bounds beyond farclip as fog-flat boxes.
            .add(crate::far_silhouette::FarSilhouettePlugin)
            // Liquid: animated lake/river/ocean water surfaces (MCLQ), spawned with their tile.
            .add(crate::liquid::LiquidPlugin)
            .add(crate::particles::ParticlePlugin)
            // Water foam decals (`CWater0Ripple`): wake, ring and step-in splash.
            .add(crate::water_fx::WaterFxPlugin)
            .add(crate::ffx_glow::FfxGlowPlugin)
            .add(crate::ribbons::RibbonPlugin)
            // Stuck-modifier reconciliation: macOS system shortcuts (⇧⌘5) swallow modifier
            // releases without a focus loss, wedging every bare-key binding.
            .add(crate::modkeys::ModKeysPlugin)
            // Off macOS: a named key the keyboard layout moved (`caps:escape`) acts as that key.
            .add(crate::layout_keys::LayoutKeysPlugin)
            // Terrain streaming (`AdtTile` through the `AssetServer`): tiles with their doodads,
            // WMOs, liquid and clutter.
            .add(crate::terrain_stream::TerrainPlugin)
    }
}

/// The engine's bare settings, after `PhysicsPlugins`: [`SubstepCount`] overwrites its default.
struct WorldFoundation;

/// MONKEY (r19 F4): avian's collider-tree optimization runs in place. Avian joins its
/// optimization tasks in the same physics step; with no contact solver to overlap, that only
/// clones the BVH and waits behind streamed trimesh builds on the shared async pool (a 317 ms
/// stall in Naxxramas). Its adaptive optimization stays.
fn monkey_query_tree_optimization() -> avian3d::collider_tree::ColliderTreeOptimization {
    avian3d::collider_tree::ColliderTreeOptimization {
        use_async_tasks: false,
        ..default()
    }
}

impl Plugin for WorldFoundation {
    fn build(&self, app: &mut App) {
        // One solver substep, not avian's 6: with no dynamic bodies, kinematic motion is exact at
        // any count. Revisit when a dynamic body enters the world.
        app.insert_resource(SubstepCount(1))
            .insert_resource(monkey_query_tree_optimization())
            // WoW's 19.29 yd/s² gravity for avian's 9.81; a feel knob, not a fidelity target.
            .insert_resource(Gravity(Vec3::NEG_Y * 19.291_105))
            // The view distance (`farclip`), one source for the far wall and the per-object cull.
            .init_resource::<crate::view::ViewDistance>()
            // `gxMultisample`, read once at the camera's spawn, as the reference latches it.
            .init_resource::<crate::view::MsaaSetting>()
            .init_resource::<crate::view::MsaaFormats>()
            // The texture filter (`trilinear`, `anisotropic`), read once at the CVar load: the
            // reference applies it on restart.
            .init_resource::<benilla_assets::TexFilterSetting>()
            // Its clamp to what this GPU accepts, in `finish()`, between the adapter and `Startup`.
            .add_plugins(crate::view::MsaaSupportPlugin)
            // The viewer's body, empty in a program with no avatar.
            .init_resource::<crate::view::Viewer>()
            // The dev state, whose defaults are the player's; the debug panel only edits it.
            .init_resource::<crate::dev_state::DebugState>()
            .add_systems(Last, crate::dev_state::count_still_inputs)
            // The collider-set stamp cached collision answers are dated by; a removal is stamped in
            // `First`, before any consumer.
            .init_resource::<crate::collision::ColliderEpoch>()
            .init_resource::<crate::collision::MoverTraceExclusions>()
            .add_systems(First, crate::collision::track_collider_removals);
        // No pre-step transform propagation: movers write `Position`/`Rotation` directly, so a
        // second whole-world sweep buys nothing; an opening door's hull reaches physics a frame
        // late. `WOW_PHYS_PREPROP=1` restores avian's default.
        if std::env::var_os("WOW_PHYS_PREPROP").is_none() {
            app.insert_resource(avian3d::physics_transform::PhysicsTransformConfig {
                propagate_before_physics: false,
                ..Default::default()
            });
        }
        // `WOW_PHYS_HZ=<hz>`: the fixed loop's rate, a measurement lever and never a setting (at
        // 8 Hz streamed colliders reach the spatial trees up to 125 ms late).
        if let Some(hz) = std::env::var("WOW_PHYS_HZ")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
        {
            app.insert_resource(bevy::time::Time::<bevy::time::Fixed>::from_hz(hz));
        }
        // MONKEY (perf 1113): cap the fixed loop's catch-up (`fixed_step_cap`).
        fixed_step_cap::plugin(app);
        // Static transform tracking always on: movers are 1–3% of the world, so the adaptive
        // check's two full scans a frame could only ever conclude "track".
        app.insert_resource(bevy::transform::systems::StaticTransformOptimizations::enabled());
        // The retained static-world pass; `WOW_STATIC_GX=0` opts out, registering nothing.
        app.add_plugins(crate::static_gx::StaticGxPlugin);
        // `WOW_MERGE_CENSUS=1`: the merge census printer.
        if crate::static_merge::census_enabled() {
            app.add_systems(bevy::app::Update, crate::static_merge::log_merge_census);
        }
        // `WOW_UPLOAD_BUDGET=<MB>`: cap the per-frame GPU upload of meshes and images (bevy's
        // `RenderAssetBytesPerFrame`, unlimited by default), a measurement lever.
        if let Some(mb) = std::env::var("WOW_UPLOAD_BUDGET")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            app.insert_resource(bevy::render::render_asset::RenderAssetBytesPerFrame::new(
                mb * 1024 * 1024,
            ));
        }
        // Direct draws on every camera: Bevy's indirect lane is a per-draw encode loop on Metal
        // (no MULTI_DRAW_INDIRECT) plus GPU preprocessing; `WOW_INDIRECT=1` restores it. A
        // required component, as `NoIndirectDrawing` must ride a camera's spawn: the work-item
        // buffers latch the first time a view is seen, and a later insert panics in wgpu.
        if std::env::var_os("WOW_INDIRECT").is_none() {
            app.register_required_components::<bevy::camera::Camera, bevy::render::view::NoIndirectDrawing>();
        }
    }
}

/// MONKEY (perf 1113): at most [`MAX_STEPS`](fixed_step_cap::MAX_STEPS) fixed steps per frame.
///
/// Bevy runs as many `FixedMain` passes as the frame's delta owes (64 Hz by default), so a 45 ms
/// frame runs avian three times, which makes the next frame slower still. Nothing here needs the
/// catch-up: the only `Fixed*` work is avian's collider/BVH refresh (no dynamic bodies, no
/// solver: see `WorldPlugins`), and movers write `Position` in `Update`, so a second pass in one
/// frame re-indexes the same poses. Frames up to two steps long (~31 ms) are unchanged.
///
/// The excess is dropped from the inside: the cap-th pass of a frame (`FixedFirst`) discards the
/// overstep's whole steps and keeps its fraction, so `overstep_fraction` stays continuous.
/// `WOW_PHYS_MAX_STEPS=<n>` (0 = uncapped) is the measurement lever.
pub(crate) mod fixed_step_cap {
    use std::time::Duration;

    use bevy::app::{RunFixedMainLoop, RunFixedMainLoopSystems};
    use bevy::prelude::*;

    /// The default cap: two passes absorb a 60 Hz frame against the 64 Hz loop with room to spare.
    pub(crate) const MAX_STEPS: u32 = 2;

    #[derive(Resource, Debug, Clone, Copy)]
    pub(crate) struct FixedStepCap {
        /// Passes allowed per frame; 0 is uncapped.
        pub(crate) max: u32,
        /// Passes run so far this frame.
        ran: u32,
    }

    impl FixedStepCap {
        pub(crate) fn new(max: u32) -> Self {
            Self { max, ran: 0 }
        }
    }

    pub(crate) fn plugin(app: &mut App) {
        let max = std::env::var("WOW_PHYS_MAX_STEPS")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(MAX_STEPS);
        app.insert_resource(FixedStepCap::new(max))
            .add_systems(
                RunFixedMainLoop,
                reset_count.in_set(RunFixedMainLoopSystems::BeforeFixedMainLoop),
            )
            .add_systems(FixedFirst, cap_overstep);
    }

    fn reset_count(mut cap: ResMut<FixedStepCap>) {
        cap.ran = 0;
    }

    /// The whole steps of `overstep`, which [`cap_overstep`] discards once the cap is reached; the
    /// sub-step fraction stays.
    pub(crate) fn excess(overstep: Duration, timestep: Duration) -> Duration {
        let ts = timestep.as_nanos();
        if ts == 0 {
            return Duration::ZERO;
        }
        let keep = overstep.as_nanos() % ts;
        overstep - Duration::from_nanos(keep as u64)
    }

    fn cap_overstep(mut cap: ResMut<FixedStepCap>, mut fixed: ResMut<Time<Fixed>>) {
        cap.ran += 1;
        if cap.max == 0 || cap.ran < cap.max {
            return;
        }
        let drop = excess(fixed.overstep(), fixed.timestep());
        if !drop.is_zero() {
            fixed.discard_overstep(drop);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::ecs::system::RunSystemOnce;

    /// MONKEY (perf 1113): a 100 ms frame runs two fixed passes, not six; 16 and 30 ms frames are
    /// untouched; the sub-step fraction carries over; 0 is uncapped.
    #[test]
    fn fixed_steps_per_frame_are_capped() {
        use std::time::Duration;

        #[derive(Resource, Default)]
        struct Passes(u32);

        fn run_frame(app: &mut App, ms: u64) -> u32 {
            app.world_mut().resource_mut::<Passes>().0 = 0;
            app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
                Duration::from_millis(ms),
            ));
            app.update();
            app.world().resource::<Passes>().0
        }

        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Passes>()
            .add_systems(FixedUpdate, |mut p: ResMut<Passes>| p.0 += 1);
        fixed_step_cap::plugin(&mut app);
        app.insert_resource(fixed_step_cap::FixedStepCap::new(2));
        run_frame(&mut app, 0);
        run_frame(&mut app, 0);
        let ts = app.world().resource::<Time<Fixed>>().timestep();
        assert_eq!(ts, Duration::from_micros(15_625), "bevy's 64 Hz default");

        assert_eq!(run_frame(&mut app, 100), 2, "a slow frame is capped at two passes");
        let over = app.world().resource::<Time<Fixed>>().overstep();
        assert!(over < ts, "only the sub-step fraction is kept: {over:?}");

        let mut total = 0;
        for _ in 0..64 {
            let n = run_frame(&mut app, 16);
            assert!(n <= 2, "a 16 ms frame owes one pass, two on a phase wrap");
            total += n;
        }
        assert!((64..=66).contains(&total), "16 ms x 64 is about 65 passes, got {total}");

        let n = run_frame(&mut app, 30);
        assert!((1..=2).contains(&n), "a 30 ms frame is not capped: {n}");

        app.insert_resource(fixed_step_cap::FixedStepCap::new(0));
        assert!(run_frame(&mut app, 100) >= 6, "0 is bevy's own catch-up");
    }

    #[test]
    fn excess_keeps_the_fraction() {
        use std::time::Duration;
        let ts = Duration::from_micros(15_625);
        assert_eq!(fixed_step_cap::excess(Duration::from_micros(5_000), ts), Duration::ZERO);
        assert_eq!(
            fixed_step_cap::excess(Duration::from_micros(40_000), ts),
            Duration::from_micros(31_250)
        );
    }

    fn ray_hit(app: &mut App, x: f32) -> Option<Entity> {
        app.world_mut()
            .run_system_once(move |spatial: SpatialQuery| {
                spatial
                    .cast_ray(
                        Vec3::new(x, 5.0, 0.0),
                        Dir3::NEG_Y,
                        10.0,
                        true,
                        &SpatialQueryFilter::default(),
                    )
                    .map(|hit| hit.entity)
            })
            .expect("ray query system")
    }

    #[test]
    fn synchronous_query_trees_track_streaming_and_movers_without_contact_pairs() {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            bevy::transform::TransformPlugin,
            bevy::asset::AssetPlugin::default(),
            bevy::scene::ScenePlugin,
        ))
        .add_plugins(
            PhysicsPlugins::new(PostUpdate)
                .build()
                .disable::<BvhBroadPhasePlugin>(),
        )
        .insert_resource(monkey_query_tree_optimization());
        app.init_asset::<Mesh>();
        app.finish();
        app.cleanup();

        let floor = app
            .world_mut()
            .spawn((
                RigidBody::Static,
                Collider::cuboid(2.0, 1.0, 2.0),
                Transform::default(),
            ))
            .id();
        let mover = app
            .world_mut()
            .spawn((
                RigidBody::Kinematic,
                Collider::cuboid(2.0, 1.0, 2.0),
                Transform::from_xyz(0.0, 0.75, 0.0),
            ))
            .id();
        app.update();
        app.update();
        assert_eq!(ray_hit(&mut app, 0.0), Some(mover));
        assert_eq!(
            app.world().resource::<ContactGraph>().active_pairs().len(),
            0
        );

        // Transports write Position directly. The next step must expose the new location and
        // retire the old one while preserving the static floor's query visibility.
        app.world_mut()
            .entity_mut(mover)
            .insert(Position(Vec3::new(4.0, 0.75, 0.0)));
        app.update();
        assert_eq!(ray_hit(&mut app, 0.0), Some(floor));
        assert_eq!(ray_hit(&mut app, 4.0), Some(mover));

        app.world_mut().despawn(mover);
        app.update();
        assert_eq!(ray_hit(&mut app, 4.0), None);
        assert_eq!(ray_hit(&mut app, 0.0), Some(floor));
        app.world_mut().despawn(floor);
        app.update();
        assert_eq!(ray_hit(&mut app, 0.0), None);
    }
}
