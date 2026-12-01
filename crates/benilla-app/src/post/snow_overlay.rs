//! MONKEY (blizzard): the blizzard's screen layer: soft snow streaks scrolling along the snow's
//! screen-space velocity (the gusting wind plus the fall) and a frosted vignette at the edges.
//! Strength is `WeatherState::snow_blizzard` (0 below grade ~0.65, under `weatherDensity 0` and
//! under `WOW_BLIZZARD=0`); off with the camera in any WMO interior. One full-screen pass on the
//! post chain ahead of bloom, no depth read; it is not even scheduled while the strength is 0.
//!
//! MONKEY (storms): the same pass draws the sandstorm's dust layer (mode 1): drifting dust veils
//! stretched along the sand wind, a fine flickering grain and a brown edge vignette, strength
//! `0.95·sand_storm + 0.18·sand_light` (0 under `WOW_STORMS=0`). Snow wins when both are live.

use super::bloom::BloomLabel;
use benilla_world::{
    lighting::WowLighting, view::WorldCamera, weather::WeatherState,
    wmo_portal::CameraInteriorClaim,
};
use bevy::{
    core_pipeline::{
        core_3d::graph::{Core3d, Node3d},
        FullscreenShader,
    },
    ecs::query::QueryItem,
    prelude::*,
    render::{
        diagnostic::RecordDiagnostics,
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        render_graph::{
            NodeRunError, RenderGraphContext, RenderGraphExt, RenderLabel, ViewNode, ViewNodeRunner,
        },
        render_resource::{binding_types::*, *},
        renderer::{RenderContext, RenderDevice, RenderQueue},
        view::ViewTarget,
        Render, RenderApp, RenderStartup, RenderSystems,
    },
};

pub(super) struct SnowOverlayPlugin;

#[derive(Component, Clone, Copy, PartialEq, ExtractComponent, ShaderType)]
struct SnowOverlayView {
    /// x = strength, y = time (s, wrapped), z = aspect (w/h), w = streak speed (uv/s).
    params: Vec4,
    /// xy = the snow's unit screen direction (uv space, y down); zw unused.
    dir: Vec4,
    /// The streak and frost colour (gamma space, the framebuffer is still gamma here).
    color: Vec4,
    /// MONKEY (storms): x = mode (0 snow, 1 sand); yzw unused.
    extra: Vec4,
}

/// Streaks and frost under this strength are not drawn at all.
const MIN_STRENGTH: f32 = 0.01;
/// The fall speed the streak direction assumes at full blizzard, yd/s (the flakes' ~10).
const FALL: f32 = 10.0;
/// MONKEY (storms): the dust layer's strength per heavy and per light sand.
const SAND_HEAVY_W: f32 = 0.95;
const SAND_LIGHT_W: f32 = 0.18;
/// MONKEY (storms): the dust tint the layer leans to from the fog colour (gamma).
const SAND_TINT: Vec3 = Vec3::new(0.70, 0.54, 0.36);

impl Plugin for SnowOverlayPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(ExtractComponentPlugin::<SnowOverlayView>::default())
            .add_systems(Last, update_views);
        if !app.is_plugin_added::<AssetPlugin>() {
            return;
        }
        let shader = app
            .world_mut()
            .resource_mut::<Assets<Shader>>()
            .add(Shader::from_wgsl(
                include_str!("snow_overlay.wgsl"),
                "post/snow_overlay.wgsl",
            ));
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .insert_resource(SnowShader(shader))
            .init_resource::<SpecializedRenderPipelines<SnowPipeline>>()
            .add_systems(RenderStartup, init_pipeline)
            .add_systems(
                Render,
                (
                    prepare_pipelines.in_set(RenderSystems::Prepare),
                    prepare_uniforms.in_set(RenderSystems::PrepareResources),
                ),
            )
            .add_render_graph_node::<ViewNodeRunner<SnowNode>>(Core3d, SnowLabel)
            .add_render_graph_edges(
                Core3d,
                (Node3d::StartMainPassPostProcessing, SnowLabel, BloomLabel),
            );
    }
}

fn update_views(
    mut commands: Commands,
    time: Res<Time<Real>>,
    weather: Option<Res<WeatherState>>,
    lighting: Res<WowLighting>,
    interior: Res<CameraInteriorClaim>,
    cameras: Query<
        (
            Entity,
            &Camera,
            &GlobalTransform,
            Option<&SnowOverlayView>,
        ),
        With<WorldCamera>,
    >,
) {
    let snow = weather.as_ref().map_or(0.0, |w| w.snow_blizzard);
    // MONKEY (storms): the sand layer when there is no blizzard.
    let sand = weather
        .as_ref()
        .map_or(0.0, |w| SAND_HEAVY_W * w.sand_storm + SAND_LIGHT_W * w.sand_light);
    let sand_mode = snow < MIN_STRENGTH && sand >= MIN_STRENGTH;
    let (strength, wind) = if sand_mode {
        (sand, weather.as_ref().map_or(Vec3::ZERO, |w| w.sand_wind))
    } else {
        (snow, weather.as_ref().map_or(Vec3::ZERO, |w| w.snow_wind))
    };
    for (entity, camera, transform, old) in &cameras {
        let size = camera.logical_viewport_size().unwrap_or(Vec2::ONE);
        if strength < MIN_STRENGTH || !camera.is_active || interior.0.is_some() || size.y <= 0.0 {
            if old.is_some() {
                commands.entity(entity).remove::<SnowOverlayView>();
            }
            continue;
        }
        // The snow's velocity across the view: the wind plus the fall, onto the camera plane. Sand
        // has no fall: a little sink keeps a calm frame's direction defined.
        let vel = if sand_mode {
            wind - Vec3::Y * 0.5
        } else {
            wind * 0.9 - Vec3::Y * (FALL * strength).max(2.0)
        };
        let right = transform.right().as_vec3();
        let up = transform.up().as_vec3();
        let screen = Vec2::new(vel.dot(right), -vel.dot(up));
        let dir = screen.try_normalize().unwrap_or(Vec2::Y);
        // About a tenth of the screen per second per 10 yd/s across the view.
        let speed = 0.02 + screen.length() * 0.012;
        // A cold white at the fog's brightness, never brighter than the scene's own light.
        let fog = Vec3::from_array(lighting.fog_color);
        let color = if sand_mode {
            // The dust at the fog's brightness, leaned to the tint.
            fog.lerp(SAND_TINT * (fog.max_element() / SAND_TINT.x), 0.5)
        } else {
            Vec3::splat(fog.max_element()).lerp(fog, 0.25).max(fog)
        };
        let next = SnowOverlayView {
            params: Vec4::new(
                strength.min(1.0),
                (time.elapsed_secs_f64() % 3600.0) as f32,
                size.x / size.y,
                speed,
            ),
            dir: dir.extend(0.0).extend(0.0),
            color: color.extend(1.0),
            extra: Vec4::new(if sand_mode { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0),
        };
        if old != Some(&next) {
            commands.entity(entity).insert(next);
        }
    }
}

#[derive(Resource)]
struct SnowShader(Handle<Shader>);

#[derive(Resource)]
struct SnowPipeline {
    layout: BindGroupLayoutDescriptor,
    shader: Handle<Shader>,
    fullscreen: FullscreenShader,
    sampler: Sampler,
}

#[derive(Component)]
struct SnowUniform(Buffer);

#[derive(Component)]
struct ViewSnowPipeline(CachedRenderPipelineId);

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
pub(super) struct SnowLabel; // MONKEY (storms): the rain lens orders after it

fn init_pipeline(
    mut commands: Commands,
    device: Res<RenderDevice>,
    shader: Res<SnowShader>,
    fullscreen: Res<FullscreenShader>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "post_snow_overlay_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                uniform_buffer::<SnowOverlayView>(false),
            ),
        ),
    );
    commands.insert_resource(SnowPipeline {
        layout,
        shader: shader.0.clone(),
        fullscreen: fullscreen.clone(),
        sampler: device.create_sampler(&SamplerDescriptor {
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            ..default()
        }),
    });
}

impl SpecializedRenderPipeline for SnowPipeline {
    type Key = TextureFormat;

    fn specialize(&self, format: Self::Key) -> RenderPipelineDescriptor {
        RenderPipelineDescriptor {
            label: Some("post_snow_overlay".into()),
            layout: vec![self.layout.clone()],
            vertex: self.fullscreen.to_vertex_state(),
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                shader_defs: vec![],
                entry_point: Some("fragment".into()),
                targets: vec![Some(ColorTargetState {
                    format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
            }),
            ..default()
        }
    }
}

fn prepare_pipelines(
    mut commands: Commands,
    cache: Res<PipelineCache>,
    pipeline: Res<SnowPipeline>,
    mut specialized: ResMut<SpecializedRenderPipelines<SnowPipeline>>,
    views: Query<(Entity, &ViewTarget), With<SnowOverlayView>>,
    all_views: Query<&ViewTarget, With<Camera3d>>,
) {
    // Warm every 3-D view's key, feature on or off, so the first blizzard never compiles live.
    for target in &all_views {
        specialized.specialize(&cache, &pipeline, target.main_texture_format());
    }
    for (entity, target) in &views {
        let id = specialized.specialize(&cache, &pipeline, target.main_texture_format());
        commands.entity(entity).insert(ViewSnowPipeline(id));
    }
}

fn prepare_uniforms(
    mut commands: Commands,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    views: Query<(Entity, &SnowOverlayView, Option<&SnowUniform>)>,
) {
    for (entity, view, uniform) in &views {
        let rows = [
            view.params.to_array(),
            view.dir.to_array(),
            view.color.to_array(),
            view.extra.to_array(),
        ];
        match uniform {
            Some(uniform) => queue.write_buffer(&uniform.0, 0, bytemuck::cast_slice(&rows)),
            None => {
                let buffer = device.create_buffer_with_data(&BufferInitDescriptor {
                    label: Some("post_snow_overlay_uniform"),
                    contents: bytemuck::cast_slice(&rows),
                    usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                });
                commands.entity(entity).insert(SnowUniform(buffer));
            }
        }
    }
}

#[derive(Default)]
struct SnowNode;

impl ViewNode for SnowNode {
    type ViewQuery = (
        &'static ViewTarget,
        // Gates the pass: the uniform outlives a disabled frame.
        &'static SnowOverlayView,
        &'static ViewSnowPipeline,
        &'static SnowUniform,
    );

    fn run<'w>(
        &self,
        _graph: &mut RenderGraphContext,
        context: &mut RenderContext<'w>,
        (target, _, id, uniform): QueryItem<'w, '_, Self::ViewQuery>,
        world: &'w World,
    ) -> Result<(), NodeRunError> {
        let cache = world.resource::<PipelineCache>();
        let settings = world.resource::<SnowPipeline>();
        let Some(pipeline) = cache.get_render_pipeline(id.0) else {
            return Ok(());
        };
        let out = target.post_process_write();
        let bind = context.render_device().create_bind_group(
            "post_snow_overlay",
            &cache.get_bind_group_layout(&settings.layout),
            &BindGroupEntries::sequential((
                out.source,
                &settings.sampler,
                uniform.0.as_entire_binding(),
            )),
        );
        let diagnostics = context.diagnostic_recorder();
        let mut pass = context
            .command_encoder()
            .begin_render_pass(&RenderPassDescriptor {
                label: Some("post_snow_overlay"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: out.destination,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations::default(),
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        let span = diagnostics.pass_span(&mut pass, "post_snow_overlay");
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
        span.end(&mut pass);
        Ok(())
    }
}
