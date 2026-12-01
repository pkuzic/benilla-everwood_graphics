//! MONKEY (storms): rain on the camera lens. Strength is `WeatherState::lens_rain` (the rain's
//! effect density outdoors, under open sky, eye dry; 0 under `WOW_STORMS=0`) weighted by the
//! camera pitch: looking up catches the most drops, looking down few. Off with the camera in any
//! WMO interior. One full-screen pass after the snow/dust layer, ahead of bloom, no depth read;
//! not scheduled while the strength is 0.

use super::bloom::BloomLabel;
use super::snow_overlay::SnowLabel;
use benilla_world::{view::WorldCamera, weather::WeatherState, wmo_portal::CameraInteriorClaim};
use bevy::{
    core_pipeline::{core_3d::graph::Core3d, FullscreenShader},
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

pub(super) struct RainLensPlugin;

#[derive(Component, Clone, Copy, PartialEq, ExtractComponent, ShaderType)]
struct RainLensView {
    /// x = strength, y = time (s, wrapped), z = aspect (w/h), w = refraction gain.
    params: Vec4,
    /// xy = texel size (uv); zw unused.
    texel: Vec4,
}

/// Under this strength the pass is not drawn.
const MIN_STRENGTH: f32 = 0.02;
/// Pitch weighting: `FLOOR + (1 − FLOOR)·smoothstep(PITCH_LO, PITCH_HI, forward.y)`.
const PITCH_FLOOR: f32 = 0.3;
const PITCH_LO: f32 = -0.35;
const PITCH_HI: f32 = 0.45;
/// The refraction offset gain.
const REFRACT: f32 = 1.0;

impl Plugin for RainLensPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(ExtractComponentPlugin::<RainLensView>::default())
            .add_systems(Last, update_views);
        if !app.is_plugin_added::<AssetPlugin>() {
            return;
        }
        let shader = app
            .world_mut()
            .resource_mut::<Assets<Shader>>()
            .add(Shader::from_wgsl(
                include_str!("rain_lens.wgsl"),
                "post/rain_lens.wgsl",
            ));
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .insert_resource(LensShader(shader))
            .init_resource::<SpecializedRenderPipelines<LensPipeline>>()
            .add_systems(RenderStartup, init_pipeline)
            .add_systems(
                Render,
                (
                    prepare_pipelines.in_set(RenderSystems::Prepare),
                    prepare_uniforms.in_set(RenderSystems::PrepareResources),
                ),
            )
            .add_render_graph_node::<ViewNodeRunner<LensNode>>(Core3d, LensLabel)
            .add_render_graph_edges(Core3d, (SnowLabel, LensLabel, BloomLabel));
    }
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn update_views(
    mut commands: Commands,
    time: Res<Time<Real>>,
    weather: Option<Res<WeatherState>>,
    interior: Res<CameraInteriorClaim>,
    cameras: Query<(Entity, &Camera, &GlobalTransform, Option<&RainLensView>), With<WorldCamera>>,
) {
    let rain = weather.as_ref().map_or(0.0, |w| w.lens_rain);
    for (entity, camera, transform, old) in &cameras {
        let size = camera.logical_viewport_size().unwrap_or(Vec2::ONE);
        let phys = camera.physical_viewport_size().unwrap_or(UVec2::ONE).max(UVec2::ONE);
        let pitch = PITCH_FLOOR
            + (1.0 - PITCH_FLOOR) * smoothstep(PITCH_LO, PITCH_HI, transform.forward().y);
        let strength = (rain * pitch).min(1.0);
        if strength < MIN_STRENGTH || !camera.is_active || interior.0.is_some() || size.y <= 0.0 {
            if old.is_some() {
                commands.entity(entity).remove::<RainLensView>();
            }
            continue;
        }
        let next = RainLensView {
            params: Vec4::new(
                strength,
                (time.elapsed_secs_f64() % 3600.0) as f32,
                size.x / size.y,
                REFRACT,
            ),
            texel: Vec4::new(1.0 / phys.x as f32, 1.0 / phys.y as f32, 0.0, 0.0),
        };
        if old != Some(&next) {
            commands.entity(entity).insert(next);
        }
    }
}

#[derive(Resource)]
struct LensShader(Handle<Shader>);

#[derive(Resource)]
struct LensPipeline {
    layout: BindGroupLayoutDescriptor,
    shader: Handle<Shader>,
    fullscreen: FullscreenShader,
    sampler: Sampler,
}

#[derive(Component)]
struct LensUniform(Buffer);

#[derive(Component)]
struct ViewLensPipeline(CachedRenderPipelineId);

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct LensLabel;

fn init_pipeline(
    mut commands: Commands,
    device: Res<RenderDevice>,
    shader: Res<LensShader>,
    fullscreen: Res<FullscreenShader>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "post_rain_lens_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                uniform_buffer::<RainLensView>(false),
            ),
        ),
    );
    commands.insert_resource(LensPipeline {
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

impl SpecializedRenderPipeline for LensPipeline {
    type Key = TextureFormat;

    fn specialize(&self, format: Self::Key) -> RenderPipelineDescriptor {
        RenderPipelineDescriptor {
            label: Some("post_rain_lens".into()),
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
    pipeline: Res<LensPipeline>,
    mut specialized: ResMut<SpecializedRenderPipelines<LensPipeline>>,
    views: Query<(Entity, &ViewTarget), With<RainLensView>>,
    all_views: Query<&ViewTarget, With<Camera3d>>,
) {
    // Warm every 3-D view's key so the first shower never compiles live.
    for target in &all_views {
        specialized.specialize(&cache, &pipeline, target.main_texture_format());
    }
    for (entity, target) in &views {
        let id = specialized.specialize(&cache, &pipeline, target.main_texture_format());
        commands.entity(entity).insert(ViewLensPipeline(id));
    }
}

fn prepare_uniforms(
    mut commands: Commands,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    views: Query<(Entity, &RainLensView, Option<&LensUniform>)>,
) {
    for (entity, view, uniform) in &views {
        let rows = [view.params.to_array(), view.texel.to_array()];
        match uniform {
            Some(uniform) => queue.write_buffer(&uniform.0, 0, bytemuck::cast_slice(&rows)),
            None => {
                let buffer = device.create_buffer_with_data(&BufferInitDescriptor {
                    label: Some("post_rain_lens_uniform"),
                    contents: bytemuck::cast_slice(&rows),
                    usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                });
                commands.entity(entity).insert(LensUniform(buffer));
            }
        }
    }
}

#[derive(Default)]
struct LensNode;

impl ViewNode for LensNode {
    type ViewQuery = (
        &'static ViewTarget,
        // Gates the pass: the uniform outlives a disabled frame.
        &'static RainLensView,
        &'static ViewLensPipeline,
        &'static LensUniform,
    );

    fn run<'w>(
        &self,
        _graph: &mut RenderGraphContext,
        context: &mut RenderContext<'w>,
        (target, _, id, uniform): QueryItem<'w, '_, Self::ViewQuery>,
        world: &'w World,
    ) -> Result<(), NodeRunError> {
        let cache = world.resource::<PipelineCache>();
        let settings = world.resource::<LensPipeline>();
        let Some(pipeline) = cache.get_render_pipeline(id.0) else {
            return Ok(());
        };
        let out = target.post_process_write();
        let bind = context.render_device().create_bind_group(
            "post_rain_lens",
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
                label: Some("post_rain_lens"),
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
        let span = diagnostics.pass_span(&mut pass, "post_rain_lens");
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
        span.end(&mut pass);
        Ok(())
    }
}
