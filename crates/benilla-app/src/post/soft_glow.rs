//! GFX (forever): the wide soft glow, cvar `softGlow` (0 Off / 1 Low / 2 High).
//!
//! WoW Forever's sunsets wrap the sun, the sky round it, sunlit sails and lanterns in a broad halo.
//! The HDR bloom ([`super::bloom`]) only takes the excess past 1.0 and blurs it a few pixels; this
//! pass soft-thresholds everything near white at quarter size, builds a 1/4 → 1/64 pyramid
//! (13-tap downsamples, tent upsamples summed back up) and adds the mean of the five levels over the
//! world view, after the bloom and before the colour grade, so the grade tints it.
//!
//! Off (the default) removes the view component: no texture, no pass, the frame byte-identical.
//! Cost: nine passes over ≤ 1/16 of the pixels, about 0.15-0.25 ms at 1440p on a mid-range card.
//! `WOW_SOFT_GLOW=0|1|2` overrides the cvar for a session (captures).

use super::bloom::BloomLabel;
use crate::video::VideoConfig;
use benilla_world::{ffx_glow::FfxGlowLabel, view::WorldCamera};
use bevy::{
    core_pipeline::{core_3d::graph::Core3d, FullscreenShader},
    ecs::query::QueryItem,
    prelude::*,
    render::{
        camera::ExtractedCamera,
        diagnostic::RecordDiagnostics,
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        render_graph::{
            NodeRunError, RenderGraphContext, RenderGraphExt, RenderLabel, ViewNode, ViewNodeRunner,
        },
        render_resource::{binding_types::*, *},
        renderer::{RenderContext, RenderDevice, RenderQueue},
        texture::{CachedTexture, TextureCache},
        view::ViewTarget,
        Render, RenderApp, RenderStartup, RenderSystems,
    },
};

pub(super) struct SoftGlowPlugin;

/// Pyramid levels: 1/4, 1/8, 1/16, 1/32, 1/64 of the view.
const LEVELS: usize = 5;

#[derive(Component, Clone, Copy, ExtractComponent)]
struct SoftGlowView {
    tier: u32,
}

/// `WOW_SOFT_GLOW=0|1|2`, read once; wins over the cvar for the session.
fn env_override() -> Option<u8> {
    static ENV: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| {
        std::env::var("WOW_SOFT_GLOW")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .map(|v| v.min(2))
    })
}

/// The tier's uniform: `[tier, gain, threshold, knee]`. Thresholds are in the scene's gamma units.
/// `WOW_SOFT_GLOW_TUNE=gain,threshold,knee` replaces the tier's three numbers for a session
/// (side-by-side tuning captures).
fn params(tier: u32) -> [f32; 4] {
    let base = match tier {
        1 => [1.0, 0.18, 0.86, 0.2],
        _ => [2.0, 0.28, 0.8, 0.25],
    };
    match tune_override() {
        Some([g, t, k]) => [base[0], g, t, k.max(0.01)],
        None => base,
    }
}

fn tune_override() -> Option<[f32; 3]> {
    static ENV: std::sync::OnceLock<Option<[f32; 3]>> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| {
        let v: Vec<f32> = std::env::var("WOW_SOFT_GLOW_TUNE")
            .ok()?
            .split(',')
            .filter_map(|x| x.trim().parse().ok())
            .collect();
        (v.len() == 3).then(|| [v[0], v[1], v[2]])
    })
}

impl Plugin for SoftGlowPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(ExtractComponentPlugin::<SoftGlowView>::default())
            .add_systems(Last, update_views);
        if !app.is_plugin_added::<AssetPlugin>() {
            return;
        }
        let shader = app
            .world_mut()
            .resource_mut::<Assets<Shader>>()
            .add(Shader::from_wgsl(
                include_str!("soft_glow.wgsl"),
                "post/soft_glow.wgsl",
            ));
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .insert_resource(SoftGlowShader(shader))
            .add_systems(RenderStartup, init_pipeline)
            .add_systems(
                Render,
                prepare_textures.in_set(RenderSystems::PrepareResources),
            )
            .add_render_graph_node::<ViewNodeRunner<SoftGlowNode>>(Core3d, SoftGlowLabel)
            .add_render_graph_edges(Core3d, (BloomLabel, SoftGlowLabel, FfxGlowLabel))
            .add_render_graph_edges(Core3d, (SoftGlowLabel, super::grading::GradeLabel));
    }
}

fn update_views(
    mut commands: Commands,
    video: Res<VideoConfig>,
    cameras: Query<(Entity, &Camera, Option<&SoftGlowView>), With<WorldCamera>>,
) {
    let tier = u32::from(env_override().unwrap_or(video.soft_glow).min(2));
    for (entity, camera, old) in &cameras {
        if tier == 0 || !camera.is_active {
            if old.is_some() {
                commands.entity(entity).remove::<SoftGlowView>();
            }
        } else if old.is_none_or(|old| old.tier != tier) {
            commands.entity(entity).insert(SoftGlowView { tier });
        }
    }
}

#[derive(Resource)]
struct SoftGlowShader(Handle<Shader>);

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
pub(super) struct SoftGlowLabel;

#[derive(Resource)]
struct SoftGlowPipelines {
    layout: BindGroupLayoutDescriptor,
    sampler: Sampler,
    extract: CachedRenderPipelineId,
    down: CachedRenderPipelineId,
    up: CachedRenderPipelineId,
    combine: CachedRenderPipelineId,
}

fn init_pipeline(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    fullscreen: Res<FullscreenShader>,
    shader: Res<SoftGlowShader>,
    pipeline_cache: Res<PipelineCache>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "post_soft_glow_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                texture_2d(TextureSampleType::Float { filterable: true }),
                uniform_buffer_sized(false, std::num::NonZeroU64::new(16)),
            ),
        ),
    );
    let sampler = render_device.create_sampler(&SamplerDescriptor {
        min_filter: FilterMode::Linear,
        mag_filter: FilterMode::Linear,
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        ..default()
    });
    let pipeline = |label: &'static str, entry: &'static str| RenderPipelineDescriptor {
        label: Some(label.into()),
        layout: vec![layout.clone()],
        vertex: fullscreen.to_vertex_state(),
        fragment: Some(FragmentState {
            shader: shader.0.clone(),
            shader_defs: vec![],
            entry_point: Some(entry.into()),
            targets: vec![Some(ColorTargetState {
                format: ViewTarget::TEXTURE_FORMAT_HDR,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
        }),
        ..default()
    };
    let extract =
        pipeline_cache.queue_render_pipeline(pipeline("post_soft_glow_extract", "fs_extract"));
    let down = pipeline_cache.queue_render_pipeline(pipeline("post_soft_glow_down", "fs_down"));
    let up = pipeline_cache.queue_render_pipeline(pipeline("post_soft_glow_up", "fs_up"));
    let combine =
        pipeline_cache.queue_render_pipeline(pipeline("post_soft_glow_combine", "fs_combine"));
    commands.insert_resource(SoftGlowPipelines {
        layout,
        sampler,
        extract,
        down,
        up,
        combine,
    });
}

/// `down[i]` = level i's bright pass / downsample (1/4 · 2^-i); `up[i]` = level i plus everything
/// below it (`up[LEVELS - 1]` is unused: the coarsest level is its own sum).
#[derive(Component)]
struct SoftGlowTextures {
    down: Vec<CachedTexture>,
    up: Vec<CachedTexture>,
    uniform: Buffer,
}

fn prepare_textures(
    mut commands: Commands,
    mut cache: ResMut<TextureCache>,
    render_device: Res<RenderDevice>,
    views: Query<(Entity, &ExtractedCamera, &SoftGlowView, Option<&SoftGlowTextures>)>,
) {
    for (entity, camera, _view, old) in &views {
        let Some(size) = camera.physical_viewport_size else {
            continue;
        };
        let mut texture = |label: &'static str, level: usize| {
            let div = 4u32 << level;
            cache.get(
                &render_device,
                TextureDescriptor {
                    label: Some(label),
                    size: Extent3d {
                        width: (size.x / div).max(2),
                        height: (size.y / div).max(2),
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: ViewTarget::TEXTURE_FORMAT_HDR,
                    usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            )
        };
        let down: Vec<CachedTexture> = (0..LEVELS)
            .map(|i| texture("post_soft_glow_down", i))
            .collect();
        let up: Vec<CachedTexture> = (0..LEVELS - 1)
            .map(|i| texture("post_soft_glow_up", i))
            .collect();
        // The cache hands the same textures back while the view size holds: keep the uniform.
        if old.is_some_and(|old| {
            old.down
                .iter()
                .chain(old.up.iter())
                .zip(down.iter().chain(up.iter()))
                .all(|(a, b)| a.texture.id() == b.texture.id())
        }) {
            continue;
        }
        let uniform = render_device.create_buffer(&BufferDescriptor {
            label: Some("post_soft_glow_uniform"),
            size: 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        commands
            .entity(entity)
            .insert(SoftGlowTextures { down, up, uniform });
    }
}

#[derive(Default)]
struct SoftGlowNode;

impl ViewNode for SoftGlowNode {
    type ViewQuery = (
        &'static ViewTarget,
        &'static SoftGlowView,
        &'static SoftGlowTextures,
    );

    fn run<'w>(
        &self,
        _graph: &mut RenderGraphContext,
        render_context: &mut RenderContext<'w>,
        (target, view, textures): QueryItem<'w, '_, Self::ViewQuery>,
        world: &'w World,
    ) -> Result<(), NodeRunError> {
        let pipelines = world.resource::<SoftGlowPipelines>();
        let cache = world.resource::<PipelineCache>();
        let (Some(extract), Some(down), Some(up), Some(combine)) = (
            cache.get_render_pipeline(pipelines.extract),
            cache.get_render_pipeline(pipelines.down),
            cache.get_render_pipeline(pipelines.up),
            cache.get_render_pipeline(pipelines.combine),
        ) else {
            return Ok(());
        };
        world.resource::<RenderQueue>().write_buffer(
            &textures.uniform,
            0,
            bytemuck::cast_slice(&params(view.tier)),
        );
        let device = render_context.render_device().clone();
        let layout = cache.get_bind_group_layout(&pipelines.layout);
        let bind = |label: &'static str, source: &TextureView, aux: &TextureView| {
            device.create_bind_group(
                label,
                &layout,
                &BindGroupEntries::sequential((
                    source,
                    &pipelines.sampler,
                    aux,
                    textures.uniform.as_entire_binding(),
                )),
            )
        };
        let d = |i: usize| &textures.down[i].default_view;
        let u = |i: usize| &textures.up[i].default_view;
        // (label, pipeline, bind group, destination), in order.
        let mut steps: Vec<(&'static str, &RenderPipeline, BindGroup, &TextureView)> = vec![];
        steps.push((
            "post_soft_glow_extract",
            extract,
            bind("post_soft_glow_extract", target.main_texture_view(), d(1)),
            d(0),
        ));
        for i in 1..LEVELS {
            steps.push((
                "post_soft_glow_down",
                down,
                bind("post_soft_glow_down", d(i - 1), d(i - 1)),
                d(i),
            ));
        }
        // up[L-2] = down[L-2] + tent(down[L-1]); up[i] = down[i] + tent(up[i+1]).
        for i in (0..LEVELS - 1).rev() {
            let src = if i == LEVELS - 2 { d(i + 1) } else { u(i + 1) };
            steps.push((
                "post_soft_glow_up",
                up,
                bind("post_soft_glow_up", src, d(i)),
                u(i),
            ));
        }
        let diagnostics = render_context.diagnostic_recorder();
        for (label, pipeline, group, destination) in &steps {
            let mut pass =
                render_context
                    .command_encoder()
                    .begin_render_pass(&RenderPassDescriptor {
                        label: Some(label),
                        color_attachments: &[Some(RenderPassColorAttachment {
                            view: destination,
                            depth_slice: None,
                            resolve_target: None,
                            ops: Operations::default(),
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
            let span = diagnostics.pass_span(&mut pass, *label);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
            span.end(&mut pass);
        }
        let output = target.post_process_write();
        let combine_bind = bind("post_soft_glow_combine", output.source, u(0));
        let mut pass = render_context
            .command_encoder()
            .begin_render_pass(&RenderPassDescriptor {
                label: Some("post_soft_glow_combine"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: output.destination,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations::default(),
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        let span = diagnostics.pass_span(&mut pass, "post_soft_glow_combine");
        pass.set_pipeline(combine);
        pass.set_bind_group(0, &combine_bind, &[]);
        pass.draw(0..3, 0..1);
        span.end(&mut pass);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiers_rise_in_gain_and_fall_in_threshold() {
        let (low, high) = (params(1), params(2));
        assert!(high[1] > low[1]);
        assert!(high[2] < low[2]);
        assert!(low[3] > 0.0 && high[3] > 0.0);
    }
}
