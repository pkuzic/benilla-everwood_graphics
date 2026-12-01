//! The render-world half of the retained pass: extraction of the published set, per-region GPU
//! assembly against the shared texture pool, the pipelines, and the draw node before the main
//! opaque pass. Texture dims and formats exist only here (BLP images are `RENDER_WORLD`-only), so
//! a region draws once every member's `GpuImage` is resident.

use bevy::camera::primitives::Aabb;
use bevy::core_pipeline::oit::OrderIndependentTransparencySettingsOffset;
use bevy::ecs::query::QueryItem;
use bevy::image::Image;
use bevy::mesh::VertexBufferLayout;
use bevy::pbr::{
    MeshPipeline, MeshPipelineViewLayoutKey, MeshViewBindGroup, ViewEnvironmentMapUniformOffset,
    ViewFogUniformOffset, ViewLightProbesUniformOffset, ViewLightsUniformOffset,
    ViewScreenSpaceReflectionsUniformOffset,
};
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::extract_component::{ExtractComponent, ExtractComponentPlugin};
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::mesh::allocator::MeshAllocator;
use bevy::render::mesh::RenderMesh;
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_graph::{
    NodeRunError, RenderGraphContext, RenderGraphExt, RenderLabel, ViewNode, ViewNodeRunner,
};
use bevy::render::render_resource::binding_types::{
    sampler, storage_buffer_read_only_sized, texture_2d_array, uniform_buffer_sized,
};
use bevy::render::render_resource::*;
use bevy::render::renderer::{RenderContext, RenderDevice, RenderQueue};
use bevy::render::texture::GpuImage;
use bevy::render::view::{ExtractedView, Msaa, ViewDepthTexture, ViewTarget, ViewUniformOffset};
use bevy::render::{Render, RenderSystems};
use bevy::shader::ShaderDefVal;
use std::ops::Range;

use bevy::core_pipeline::core_3d::graph::{Core3d, Node3d};
use bevy::core_pipeline::core_3d::CORE_3D_DEPTH_FORMAT;

/// One baked item's draw facts, in bake order: the vertex word's low bits index its record.
#[derive(Clone)]
pub(crate) struct GxItemDraw {
    pub index_range: Range<u32>,
    pub texture: Option<AssetId<Image>>,
    pub cutout: bool,
    pub two_sided: bool,
    #[allow(dead_code)] // bake-side bookkeeping; the node draws by index range alone
    pub vertex_range: Range<u32>,
    /// The selection key (a WMO group or a prop referrer set); `None` on cell items.
    pub group: Option<u16>,
    /// The authored batch order (the coplanar-MOBA clip-z nudge; 0 on cell items).
    pub order: u16,
    /// The MOMT SIDN night-glow colour (gamma bytes; zero on cell items).
    pub sidn: [u8; 3],
    /// The interior prop's SH-probe slot, record column w bits 1..=13; 0 elsewhere.
    pub slot: u16,
    /// MONKEY (ext-class night law): this is an EXTERIOR-class WMO batch at BUILDING scale — the
    /// record table's bit 27 (see [`RECORD_EXT_NIGHT_BIT`]). False on cells, props and interior
    /// batches.
    pub ext_night: bool,
    /// MONKEY (enclosed day floor): this is an INTERIOR-class WMO batch whose group sits inside a
    /// building-scale shell — the record table's bit 28 (see [`RECORD_ENCLOSED_BIT`]). False on
    /// cells, props, exterior batches, and every group of a dungeon (which authors no shell).
    pub enclosed: bool,
}

/// One baked cell or region, published by the main-world flush.
#[derive(Clone)]
pub(crate) struct GxCellDraw {
    pub mesh: Handle<Mesh>,
    /// The recentring origin: shader world = vertex + origin.
    pub origin: Vec3,
    /// Mesh-local bound (recentred); world bound = origin + this.
    pub aabb: Aabb,
    pub draws: Vec<GxItemDraw>,
    /// The exile kill bitmap, bit i dropping item i; all-zero on regions.
    pub killed: Vec<u64>,
    /// Bumped on every bitmap change; the render side re-syncs the kill column on a new one.
    pub killed_rev: u32,
    /// MONKEY (perf P1): some item ignores the fog (`FogPolicy::Off`, a lamp glow), so the region
    /// never takes the fog wall.
    pub unfogged: bool,
    /// Mesh-local bounds per selection key (group or referrer set) for the cull; empty on cells.
    pub groups: Vec<(u16, Aabb)>,
    /// A prop region's distinct referrer sets, indexed like `groups`.
    pub sets: Vec<std::sync::Arc<[u16]>>,
}

/// Marks the world camera, the one view the pass draws into, so no portrait-booth view gets
/// world cells.
#[derive(Component, Clone, Copy, Default, ExtractComponent)]
pub(crate) struct StaticGxView;

/// MONKEY (planar water): the water mirror's view (`liquid/mirror.rs`) draws the same retained
/// set as the world camera - the cull is the world camera's, a superset of what the mirror needs
/// bar the rare object above the frame. Apart from [`StaticGxView`], so the per-view torch depth
/// pass and the pipeline key stay the world camera's alone.
#[derive(Component, Clone, Copy, Default, ExtractComponent)]
pub struct StaticGxMirror;

/// Mark the world camera, again whenever it respawns.
fn mark_world_camera(
    mut commands: Commands,
    cam: Query<Entity, (With<crate::view::WorldCamera>, Without<StaticGxView>)>,
) {
    for e in &cam {
        commands.entity(e).insert(StaticGxView);
    }
}

/// One entry of the doodad-phase draw list: ADT-doodad cells and WMO-prop regions are one phase
/// in the 1.12 order (the M2 scene, after the WMOs), so they sort near-first together.
#[derive(Clone, PartialEq)]
pub(crate) enum GxDoodadVis {
    Cell((i32, i32)),
    Prop(Entity, GxSel),
}

/// One region's verdicts this frame, indexed by group (WMO) or referrer set (props).
#[derive(Clone, Default, PartialEq)]
pub(crate) struct GxSel {
    /// Drawn this frame: PVS ∧ frustum ∧ farclip ∧ the exterior window gate.
    pub drawn: Vec<bool>,
    /// On the interior fog lane: the client's per-group `[0xca7f00]`, from the portal flood
    /// ([`crate::wmo_portal::GroupPvs::interior_fog`]).
    pub fog: Vec<bool>,
}

/// The published half of [`super::StaticGx`]. Regions sit behind `Arc`, so clones are refcount
/// bumps and the kill scan, the one writer, copies a region on write. MONKEY (perf2 D2): it reaches
/// the render world as two resources, [`GxRegions`] (changes on streaming) and [`GxVisibility`]
/// (changes whenever the camera moves), so a moving camera no longer re-clones the region maps.
#[derive(Clone, Default)]
pub(crate) struct GxWorld {
    pub cells: HashMap<(i32, i32), std::sync::Arc<GxCellDraw>>,
    /// This frame's doodad-phase draw list, near-first across cells and prop regions.
    pub visible: Vec<GxDoodadVis>,
    pub wmos: HashMap<Entity, std::sync::Arc<GxCellDraw>>,
    /// The prop regions, keyed like `wmos` but apart, so a prop arrival never re-bakes a building.
    pub props: HashMap<Entity, std::sync::Arc<GxCellDraw>>,
    /// This frame's per-group admission per WMO region; the node draws only admitted runs.
    pub visible_wmos: Vec<(Entity, GxSel)>,
}

/// MONKEY (perf2 D2): [`GxWorld`]'s region maps, published as one `Arc` that is replaced only when
/// a map's membership or a region's `Arc` changes.
#[derive(Default)]
pub(crate) struct GxRegionMaps {
    pub cells: HashMap<(i32, i32), std::sync::Arc<GxCellDraw>>,
    pub wmos: HashMap<Entity, std::sync::Arc<GxCellDraw>>,
    pub props: HashMap<Entity, std::sync::Arc<GxCellDraw>>,
}

/// MONKEY (perf2 D2): the extracted region maps; extracting it is one refcount bump.
#[derive(Clone, Default, Resource, ExtractResource)]
pub(crate) struct GxRegions(pub std::sync::Arc<GxRegionMaps>);

/// MONKEY (perf2 D2): the extracted per-frame lists ([`GxWorld::visible`] and
/// [`GxWorld::visible_wmos`]).
#[derive(Clone, Default, Resource, ExtractResource)]
pub(crate) struct GxVisibility {
    pub visible: Vec<GxDoodadVis>,
    pub visible_wmos: Vec<(Entity, GxSel)>,
}

/// MONKEY (perf2 D2): the render side's view of the two extracted halves, with [`GxWorld`]'s
/// field names.
struct GxView<'a> {
    cells: &'a HashMap<(i32, i32), std::sync::Arc<GxCellDraw>>,
    visible: &'a [GxDoodadVis],
    wmos: &'a HashMap<Entity, std::sync::Arc<GxCellDraw>>,
    props: &'a HashMap<Entity, std::sync::Arc<GxCellDraw>>,
    visible_wmos: &'a [(Entity, GxSel)],
}

impl<'a> GxView<'a> {
    fn new(regions: &'a GxRegions, vis: &'a GxVisibility) -> Self {
        Self {
            cells: &regions.0.cells,
            visible: &vis.visible,
            wmos: &regions.0.wmos,
            props: &regions.0.props,
            visible_wmos: &vis.visible_wmos,
        }
    }
}

use super::pool::GxTexturePool;
// MONKEY (model relief): the statics' relief array and the record bits it fills.
use super::relief::{GxReliefPool, ReliefKey, RECORD_BASE_LAYER_MASK};

/// Record column w, bit 14: the item's interior fog lane, read by `static_gx.wgsl`. Bit 0 is the
/// kill bit and bits 1..=13 the probe slot.
const RECORD_FOG_BIT: u32 = 1 << 14;

/// MONKEY (room gate): record column `w` bits 15..=26 — the item's ROOM KEY, `group + 1` so that
/// **0 means "this item names no room"** and the shader's gate lets every fixture through (a
/// terrain-cell item; a WMO prop whose referrer set is not exactly one group). Bit 14 is the fog
/// lane, so 15 is the first free bit, and 12 bits covers every shipped WMO (the largest,
/// Stratholme, has 92 groups). **Keep in sync with `static_gx.wgsl`'s `RECORD_ROOM_SHIFT` /
/// `RECORD_ROOM_MASK`.**
const RECORD_ROOM_SHIFT: u32 = 15;
const RECORD_ROOM_MASK: u32 = 0xfff;

/// MONKEY (ext-class night law): record column `w`, bit 27 — this batch's group is EXTERIOR-class
/// but at BUILDING scale (an inn's shell, a basement stairwell), so after dark `static_gx.wgsl`
/// blends it off the sky-lit exterior law and onto the interior room law. The room key occupies
/// bits 15..=26, so 27 is the first free bit. **Keep in sync with `static_gx.wgsl`'s
/// `RECORD_EXT_NIGHT`.**
const RECORD_EXT_NIGHT_BIT: u32 = 1 << 27;

/// MONKEY (enclosed day floor): record column `w`, bit 28 — this batch's group is an INTERIOR room
/// inside a building-scale exterior shell, so by day `static_gx.wgsl` gives its room law a
/// sun-driven ambient floor (the daylight a doorway lets in, for the doorways this renderer cannot
/// locate). Bit 27 is the night law, so 28 is the first free bit; bits 29..=31 remain free.
/// **Keep in sync with `static_gx.wgsl`'s `RECORD_ENCLOSED`.**
const RECORD_ENCLOSED_BIT: u32 = 1 << 28;

/// The room key for one baked item: `group + 1` for a WMO surface batch, and for a PROP batch whose
/// referrer set names exactly one group (a prop in one room — the common case); 0 for a terrain
/// cell, and for a multi-room prop, which stays ungated because a single key cannot express it.
fn room_key(item: &GxItemDraw, sets: &[std::sync::Arc<[u16]>]) -> u32 {
    let Some(sel) = item.group else {
        return 0; // a cell item: no building, no room
    };
    let group = if sets.is_empty() {
        sel // a WMO region's selection grain IS the group
    } else {
        match sets.get(usize::from(sel)).map(|s| &s[..]) {
            Some([g]) => *g,
            _ => return 0, // unnamed or multi-room prop
        }
    };
    (u32::from(group) + 1).min(RECORD_ROOM_MASK) << RECORD_ROOM_SHIFT
}

/// One coalesced draw run: adjacent live bake items sharing (bind-group slot, pipeline
/// bucket, group). Killed items are SKIPPED at build time (B3): a run never carries an exiled
/// or gone item, so a far cell of fully-faded faders submits no vertex work at all (the WGSL
/// kill-bit collapse stays as the belt for the same frame's record table).
struct GxRun {
    /// Index into the region's `bind_groups`, not a pool class.
    slot: usize,
    cutout: bool,
    two_sided: bool,
    index_range: Range<u32>,
    /// The run's selection key; `None` for a cell run, which always draws.
    group: Option<u16>,
}

/// A region's assembled GPU state, cached until its bake (mesh handle) changes.
struct GxCellGpu {
    mesh: AssetId<Mesh>,
    /// One bind group per pool class the region's items touch: (pool class, bind group).
    bind_groups: Vec<(u16, BindGroup)>,
    record_table: Buffer,
    // MONKEY (model relief): also read again when the relief array arrives and the bind groups
    // are rebuilt (`sync_relief`).
    cell_uniform: Buffer,
    /// Per item, its index into `bind_groups`, kept for kill-driven run rebuilds.
    item_slot: Vec<u16>,
    runs: Vec<GxRun>,
    /// CPU copy of the record table, which the kill and fog syncs rewrite and re-upload.
    records: Vec<[u32; 4]>,
    killed_applied: u32,
    /// The [`GxSel::fog`] the records were last written from; empty until the first sync.
    fog_applied: Vec<bool>,
    /// MONKEY (model relief): what the records' relief half was last resolved against (`None`
    /// until the first sync), and whether the bind groups bind the real relief array.
    relief_key: Option<ReliefKey>,
    relief_real: bool,
}

#[derive(Resource, Default)]
struct GxGpuCache {
    cells: HashMap<(i32, i32), GxCellGpu>,
    wmos: HashMap<Entity, GxCellGpu>,
    props: HashMap<Entity, GxCellGpu>,
}

#[derive(Resource)]
struct GxPipelines {
    view_layout: BindGroupLayoutDescriptor,
    cell_layout: BindGroupLayoutDescriptor,
    light_layout: BindGroupLayoutDescriptor,
    /// MONKEY (torch shadows Phase 1): group 3 — the torch depth array + comparison sampler + the
    /// ≤16-entry `TorchTable` uniform. Present on every static_gx pipeline (`TORCH_SHADOWS` def).
    torch_layout: BindGroupLayoutDescriptor,
    sampler: Sampler,
    sampler_clamp: Sampler,
    /// Keyed `(cutout, two_sided)`, re-specialized if the world view's (samples, format) changes.
    pipelines: HashMap<(bool, bool), CachedRenderPipelineId>,
    /// MONKEY (sun shadow perf): the key now carries the live `shadowFilter` too — the PCF branch
    /// is a shader DEF, so a change has to re-specialize the family. Once per CHANGE, not per
    /// frame: exactly the posture the (samples, format) pair beside it already has, and the same
    /// caveat (a flip re-queues four pipelines rather than reviving the previous four — a cvar
    /// A/B costs a shader build, a rendered frame costs nothing).
    specialized_for: Option<(u32, TextureFormat, bool)>,
}

fn init_pipelines(
    mut commands: Commands,
    mesh_pipeline: Res<MeshPipeline>,
    render_device: Res<RenderDevice>,
    // MONKEY (model relief): for the relief blit pipeline (`relief.rs`).
    pipeline_cache: Res<PipelineCache>,
    asset_server: Res<AssetServer>,
) {
    // MONKEY (model relief): the relief pool (no array yet: allocated on first use).
    commands.insert_resource(GxReliefPool::new(
        &render_device,
        &pipeline_cache,
        &asset_server,
    ));
    // Use Bevy's real mesh-view layout for the retained pass. Besides the view and light records,
    // this carries the directional shadow textures and comparison samplers produced for the
    // world camera. The old two-binding layout could render the city, but it had no legal way for
    // `static_gx.wgsl` to receive the shadow map.
    let view_layout = mesh_pipeline
        .get_view_layout(MeshPipelineViewLayoutKey::empty())
        .main_layout
        .clone();
    // The pass's own extra (group 2): the shared light storage.
    // MONKEY (room gate): binding 1 is the per-fixture ROOM CLAIM table — which WMO groups each
    // packed interior fixture may light. Its own buffer, never a `WowLight` extension: that struct
    // is mirrored by three shaders plus the portrait booth and a resize there vanishes every
    // building in the world.
    let light_layout = BindGroupLayoutDescriptor::new(
        "static_gx_light_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::VERTEX_FRAGMENT,
            (
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
            ),
        ),
    );
    let cell_layout = BindGroupLayoutDescriptor::new(
        "static_gx_cell_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::VERTEX_FRAGMENT,
            (
                // origin (xyz) + pad
                uniform_buffer_sized(false, Some(std::num::NonZero::new(16).unwrap())),
                // the per-item record table
                storage_buffer_read_only_sized(false, None),
                texture_2d_array(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                sampler(SamplerBindingType::Filtering),
                // MONKEY (model relief): 5 the statics' relief array (`relief.rs`; a 1×1 dummy
                // until allocated, so this layout never changes), 6 the `[mode, depth]` dials.
                texture_2d_array(TextureSampleType::Float { filterable: true }),
                uniform_buffer_sized(false, Some(std::num::NonZero::new(16).unwrap())),
            ),
        ),
    );
    // TWO samplers per array — repeat and clamp, both matching the BLP loader's model albedo
    // sampler exactly. Parity with `blp.rs` was always the rule here; what changed is that
    // `blp.rs` no longer picks the numbers. The mip filter and the anisotropy are the process
    // filter policy's (`benilla_assets::tex_filter`), which the reference forces onto every
    // texture it creates from `[0x835250]`/`[0x835254]` — so this lane stays in step by asking
    // the same question rather than by copying the same literals. The shader selects by the
    // vertex word's wrap bits: a shared array cannot carry per-layer address modes. The rare
    // MIXED-wrap batch (repeat one axis, clamp the other) keeps the repeat sampler plus the
    // shader's half-texel inset clamp on its clamped axis — an approximation confined to that
    // class (decision 0763's silhouette concern, honoured per axis).
    // MONKEY (torch shadows Phase 1): group 3 — the interior torch depth map (a Depth32Float
    // 2D-array sampled through a `GreaterEqual` comparison sampler) + the ≤16-entry `TorchTable`
    // uniform (count/positions/view_projs). Fragment-only; declared behind the shader's
    // `TORCH_SHADOWS` def, which the specialization below always sets for this pipeline family.
    let torch_layout = BindGroupLayoutDescriptor::new(
        "static_gx_torch_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                // A depth 2D-array (= WGSL `texture_depth_2d_array`): no dedicated helper, so a
                // `texture_2d_array` with the Depth sample type.
                texture_2d_array(TextureSampleType::Depth),
                sampler(SamplerBindingType::Comparison),
                // MONKEY (static torch cache): count@0 (16), positions[16]@16 (256),
                // view_projs[96]@272 (6144) = 6416 bytes. Both shader copies and the shared
                // material storage buffer use these same bytes; a drift hides every building.
                uniform_buffer_sized(
                    false,
                    Some(
                        std::num::NonZero::new(super::torch_depth::TORCH_TABLE_BYTES)
                            .expect("TORCH_TABLE_BYTES is non-zero"),
                    ),
                ),
            ),
        ),
    );
    let filter = benilla_assets::tex_filter();
    let make = |label: &'static str, mode: AddressMode| {
        render_device.create_sampler(&SamplerDescriptor {
            label: Some(label),
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            mipmap_filter: filter.gpu_mipmap_filter(),
            address_mode_u: mode,
            address_mode_v: mode,
            anisotropy_clamp: filter.anisotropy_clamp(),
            ..Default::default()
        })
    };
    // MONKEY (room gate): the claim table's persistent GPU buffer, written every frame by
    // `prepare_room_claims`. Created here (RenderStartup) rather than beside the shared light
    // buffer so the whole binding — layout, buffer, upload — lives with its one reader.
    commands.insert_resource(GxRoomClaims(render_device.create_buffer(
        &BufferDescriptor {
            label: Some("static_gx_room_claims"),
            size: crate::lighting::room_claim_bytes(),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    )));
    commands.insert_resource(GxPipelines {
        view_layout,
        cell_layout,
        light_layout,
        torch_layout,
        sampler: make("static_gx_repeat", AddressMode::Repeat),
        sampler_clamp: make("static_gx_clamp", AddressMode::ClampToEdge),
        pipelines: HashMap::default(),
        specialized_for: None,
    });
}

/// The world view's pipeline-key inputs.
type GxViewKey = (
    &'static ExtractedView,
    &'static Msaa,
    &'static ViewTarget,
    &'static StaticGxView,
);

/// The bake's interleaved vertex layout, in the attribute-id order Bevy interleaves by: position,
/// normal, uv, colour, then the word and anchor (988_101, 988_102). Keep in sync with `bake_cell`
/// and `static_gx.wgsl`.
fn vertex_layout() -> VertexBufferLayout {
    VertexBufferLayout {
        array_stride: 64,
        step_mode: VertexStepMode::Vertex,
        attributes: vec![
            VertexAttribute {
                format: VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            VertexAttribute {
                format: VertexFormat::Float32x3,
                offset: 12,
                shader_location: 1,
            },
            VertexAttribute {
                format: VertexFormat::Float32x2,
                offset: 24,
                shader_location: 2,
            },
            VertexAttribute {
                format: VertexFormat::Float32x4,
                offset: 32,
                shader_location: 5,
            },
            VertexAttribute {
                format: VertexFormat::Uint32,
                offset: 48,
                shader_location: 3,
            },
            VertexAttribute {
                format: VertexFormat::Float32x3,
                offset: 52,
                shader_location: 4,
            },
        ],
    }
}

/// Specialize the four pipelines for the world view, and assemble visible regions' GPU state.
fn prepare_static_gx(
    (regions, vis): (Res<GxRegions>, Res<GxVisibility>),
    mut cache: ResMut<GxGpuCache>,
    mut pool: ResMut<GxTexturePool>,
    // MONKEY (model relief): the statics' relief array (`relief.rs`).
    mut relief: ResMut<GxReliefPool>,
    mut pipes: ResMut<GxPipelines>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    asset_server: Res<AssetServer>,
    mesh_pipeline: Res<MeshPipeline>,
    images: Res<RenderAssets<GpuImage>>,
    views: Query<GxViewKey>,
    // MONKEY (sun shadow perf): the live `shadowFilter`, extracted from the main world. `Option`
    // because `ExtractResourcePlugin` only publishes it while the lighting plugin is in the app
    // (a bare static_gx harness has no lighting) — absent reads as the shipped Gaussian.
    shadow_filter: Option<Res<crate::lighting::ShadowFilterGaussian>>,
) {
    let shadow_gaussian = shadow_filter.map_or(true, |f| f.0);
    let _t = super::gx_perf_guard(3);
    let gx = GxView::new(&regions, &vis);
    let Some((view, msaa, _, _)) = views.iter().next() else {
        return;
    };
    let format = if view.hdr {
        ViewTarget::TEXTURE_FORMAT_HDR
    } else {
        TextureFormat::bevy_default()
    };
    let key = (msaa.samples(), format, shadow_gaussian);
    if pipes.specialized_for != Some(key) {
        pipes.view_layout = mesh_pipeline
            .get_view_layout(MeshPipelineViewLayoutKey::from(*msaa))
            .main_layout
            .clone();
        let shader: Handle<Shader> =
            asset_server.load("embedded://benilla_world/shaders/static_gx.wgsl");
        pipes.pipelines.clear();
        for cutout in [false, true] {
            for two_sided in [false, true] {
                let mut defs = vec![];
                // The retained pipeline is custom, so it must opt into the same PCF branch the
                // world camera's `ShadowFilteringMethod` gives every Bevy-material receiver;
                // otherwise `shadows::fetch_directional_shadow` falls back to a constant 1.0.
                // MONKEY (sun shadow perf): that method is now the live `shadowFilter` cvar, so the
                // def follows it — the ground and the buildings standing on it must filter alike.
                defs.push(ShaderDefVal::from(if shadow_gaussian {
                    "SHADOW_FILTER_METHOD_GAUSSIAN"
                } else {
                    "SHADOW_FILTER_METHOD_HARDWARE_2X2"
                }));
                // MONKEY (torch shadows Phase 1): arm the shader's group-3 torch-map code. Set on
                // EVERY static_gx pipeline so the group-3 bindings (always bound by the node) match.
                defs.push(ShaderDefVal::from("TORCH_SHADOWS"));
                if cutout {
                    defs.push(ShaderDefVal::from("GX_CUTOUT"));
                }
                // MONKEY (perf 1115 one tap): sample only the base tap the wrap mode uses
                // (`WOW_PERF_GX_ONE_TAP=0` = the old three taps).
                if crate::perf_switch::enabled("WOW_PERF_GX_ONE_TAP") {
                    defs.push(ShaderDefVal::from("GX_ONE_TAP"));
                }
                // MONKEY (perf 1115 pick registers): `WOW_PERF_PICK_REGS=0` = the old array pick.
                if !crate::perf_switch::enabled("WOW_PERF_PICK_REGS") {
                    defs.push(ShaderDefVal::from("GX_PICK_ARRAYS"));
                }
                let id = pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
                    label: Some(
                        format!("static_gx c{} t{}", u8::from(cutout), u8::from(two_sided)).into(),
                    ),
                    layout: vec![
                        pipes.view_layout.clone(),
                        pipes.cell_layout.clone(),
                        pipes.light_layout.clone(),
                        pipes.torch_layout.clone(),
                    ],
                    vertex: VertexState {
                        shader: shader.clone(),
                        shader_defs: defs.clone(),
                        entry_point: Some("vertex".into()),
                        buffers: vec![vertex_layout()],
                    },
                    fragment: Some(FragmentState {
                        shader: shader.clone(),
                        shader_defs: defs,
                        entry_point: Some("fragment".into()),
                        targets: vec![Some(ColorTargetState {
                            format,
                            blend: None,
                            write_mask: ColorWrites::ALL,
                        })],
                    }),
                    primitive: PrimitiveState {
                        cull_mode: (!two_sided).then_some(Face::Back),
                        ..Default::default()
                    },
                    depth_stencil: Some(DepthStencilState {
                        format: CORE_3D_DEPTH_FORMAT,
                        depth_write_enabled: true,
                        depth_compare: CompareFunction::GreaterEqual,
                        stencil: StencilState::default(),
                        bias: DepthBiasState::default(),
                    }),
                    multisample: MultisampleState {
                        count: msaa.samples(),
                        ..Default::default()
                    },
                    ..default()
                });
                pipes.pipelines.insert((cutout, two_sided), id);
            }
        }
        pipes.specialized_for = Some(key);
    }

    // Every published map empty is a map change (`StaticGx::clear`): reset the pool and cache.
    if gx.cells.is_empty() && gx.wmos.is_empty() && gx.props.is_empty() {
        if !pool.is_empty() {
            *pool = GxTexturePool::default();
        }
        // MONKEY (model relief): the relief array resets with the map, like the base pool.
        relief.reset();
        relief.sync_dials(&render_queue);
        cache.cells.clear();
        cache.wmos.clear();
        cache.props.clear();
        return;
    }

    // Drop cache entries whose region vanished or re-baked.
    // MONKEY (perf 1115): a region dropped because it RE-BAKED (still published, new mesh) is
    // exempt from the assembly cap below: its previous bake was drawing, so deferring it would
    // open a hole. Only first-time assemblies are rationed.
    let mut rebaked_cells: Vec<(i32, i32)> = Vec::new();
    let mut rebaked_ents: Vec<Entity> = Vec::new();
    cache.cells.retain(|c, gpu| {
        let keep = gx.cells.get(c).is_some_and(|d| d.mesh.id() == gpu.mesh);
        if !keep && gx.cells.contains_key(c) {
            rebaked_cells.push(*c);
        }
        keep
    });
    cache.wmos.retain(|e, gpu| {
        let keep = gx.wmos.get(e).is_some_and(|d| d.mesh.id() == gpu.mesh);
        if !keep && gx.wmos.contains_key(e) {
            rebaked_ents.push(*e);
        }
        keep
    });
    cache.props.retain(|e, gpu| {
        let keep = gx.props.get(e).is_some_and(|d| d.mesh.id() == gpu.mesh);
        if !keep && gx.props.contains_key(e) {
            rebaked_ents.push(*e);
        }
        keep
    });

    // MONKEY (perf 1115): `WOW_PERF_ASSEMBLE_CAP` (default 4, `0` = unlimited as before) bounds the
    // regions assembled per frame once the cache is warm, so a flight or a run into a city spreads
    // the bind-group / texture-array work over frames instead of one hitch. The cold start (a map
    // load, under `ASSEMBLE_WARM` cached regions) stays unlimited so the reveal never shows holes.
    let mut assemble_budget = assemble_budget(cache.cells.len() + cache.wmos.len() + cache.props.len());
    for vis in gx.visible {
        match vis {
            GxDoodadVis::Cell(cell) => {
                if cache.cells.contains_key(cell) {
                    continue;
                }
                if assemble_budget == 0 && !rebaked_cells.contains(cell) {
                    continue; // MONKEY (perf 1115)
                }
                let Some(draw) = gx.cells.get(cell) else {
                    continue;
                };
                if let Some(gpu) = assemble_region(
                    draw,
                    0, // a terrain cell belongs to no building (MONKEY, room gate)
                    &mut pool,
                    &relief, // MONKEY (model relief)
                    &pipes,
                    &pipeline_cache,
                    &render_device,
                    &render_queue,
                    &images,
                ) {
                    cache.cells.insert(*cell, gpu);
                    assemble_budget = assemble_budget.saturating_sub(1); // MONKEY (perf 1115)
                }
            }
            GxDoodadVis::Prop(entity, _) => {
                if cache.props.contains_key(entity) {
                    continue;
                }
                if assemble_budget == 0 && !rebaked_ents.contains(entity) {
                    continue; // MONKEY (perf 1115)
                }
                let Some(draw) = gx.props.get(entity) else {
                    continue;
                };
                if let Some(gpu) = assemble_region(
                    draw,
                    entity.index().index(),
                    &mut pool,
                    &relief, // MONKEY (model relief)
                    &pipes,
                    &pipeline_cache,
                    &render_device,
                    &render_queue,
                    &images,
                ) {
                    cache.props.insert(*entity, gpu);
                    assemble_budget = assemble_budget.saturating_sub(1); // MONKEY (perf 1115)
                }
            }
        }
    }
    for (entity, _) in gx.visible_wmos {
        if cache.wmos.contains_key(entity) {
            continue;
        }
        if assemble_budget == 0 && !rebaked_ents.contains(entity) {
            continue; // MONKEY (perf 1115)
        }
        let Some(draw) = gx.wmos.get(entity) else {
            continue;
        };
        if let Some(gpu) = assemble_region(
            draw,
            entity.index().index(),
            &mut pool,
            &relief, // MONKEY (model relief)
            &pipes,
            &pipeline_cache,
            &render_device,
            &render_queue,
            &images,
        ) {
            cache.wmos.insert(*entity, gpu);
            assemble_budget = assemble_budget.saturating_sub(1); // MONKEY (perf 1115)
        }
    }
    pool.drain_pending(&render_device, &render_queue);

    // MONKEY (model relief): land queued relief blits, push the dials, then re-resolve the relief
    // half of every visible region's records whose key moved (a map arrived, a blit landed, the
    // dial turned on). While the dial is off the key is constant, so this is one compare a region.
    relief.drain(&render_device, &render_queue, &pipeline_cache, &images);
    let relief_mode = relief.sync_dials(&render_queue);
    let relief_key = relief.key(relief_mode != 0);
    {
        let cell_layout = pipeline_cache.get_bind_group_layout(&pipes.cell_layout);
        let mut sync = |gpu: &mut GxCellGpu, draw: &GxCellDraw| {
            sync_relief(
                gpu,
                draw,
                relief_key,
                &mut relief,
                &pool,
                &pipes,
                &cell_layout,
                &render_device,
                &render_queue,
            );
        };
        for vis in gx.visible {
            match vis {
                GxDoodadVis::Cell(cell) => {
                    if let (Some(gpu), Some(draw)) = (cache.cells.get_mut(cell), gx.cells.get(cell)) {
                        sync(gpu, draw);
                    }
                }
                GxDoodadVis::Prop(entity, _) => {
                    if let (Some(gpu), Some(draw)) =
                        (cache.props.get_mut(entity), gx.props.get(entity))
                    {
                        sync(gpu, draw);
                    }
                }
            }
        }
        for (entity, _) in gx.visible_wmos {
            if let (Some(gpu), Some(draw)) = (cache.wmos.get_mut(entity), gx.wmos.get(entity)) {
                sync(gpu, draw);
            }
        }
    }

    // The kill-bit sync: on a new bitmap revision, rewrite the kill column, re-upload and rebuild
    // the runs. A cell that changed out of view syncs on re-entry.
    for vis in gx.visible {
        let GxDoodadVis::Cell(cell) = vis else {
            continue; // prop regions carry no faders
        };
        let (Some(gpu), Some(draw)) = (cache.cells.get_mut(cell), gx.cells.get(cell)) else {
            continue;
        };
        if gpu.killed_applied == draw.killed_rev {
            continue;
        }
        for (i, rec) in gpu.records.iter_mut().enumerate() {
            // Column w carries the probe slot (B4) and the room key (MONKEY, room gate) in the
            // high bits — rewrite only bit 0.
            rec[3] = (rec[3] & !1) | kill_bit(&draw.killed, i);
        }
        render_queue.write_buffer(&gpu.record_table, 0, bytemuck::cast_slice(&gpu.records));
        gpu.runs = build_runs(&draw.draws, &gpu.item_slot, &draw.killed);
        gpu.killed_applied = draw.killed_rev;
    }

    // The interior-fog sync: the client's per-group `[0xca7f00]` picks a WMO group's and its
    // props' fog triple per frame; rewritten only when the verdict moves, runs untouched.
    let sync_fog = |gpu: &mut GxCellGpu, draw: &GxCellDraw, sel: &GxSel| {
        if gpu.fog_applied == sel.fog {
            return;
        }
        for (rec, item) in gpu.records.iter_mut().zip(&draw.draws) {
            let on = item
                .group
                .is_some_and(|g| sel.fog.get(usize::from(g)).copied().unwrap_or(false));
            rec[3] = (rec[3] & !RECORD_FOG_BIT) | (u32::from(on) * RECORD_FOG_BIT);
        }
        render_queue.write_buffer(&gpu.record_table, 0, bytemuck::cast_slice(&gpu.records));
        gpu.fog_applied.clone_from(&sel.fog);
    };
    for (entity, sel) in gx.visible_wmos {
        if let (Some(gpu), Some(draw)) = (cache.wmos.get_mut(entity), gx.wmos.get(entity)) {
            sync_fog(gpu, draw, sel);
        }
    }
    for vis in gx.visible {
        let GxDoodadVis::Prop(entity, sel) = vis else {
            continue; // cell items are never on the interior lane
        };
        if let (Some(gpu), Some(draw)) = (cache.props.get_mut(entity), gx.props.get(entity)) {
            sync_fog(gpu, draw, sel);
        }
    }
}

/// MONKEY (perf 1115): cached regions below which the assembly stays unlimited (a map load).
const ASSEMBLE_WARM: usize = 32;

/// MONKEY (perf 1115): this frame's region-assembly budget, `usize::MAX` for unlimited.
fn assemble_budget(cached: usize) -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cap = *CAP.get_or_init(|| {
        std::env::var("WOW_PERF_ASSEMBLE_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(4)
    });
    if cap == 0 || cached < ASSEMBLE_WARM {
        usize::MAX
    } else {
        cap
    }
}

/// Assemble one region's GPU state against the shared pool; `None`, and undrawn this frame, while
/// any member texture is not resident (slots already assigned stay assigned).
fn assemble_region(
    draw: &GxCellDraw,
    // MONKEY (room gate): this region's WMO placement instance (entity index), or 0 for a terrain
    // cell — half of the surface room key the interior lane gates on.
    room_instance: u32,
    pool: &mut GxTexturePool,
    // MONKEY (model relief): binding 5 / 6 of every group-1 bind group.
    relief: &GxReliefPool,
    pipes: &GxPipelines,
    pipeline_cache: &PipelineCache,
    render_device: &RenderDevice,
    render_queue: &RenderQueue,
    images: &RenderAssets<GpuImage>,
) -> Option<GxCellGpu> {
    // Resolve every item to a pool (class, layer) — deduped globally by texture id (many
    // items share one texture: Stormwind's region carries 3,042 items over a few hundred
    // distinct BLPs, and neighbouring cells repeat most of them; per-item layers blew the
    // D2-array limit the moment a city root baked, and per-CELL arrays paid the driver churn
    // 1431 measured). Untextured items ride the white class (never sampled — TEXTURED clear).
    // MONKEY (room gate): whether this region can carry a room key at all (see the cell uniform
    // below for the 2^24 bound and why both halves of the key must fail open together).
    let gated = room_instance > 0 && room_instance < (1 << 24);
    let mut white: Option<u16> = None;
    let mut item_class_layer: Vec<(u16, u16)> = Vec::with_capacity(draw.draws.len());
    for item in &draw.draws {
        item_class_layer.push(match item.texture {
            Some(tex) => pool.assign(tex, images.get(tex)?, render_device),
            None => {
                let w = *white.get_or_insert_with(|| pool.white(render_device, render_queue));
                (w, 0)
            }
        });
    }
    // The per-item record table, indexed by the word's low bits: [layer, batch-order nudge, SIDN,
    // flags]. Flags: bit 0 the kill bit, re-synced by revision (hence COPY_DST); bits 1..=13 the
    // probe slot, 13 bits being `MAX_PROP_PROBES` exactly.
    let records: Vec<[u32; 4]> = draw
        .draws
        .iter()
        .enumerate()
        .map(|(i, item)| {
            [
                u32::from(item_class_layer[i].1),
                u32::from(item.order),
                u32::from(item.sidn[0])
                    | (u32::from(item.sidn[1]) << 8)
                    | (u32::from(item.sidn[2]) << 16),
                kill_bit(&draw.killed, i)
                    | (u32::from(item.slot) << 1)
                    | if gated { room_key(item, &draw.sets) } else { 0 }
                    // MONKEY (ext-class night law): unconditional on `gated` — the night law is a
                    // property of the GROUP's authored class and box, not of whether this region
                    // could carry a room key. An ungated region's ext-class group still must not
                    // read as night sky; its `interior_room_light` simply falls open, exactly as an
                    // ungated interior group's already does.
                    | if item.ext_night { RECORD_EXT_NIGHT_BIT } else { 0 }
                    // MONKEY (enclosed day floor): unconditional on `gated` for the same reason —
                    // "is this group a room in a building" is a fact about the authored group
                    // table, not about whether this region could carry a room key.
                    | if item.enclosed { RECORD_ENCLOSED_BIT } else { 0 },
            ]
        })
        .collect();
    let record_table = render_device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("static_gx_records"),
        contents: bytemuck::cast_slice(&records),
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
    });
    // MONKEY (room gate): the uniform's fourth lane was a hard 0.0 pad and now carries this
    // REGION's building identity — the WMO placement instance's entity index — so the declared
    // 16-byte size (and every bind-group layout built against it) does not move. Per REGION rather
    // than per item, because a region is exactly one placement; that is what keeps the per-item key
    // down to the group alone.
    //
    // As a NUMBER, not as bits: an entity index is a small integer and `f32::from_bits(12345)` is a
    // DENORMAL, which a driver flushing denormals to zero would collapse to 0 — every building
    // sharing identity 0, and every gate then a coin toss. An f32 holds every integer below 2^24
    // exactly, which no live entity index approaches, so `as f32` / `u32()` is lossless. At or above
    // that bound (and for a terrain cell, index 0) the region is packed UNGATED on BOTH lanes —
    // identity AND per-item key — because half a key would fail CLOSED and black the building out.
    let room_instance = if gated { room_instance } else { 0 };
    let cell_uniform = render_device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("static_gx_cell"),
        contents: bytemuck::cast_slice(&[
            draw.origin.x,
            draw.origin.y,
            draw.origin.z,
            room_instance as f32,
        ]),
        usage: BufferUsages::UNIFORM,
    });
    // One bind group per distinct pool class the region touches.
    let cell_layout = pipeline_cache.get_bind_group_layout(&pipes.cell_layout);
    let mut bind_groups: Vec<(u16, BindGroup)> = Vec::new();
    let mut item_slot: Vec<u16> = Vec::with_capacity(draw.draws.len());
    for &(class, _) in &item_class_layer {
        let slot = match bind_groups.iter().position(|(c, _)| *c == class) {
            Some(s) => s,
            None => {
                let bg = render_device.create_bind_group(
                    "static_gx_cell",
                    &cell_layout,
                    &BindGroupEntries::sequential((
                        cell_uniform.as_entire_binding(),
                        record_table.as_entire_binding(),
                        pool.view(class),
                        &pipes.sampler,
                        &pipes.sampler_clamp,
                        // MONKEY (model relief): the relief array (or its dummy) and the dials.
                        relief.view(),
                        relief.dial.as_entire_binding(),
                    )),
                );
                bind_groups.push((class, bg));
                bind_groups.len() - 1
            }
        };
        item_slot.push(u16::try_from(slot).expect("gx region under u16 slots"));
    }
    let runs = build_runs(&draw.draws, &item_slot, &draw.killed);
    Some(GxCellGpu {
        mesh: draw.mesh.id(),
        bind_groups,
        record_table,
        cell_uniform,
        item_slot,
        runs,
        records,
        killed_applied: draw.killed_rev,
        // Empty, so the first fog sync always writes.
        fog_applied: Vec::new(),
        // MONKEY (model relief): `None`, so the first relief sync always resolves.
        relief_key: None,
        relief_real: relief.is_real(),
    })
}

/// MONKEY (model relief): bring one region's relief state up to `key`: each item's record column
/// `x` high half re-resolved through the pool (`(layer + 1) << 16`, 0 = none; all 0 with the dial
/// off), the record table re-uploaded only if a column moved, and the bind groups rebuilt only
/// when the relief array has appeared since they were made (binding 5 was the dummy).
#[allow(clippy::too_many_arguments)]
fn sync_relief(
    gpu: &mut GxCellGpu,
    draw: &GxCellDraw,
    key: ReliefKey,
    relief: &mut GxReliefPool,
    pool: &GxTexturePool,
    pipes: &GxPipelines,
    cell_layout: &BindGroupLayout,
    render_device: &RenderDevice,
    render_queue: &RenderQueue,
) {
    if gpu.relief_key == Some(key) && gpu.relief_real == relief.is_real() {
        return;
    }
    let mode_on = key.2;
    let mut moved = false;
    for (rec, item) in gpu.records.iter_mut().zip(&draw.draws) {
        let bits = if mode_on {
            relief.layer_bits(item.texture, render_device)
        } else {
            0
        };
        let x = (rec[0] & RECORD_BASE_LAYER_MASK) | bits;
        if x != rec[0] {
            rec[0] = x;
            moved = true;
        }
    }
    if moved {
        render_queue.write_buffer(&gpu.record_table, 0, bytemuck::cast_slice(&gpu.records));
    }
    if gpu.relief_real != relief.is_real() {
        for (class, bg) in &mut gpu.bind_groups {
            *bg = render_device.create_bind_group(
                "static_gx_cell",
                cell_layout,
                &BindGroupEntries::sequential((
                    gpu.cell_uniform.as_entire_binding(),
                    gpu.record_table.as_entire_binding(),
                    pool.view(*class),
                    &pipes.sampler,
                    &pipes.sampler_clamp,
                    relief.view(),
                    relief.dial.as_entire_binding(),
                )),
            );
        }
        gpu.relief_real = relief.is_real();
    }
    gpu.relief_key = Some(key);
}

/// Coalesce adjacent live items sharing (slot, bucket, group) into draw runs; a killed item is
/// skipped, so a fully gone cell submits nothing.
fn build_runs(draws: &[GxItemDraw], item_slot: &[u16], killed: &[u64]) -> Vec<GxRun> {
    let mut runs: Vec<GxRun> = Vec::new();
    for (i, item) in draws.iter().enumerate() {
        if kill_bit(killed, i) != 0 {
            continue;
        }
        let slot = usize::from(item_slot[i]);
        match runs.last_mut() {
            Some(r)
                if r.slot == slot
                    && r.cutout == item.cutout
                    && r.two_sided == item.two_sided
                    && r.group == item.group
                    && r.index_range.end == item.index_range.start =>
            {
                r.index_range.end = item.index_range.end;
            }
            _ => runs.push(GxRun {
                slot,
                cutout: item.cutout,
                two_sided: item.two_sided,
                index_range: item.index_range.clone(),
                group: item.group,
            }),
        }
    }
    runs
}

/// Record-table column 3: item `i`'s exile kill bit from the published bitmap.
fn kill_bit(killed: &[u64], i: usize) -> u32 {
    u32::from(
        killed
            .get(i / 64)
            .is_some_and(|w| w & (1u64 << (i % 64)) != 0),
    )
}

/// The retained pass's extra bind group (group 2): the shared light buffer — the SAME
/// `wow_shared_light` storage every material binds (1429: identical lighting by construction) —
/// Group 0 is Bevy's standard mesh-view bind group, which supplies the view matrices,
/// directional-light records, and shadow textures.
#[derive(Resource)]
struct GxLightBind(BindGroup);

/// MONKEY (room gate): the persistent room-claim storage buffer (group 2, binding 1), fed from the
/// extracted [`crate::lighting::ExtractedRoomClaims`] (~219 KiB with the light grid). MONKEY (perf2
/// D1): the main side publishes a new generation only when the packed words change, with the word
/// range that changed; the next generation uploads that range alone, anything else (a new buffer,
/// a skipped generation) the whole table. Persistent so the per-region bind groups that reference
/// it never need rebuilding.
#[derive(Resource)]
struct GxRoomClaims(Buffer);

fn prepare_room_claims(
    queue: Res<RenderQueue>,
    buffer: Option<Res<GxRoomClaims>>,
    claims: Option<Res<crate::lighting::ExtractedRoomClaims>>,
    // The generation last uploaded, keyed by the buffer it went to.
    mut last: Local<Option<(BufferId, u64)>>,
) {
    let (Some(buffer), Some(claims)) = (buffer, claims) else {
        return;
    };
    let id = buffer.0.id();
    let range = match *last {
        Some((b, g)) if b == id && g == claims.generation => return,
        Some((b, g)) if b == id && g.wrapping_add(1) == claims.generation => claims.dirty.clone(),
        _ => 0..claims.words.len(),
    };
    let words = &claims.words[range.clone()];
    if !words.is_empty() {
        queue.write_buffer(
            &buffer.0,
            (range.start * std::mem::size_of::<u32>()) as u64,
            bytemuck::cast_slice(words),
        );
    }
    *last = Some((id, claims.generation));
}

fn prepare_view_bind(
    mut commands: Commands,
    pipes: Res<GxPipelines>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
    light: Option<Res<crate::lighting::SharedLightBuffer>>,
    claims: Option<Res<GxRoomClaims>>,
    existing: Option<Res<GxLightBind>>,
    // MONKEY (perf2 D9): the two persistent buffers the current group binds.
    mut bound: Local<Option<(BufferId, BufferId)>>,
) {
    let (Some(light), Some(claims)) = (light, claims) else {
        return;
    };
    // MONKEY (perf2 D9): both buffers are persistent, so the group only changes when one of them
    // is re-created; it was rebuilt every frame.
    let ids = (light.0.id(), claims.0.id());
    if existing.is_some() && *bound == Some(ids) {
        return;
    }
    *bound = Some(ids);
    let layout = pipeline_cache.get_bind_group_layout(&pipes.light_layout);
    commands.insert_resource(GxLightBind(render_device.create_bind_group(
        "static_gx_light",
        &layout,
        &BindGroupEntries::sequential((light.0.as_entire_binding(), claims.0.as_entire_binding())),
    )));
}

/// The retained pass's group-3 bind group (MONKEY, torch shadows Phase 1): the interior torch depth
/// array (Phase 3A: the shared [`super::torch_depth::TorchDepthImage`]'s `GpuImage` D2Array view —
/// the same texture the entity receiver binds through its material) + static_gx's own comparison
/// sampler (from [`super::torch_depth::TorchDepthTargets`]) and the `TorchTable` uniform packed from
/// the extracted [`super::torch_depth::TorchShadowViews`] by the shared
/// [`super::torch_depth::TorchTableUniform::pack`]. ALWAYS built (with `count = 0` and a zero table
/// when the lane is off or absent) so the pipeline's group 3 is never left unbound — except while the
/// shared image is not yet resident, when static_gx skips the frame (the node early-outs on a
/// missing `GxTorchBind`).
/// MONKEY (torch lane perf): the bind group is CACHED with the exact table bytes and the depth
/// texture it was built over. Both used to be rebuilt from scratch every frame — a fresh 6416-byte
/// uniform buffer plus a fresh `BindGroup` object, for contents that are identical on every frame
/// the player stands still. Nothing else about the group can change while those two match: the
/// sampler and the layout are `RenderStartup` singletons, and the texture id covers the one case
/// where the shared image is ever re-prepared.
#[derive(Resource)]
struct GxTorchBind {
    group: BindGroup,
    table: super::torch_depth::TorchTableUniform,
    texture: TextureId,
}

fn prepare_torch_bind(
    mut commands: Commands,
    pipes: Res<GxPipelines>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
    targets: Option<Res<super::torch_depth::TorchDepthTargets>>,
    views: Option<Res<super::torch_depth::TorchShadowViews>>,
    image: Option<Res<super::torch_depth::TorchDepthImage>>,
    images: Res<RenderAssets<GpuImage>>,
    cached: Option<ResMut<GxTorchBind>>,
) {
    // The sampler/pipeline are created in RenderStartup; the shared image is prepared by the
    // render-asset pass (before this set). Without either, group 3 has nothing to bind this frame.
    let Some(targets) = targets else {
        return;
    };
    let Some(gpu_image) = image.as_ref().and_then(|h| images.get(&h.0)) else {
        return;
    };
    let table = super::torch_depth::TorchTableUniform::pack(views.as_deref());
    let texture = gpu_image.texture.id();
    // The compare is on the BYTES, not on the source resource's change tick: `TorchShadowViews` is
    // republished every frame by the app lane whether or not anything in it moved, so a change
    // detector here would never fire negative.
    if let Some(mut cached) = cached {
        if cached.texture == texture
            && bytemuck::bytes_of(&cached.table) == bytemuck::bytes_of(&table)
        {
            return;
        }
        // Rebuild in place — one `Res` write instead of a deferred `insert_resource` per frame.
        *cached = GxTorchBind {
            group: build_torch_bind(
                &pipes,
                &pipeline_cache,
                &render_device,
                gpu_image,
                targets.sampler(),
                &table,
            ),
            table,
            texture,
        };
        return;
    }
    commands.insert_resource(GxTorchBind {
        group: build_torch_bind(
            &pipes,
            &pipeline_cache,
            &render_device,
            gpu_image,
            targets.sampler(),
            &table,
        ),
        table,
        texture,
    });
}

/// The group-3 bind group itself (see [`GxTorchBind`]) — the uniform buffer is created here because
/// its contents ARE the cache key, so a new buffer is only ever made on a frame the table moved.
fn build_torch_bind(
    pipes: &GxPipelines,
    pipeline_cache: &PipelineCache,
    render_device: &RenderDevice,
    gpu_image: &GpuImage,
    sampler: &Sampler,
    table: &super::torch_depth::TorchTableUniform,
) -> BindGroup {
    let buffer = render_device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("static_gx_torch_table"),
        contents: bytemuck::bytes_of(table),
        usage: BufferUsages::UNIFORM,
    });
    let layout = pipeline_cache.get_bind_group_layout(&pipes.torch_layout);
    render_device.create_bind_group(
        "static_gx_torch",
        &layout,
        &BindGroupEntries::sequential((
            // MONKEY (live bank rank): the image's default D2Array view spans all 144 layers:
            // 96 STATIC faces addressed by matrices plus 48 LIVE copies addressed by the
            // ascending set-bit rank in `count.z`. (wgpu's default view for a
            // multi-layer 2D texture; `torch_depth.rs` spells out the guarantee).
            &gpu_image.texture_view,
            sampler,
            buffer.as_entire_binding(),
        )),
    )
}

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct StaticGxLabel;

#[derive(Default)]
struct StaticGxNode;

impl ViewNode for StaticGxNode {
    type ViewQuery = (
        &'static ViewTarget,
        &'static ViewDepthTexture,
        &'static ViewUniformOffset,
        &'static ViewLightsUniformOffset,
        &'static ViewFogUniformOffset,
        &'static ViewLightProbesUniformOffset,
        &'static ViewScreenSpaceReflectionsUniformOffset,
        &'static ViewEnvironmentMapUniformOffset,
        Option<&'static OrderIndependentTransparencySettingsOffset>,
        &'static MeshViewBindGroup,
        // The world camera only — a booth bake must never receive world cells (see the marker) —
        // and MONKEY (planar water) the water mirror's view.
        AnyOf<(&'static StaticGxView, &'static StaticGxMirror)>,
    );

    fn run<'w>(
        &self,
        _graph: &mut RenderGraphContext,
        render_context: &mut RenderContext<'w>,
        (
            target,
            depth,
            view_offset,
            view_lights,
            view_fog,
            view_light_probes,
            view_ssr,
            view_environment_map,
            maybe_oit,
            view_bind,
            _marker,
        ): QueryItem<'w, '_, Self::ViewQuery>,
        world: &'w World,
    ) -> Result<(), NodeRunError> {
        let _t = super::gx_perf_guard(4);
        let gx = GxView::new(
            world.resource::<GxRegions>(),
            world.resource::<GxVisibility>(),
        );
        if gx.visible.is_empty() && gx.visible_wmos.is_empty() {
            return Ok(());
        }
        let cache = world.resource::<GxGpuCache>();
        let pipes = world.resource::<GxPipelines>();
        let pipeline_cache = world.resource::<PipelineCache>();
        let Some(light_bind) = world.get_resource::<GxLightBind>() else {
            return Ok(());
        };
        // MONKEY (torch shadows Phase 1): group 3 is part of every static_gx pipeline now, so it
        // must be bound before any draw. `prepare_torch_bind` always builds it (count 0 when the
        // lane is off); a missing one means the depth targets weren't ready — skip the frame.
        let Some(torch_bind) = world.get_resource::<GxTorchBind>() else {
            return Ok(());
        };
        let meshes = world.resource::<RenderAssets<RenderMesh>>();
        let allocator = world.resource::<MeshAllocator>();
        // WMO regions first, then the doodad phase near-first, the 1.12 client's WMO-then-doodad
        // drain order. Cells draw whole; a region draws only its admitted runs.
        let mut resolved: Vec<(&GxCellGpu, &GxCellDraw, Option<&GxSel>)> = Vec::new();
        for (entity, sel) in gx.visible_wmos {
            if let (Some(gpu), Some(draw)) = (cache.wmos.get(entity), gx.wmos.get(entity)) {
                resolved.push((gpu, draw, Some(sel)));
            }
        }
        for vis in gx.visible {
            match vis {
                GxDoodadVis::Cell(cell) => {
                    if let (Some(gpu), Some(draw)) = (cache.cells.get(cell), gx.cells.get(cell)) {
                        resolved.push((gpu, draw, None));
                    }
                }
                GxDoodadVis::Prop(entity, sel) => {
                    if let (Some(gpu), Some(draw)) = (cache.props.get(entity), gx.props.get(entity))
                    {
                        resolved.push((gpu, draw, Some(sel)));
                    }
                }
            }
        }
        if resolved.is_empty() {
            return Ok(());
        }
        // All four pipelines or none: a region drawing only its opaque half would flash its
        // cutout content off for a frame.
        // MONKEY (perf 1115): an array indexed `(cutout << 1) | two_sided` instead of a per-run
        // HashMap lookup; the same four pipelines, the same all-or-none gate.
        let mut ready: [Option<&RenderPipeline>; 4] = [None; 4];
        for ((cutout, two_sided), id) in &pipes.pipelines {
            match pipeline_cache.get_render_pipeline(*id) {
                Some(p) => ready[(usize::from(*cutout) << 1) | usize::from(*two_sided)] = Some(p),
                None => return Ok(()),
            }
        }
        let depth_attachment = depth.get_attachment(StoreOp::Store);
        let color_attachment = target.get_color_attachment();
        // `render/static_gx/elapsed_gpu` on Vulkan and DX12: the perf journal's `gpu_static`.
        let diagnostics = render_context.diagnostic_recorder();
        let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("static_gx"),
            color_attachments: &[Some(color_attachment)],
            depth_stencil_attachment: Some(depth_attachment),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        let span = diagnostics.pass_span(&mut pass, "static_gx");
        let mut view_offsets = vec![
            view_offset.offset,
            view_lights.offset,
            view_fog.offset,
            **view_light_probes,
            **view_ssr,
            **view_environment_map,
        ];
        if let Some(oit) = maybe_oit {
            view_offsets.push(oit.offset);
        }
        pass.set_bind_group(0, &view_bind.main, &view_offsets);
        // MONKEY (perf 1115): groups 2 (light) and 3 (torch) are frame-constant, so set once, not
        // per run; the pipeline and group 1 are re-set only when they change.
        pass.set_bind_group(2, &light_bind.0, &[]);
        pass.set_bind_group(3, &torch_bind.group, &[]);
        let mut cur_pipe: usize = usize::MAX;
        let mut cur_bg: *const BindGroup = std::ptr::null();
        for (gpu, draw, sel) in &resolved {
            let Some(mesh) = meshes.get(draw.mesh.id()) else {
                continue;
            };
            let (Some(vslice), Some(islice)) = (
                allocator.mesh_vertex_slice(&draw.mesh.id()),
                allocator.mesh_index_slice(&draw.mesh.id()),
            ) else {
                continue;
            };
            let index_format = match &mesh.buffer_info {
                bevy::render::mesh::RenderMeshBufferInfo::Indexed { index_format, .. } => {
                    *index_format
                }
                bevy::render::mesh::RenderMeshBufferInfo::NonIndexed => continue,
            };
            pass.set_vertex_buffer(0, vslice.buffer.slice(..));
            pass.set_index_buffer(islice.buffer.slice(..), index_format);
            for run in &gpu.runs {
                // A region's run draws only if its selection key is admitted; a cell run always.
                if let (Some(sel), Some(group)) = (sel, run.group) {
                    if !sel.drawn.get(usize::from(group)).copied().unwrap_or(false) {
                        continue;
                    }
                }
                let pipe = (usize::from(run.cutout) << 1) | usize::from(run.two_sided);
                if pipe != cur_pipe {
                    let Some(p) = ready[pipe] else {
                        continue;
                    };
                    pass.set_render_pipeline(p);
                    cur_pipe = pipe;
                }
                let bg = &gpu.bind_groups[run.slot].1;
                if !std::ptr::eq(bg, cur_bg) {
                    pass.set_bind_group(1, bg, &[]);
                    cur_bg = bg;
                }
                pass.draw_indexed(
                    (islice.range.start + run.index_range.start)
                        ..(islice.range.start + run.index_range.end),
                    i32::try_from(vslice.range.start).unwrap_or(0),
                    0..1,
                );
            }
        }
        span.end(&mut pass);
        Ok(())
    }
}

/// Wire the render half (called by the plugin only when armed).
pub(super) fn build(app: &mut App) {
    // The shader registers in `crate::shaders`: `embedded_asset!` prefixes by the calling file.
    // `publish_gx_world` mirrors `StaticGx`'s published half into this resource for extraction.
    app.add_plugins((
        ExtractResourcePlugin::<GxRegions>::default(),
        ExtractResourcePlugin::<GxVisibility>::default(),
        ExtractComponentPlugin::<StaticGxView>::default(),
        ExtractComponentPlugin::<StaticGxMirror>::default(),
    ));
    app.init_resource::<GxRegions>()
        .init_resource::<GxVisibility>();
    app.add_systems(Update, mark_world_camera);
    // MONKEY (torch shadows Phase 1): the depth-map targets + node (its own RenderStartup + graph
    // wiring). Built before we borrow the render app below — the two borrows are sequential.
    super::torch_depth::build(app);
    let Some(render_app) = app.get_sub_app_mut(bevy::render::RenderApp) else {
        return;
    };
    render_app
        .init_resource::<GxGpuCache>()
        .init_resource::<GxTexturePool>()
        .add_systems(bevy::render::RenderStartup, init_pipelines)
        .add_systems(
            Render,
            (
                prepare_static_gx.in_set(RenderSystems::PrepareResources),
                // MONKEY (room gate): before the bind groups, beside the shared light's upload.
                prepare_room_claims.in_set(RenderSystems::PrepareResources),
                prepare_view_bind.in_set(RenderSystems::PrepareBindGroups),
                prepare_torch_bind.in_set(RenderSystems::PrepareBindGroups),
            ),
        )
        .add_render_graph_node::<ViewNodeRunner<StaticGxNode>>(Core3d, StaticGxLabel)
        // Before bevy's opaque pass, as early-z occluders for terrain. This pass takes the depth
        // and colour clear (attachments clear on first use); with nothing visible it returns
        // untouched and the opaque pass clears.
        .add_render_graph_edges(
            Core3d,
            (Node3d::StartMainPass, StaticGxLabel, Node3d::MainOpaquePass),
        );
}

/// Copy the collector's published half into the extractable resources.
pub(super) fn publish_gx_world(
    gx: Res<super::StaticGx>,
    mut regions: ResMut<GxRegions>,
    mut vis: ResMut<GxVisibility>,
) {
    let _t = super::gx_perf_guard(2);
    // Write only what changed: a write through `ResMut` marks the resource changed, which costs a
    // clone at extract. The maps hold `Arc`s, so identity is pointer identity.
    fn same_arcs<K: std::hash::Hash + Eq>(
        a: &HashMap<K, std::sync::Arc<GxCellDraw>>,
        b: &HashMap<K, std::sync::Arc<GxCellDraw>>,
    ) -> bool {
        a.len() == b.len()
            && a.iter()
                .all(|(k, v)| b.get(k).is_some_and(|w| std::sync::Arc::ptr_eq(v, w)))
    }
    let w = &gx.world;
    let r = &regions.0;
    if !(same_arcs(&r.cells, &w.cells)
        && same_arcs(&r.wmos, &w.wmos)
        && same_arcs(&r.props, &w.props))
    {
        regions.0 = std::sync::Arc::new(GxRegionMaps {
            cells: w.cells.clone(),
            wmos: w.wmos.clone(),
            props: w.props.clone(),
        });
    }
    if vis.visible != w.visible {
        vis.visible.clone_from(&w.visible);
    }
    if vis.visible_wmos != w.visible_wmos {
        vis.visible_wmos.clone_from(&w.visible_wmos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(index_range: Range<u32>, cutout: bool) -> GxItemDraw {
        GxItemDraw {
            index_range,
            texture: None,
            cutout,
            two_sided: false,
            vertex_range: 0..0,
            group: None,
            order: 0,
            sidn: [0; 3],
            slot: 0,
            ext_night: false,
            enclosed: false,
        }
    }

    #[test]
    fn runs_fuse_live_items_and_split_at_kills() {
        let draws = vec![
            item(0..3, false),
            item(3..6, false),
            item(6..9, false),
            item(9..12, true), // bucket change
            item(12..15, true),
        ];
        let slots = vec![0, 0, 0, 0, 1]; // the last item binds another pool class
        let runs = build_runs(&draws, &slots, &[]);
        assert_eq!(runs.len(), 3, "opaque span fused; cutout split by slot");
        assert_eq!(runs[0].index_range, 0..9);
        assert_eq!(runs[1].index_range, 9..12);
        assert!(runs[1].cutout);
        assert_eq!(runs[2].slot, 1);
        // Kill the middle opaque item: the fused run splits around it.
        let runs = build_runs(&draws, &slots, &[0b010u64]);
        assert_eq!(runs.len(), 4);
        assert_eq!(runs[0].index_range, 0..3);
        assert_eq!(runs[1].index_range, 6..9);
        // Kill everything: nothing is submitted.
        assert!(build_runs(&draws, &slots, &[0b11111u64]).is_empty());
    }
}
