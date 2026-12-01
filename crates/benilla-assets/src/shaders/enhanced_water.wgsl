#define_import_path benilla::enhanced_water

// Ported from WarcraftXL (https://github.com/WarcraftXL) by iThorgrim — module wxl-experimental-water, shaders/Surface.ps.hlsl, sea/Spectrum.*, sea/Ocean.*.
// ENHANCED WATER - the optional water module (Video options -> Water Quality; see WATER.md).
//
// Credits: original project WarcraftXL (`wxl-experimental-water`, https://github.com/WarcraftXL),
// author iThorgrim. Its author permits reuse of that code in this module provided the author and
// the original project are named; this notice is that attribution and must stay with the module.
// A block that ports WarcraftXL code says so where it stands and is listed in WATER.md.
// Ported from WarcraftXL (https://github.com/WarcraftXL) by iThorgrim — module wxl-experimental-water, shaders/Surface.ps.hlsl, render/Refraction.cpp, sea/Shore.hpp.
// MONKEY (p0 credits): every WarcraftXL-derived file is listed in THIRD-PARTY.md (benilla root).
//
// MONKEY (forever water, 2026-11-09): the surface is rebuilt on WoW Forever's water technique
// (reverse engineered; published techniques only -
// Tessendorf FFT waves, Phillips spectrum, two-phase flow maps, Beer-Lambert absorption with
// Henyey-Greenstein in-scatter, Karis' EnvBRDFApprox, GGX): live FFT wave layers (`liquid/fft.rs`)
// carried by the authored current, a sky-only reflection at a roughness taken from the slope
// variance, one broad sun lobe round the reflection vector, absorption with in-scatter, and WoW
// Forever's six painted foam masks (binding 110; not distributed here, procedural
// stand-ins in `forever_foam.rs`). The streak foam, the facet glints and the caustic web are gone.
// MONKEY (water W3, 2026-11-13): the composite is Forever's own (STATIC-RESOURCE-MAP 1.4), term
// by term and per liquid type (`WATER_TYPES`), with live tunables (`WaterParams.tune_*`).
// MONKEY (water W4-A, 2026-11-15): Forever's three water shaders - vertex 7552022, prepass 7552032,
// composite 7552027 - translated instruction by instruction (`enhanced_water_forever`, the default)
// over the FFT's full derived maps (height, choppy displacement, slope, moments, Jacobian foam).
// The W3 composite stays selectable (`water_path = w3`, `WOW_WATER_PATH=w3`).
//
// This file is the whole module on the shader side. `liquid.wgsl` (upstream's liquid renderer)
// carries three hooks only: the import, `water_swell` in its vertex stage, and a branch at the top
// of its fragment stage that returns `enhanced_water` when `water_active()` (already fogged).
// Classic never enters this file, and must stay byte-identical to upstream.
//
// It owns its own bindings in the liquid material's group, next to upstream's (90, 100-102):
//   103  the opaque scene depth, resolved after the main opaque pass (`liquid/scene_depth.rs`)
//   104  `WaterParams`, the module's own uniform (`benilla_assets::WaterUniform`)
//   105  the shared global-light buffer again, as the rows this module reads (the same buffer
//        upstream binds at 90 - read-only storage may be bound twice)
//   106  the opaque scene COLOUR, copied beside the depth: what the refraction looks through
//   107  MONKEY (planar water): the MIRRORED view, rendered about the water plane (`liquid/mirror.rs`)
//   108  MONKEY (forever water): the FFT wave layers; MONKEY (water W4-A) three maps per layer:
//        slope (sx, sz, variance, |grad h_s|^2), foam (f1, f2, f1, f1), displacement (Dx, Dz, h, h_s)
//   109  MONKEY (forever water): their repeating trilinear sampler (the foam masks share it)
//   110  MONKEY (forever water): the six painted foam masks (high, mid, low, rim, depth, river)
//   111  MONKEY (water W4-B): Forever's per-tile depth / shore maps (its VS `t3`), baked from the
//        terrain (`liquid/shore.rs`): layer 0 = the 64 x 64 tile table, then (shore yd, depth yd)
//   112  MONKEY (water W4-C): the surface-wake field (`liquid/wake.rs`), (h, dh/dx, dh/dz, lap) in
//        Bevy world X/Z on a 64 yd torus round the camera, sampled with 109

#import bevy_pbr::mesh_view_bindings::{view, globals}
// MONKEY (p0 MonkeyFrame): the programme block's struct, mirrored after the point table.
#import benilla::monkey_frame
// MONKEY (rainshelter): the shelter-grid lookup the surface receivers share.
#import benilla::wet_hook
// MONKEY (p0 fog hook): the one distance-fog law every receiver calls.
#import benilla::fog_hook

@group(#{MATERIAL_BIND_GROUP}) @binding(103) var scene_depth: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(106) var scene_colour: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(107) var mirror_colour: texture_2d<f32>;
// MONKEY (forever water): the FFT wave layers, their sampler, and the painted foam masks.
@group(#{MATERIAL_BIND_GROUP}) @binding(108) var fft_layers: texture_2d_array<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(109) var fft_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(110) var foam_masks: texture_2d_array<f32>;
// MONKEY (water W4-B): the per-tile depth / shore maps (vertex and fragment).
@group(#{MATERIAL_BIND_GROUP}) @binding(111) var shore_maps: texture_2d_array<f32>;
// MONKEY (water W4-C): the surface-wake field (fragment).
@group(#{MATERIAL_BIND_GROUP}) @binding(112) var wake_field: texture_2d<f32>;


struct WaterParams {
    // x = quality (0 Classic, 1 Enhanced, 2 High); y = wave energy (ocean 1.0, ADT inland 0.18,
    // WMO exterior 0.26, WMO interior 0.08); z = pinned capture time; w = clock enable.
    mode: vec4<f32>,
    // x = which renderer (0 ADT MCLQ, 1 WMO exterior, 2 WMO interior); y = ocean; z = fullbright;
    // w = this surface may take the WMO INTERIOR fog block (upstream's kind.z).
    lane: vec4<f32>,
    sky_zenith: vec4<f32>,  // linear RGB, LightIntBand 2
    sky_horizon: vec4<f32>, // linear RGB, LightIntBand 6
    celestial: vec4<f32>,   // xyz toward the visible body; w = 0 sun, 1 white moon
    // MONKEY (planar water): x = 1 while binding 107 holds this frame's mirrored view; y = the
    // mirror plane's height (Bevy Y). x = 0: High falls back to the screen-space march.
    // MONKEY (bugfix B021): z = 1 while the camera eye is submerged (`water_underside`).
    // MONKEY (forever water): w = 1 when High reflects the scenery (`WOW_WATER_REFLECT=1|2`).
    mirror: vec4<f32>,
    // MONKEY (water W3): the live tunables (`benilla_assets::WaterTune`, the file named by
    // `WOW_WATER_TUNE`). a = (sun_gain, glint_scale, sun_disk_deg, env_gain);
    // b = (sigma_gain, scatter_gain, foam_gain, refl_ssr); c = (exposure, sky_gain, rough_gain,
    // type_override); d spare.
    tune_a: vec4<f32>,
    tune_b: vec4<f32>,
    tune_c: vec4<f32>,
    tune_d: vec4<f32>,
    // MONKEY (water W4-A): e = (disp_gain, water_path (0 forever, 1 w3), MONKEY (water W4-C)
    // wake_gain, spare).
    tune_e: vec4<f32>,
    // MONKEY (water W5): f = (sea_gain, sea_chop, sea_foam, spare): the open sea's wave gain (lakes
    // keep `wave_gain` d.y), its horizontal vertex choppiness and its fold-foam weight.
    tune_f: vec4<f32>,
};
@group(#{MATERIAL_BIND_GROUP}) @binding(104) var<uniform> water: WaterParams;

// MONKEY (water): the shared global light (`lighting::global_light`), rows 0-20 + the point-light
// table, is deliberately a row view of the exact terrain/model ABI. Bevy's composable-module
// writer rejects a second partial struct view because its unused members require substitution.
@group(#{MATERIAL_BIND_GROUP}) @binding(105) var<storage, read> water_light: array<vec4<f32>>;

// MONKEY (integration): the p0 MonkeyFrame block as seen through the water lane's row view — it
// starts right after the 21 fixed rows + the 512-row point table (row 533; buffer 8528 -> 8784 B).
const MONKEY_ROW: u32 = 533u;
fn water_monkey() -> monkey_frame::MonkeyFrame {
    var m: monkey_frame::MonkeyFrame;
    m.fog_a = water_light[MONKEY_ROW + 0u];
    m.fog_b = water_light[MONKEY_ROW + 1u];
    m.fog_c = water_light[MONKEY_ROW + 2u];
    m.fog_d = water_light[MONKEY_ROW + 3u];
    m.wind_a = water_light[MONKEY_ROW + 4u];
    m.wind_b = water_light[MONKEY_ROW + 5u];
    m.wet_a = water_light[MONKEY_ROW + 6u];
    m.misc = water_light[MONKEY_ROW + 7u];
    for (var i = 0u; i < 8u; i++) { m.benders[i] = water_light[MONKEY_ROW + 8u + i]; }
    // GFX (moonlight): row 16.
    m.moon = water_light[MONKEY_ROW + 16u];
    return m;
}

// MONKEY (rainshelter): the rain-occlusion grid right after the MonkeyFrame block
// (`weather/shelter.rs`): two header rows, then the packed cell words, four to a row.
const SHELTER_ROW: u32 = 550u;
fn water_shelter_word(i: u32) -> u32 {
    return bitcast<u32>(water_light[SHELTER_ROW + 2u + i / 4u][i % 4u]);
}
// 1 open .. 0 under a bridge or a roof.
fn water_rain_open(world_pos: vec3<f32>) -> f32 {
    let hdr = water_light[SHELTER_ROW];
    let cfg = water_light[SHELTER_ROW + 1u];
    let st = wet_hook::shelter_taps(world_pos, hdr, cfg);
    if (st.live <= 0.0) {
        return 1.0;
    }
    return 1.0 - wet_hook::shelter_amount(st, water_shelter_word(st.idx.x),
        water_shelter_word(st.idx.y), water_shelter_word(st.idx.z), water_shelter_word(st.idx.w),
        world_pos.y, cfg);
}

// What the fragment stage hands over: the three varyings this module reads.
struct WaterFragment {
    clip_position: vec4<f32>,
    world_position: vec4<f32>,
    // MONKEY (reviewfix): world XZ before `water_swell`, so fragment waves share its source domain.
    source_xz: vec2<f32>,
    // The authored per-vertex swatch depth (UV1.x): ocean byte/255, about 148 yd at 1.0.
    depth: f32,
    // MONKEY (water): an interior WMO pool's authored MOMT diffuse colour; white on other lanes.
    colour: vec4<f32>,
    // Upstream's per-surface room-fog lane (MeshTag bit 30), to pick the same fog block it would.
    room_fog: u32,
    // MONKEY (water flow): the authored current (`liquid/flow.rs`): xy = Bevy XZ velocity in yd/s,
    // z = turbulence 0..1. Zero on stock data, WMO liquid and every other surface.
    flow: vec4<f32>,
};

// The fog this surface stands in: rgb = the fog colour, w = how much of the surface survives it
// (1 = no fog). The same law as upstream's `apply_fog`, returned as a factor instead of applied,
// because the module must fog ONLY its own surface terms: the refracted bed and the reflected
// scenery come out of the scene copy, which the terrain and model shaders have already fogged
// (fogging them again made shallow water foggier than the dry sand beside it).
fn water_fog(world_pos: vec3<f32>, room_fog: u32) -> vec4<f32> {
    var colour = water_light[4];
    var span = water_light[5].xy;
    if water.lane.w > 0.5 && room_fog != 0u {
        colour = water_light[18];
        span = water_light[19].xy;
    }
    if colour.w <= 0.5 { return vec4<f32>(colour.rgb, 1.0); }
    let eye_z = -(view.view_from_world * vec4<f32>(world_pos, 1.0)).z;
    // MONKEY (p0 fog hook): the shared fog law (fog_hook.wgsl), as a factor; classic is bit-identical.
    return fog_hook::fog_sample(colour.rgb, span, eye_z, world_pos, view.world_position, true,
        water_monkey());
}

// True where this surface takes the Enhanced path: water (not magma/slime), a tier above
// Classic, and a live scene-depth image (the 1x1 placeholder means "not resolved this frame").
fn water_active() -> bool {
    return water.lane.z < 0.5 && water.mode.x > 0.5 && textureDimensions(scene_depth).x > 1u;
}

// The module's clock: the shader time, or the pinned capture phase on a deterministic run.
fn water_time() -> f32 {
    if water.mode.w == 0.0 { return water.mode.z; }
    return globals.time;
}

// Vertex Gerstner displacement for the ocean's long swell (zero everywhere else).
// `liquid/waves.rs` mirrors it on the CPU for the swimmer bob; the two are one contract.
fn water_swell(xz: vec2<f32>, authored_depth: f32, stitch: f32) -> vec3<f32> {
    if water.lane.z < 0.5 && water.lane.y > 0.5 && water.lane.x < 0.5 && water.mode.x > 0.5 {
        let now = water_time();
        let shore = swell_shore_fade(authored_depth);
        // MONKEY (reviewfix): a tagged fine boundary vertex follows the straight edge between the
        // two displaced coarse endpoints. That closes the T-junction against a coarse neighbour.
        if stitch >= 1.0 {
            let lane = u32(floor(stitch));
            let along = fract(stitch);
            var direction = vec2<f32>(1.0, 0.0);
            if lane == 2u { direction = vec2<f32>(-1.0, 0.0); }
            if lane == 3u { direction = vec2<f32>(0.0, 1.0); }
            if lane == 4u { direction = vec2<f32>(0.0, -1.0); }
            let lo = xz - direction * along * 4.1666665;
            let hi = lo + direction * 4.1666665;
            return mix(water_gerstner(lo, now, shore).xyz,
                water_gerstner(hi, now, shore).xyz, along);
        }
        return water_gerstner(xz, now, shore).xyz;
    }
    return vec3<f32>(0.0);
}

// Enhanced is entirely analytic: height and its exact x/z derivatives, in yards.
// Direction is radians from world +X toward +Z; phase speed follows deep-water dispersion.
// Two mesh-resolvable long waves sum to at most 0.34 yd before energy/shore attenuation.
// MONKEY (water): one temporary wind bearing until the weather lane supplies shared wind.
// Every wind-aligned water term derives from this constant rather than owning a second heading.
const WATER_WIND_DIR: f32 = 0.35;
const WATER_GERSTNER_CHOP: f32 = 2.4;
const WATER_WAVES: array<vec4<f32>, 8> = array<vec4<f32>, 8>(
    // direction, wavelength, amplitude, phase offset
    vec4<f32>(WATER_WIND_DIR, 18.0, 0.200, 0.0),
    vec4<f32>(0.80, 12.8, 0.140, 1.7),
    vec4<f32>(-0.18, 9.5, 0.090, 3.1),
    vec4<f32>(0.52, 4.8, 0.055, 0.8),
    vec4<f32>(1.10, 3.3, 0.033, 2.4),
    vec4<f32>(-0.45, 2.6, 0.018, 4.6),
    vec4<f32>(0.15, 1.3, 0.006, 1.2),
    vec4<f32>(0.95, 0.85, 0.003, 3.8),
);

// ── SHORE BREAK (item 1) + FOAM LEVELS: the tuned constants, all in one place ──
//
// The shore break is a SEPARATE band from `WATER_WAVES` and touches neither the long swell that
// moves ocean vertices nor the inland colour profile. It exists only in the shoaling zone —
// roughly 0.35 to 3.5 yd of water over the bed — and it is normals + foam, never displacement.
//
// **Its phase coordinate is the vertical depth itself**, not a world ruler. That is the whole
// trick: an iso-depth line IS the shoreline's own contour, so crests run exactly parallel to the
// beach on a curved coast, a headland and a cove alike, with no per-chunk seam and no phase jump
// when the depth gradient rotates. The world direction only ever enters through the NORMAL, where
// it arrives as the analytic derivative `d(phase)/d(depth) · grad(depth)` — so the picture and the
// lighting agree by construction. Where the bed is flat enough that the gradient is unusable the
// direction falls back to the wind (`SHORE_WIND_DIR`, the primary swell's bearing), which is also
// the only place the fallback can show, because a flat bed has no shoaling band to draw.
//
// `shore_g(d) = (d + A·(1 − e^(−d/B))) / L` is a smooth, strictly increasing crest count. Its
// derivative `(1 + (A/B)·e^(−d/B)) / L` is the local wavenumber in DEPTH space, so with A/B = 1.3
// the crest spacing runs 0.5 yd of depth at the waterline out to ~1.07 yd offshore: the wave
// shortens by better than 2× as it shoals, which is the shoaling law's visible half. Because the
// coordinate is depth, that spacing turns into a WORLD wavelength through the bed slope — so a
// gentle beach gets long rollers and a steep one short ones, and the number of visible lines
// approaching the sand stays about four either way.
const SHORE_LAMBDA_D: f32 = 1.15;      // yards of depth per crest, offshore
const SHORE_COMPRESS: f32 = 1.56;      // A — shoaling compression (A/B = 1.3 ⇒ 2.3× at the edge)
const SHORE_COMPRESS_D: f32 = 1.2;     // B — yards of depth the compression decays over
const SHORE_PERIOD: f32 = 3.6;         // seconds between arrivals; the swash runs at 2×  this
const SHORE_TILT: f32 = 0.09;          // peak crest steepness (tan of the tilt), slope-independent
const SHORE_WARP_A: f32 = 0.22;        // yards of depth — coarse crest wander (never ruler-straight)
const SHORE_WARP_B: f32 = 0.10;        // yards of depth — finer segmentation of the same crests
const SHORE_WIND_DIR: f32 = WATER_WIND_DIR;

// MONKEY (water W3): foam follows Forever's prepass with the per-type rows of `WATER_TYPES`: the
// painted masks MULTIPLIED by the rim / contact / depth / FFT-fold rules, no coverage threshold.
// What stays here is the sea's own surf train (not in Forever's rows) and the river's white water.
const FOAM_SWASH: f32 = 0.40;          // the sheet running up the sand and fading (ocean)
const FOAM_CREST: f32 = 0.62;          // the front of the last wave or two and its lace (ocean)
const FOAM_LIP_LACE: f32 = 0.55;       // the lace ring that follows the waterline exactly (ocean)
const FOAM_RIVER: f32 = 0.70;          // white water at rocks, steps and turbulent runs
const FOAM_RIVER_DRIFT: f32 = 0.16;    // the faint lace a current carries everywhere
// How soft a coverage edge is, in mask units (the surf train and the river's white water).
// Repair item 49: 0.30 -> 0.45. The painted masks are 512 px magnified about 9x, so a narrow window
// read as hard blocky edges; a wider one turns the same mask into a soft cloud.
const FOAM_SOFT: f32 = 0.45;
// Repair item 49: the per-pixel scan of the shared light table, by quality tier. Only four lights
// are ever shaded, but every pixel walks the table to rank them; the table holds up to 256. High
// (Ultra) keeps the full scan (the look is unchanged); Enhanced walks the first 48 rows.
const WATER_LIGHT_SCAN_ENHANCED: u32 = 48u;
const WATER_LIGHT_SCAN_HIGH: u32 = 256u;
// The masks, by array layer: high, mid, low, rim, depth, river.
const FOAM_HIGH: u32 = 0u;
const FOAM_MID: u32 = 1u;
const FOAM_LOW: u32 = 2u;
const FOAM_RIM: u32 = 3u;
const FOAM_DEPTH_MASK: u32 = 4u;
const FOAM_RIVER_MASK: u32 = 5u;
// Forever's UV is (17066.7 - world yd) * 0.001875 * tile = world yd * tile / 533.33.
const FOREVER_TILE_YD: f32 = 533.3333;
// The surf train's and the river's own mask tiles (yards per repeat) and drift (tiles a second).
const SURF_RIM_TILE_YD: f32 = 7.5;
const SURF_DEPTH_TILE_YD: f32 = 6.0;
const FOAM_RIVER_TILE_YD: f32 = 9.0;
const SURF_SCROLL: vec2<f32> = vec2<f32>(-0.04, -0.03);

fn swell_shore_fade(depth: f32) -> f32 {
    // Ocean V = byte/255, about 148 yd at 1.0: fade in over ~0.15..3.7 yd.
    return smoothstep(0.001, 0.025, depth);
}

// MONKEY (forever water): the slope of the ocean's two long swell bands, the ones `water_swell`
// moves the vertices by (so the lighting follows the geometry). Every finer wave is FFT now.
fn swell_grad(p: vec2<f32>, t: f32, footprint: f32, shore: f32) -> vec2<f32> {
    let energy = clamp(water.mode.y, 0.0, 1.0);
    let tempo = mix(0.4, 1.0, sqrt(energy));
    var result = vec2<f32>(0.0);
    for (var i = 0u; i < 2u; i += 1u) {
        let wave = WATER_WAVES[i];
        let direction = vec2<f32>(cos(wave.x), sin(wave.x));
        let k = 6.2831853 / wave.y;
        let speed = sqrt(10.72 / k); // gravity in yd/s^2; phase speed in yd/s
        let phase = k * (dot(direction, p) - speed * tempo * t) + wave.w;
        let fade = (1.0 - smoothstep(0.10, 0.45, footprint / wave.y)) * shore;
        result += wave.z * energy * fade * k * cos(phase) * direction;
    }
    return result;
}

// MONKEY (water): Ported from WarcraftXL's Gerstner displacement and fold-driven gFoam path.
// xyz is horizontal/vertical/horizontal displacement; w is 1 - det(J), the amount the horizontal
// map has compressed toward a fold. Only the two mesh-resolvable long bands move geometry.
fn water_gerstner(p: vec2<f32>, t: f32, shore: f32) -> vec4<f32> {
    let energy = clamp(water.mode.y, 0.0, 1.0);
    let tempo = mix(0.4, 1.0, sqrt(energy));
    var displacement = vec3<f32>(0.0);
    var jacobian_xx = 1.0;
    var jacobian_xz = 0.0;
    var jacobian_zx = 0.0;
    var jacobian_zz = 1.0;
    for (var i = 0u; i < 2u; i += 1u) {
        let wave = WATER_WAVES[i];
        let direction = vec2<f32>(cos(wave.x), sin(wave.x));
        let k = 6.2831853 / wave.y;
        let speed = sqrt(10.72 / k);
        let phase = k * (dot(direction, p) - speed * tempo * t) + wave.w;
        let amplitude = wave.z * energy * shore;
        let horizontal = WATER_GERSTNER_CHOP * amplitude;
        displacement += vec3<f32>(direction.x * horizontal * cos(phase),
            amplitude * sin(phase), direction.y * horizontal * cos(phase));
        let compression = horizontal * k * sin(phase);
        jacobian_xx -= compression * direction.x * direction.x;
        jacobian_xz -= compression * direction.x * direction.y;
        jacobian_zx -= compression * direction.y * direction.x;
        jacobian_zz -= compression * direction.y * direction.y;
    }
    let fold = max(1.0 - (jacobian_xx * jacobian_zz - jacobian_xz * jacobian_zx), 0.0);
    return vec4<f32>(displacement, fold);
}

// MONKEY (water): seam for the later wet-weather lane. Its result is a height-gradient
// perturbation in world XZ; zero preserves today's image until that lane supplies rain data.
// MONKEY (wet): rain rings. Each layer is a grid of cells, one drop per cell at a hashed spot and
// phase; a drop lands when its cell hash is under the rain rate, and its ring expands and fades
// over one period. The ring's slope profile is a Gaussian-windowed cosine across the front. The
// clock is MonkeyFrame `wet_a.z` (wraps at 1000 s; the rates are multiples of 1/1000, so the wrap is
// seamless). Dry (`wet_a.x == 0`), WMO interior pools, interior-fog rooms, and pixels too far or too
// coarse to hold a ring return zero.
fn ripple_hash(p: vec2<f32>) -> vec2<f32> {
    var q = fract(vec3<f32>(p.xyx) * vec3<f32>(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.xx + q.yz) * q.zy);
}
fn rain_ripple_normal(world_pos: vec3<f32>, footprint: f32, distance: f32, room: bool) -> vec2<f32> {
    let wet_row = water_monkey().wet_a;
    let rain = clamp(wet_row.x, 0.0, 1.0);
    if rain <= 0.0 || water.lane.x > 1.5 || room {
        return vec2<f32>(0.0);
    }
    let world_xz = world_pos.xz;
    // MONKEY (rainshelter): no rings under a bridge or a roof.
    let reach = (1.0 - smoothstep(35.0, 60.0, distance)) * (1.0 - smoothstep(0.05, 0.14, footprint))
        * water_rain_open(world_pos);
    if reach <= 0.0 {
        return vec2<f32>(0.0);
    }
    var grad = vec2<f32>(0.0);
    for (var layer = 0; layer < 2; layer += 1) {
        let c = select(0.9, 1.45, layer == 1);
        let rate = select(0.8, 0.65, layer == 1);
        let base = floor(world_xz / c);
        for (var j = -1; j <= 1; j += 1) {
            for (var i = -1; i <= 1; i += 1) {
                let cell = base + vec2<f32>(f32(i), f32(j));
                let seed = cell + vec2<f32>(f32(layer) * 57.0, f32(layer) * 113.0);
                let h = ripple_hash(seed);
                let h_alt = ripple_hash(seed + 19.19);
                // Each period re-rolls whether this cell rains, so the pattern does not repeat.
                let cycle = wet_row.z * rate + h.x;
                // MONKEY (fix-wet): `% 50` keeps the roll sequence continuous across the 1000 s
                // clock wrap (cycle drops by 800 / 650, both multiples of 50).
                let roll = ripple_hash(seed + (floor(cycle) % 50.0) * 7.31).x;
                if roll > rain * 0.85 {
                    continue;
                }
                let phase = fract(cycle);
                let centre = (cell + 0.5 + (h_alt - 0.5) * 0.6) * c;
                let to_p = world_xz - centre;
                let d = length(to_p);
                let radius = phase * 0.6 * c;
                let x = d - radius;
                let width = 0.05 + 0.07 * phase;
                let fade = (1.0 - phase) * (1.0 - phase) * smoothstep(0.0, 0.08, phase);
                let slope = fade * exp(-(x * x) / (width * width)) * cos(x * 3.1415927 / width);
                grad += to_p / max(d, 1e-4) * slope;
            }
        }
    }
    return grad * (0.7 + 0.5 * rain) * reach;
}

fn foam_hash(p_in: vec2<f32>) -> f32 {
    // MONKEY (foam noise): world coordinates here are ~1e4 yd and are scaled further before they
    // arrive, so `p * 0.1031` sat near 2e3 where an f32 keeps only ~13 fraction bits - the hash
    // degenerated into a visible regular tile grid inside the foam (capture it11-water-beach-top).
    // Wrap the LATTICE CELL to a 512 period first: exact for integers, invisible at 512 cells, and it
    // gives the hash its full precision back.
    let p = p_in - 512.0 * floor(p_in / 512.0);
    let q = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    let r = q + dot(q, q.yzx + 33.33);
    return fract((r.x + r.y) * r.z);
}

fn foam_value_noise(p: vec2<f32>) -> f32 {
    let cell = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return mix(mix(foam_hash(cell), foam_hash(cell + vec2<f32>(1.0, 0.0)), u.x),
        mix(foam_hash(cell + vec2<f32>(0.0, 1.0)),
            foam_hash(cell + vec2<f32>(1.0, 1.0)), u.x), u.y);
}

// MONKEY (foam noise): thresholded VALUE noise shows its lattice - the foam and crest masks came out
// as boxy slabs with stair-stepped edges aligned to the world axes (capture it9/it10-water-beach-top).
// Two samples on differently ROTATED and scaled lattices, averaged, have no shared axis, so the
// thresholded shapes turn into irregular blobs. Same range (0..1), same call sites, twice the taps.
fn foam_noise(p: vec2<f32>) -> f32 {
    let a = vec2<f32>(0.7986 * p.x - 0.6018 * p.y, 0.6018 * p.x + 0.7986 * p.y);
    let q = p * 1.37 + vec2<f32>(17.3, -9.1);
    let b = vec2<f32>(0.3584 * q.x + 0.9336 * q.y, -0.9336 * q.x + 0.3584 * q.y);
    // Averaging narrows the distribution; re-expand it so the existing thresholds keep their cut.
    return clamp((0.5 * (foam_value_noise(a) + foam_value_noise(b)) - 0.5) * 1.4 + 0.5, 0.0, 1.0);
}

// ── MONKEY (forever water): the FFT wave layers ───────────────────────────────────────────────
// `liquid/fft.rs` advances seven periodic Tessendorf height fields (Phillips spectrum, WoW
// Forever's FFTTile rows) on the CPU each frame and writes each one's slope, slope^2 and fold foam
// into an array layer with a full mip chain. A layer tiles the world every FFT_TILE_SIZE yards.
// Lakes and rivers: layers 0..3 (tiles 20, 24, 122); the sea: 3..7 (96, 45, 44, 46). Enhanced
// draws the first two lake / three sea layers, High one more (the finest lake, the longest sea).
// A sample's mip is chosen by the pixel's own footprint (`textureSampleGrad`), so far water reads
// the AVERAGE slope and the slope VARIANCE of the patch it covers: the variance becomes roughness.
const FFT_TILE_SIZE: array<f32, 7> = array<f32, 7>(32.0, 64.0, 16.0, 32.0, 256.0, 128.0, 512.0);
const FFT_LAKE_FIRST: u32 = 0u;
const FFT_OCEAN_FIRST: u32 = 3u;
// Visual gain on the CPU-calibrated slopes (lakes ~0.08 RMS, the sea ~0.16).
const FFT_GAIN_LAKE: f32 = 1.0;
const FFT_GAIN_OCEAN: f32 = 1.0;
// The current: Forever's two-phase flow map. Two copies of the wave field (and of the foam
// masks) slide downstream half a cycle apart, each restarting every FLOW_PERIOD seconds at a new
// offset, blended by a triangle weight that is zero at its own restart. No streak texture.
const FLOW_PERIOD: f32 = 2.0;
const FLOW_FULL_SPEED: f32 = 1.6;      // yd/s at which the current shows at full strength
const FLOW_AMP_GAIN: f32 = 0.30;       // wave amplitude x (1 + speed * gain), Forever's rule
const FLOW_TURB_AMP: f32 = 0.5;        // and x (1 + turbulence * this)

struct WaveSum {
    slope: vec2<f32>,
    // The summed per-layer slope variance, E[s^2] - E[s]^2, over the pixel's footprint.
    variance: f32,
    // Forever sums the layers' fold foam, weighted by the depth rule (MONKEY W3: was the maximum).
    foam: f32,
    // MONKEY (water W3): the layers' summed HEIGHT variance, a^2 x slope^2 x (L / 2pi)^2.
    hvar: f32,
};

// Forever's depth rule: a layer's amplitude dies in water shallower than about a tenth of its
// length (the long ones at the shore, the short ones hardly at all) - calm, clear shallows.
fn fft_depth_amp(depth: f32, size: f32) -> f32 {
    let floor_amp = 800.0 / (size * size);
    return saturate(tanh(2.0 * max(depth, 0.0) * 6.2831853 / size) * (1.0 - floor_amp) + floor_amp);
}

// The active layers at `p` (yards, Bevy XZ, already carried by the current).
fn fft_waves(p: vec2<f32>, first: u32, count: u32, depth: f32, gain: f32, ddx: vec2<f32>,
    ddy: vec2<f32>) -> WaveSum {
    var sum = WaveSum(vec2<f32>(0.0), 0.0, 0.0, 0.0);
    for (var i = 0u; i < count; i += 1u) {
        let layer = first + i;
        let scale = 1.0 / FFT_TILE_SIZE[layer];
        let s = textureSampleGrad(fft_layers, fft_sampler, p * scale, layer, ddx * scale,
            ddy * scale);
        // MONKEY (water W4-A): the maps' new layout - the variance is stored (set 0 .z), the foam
        // sets sit in set 1.
        let f = textureSampleGrad(fft_layers, fft_sampler, p * scale, FFT_SET_FOAM + layer,
            ddx * scale, ddy * scale);
        let a = gain * fft_depth_amp(depth, FFT_TILE_SIZE[layer]);
        sum.slope += s.xy * a;
        sum.variance += max(s.z, 0.0) * a * a;
        sum.foam += min(f.x + f.y, 1.0) * saturate(a);
        let k_len = FFT_TILE_SIZE[layer] / 6.2831853;
        sum.hvar += a * a * (s.z + dot(s.xy, s.xy)) * k_len * k_len;
    }
    return sum;
}

// The two phases of the current: offsets (yd) and weights.
struct FlowPhases {
    off_a: vec2<f32>,
    off_b: vec2<f32>,
    w_a: f32,
    w_b: f32,
};

fn flow_phases(flow_v: vec2<f32>, t: f32) -> FlowPhases {
    let cyc0 = t / FLOW_PERIOD;
    let cyc1 = cyc0 + 0.5;
    let ph0 = fract(cyc0);
    let ph1 = fract(cyc1);
    let w0 = 1.0 - abs(2.0 * ph0 - 1.0);
    // A new hashed offset (yards) at every restart, where that copy's weight is 0, so the loop
    // never repeats visibly.
    let j0 = 23.0 * fract(vec2<f32>(floor(cyc0) * 0.6180339, floor(cyc0) * 0.3819660 + 0.27));
    let j1 = 23.0 * fract(vec2<f32>(floor(cyc1) * 0.6180339 + 0.5, floor(cyc1) * 0.3819660));
    return FlowPhases(j0 - flow_v * (ph0 * FLOW_PERIOD), j1 - flow_v * (ph1 * FLOW_PERIOD), w0,
        1.0 - w0);
}

// ── MONKEY (forever water): the painted foam masks ────────────────────────────────────────────
fn foam_mask(p: vec2<f32>, mask: u32, scale: f32, offset_uv: vec2<f32>, ddx: vec2<f32>,
    ddy: vec2<f32>) -> f32 {
    return textureSampleGrad(foam_masks, fft_sampler, p * scale + offset_uv, mask, ddx * scale,
        ddy * scale).r;
}

// The same mask riding the current: both phases, crossfaded as the waves are.
fn foam_mask_flow(p: vec2<f32>, mask: u32, scale: f32, offset_uv: vec2<f32>, ddx: vec2<f32>,
    ddy: vec2<f32>, flowing: bool, ph: FlowPhases) -> f32 {
    if flowing {
        return foam_mask(p + ph.off_a, mask, scale, offset_uv, ddx, ddy) * ph.w_a
            + foam_mask(p + ph.off_b, mask, scale, offset_uv, ddx, ddy) * ph.w_b;
    }
    return foam_mask(p, mask, scale, offset_uv, ddx, ddy);
}

// A mask shown through a coverage: the cover raises a threshold through the painted values.
fn foam_cover(mask: f32, cover: f32) -> f32 {
    let c = saturate(cover);
    return smoothstep(1.0 - c, 1.0 - c + FOAM_SOFT, mask) * smoothstep(0.0, 0.08, c);
}

// Forever's shallow ("depth") foam: 1 on the last films of water, gone from about 0.3 yd.
fn depth_foam(depth: f32) -> f32 {
    return 1.0 - smoothstep(0.0, 1.0, (sqrt(max(depth, 0.0)) - 0.22) * 3.03);
}

// ── MONKEY (water W3): Forever's composite (STATIC-RESOURCE-MAP §1.4), per liquid type ────────
// The surface is WoW Forever's fullscreen water pass ported term by term, in LINEAR space (the
// scene copy and the fog arrive in the engine's gamma lane and are decoded / re-encoded around it):
//   T = exp(-th * scale * sigma)                      absorption over the Z-depth column th
//   scatter = C * (1 - T) * Ins                       Atlas-style in-scatter, Henyey-Greenstein sun
//   env = EnvBRDFApprox(F0 0.02) * intensity * sky(R, rough)       sky only, no Fresnel stack
//   sun = sunH * sunRadiance * lut(roughL, angle(R, L)) * glint    ONE lobe round R, no clamp
//   under = lerp(bed * T, foamLit, foamA) * (1 - Fhv * sunH)
//   out = scene + sat(2 th) * (scatter - scene + env + sun + under)   (alpha blend: alpha = sat(2 th))
// The per-type rows are Forever's `LiquidTypePBRWater` (232 B), rebuilt from its LiquidType DB2 by
// the mapping verified against live client memory (`forever_water_re/capture/liquid_pbrwater_struct.json`).
// Nine vec4 per type:
//   0 sigma.xyz, sigma scale        1 k1 k2 k3 k4              2 colA.xyz, colour-blend scale
//   3 colB.xyz, HG g                4 contact foam: strength, tiling, fade yd, scroll
//   5 rim foam: strength, tiling, extent yd, scroll           6 FFT foam alpha, uv scale, depth foam strength, tiling
//   7 foam tiling high, mid, low, depth-foam scroll           8 sun rough bias, env rough bias, env intensity, -
const WATER_TYPE_COUNT: u32 = 16u;
const WATER_TYPE_STRIDE: u32 = 9u;
const WATER_TYPE_IDS: array<u32, 16> = array<u32, 16>(1240u, 1324u, 1325u, 1288u, 1250u, 1344u, 1297u, 1313u, 1340u, 1337u, 1339u, 1343u, 1319u, 1350u, 1290u, 1354u);
var<private> WATER_TYPES: array<vec4<f32>, 144> = array<vec4<f32>, 144>(
    // 1240 PBRWater - Generic - Lake
    vec4<f32>(0.88608, 0.51805, 0.33388, 0.283),
    vec4<f32>(2.0, 2.0, 0.25, 9.0),
    vec4<f32>(0.33446, 0.52952, 0.84337, 2.657),
    vec4<f32>(0.16687, 0.45346, 0.72267, 0.477),
    vec4<f32>(0.84, 26.0, 1.0, 0.01),
    vec4<f32>(0.45, 36.0, 1.6, 0.015),
    vec4<f32>(0.9, 0.001, 1.0, 0.03),
    vec4<f32>(20.0, 18.0, 16.0, 0.001),
    vec4<f32>(-0.04, -0.03, 0.5, 0.0),
    // 1324 PBRWater - Generic - Lake - Forest
    vec4<f32>(0.88608, 0.51805, 0.33388, 0.283),
    vec4<f32>(2.0, 2.0, 0.25, 9.0),
    vec4<f32>(0.33446, 0.52952, 0.84337, 2.657),
    vec4<f32>(0.16687, 0.45346, 0.72267, 0.477),
    vec4<f32>(0.84, 26.0, 1.0, 0.01),
    vec4<f32>(0.45, 36.0, 1.6, 0.015),
    vec4<f32>(0.9, 0.001, 1.0, 0.03),
    vec4<f32>(20.0, 18.0, 16.0, 0.001),
    vec4<f32>(-0.04, -0.03, 0.3, 0.0),
    // 1325 PBRWater - Generic - Lake - Large
    vec4<f32>(0.88608, 0.51805, 0.33388, 0.283),
    vec4<f32>(2.0, 2.0, 0.25, 9.0),
    vec4<f32>(0.33446, 0.52952, 0.84337, 2.657),
    vec4<f32>(0.16687, 0.45346, 0.72267, 0.477),
    vec4<f32>(0.84, 26.0, 1.0, 0.01),
    vec4<f32>(0.45, 36.0, 1.6, 0.015),
    vec4<f32>(0.9, 0.001, 1.0, 0.03),
    vec4<f32>(20.0, 18.0, 16.0, 0.001),
    vec4<f32>(-0.04, -0.03, 0.9, 0.0),
    // 1288 PBRWater - Generic - River
    vec4<f32>(0.88608, 0.51805, 0.33388, 0.283),
    vec4<f32>(2.0, 2.0, 0.25, 9.0),
    vec4<f32>(0.33446, 0.52952, 0.84337, 2.657),
    vec4<f32>(0.16687, 0.45346, 0.72267, 0.477),
    vec4<f32>(0.92, 26.0, 1.2, 0.01),
    vec4<f32>(0.0, 36.0, 0.444, 0.015),
    vec4<f32>(0.9, 0.001, 1.0, 0.03),
    vec4<f32>(20.0, 18.0, 16.0, 0.001),
    vec4<f32>(-0.04, -0.03, 0.35, 0.0),
    // 1250 PBRWater - Generic - Ocean
    vec4<f32>(0.54092, 0.28453, 0.42684, 0.25),
    vec4<f32>(8.0, 4.0, 0.5, 1.2),
    vec4<f32>(0.06191, 0.40983, 0.44232, 6.0),
    vec4<f32>(0.02899, 0.15415, 0.20471, 0.75),
    vec4<f32>(0.639, 22.0, 15.0, 0.003),
    vec4<f32>(0.368, 22.5, 1.5, 0.015),
    vec4<f32>(0.8, -0.02, 1.0, 0.025),
    vec4<f32>(5.0, 12.0, 20.0, 0.001),
    vec4<f32>(-0.04, -0.03, 0.81, 0.0),
    // 1344 PBRWater - Stormwind - Canals
    vec4<f32>(0.82656, 0.72842, 0.57409, 0.3),
    vec4<f32>(0.5, 0.5, 0.5, 1.0),
    vec4<f32>(0.00716, 0.45346, 0.79692, 1.0),
    vec4<f32>(0.01266, 0.10363, 0.32973, 1.0),
    vec4<f32>(0.0, 50.0, 6.0, 0.025),
    vec4<f32>(0.0, 1.0, 1.0, 0.015),
    vec4<f32>(0.0, 0.1, 0.0, 1.0),
    vec4<f32>(250.0, 150.0, 75.0, 1.0),
    vec4<f32>(-0.02, -0.03, 0.6, 0.0),
    // 1297 PBRWater - Generic - Swamp - Green
    vec4<f32>(0.52956, 0.57949, 0.78424, 2.8),
    vec4<f32>(8.0, 2.4, 0.7, 3.0),
    vec4<f32>(0.25903, 0.32504, 0.10616, 1.5),
    vec4<f32>(0.12474, 0.17677, 0.04299, 0.5),
    vec4<f32>(2.5, 40.0, 2.1, 0.003),
    vec4<f32>(2.5, 34.0, 5.0, 0.002),
    vec4<f32>(2.0, 0.002, 1.0, 0.04),
    vec4<f32>(80.0, 75.0, 70.0, 0.001),
    vec4<f32>(-0.04, -0.03, 0.55, 0.0),
    // 1313 PBRWater - Generic - Swamp - Brown
    vec4<f32>(0.52956, 0.57949, 0.78424, 2.8),
    vec4<f32>(8.0, 2.4, 0.5, 3.0),
    vec4<f32>(0.25903, 0.32504, 0.10616, 1.5),
    vec4<f32>(0.12474, 0.17677, 0.04299, 0.5),
    vec4<f32>(2.5, 40.0, 2.1, 0.003),
    vec4<f32>(2.5, 34.0, 5.0, 0.002),
    vec4<f32>(2.0, 0.002, 1.0, 0.04),
    vec4<f32>(80.0, 75.0, 70.0, 0.001),
    vec4<f32>(-0.04, -0.03, 0.55, 0.0),
    // 1340 PBRWater - Generic - Lake - Dirty
    vec4<f32>(0.27733, 0.31297, 0.42684, 0.55),
    vec4<f32>(2.4, 0.5, 0.226, 2.0),
    vec4<f32>(0.9406, 0.55423, 0.28445, 4.0),
    vec4<f32>(0.5605, 0.29322, 0.10616, 0.5),
    vec4<f32>(1.4, 20.0, 1.0, 0.01),
    vec4<f32>(0.6, 25.0, 1.6, 0.015),
    vec4<f32>(2.0, 0.001, 2.0, 0.03),
    vec4<f32>(20.0, 18.0, 16.0, 0.001),
    vec4<f32>(-0.04, -0.03, 0.5, 0.0),
    // 1337 PBRWater - Feralas
    vec4<f32>(0.6364, 0.41403, 0.28453, 0.14),
    vec4<f32>(8.0, 1.0, 0.191, 2.0),
    vec4<f32>(0.07806, 0.43681, 0.21204, 4.0),
    vec4<f32>(0.02201, 0.17344, 0.11392, 0.5),
    vec4<f32>(0.826, 26.0, 1.0, 0.01),
    vec4<f32>(0.3, 36.0, 1.0, 0.015),
    vec4<f32>(0.699, 0.001, 0.837, 0.03),
    vec4<f32>(20.0, 18.0, 16.0, 0.001),
    vec4<f32>(-0.04, -0.03, 0.4, 0.0),
    // 1339 PBRWater - Desolace
    vec4<f32>(0.27733, 0.31297, 0.42684, 1.0),
    vec4<f32>(20.0, 0.5, 0.7, 1.0),
    vec4<f32>(0.28445, 0.15106, 0.06191, 0.3),
    vec4<f32>(0.5605, 0.23883, 0.05284, 0.508),
    vec4<f32>(0.5, 8.0, 1.4, 0.003),
    vec4<f32>(0.27, 36.0, 1.0, 0.002),
    vec4<f32>(0.0, 0.001, 1.1, 0.03),
    vec4<f32>(80.0, 75.0, 70.0, 0.001),
    vec4<f32>(-0.01, -0.03, 0.3, 0.0),
    // 1343 PBRWater - Generic - SpringWater - ClearSkies
    vec4<f32>(0.89129, 0.52382, 0.33388, 0.16),
    vec4<f32>(8.0, 1.0, 0.353, 3.0),
    vec4<f32>(0.33922, 0.60548, 1.0, 2.5),
    vec4<f32>(0.04299, 0.27583, 0.5418, 0.62),
    vec4<f32>(0.5, 40.0, 2.0, 0.01),
    vec4<f32>(0.35, 36.0, 1.0, 0.015),
    vec4<f32>(1.0, 0.001, 1.0, 0.03),
    vec4<f32>(16.0, 20.0, 15.0, 0.001),
    vec4<f32>(-0.04, -0.03, 0.75, 0.0),
    // 1319 PBRWater - Generic - SpringWater - Forest
    vec4<f32>(0.89129, 0.52382, 0.33388, 0.16),
    vec4<f32>(8.0, 1.0, 0.353, 3.0),
    vec4<f32>(0.33922, 0.60548, 1.0, 2.5),
    vec4<f32>(0.04299, 0.27583, 0.5418, 0.62),
    vec4<f32>(0.5, 40.0, 2.0, 0.01),
    vec4<f32>(0.35, 36.0, 1.0, 0.015),
    vec4<f32>(1.1, 0.001, 1.1, 0.03),
    vec4<f32>(16.0, 20.0, 15.0, 0.001),
    vec4<f32>(-0.04, -0.03, 0.27, 0.0),
    // 1350 PBRWater - Orgrimmar
    vec4<f32>(0.82656, 0.72842, 0.57409, 1.0),
    vec4<f32>(0.5, 0.5, 0.5, 1.0),
    vec4<f32>(0.00716, 0.45346, 0.79692, 1.0),
    vec4<f32>(0.01266, 0.10363, 0.32973, 1.0),
    vec4<f32>(0.0, 50.0, 6.0, 0.025),
    vec4<f32>(0.0, 1.0, 1.0, 0.015),
    vec4<f32>(0.0, 0.1, 0.0, 1.0),
    vec4<f32>(250.0, 150.0, 75.0, 1.0),
    vec4<f32>(-0.02, 0.05, 0.6, 0.0),
    // 1290 PBRWater - WMO - Interior
    vec4<f32>(0.38793, 0.28453, 0.54092, 0.65),
    vec4<f32>(1.0, 0.419, 0.134, 1.5),
    vec4<f32>(0.2468, 0.52344, 1.0, 2.65),
    vec4<f32>(0.01891, 0.23883, 0.5418, 0.5),
    vec4<f32>(0.82, 50.0, 1.8, 0.01),
    vec4<f32>(0.5, 36.0, 1.6, 0.015),
    vec4<f32>(1.4, 0.001, 1.0, 0.03),
    vec4<f32>(20.0, 18.0, 16.0, 0.01),
    vec4<f32>(-0.01, -0.03, 0.4, 0.0),
    // 1354 PBRWater - WMO - Interior - Murky
    vec4<f32>(0.38793, 0.28453, 0.54092, 3.0),
    vec4<f32>(1.0, 0.419, 0.134, 1.5),
    vec4<f32>(0.2468, 0.52344, 1.0, 2.65),
    vec4<f32>(0.01891, 0.23883, 0.5418, 0.5),
    vec4<f32>(0.82, 50.0, 1.8, 0.01),
    vec4<f32>(0.5, 36.0, 1.6, 0.015),
    vec4<f32>(1.4, 0.001, 1.0, 0.03),
    vec4<f32>(20.0, 18.0, 16.0, 0.01),
    vec4<f32>(-0.01, -0.03, 0.4, 0.0),
);

// The row index of a LiquidType id (an unknown id falls back to 1240, Generic Lake).
fn water_type_index(id: u32) -> u32 {
    for (var i = 0u; i < WATER_TYPE_COUNT; i += 1u) {
        if WATER_TYPE_IDS[i] == id { return i; }
    }
    return 0u;
}

// WHICH liquid type this surface is. Until the chunks carry their own LiquidType id (phase 2) it is
// picked from what the surface is: the sea -> 1250, a WMO pool or canal -> 1290, water with an
// authored current -> 1288, still inland water -> 1240. `type_override` (the tune file) forces one.
fn water_pick_type(ocean: bool, flowing: bool) -> u32 {
    let forced = u32(max(water.tune_c.w, 0.0));
    if forced != 0u { return forced; }
    if ocean { return 1250u; }
    if water.lane.x > 0.5 { return 1290u; }
    if flowing { return 1288u; }
    return 1240u;
}

const ABSORB_MAX_PATH: f32 = 200.0;
// Fresnel at normal incidence and the roughness under foam.
const WATER_F0: f32 = 0.02;
const FOAM_ROUGHNESS: f32 = 0.8;
// The sun LUT stand-in: Forever's `t6` is unrecovered, so the lobe is a GGX over the angle between
// the reflection vector and the sun, widened by the sun's disk and scaled by one constant.
// `LUT_NORM` scales the BRDF lobe (D/4, peak ~15 at roughness 0.27) so `glint_scale` 1 is not blinding.
const LUT_NORM: f32 = 0.02;
const MOON_SPEC_GAIN: f32 = 1.2;
// Forever's refraction: offset = 0.005 * slope * min(50, thickness), screen units.
const REFRACT_GAIN: f32 = 0.005;
const REFRACT_PATH_MAX: f32 = 50.0;
const PI: f32 = 3.14159265;

fn gamma_to_lin(v: vec3<f32>) -> vec3<f32> {
    let c = max(v, vec3<f32>(0.0));
    return select(pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4)), c / 12.92,
        c <= vec3<f32>(0.04045));
}

fn lin_to_gamma(v: vec3<f32>) -> vec3<f32> {
    let c = max(v, vec3<f32>(0.0));
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055), 12.92 * c,
        c <= vec3<f32>(0.0031308));
}

// Forever's Henyey-Greenstein, un-normalised (the 1/4pi sits in the caller).
fn hg_forever(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4), 1.5);
}

// Karis' analytic fit of the split-sum environment BRDF, for a dielectric of reflectance f0.
fn env_brdf_approx(f0: f32, rough: f32, nov: f32) -> f32 {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = rough * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * nov)) * r.x + r.y;
    let ab = vec2<f32>(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + ab.y;
}

// The sun's glint lobe: a pre-integrated GGX over the angle between the reflection vector R and
// the light, `d = dot(R, L)`. alpha = max(rough^2, 1e-3), widened by the sun's disk (a mirror then
// shows a disk of `disk_deg` degrees across: half-angle spread = disk radius / 2, so
// alpha_eff^2 = alpha^2 + (radius/2)^2), normalised like a BRDF lobe (D/4), no Fresnel, no N.L.
fn sun_lobe(rough: f32, d: f32, disk_deg: f32) -> f32 {
    if d <= 0.0 { return 0.0; }
    let alpha = max(rough * rough, 1e-3);
    let radius = disk_deg * (PI / 360.0);
    let a2 = alpha * alpha + 0.25 * radius * radius;
    let cos2_h = 0.5 * (1.0 + d);
    let den = cos2_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * den * den) * 0.25 * LUT_NORM;
}

// The zone's sky at a reflected direction, LINEAR (the dome's rows are linear), clamped above the
// horizon as Forever's cubemap read is, and blurred toward the dome's mid-sky by the roughness
// (a rough surface sees the average of a wide cone of sky).
fn water_sky_lin(r: vec3<f32>, rough: f32) -> vec3<f32> {
    let y = max(r.y, 0.03);
    let sharp = mix(water.sky_horizon.rgb, water.sky_zenith.rgb, clamp(y * 1.4, 0.0, 1.0));
    let wide = mix(water.sky_horizon.rgb, water.sky_zenith.rgb, 0.45);
    return mix(sharp, wide, saturate(rough * 1.3));
}

// ── HIGH: screen-space reflection of the scenery ─────────────────────────────────────────────
// Portions derived from WarcraftXL wxl-experimental-water by iThorgrim, used with permission
// (`shaders/Surface.ps.hlsl`: reflect the scene copy along an almost-planar normal carrying only a
// fraction of the waves, masked by the screen edge and by rays that turn back toward the eye).
// WXL takes one probe a fixed distance down the ray; with the scene depth already in hand, High
// marches the ray against it instead, so a bank reflects at the right place, not at a guess.
const SSR_STEPS: i32 = 32;
const SSR_FIRST_YD: f32 = 0.35;     // first step; each next one is SSR_GROWTH times longer
const SSR_GROWTH: f32 = 1.20;       // 32 steps reach ~600 yd; bisection restores the precision
const SSR_REFINE: i32 = 5;          // bisections between the last miss and the hit
const SSR_RIPPLE: f32 = 0.35;       // share of the wave normal the reflected ray sees (WXL ssrRipple)
// MONKEY (ssr stretch): how far a bisected hit may still sit BEHIND the depth it landed on. The
// march's candidate test is loose (it must catch a surface between two long steps), so a ray that
// merely passed behind a thin object - a dock deck, a plank, a post - converged onto that object's
// silhouette, and every water pixel whose ray went under the deck read the same edge pixel: the
// reflection smeared down the lake (owner screenshot, Lakeshire docks). A real hit converges onto
// the surface itself, so after the bisection the ray is behind it by no more than the last
// interval's own depth change; anything deeper is a ray that went behind an occluder and marches on.
const SSR_HIT_SLACK_YD: f32 = 0.25;
const SSR_HIT_SLACK_REL: f32 = 0.015;

// The scene's view distance under the point `pos`, and that point's own; x = scene, y = ray,
// z = 1 when `pos` is on screen. Sky pixels report no surface.
fn ssr_probe(pos: vec3<f32>, dims: vec2<f32>) -> vec4<f32> {
    let clip = view.clip_from_world * vec4<f32>(pos, 1.0);
    if clip.w <= 0.0 { return vec4<f32>(0.0); }
    let ndc = clip.xyz / clip.w;
    if abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 { return vec4<f32>(0.0); }
    let uv = ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    let px = clamp(vec2<i32>(uv * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
    let scene = textureLoad(scene_depth, px, 0).r;
    if scene <= 0.0 { return vec4<f32>(1e9, water_view_distance(ndc.z), 1.0, 0.0); }
    return vec4<f32>(water_view_distance(scene), water_view_distance(ndc.z), 1.0, 0.0);
}

// x/y/z = the reflected scene colour (gamma lane), w = how much of it to trust (0 = use the sky).
fn water_ssr(origin: vec3<f32>, dir: vec3<f32>) -> vec4<f32> {
    let dims = vec2<f32>(textureDimensions(scene_depth));
    var step_len = SSR_FIRST_YD;
    var along = 0.0;
    var last_miss = 0.0;
    // MONKEY (ssr stretch): the scene depth of the occluder the ray is passing behind, 0 when none.
    var hidden_by = 0.0;
    for (var i = 0; i < SSR_STEPS; i += 1) {
        along += step_len;
        let probe = ssr_probe(origin + dir * along, dims);
        if probe.z < 0.5 { break; }                       // left the screen: nothing to show
        let behind = probe.y - probe.x;
        // Out from behind the occluder: in front of the depth again, or over another surface.
        if hidden_by > 0.0 && (behind <= 0.0 || abs(probe.x - hidden_by) > 1.0 + 0.05 * hidden_by) {
            hidden_by = 0.0;
        }
        if hidden_by == 0.0 && behind > 0.0 && behind < 2.0 + 0.1 * probe.x + step_len {
            // Bisect back toward the last miss, so the reflection sits on the surface it hit.
            var lo = last_miss;
            var hi = along;
            var at_hi = probe;
            for (var k = 0; k < SSR_REFINE; k += 1) {
                let mid = 0.5 * (lo + hi);
                let m = ssr_probe(origin + dir * mid, dims);
                if m.y > m.x { hi = mid; at_hi = m; } else { lo = mid; }
            }
            // MONKEY (ssr stretch): a converged hit, or a ray that slipped behind an occluder?
            if at_hi.y - at_hi.x > SSR_HIT_SLACK_YD + SSR_HIT_SLACK_REL * at_hi.x + (hi - lo) {
                hidden_by = at_hi.x;
                last_miss = along;
                step_len *= SSR_GROWTH;
                continue;
            }
            let clip = view.clip_from_world * vec4<f32>(origin + dir * hi, 1.0);
            let uv = (clip.xy / clip.w) * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
            let px = clamp(vec2<i32>(uv * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
            // Fade toward the screen edges (the top one widest: reflections run off it) and with
            // distance, so a missing reflection hands over to the sky instead of cutting off.
            let edge = smoothstep(0.0, 0.06, min(uv.x, 1.0 - uv.x))
                * smoothstep(0.0, 0.22, uv.y) * smoothstep(0.0, 0.06, 1.0 - uv.y);
            let trust = edge * (1.0 - smoothstep(450.0, 600.0, hi));
            return vec4<f32>(textureLoad(scene_colour, px, 0).rgb, trust);
        }
        last_miss = along;
        step_len *= SSR_GROWTH;
    }
    return vec4<f32>(0.0);
}

// ── HIGH (planar): the mirrored view ──────────────────────────────────────────────────────────
// MONKEY (planar water): `liquid/mirror.rs` renders the scene once more from the eye reflected in
// the water plane near the camera (clipped at that plane, rolled half a turn so it stays a proper
// rotation), into binding 107. Seen from that camera a point X lands where the world camera would
// see X's mirror image, upside down: so the mirror is read at the flipped screen position of the
// reflected point. On the plane that is the water pixel's own position; the ripple moves the read
// by the bent ray's offset a few yards out, world-anchored like the refraction bend.
const PLANAR_RIPPLE_YD: f32 = 2.5;
// The reflectivity floor the mirror is shown at (the screen-space path's floor where it found a hit).
const PLANAR_FLOOR: f32 = 0.42;

// The mirror at a texture coordinate, bilinear by hand (it is bound unfiltered, as 103/106 are).
fn planar_fetch(uv: vec2<f32>) -> vec3<f32> {
    let dims = vec2<f32>(textureDimensions(mirror_colour));
    let p = clamp(uv * dims - vec2<f32>(0.5), vec2<f32>(0.0), dims - vec2<f32>(1.0));
    let i = vec2<i32>(floor(p));
    let f = p - floor(p);
    let top = vec2<i32>(dims) - vec2<i32>(1);
    let a = textureLoad(mirror_colour, i, 0).rgb;
    let b = textureLoad(mirror_colour, min(i + vec2<i32>(1, 0), top), 0).rgb;
    let c = textureLoad(mirror_colour, min(i + vec2<i32>(0, 1), top), 0).rgb;
    let d = textureLoad(mirror_colour, min(i + vec2<i32>(1, 1), top), 0).rgb;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// rgb = the reflected scene (gamma lane, already fogged over the whole path); w = how far this
// surface lies on the mirrored plane (0: another sheet of water, keep the screen-space march).
fn water_planar(pos: vec3<f32>, flat_dir: vec3<f32>, ripple_dir: vec3<f32>, tolerance: f32)
    -> vec4<f32> {
    if water.mirror.x < 0.5 { return vec4<f32>(0.0); }
    let plane = water.mirror.y;
    let on_plane = 1.0 - smoothstep(tolerance, 3.0 * tolerance, abs(pos.y - plane));
    if on_plane <= 0.0 { return vec4<f32>(0.0); }
    let s = pos + (ripple_dir - flat_dir) * PLANAR_RIPPLE_YD;
    let clip = view.clip_from_world * vec4<f32>(s.x, 2.0 * plane - s.y, s.z, 1.0);
    if clip.w <= 0.0 { return vec4<f32>(0.0); }
    let ndc = clip.xy / clip.w;
    // The world view's uv is (ndc.x, -ndc.y) * 0.5 + 0.5; the mirror's is that, upside down.
    let uv = clamp(ndc * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    return vec4<f32>(planar_fetch(uv), on_plane);
}

// Reverse-Z perspective: valid for both finite and infinite far planes. For z_view = -distance,
// depth = -P22 + P32 / distance. Do not use a forward-Z near/far approximation.
fn water_view_distance(depth: f32) -> f32 {
    return view.clip_from_view[3][2] / max(depth + view.clip_from_view[2][2], 1e-7);
}

// ── MONKEY (bugfix B021): the surface seen from BELOW ─────────────────────────────────────────
// Everything above is measured as if the eye were above the water: from below, the scenery past
// the surface is ABOVE it, the column clamps to zero and the body goes fully transparent - only
// the sky (no depth) kept a surface, so a lake ringed by trees showed no surface at all and the
// shore looked flooded. From below a real surface is two things: Snell's window, a cone of about
// 48.6 degrees round the normal through which the world above is seen, bent; and outside it total
// internal reflection - a moving mirror of the deep, which reads as the water's own colour.
const UNDERSIDE_IOR: f32 = 1.333;
const UNDERSIDE_RIPPLE: f32 = 2.2;      // the ceiling's ripples, stronger than the slope above
const UNDERSIDE_BEND: f32 = 0.024;      // the window's bend cap, viewport heights
fn water_underside(in: WaterFragment, pixel: vec2<i32>, surf_grad: vec2<f32>, to_view: vec3<f32>,
    fog: vec4<f32>, eye_pos: vec3<f32>) -> vec4<f32> {
    let n_air = normalize(vec3<f32>(-surf_grad.x * UNDERSIDE_RIPPLE, 1.0,
        -surf_grad.y * UNDERSIDE_RIPPLE));
    let up_ray = -to_view;
    let cos_i = clamp(dot(up_ray, n_air), 0.0, 1.0);
    let sin_t = UNDERSIDE_IOR * sqrt(max(1.0 - cos_i * cos_i, 0.0));
    let cos_t = sqrt(max(1.0 - sin_t * sin_t, 0.0));
    // Fresnel on the air side (Schlick), and the window's rim softened over the last few degrees.
    let fresnel = 0.02 + 0.98 * pow(1.0 - cos_t, 5.0);
    let window = 1.0 - smoothstep(0.90, 1.0, sin_t);
    let transmit = window * (1.0 - fresnel);
    // The world above, bent by the ripples and refused where the bent sample lands on something
    // in front of the surface (a swimmer's own legs), as the refraction from above is.
    let view_n = (view.view_from_world * vec4<f32>(n_air, 0.0)).xy;
    let bend_px = clamp(view_n * vec2<f32>(1.0, -1.0) * view.viewport.w * 0.35
            * (10.0 / max(length(eye_pos), 6.0)),
        vec2<f32>(-UNDERSIDE_BEND * view.viewport.w), vec2<f32>(UNDERSIDE_BEND * view.viewport.w));
    let colour_top = vec2<i32>(textureDimensions(scene_colour)) - vec2<i32>(1);
    let bent = clamp(pixel + vec2<i32>(round(bend_px)), vec2<i32>(0), colour_top);
    let bent_depth = textureLoad(scene_depth, bent, 0).r;
    let src = select(clamp(pixel, vec2<i32>(0), colour_top), bent, bent_depth < in.clip_position.z);
    let src_depth = textureLoad(scene_depth, src, 0).r;
    var through = textureLoad(scene_colour, src, 0).rgb;
    let to_light = normalize(water.celestial.xyz);
    let out_ray = refract(up_ray, -n_air, UNDERSIDE_IOR);  // water to air; zero past the window
    if src_depth <= 0.0 {
        // Bare sky: the dome behind was drawn under the submerged fog, so the window shows the
        // zone's own sky rows, fogged only over the eye's path to the surface.
        let sky_y = clamp(out_ray.y * 1.4, 0.0, 1.0);
        let sky_linear = mix(water.sky_horizon.rgb, water.sky_zenith.rgb, sky_y);
        let sky = select(12.92 * sky_linear,
            1.055 * pow(max(sky_linear, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055,
            sky_linear > vec3<f32>(0.0031308));
        // The sun (or moon) seen through the window, small and soft; the scene light is its colour.
        let disc = pow(max(dot(out_ray, to_light), 0.0), 220.0)
            * smoothstep(-0.02, 0.1, to_light.y) * select(1.0, 0.35, water.celestial.w > 0.5);
        through = mix(fog.rgb, sky + water_light[1].rgb * disc, fog.w);
    }
    // Outside the window: the deep, mirrored. The submerged fog colour IS what the eye sees down
    // there; the ripples brighten and darken it so the ceiling reads as a moving surface.
    let slope = surf_grad * UNDERSIDE_RIPPLE;
    let shimmer = 0.80 + 0.9 * clamp(dot(slope, vec2<f32>(0.6, 0.8)), -0.25, 0.25)
        + 1.2 * min(dot(slope, slope), 0.12);
    let deep = fog.rgb * shimmer;
    // The window's rim, where the world above is squeezed into a bright ring.
    let rim = smoothstep(0.80, 0.96, sin_t) * window * 0.25;
    let rgb = mix(deep, through, transmit) + rim * mix(fog.rgb, vec3<f32>(1.0), 0.5) * fog.w;
    return vec4<f32>(rgb, 1.0);
}

// ══ MONKEY (water W4-A): WoW Forever's three water shaders, translated line for line ══════════
// Source: WoW Forever's disassembled shaders - vertex `vertex_unknown_7552022_*_000`,
// prepass `pixel_unknown_7552032_*_000`, composite `pixel_unknown_7552027_*_002` (no CSM shadow,
// no volume loop). Forever draws the water in three passes (VS + prepass into four targets, then
// a fullscreen composite); ours is one forward pass, so `enhanced_water_forever` computes the
// prepass targets RT0..RT3 in locals and then runs the composite on them, in the same order, with
// the same literals and clamps. The `%n` tags name the DXIL value a line reproduces. Inputs we do
// not have are named where they are used, with the closest real input standing in:
//   LiquidTypePBRWater (t1/t8)  -> `WATER_TYPES` rows (rebuilt from the DB2, verified in memory)
//   FFT maps t5 / t6 / t2       -> `fft_layers` sets 0 / 1 / 2 (`water_fft.wgsl`, `fft.rs`)
//   painted foam array t8 (RGBA)-> `foam_masks` (the alpha channels only): rgb = white stand-in
//   per-tile depth map (VS t3)  -> MONKEY (water W4-B): the same map, baked at runtime from the
//                                  terrain and liquid heights (`liquid/shore.rs`, binding 111,
//                                  `water_field`): .r shore distance, .g water depth. Until a tile's
//                                  bake lands (and on WMO water) the old stand-ins: the authored
//                                  depth byte / the bed depth, the depth over the bed slope
//   flow map (VS t4)            -> the authored current (`liquid/flow.rs`: Forever's own maps
//                                  where present; `flow.z` IS Forever's |v| / sqrt 2 speed)
//   sky cubemap t7              -> the zone's sky rows (`water_sky_lin`), mip 99 = their average
//   sun LUT t6                  -> `sun_lobe` (GGX stand-in, `glint_scale` for b0[36].x)
//   volumetric fog t16          -> our distance fog (`water_fog`), un-applied at the bed and
//                                  re-applied at the water exactly as Forever does with t16
//   b0[19] sun radiance         -> the scene sun colour, linear, desaturated by `sun_sat`
// Retained benilla terms (not in Forever's shaders, marked where they stand): rain rings, the
// planar mirror on High (owner's choice), torch speculars, the view from below (B021), the reed
// ring for contact foam, the silhouette guard on the refraction (B025), the interior MOMT tint.

// The FFT maps per layer (`benilla_assets::WATER_FFT_SETS`): set 0 = slope (t5), set 1 = foam
// (t6), set 2 = displacement (VS t2).
const FFT_SET_FOAM: u32 = 7u;
const FFT_SET_DISP: u32 = 14u;
// Forever's flow cycle (VS `frac(b0[19].x)`): `liquid/flow.rs` FOREVER_FLOW_CYCLE_S, the seconds
// a flow-map unit takes to move the water 50 yd.
const FOREVER_FLOW_CYCLE_S: f32 = 10.0;
// LiquidTypePBRWater byte 140 (`1 + sb[140] * flowSpeed`, the FFT amplitude's flow gain) is not in
// the rebuilt rows: 1.0 stands in.
const FOREVER_FLOW_AMP: f32 = 1.0;
// The ADT / WMO liquid lattice (yd between vertices): the vertex stage reads the displacement at
// the mip this grid resolves (Forever's quadtree tessellates to its own LEVEL_SCALES; ours is
// fixed, and mip 0 on a 4 yd grid would alias into a jitter).
const WATER_VERTEX_YD: f32 = 4.1666665;
// Forever's foam UV origin: 17066.7 = 32 x 533.33 yd, 0.001875 = 1 / 533.33.
const FOREVER_UV_ORIGIN: f32 = 17066.7;
const FOREVER_UV_SCALE: f32 = 0.001875;

// The VS flow phases (7552022 %211..%224): offset per cycle x frac(t) and x frac(t + 0.5), blend
// |frac(t) - 0.5| x 2 (the prepass weight of phase B). Our flow is a velocity (yd/s), so the per
// cycle offset is velocity x cycle, sampled UPSTREAM so the pattern moves with the water.
fn forever_flow_phases(flow_v: vec2<f32>, t: f32) -> FlowPhases {
    let cyc = t / FOREVER_FLOW_CYCLE_S;
    let fa = fract(cyc);                        // %212
    let fb = fract(cyc + 0.5);                  // %213
    let off = -flow_v * FOREVER_FLOW_CYCLE_S;   // (G * 99.6094 - 50, 50 - R * 99.6094)
    let blend = abs(fa - 0.5) * 2.0;            // %220
    return FlowPhases(off * fa, off * fb, 1.0 - blend, blend);
}

// The per-layer weight, VS %255..%271 = prepass %58..%76:
// sat(tanh(clamp(2 depth 2pi / L, +-40)) (1 - 800/L^2) + 800/L^2) x (1 + sb[140] flowSpeed).
// `wave_gain` (tune) scales it: Forever's spectrum amplitude normalisation was not recovered, and
// it is the one knob that stands in for it.
// MONKEY (water W5): the gain is `wave_gain_at`: the open sea takes `sea_gain`, not the lakes' one.
fn forever_weight(depth: f32, size: f32, flow_n: f32, ocean: bool) -> f32 {
    let floor_amp = 800.0 / (size * size);                                   // %65
    let x = clamp(2.0 * depth * (6.28319 / size), -40.0, 40.0);               // %68..%70
    return saturate(tanh(x) * (1.0 - floor_amp) + floor_amp)                  // %75
        * (1.0 + FOREVER_FLOW_AMP * flow_n) * wave_gain_at(depth, ocean);     // %76
}

// MONKEY (water W5, owner 2026-11-21 "Forever looks like actual physical waves"): the shipped
// `wave_gain` 0.3 was tuned on calm Crystal Lake and also flattened the open sea to Hs ~0.4 yd.
// The sea now ramps from the lake gain at the waterline to `sea_gain` (1.0: the calibrated
// spectrum, Hs ~1.3 yd in fine weather; the wind scales it in `liquid/fft.rs`) over SEA_RAMP_D0..D1
// yards of water: the shallows keep the shipped look and no big swell runs through a beach (the
// depth rule alone keeps 78 % of a 32 yd layer at zero depth).
const SEA_RAMP_D0: f32 = 0.5;
const SEA_RAMP_D1: f32 = 6.0;
fn sea_ramp(depth: f32) -> f32 {
    return smoothstep(SEA_RAMP_D0, SEA_RAMP_D1, depth);
}
fn wave_gain_at(depth: f32, ocean: bool) -> f32 {
    let lake = max(water.tune_d.y, 0.0);
    if !ocean {
        return lake;
    }
    return mix(lake, max(water.tune_f.x, 0.0), sea_ramp(depth));
}

// Which FFT layers this surface draws (Forever: LiquidTypePBRWater bytes 176..204 per type).
fn forever_first_layer(ocean: bool) -> u32 {
    return select(FFT_LAKE_FIRST, FFT_OCEAN_FIRST, ocean);
}
fn forever_layer_count(ocean: bool) -> u32 {
    return select(3u, select(3u, 4u, water.mode.x > 1.5), ocean);
}

// MONKEY (water W4-B): Forever's per-tile depth / shore map (VS 7552022 `t3`, slice from the tile
// record, `SampleLevel` mip 0 at the tile-local UV). Ours is built from the terrain
// (`liquid/shore.rs`): the 64 x 64 table in layer 0 names the tile's layer (0 = none), each layer is
// 257 x 257 vertex-aligned texels over the tile (2.083 yd), so neighbouring tiles share their edge
// texels and the filtered value is seamless. ADT water only: WMO liquid floats over terrain that is
// not its floor. Returns (signed shore distance yd, water depth yd, 1 = mapped).
const SHORE_ZERO_YD: f32 = 17066.666;
const SHORE_TILE_YD: f32 = 533.33333;
const SHORE_RES: f32 = 256.0;
const SHORE_SIDE: f32 = 257.0;
fn water_field(xz: vec2<f32>) -> vec3<f32> {
    if water.lane.x > 0.5 {
        return vec3<f32>(0.0);
    }
    // Bevy XZ -> ADT tile (x col, y row): col = (Z0 - wowY) / T = (Z0 + bevy.x) / T, row likewise.
    let g = (vec2<f32>(SHORE_ZERO_YD) + xz) / SHORE_TILE_YD;
    let tile = floor(g);
    if any(tile < vec2<f32>(0.0)) || any(tile > vec2<f32>(63.0)) {
        return vec3<f32>(0.0);
    }
    let layer = textureLoad(shore_maps, vec2<i32>(tile), 0, 0).r;
    if layer < 0.5 {
        return vec3<f32>(0.0);
    }
    let uv = ((g - tile) * SHORE_RES + 0.5) / SHORE_SIDE;
    let s = textureSampleLevel(shore_maps, fft_sampler, uv, i32(layer + 0.5), 0.0).rg;
    return vec3<f32>(s, 1.0);
}

// The water depth the VS weights see (7552022 reads the depth map's .g; no map -> 1e32): MONKEY
// (water W4-B) the baked map's depth; until a tile's bake lands, the authored ADT depth byte (ocean
// byte/255 ~ 148 yd at 1.0); WMO liquid carries an opacity ramp, not a depth, so it takes
// Forever's no-map value.
fn forever_vertex_depth(authored: f32, xz: vec2<f32>) -> f32 {
    if water.lane.x < 0.5 {
        let field = water_field(xz);
        if field.z > 0.5 {
            return max(field.y, 0.0);
        }
        return clamp(authored, 0.0, 1.0) * 148.0;
    }
    return 1e32;
}

// 7552022 %241..%324: sum over the layers of w x (Dx, Dy, h) from the displacement map, both flow
// phases blended when the water moves; returned in Bevy axes (x = Dx, y = h, z = Dz).
// MONKEY (water W5): `spacing` = the lattice the caller resolves (yd; the mip follows it), and the
// sea's horizontal displacement is scaled by `sea_chop`: sharp crests and round troughs without the
// geometry folding through itself (the Jacobian foam keeps the FFT's full chop).
fn forever_fft_disp_at(xz: vec2<f32>, depth: f32, flow: vec4<f32>, ocean: bool,
    spacing: f32) -> vec3<f32> {
    let first = forever_first_layer(ocean);
    let count = forever_layer_count(ocean);
    let flow_n = select(saturate(flow.z), 0.0, ocean);
    let flowing = dot(flow.xy, flow.xy) > 0.0;
    let ph = forever_flow_phases(flow.xy, water_time());
    let n_tex = f32(textureDimensions(fft_layers).x);
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < count; i += 1u) {
        let layer = first + i;
        let size = FFT_TILE_SIZE[layer];
        let w = forever_weight(depth, size, flow_n, ocean);
        let lod = max(log2(spacing * n_tex / size), 0.0);
        var s = textureSampleLevel(fft_layers, fft_sampler, (xz + ph.off_a) / size,
            FFT_SET_DISP + layer, lod).xyz;
        if flowing {
            let b = textureSampleLevel(fft_layers, fft_sampler, (xz + ph.off_b) / size,
                FFT_SET_DISP + layer, lod).xyz;
            s = mix(s, b, ph.w_b);                                            // %306..%308
        }
        sum += s * w;                                                         // %309..%314
    }
    let chop = select(1.0, max(water.tune_f.y, 0.0), ocean);                 // MONKEY (water W5)
    return vec3<f32>(sum.x * chop, sum.z, sum.y * chop);
}

// 7552022 %237/%238 (fade in past 8 yd of view depth) and %331..%336 (x b0[19].y = `disp_gain`).
// MONKEY (water W5): `spacing` as `forever_fft_disp_at`, and ADT water dies over the last
// SHORE_DISP_YD of depth, so no vertex at (or under) the waterline is lifted or pushed through the
// beach by the sea's real swell.
const SHORE_DISP_YD: f32 = 1.5;
fn forever_fft_displacement(xz: vec2<f32>, authored_depth: f32, flow: vec4<f32>,
    world_pos: vec3<f32>, spacing: f32) -> vec3<f32> {
    let vz = -(view.view_from_world * vec4<f32>(world_pos, 1.0)).z;          // %155
    let fade = saturate(vz * 0.125);                                          // %238
    if fade <= 0.0 { return vec3<f32>(0.0); }
    let ocean = water.lane.y > 0.5 && water.lane.x < 0.5;
    let depth = forever_vertex_depth(authored_depth, xz);
    let shore = select(1.0, smoothstep(0.0, SHORE_DISP_YD, depth), water.lane.x < 0.5);
    return forever_fft_disp_at(xz, depth, flow, ocean, spacing) * (fade * shore)
        * water.tune_e.x;
}

// MONKEY (water W5): the fine near lattice (`liquid/lod.rs`, 4x subdivided, FINE_MARK 0.5 in UV1.y,
// stitch tags >= 1) is always fine within its 64 yd enter ring; there the displacement takes the
// detail of the 1 yd lattice (so the short, steep sea waves move geometry). It blends back to the
// coarse sampling, and to the edge stitch, between FINE_DETAIL_IN and FINE_DETAIL_OUT yards (XZ,
// as the LOD measures), so at the border to a coarse neighbour (beyond 64 yd) both sides agree.
const FINE_SPACING_YD: f32 = 1.0416666;
const FINE_DETAIL_IN: f32 = 40.0;
const FINE_DETAIL_OUT: f32 = 60.0;

// The vertex hook (`liquid.wgsl`): Forever's FFT displacement of the water mesh, Enhanced and High
// on the `forever` path; zero on Classic, magma/slime and the W3 path. A tagged fine boundary
// vertex follows the straight edge between its two coarse endpoints (as `water_swell`). The
// swimmer bob (`liquid/waves.rs`) does not mirror it: it is visual only (a few hands at most).
fn water_fft_displace(xz: vec2<f32>, authored_depth: f32, stitch: f32, flow: vec4<f32>,
    world_pos: vec3<f32>) -> vec3<f32> {
    if !(water.lane.z < 0.5 && water.mode.x > 0.5 && water.tune_e.y < 0.5) {
        return vec3<f32>(0.0);
    }
    // MONKEY (water W5): how far into the coarse sampling this vertex is (1 = coarse).
    let fine = stitch > 0.25;
    let coarse_k = select(1.0,
        smoothstep(FINE_DETAIL_IN, FINE_DETAIL_OUT, distance(xz, view.world_position.xz)), fine);
    let spacing = mix(FINE_SPACING_YD, WATER_VERTEX_YD, coarse_k);
    let own = forever_fft_displacement(xz, authored_depth, flow, world_pos, spacing);
    if stitch >= 1.0 && coarse_k > 0.0 {
        let lane = u32(floor(stitch));
        let along = fract(stitch);
        var direction = vec2<f32>(1.0, 0.0);
        if lane == 2u { direction = vec2<f32>(-1.0, 0.0); }
        if lane == 3u { direction = vec2<f32>(0.0, 1.0); }
        if lane == 4u { direction = vec2<f32>(0.0, -1.0); }
        let lo = xz - direction * along * WATER_VERTEX_YD;
        let hi = lo + direction * WATER_VERTEX_YD;
        let stitched = mix(forever_fft_displacement(lo, authored_depth, flow, world_pos, spacing),
            forever_fft_displacement(hi, authored_depth, flow, world_pos, spacing), along);
        return mix(own, stitched, coarse_k);
    }
    return own;
}

// The horizontal distance (yd) from this point to the shore, Forever's per-tile depth map `.r`
// (VS t3 -> prepass input3.z). MONKEY (water W4-B): the baked map (`water_field`, the signed
// distance clamped at the waterline); unmapped (a bake still pending, WMO water) the W3 stand-in:
// the depth over the bed's own gradient (a flat bed has no shore, so no rim).
fn shore_distance_yd(vertical_depth: f32, bed_slope: f32, xz: vec2<f32>) -> f32 {
    let field = water_field(xz);
    if field.z > 0.5 {
        return max(field.x, 0.0);
    }
    return clamp(vertical_depth / max(bed_slope, 0.04), 0.0, 1000.0);
}

// MONKEY (water W4-C): the surface-wake field at world XZ, times `wake_gain`, faded out towards
// the window's edge (the window follows the camera, snapped to its cells): (h, dh/dx, dh/dz, lap).
const WAKE_SIZE: f32 = 64.0;   // WAKE_N x WAKE_DX (`benilla_assets`)
fn water_wake(xz: vec2<f32>) -> vec4<f32> {
    let gain = water.tune_e.z;
    if gain <= 0.0 {
        return vec4<f32>(0.0);
    }
    let off = abs(xz - view.world_position.xz);
    let fade = 1.0 - smoothstep(0.36 * WAKE_SIZE, 0.47 * WAKE_SIZE, max(off.x, off.y));
    if fade <= 0.0 {
        return vec4<f32>(0.0);
    }
    return textureSampleLevel(wake_field, fft_sampler, xz / WAKE_SIZE, 0.0) * (gain * fade);
}

// The crest foam a wake raises: where the field's surface is convex (negative laplacian).
fn water_wake_foam(wk: vec4<f32>) -> f32 {
    return saturate((-wk.w - 0.3) * 1.5) * 0.6;
}

// x^2 (3 - 2x) on an already saturated x (the DXIL's inlined smoothstep).
fn smooth01(x: f32) -> f32 {
    return x * x * (3.0 - 2.0 * x);
}

// One painted foam texture as Forever samples it (`t8` RGBA, s1). Ours keep only the alpha:
// rgb stands in as white (Forever's b5[172].y gamma toggle then changes nothing).
fn forever_foam_tex(uv: vec2<f32>, mask: u32, ddx: vec2<f32>, ddy: vec2<f32>) -> vec4<f32> {
    let a = textureSampleGrad(foam_masks, fft_sampler, uv, mask, ddx, ddy).r;
    return vec4<f32>(1.0, 1.0, 1.0, a);
}

fn enhanced_water_forever(in: WaterFragment) -> vec4<f32> {
    let pixel = clamp(vec2<i32>(in.clip_position.xy), vec2<i32>(0),
        vec2<i32>(textureDimensions(scene_depth)) - vec2<i32>(1));
    let dims = vec2<f32>(textureDimensions(scene_depth));
    let top = vec2<i32>(textureDimensions(scene_depth)) - vec2<i32>(1);
    let own_depth = textureLoad(scene_depth, pixel, 0).r;
    // MONKEY (bed clutter, retained): the farthest of nine taps, so a reed is not a shore (W3).
    let ring = max(i32(view.viewport.w * 0.0065), 2);
    var far_depth = own_depth;
    var offs = array<vec2<i32>, 8>(
        vec2<i32>(1, 1), vec2<i32>(1, 0), vec2<i32>(-1, 1), vec2<i32>(0, 1),
        vec2<i32>(-1, -1), vec2<i32>(-1, 0), vec2<i32>(1, -1), vec2<i32>(0, -1));
    for (var k = 0; k < 8; k += 1) {
        let reach = select(ring, 2 * ring, (k & 1) == 1);
        let tap = textureLoad(scene_depth, clamp(pixel + offs[k] * reach, vec2<i32>(0), top), 0).r;
        if tap < far_depth && tap > 0.0 { far_depth = tap; }
    }
    let ocean_mesh = water.lane.y > 0.5 && water.lane.x < 0.5;
    let bed_depth = select(far_depth, own_depth, ocean_mesh);
    let to_view = normalize(view.world_position.xyz - in.world_position.xyz);   // Vv
    let eye_pos = (view.view_from_world * vec4<f32>(in.world_position.xyz, 1.0)).xyz;
    let ndc_xy = ((in.clip_position.xy - view.viewport.xy) / view.viewport.zw)
        * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
    let scene_h = view.world_from_clip * vec4<f32>(ndc_xy, bed_depth, 1.0);
    var vertical_depth = 1000.0;
    if bed_depth > 0.0 && abs(scene_h.w) > 1e-7 {
        vertical_depth = clamp(in.world_position.y - scene_h.y / scene_h.w, 0.0, 1000.0);
    }
    let t = water_time();
    let fog = water_fog(in.world_position.xyz, in.room_fog);
    let p = in.source_xz;
    // MONKEY (water W4-C): the surface-wake field here (swimmers' V wakes and rings, splashes).
    let wk = water_wake(in.world_position.xz);

    // Every screen derivative, at the top level (the uniformity rule; see `enhanced_water_w3`).
    let ddx_p = dpdx(p);
    let ddy_p = dpdy(p);
    let ddx_depth = dpdx(vertical_depth);
    let ddy_depth = dpdy(vertical_depth);
    let footprint = max(length(ddx_p), length(ddy_p));
    let jac_det = ddx_p.x * ddy_p.y - ddx_p.y * ddy_p.x;
    var depth_grad = vec2<f32>(0.0);
    if abs(jac_det) > 1e-12 {
        depth_grad = vec2<f32>((ddx_depth * ddy_p.y - ddy_depth * ddx_p.y) / jac_det,
            (ddy_depth * ddx_p.x - ddx_depth * ddy_p.x) / jac_det);
    }
    let bed_slope = length(depth_grad);

    // ── The VS outputs (7552022), recomputed per pixel ─────────────────────────────────────
    // input4 = (flow blend, flowSpeed); input1 = the two flow-phase positions; input3.y = the wave
    // height. Our sea's drift moves the phases but is not a Forever flow speed (no foam, no gain).
    let flow_n = select(saturate(in.flow.z), 0.0, ocean_mesh);
    let flowing = dot(in.flow.xy, in.flow.xy) > 0.0;
    let ph = forever_flow_phases(in.flow.xy, t);
    let vz = -eye_pos.z;
    let wave_h = forever_fft_disp_at(p, forever_vertex_depth(in.depth, p), in.flow, ocean_mesh,
        WATER_VERTEX_YD).y
        * saturate(vz * 0.125) * water.tune_e.x                               // %328
        + wk.x;                                     // MONKEY (water W4-C): the wake's height

    // ── This surface's LiquidTypePBRWater row ───────────────────────────────────────────────
    let flowing_type = length(in.flow.xy) > 0.02 || in.flow.z > 0.01;
    let ti = water_type_index(water_pick_type(ocean_mesh, flowing_type)) * WATER_TYPE_STRIDE;
    let row_sigma = WATER_TYPES[ti];        // byte 0
    let row_k = WATER_TYPES[ti + 1u];       // 16
    let row_col_a = WATER_TYPES[ti + 2u];   // 32 (.w = 44 colour-blend scale)
    let row_col_b = WATER_TYPES[ti + 3u];   // 48 (.w = 60 HG g)
    let row_contact = WATER_TYPES[ti + 4u]; // 64
    let row_rim = WATER_TYPES[ti + 5u];     // 80
    let row_fft = WATER_TYPES[ti + 6u];     // 96.x, 96.y, 128.x, 128.y
    let row_tiles = WATER_TYPES[ti + 7u];   // 112.xyz, 128.z
    let row_rough = WATER_TYPES[ti + 8u];   // 160
    let interior = water.lane.x > 1.5;
    // RT1.x bit 256 ("no sun"): set by Forever per surface; our WMO interior pools stand in.
    let flag256 = interior;

    // ══ PREPASS 7552032 ═════════════════════════════════════════════════════════════════════
    // The water depth (input3.w): the bed under this pixel (the sea: never shallower than its
    // authored depth, so a pier foot does not calm it).
    let bed_yd = select(vertical_depth, clamp(in.depth, 0.0, 1.0) * 148.0, water.lane.x < 0.5);
    // MONKEY (water W4-B): Forever's input3.w is the depth map's .g (`water_field`), interpolated;
    // the reconstructed bed stands in where no map is resident.
    let field = water_field(p);
    let water_depth = select(select(vertical_depth, max(vertical_depth, bed_yd), ocean_mesh),
        max(field.y, 0.0), field.z > 0.5);
    let first = forever_first_layer(ocean_mesh);
    let count = forever_layer_count(ocean_mesh);
    // %44..%150: the FFT layer loop.
    var rt3 = vec4<f32>(0.0);               // slope x, slope z (Bevy axes), slope var, h_s var
    var foam_f = 0.0;                       // RT1.z = sum w t6.x
    var foam_f2 = 0.0;                      // RT1.w = sum w t6.y
    // MONKEY (water W5): the open sea's fold foam takes `sea_foam` as its gain climbs to
    // `sea_gain` (the shallows keep the shipped weight).
    let foam_w = select(1.0, mix(1.0, max(water.tune_f.z, 0.0), sea_ramp(water_depth)), ocean_mesh);
    for (var i = 0u; i < count; i += 1u) {
        let layer = first + i;
        let size = FFT_TILE_SIZE[layer];                                          // sb[192+4i]
        let w = forever_weight(water_depth, size, flow_n, ocean_mesh);             // %76
        let inv = 1.0 / size;                                                      // %59
        let ga = ddx_p * inv;
        let gb = ddy_p * inv;
        var s5 = textureSampleGrad(fft_layers, fft_sampler, (p + ph.off_a) * inv, layer, ga, gb);
        var s6 = textureSampleGrad(fft_layers, fft_sampler, (p + ph.off_a) * inv,
            FFT_SET_FOAM + layer, ga, gb);
        if flowing {
            let b5 = textureSampleGrad(fft_layers, fft_sampler, (p + ph.off_b) * inv, layer, ga, gb);
            let b6 = textureSampleGrad(fft_layers, fft_sampler, (p + ph.off_b) * inv,
                FFT_SET_FOAM + layer, ga, gb);
            s5 = mix(s5, b5, ph.w_b);                                              // %101..%104
            s6 = mix(s6, b6, ph.w_b);                                              // %132/%133
        }
        rt3 += vec4<f32>(s5.xy * w, s5.zw * (w * w));                              // %112..%118
        foam_f += s6.x * w * foam_w;                                               // %139
        foam_f2 += s6.y * w * foam_w;                                              // %140
    }
    // MONKEY (wet, retained): rain rings perturb the slope (benilla weather, not Forever).
    // MONKEY (water W4-C): so does the surface-wake field, before the normal is built, so the
    // reflection, the refraction, the glint and the foam all bend with it.
    // MONKEY (water W5): the ocean's Gerstner swell (`water_swell`) moves the vertices on this path
    // too: its slope joins the normal so the lighting follows that geometry.
    var swell = vec2<f32>(0.0);
    if ocean_mesh {
        swell = swell_grad(p, t, footprint, swell_shore_fade(in.depth));
    }
    let g = rt3.xy + swell + rain_ripple_normal(in.world_position.xyz, footprint, length(eye_pos),
        in.room_fog != 0u && water.lane.w > 0.5) + wk.yz;
    // The slope in Forever's axes (WoW X = -Bevy Z, WoW Y = -Bevy X), for the two places it is
    // added to a texture coordinate as is (the foam UV nudge and the refraction offset).
    let slope_f = vec2<f32>(-g.y, -g.x);

    // RT2: the foam. %154..%161: uv = (17066.7 - wp.yx) x 0.001875 + slope x 0.001 (wp = the
    // DISPLACED position, WoW axes); cb0[0].xy = the foam scroll (time x velocity, a runtime value
    // not recovered: the wind bearing at one foam-uv unit per second stands in).
    let wp = in.world_position.xz;
    let fuv = vec2<f32>((FOREVER_UV_ORIGIN + wp.x) * FOREVER_UV_SCALE,
        (FOREVER_UV_ORIGIN + wp.y) * FOREVER_UV_SCALE) + slope_f * 0.001;
    let fdx = ddx_p * FOREVER_UV_SCALE;
    let fdy = ddy_p * FOREVER_UV_SCALE;
    let cb0 = -vec2<f32>(cos(WATER_WIND_DIR), sin(WATER_WIND_DIR)) * t;
    let foam_gain = water.tune_b.z;
    var rt2 = vec4<f32>(0.0);
    // %164..%306: FFT foam, sat(F^0.5 low + F^1.5 mid + F^4.5 high) x sb[96].x.
    if row_fft.x > 0.0 {
        let scroll = cb0 * row_fft.y;                                              // %170/%171
        let hi = forever_foam_tex(row_tiles.x * fuv + scroll, FOAM_HIGH, fdx * row_tiles.x,
            fdy * row_tiles.x);
        let mid = forever_foam_tex(row_tiles.y * fuv + scroll, FOAM_MID, fdx * row_tiles.y,
            fdy * row_tiles.y);
        let low = forever_foam_tex(row_tiles.z * fuv + scroll, FOAM_LOW, fdx * row_tiles.z,
            fdy * row_tiles.z);
        let lf = log2(max(foam_f, 1e-30));                                         // %272
        rt2 = saturate(exp2(lf * 0.5) * low + exp2(lf * 1.5) * mid + exp2(lf * 4.5) * hi)
            * row_fft.x;                                                           // %299..%306
    }
    // %312..%376: rim foam, sb[80].x x smoothstep(sat(1 - shoreDist / sb[88]))^4.
    let shore_d = shore_distance_yd(vertical_depth, bed_slope, p);
    let rim_k = exp2(log2(max(smooth01(saturate((shore_d - row_rim.z) / -row_rim.z)), 1e-30))
        * 4.0) * row_rim.x;                                                        // %332
    if rim_k > 0.0 {
        rt2 += forever_foam_tex(row_rim.y * fuv + cb0 * row_rim.w, FOAM_RIM, fdx * row_rim.y,
            fdy * row_rim.y) * rim_k;                                              // %367..%374
    }
    // %382..%450: contact foam, sb[64].x x smoothstep(sat(1 - max(0, sceneZ - waterZ) / sb[72]))^4
    // (scene Z over the reed ring, retained W3 fix).
    let wz = water_view_distance(in.clip_position.z);                              // input3.x
    let th_contact = max(0.0, water_view_distance(bed_depth) - wz);                // %394
    let contact_k = exp2(log2(max(smooth01(saturate((th_contact - row_contact.z)
        / -row_contact.z)), 1e-30)) * 4.0) * row_contact.x;                        // %406
    if contact_k > 0.0 {
        rt2 += forever_foam_tex(row_contact.y * fuv + cb0 * row_contact.w, FOAM_RIM,
            fdx * row_contact.y, fdy * row_contact.y) * contact_k;                 // %441..%448
    }
    // %454..%554: the "depth" foam - driven by the FLOW SPEED (input4.y), not the depth:
    // sb[128].x x smoothstep(sat((sqrt(flowSpeed) - 0.22) x 3.0303)), both flow phases at
    // input1 x sb[132] (+ 0.1 on phase B) + cb0 x sb[136], crossfaded by input4.x.
    let depth_k = smooth01(saturate((sqrt(flow_n) - 0.22) * 3.0303)) * row_fft.z;  // %468
    if depth_k > 0.0 {
        let scroll = cb0 * row_tiles.w;                                            // %476/%477
        // input1 in WoW axes: (wowX, wowY) = (-Bevy Z, -Bevy X).
        let pa = (p + ph.off_a).yx * -1.0;
        let pb = (p + ph.off_b).yx * -1.0;
        let dx1 = ddx_p.yx * -row_fft.w;
        let dy1 = ddy_p.yx * -row_fft.w;
        let fb = forever_foam_tex(row_fft.w * pb + 0.1 + scroll, FOAM_DEPTH_MASK, dx1, dy1);
        let fa = forever_foam_tex(row_fft.w * pa + scroll, FOAM_DEPTH_MASK, dx1, dy1);
        rt2 += mix(fa, fb, ph.w_b) * depth_k;                                      // %541..%552
    }
    // MONKEY (water W4-C): a little crest foam on the wake (not Forever), the mid foam texture.
    let wake_k = water_wake_foam(wk);
    if wake_k > 0.0 {
        rt2 += forever_foam_tex(row_tiles.y * fuv, FOAM_MID, fdx * row_tiles.y, fdy * row_tiles.y)
            * wake_k;
    }
    rt2 = saturate(rt2 * foam_gain);                                               // %558..%561

    // ══ COMPOSITE 7552027 (perm 002) ════════════════════════════════════════════════════════
    // %110..%136: N = normalize(-t3.x, -t3.y, 1) in the world basis, = (-g.x, 1, -g.y) in Bevy.
    let n = normalize(vec3<f32>(-g.x, 1.0, -g.y));
    // MONKEY (bugfix B021, retained): the eye is under this surface - its underside.
    if water.mirror.z > 0.5 && view.world_position.y < in.world_position.y {
        return water_underside(in, pixel, g, to_view, fog, eye_pos);
    }
    // %137..%165: R = reflect(-Vv, N), pushed above the horizon.
    var refl = reflect(-to_view, n);
    if refl.y < 0.0 {                                                              // %149
        let flat_r = refl - vec3<f32>(0.0, refl.y, 0.0);                           // %154..%156
        refl = select(vec3<f32>(0.0, 0.0, 1.0), normalize(flat_r), dot(flat_r, flat_r) > 1e-10);
    }
    let nov = clamp(dot(n, to_view), 1e-15, 1.0);                                  // %168
    // %173..%187: the sun's horizon fade; 0 under flag 256.
    let to_sun = -normalize(water_light[2].xyz);                                   // -b0[35]
    let sun_elev = to_sun.y;                                                       // %176
    let sun_h = select(smooth01(saturate((sun_elev + 0.1) * 5.0)), 0.0, flag256);  // %187
    // b0[19]: the sun radiance (linear; `sun_sat` desaturates our tinted Light.dbc colour).
    let sun_raw = gamma_to_lin(water_light[1].rgb);
    let sun_lum = dot(sun_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sun_rad = mix(vec3<f32>(sun_lum), sun_raw, saturate(water.tune_d.x)) * water.tune_a.x;

    // %192..%215: refraction. th0 = sceneZ(point) - waterZ; uvR = uv + t3.xy x 0.005 x min(50, th0);
    // refused when the refracted depth is nearer than the water.
    let sky_px = own_depth <= 0.0;
    let point_z = select(water_view_distance(own_depth), wz + 1000.0, sky_px);     // %49
    let d_ref = min(50.0, point_z - wz);                                           // %193
    let uv_off = slope_f * 0.005 * d_ref;                                          // %195/%197
    let bent = clamp(pixel + vec2<i32>(round(uv_off * dims)), vec2<i32>(0), top);
    let bent_raw = textureLoad(scene_depth, bent, 0).r;
    let bent_z = select(water_view_distance(bent_raw), wz + 1000.0, bent_raw <= 0.0); // %205
    // MONKEY (bugfix B025, retained): a bend never crosses a silhouette either.
    let same_surface = abs(bent_z - point_z) < 1.0 + 0.08 * min(point_z, 1000.0);
    let use_bent = !(bent_z < wz) && same_surface;                                 // %206
    let bed_px = select(pixel, bent, use_bent);
    // %209..%211: th = max(0, max(dR, sceneZ) - waterZ).
    let th = min(max(0.0, max(bent_z, point_z) - wz), 1000.0);

    // %218..%227 / %229..%236: the two roughnesses (env from sb[164], sun LUT from sb[160]).
    let rough_core = sqrt(sqrt(max(rt3.z * 0.5 * water.tune_c.z, 0.0)));          // %224/%225
    let rough_env = saturate(mix(row_rough.y, 0.8, rt2.a) + rough_core);           // %227
    let rough_sun = saturate(mix(row_rough.x, 0.8, rt2.a) + rough_core);           // %234
    let sun_h2 = saturate(sun_h + 0.2);                                            // %238

    // %240..%277: the sky cubemap at mip 99 (its average) in direction R; interiors: the room fog.
    let fog_lin = gamma_to_lin(fog.rgb);
    let sky_gain = water.tune_c.y;
    var sky_amb = mix(water.sky_horizon.rgb, water.sky_zenith.rgb, 0.45) * sky_gain;
    if interior { sky_amb = fog_lin; }

    // %278..%290: absorption T = exp(-th sb[12] sb[0..2]).
    let transmit = exp(-th * row_sigma.w * water.tune_b.x * row_sigma.xyz);

    // %292..%406: the in-scatter.
    let sat_e = saturate(sun_elev);                                                // %307
    let col = mix(row_col_b.xyz, row_col_a.xyz,
        saturate(wave_h / row_col_a.w + 0.5));                                     // %310..%319
    var col_t = col;
    // MONKEY (water, retained): an interior pool's authored MOMT colour tints the palette.
    if interior { col_t = mix(col, gamma_to_lin(in.colour.rgb), 0.5); }
    let hh = sqrt(rt3.w / (rt3.w + 1.0));                                          // %322
    let crest = foam_f2 * 0.31831 * row_k.w * sat_e;                               // %329
    let norm_k = 1.0 / max(1.0, crest + row_k.z + hh * row_k.y
        + nov * nov * row_k.x * hh);                                               // %334
    let e_sun = sun_rad * 3.14159 * (0.98 - 0.98 * pow(saturate(1.0 - sat_e), 5.0)); // %346..%348
    let g_hg = row_col_b.w;
    let c_hg = dot(to_view, -to_sun);                                              // %352
    let hg = (1.0 - g_hg * g_hg) / pow(1.0 + g_hg * g_hg - 2.0 * g_hg * c_hg, 1.5); // %362
    let s_sun = hh * (nov * nov * row_k.x + row_k.y) * 0.0795775 * hg + crest;    // %367
    let amb = select(sky_amb * 0.933333, vec3<f32>(0.0), flag256);                // %378..%380
    let ins = norm_k * sun_h * e_sun * s_sun
        + (e_sun * 0.0795775 * exp(-0.005 * wz) + amb) * row_k.z;                  // %395..%397
    let scatter = col_t * (vec3<f32>(1.0) - transmit) * ins * water.tune_b.y;      // %401..%406

    // %411..%453: the bed at uvR, its fog removed: (bed - fog.rgb) / max(1 - fog.a, 0.001).
    let behind = textureLoad(scene_colour, bed_px, 0).rgb;
    var bed_g = behind;
    let bed_raw = select(own_depth, bent_raw, use_bent);
    if bed_raw > 0.0 {
        let bed_h = view.world_from_clip * vec4<f32>(
            (vec2<f32>(bed_px) + 0.5) / dims * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0),
            bed_raw, 1.0);
        if abs(bed_h.w) > 1e-7 {
            let bed_fog = water_fog(bed_h.xyz / bed_h.w, in.room_fog);
            bed_g = max((behind - bed_fog.rgb * (1.0 - bed_fog.w)) / max(bed_fog.w, 0.001),
                vec3<f32>(0.0));
        }
    }
    let bed = gamma_to_lin(bed_g);
    let bed_t = bed * transmit;                                                    // %454..%456

    // %457..%498: the foam, lit: lerp(sky, sun, sat(sunH + 0.2) sunH lerp(sat(NdotL + 0.25),
    // NdotL^8, sat(smoothstep(sat(10 F)) sunElev))) x RT2.rgb, over the bed by RT2.a.
    let ndl = clamp(dot(n, to_sun), 1e-15, 1.0);                                   // %459
    let fold_s = saturate(smooth01(saturate(foam_f * 10.0)) * sun_elev);           // %467
    let wrap = saturate(ndl + 0.25);                                               // %472
    let foam_k = (pow(ndl, 8.0) - wrap) * fold_s + wrap;                           // %475
    let foam_lit = mix(sky_amb, sun_rad, sun_h2 * sun_h * foam_k) * rt2.rgb;       // %484..%489
    var under = mix(bed_t, foam_lit, rt2.a);                                       // %496..%498

    // %502..%532: the env reflection, Karis' EnvBRDFApprox at F0 0.02 x sb[168].
    let env_f = env_brdf_approx(0.02, rough_env, nov) * row_rough.z * water.tune_a.w; // %530
    // %533..%541: the cube at LOD log2(res) x rough -> the sky rows blurred by the roughness.
    var env_rad = water_sky_lin(refl, rough_env) * sky_gain;
    if interior { env_rad = fog_lin; }
    // MONKEY (planar water, retained - the owner's one deliberate difference): on High the env
    // term reflects the planar mirror where it covers this surface, the screen-space march only on
    // request (`refl_ssr`), and Forever's sky term everywhere else. Same envF: no extra floor.
    if water.mode.x > 1.5 && (water.mirror.w > 0.5 || water.tune_b.w > 0.5) {
        // MONKEY (water W4-C): the mirror sees the wake's bend whole (the FFT's at SSR_RIPPLE).
        let ssr_n = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), n, SSR_RIPPLE)
            - vec3<f32>(wk.y, 0.0, wk.z) * (1.0 - SSR_RIPPLE));
        let ssr_dir = reflect(-to_view, ssr_n);
        let planar = water_planar(in.world_position.xyz,
            reflect(-to_view, vec3<f32>(0.0, 1.0, 0.0)), ssr_dir, select(0.3, 1.6, ocean_mesh));
        if water.tune_b.w > 0.5 && ssr_dir.y > 0.0 && planar.w < 0.999 {
            let hit = water_ssr(in.world_position.xyz, ssr_dir);
            let facing = 1.0 - smoothstep(0.55, 0.9, dot(ssr_dir, to_view));
            env_rad = mix(env_rad, gamma_to_lin(hit.rgb), hit.w * facing);
        }
        env_rad = mix(env_rad, gamma_to_lin(planar.rgb), planar.w);
    }
    let env = env_f * env_rad;                                                     // %539..%541

    // %542..%568: the sun glint: sunH x b0[19] x LUT(u = roughL, v = sqrt(acos(L.R) / (pi/2)))
    // x b0[36].x, only for an angle under 90 degrees. The LUT is unrecovered: `sun_lobe` stands
    // in, with `glint_scale` for b0[36].x and the moon (ours) at night.
    var glint = vec3<f32>(0.0);
    if !interior {
        let celestial_dir = normalize(water.celestial.xyz);
        let glint_h = smooth01(saturate((celestial_dir.y + 0.1) * 5.0));
        let lobe = sun_lobe(rough_sun, dot(refl, celestial_dir), water.tune_a.z);
        if water.celestial.w > 0.5 {
            glint = vec3<f32>(0.80, 0.88, 1.0) * MOON_SPEC_GAIN * 0.35 * glint_h * lobe;
        } else {
            glint = sun_rad * glint_h * lobe;
        }
        glint *= water.tune_a.y;
    }

    // %500..%511 / %569..%578: the transmission, 1 - (0.02 + 0.98 (1 - sat(H.V))^5) sunH.
    let half_v = normalize(to_sun + to_view);
    let f_hv = 0.02 + 0.98 * pow(saturate(1.0 - saturate(dot(half_v, to_view))), 5.0);
    under *= 1.0 - f_hv * sun_h;                                                   // %587..%589

    // MONKEY (water, retained): torch speculars (Forever's composite has no local lights).
    let lights = water_local_lights(in.world_position.xyz, n, to_view, interior);

    // %590..%609: out = scene + sat(2 th) (scatter - scene + env + sun + under). Alpha blending
    // does the `scene` part: rgb = scatter + env + sun + under, alpha = sat(2 th).
    let shore_fade = saturate(2.0 * th);                                           // %591
    let total = (scatter + env + glint + under + lights) * water.tune_c.x;
    // %610..%646: the fog re-applied at the WATER's depth: (1 - fog.a) water + fog.rgb.
    return vec4<f32>(mix(fog.rgb, lin_to_gamma(total), fog.w), shore_fade);
}

// The W3 path or Forever's, by `water_path` (tune file / `WOW_WATER_PATH`).
fn enhanced_water(in: WaterFragment, shallow: vec4<f32>, deep: vec4<f32>) -> vec4<f32> {
    if water.tune_e.y > 0.5 {
        return enhanced_water_w3(in, shallow, deep);
    }
    return enhanced_water_forever(in);
}

// ── MONKEY (water W3): the W3 composite, kept selectable (`water_path = w3`) ───────────────────
fn enhanced_water_w3(in: WaterFragment, shallow: vec4<f32>, deep: vec4<f32>) -> vec4<f32> {
    let pixel = clamp(vec2<i32>(in.clip_position.xy), vec2<i32>(0),
        vec2<i32>(textureDimensions(scene_depth)) - vec2<i32>(1));
    let own_depth = textureLoad(scene_depth, pixel, 0).r;
    // MONKEY (bed clutter): grass blades and reeds standing in a stream are in the opaque depth, so
    // every blade read as "something solid at the surface" - each one grew a white contact-foam
    // outline and a paler, less-absorbed tint than the bed around it (owner screenshot, Stonefield
    // Farm). Anything THIN is not a shore: take the FARTHEST of nine taps (reverse-Z: the smallest)
    // over a ~0.7 % of the view height ring, so a blade a few pixels wide resolves to the bed behind
    // it, while a bank, a rock or a hull - wider than the ring - is untouched bar a few pixels.
    let ring = max(i32(view.viewport.w * 0.0065), 2);
    let top = vec2<i32>(textureDimensions(scene_depth)) - vec2<i32>(1);
    var far_depth = own_depth;
    var offs = array<vec2<i32>, 8>(
        vec2<i32>(1, 1), vec2<i32>(1, 0), vec2<i32>(-1, 1), vec2<i32>(0, 1),
        vec2<i32>(-1, -1), vec2<i32>(-1, 0), vec2<i32>(1, -1), vec2<i32>(0, -1));
    for (var k = 0; k < 8; k += 1) {
        let reach = select(ring, 2 * ring, (k & 1) == 1);
        let tap = textureLoad(scene_depth,
            clamp(pixel + offs[k] * reach, vec2<i32>(0), top), 0).r;
        // Reverse-Z: farther is SMALLER; 0 is the sky, which is not a bed.
        if tap < far_depth && tap > 0.0 { far_depth = tap; }
    }
    // The open sea keeps its own pixel: its shore train's phase IS this depth, and sand has no reeds.
    let sea = water.lane.y > 0.5 && water.lane.x < 0.5;
    let bed_depth = select(far_depth, own_depth, sea);
    let to_view = normalize(view.world_position.xyz - in.world_position.xyz);
    let eye_pos = (view.view_from_world * vec4<f32>(in.world_position.xyz, 1.0)).xyz;
    // Convert the two eye-Z distances to a distance ALONG the pixel's view ray.
    let ray_cos = max(abs(normalize(eye_pos).z), 0.001);
    let thickness = min(max(water_view_distance(bed_depth)
        - water_view_distance(in.clip_position.z), 0.0) / ray_cos, 1000.0);
    // Reconstruct the opaque scene point, then measure height below the surface.
    // Ray thickness is only the contact measure: opacity must not follow eye-Z.
    let ndc_xy = ((in.clip_position.xy - view.viewport.xy) / view.viewport.zw)
        * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
    let scene_h = view.world_from_clip * vec4<f32>(ndc_xy, bed_depth, 1.0);
    var vertical_depth = 1000.0;
    if bed_depth > 0.0 && abs(scene_h.w) > 1e-7 {
        vertical_depth = clamp(in.world_position.y - scene_h.y / scene_h.w, 0.0, 1000.0);
    }
    let t = water_time(); // WOW_CAPTURE_WATER_T pins the frozen water phase.
    let fog = water_fog(in.world_position.xyz, in.room_fog);
    let p = in.source_xz;
    let energy = clamp(water.mode.y, 0.0, 1.0);
    let ocean_mesh = water.lane.y > 0.5 && water.lane.x < 0.5;

    // ── EVERY screen derivative in this shader is taken HERE ────────────────────────────────
    // Top level of the function, before any branch, loop or early return: WGSL's uniformity rule
    // makes a derivative inside non-uniform control flow invalid, and this function is long enough
    // that the only safe discipline is to have exactly one place they can live. Nothing below may
    // reintroduce a `dpdx`/`dpdy` inside a conditional (`textureSampleGrad` takes these instead).
    let ddx_p = dpdx(p);
    let ddy_p = dpdy(p);
    let ddx_depth = dpdx(vertical_depth);
    let ddy_depth = dpdy(vertical_depth);
    // MONKEY (water flow): the surface's own height change, for white water at river steps.
    let ddx_surface = dpdx(in.world_position.y);
    let ddy_surface = dpdy(in.world_position.y);
    let footprint = max(length(ddx_p), length(ddy_p));

    // The BED's slope in world yards, recovered by inverting the pixel→world Jacobian: solve
    // `g·(dp/dx) = dd/dx` and `g·(dp/dy) = dd/dy` for the world-space gradient of the vertical
    // depth field. `offshore` is the unit direction of INCREASING depth, so `−offshore` points at
    // the beach and the shore train travels that way.
    let jac_det = ddx_p.x * ddy_p.y - ddx_p.y * ddy_p.x;
    var depth_grad = vec2<f32>(0.0, 0.0);
    if abs(jac_det) > 1e-12 {
        depth_grad = vec2<f32>(
            (ddx_depth * ddy_p.y - ddy_depth * ddx_p.y) / jac_det,
            (ddy_depth * ddx_p.x - ddx_depth * ddy_p.x) / jac_det,
        );
    }
    let bed_slope = length(depth_grad);
    // MONKEY (water flow): the surface slope by the same inversion (0 on a flat sheet).
    var surface_slope = 0.0;
    if abs(jac_det) > 1e-12 {
        surface_slope = length(vec2<f32>(
            (ddx_surface * ddy_p.y - ddy_surface * ddx_p.y) / jac_det,
            (ddy_surface * ddx_p.x - ddx_surface * ddy_p.x) / jac_det,
        ));
    }
    // Flat bed, or the depth field broke across a silhouette (the ratio blows up there): fall back
    // to the wind. A flat bed has no shoaling band to draw, so the fallback is mostly a guard.
    var offshore = vec2<f32>(cos(SHORE_WIND_DIR), sin(SHORE_WIND_DIR));
    if bed_slope > 0.02 && bed_slope < 12.0 {
        offshore = depth_grad / bed_slope;
    }

    // ── The shore break (ocean): shoaling trains riding the bathymetry (constants block) ────
    let shore_warp =
        SHORE_WARP_A * (2.0 * foam_noise(p * 0.075 + t * vec2<f32>(0.010, -0.007)) - 1.0)
        + SHORE_WARP_B * (2.0 * foam_noise(p * 0.21 - t * vec2<f32>(0.006, 0.009)) - 1.0);
    let dq = max(vertical_depth + shore_warp, 0.0);
    let shore_g = (dq + SHORE_COMPRESS * (1.0 - exp(-dq / SHORE_COMPRESS_D))) / SHORE_LAMBDA_D;
    let shore_phase = 6.2831853 * (shore_g + t / SHORE_PERIOD);
    let shore_phase_secondary = 6.2831853 * (1.9 * shore_g + t / (SHORE_PERIOD * 0.62)) + 2.1;
    let shoal = smoothstep(3.5, 0.75, vertical_depth);
    let shore_collapse = smoothstep(0.12, 0.38, vertical_depth);
    let shore_offshore_fade = 1.0 - smoothstep(2.4, 3.6, vertical_depth);
    // MONKEY (surf on wrecks): the shore is where the SEA BED is shallow, not a hull or a pier.
    // MONKEY (water): MLIQ carries an opacity-ramp byte, not a bed depth: a WMO pool's only column
    // measurement is the reconstructed scene depth.
    let bed_yd = select(vertical_depth, clamp(in.depth, 0.0, 1.0) * 148.0,
        water.lane.x < 0.5);
    let on_bed = 1.0 - smoothstep(0.5, 1.0, bed_yd - vertical_depth);
    let shore_gain = select(0.0, shoal * shore_collapse * shore_offshore_fade * on_bed, ocean_mesh)
        * energy;
    let shore_grad = SHORE_TILT * shore_gain
        * (cos(shore_phase) + 0.45 * cos(shore_phase_secondary)) * offshore;

    // ── MONKEY (forever water): the FFT waves, carried by the current ──────────────────────
    let shore = select(1.0, swell_shore_fade(in.depth), ocean_mesh);
    let flow_v = in.flow.xy;
    let flow_speed = length(flow_v);
    let flow_turb = clamp(in.flow.z, 0.0, 1.0);
    let flow_strength = smoothstep(0.05, FLOW_FULL_SPEED, flow_speed);
    let flowing = flow_speed > 0.02 || flow_turb > 0.01;
    let high = water.mode.x > 1.5;
    let first = select(FFT_LAKE_FIRST, FFT_OCEAN_FIRST, ocean_mesh);
    // MONKEY (water W3 tune): lakes and rivers draw all three of Forever's layers (32, 64 and the
    // fine 16 yd one that gives its crisp small wavelets) on Enhanced too, as Forever does.
    let count = select(3u, select(3u, 4u, high), ocean_mesh);
    // Inland ADT water is the calibration (energy 0.18); WMO canals and pools never exceed it.
    var gain = select(FFT_GAIN_LAKE * min(energy / 0.18, 1.0), FFT_GAIN_OCEAN * energy, ocean_mesh);
    gain *= (1.0 + flow_speed * FLOW_AMP_GAIN) * (1.0 + flow_turb * FLOW_TURB_AMP);
    // MONKEY (water W3 tune): the owner found our wave field far busier than Forever's; `wave_gain`
    // (tune_d.y) scales the FFT slopes (normal detail; roughness follows through the variance).
    gain *= max(water.tune_d.y, 0.0);
    // The depth the layers see: the bed under this pixel (a pier foot does not calm the sea).
    let wave_depth = select(vertical_depth, max(vertical_depth, bed_yd), ocean_mesh);
    var waves = WaveSum(vec2<f32>(0.0), 0.0, 0.0, 0.0);
    var phases = FlowPhases(vec2<f32>(0.0), vec2<f32>(0.0), 1.0, 0.0);
    if flowing {
        phases = flow_phases(flow_v, t);
        let a = fft_waves(p + phases.off_a, first, count, wave_depth, gain, ddx_p, ddy_p);
        let b = fft_waves(p + phases.off_b, first, count, wave_depth, gain, ddx_p, ddy_p);
        // A blend of two uncorrelated fields is flatter at the midpoint; restore the contrast.
        let norm = 1.0 / sqrt(phases.w_a * phases.w_a + phases.w_b * phases.w_b);
        waves = WaveSum((a.slope * phases.w_a + b.slope * phases.w_b) * norm,
            a.variance * phases.w_a + b.variance * phases.w_b,
            a.foam * phases.w_a + b.foam * phases.w_b,
            a.hvar * phases.w_a + b.hvar * phases.w_b);
    } else {
        waves = fft_waves(p, first, count, wave_depth, gain, ddx_p, ddy_p);
    }
    var long_grad = vec2<f32>(0.0);
    if ocean_mesh {
        long_grad = swell_grad(p, t, footprint, shore);
    }
    // `swell_gain` (tune_d.z) scales our own Gerstner swell and shore-break slopes, which Forever
    // does not have (its surface is the FFT layers alone). The vertex swell itself is untouched:
    // `liquid/waves.rs` mirrors it on the CPU for the swimmer bob.
    let surf_grad = waves.slope + (long_grad + shore_grad) * max(water.tune_d.z, 0.0)
        + rain_ripple_normal(in.world_position.xyz, footprint, length(eye_pos),
            in.room_fog != 0u && water.lane.w > 0.5);
    var n = normalize(vec3<f32>(-surf_grad.x, 1.0, -surf_grad.y));
    if dot(n, to_view) < 0.0 { n = -n; }
    // MONKEY (bugfix B021): the eye is submerged and this surface is above it - its underside.
    // Below every derivative, so the early return keeps the uniformity rule above.
    if water.mirror.z > 0.5 && view.world_position.y < in.world_position.y {
        return water_underside(in, pixel, surf_grad, to_view, fog, eye_pos);
    }

    // ── MONKEY (water W3): this surface's liquid-type row, and the tunables ─────────────────
    let ti = water_type_index(water_pick_type(ocean_mesh, flowing)) * WATER_TYPE_STRIDE;
    let row_sigma = WATER_TYPES[ti];
    let row_k = WATER_TYPES[ti + 1u];
    let row_col_a = WATER_TYPES[ti + 2u];
    let row_col_b = WATER_TYPES[ti + 3u];
    let row_contact = WATER_TYPES[ti + 4u];
    let row_rim = WATER_TYPES[ti + 5u];
    let row_fft = WATER_TYPES[ti + 6u];
    let row_tiles = WATER_TYPES[ti + 7u];
    let row_rough = WATER_TYPES[ti + 8u];
    let sun_gain = water.tune_a.x;
    let glint_scale = water.tune_a.y;
    let disk_deg = water.tune_a.z;
    let env_gain = water.tune_a.w;
    let sigma_gain = water.tune_b.x;
    let scatter_gain = water.tune_b.y;
    let foam_gain = water.tune_b.z;
    let ssr_on = water.tune_b.w > 0.5;
    let exposure = water.tune_c.x;
    let sky_gain = water.tune_c.y;
    let rough_gain = water.tune_c.z;
    let interior = water.lane.x > 1.5;
    // The water surface's own eye-Z, and the Z-depth column under this pixel (Forever's `th`).
    let wz = water_view_distance(in.clip_position.z);
    let own_z = min(max(water_view_distance(own_depth) - wz, 0.0), 1000.0);

    // ── Foam: Forever's prepass rules with this type's row ──────────────────────────────────
    // RT2 = sat(fftAlpha * (F^.5 * low + F^1.5 * mid + F^4.5 * high) + rim + contact + depth foam).
    // Forever's UV is (17066.7 - world) * 0.001875 * tile + slope * 0.001 * tile + scroll.
    let depth_gradient = length(vec2<f32>(ddx_depth, ddy_depth))
        / max(length(vec2<f32>(length(ddx_p), length(ddy_p))), 0.001);
    let wall_suppression = mix(1.0, 0.3, smoothstep(0.8, 3.0, depth_gradient));
    let slope_nudge = surf_grad * 0.001;
    let wind = vec2<f32>(cos(WATER_WIND_DIR), sin(WATER_WIND_DIR));
    // The three FFT-foam layers ride the current with the waves (both phases).
    let fft_scroll = wind * row_contact.w * t;
    let fm_high = foam_mask_flow(p, FOAM_HIGH, row_tiles.x / FOREVER_TILE_YD,
        fft_scroll + slope_nudge * row_tiles.x, ddx_p, ddy_p, flowing, phases);
    let fm_mid = foam_mask_flow(p, FOAM_MID, row_tiles.y / FOREVER_TILE_YD,
        fft_scroll + slope_nudge * row_tiles.y, ddx_p, ddy_p, flowing, phases);
    let fm_low = foam_mask_flow(p, FOAM_LOW, row_tiles.z / FOREVER_TILE_YD,
        fft_scroll + slope_nudge * row_tiles.z, ddx_p, ddy_p, flowing, phases);
    let fold = saturate(waves.foam);
    let fft_alpha = row_fft.x * (pow(fold, 0.5) * fm_low + pow(fold, 1.5) * fm_mid
        + pow(fold, 4.5) * fm_high);
    // Rim foam: strength * smoothstep(1 - shoreDist / extent)^4. Forever reads the shore distance
    // from a per-tile map; here it is the horizontal distance to the waterline along the bed's own
    // gradient, depth / slope (a flat bed has no shore, so no rim).
    let shore_dist = clamp(vertical_depth / max(bed_slope, 0.04), 0.0, 1000.0);
    let rim_k = pow(smoothstep(0.0, 1.0, saturate(1.0 - shore_dist / max(row_rim.z, 0.01))), 4.0);
    var rim_alpha = 0.0;
    if row_rim.x > 0.0 && rim_k > 0.0 {
        rim_alpha = row_rim.x * rim_k * wall_suppression * on_bed
            * foam_mask(p, FOAM_RIM, row_rim.y / FOREVER_TILE_YD,
                wind * row_rim.w * t + slope_nudge * row_rim.y, ddx_p, ddy_p);
    }
    // Contact foam: strength * smoothstep(1 - th / fade)^4 where the water meets anything solid.
    // Measured over the clutter ring's column, so a reed or a blade is not a shore.
    let th_ring = min(max(water_view_distance(bed_depth) - wz, 0.0), 1000.0);
    let contact_k = pow(smoothstep(0.0, 1.0, saturate(1.0 - th_ring / max(row_contact.z, 0.01))),
        4.0);
    var contact_alpha = 0.0;
    if row_contact.x > 0.0 && contact_k > 0.0 {
        contact_alpha = row_contact.x * contact_k * wall_suppression
            * foam_mask(p + vec2<f32>(7.3, 2.9), FOAM_RIM, row_contact.y / FOREVER_TILE_YD,
                wind * row_contact.w * t + slope_nudge * row_contact.y, ddx_p, ddy_p);
    }
    // Depth foam: the speckled films of the last shallows, Forever's sqrt rule.
    var depth_alpha = 0.0;
    if row_fft.z > 0.0 {
        depth_alpha = row_fft.z * depth_foam(vertical_depth) * wall_suppression * on_bed
            * foam_mask(p + vec2<f32>(3.7, 1.3), FOAM_DEPTH_MASK, row_fft.w,
                wind * row_tiles.w * t, ddx_p, ddy_p);
    }
    // The sea's own surf train (not in Forever's rows): crest, swash and lip lace on the shore break.
    var surf_alpha = 0.0;
    if ocean_mesh {
        let nudge = surf_grad * 0.35;
        let fm_rim_s = foam_mask(p, FOAM_RIM, 1.0 / SURF_RIM_TILE_YD,
            SURF_SCROLL * 1.51 * t * 0.5 + nudge, ddx_p, ddy_p);
        let fm_depth_s = foam_mask(p + vec2<f32>(3.7, 1.3), FOAM_DEPTH_MASK, 1.0 / SURF_DEPTH_TILE_YD,
            SURF_SCROLL * 1.34 * t * 0.5 + nudge, ddx_p, ddy_p);
        // `surf_u`: the fraction of a wave spacing BEHIND the front (0 at the front).
        let surf_u = fract(shore_g + t / SHORE_PERIOD - 0.20);
        let front = smoothstep(0.0, 0.018, surf_u) * (1.0 - smoothstep(0.022, 0.07, surf_u));
        let trail = smoothstep(0.0, 0.03, surf_u) * (1.0 - smoothstep(0.16, 0.45, surf_u));
        // Strength wanders along the beach, but never to nothing - no gaps, no dashes.
        let along = mix(0.55, 1.0, foam_noise(p * 0.055 + t * vec2<f32>(0.008, 0.005)));
        let break_zone = smoothstep(0.10, 0.30, vertical_depth)
            * (1.0 - smoothstep(1.3, 2.6, vertical_depth)) * on_bed;
        let crest_cover = break_zone * along * max(front, 0.7 * trail * (1.0 - surf_u));
        // The swash: what is left of each wave runs up the last hand of water and fizzles.
        let land_g = (0.22 + SHORE_COMPRESS * (1.0 - exp(-0.22 / SHORE_COMPRESS_D))) / SHORE_LAMBDA_D;
        let swash_age = fract(land_g + t / SHORE_PERIOD - 0.20 + 0.10 * (along - 0.75));
        let swash_life = smoothstep(0.0, 0.06, swash_age) * (1.0 - smoothstep(0.30, 0.95, swash_age));
        let swash_band = (1.0 - smoothstep(0.10, 0.34, vertical_depth + 0.5 * shore_warp)) * on_bed;
        // MONKEY (beach band): a thin ring on the exact waterline, never a solid cream band.
        let lip_ring = smoothstep(0.004, 0.014, vertical_depth)
            * (1.0 - smoothstep(0.03, 0.08, vertical_depth)) * on_bed;
        surf_alpha = (FOAM_CREST * foam_cover(fm_rim_s, crest_cover)
            + FOAM_SWASH * foam_cover(fm_depth_s, swash_life * swash_band * (1.0 - 0.6 * swash_age))
            + FOAM_LIP_LACE * foam_cover(fm_rim_s, lip_ring * mix(0.45, 0.8, swash_life)))
            * wall_suppression * energy;
    }
    // MONKEY (water flow): white water where the current is fast against a rock or a bank, where
    // the surface steps down, and wherever it is turbulent; and the faint lace a current carries.
    // All of it is zero on still water.
    var river_alpha = 0.0;
    if flowing {
        let fm_river = foam_mask_flow(p, FOAM_RIVER_MASK, 1.0 / FOAM_RIVER_TILE_YD,
            SURF_SCROLL * 1.85 * t + surf_grad * 0.35, ddx_p, ddy_p, true, phases);
        let rapid = smoothstep(1.5, 5.0, flow_speed);
        let rock_band = 1.0 - smoothstep(0.08, 0.25 + 0.12 * flow_speed, vertical_depth);
        let step_fall = smoothstep(0.10, 0.35, surface_slope) * flow_strength;
        let churn = clamp(rock_band * rapid + step_fall + 0.35 * flow_turb * flow_strength, 0.0,
            1.0);
        river_alpha = FOAM_RIVER * foam_cover(fm_river, churn)
            + FOAM_RIVER_DRIFT * foam_cover(fm_river, 0.45 * flow_strength * (0.6 + 0.4 * flow_turb));
    }
    // Forever's RT2 alpha: the sum, saturated.
    let foam_a = saturate(foam_gain * (fft_alpha + rim_alpha + contact_alpha + depth_alpha
        + surf_alpha + river_alpha));

    // ── Roughness from the slope variance (Forever: (0.5 var)^0.25, biased per type, 0.8 under foam) ─
    let rough_core = pow(max(0.5 * waves.variance * rough_gain, 0.0), 0.25);
    let rough_env = saturate(mix(row_rough.y, FOAM_ROUGHNESS, foam_a) + rough_core);
    let rough_sun = saturate(mix(row_rough.x, FOAM_ROUGHNESS, foam_a) + rough_core);

    // ── Light: sun, sky, fog, all LINEAR ────────────────────────────────────────────────────
    let to_light = -normalize(water_light[2].xyz);
    let celestial_dir = normalize(water.celestial.xyz);
    // MONKEY (water W3 tune): Forever's sun radiance is close to white; our Light.dbc sun colour is
    // strongly tinted (late-afternoon Elwynn/Westfall is near-orange), which turned the foam lace and
    // the glint orange-red. The water sees the sun desaturated toward its own luminance by `sun_sat`
    // (tune_d.x; 1 = our raw colour, 0 = white of the same luminance).
    let sun_raw = gamma_to_lin(water_light[1].rgb);
    let sun_lum = dot(sun_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sun_lin = mix(vec3<f32>(sun_lum), sun_raw, saturate(water.tune_d.x)) * sun_gain;
    let fog_lin = gamma_to_lin(fog.rgb);
    var sky_avg = mix(water.sky_horizon.rgb, water.sky_zenith.rgb, 0.45) * sky_gain;
    var sun_elev = to_light.y;
    // The horizon fade of the sun; an interior pool has no sun and no sky (its room's fog instead).
    var sun_h = smoothstep(0.0, 1.0, saturate((sun_elev + 0.1) * 5.0));
    if interior {
        sky_avg = fog_lin;
        sun_h = 0.0;
        sun_elev = 0.0;
    }

    // ── The column: what is behind, refracted, and the path to it ───────────────────────────
    // MONKEY (W1, legs in shallows): measured to the pixel's OWN depth, never to the clutter
    // ring's farthest tap (a wader's leg is a few pixels wide too). The path along the ray only
    // drives the refraction bend; Forever's absorption and shore fade use the Z-depth column.
    let own_thickness = min(max(water_view_distance(own_depth)
        - water_view_distance(in.clip_position.z), 0.0) / ray_cos, 1000.0);
    let path = min(select(own_thickness, ABSORB_MAX_PATH, own_depth <= 0.0), ABSORB_MAX_PATH);
    // Forever's refraction: the frame behind, offset by 0.005 x slope x min(50, thickness),
    // refused when the bent sample lands on anything IN FRONT of the water.
    let view_n = (view.view_from_world * vec4<f32>(n, 0.0)).xy;
    // MONKEY (bugfix B025): the bend is set by the column under THIS pixel, not by the bed the
    // clutter ring found behind it (a swimmer's legs drew as a shifted ghost of themselves).
    let own_h = view.world_from_clip * vec4<f32>(ndc_xy, own_depth, 1.0);
    var own_vertical = 1000.0;
    if own_depth > 0.0 && abs(own_h.w) > 1e-7 {
        own_vertical = clamp(in.world_position.y - own_h.y / own_h.w, 0.0, 1000.0);
    }
    let own_path = min(own_vertical / max(abs(to_view.y), 0.10), path);
    let bend_px = view_n * vec2<f32>(1.0, -1.0) * view.viewport.w * REFRACT_GAIN
        * min(REFRACT_PATH_MAX, own_path);
    let colour_top = vec2<i32>(textureDimensions(scene_colour)) - vec2<i32>(1);
    let bent = clamp(pixel + vec2<i32>(round(bend_px)), vec2<i32>(0), colour_top);
    let bent_depth = textureLoad(scene_depth, bent, 0).r;
    // MONKEY (bugfix B025): and a bend never crosses a silhouette.
    let own_far = water_view_distance(own_depth);
    let same_surface =
        abs(water_view_distance(bent_depth) - own_far) < 1.0 + 0.08 * min(own_far, 1000.0);
    // reverse-Z: smaller = farther than the water
    let use_bent = bent_depth < in.clip_position.z && same_surface;
    let behind = textureLoad(scene_colour, select(clamp(pixel, vec2<i32>(0), colour_top), bent,
        use_bent), 0).rgb;
    // th = the larger of the point column and the refracted column, Z-depth (Forever's `th`).
    var bed_z = own_z;
    if use_bent {
        bed_z = max(bed_z, min(max(water_view_distance(bent_depth) - wz, 0.0), 1000.0));
    }
    let th = min(select(bed_z, ABSORB_MAX_PATH, own_depth <= 0.0), ABSORB_MAX_PATH);

    // ── Absorption and in-scatter (§1.4) ───────────────────────────────────────────────────
    let transmit = exp(-th * row_sigma.w * sigma_gain * row_sigma.xyz);
    let nov = clamp(dot(n, to_view), 1e-4, 1.0);
    // Height variance of the FFT layers (slope^2 x (L / 2pi)^2, summed with the depth weight);
    // Forever's RT3.w. H = sqrt(hv / (hv + 1)).
    let hh = sqrt(waves.hvar / (waves.hvar + 1.0));
    let sun_cl = saturate(sun_elev);
    // The crest term of Forever's `t1.w`: our folded-wave foam stands in for it.
    let crest = fold;
    // c = cos between the eye ray and the light's travel direction: brightest looking toward the
    // sun through the water.
    let hg = hg_forever(dot(to_view, -to_light), row_col_b.w);
    let s_sun = hh * (row_k.x * nov * nov + row_k.y) / (4.0 * PI) * hg
        + crest / PI * row_k.w * sun_cl;
    let e_sun = select(sun_lin, vec3<f32>(0.0), interior) * PI
        * (0.98 - 0.98 * pow(1.0 - sun_cl, 5.0));
    let norm_k = 1.0 / max(1.0, row_k.z + row_k.w * crest / PI * sun_cl + row_k.y * hh
        + row_k.x * nov * nov * hh);
    let ins = norm_k * sun_h * e_sun * s_sun
        + row_k.z * (e_sun / (4.0 * PI) * exp(-0.005 * wz) + 0.9333 * sky_avg);
    // The scatter colour: A over B by the wave height. Our FFT layers carry no height (slopes
    // only), so the height is 0 here and the blend sits at its midpoint (Forever's wave heights
    // are a few hands against a 2.7-6 yd scale, so it hardly moves either).
    var col = mix(row_col_b.xyz, row_col_a.xyz, 0.5);
    // MONKEY (water): an interior pool's authored MOMT colour tints the type's palette.
    if interior {
        col = mix(col, gamma_to_lin(in.colour.rgb), 0.5);
    }
    // The scatter is a surface term and takes the fog.
    let scatter = mix(fog_lin, col * ins, fog.w) * (vec3<f32>(1.0) - transmit) * scatter_gain;

    // ── Reflection: the sky only (Forever), Karis' EnvBRDFApprox at F0 0.02 ─────────────────
    var refl_dir = reflect(-to_view, n);
    // Forever clamps the reflection vector above the horizon.
    if refl_dir.y < 0.0 {
        let flat_r = vec3<f32>(refl_dir.x, 0.0, refl_dir.z);
        refl_dir = select(vec3<f32>(0.0, 0.0, 1.0), normalize(flat_r), length(flat_r) > 1e-5);
    }
    var sky = water_sky_lin(refl_dir, rough_env) * sky_gain;
    // MONKEY (water): an interior pool has no sky; it reflects its room's fog colour.
    if interior {
        sky = fog_lin;
    }
    var env_f = env_brdf_approx(WATER_F0, rough_env, nov) * row_rough.z * env_gain;
    // The scenery too, only on request: the tune file's `refl_ssr = 1`, or High with
    // `WOW_WATER_REFLECT=1|2` (`water.mirror.w`). Forever reflects the sky alone, so the default is
    // off - the planar mirror first, the screen-space march where it does not cover.
    if high && (water.mirror.w > 0.5 || ssr_on) {
        let ssr_n = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), n, SSR_RIPPLE));
        let ssr_dir = reflect(-to_view, ssr_n);
        let planar = water_planar(in.world_position.xyz,
            reflect(-to_view, vec3<f32>(0.0, 1.0, 0.0)), ssr_dir, select(0.3, 1.6, ocean_mesh));
        let fresnel = env_f;
        if env_f > 0.02 && ssr_dir.y > 0.0 && planar.w < 0.999 {
            let hit = water_ssr(in.world_position.xyz, ssr_dir);
            let facing = 1.0 - smoothstep(0.55, 0.9, dot(ssr_dir, to_view));
            sky = mix(sky, gamma_to_lin(hit.rgb), hit.w * facing);
            env_f = mix(env_f, max(env_f, 0.42), hit.w * facing);
        }
        sky = mix(sky, gamma_to_lin(planar.rgb), planar.w);
        env_f = mix(env_f, max(env_f, PLANAR_FLOOR * smoothstep(0.06, 0.3, fresnel)), planar.w);
    }
    // The sky reflection is a surface term and takes the fog.
    let env = env_f * mix(fog_lin, sky, fog.w);

    // ── The sun (or moon): one lobe round the reflection vector (§1.4) ──────────────────────
    var glint = vec3<f32>(0.0);
    if !interior {
        let glint_h = smoothstep(0.0, 1.0, saturate((celestial_dir.y + 0.1) * 5.0));
        let lobe = sun_lobe(rough_sun, dot(refl_dir, celestial_dir), disk_deg);
        if water.celestial.w > 0.5 {
            // The white moon, at its own peak intensity (never nightGain or the moon-shadow weight).
            glint = vec3<f32>(0.80, 0.88, 1.0) * MOON_SPEC_GAIN * 0.35 * glint_h * lobe;
        } else {
            glint = sun_lin * glint_h * lobe;
        }
        glint *= glint_scale;
    }

    let lights = water_local_lights(in.world_position.xyz, n, to_view, interior);

    // ── Foam lighting and the transmission of the bed (§1.4) ────────────────────────────────
    // The foam is white, lit by the sky and by the sun where it stands in the light: a wide
    // wrap on a calm surface, a tight N.L^8 on freshly folded foam.
    let ndl = saturate(dot(n, to_light));
    let fold_s = smoothstep(0.0, 1.0, saturate(10.0 * fold)) * sun_cl;
    let foam_lit_k = mix(saturate(ndl + 0.25), pow(ndl, 8.0), fold_s);
    var foam_lit = mix(sky_avg, sun_lin, saturate(sun_h * foam_lit_k)) * saturate(sun_h + 0.2);
    if interior {
        foam_lit = fog_lin * 0.6;
    }
    // Foam is a surface term, fogged like the scatter.
    foam_lit = mix(fog_lin, foam_lit, fog.w);
    // `behind` is already fogged (the terrain and model shaders did it at the bed's depth).
    let bed = gamma_to_lin(behind);
    // Fresnel on H.V, not N.V (as in Forever's shader).
    let half_v = normalize(to_light + to_view);
    let f_hv = 0.02 + 0.98 * pow(1.0 - saturate(dot(half_v, to_view)), 5.0);
    let under = mix(bed * transmit, foam_lit, foam_a) * (1.0 - f_hv * sun_h);

    // ── Forever's composite: scene + s * (scatter - scene + env + sun + under) ───────────────
    // Alpha blending does the `scene` part: rgb = scatter + env + sun + under, alpha = s, where
    // s = sat(2 th) is the half-yard shore fade over the pixel's own column.
    let fade_t = select(th, thickness, own_depth <= 0.0);
    let shore_fade = saturate(2.0 * fade_t);
    let total = (scatter + (env + glint + lights) * fog.w + under) * exposure;
    // Already fogged, term by term (see `water_fog`): the caller must not fog it again.
    return vec4<f32>(lin_to_gamma(total), shore_fade);
}

// Local lights (torches, fixtures): rank candidates by actual fragment distance, not table
// order. Only four lights are shaded.
fn water_local_lights(world_pos: vec3<f32>, n: vec3<f32>, to_view: vec3<f32>, interior: bool)
    -> vec3<f32> {
    var nearest = array<u32, 4>(256u, 256u, 256u, 256u);
    var distances = array<f32, 4>(900.0, 900.0, 900.0, 900.0);
    let scan = select(WATER_LIGHT_SCAN_ENHANCED, WATER_LIGHT_SCAN_HIGH, water.mode.x > 1.5);
    for (var i = 0u; i < min(u32(water_light[20].x), scan); i += 1u) {
        let colour = water_light[21u + 2u * i + 1u];
        // MONKEY (water): outside takes only exterior lights; a true interior pool takes only its
        // room fixtures. This keeps street torches on canals and out of pools behind closed walls.
        let interior_fixture = colour.w >= 0.5;
        if interior_fixture != interior { continue; }
        let delta = water_light[21u + 2u * i].xyz - world_pos;
        let squared_distance = dot(delta, delta);
        if squared_distance >= distances[3] { continue; }
        var slot = 3u;
        loop {
            if slot == 0u { break; }
            if squared_distance >= distances[slot - 1u] { break; }
            distances[slot] = distances[slot - 1u];
            nearest[slot] = nearest[slot - 1u];
            slot -= 1u;
        }
        distances[slot] = squared_distance;
        nearest[slot] = i;
    }
    var lights = vec3<f32>(0.0);
    for (var j = 0u; j < 4u; j += 1u) {
        if nearest[j] == 256u { continue; }
        let pos = water_light[21u + nearest[j] * 2u];
        let colour = water_light[21u + nearest[j] * 2u + 1u];
        let delta = pos.xyz - world_pos;
        let distance = sqrt(max(distances[j], 0.0001));
        let light_dir = delta / distance;
        let reach = min(select(pos.w, 2.0 * colour.w, colour.w >= 0.5), 30.0);
        let attenuation = pow(1.0 - smoothstep(0.0, max(reach, 0.01), distance), 2.0);
        lights += gamma_to_lin(colour.rgb)
            * pow(max(dot(n, normalize(light_dir + to_view)), 0.0), 64.0)
            * max(dot(n, light_dir), 0.0) * attenuation * 0.7;
    }
    return lights;
}
