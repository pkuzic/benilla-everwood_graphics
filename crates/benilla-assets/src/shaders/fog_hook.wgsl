#define_import_path benilla::fog_hook

// MONKEY (p0 fog hook): the ONE place the distance fog is computed.
//
// Every receiver — terrain, wow_model, static_gx, liquid, enhanced_water, wow_effect, wdl — calls
// in here instead of hand-rolling the fog law, so a new fog model touches this file only (the
// `shadow_hook.wgsl` pattern). Pure functions: the receivers bind the shared light buffer at
// different slots (material binding 90, group 2 binding 0, group 1 binding 2, binding 105), so
// every value arrives as an argument and this file owns no bindings.
//
// The classic law is the reference's GL_LINEAR fog on PLANAR eye-Z in gamma space (terrain.wgsl
// has the full note): `factor = clamp((end - eye_z) / max(end - start, 0.001), 0, 1)`, then
// `mix(fog_rgb, rgb, factor)`. The expressions below are the ones the receivers carried, in the
// same order, so the classic result is bit-identical.
//
// Extension point for the FOG lane: `fog_sample` branches on `mf.fog_d.x` (`MonkeyFrame.fog_model`,
// 0 classic / 1 modern). The modern arm currently returns the classic result.
//
// MONKEY (fog): the Modern model (cvar `fogModel` 1; CPU half `lighting/fog_model.rs`). `fog_d.x`
// holds the scene fog end when Modern is on (0 = Classic, every path below is then untouched):
// - survival: radial distance, exponential from the zone's start, fitted so 60 % survives at the
//   middle of the 1.12 span, closed linearly over the last stretch (from max(start, 0.3·end), the
//   modern client's 1/0.7 end fade) so the fog still ends where the zone authored it; optional
//   height fog below `fog_a.y` (Bevy Y); `fog_a.w` blends back toward the 1.12 linear ramp.
// - colour (scene colour only, never the black/white/grey blend policies): shifts to the end-fog
//   colour `fog_c` by (d / end)³, then leans to the sun-fog colour `fog_b` inside a cubic lobe around
//   the sun (cosine threshold `fog_d.y`, direction octahedral in `fog_d.zw`; strength already faded
//   for night on the CPU).
// - only spans ending at the scene fog end take it: an interior WMO fog pair stays classic.
// - the WDL hull's own (0, 1) pair asks for the horizon: fully fogged, in the far colour.
// The sky dome (`fog_sky_horizon`) and the volumetric haze (`fog_modern_colour`) call the same
// colour function, so the fogged world, the far hull and the sky's horizon meet in one colour.

#import benilla::monkey_frame::MonkeyFrame

// The classic survival factor: 1 = no fog, 0 = fully fogged.
fn fog_linear(eye_z: f32, span: vec2<f32>) -> f32 {
    let denom = max(span.y - span.x, 0.001);
    return clamp((span.y - eye_z) / denom, 0.0, 1.0);
}

// MONKEY (fog): exp survival at the span midpoint = 0.6, i.e. k·(end − start) = −2·ln 0.6.
const FOG_EXP_MID: f32 = 1.0216512;

// MONKEY (fog): the unit vector packed by `fog_model::oct_encode`.
fn fog_oct_decode(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e.x, 1.0 - abs(e.x) - abs(e.y), e.y);
    let t = max(-v.y, 0.0);
    v.x += select(t, -t, v.x >= 0.0);
    v.z += select(t, -t, v.z >= 0.0);
    return normalize(v);
}

// MONKEY (fog): whether the Modern model is on for this frame.
fn fog_is_modern(sel_row: vec4<f32>) -> bool {
    return sel_row.x > 0.5;
}

// GFX (forever atmosphere): cvar `atmosphere` (CPU half `lighting/fog_model.rs`). Its STRENGTH
// rides `fog_d.y` as `sun_fog_angle + 4 * n`, `n = round(strength * 16)`
// (`monkey_frame::ATMOS_LANE_STEP` / `ATMOS_LANE_UNITS`; the light blob has no free lane). Off packs
// n = 0, which decodes to the angle exactly, so every pre-existing path is bit-identical.
// On (Modern only): a distance haze over the scene (aerial perspective, optical depth `k` at the
// scene fog end) plus a Mie-like forward-scatter glow toward the sun in the haze, the fog and the
// sky. GFX (gfxpick 1124): the glow is SCREENED onto its base (`fog_atmos_screen`), never added:
// added, it stacked on the sky's own sun glow and blew the sky round the sun into one white blob.
// Screened, it lifts the darker haze and sky and fades out as the base nears white, so the sun's
// disc and halo keep their gradation.
const FOG_ATMOS_STEP: f32 = 4.0;
const FOG_ATMOS_UNITS: f32 = 16.0;
// Glow gain and haze share at strength 1 (tier 1); the haze share is capped.
const FOG_ATMOS_GLOW: f32 = 0.35;
const FOG_ATMOS_HAZE: f32 = 0.32;
const FOG_ATMOS_HAZE_MAX: f32 = 0.7;
const FOG_ATMOS_K: f32 = 1.8;

fn fog_atmos_lane(sel_row: vec4<f32>) -> f32 {
    return floor((sel_row.y + 2.0) / FOG_ATMOS_STEP);
}

// The atmosphere strength (0 = off).
fn fog_atmos_tier(sel_row: vec4<f32>) -> f32 {
    return fog_atmos_lane(sel_row) / FOG_ATMOS_UNITS;
}

// The sun-fog cosine threshold with the strength stripped.
fn fog_sun_angle(sel_row: vec4<f32>) -> f32 {
    return sel_row.y - FOG_ATMOS_STEP * fog_atmos_lane(sel_row);
}

// Henyey-Greenstein normalised to 1 toward the sun.
fn fog_hg_norm(c: f32, g: f32) -> f32 {
    let a = 1.0 + g * g - 2.0 * g * c;
    return pow((1.0 - g) * (1.0 - g) / a, 1.5);
}

// The forward-scatter glow weight along unit `dir` (0 = off / night, ~strength/2 at the sun).
fn fog_atmos_glow(dir: vec3<f32>, sel_row: vec4<f32>) -> f32 {
    let s = fog_atmos_tier(sel_row);
    if (s <= 0.0) {
        return 0.0;
    }
    let sun = fog_oct_decode(sel_row.zw);
    let day = smoothstep(-0.1, 0.05, sun.y);
    let c = dot(dir, sun);
    // GFX (gfxpick 1124): a wide lobe only; the tight core lobe (g 0.92) doubled the sky's own sun
    // glow (`sky_fx::sun_glow`) right where the sky is already brightest.
    let mie = 0.8 * fog_hg_norm(c, 0.6) + 0.2 * fog_hg_norm(c, 0.8);
    return FOG_ATMOS_GLOW * s * day * mie;
}

// GFX (gfxpick 1124): `add` (colour x glow weight) screened onto `base`: the lift shrinks as a
// channel nears 1 and never passes it, so bright sky and the sun's halo are not pushed to white.
fn fog_atmos_screen(base: vec3<f32>, add: vec3<f32>) -> vec3<f32> {
    let b = clamp(base, vec3<f32>(0.0), vec3<f32>(1.0));
    return max(base, b + max(add, vec3<f32>(0.0)) * (vec3<f32>(1.0) - b));
}

// The haze's share (0..FOG_ATMOS_HAZE_MAX) at radial distance `d` for scene fog end `end`.
fn fog_atmos_haze(d: f32, end: f32, sel_row: vec4<f32>) -> f32 {
    let s = fog_atmos_tier(sel_row);
    if (s <= 0.0) {
        return 0.0;
    }
    let share = min(FOG_ATMOS_HAZE * s, FOG_ATMOS_HAZE_MAX);
    return share * (1.0 - exp(-FOG_ATMOS_K * d / max(end, 1.0)));
}

// MONKEY (fog): the Modern fog colour seen along unit `dir` at radial distance `d` (yd), from the
// scene fog colour `base`: end-fog shift, then the sun lobe. `d` may be huge (the sky).
fn fog_modern_colour(
    base: vec3<f32>,
    dir: vec3<f32>,
    d: f32,
    sun_row: vec4<f32>,
    end_row: vec4<f32>,
    sel_row: vec4<f32>,
) -> vec3<f32> {
    var c = base;
    if (end_row.w > 0.0) {
        let t = clamp(d / end_row.w, 0.0, 1.0);
        c = mix(c, end_row.rgb, t * t * t);
    }
    if (sun_row.w > 0.0) {
        let sun = fog_oct_decode(sel_row.zw);
        let a = fog_sun_angle(sel_row); // GFX (forever atmosphere): the tier stripped
        let s = clamp((dot(dir, sun) - a) / max(1.0 - a, 0.001), 0.0, 1.0);
        c = mix(c, sun_row.rgb, sun_row.w * s * s * s);
    }
    return c;
}

// MONKEY (fog): the Modern survival (1 = no fog) at radial distance `d` for the pair `span`.
fn fog_modern_survival(span: vec2<f32>, d: f32, world_y: f32, height_row: vec4<f32>) -> f32 {
    let len = max(span.y - span.x, 0.001);
    let k = FOG_EXP_MID / len;
    let x = max(d - span.x, 0.0);
    var expo = exp(-k * x);
    if (height_row.x > 0.0) {
        // Extra density at and below the plane, fading out `1 / falloff` yd above it.
        let hf = clamp(1.0 - (world_y - height_row.y) * height_row.z, 0.0, 1.0);
        expo = mix(expo, exp(-k * (1.0 + height_row.x) * x), hf);
    }
    let fade_from = max(span.x, 0.3 * span.y);
    let end_fade = clamp((span.y - d) / max(span.y - fade_from, 0.001), 0.0, 1.0);
    let linear = clamp((span.y - d) / len, 0.0, 1.0);
    return mix(min(expo, end_fade), linear, clamp(height_row.w, 0.0, 1.0));
}

// MONKEY (fog): the sky dome's low band under Modern. `col` is the dome's own colour at `dir`,
// `horizon_rgb` the colour it uses at 0° (the scene fog colour); the far fog colour along `dir`
// replaces the horizon and eases into the dome's own gradient by 15° of elevation (a mix, never an
// offset, so an already warm dusk ring is not pushed past itself).
// Classic returns `col` untouched.
fn fog_sky_horizon(
    col: vec3<f32>,
    horizon_rgb: vec3<f32>,
    dir: vec3<f32>,
    sun_row: vec4<f32>,
    end_row: vec4<f32>,
    sel_row: vec4<f32>,
) -> vec3<f32> {
    if (!fog_is_modern(sel_row)) {
        return col;
    }
    let far = fog_modern_colour(horizon_rgb, dir, 1.0e9, sun_row, end_row, sel_row);
    let elev = asin(clamp(dir.y, -1.0, 1.0));
    let w = 1.0 - smoothstep(0.0, 0.26179939, elev);
    return mix(col, far, w);
}

// The fog a surface stands in: rgb = the fog colour, w = how much of the surface survives (1 = no
// fog). `fog_rgb` is the colour the caller's policy picked; `scene_colour` is true when that is the
// scene's own fog colour (false for the forced black/white/grey policies of additive, Mod and Mod2x
// batches, which a new model may attenuate but must not recolour). `span` = (start, end) yd,
// `eye_z` = planar eye depth (yd), `world_pos` / `camera_pos` in Bevy world space.
fn fog_sample(
    fog_rgb: vec3<f32>,
    span: vec2<f32>,
    eye_z: f32,
    world_pos: vec3<f32>,
    camera_pos: vec3<f32>,
    scene_colour: bool,
    mf: MonkeyFrame,
) -> vec4<f32> {
    let classic = vec4<f32>(fog_rgb, fog_linear(eye_z, span));
    if (mf.fog_d.x > 0.5) {
        // MONKEY (fog): the Modern model (header).
        let delta = world_pos - camera_pos;
        let d = length(delta);
        let dir = delta / max(d, 0.0001);
        if (span.x == 0.0 && span.y == 1.0) {
            // The WDL hull's own pair: the horizon, fully fogged in the far colour.
            // GFX (forever atmosphere): the far hull glows toward the sun too (0 when off).
            let hull = fog_atmos_screen(
                fog_modern_colour(fog_rgb, dir, d, mf.fog_b, mf.fog_c, mf.fog_d),
                mf.fog_b.rgb * fog_atmos_glow(dir, mf.fog_d),
            );
            return vec4<f32>(hull, 0.0);
        }
        if (abs(span.y - mf.fog_d.x) > 0.01) {
            // Not the scene fog (an interior WMO pair): classic.
            return classic;
        }
        var rgb = fog_rgb;
        if (scene_colour) {
            rgb = fog_modern_colour(fog_rgb, dir, d, mf.fog_b, mf.fog_c, mf.fog_d);
        }
        var survival = fog_modern_survival(span, d, world_pos.y, mf.fog_a);
        // GFX (forever atmosphere): the haze layer in front of the fog, lit toward the sun. The
        // haze and the fog share one colour, so the two layers fold into one (colour, survival).
        if (fog_atmos_tier(mf.fog_d) > 0.0) {
            survival = survival * (1.0 - fog_atmos_haze(d, mf.fog_d.x, mf.fog_d));
            if (scene_colour) {
                rgb = fog_atmos_screen(rgb, mf.fog_b.rgb * fog_atmos_glow(dir, mf.fog_d));
            }
        }
        return vec4<f32>(rgb, survival);
    }
    return classic;
}

// Fog `rgb` in place: `mix(fog colour, rgb, survival)`. Same arguments as `fog_sample`.
fn apply_fog(
    rgb: vec3<f32>,
    fog_rgb: vec3<f32>,
    span: vec2<f32>,
    eye_z: f32,
    world_pos: vec3<f32>,
    camera_pos: vec3<f32>,
    scene_colour: bool,
    mf: MonkeyFrame,
) -> vec3<f32> {
    let f = fog_sample(fog_rgb, span, eye_z, world_pos, camera_pos, scene_colour, mf);
    return mix(f.rgb, rgb, f.w);
}
