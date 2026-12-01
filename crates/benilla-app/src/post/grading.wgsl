// Ported from WarcraftXL (https://github.com/WarcraftXL) by iThorgrim — module wxl-retail-grading, Grading.cpp, shaders/Grading.ps.hlsl.
// Used with the author's permission; attribution required. See THIRD-PARTY.md.
// MONKEY (post): real 32³ textures make the original 1024x32 strip's two bilinear taps plus
// lerp(fract(b*31)) one hardware-trilinear lookup, for both the day and night cubes.

#import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput

@group(0) @binding(0) var scene: texture_2d<f32>;
@group(0) @binding(1) var scene_sampler: sampler;
@group(0) @binding(2) var day_lut: texture_3d<f32>;
@group(0) @binding(3) var night_lut: texture_3d<f32>;
@group(0) @binding(4) var lut_sampler: sampler;

struct Grade {
    control: vec4<f32>,
    // MONKEY (cine grade): x = amount (0 off / 1 / 1.5 strong, storm-reduced), y = indoor weight,
    // z = vignette, w = S-curve contrast. Our own code, not part of the WarcraftXL port.
    cine: vec4<f32>,
};
@group(0) @binding(5) var<uniform> grade: Grade;
// MONKEY (polish): the previous zone's pair, crossfaded out over `grade.control.z`.
@group(0) @binding(6) var prev_day_lut: texture_3d<f32>;
@group(0) @binding(7) var prev_night_lut: texture_3d<f32>;

fn grade_one(lut: texture_3d<f32>, color: vec3<f32>) -> vec3<f32> {
    // Half a texel in from each face, with 31 intervals across the 32-texel cube.
    let uvw = color * (31.0 / 32.0) + vec3(0.5 / 32.0);
    return textureSampleLevel(lut, lut_sampler, uvw, 0.0).rgb;
}

// ── MONKEY (cine grade) ─────────────────────────────────────────────────────────────────────
// A warm "remastered" look: filmic S-curve, warm split-toning (golden outdoors, amber indoors),
// hue-selective saturation, vignette. Values are the gamma-space 0..1 scene (Tonemapping::None).
// Every constant below is the level-1 look; `cine.x` scales it (1.5 at cinematicGrade 2).

const LUMA: vec3<f32> = vec3(0.2126, 0.7152, 0.0722);
// Black point lifted out of the S-curve: outdoors / indoors (near-black but never clipped flat).
const CINE_BLACK_OUT: f32 = 0.018;
const CINE_BLACK_IN: f32 = 0.032;
// Split-tone gains, luma-normalised in `tint_gain` so they shift hue without changing brightness.
// Outdoors: cream/gold sunlight on highlights, neutral-to-slightly-cool shadows.
const CINE_OUT_HIGH: vec3<f32> = vec3(1.10, 1.01, 0.80); // tuned 2026-11-16: warmer sun on stone
const CINE_OUT_SHADOW: vec3<f32> = vec3(0.97, 1.00, 1.05);
// Indoors: honey/amber mids + highlights, warm-brown (not grey) shadows.
const CINE_IN_HIGH: vec3<f32> = vec3(1.16, 0.98, 0.72);
const CINE_IN_SHADOW: vec3<f32> = vec3(1.08, 0.98, 0.84);
// Outdoor highlight warmth kept at full night (moonlight must stay blue): 30%.
const CINE_NIGHT_OUT_WARM: f32 = 0.3;
// Saturation lift k in s' = s * (1 + k * (1 - s)): mid-saturation warm hues get ~+15% outdoors,
// ~+22% indoors; already-vivid colours barely move and HSV keeps the max channel (no clipping).
const CINE_WARM_SAT_OUT: f32 = 0.38;
const CINE_WARM_SAT_IN: f32 = 0.44;
const CINE_GREEN_SAT: f32 = 0.18;
const CINE_BLUE_SAT: f32 = 0.08;
// Hue shifts (fraction of the colour wheel): greens toward yellow, blues toward cyan.
const CINE_GREEN_SHIFT: f32 = -0.012;
const CINE_BLUE_SHIFT: f32 = -0.018;
// Vignette radius: starts at 40% of the half-diagonal, full strength in the corners.
const CINE_VIGNETTE_START: f32 = 0.40;
const CINE_VIGNETTE_END: f32 = 1.0;

// MONKEY (snow grade): the share of a pixel treated as near-white, low-saturation highlight (snow,
// frost, mist, cloud): bright (luma 0.5 -> 0.75) and unsaturated (HSV s 0.15 -> 0.38 fades it out).
fn snow_protect(c: vec3<f32>) -> f32 {
    let mx = max(c.r, max(c.g, c.b));
    let sat = (mx - min(c.r, min(c.g, c.b))) / max(mx, 1e-4);
    return smoothstep(0.5, 0.75, dot(c, LUMA)) * (1.0 - smoothstep(0.15, 0.38, sat));
}

fn tint_gain(t: vec3<f32>, amount: f32) -> vec3<f32> {
    let g = mix(vec3(1.0), t, amount);
    return g / max(dot(g, LUMA), 1e-3);
}

fn rgb_to_hsv(c: vec3<f32>) -> vec3<f32> {
    let mx = max(c.r, max(c.g, c.b));
    let mn = min(c.r, min(c.g, c.b));
    let d = mx - mn;
    var h = 0.0;
    if (d > 1e-5) {
        if (mx == c.r) {
            h = (c.g - c.b) / d;
            if (h < 0.0) { h = h + 6.0; }
        } else if (mx == c.g) {
            h = (c.b - c.r) / d + 2.0;
        } else {
            h = (c.r - c.g) / d + 4.0;
        }
        h = h / 6.0;
    }
    let s = select(0.0, d / max(mx, 1e-5), mx > 1e-5);
    return vec3(h, s, mx);
}

fn hsv_to_rgb(c: vec3<f32>) -> vec3<f32> {
    let k = vec3(1.0, 2.0 / 3.0, 1.0 / 3.0);
    let p = abs(fract(vec3(c.x) + k) * 6.0 - vec3(3.0));
    return c.z * mix(vec3(1.0), clamp(p - vec3(1.0), vec3(0.0), vec3(1.0)), c.y);
}

// A bump of width `w` around hue `center` on the wrapping wheel.
fn hue_band(h: f32, center: f32, w: f32) -> f32 {
    let d = abs(fract(h - center + 0.5) - 0.5);
    return 1.0 - smoothstep(0.0, w, d);
}

fn cinematic(color: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let amount = grade.cine.x;
    let indoor = grade.cine.y;
    var c = max(color, vec3(0.0));
    // MONKEY (snow grade): near-white, low-saturation highlights (snow, frost, mist, cloud) keep
    // their own colour: the warm highlight tint and the warm-hue saturation lift fade out over
    // them, so daylight snow stays blue-white instead of turning to sand. Keyed on the graded
    // input, before the S-curve.
    let protect = snow_protect(c);

    // 1. Filmic S-curve on luma with a black point: crushed but not clipped blacks, rolled
    //    highlights (the smoothstep's slope at 0 and 1 is 1 - contrast, never zero).
    let y = dot(c, LUMA);
    let black = mix(CINE_BLACK_OUT, CINE_BLACK_IN, indoor) * min(amount, 1.5);
    let y1 = clamp((y - black) / (1.0 - black), 0.0, 1.0);
    // Night outdoors: half the S-curve, so dark zones (Duskwood) keep their readable midtones.
    let contrast = grade.cine.w * mix(1.0, mix(0.5, 1.0, indoor), grade.control.y);
    let s_curve = mix(y1, y1 * y1 * (3.0 - 2.0 * y1), clamp(contrast, 0.0, 0.8));
    // Midtone lift (tuned on the A/B shots: the S-curve alone read too dark outdoors).
    let curved = pow(s_curve, mix(1.0, 0.9, min(amount, 1.0)));
    c = c * (curved / max(y, 1e-4));

    // 2. Warm split-toning by luma: shadows below ~0.4, mids + highlights above ~0.15.
    let ly = dot(c, LUMA);
    let shadow_w = 1.0 - smoothstep(0.04, 0.40, ly);
    let high_w = smoothstep(mix(0.25, 0.12, indoor), 0.85, ly);
    let night_out = mix(1.0, CINE_NIGHT_OUT_WARM, grade.control.y);
    let high_amount = amount * mix(night_out, 1.0, indoor) * (1.0 - protect);
    let high_t = mix(CINE_OUT_HIGH, CINE_IN_HIGH, indoor);
    let shadow_t = mix(CINE_OUT_SHADOW, CINE_IN_SHADOW, indoor);
    var gain = mix(vec3(1.0), tint_gain(shadow_t, amount), shadow_w)
        * mix(vec3(1.0), tint_gain(high_t, high_amount), high_w);
    // Blue-dominant pixels (stained glass, window light) skip the warm tint so they pop.
    let cool = clamp((c.b - max(c.r, c.g)) * 6.0, 0.0, 1.0);
    gain = mix(gain, vec3(1.0), cool * 0.85);
    c = c * gain;
    // MONKEY (snow grade): and those protected highlights are drawn a third of the way toward a
    // cool white of their own luma, so lit snow under a warm sun reads blue-white, not cream.
    c = mix(c, dot(c, LUMA) * vec3(0.96, 1.0, 1.07), 0.35 * protect * min(amount, 1.0));

    // 3. Hue-selective saturation: warm hues (red..yellow) up, greens richer and a touch yellow,
    //    blues kept clean and nudged toward cyan.
    var hsv = rgb_to_hsv(max(c, vec3(0.0)));
    let warm = hue_band(hsv.x, 0.075, 0.11);
    let green = hue_band(hsv.x, 0.30, 0.12);
    let blue = hue_band(hsv.x, 0.60, 0.10);
    let k = amount * (warm * mix(CINE_WARM_SAT_OUT, CINE_WARM_SAT_IN, indoor) * (1.0 - protect)
        + green * CINE_GREEN_SAT + blue * CINE_BLUE_SAT);
    hsv.y = clamp(hsv.y * (1.0 + k * (1.0 - hsv.y)), 0.0, 1.0);
    hsv.x = fract(hsv.x + amount * (green * CINE_GREEN_SHIFT + blue * CINE_BLUE_SHIFT) + 1.0);
    c = hsv_to_rgb(hsv);

    // Hue-preserving gamut fold: a channel past 1 desaturates toward luma instead of clipping.
    let l = clamp(dot(c, LUMA), 0.0, 1.0);
    let mx = max(c.r, max(c.g, c.b));
    if (mx > 1.0) {
        c = vec3(l) + (c - vec3(l)) * ((1.0 - l) / max(mx - l, 1e-4));
    }

    // 4. Vignette: corners darkened by `cine.z` (0.2 at level 1).
    let r = length(uv - vec2(0.5)) * 1.41421356;
    c = c * (1.0 - grade.cine.z * smoothstep(CINE_VIGNETTE_START, CINE_VIGNETTE_END, r));
    return max(c, vec3(0.0));
}
// ── end MONKEY (cine grade) ─────────────────────────────────────────────────────────────────

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let source = textureSampleLevel(scene, scene_sampler, in.uv, 0.0);
    let base = clamp(source.rgb, vec3(0.0), vec3(1.0));
    let day = grade_one(day_lut, base);
    let night = grade_one(night_lut, base);
    let authored = mix(day, night, grade.control.y);
    var graded = mix(base, authored, grade.control.x);
    // MONKEY (polish): mid-crossfade, the previous zone's pair through the same day/night blend
    // at its own strength; a missing zone or LUT is the identity cube, so it fades to ungraded.
    if (grade.control.z < 1.0) {
        let prev_day = grade_one(prev_day_lut, base);
        let prev_night = grade_one(prev_night_lut, base);
        let prev_authored = mix(prev_day, prev_night, grade.control.y);
        let prev_graded = mix(base, prev_authored, grade.control.w);
        graded = mix(prev_graded, graded, grade.control.z);
    }
    // MONKEY (snow grade): the zone LUT (Elwynn's is warm) also skips near-white highlights; it,
    // not the cine tint, was most of the sand-gold on daylight snow (blue 204 -> 141 of 255).
    // Keyed on the ungraded scene. Only while the cine grade runs, so the WarcraftXL LUT path
    // alone is untouched.
    if (grade.cine.x > 0.0) {
        graded = mix(graded, base, snow_protect(base));
    }
    // MONKEY (cine grade): after the zone LUT, on the LDR part only.
    if (grade.cine.x > 0.0) {
        graded = cinematic(graded, in.uv);
    }
    // Bloom already consumed the HDR signal; preserve its remaining excess for the FFX clamp.
    return vec4(graded + max(source.rgb - vec3(1.0), vec3(0.0)), source.a);
}
