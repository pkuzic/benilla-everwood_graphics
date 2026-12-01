// FFXGlow, the reference's full-screen glow (`FFXGlow.bls`, `FFXGauss4.bls`):
//   blur = Gauss4(Gauss4(Box4(scene → ¼), horizontal), vertical)
//   out  = lerp(screen, blur, z) + w · blur²
// `w` is the zone's LightParams glow weight, `z` the drunk or underwater haze mix. Tap offsets
// count source texels from texel-centre UVs, with no half-texel shift. The math runs on gamma
// bytes, and every scene read clamps to 1.0 because the float target does not saturate.

#import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput

@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_samp: sampler;
// Combine-pass bindings, unbound in the downsample and blur passes.
@group(0) @binding(2) var blur_tex: texture_2d<f32>;
struct FfxCombine {
    // x = zone glow weight `w` (both combines), y = FFXDeath gate (1 while a ghost, no ramp),
    // z = haze mix, w = deband dither on.
    lane: vec4<f32>,
    // xy = the GlowWave phases `(t mod 3174)/3174` and `(t mod 2805)/2805`, t in ms;
    // MONKEY (perf 1115): z = FSR armed, w = RCAS lobe multiplier 2^-sharpness.
    wave: vec4<f32>,
}
@group(0) @binding(3) var<uniform> ffx: FfxCombine;
// The 128×128 wave LUT and its repeat sampler: bound on every combine, sampled only underwater.
@group(0) @binding(4) var wave_tex: texture_2d<f32>;
@group(0) @binding(5) var wave_samp: sampler;



// Box4, full → ¼: four bilinear taps over a 4×4 footprint (`0xce89cc`), each clamped to 1.0 like
// the reference's byte target; an unclamped super-white would square into a hard glow disc.
@fragment
fn fs_downsample(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(in_tex));
    let one = vec4<f32>(1.0);
    return (min(textureSample(in_tex, in_samp, in.uv + vec2<f32>(-1.5, -1.5) * texel), one)
        + min(textureSample(in_tex, in_samp, in.uv + vec2<f32>(0.5, -1.5) * texel), one)
        + min(textureSample(in_tex, in_samp, in.uv + vec2<f32>(0.5, 0.5) * texel), one)
        + min(textureSample(in_tex, in_samp, in.uv + vec2<f32>(-1.5, 0.5) * texel), one))
        * 0.25;
}

// Gauss4: taps at ±0.5 and ±2.5 source texels (0x6cad10), weights from FFXGauss4.bls.
fn gauss4(uv: vec2<f32>, axis: vec2<f32>) -> vec4<f32> {
    let texel = axis / vec2<f32>(textureDimensions(in_tex));
    return textureSample(in_tex, in_samp, uv - 2.5 * texel) * 0.125
        + textureSample(in_tex, in_samp, uv - 0.5 * texel) * 0.375
        + textureSample(in_tex, in_samp, uv + 0.5 * texel) * 0.375
        + textureSample(in_tex, in_samp, uv + 2.5 * texel) * 0.125;
}

@fragment
fn fs_gauss_h(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    return gauss4(in.uv, vec2<f32>(1.0, 0.0));
}

@fragment
fn fs_gauss_v(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    return gauss4(in.uv, vec2<f32>(0.0, 1.0));
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

// Deviation, opt-in (MONKEY p0: cvar `skyDither`, or `WOW_DITHER=1`): a dither against banding, which the reference's 8-bit
// framebuffer lacks. The hash is Bevy's `screen_space_dither`, copied here because Bevy applies
// it only in the tonemapping pass that `Tonemapping::None` skips.
fn screen_space_dither(frag_coord: vec2<f32>) -> vec3<f32> {
    var dither = vec3<f32>(dot(vec2<f32>(171.0, 231.0), frag_coord)).xxx;
    dither = fract(dither.rgb / vec3<f32>(103.0, 71.0, 97.0));
    return (dither - vec3<f32>(0.5)) / 255.0;
}

// The combine's exit: dither in gamma space, where the present-encode rounds, then the frame's
// one decode, which the sRGB present-encode reverses byte-exactly; none under `GAMMA_OUT`.
fn combine_out(outg: vec3<f32>, alpha: f32, frag_coord: vec2<f32>) -> vec4<f32> {
    let dithered = clamp(
        outg + screen_space_dither(frag_coord) * step(0.5, ffx.lane.w),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
#ifdef GAMMA_OUT
    // The UI camera's ground pass stores premultiplied bytes like `ui_quad.wgsl`; the lane decodes.
    return vec4<f32>(dithered * alpha, alpha);
#else
    return vec4<f32>(srgb_to_linear(dithered), alpha);
#endif
}

// MONKEY (perf 1115): FidelityFX Super Resolution 1.0 for a render scale below 1 (cvar `upscaler` 1).
// EASU (edge-adaptive 12-tap spatial upsampling) then RCAS (robust contrast-adaptive sharpening),
// after AMD's published FSR 1 algorithm (ffx_fsr1.h, GPUOpen-Effects/FidelityFX-FSR).
// Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved. MIT licence: see
// THIRD-PARTY.md. This is a WGSL re-implementation of the published algorithm, not AMD's code.
//
// Colour space: the world lane's float target holds GAMMA bytes (see world_backdrop.rs), the very
// values the old bilinear read averaged. EASU and RCAS run on those same gamma values, clamped to
// [0, 1] like the combine's own scene read: FSR 1 is specified for perceptual (gamma) input.
// `ffx.wave.z` arms it (0 = the old bilinear read, bit for bit), `ffx.wave.w` is RCAS's lobe
// multiplier 2^-sharpness. RCAS needs the EASU result at the four neighbouring OUTPUT pixels, so
// EASU runs five times per fragment instead of in a separate pass (one bind group, no new target).

fn fsr_load(p: vec2<i32>) -> vec3<f32> {
    let dims = vec2<i32>(textureDimensions(in_tex));
    let q = clamp(p, vec2<i32>(0), dims - vec2<i32>(1));
    return clamp(textureLoad(in_tex, q, 0).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fsr_luma(c: vec3<f32>) -> f32 {
    return c.b * 0.5 + (c.r * 0.5 + c.g);
}

fn easu_tap(acc: ptr<function, vec3<f32>>, wsum: ptr<function, f32>, off: vec2<f32>,
    dir: vec2<f32>, len: vec2<f32>, lob: f32, clp: f32, c: vec3<f32>) {
    var v = vec2<f32>(off.x * dir.x + off.y * dir.y, off.x * -dir.y + off.y * dir.x);
    v = v * len;
    var d2 = v.x * v.x + v.y * v.y;
    d2 = min(d2, clp);
    var wb = 0.4 * d2 - 1.0;
    var wa = lob * d2 - 1.0;
    wb = wb * wb;
    wa = wa * wa;
    wb = 1.5625 * wb - 0.5625;
    let w = wb * wa;
    *acc = *acc + c * w;
    *wsum = *wsum + w;
}

fn easu_set(dir: ptr<function, vec2<f32>>, len: ptr<function, f32>, w: f32,
    la: f32, lb: f32, lc: f32, ld: f32, le: f32) {
    let dc = ld - lc;
    let cb = lc - lb;
    var len_x = 1.0 / max(max(abs(dc), abs(cb)), 1e-9);
    let dir_x = ld - lb;
    (*dir).x = (*dir).x + dir_x * w;
    len_x = clamp(abs(dir_x) * len_x, 0.0, 1.0);
    *len = *len + len_x * len_x * w;
    let ec = le - lc;
    let ca = lc - la;
    var len_y = 1.0 / max(max(abs(ec), abs(ca)), 1e-9);
    let dir_y = le - la;
    (*dir).y = (*dir).y + dir_y * w;
    len_y = clamp(abs(dir_y) * len_y, 0.0, 1.0);
    *len = *len + len_y * len_y * w;
}

// EASU at input-texel position `pp_in` (= uv * size - 0.5, so integer = a texel centre).
fn easu(pp_in: vec2<f32>) -> vec3<f32> {
    let fp = floor(pp_in);
    let pp = pp_in - fp;
    let ip = vec2<i32>(fp);
    //    b c
    //  e f g h
    //  i j k l
    //    n o
    let b = fsr_load(ip + vec2<i32>(0, -1));
    let c = fsr_load(ip + vec2<i32>(1, -1));
    let e = fsr_load(ip + vec2<i32>(-1, 0));
    let f = fsr_load(ip);
    let g = fsr_load(ip + vec2<i32>(1, 0));
    let h = fsr_load(ip + vec2<i32>(2, 0));
    let i = fsr_load(ip + vec2<i32>(-1, 1));
    let j = fsr_load(ip + vec2<i32>(0, 1));
    let k = fsr_load(ip + vec2<i32>(1, 1));
    let l = fsr_load(ip + vec2<i32>(2, 1));
    let n = fsr_load(ip + vec2<i32>(0, 2));
    let o = fsr_load(ip + vec2<i32>(1, 2));
    let bl = fsr_luma(b);
    let cl = fsr_luma(c);
    let el = fsr_luma(e);
    let fl = fsr_luma(f);
    let gl = fsr_luma(g);
    let hl = fsr_luma(h);
    let il = fsr_luma(i);
    let jl = fsr_luma(j);
    let kl = fsr_luma(k);
    let ll = fsr_luma(l);
    let nl = fsr_luma(n);
    let ol = fsr_luma(o);
    var dir = vec2<f32>(0.0);
    var len = 0.0;
    easu_set(&dir, &len, (1.0 - pp.x) * (1.0 - pp.y), bl, el, fl, gl, jl);
    easu_set(&dir, &len, pp.x * (1.0 - pp.y), cl, fl, gl, hl, kl);
    easu_set(&dir, &len, (1.0 - pp.x) * pp.y, fl, il, jl, kl, nl);
    easu_set(&dir, &len, pp.x * pp.y, gl, jl, kl, ll, ol);
    var dir_r = dir.x * dir.x + dir.y * dir.y;
    let zro = dir_r < (1.0 / 32768.0);
    dir_r = inverseSqrt(max(dir_r, 1e-12));
    dir_r = select(dir_r, 1.0, zro);
    dir.x = select(dir.x, 1.0, zro);
    dir = dir * dir_r;
    len = len * 0.5;
    len = len * len;
    let stretch = (dir.x * dir.x + dir.y * dir.y) / max(abs(dir.x), abs(dir.y));
    let len2 = vec2<f32>(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
    let lob = 0.5 + ((0.25 - 0.04) - 0.5) * len;
    let clp = 1.0 / lob;
    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    easu_tap(&acc, &wsum, vec2<f32>(0.0, -1.0) - pp, dir, len2, lob, clp, b);
    easu_tap(&acc, &wsum, vec2<f32>(1.0, -1.0) - pp, dir, len2, lob, clp, c);
    easu_tap(&acc, &wsum, vec2<f32>(-1.0, 1.0) - pp, dir, len2, lob, clp, i);
    easu_tap(&acc, &wsum, vec2<f32>(0.0, 1.0) - pp, dir, len2, lob, clp, j);
    easu_tap(&acc, &wsum, vec2<f32>(0.0, 0.0) - pp, dir, len2, lob, clp, f);
    easu_tap(&acc, &wsum, vec2<f32>(-1.0, 0.0) - pp, dir, len2, lob, clp, e);
    easu_tap(&acc, &wsum, vec2<f32>(1.0, 1.0) - pp, dir, len2, lob, clp, k);
    easu_tap(&acc, &wsum, vec2<f32>(2.0, 1.0) - pp, dir, len2, lob, clp, l);
    easu_tap(&acc, &wsum, vec2<f32>(2.0, 0.0) - pp, dir, len2, lob, clp, h);
    easu_tap(&acc, &wsum, vec2<f32>(1.0, 0.0) - pp, dir, len2, lob, clp, g);
    easu_tap(&acc, &wsum, vec2<f32>(1.0, 2.0) - pp, dir, len2, lob, clp, o);
    easu_tap(&acc, &wsum, vec2<f32>(0.0, 2.0) - pp, dir, len2, lob, clp, n);
    let mn = min(min(f, g), min(j, k));
    let mx = max(max(f, g), max(j, k));
    return clamp(acc / wsum, mn, mx);
}

const RCAS_LIMIT: f32 = 0.1875; // 0.25 - 1/16

// `pp` is EASU's input-texel position of this output pixel, `step` the input-texel distance
// between two output pixels (|d pp / d x|, |d pp / d y|).
fn fsr_upscale(pp: vec2<f32>, step: vec2<f32>, atten: f32) -> vec3<f32> {
    let b = easu(pp + vec2<f32>(0.0, -step.y));
    let d = easu(pp + vec2<f32>(-step.x, 0.0));
    let e = easu(pp);
    let f = easu(pp + vec2<f32>(step.x, 0.0));
    let h = easu(pp + vec2<f32>(0.0, step.y));
    let bl = fsr_luma(b);
    let dl = fsr_luma(d);
    let el = fsr_luma(e);
    let fl = fsr_luma(f);
    let hl = fsr_luma(h);
    // Noise detection.
    var nz = 0.25 * (bl + dl + fl + hl) - el;
    let lmax = max(max(max(bl, dl), max(el, fl)), hl);
    let lmin = min(min(min(bl, dl), min(el, fl)), hl);
    nz = clamp(abs(nz) / max(lmax - lmin, 1e-6), 0.0, 1.0);
    nz = -0.5 * nz + 1.0;
    let mn4 = min(min(b, d), min(f, h));
    let mx4 = max(max(b, d), max(f, h));
    let hit_min = mn4 / (4.0 * max(mx4, vec3<f32>(1e-6)));
    let hit_max = (vec3<f32>(1.0) - mx4) / (4.0 * mn4 - vec3<f32>(4.0));
    let lobe3 = max(-hit_min, hit_max);
    var lobe = max(-RCAS_LIMIT, min(max(max(lobe3.r, lobe3.g), lobe3.b), 0.0)) * atten;
    lobe = lobe * nz;
    let rcp = 1.0 / (4.0 * lobe + 1.0);
    return clamp((lobe * (b + d + h + f) + e) * rcp, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Both combines, at the plain or the warped UV; `frag_coord` stays unwarped for the dither.
fn combine_body(uv: vec2<f32>, frag_coord: vec2<f32>) -> vec4<f32> {
    var scene = textureSample(in_tex, in_samp, uv);
    // MONKEY (perf 1115): FSR 1 replaces the bilinear colour (alpha stays the bilinear one). The
    // derivatives are taken before the branch, which is on a uniform anyway.
    let fsr_pp = uv * vec2<f32>(textureDimensions(in_tex)) - vec2<f32>(0.5);
    let fsr_step = vec2<f32>(abs(dpdx(fsr_pp.x)), abs(dpdy(fsr_pp.y)));
    if ffx.wave.z > 0.5 {
        scene = vec4<f32>(fsr_upscale(fsr_pp, fsr_step, ffx.wave.w), scene.a);
    }
    // Clamped like the downsample taps: the screen term must saturate before the glow add.
    let sg = clamp(scene.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let bg = max(textureSample(blur_tex, in_samp, uv).rgb, vec3<f32>(0.0));
    // Scene alpha passes through; only the transparent-clear create booth reads it.
    if ffx.lane.y > 0.0 {
        // FFXDeath replaces the glow while a ghost, unhazed (one pass slot, `[0xce8bb4]`). The
        // 0.144 blue weight is as shipped; the tint is packed at `0x6cb930`.
        let glowed = sg + ffx.lane.x * bg * bg;
        let luma = clamp(dot(glowed, vec3<f32>(0.299, 0.587, 0.144)), 0.0, 1.0);
        let p = clamp(4.0 * luma * (1.0 - luma), 0.0, 1.0);
        let ghost_tint = vec3<f32>(83.0, 147.0, 168.0) / 255.0; // 0x5393A8
        let outg = min(vec3<f32>(luma) + ghost_tint * p, vec3<f32>(1.0));
        return combine_out(outg, scene.a, frag_coord);
    }
    // The haze fades toward the blur before the glow add; z is the larger of the drunk fraction
    // and 84/255 while submerged.
    let hazed = mix(sg, min(bg, vec3<f32>(1.0)), ffx.lane.z);
    let outg = min(hazed + ffx.lane.x * bg * bg, vec3<f32>(1.0));
    return combine_out(outg, scene.a, frag_coord);
}

@fragment
fn fs_combine(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    return combine_body(in.uv, in.position.xy);
}

// FFXGlowWave, the warp the reference runs instead of FFXGlow while the eye is in any liquid
// (`0x6cc630`, `0x6cb310`): the same combine, both texcoords displaced by a 128×128 sine LUT. The
// reference's per-vertex wave texcoord (`0x7bca80`) is affine in the screen UV, so per fragment
// is exact: uv' = uv · R(10°) · S(W/128, 0.88·H/128) · T(p1, p2), fixed to screen pixels.
const WAVE_ROT_RAD: f32 = 0.174532925; // 10°, the reference's rotation row
const WAVE_LUT_EDGE: f32 = 128.0; // the LUT is 128×128 texels ([0xce89a0])
const WAVE_V_SCALE: f32 = 0.88; // [0xce89c0]: the v axis only; u's scale is 1.0
const WAVE_AMPLITUDE_PX: f32 = 3.0; // full-res pixels, both samples

// The warp's screen-UV offset in UV units; `screen` is the full-res scene size in pixels.
fn wave_offset(uv: vec2<f32>, screen: vec2<f32>) -> vec2<f32> {
    let c = cos(WAVE_ROT_RAD);
    let s = sin(WAVE_ROT_RAD);
    let scale = vec2<f32>(screen.x, WAVE_V_SCALE * screen.y) / WAVE_LUT_EDGE;
    let tex = vec2<f32>(c * uv.x - s * uv.y, s * uv.x + c * uv.y) * scale + ffx.wave.xy;
    // Sampled, not evaluated: the reference's sine is a filtered LUT. The sampler must repeat,
    // as the texcoord spans about 10 cycles; the unbias matches the shipped ps_2_0 shader.
    let d = (textureSample(wave_tex, wave_samp, tex).rg - vec2<f32>(0.5)) * 2.0;
    return d * WAVE_AMPLITUDE_PX / screen;
}

@fragment
fn fs_combine_wave(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let screen = vec2<f32>(textureDimensions(in_tex));
    return combine_body(in.uv + wave_offset(in.uv, screen), in.position.xy);
}
