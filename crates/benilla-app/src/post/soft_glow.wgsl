// GFX (forever): the wide soft glow (cvar `softGlow`). A soft-thresholded bright pass at quarter
// size, four 13-tap downsamples to 1/64, tent upsamples summed back up, one additive composite.
// The bloom (`bloom.wgsl`) only sees HDR excess past 1.0 and stays a few pixels wide; this one
// takes everything near white (sun, the sky round it, sunlit sails, lanterns) into a halo that
// spans a good part of the screen, the WoW Forever look.

#import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput

@group(0) @binding(0) var source_tex: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;
@group(0) @binding(2) var auxiliary_tex: texture_2d<f32>;

struct GlowParams {
    // x = tier, y = composite gain, z = threshold, w = knee
    p: vec4<f32>,
};
@group(0) @binding(3) var<uniform> glow: GlowParams;

fn tap(tex: texture_2d<f32>, uv: vec2<f32>, offset: vec2<f32>) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(tex));
    return textureSampleLevel(tex, linear_sampler, uv + offset / size, 0.0).rgb;
}

// Jimenez's 13-tap downsample (COD AW), offsets in SOURCE texels.
fn down13(tex: texture_2d<f32>, uv: vec2<f32>) -> vec3<f32> {
    let a = tap(tex, uv, vec2(-2.0, -2.0));
    let b = tap(tex, uv, vec2(0.0, -2.0));
    let c = tap(tex, uv, vec2(2.0, -2.0));
    let d = tap(tex, uv, vec2(-2.0, 0.0));
    let e = tap(tex, uv, vec2(0.0, 0.0));
    let f = tap(tex, uv, vec2(2.0, 0.0));
    let g = tap(tex, uv, vec2(-2.0, 2.0));
    let h = tap(tex, uv, vec2(0.0, 2.0));
    let i = tap(tex, uv, vec2(2.0, 2.0));
    let j = tap(tex, uv, vec2(-1.0, -1.0));
    let k = tap(tex, uv, vec2(1.0, -1.0));
    let l = tap(tex, uv, vec2(-1.0, 1.0));
    let m = tap(tex, uv, vec2(1.0, 1.0));
    return e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
}

@fragment
fn fs_extract(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    // The scene is 4x this target: the 13-tap at 2-texel spread covers the 4x4 footprint.
    let c = min(down13(source_tex, in.uv), vec3(8.0));
    let lum = max(c.r, max(c.g, c.b));
    let t = glow.p.z;
    let knee = glow.p.w;
    // Quadratic soft knee (Karis): no hard edge where the halo starts.
    let soft = clamp(lum - t + knee, 0.0, 2.0 * knee);
    let w = max(soft * soft / (4.0 * knee + 1e-4), lum - t) / max(lum, 1e-4);
    return vec4(c * max(w, 0.0), 1.0);
}

@fragment
fn fs_down(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    return vec4(down13(source_tex, in.uv), 1.0);
}

// The lower level (source) tent-upsampled, plus this level's own downsample (auxiliary).
@fragment
fn fs_up(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    var s = tap(source_tex, in.uv, vec2(0.0)) * 4.0;
    s += (tap(source_tex, in.uv, vec2(-1.0, 0.0)) + tap(source_tex, in.uv, vec2(1.0, 0.0))
        + tap(source_tex, in.uv, vec2(0.0, -1.0)) + tap(source_tex, in.uv, vec2(0.0, 1.0))) * 2.0;
    s += tap(source_tex, in.uv, vec2(-1.0, -1.0)) + tap(source_tex, in.uv, vec2(1.0, -1.0))
        + tap(source_tex, in.uv, vec2(-1.0, 1.0)) + tap(source_tex, in.uv, vec2(1.0, 1.0));
    let own = textureSampleLevel(auxiliary_tex, linear_sampler, in.uv, 0.0).rgb;
    return vec4(own + s / 16.0, 1.0);
}

@fragment
fn fs_combine(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let scene = textureSample(source_tex, linear_sampler, in.uv);
    // Five levels were summed: their mean is the halo.
    let halo = textureSample(auxiliary_tex, linear_sampler, in.uv).rgb * 0.2;
    return vec4(scene.rgb + halo * glow.p.y, scene.a);
}
