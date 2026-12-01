// MONKEY (blizzard): soft snow streak layers scrolling along the snow's screen velocity, plus a
// frosted vignette, mixed toward a cold white by the blizzard strength. Procedural (value noise),
// no textures, no depth.

#import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput

struct Snow {
    // x strength, y time, z aspect, w speed (uv/s)
    params: vec4<f32>,
    // xy unit screen direction (uv, y down)
    dir: vec4<f32>,
    color: vec4<f32>,
    // MONKEY (storms): x = mode (0 snow, 1 sand)
    extra: vec4<f32>,
};

@group(0) @binding(0) var scene: texture_2d<f32>;
@group(0) @binding(1) var scene_sampler: sampler;
@group(0) @binding(2) var<uniform> snow: Snow;

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2(123.34, 456.21));
    let r = q + dot(q, q + 45.32);
    return fract(r.x * r.y);
}

fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2(1.0, 0.0));
    let c = hash21(i + vec2(0.0, 1.0));
    let d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// One streak layer in the wind frame: `across` is cut into narrow lanes, `along` scrolls; each
// lane carries a few soft dashes.
fn streaks(p: vec2<f32>, lanes: f32, dash: f32, speed: f32, seed: f32) -> f32 {
    let d = snow.dir.xy;
    let perp = vec2(-d.y, d.x);
    let along = dot(p, d) - snow.params.y * speed;
    let across = dot(p, perp);
    let lane = across * lanes + seed;
    let lane_id = floor(lane);
    let lane_f = fract(lane);
    // A thin soft line inside each lane, jittered per lane.
    let center = 0.3 + 0.4 * hash21(vec2(lane_id, seed));
    let line = 1.0 - smoothstep(0.0, 0.18, abs(lane_f - center));
    // Dashes along the lane, each lane at its own phase and rate.
    let rate = 0.7 + 0.6 * hash21(vec2(lane_id, seed + 7.0));
    let n = vnoise(vec2(along * dash * rate + hash21(vec2(lane_id, 3.0)) * 50.0, lane_id));
    let dashes = smoothstep(0.62, 0.92, n);
    return line * dashes;
}

// MONKEY (storms): the sandstorm's dust layer: large veils stretched along the wind, scrolling
// fast, a fine grain that flickers every frame step, and a brown edge vignette.
fn dust(base: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let strength = snow.params.x;
    let t = snow.params.y;
    let aspect = snow.params.z;
    let speed = snow.params.w;
    let d = snow.dir.xy;
    let perp = vec2(-d.y, d.x);
    let p = (uv - 0.5) * vec2(aspect, 1.0);
    // The wind frame, stretched 3:1 along the wind so the veils read as blown sheets.
    let q = vec2(dot(p, d) / 3.0, dot(p, perp));
    let scroll = vec2(t * speed * 1.4, 0.0);
    let v1 = vnoise(q * 2.2 - scroll * 0.8 + vec2(0.0, t * 0.05));
    let v2 = vnoise(q * 5.0 - scroll * 1.6 + vec2(17.0, -t * 0.08));
    let v3 = vnoise(q * 11.0 - scroll * 2.6 + vec2(41.0, 3.0));
    let veil = smoothstep(0.25, 0.95, v1 * 0.55 + v2 * 0.3 + v3 * 0.15);
    // Grain: per-pixel hash re-rolled ~24 times a second, blown along the wind.
    let step_t = floor(t * 24.0);
    let gp = floor(uv * vec2(aspect, 1.0) * 540.0 - d * step_t * 3.0);
    let grain = hash21(gp + vec2(step_t * 1.37, step_t * 0.71));
    let speck = smoothstep(0.82, 1.0, grain);
    // The edge vignette: browner and darker toward the corners.
    let r = length(p) / length(vec2(aspect * 0.5, 0.5));
    let rim = smoothstep(0.45, 1.1, r);
    let k = clamp(0.12 + veil * 0.55 + speck * 0.25, 0.0, 1.0) * strength * 0.75;
    var c = mix(base, snow.color.rgb, k);
    c = c * (1.0 - rim * 0.45 * strength) + snow.color.rgb * rim * 0.18 * strength;
    return c;
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let base = textureSample(scene, scene_sampler, in.uv);
    if (snow.extra.x > 0.5) {
        return vec4(dust(base.rgb, in.uv), base.a);
    }
    let strength = snow.params.x;
    let aspect = snow.params.z;
    let speed = snow.params.w;
    // Aspect-correct so the streaks keep their angle on a wide screen.
    let p = (in.uv - 0.5) * vec2(aspect, 1.0);

    // Three depths: far fine and slow, near broad and fast.
    let s = streaks(p, 140.0, 9.0, speed * 1.0, 1.0) * 0.35
        + streaks(p, 70.0, 5.0, speed * 1.8, 11.0) * 0.45
        + streaks(p, 32.0, 2.6, speed * 3.0, 23.0) * 0.55;
    // A drifting veil under the streaks: the spindrift's large-scale density.
    let d = snow.dir.xy;
    let veil = vnoise(p * 3.0 - d * snow.params.y * speed * 0.6) * 0.5
        + vnoise(p * 7.0 - d * snow.params.y * speed * 1.1) * 0.5;

    // The frost vignette: from ~55% of the half-diagonal out, crystalline by fine noise.
    let r = length(p) / length(vec2(aspect * 0.5, 0.5));
    let rim = smoothstep(0.55, 1.05, r);
    let crystals = 0.55 + 0.45 * vnoise(in.uv * vec2(aspect, 1.0) * 90.0);
    let frost = rim * crystals;

    let k = clamp(s * 0.32 + veil * 0.22 + frost * 0.38, 0.0, 1.0) * strength; // owner: heavy, low visibility
    return vec4(mix(base.rgb, snow.color.rgb, k), base.a);
}
