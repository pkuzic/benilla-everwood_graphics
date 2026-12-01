// MONKEY (storms): rain on the camera lens. Procedural drops on two cell grids (large sparse,
// small dense): each cell may hold one drop per cycle that beads, sits, then slides down,
// stretching and thinning, with a faint wet trail. Inside a drop the scene is sampled through a
// flipped-lens offset (refraction) and lightly shaded. No textures, no depth.

#import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput

struct Lens {
    // x strength (0..1, already pitch-weighted), y time (s), z aspect (w/h), w refraction gain
    params: vec4<f32>,
    // xy texel size; zw unused
    texel: vec4<f32>,
};

@group(0) @binding(0) var scene: texture_2d<f32>;
@group(0) @binding(1) var scene_sampler: sampler;
@group(0) @binding(2) var<uniform> lens: Lens;

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2(123.34, 456.21));
    let r = q + dot(q, q + 45.32);
    return fract(r.x * r.y);
}

// One grid layer. Returns xy = refraction offset (uv), z = coverage, w = shade.
fn layer(uv: vec2<f32>, cells: f32, seed: f32, density: f32, t: f32, aspect: f32) -> vec4<f32> {
    let grid = vec2(cells * aspect, cells);
    let g = uv * grid;
    let id = floor(g);
    let f = fract(g);
    var best = vec4(0.0);
    // The drop that covers this pixel may have started up to two cells above (it slides down).
    for (var dy = 0; dy < 3; dy = dy + 1) {
        let cid = id - vec2(0.0, f32(dy));
        let h0 = hash21(cid + seed);
        let period = 3.0 + 4.0 * hash21(cid + seed + 3.1);
        let cyc = t / period + h0;
        let n = floor(cyc);
        let ph = fract(cyc);
        // Re-rolled each cycle: does this cell get a drop this time.
        if (hash21(cid + vec2(n * 1.731, seed)) > density) {
            continue;
        }
        let hx = hash21(cid + vec2(n, seed + 7.0));
        let size = 0.16 + 0.14 * hash21(cid + vec2(n, seed + 11.0));
        // Bead (0..0.06), sit (..0.4), slide (..1): down up to ~2 cells, accelerating.
        let grow = smoothstep(0.0, 0.06, ph);
        let s = max(ph - 0.4, 0.0) / 0.6;
        let slide = s * s * (1.2 + 1.0 * hx);
        let wobble = sin(t * 7.0 + h0 * 40.0) * 0.02 * s;
        let c = vec2(0.3 + 0.4 * hx + wobble, 0.25 + 0.2 * h0 + slide);
        let fade = 1.0 - smoothstep(0.7, 1.0, ph);
        let r = size * grow * (1.0 - 0.35 * s);
        // Local position in this candidate cell's frame (dy cells below it).
        let lp = f + vec2(0.0, f32(dy));
        // Stretched along the slide.
        let dv = (lp - c) * vec2(1.0, 1.0 / (1.0 + 0.6 * s));
        let d = length(dv);
        if (r > 0.0 && d < r) {
            let nrm = dv / r;
            let edge = 1.0 - smoothstep(0.75, 1.0, d / r);
            let cover = edge * fade;
            if (cover > best.z) {
                // A drop is a tiny fisheye: it shows the scene flipped, from further out.
                let off = -nrm * (r / grid.y) * 3.0;
                let shade = 0.85 + 0.25 * clamp(-nrm.y * 0.6 - nrm.x * 0.3, -1.0, 1.0);
                best = vec4(off, cover, shade);
            }
        }
        // The wet trail left above a sliding drop: thin, faint, broken.
        if (s > 0.0) {
            let tx = abs(lp.x - c.x);
            let above = c.y - lp.y;
            let start = 0.25 + 0.2 * h0;
            if (tx < r * 0.3 && above > 0.0 && lp.y > start) {
                let broken = step(0.45, hash21(vec2(floor(lp.y * 18.0), cid.x + n)));
                let cover = 0.35 * fade * broken * (1.0 - tx / (r * 0.3));
                if (cover > best.z) {
                    best = vec4(vec2(0.0, -0.002), cover, 0.95);
                }
            }
        }
    }
    return best;
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let base = textureSample(scene, scene_sampler, in.uv);
    let strength = lens.params.x;
    let t = lens.params.y;
    let aspect = lens.params.z;
    // Big sparse drops and small dense ones; both thicken with the strength.
    let a = layer(in.uv, 5.0, 1.0, 0.08 + 0.3 * strength, t, aspect);
    let b = layer(in.uv, 11.0, 13.0, 0.06 + 0.32 * strength, t * 1.15, aspect);
    var d = a;
    if (b.z > a.z) {
        d = b;
    }
    if (d.z <= 0.001) {
        return base;
    }
    let uv = clamp(in.uv + d.xy * lens.params.w, vec2(0.0), vec2(1.0));
    // Two taps a texel apart soften what the drop shows, as an out-of-focus bead does.
    let tx = lens.texel.xy * 2.0;
    // Level 0 explicitly: these sit in non-uniform control flow.
    let refr = 0.5 * (textureSampleLevel(scene, scene_sampler, uv + tx, 0.0).rgb
        + textureSampleLevel(scene, scene_sampler, uv - tx, 0.0).rgb);
    let col = refr * d.w;
    return vec4(mix(base.rgb, col, clamp(d.z * min(strength * 1.6, 1.0), 0.0, 1.0)), base.a);
}
