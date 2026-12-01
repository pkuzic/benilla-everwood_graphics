// MONKEY (water W2): the FFT wave layers on the GPU (`liquid/fft_gpu.rs`), the compute twin of
// the CPU path in `liquid/fft.rs` at any N (Forever: 128..1024 by quality). Per frame, for all
// seven layers at once: the Phillips spectrum advanced to the water clock (`spectrum`), the packed
// complex fields inverted row by row and column by column in workgroup memory (`fft_rows`,
// `fft_cols`, radix-2, no 1/N, like `ifft_1d`), then the derived maps and the Jacobian foam
// (`finalize`), and the mips (`downsample`). The spectrum is drawn from a stateless hash, not the
// CPU's SplitMix64 stream, so it is the same field every frame without an initial-state buffer.
// Rust constants are spliced in at load (double-brace NAME tokens).
//
// MONKEY (water W4-A): the transforms and the derived maps are WoW Forever's, line for line:
// `spectrum` packs its 7568058 fields - the choppy displacement (Dx + i Dz, from i k/|k| h) and
// the height with its smoothed twin (h + i h_s, h_s = h exp(-k^2/8)) - and `finalize` is its
// 7568063: central differences over one texel each side at 0.5 N / L, the slope of h, the slope of
// h_s squared, the Jacobian (1 + dDx/dx)(1 + dDz/dz) - dDx/dz dDz/dx and the two foam sets. Three
// sets of array layers come out (`WATER_FFT_SETS`): slope (sx, sz, 0, |grad h_s|^2), foam
// (f1, f2, f1, f1), displacement (Dx, Dz, h, h_s). Forever stores 0 in the slope map's third
// channel; `downsample` fills it with the slope VARIANCE of each coarser texel's footprint (what
// the prepass then reads as `t5.z` at the pixel's mip), the other channels are box-filtered.

const N: u32 = #{FFT_N};
const HALF: u32 = #{FFT_HALF};
const LOG2N: u32 = #{FFT_LOG2};
const LAYERS: u32 = 7u;
// MONKEY (water W4-A): the packed complex fields per layer, and where each set of maps starts.
const FIELDS: u32 = 2u;
const SET_FOAM: u32 = 7u;
const SET_DISP: u32 = 14u;
// Half the CPU path's grid: the band the fold fields keep (`spectrum`).
const FOLD_BAND: f32 = 32.0;
const TAU: f32 = 6.2831853;
const GRAVITY: f32 = {{GRAVITY}};
const WIND_DIR: f32 = {{WIND_DIR}};
const COUNTER_WIND: f32 = {{COUNTER_WIND}};
const SMALL_WAVE_L2: f32 = {{SMALL_WAVE_L2}};
const SPECTRUM_SCALE: f32 = {{SPECTRUM_SCALE}};

struct Step {
    t: f32,
    dt: f32,
    _pad0: f32,
    _pad1: f32,
};

// Per layer three rows: [size, amplitude, wind, align_exp], [chop, bias0, inj0, decay0],
// [bias1, inj1, decay1, 0]. (Forever's 7568063 cbuffer: rows 3l / 3l+1 = (bias, injection,
// decay) per foam set, row 3l+2.w = the tile size.)
struct Tiles {
    rows: array<vec4<f32>, 21>,
};

@group(0) @binding(0) var<uniform> fft_step: Step;
@group(0) @binding(1) var<uniform> tiles: Tiles;
// ((layer * FIELDS + field) * N + z) * N + x; fields 0 = Dx + i Dz, 1 = h + i h_s.
@group(0) @binding(2) var<storage, read_write> spec: array<vec2<f32>>;
// (layer * N + z) * N + x: the two foam sets.
@group(0) @binding(3) var<storage, read_write> foam: array<vec2<f32>>;
@group(0) @binding(4) var level0: texture_storage_2d_array<rgba16float, write>;

fn spec_index(layer: u32, field: u32, z: u32, x: u32) -> u32 {
    return ((layer * FIELDS + field) * N + z) * N + x;
}

fn signed_bin(i: u32) -> f32 {
    return select(f32(i) - f32(N), f32(i), i < N / 2u);
}

fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn uniform01(h: u32) -> f32 {
    return (f32(h >> 8u) + 0.5) / 16777216.0;
}

// MONKEY (wind 2): `heading` is the spectrum's wind bearing (the tile rows carry it), no longer
// the compile-time `WIND_DIR`.
fn phillips(kx: f32, kz: f32, size: f32, amplitude: f32, wind: f32, align_exp: f32, heading: f32) -> f32 {
    let k2 = kx * kx + kz * kz;
    if k2 < 1e-12 {
        return 0.0;
    }
    let k = sqrt(k2);
    let lw = wind * wind / GRAVITY;
    let align = (kx * cos(heading) + kz * sin(heading)) / k;
    var p = amplitude * exp(-1.0 / ((k * lw) * (k * lw))) / (k2 * k2)
        * pow(abs(align), align_exp) * exp(-k2 * SMALL_WAVE_L2);
    if align < 0.0 {
        p *= COUNTER_WIND;
    }
    return p;
}

// h0 at bin (x, z) of `layer`: a seeded complex normal times the spectrum's amplitude.
fn h0_at(layer: u32, x: u32, z: u32) -> vec2<f32> {
    if x == N / 2u || z == N / 2u {
        return vec2<f32>(0.0);
    }
    let t0 = tiles.rows[layer * 3u];
    let dk = TAU / t0.x;
    let kx = signed_bin(x) * dk;
    let kz = signed_bin(z) * dk;
    let p = phillips(kx, kz, t0.x, t0.y, t0.z, t0.w, tiles.rows[layer * 3u + 2u].w);
    let h = pcg(pcg(pcg(x + 0x5EEDu) ^ (z * 0x9E3779B9u)) ^ (layer * 0x85EBCA6Bu + 977u));
    let r = sqrt(-2.0 * log(uniform01(h)));
    let a = TAU * uniform01(pcg(h ^ 0x68E31DA4u));
    return vec2<f32>(r * cos(a), r * sin(a)) * (0.70710678 * sqrt(p) * dk * SPECTRUM_SCALE);
}

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

@compute @workgroup_size(8, 8, 1)
fn spectrum(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let z = id.y;
    let layer = id.z;
    if x >= N || z >= N || layer >= LAYERS {
        return;
    }
    let dk = TAU / tiles.rows[layer * 3u].x;
    let kx = signed_bin(x) * dk;
    let kz = signed_bin(z) * dk;
    let k = sqrt(kx * kx + kz * kz);
    let kk = select(k, 1.0, k <= 0.0);
    let h0 = h0_at(layer, x, z);
    let m = h0_at(layer, (N - x) % N, (N - z) % N);
    let h0_neg = vec2<f32>(m.x, -m.y);
    let w = sqrt(GRAVITY * k) * fft_step.t;
    let e = vec2<f32>(cos(w), sin(w));
    // 7568058: h(k, t) = h0 e^{iwt} + conj(h0(-k)) e^{-iwt}.
    let h = cmul(h0, e) + cmul(h0_neg, vec2<f32>(e.x, -e.y));
    // The choppy displacement keeps the CPU path's 64-bin band: the fold gains (`CHOP_*`) and the
    // foam sets were calibrated at N 64, and the short waves a larger N adds fold everywhere (a
    // white sea at 256/512). The height - so the slope, the normal and the glints - takes the full
    // N. The displacement is stored times the layer's chop, so 7568063's Jacobian (which has no
    // gain) and the vertex displacement (gain `disp_gain`) both see the calibrated fold.
    let fold = select(0.0, 1.0, abs(signed_bin(x)) < FOLD_BAND && abs(signed_bin(z)) < FOLD_BAND);
    let chop = tiles.rows[layer * 3u + 1u].x;
    let hf = h * (fold * chop / kk);
    // D = i k/|k| h (in this IFFT's e^{+ikx} sign, so a crest pulls its neighbours in and the fold
    // lands on the crest), packed Dx + i Dz = i kx hf + i (i kz hf).
    let disp = vec2<f32>(-kx * hf.y, kx * hf.x) - kz * hf;
    // h + i h_s, h_s = h exp(-k^2 / 8) (7568058: Exp(-0.180337 k^2), base 2).
    let hs = h * exp(-0.125 * k * k);
    let heights = h + vec2<f32>(-hs.y, hs.x);
    spec[spec_index(layer, 0u, z, x)] = disp;
    spec[spec_index(layer, 1u, z, x)] = heights;
}

var<workgroup> line: array<vec2<f32>, #{FFT_FN}>;

// One radix-2 inverse transform of the packed fields along a line of N, `HALF` threads, one
// butterfly each per stage; `base(field, i)` addresses element i of the line.
fn line_ifft(t: u32, layer: u32, fixed: u32, along_x: bool) {
    for (var f = 0u; f < FIELDS; f += 1u) {
        for (var j = t; j < N; j += HALF) {
            let rev = reverseBits(j) >> (32u - LOG2N);
            var src = 0u;
            if along_x {
                src = spec_index(layer, f, fixed, j);
            } else {
                src = spec_index(layer, f, j, fixed);
            }
            line[f * N + rev] = spec[src];
        }
    }
    workgroupBarrier();
    for (var s = 0u; s < LOG2N; s += 1u) {
        let half_len = 1u << s;
        let len = half_len << 1u;
        let k = t % half_len;
        let start = (t / half_len) * len;
        let ang = TAU * f32(k) / f32(len);
        let w = vec2<f32>(cos(ang), sin(ang));
        for (var f = 0u; f < FIELDS; f += 1u) {
            let ia = f * N + start + k;
            let ib = ia + half_len;
            let a = line[ia];
            let b = cmul(line[ib], w);
            line[ia] = a + b;
            line[ib] = a - b;
        }
        workgroupBarrier();
    }
    for (var f = 0u; f < FIELDS; f += 1u) {
        for (var j = t; j < N; j += HALF) {
            var dst = 0u;
            if along_x {
                dst = spec_index(layer, f, fixed, j);
            } else {
                dst = spec_index(layer, f, j, fixed);
            }
            spec[dst] = line[f * N + j];
        }
    }
}

@compute @workgroup_size(#{FFT_HALF}, 1, 1)
fn fft_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    line_ifft(lid.x, wg.z, wg.x, true);
}

@compute @workgroup_size(#{FFT_HALF}, 1, 1)
fn fft_cols(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    line_ifft(lid.x, wg.z, wg.x, false);
}

@compute @workgroup_size(8, 8, 1)
fn finalize(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let z = id.y;
    let layer = id.z;
    if x >= N || z >= N || layer >= LAYERS {
        return;
    }
    // 7568063, line for line: the four neighbours (wrapping, `& (N - 1)`), each field's central
    // difference at 0.5 N / L per yard (%53).
    let r1 = tiles.rows[layer * 3u + 1u];
    let r2 = tiles.rows[layer * 3u + 2u];
    let m = N - 1u;
    let xp = (x + 1u) & m;
    let xm = (x + N - 1u) & m;
    let zp = (z + 1u) & m;
    let zm = (z + N - 1u) & m;
    let k = 0.5 * f32(N) / tiles.rows[layer * 3u].x;
    // (Dx, Dz) and (h, h_s) at the centre and its neighbours.
    let c_d = spec[spec_index(layer, 0u, z, x)];
    let c_h = spec[spec_index(layer, 1u, z, x)];
    let dxp = spec[spec_index(layer, 0u, z, xp)];
    let dxm = spec[spec_index(layer, 0u, z, xm)];
    let dzp = spec[spec_index(layer, 0u, zp, x)];
    let dzm = spec[spec_index(layer, 0u, zm, x)];
    let hxp = spec[spec_index(layer, 1u, z, xp)];
    let hxm = spec[spec_index(layer, 1u, z, xm)];
    let hzp = spec[spec_index(layer, 1u, zp, x)];
    let hzm = spec[spec_index(layer, 1u, zm, x)];
    // %58 dDx/dx, %59 dh/dx, %60 dh_s/dx; %65 dDz/dz, %66 dh/dz, %67 dh_s/dz.
    let dDx_dx = (dxp.x - dxm.x) * k;
    let dh_dx = (hxp.x - hxm.x) * k;
    let dhs_dx = (hxp.y - hxm.y) * k;
    let dDz_dz = (dzp.y - dzm.y) * k;
    let dh_dz = (hzp.x - hzm.x) * k;
    let dhs_dz = (hzp.y - hzm.y) * k;
    // %68 = |grad h_s|^2; %75 = J = (1 + dDx/dx)(1 + dDz/dz) - k^2 (Dz across x)(Dx across z).
    let grad_hs2 = dhs_dx * dhs_dx + dhs_dz * dhs_dz;
    let jac = (dDx_dx + 1.0) * (dDz_dz + 1.0) - k * k * (dxp.y - dxm.y) * (dzp.x - dzm.x);
    let fi = (layer * N + z) * N + x;
    var f = foam[fi];
    // %93 / %110: F = sat(F + inj (1 - F) max(bias + 1 - J, 0) dt - decay F dt), per set.
    let dt = fft_step.dt;
    let f1 = saturate(f.x);
    let f2 = saturate(f.y);
    f.x = saturate(r1.z * (1.0 - f1) * max(r1.y + 1.0 - jac, 0.0) * dt + f1 - r1.w * f1 * dt);
    f.y = saturate(r2.y * (1.0 - f2) * max(r2.x + 1.0 - jac, 0.0) * dt + f2 - r2.z * f2 * dt);
    foam[fi] = f;
    let at = vec2<i32>(i32(x), i32(z));
    // u3 (prepass t5) = (dh/dx, dh/dz, 0, |grad h_s|^2); u2 (prepass t6) = (f1, f2, f1, f1); and
    // the displacement map the vertex stage reads (7568063's own input).
    textureStore(level0, at, i32(layer), vec4<f32>(dh_dx, dh_dz, 0.0, grad_hs2));
    textureStore(level0, at, i32(SET_FOAM + layer), vec4<f32>(f.x, f.y, f.x, f.x));
    textureStore(level0, at, i32(SET_DISP + layer), vec4<f32>(c_d.x, c_d.y, c_h.x, c_h.y));
}

@group(0) @binding(5) var mip_src: texture_2d_array<f32>;
@group(0) @binding(6) var mip_dst: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn downsample(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(mip_dst);
    if id.x >= size.x || id.y >= size.y || id.z >= LAYERS * 3u {
        return;
    }
    let p = vec2<i32>(id.xy) * 2;
    let layer = i32(id.z);
    let a = textureLoad(mip_src, p, layer, 0);
    let b = textureLoad(mip_src, p + vec2<i32>(1, 0), layer, 0);
    let c = textureLoad(mip_src, p + vec2<i32>(0, 1), layer, 0);
    let d = textureLoad(mip_src, p + vec2<i32>(1, 1), layer, 0);
    var mean = 0.25 * (a + b + c + d);
    // MONKEY (water W4-A): the slope set's third channel is the footprint's slope variance: the
    // children's own variance plus the spread of their mean slopes about the parent's.
    if id.z < LAYERS {
        let second = 0.25 * (dot(a.xy, a.xy) + dot(b.xy, b.xy) + dot(c.xy, c.xy) + dot(d.xy, d.xy));
        mean.z = mean.z + max(second - dot(mean.xy, mean.xy), 0.0);
    }
    textureStore(mip_dst, vec2<i32>(id.xy), layer, mean);
}
