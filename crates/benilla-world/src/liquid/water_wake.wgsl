// MONKEY (water W4-C): the surface-wake ripple field (`liquid/wake.rs`).
//
// A damped 2D wave equation on a torus fixed to the world: world cell c lives in texel c mod N, and
// the window of N x N cells round the camera's cell (`wk.cx/cz`) is what is simulated. A texel
// whose world cell changed since the heights were written (the window moved: `wk.px/pz` is where
// it was) reads as still water, and so does a neighbour outside the window. Three rotating height
// buffers (prev, cur -> next); `wake_finalize` writes (h, dh/dx, dh/dz, laplacian) for the water
// shader, x = Bevy world X, y = Bevy world Z.

const N: i32 = {{WAKE_N}};
const DX: f32 = {{WAKE_DX}};
const PI: f32 = 3.14159265;

struct Step {
    cx: i32,
    cz: i32,
    px: i32,
    pz: i32,
    seg_start: u32,
    seg_count: u32,
    keep: f32,    // velocity kept per step
    relax: f32,   // height kept per step
    k: f32,       // (c dt / dx)^2
    _p0: f32,
    _p1: f32,
    _p2: f32,
};

@group(0) @binding(0) var<uniform> wk: Step;
// Two rows per segment: (ax, az, bx, bz), (radius, displacement yd, 0, 0).
@group(0) @binding(1) var<storage, read> segs: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> h_prev: array<f32>;
@group(0) @binding(3) var<storage, read> h_cur: array<f32>;
@group(0) @binding(4) var<storage, read_write> h_next: array<f32>;
@group(0) @binding(5) var field: texture_storage_2d<rgba16float, write>;

fn emod(a: i32) -> i32 {
    return ((a % N) + N) % N;
}

// The world cell texel i stands for in the window centred on cell c (`wake::wrap_cell`).
fn wrap_cell(i: i32, c: i32) -> i32 {
    let r = emod(i - c);
    return c + select(r, r - N, r >= N / 2);
}

// The buffer index of world cell `cell`, or -1 when it is outside the current window or was not in
// the window the heights were written for (it reads as still water).
fn index_of(cell: vec2<i32>) -> i32 {
    let t = vec2<i32>(emod(cell.x), emod(cell.y));
    if wrap_cell(t.x, wk.cx) != cell.x || wrap_cell(t.y, wk.cz) != cell.y {
        return -1;
    }
    if wrap_cell(t.x, wk.px) != cell.x || wrap_cell(t.y, wk.pz) != cell.y {
        return -1;
    }
    return t.y * N + t.x;
}

// A raised cosine of the distance to the segment a..b, radius r (`wake::segment_weight`).
fn segment_weight(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let ab = b - a;
    let l2 = dot(ab, ab);
    var t = 0.0;
    if l2 > 1e-12 {
        t = clamp(dot(p - a, ab) / l2, 0.0, 1.0);
    }
    let d = distance(p, a + ab * t);
    if d >= r {
        return 0.0;
    }
    return 0.5 + 0.5 * cos(PI * d / r);
}

fn cur_at(cell: vec2<i32>) -> f32 {
    let j = index_of(cell);
    if j < 0 {
        return 0.0;
    }
    return h_cur[j];
}

@compute @workgroup_size(8, 8, 1)
fn wake_step(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u32(N) || id.y >= u32(N) {
        return;
    }
    let t = vec2<i32>(id.xy);
    let cell = vec2<i32>(wrap_cell(t.x, wk.cx), wrap_cell(t.y, wk.cz));
    let i0 = index_of(cell);
    var hc = 0.0;
    var hp = 0.0;
    if i0 >= 0 {
        hc = h_cur[i0];
        hp = h_prev[i0];
    }
    let lap = cur_at(cell + vec2<i32>(1, 0)) + cur_at(cell - vec2<i32>(1, 0))
        + cur_at(cell + vec2<i32>(0, 1)) + cur_at(cell - vec2<i32>(0, 1)) - 4.0 * hc;
    var next = (hc + (hc - hp) * wk.keep + wk.k * lap) * wk.relax;
    // The units' pushes: down under the body, the wave equation carries the rest.
    let wp = (vec2<f32>(cell) + 0.5) * DX;
    for (var s = 0u; s < wk.seg_count; s += 1u) {
        let i = 2u * (wk.seg_start + s);
        let ab = segs[i];
        let ra = segs[i + 1u];
        let w = segment_weight(wp, ab.xy, ab.zw, ra.x);
        next -= ra.y * w;
    }
    // A runaway (a malformed segment) never poisons the field.
    if !(abs(next) < 4.0) {
        next = 0.0;
    }
    h_next[t.y * N + t.x] = next;
}

@compute @workgroup_size(8, 8, 1)
fn wake_finalize(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= u32(N) || id.y >= u32(N) {
        return;
    }
    let t = vec2<i32>(id.xy);
    let cell = vec2<i32>(wrap_cell(t.x, wk.cx), wrap_cell(t.y, wk.cz));
    let h = cur_at(cell);
    let hx0 = cur_at(cell - vec2<i32>(1, 0));
    let hx1 = cur_at(cell + vec2<i32>(1, 0));
    let hz0 = cur_at(cell - vec2<i32>(0, 1));
    let hz1 = cur_at(cell + vec2<i32>(0, 1));
    let g = vec2<f32>(hx1 - hx0, hz1 - hz0) / (2.0 * DX);
    let lap = (hx0 + hx1 + hz0 + hz1 - 4.0 * h) / (DX * DX);
    textureStore(field, t, vec4<f32>(h, g, lap));
}
