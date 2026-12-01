#define_import_path benilla::wet_hook

// MONKEY (wet): rain on surfaces — the ONE place the wet look is computed (the `shadow_hook.wgsl`
// pattern). Receivers (terrain, static_gx, wow_model) call it with one-line hooks and pass the
// MonkeyFrame (its `wet_a` row: `rain_rate, wetness, ripple_time_s, snow`, written by
// `benilla-world/src/weather/wetness.rs`). A zero wetness (dry weather, or `rainSurfaces 0`) returns
// the inputs untouched, so the dry image is bit-identical.
//
// Sky exposure, phase 1: the receiver passes `exposure` = 0 for interior-class / unlit / emissive
// surfaces and 1 otherwise; the normal then takes undersides out (dry), walls half wet, tops fully
// wet and glossy. There is no rain-occlusion map yet, so an exterior surface under a porch or a
// bridge still reads wet.

#import benilla::monkey_frame::MonkeyFrame

// MONKEY (rainshelter): the four cells around a fragment in the camera-centred shelter grid.
// `hdr` = `[origin_x, origin_z, 1 / cell, active]`, `cfg` = `[base_y, cells per side, 0, 0]`;
// `live` is 0 when the map is off or the fragment lies outside it (open sky).
struct ShelterTaps {
    idx: vec4<u32>,
    frac: vec2<f32>,
    live: f32,
}

fn shelter_taps(world_pos: vec3<f32>, hdr: vec4<f32>, cfg: vec4<f32>) -> ShelterTaps {
    var t: ShelterTaps;
    t.idx = vec4<u32>(0u);
    t.frac = vec2<f32>(0.0);
    t.live = 0.0;
    if (hdr.w < 0.5) {
        return t;
    }
    let g = (world_pos.xz - hdr.xy) * hdr.z - 0.5;
    let gf = floor(g);
    if (gf.x < 0.0 || gf.y < 0.0 || gf.x + 1.0 > cfg.y - 1.0 || gf.y + 1.0 > cfg.y - 1.0) {
        return t;
    }
    let side = u32(cfg.y);
    let first = u32(gf.y) * side + u32(gf.x);
    t.idx = vec4<u32>(first, first + 1u, first + side, first + side + 1u);
    t.frac = g - gf;
    t.live = 1.0;
    return t;
}

// One cell: low half `(top − base_y) × 64 + 32768`, high half the soft cover as unorm16
// (`shelter::pack_cell`). Sheltered when a covered top lies a yard or more above the fragment; the
// roof's own surface (at `top`) stays open.
fn shelter_cell(word: u32, y_rel: f32) -> f32 {
    let top = (f32(word & 0xffffu) - 32768.0) / 64.0;
    let cover = f32(word >> 16u) / 65535.0;
    return cover * smoothstep(0.5, 1.5, top - y_rel);
}

// How sheltered the fragment is, 0 open .. 1 under cover, bilinear over the four cells.
fn shelter_amount(t: ShelterTaps, wa: u32, wb: u32, wc: u32, wd: u32, world_y: f32,
    cfg: vec4<f32>) -> f32 {
    if (t.live <= 0.0) {
        return 0.0;
    }
    let y_rel = world_y - cfg.x;
    let near = mix(shelter_cell(wa, y_rel), shelter_cell(wb, y_rel), t.frac.x);
    let far = mix(shelter_cell(wc, y_rel), shelter_cell(wd, y_rel), t.frac.x);
    return clamp(mix(near, far, t.frac.y), 0.0, 1.0);
}

struct WetSurface {
    albedo: vec3<f32>,
    // Gloss weight for `wet_sheen`: 0 dry, ~1 a soaked top face, up to 2 in a terrain puddle (the
    // part above 1 is standing water: a flat mirror of the sky).
    boost: f32,
}

// How wet a surface is from its facing: none below, half on walls, full on tops.
fn wet_amount(n: vec3<f32>, exposure: f32, wetness: f32) -> f32 {
    let facing = smoothstep(-0.2, 0.25, n.y);
    return clamp(wetness, 0.0, 1.0) * clamp(exposure, 0.0, 1.0) * facing
        * mix(0.5, 1.0, smoothstep(0.3, 0.8, n.y));
}

// Wet albedo: darker (water fills the micro-pores) and a touch more saturated; the gloss weight
// is kept for up-facing faces only.
fn wet_surface(albedo: vec3<f32>, n: vec3<f32>, world_pos: vec3<f32>, exposure: f32,
    mf: MonkeyFrame) -> WetSurface {
    let wet_row = mf.wet_a;
    var o: WetSurface;
    o.albedo = albedo;
    o.boost = 0.0;
    if (wet_row.y <= 0.0 || exposure <= 0.0) {
        return o;
    }
    let w = wet_amount(n, exposure, wet_row.y);
    let luma = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));
    let sat = max(mix(vec3<f32>(luma), albedo, 1.0 + 0.3 * w), vec3<f32>(0.0));
    o.albedo = sat * (1.0 - 0.36 * w);
    o.boost = w * smoothstep(0.35, 0.9, n.y);
    return o;
}

// MONKEY (motion verify 2): a character's wetness. `retained` (waded/swum/soaked, the
// monkey-surfacefx row) is NOT facing-weighted like rain on a surface: a body out of the water is
// wet all round, so its sides (legs, arms, flanks: n.y ~ 0) darken fully and keep a gloss. `rain`
// (exposed rain now) keeps the surface law (tops only). Same darken/saturate law as `wet_surface`.
const WET_BODY_UNDERSIDE: f32 = 0.85; // undersides a touch less (dripped off, shaded)
const WET_BODY_GLOSS: f32 = 0.7;      // gloss weight on every facing at full retained wetness
fn wet_body(albedo: vec3<f32>, n: vec3<f32>, rain: f32, retained: f32) -> WetSurface {
    var o: WetSurface;
    let w_rain = wet_amount(n, 1.0, rain);
    let w_body = clamp(retained, 0.0, 1.0) * mix(WET_BODY_UNDERSIDE, 1.0, smoothstep(-0.6, 0.4, n.y));
    let w = max(w_rain, w_body);
    let luma = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));
    let sat = max(mix(vec3<f32>(luma), albedo, 1.0 + 0.3 * w), vec3<f32>(0.0));
    o.albedo = sat * (1.0 - 0.36 * w);
    o.boost = max(w_rain * smoothstep(0.35, 0.9, n.y), w_body * WET_BODY_GLOSS);
    return o;
}

fn wet_hash(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let r = q + dot(q, q.yx + 33.33);
    return fract((r.x + r.y) * r.x);
}

fn wet_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(wet_hash(i), wet_hash(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(wet_hash(i + vec2<f32>(0.0, 1.0)), wet_hash(i + vec2<f32>(1.0, 1.0)), u.x), u.y);
}

// Terrain bonus: puddle patches on flat ground once it is well soaked — darker, and a stronger
// gloss weight so they read as standing water catching the sky. MONKEY (rainshelter): `exposure`
// as for `wet_surface`, so no puddle forms under cover.
fn wet_puddles(s: WetSurface, n: vec3<f32>, world_pos: vec3<f32>, exposure: f32,
    mf: MonkeyFrame) -> WetSurface {
    let wet_row = mf.wet_a;
    var o = s;
    if (wet_row.y <= 0.0 || exposure <= 0.0) {
        return o;
    }
    let xz = world_pos.xz;
    let field = 0.65 * wet_noise(xz * 0.17) + 0.35 * wet_noise(xz * 0.53 + 17.0);
    let level = smoothstep(0.94, 0.99, n.y);
    // Puddles grow with the wetness: the threshold falls as the ground soaks.
    let edge = mix(0.8, 0.6, smoothstep(0.4, 1.0, wet_row.y));
    let puddle = smoothstep(edge, edge + 0.06, field) * level * smoothstep(0.35, 0.8, wet_row.y)
        * clamp(exposure, 0.0, 1.0);
    o.albedo = o.albedo * (1.0 - 0.45 * puddle);
    o.boost = max(o.boost, 2.0 * puddle);
    return o;
}

// The wet sheen, added to the lit gamma colour: a tight sun highlight (shadowed) and a Fresnel
// reflection of the sky/fog colour. Zero when `boost` is zero.
fn wet_sheen(boost: f32, n: vec3<f32>, to_view: vec3<f32>, to_light: vec3<f32>,
    sun_rgb: vec3<f32>, sky_rgb: vec3<f32>, shadow: f32) -> vec3<f32> {
    if (boost <= 0.0) {
        return vec3<f32>(0.0);
    }
    // MONKEY (fix-wet): nudged so opposite light/view vectors never normalize a zero vector (NaN).
    let h = normalize(to_light + to_view + vec3<f32>(0.0, 1.0e-4, 0.0));
    let nl = max(dot(n, to_light), 0.0);
    let spec = pow(max(dot(n, h), 0.0), 80.0) * smoothstep(0.0, 0.15, nl);
    let fres = 0.03 + 0.97 * pow(1.0 - clamp(dot(n, to_view), 0.0, 1.0), 5.0);
    let gloss = min(boost, 1.0);
    let mirror = max(boost - 1.0, 0.0);
    return sun_rgb * ((0.9 * gloss + 1.2 * mirror) * spec * shadow)
        + sky_rgb * (gloss * min(0.25 * fres, 0.2) + mirror * (0.22 + 0.3 * fres));
}

// MONKEY (snow cover): fresh snow on UP-facing exterior surfaces. `cover` is the MonkeyFrame
// `wet_a.w` lane (`benilla-world/src/snow_cover.rs`: rises while it snows, melts after); zero
// returns 0 and the receivers skip the blend, so a snowless frame is bit-identical. `exposure` as
// for `wet_surface` (0 on interior / unlit / window batches). Walls never take it: the facing
// ramp starts at n.y = 0.55. A value noise breaks the edge and thins a light dusting into patches.
// MONKEY (snow cover 3): blue a touch over unity, so under a warm noon sun (Elwynn's light sums
// to ~(1, 1, 0.8)) the lit snow lands near neutral white instead of cream; the light-sum clamp
// keeps the lit result in range.
const SNOW_RGB: vec3<f32> = vec3<f32>(0.86, 0.92, 1.06);

fn snow_amount(n: vec3<f32>, world_pos: vec3<f32>, exposure: f32, cover: f32) -> f32 {
    if (cover <= 0.0 || exposure <= 0.0) {
        return 0.0;
    }
    let xz = world_pos.xz;
    let field = 0.6 * wet_noise(xz * 0.23) + 0.4 * wet_noise(xz * 1.1 + 41.0);
    // The noise nudges the slope threshold, so the snow line on a slope wanders.
    let facing = smoothstep(0.55, 0.9, n.y + 0.1 * (field - 0.5));
    // Thin cover is patchy: a patch shows once the cover outgrows its share of the field.
    let patchy = smoothstep(0.0, 0.25, cover * 1.6 - (1.0 - field) * 0.6);
    return clamp(1.15 * cover * facing * patchy * (0.8 + 0.4 * field) * clamp(exposure, 0.0, 1.0),
        0.0, 1.0);
}

// The snowed albedo: a flat, slightly blue white, blended in by `w`.
// MONKEY (snow cover 3): mostly flat. Scaling the white by the texture's luminance (0.78..1.04)
// turned snow on dark grass into a dull grey that the warm sun and grade then read as sand; now
// only a faint +-4% of the texture's relative detail survives, so the surface does not go dead.
fn snow_albedo(albedo: vec3<f32>, w: f32) -> vec3<f32> {
    if (w <= 0.0) {
        return albedo;
    }
    let luma = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));
    let detail = 0.96 + 0.08 * clamp(sqrt(max(luma, 0.0)) * 1.4, 0.0, 1.0);
    return mix(albedo, SNOW_RGB * detail, w);
}

// MONKEY (snow cover 4): the light on the snowed share of a surface. A warm sun (Elwynn noon is
// about (1, .95, .55)) multiplied the white snow into cream before any grade ran, so for the snow
// share most of the light's colour is replaced by its own luma: snow stays white, brightness and
// shading are kept. `w` = the snow weight `snow_albedo` blended in; 0 returns `light` untouched.
fn snow_light(light: vec3<f32>, w: f32) -> vec3<f32> {
    if (w <= 0.0) {
        return light;
    }
    // Shaded snow (light well below the sun's full sum) leans a little blue, as snow in shadow
    // takes the sky's colour; sunlit snow stays neutral.
    let l = dot(light, vec3<f32>(0.299, 0.587, 0.114));
    let shade = 1.0 - smoothstep(0.35, 0.85, l);
    let cool = mix(vec3<f32>(1.0), vec3<f32>(0.90, 0.97, 1.10), shade);
    return mix(light, vec3<f32>(l) * cool, 0.9 * clamp(w, 0.0, 1.0));
}

// MONKEY (snow cover 2): the snow noise field `snow_amount` reads, 0..1, for the receivers below.
fn snow_field(xz: vec2<f32>) -> f32 {
    return 0.6 * wet_noise(xz * 0.23) + 0.4 * wet_noise(xz * 1.1 + 41.0);
}

// MONKEY (snow cover 2): ground clutter under snow. Its normal is the ground's, so it whitens as a
// whole, unevenly by the snow field; `snow_clutter_scale` buries the tuft (its height above the
// base shrinks to 25% at cover 0.85) and `snow_clutter_thin` is the share of tufts (by their
// stable per-tuft hash) that disappear, 60% at full cover. All exactly identity at cover 0.
const SNOW_CLUTTER_BURY: f32 = 0.25;   // height kept at cover >= SNOW_CLUTTER_BURY_AT
const SNOW_CLUTTER_BURY_AT: f32 = 0.85;
const SNOW_CLUTTER_THIN: f32 = 0.6;    // share of tufts gone at full cover
const SNOW_CLUTTER_ERODE: f32 = 0.08;  // hash band over which a going tuft erodes away

fn snow_clutter_amount(world_pos: vec3<f32>, cover: f32) -> f32 {
    if (cover <= 0.0) {
        return 0.0;
    }
    let field = snow_field(world_pos.xz);
    return clamp(1.1 * cover * (0.7 + 0.6 * field), 0.0, 0.95);
}

fn snow_clutter_scale(cover: f32) -> f32 {
    return mix(1.0, SNOW_CLUTTER_BURY, smoothstep(0.0, SNOW_CLUTTER_BURY_AT, cover));
}

// 0 keeps the tuft, 1 removes it; in between its cutout erodes (the caller scales alpha by 1 − e).
fn snow_clutter_erode(tuft_phase: f32, cover: f32) -> f32 {
    if (cover <= 0.0) {
        return 0.0;
    }
    let gone = SNOW_CLUTTER_THIN * smoothstep(0.05, 1.0, cover);
    let h = fract(sin(tuft_phase * 91.7 + 3.1) * 43758.5453);
    return clamp((gone - h) / SNOW_CLUTTER_ERODE, 0.0, 1.0);
}

// MONKEY (snow cover 2): tree and bush leaf cards face every way, so facing alone leaves a crown
// green. Weight = cover × (0.55·up-facing + 0.45·height in the plant), patchy by the snow field,
// plus a light frost (`snow_frost`). `height` is the fragment's height above the placement origin
// in yards (no model bounds reach the shader); the crown of a tree reaches the full term, a bush
// top about a third.
fn snow_height_term(height: f32) -> f32 {
    return smoothstep(0.2, 3.0, height);
}

// The light frost, ~20% × cover, patchy; trunks and other non-leaf doodad faces take this alone
// where the facing law gives them nothing.
fn snow_frost(world_pos: vec3<f32>, cover: f32) -> f32 {
    if (cover <= 0.0) {
        return 0.0;
    }
    let field = snow_field(world_pos.xz + vec2<f32>(0.37, -0.61) * world_pos.y);
    return 0.2 * cover * (0.4 + 1.2 * field);
}

// MONKEY (snow bush): a green-dominant texel of an exterior doodad is a plant (bush, hedge, shrub,
// grass card) whatever its model name or blend; the receivers feed it the foliage law. Moss and
// ivy on props go white with it, which is right under snow.
fn snow_green_plant(rgb: vec3<f32>) -> bool {
    return rgb.g > 0.08 && rgb.g > rgb.r * 1.1 && rgb.g > rgb.b * 1.15;
}

// MONKEY (snow bush): a low plant (shrub, hedge, bush: top within ~2 yards of its origin) has no
// "crown" for the height term to reach, so it stayed green. Below 2 yards the term holds at 0.9,
// fading out by 3.5; a tree crown (term > 0.9 above ~3 yards) keeps its existing curve.
fn snow_low_plant_term(height: f32) -> f32 {
    return 0.9 * (1.0 - smoothstep(2.0, 3.5, height));
}

fn snow_foliage_amount(n: vec3<f32>, world_pos: vec3<f32>, height: f32, cover: f32) -> f32 {
    if (cover <= 0.0) {
        return 0.0;
    }
    // A 3D-ish field (y shears the xz lookup), so a crown's patches differ up its height.
    let field = snow_field((world_pos.xz + vec2<f32>(0.37, -0.61) * world_pos.y) * 1.6);
    // MONKEY (snow cover 3): stronger, so a crown reads snowed at a glance: leaf cards face
    // every way and their normals are often baked as a sphere round the trunk, so the up term
    // alone left the lower crown green.
    let up = smoothstep(-0.35, 0.6, n.y);
    let w = cover * (0.45 * up + 0.55 * max(snow_height_term(height), snow_low_plant_term(height)));
    return clamp(1.35 * w * (0.55 + 0.9 * field) + snow_frost(world_pos, cover), 0.0, 0.95);
}

// MONKEY (snow body): a per-unit snow load on the body's six sides (the rig slot of
// `benilla_world::instance_snow`; nothing feeds it in this build, so it stays zero). `n` is the MESH-LOCAL normal in Bevy axes (M2 +X forward -> -Z, +Y left ->
// -X, +Z up -> +Y); `row` packs front, back, left, right (x, bytes 0-3) and top, bottom (y, bytes
// 0-1) as 0..255. The six half-axis shares are raised to the 4th power and normalised, so a side
// takes its own snow and little of its neighbours' (a chest tilted 30 degrees up takes ~10% of the
// top load). Steep undersides (body-frame n.y below about -0.4) shed every side's snow but the
// bottom's (soles), so an arm's underside stays clean under a front load.
fn snow_body_load(n_in: vec3<f32>, row: vec2<u32>) -> f32 {
    let n = n_in * inverseSqrt(max(dot(n_in, n_in), 1e-8));
    let pos = max(n, vec3<f32>(0.0));
    let neg = max(-n, vec3<f32>(0.0));
    let p2 = pos * pos;
    let q2 = neg * neg;
    let p4 = p2 * p2;
    let q4 = q2 * q2;
    let front = f32(row.x & 0xffu);
    let back = f32((row.x >> 8u) & 0xffu);
    let left = f32((row.x >> 16u) & 0xffu);
    let right = f32(row.x >> 24u);
    let top = f32(row.y & 0xffu);
    let bottom = f32((row.y >> 8u) & 0xffu);
    // Bevy x: +right / -left; y: +top / -bottom; z: +back / -front.
    let under = smoothstep(-0.75, -0.35, n.y);
    let load = (p4.x * right + q4.x * left + p4.y * top + p4.z * back + q4.z * front) * under
        + q4.y * bottom;
    let sum = p4.x + q4.x + p4.y + q4.y + p4.z + q4.z;
    return clamp(load / (255.0 * max(sum, 1e-6)), 0.0, 1.0);
}

// MONKEY (snow body): the snow weight on a body from its blended load `load` (0..1) at the
// mesh-local position `p` (yards). Caked clumps, never a recolour: a coarse clump field (two
// skewed planar projections averaged, so no surface streaks along one axis) plus a fine grain;
// the load lowers the threshold the field must clear, from a few specks to about 85% coverage at
// a full load, and a clump is thicker in its middle than at its rim.
fn snow_body_amount(p: vec3<f32>, load: f32) -> f32 {
    if (load <= 0.0) {
        return 0.0;
    }
    let qa = vec2<f32>(p.x + 0.37 * p.y, p.z - 0.61 * p.y);
    let qb = vec2<f32>(p.y + 0.52 * p.z, p.x - 0.71 * p.z);
    let coarse = 0.5 * (snow_field(qa * 10.0) + snow_field(qb * 10.0 + 17.0));
    let fine = wet_noise(qa * 45.0 + 3.0) * 0.5 + wet_noise(qb * 45.0 - 7.0) * 0.5;
    // The averaged field is narrow (about 0.43..0.61 for the 15th..85th percentile); stretch it to
    // roughly 0..1 so the threshold reads as a coverage share: load 0.1 ~15%, 0.5 ~50%, 1.0 ~85%.
    let field = clamp(0.5 + (0.72 * coarse + 0.28 * fine - 0.52) * 3.3, 0.0, 1.0);
    let thr = 0.98 - 0.77 * pow(clamp(load, 0.0, 1.0), 0.7);
    let cov = smoothstep(thr - 0.08, thr + 0.08, field);
    let body = 0.7 + 0.3 * smoothstep(thr, thr + 0.3, field);
    return clamp(cov * body * min(1.0, load * 3.0), 0.0, 0.95);
}

// MONKEY (snow body): the snowed albedo on a body. Like `snow_albedo`, but 15% of the texel's
// luma detail shows through (folds and plates still read under the snow) and the snow share is
// brightened a step, as lit body snow otherwise lands grey on skin and dark armour.
const SNOW_BODY_BRIGHT: f32 = 1.18;
fn snow_body_albedo(albedo: vec3<f32>, w: f32) -> vec3<f32> {
    if (w <= 0.0) {
        return albedo;
    }
    let luma = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));
    let detail = mix(1.0, clamp(sqrt(max(luma, 0.0)) * 1.6, 0.35, 1.25), 0.15);
    return mix(albedo, SNOW_RGB * (SNOW_BODY_BRIGHT * detail), w);
}
