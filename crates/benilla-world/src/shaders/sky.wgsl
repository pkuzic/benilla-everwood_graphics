// The sky-dome gradient (`SkyExt`): the five Light.dbc SkyColor stops at the reference's ring
// elevations, then the fog colour at and below the horizon (`0x6d0d10`, `0x6d0f50`), interpolated
// per fragment by elevation. Depth is the far pin in `sky_vertex.wgsl`; this writes colour only.
#import bevy_pbr::{
    forward_io::VertexOutput,
    mesh_view_bindings::view,
}
// MONKEY (sky): the Enhanced/High library (smooth gradient, sun glow, night sky), compiled only
// into the `SKY_FX` pipeline so Classic keeps the reference's exact code.
#ifdef SKY_FX
#import benilla_world::sky_fx
#endif
// MONKEY (fog): the Modern fog colour at the horizon.
#import benilla::fog_hook

struct SkyColors {
    sky0: vec4<f32>, // zenith (90°)
    sky1: vec4<f32>, // 16.8°
    sky2: vec4<f32>, // 9.8°
    sky3: vec4<f32>, // 3.7°
    sky4: vec4<f32>, // 1.8°
    fog: vec4<f32>,  // horizon (0°) and below: LightIntBand row 7
    warp: vec4<f32>, // x = dawn/dusk warp strength S (0 = off), y = sun azimuth (rad), zw reserved
    // MONKEY (sky): x = skyQuality (0 Classic), y = reserved, z = night-sky alpha, w = glow
    // strength.
    fx: vec4<f32>,
    // MONKEY (sky): xyz = camera to the visible sun, w unused.
    sun: vec4<f32>,
    // MONKEY (sky): rgb = glow colour (gamma), w unused.
    glow: vec4<f32>,
    // MONKEY (fog): MonkeyFrame rows B-D (all zero = Classic).
    mf_fog_b: vec4<f32>,
    mf_fog_c: vec4<f32>,
    mf_fog_d: vec4<f32>,
    // MONKEY (ambient): x = aurora strength (0 = none), y = the night's seed (0..1), zw reserved.
    aurora: vec4<f32>,
    // MONKEY (weather 4): xyz = direction to the lightning glow, w = strength (0 = none).
    flash: vec4<f32>,
    // MONKEY (rainbow): xyz = direction to the antisolar point, w = strength (0 = none).
    bow: vec4<f32>,
};
@group(#{MATERIAL_BIND_GROUP}) @binding(100) var<uniform> sky: SkyColors;
// MONKEY (polish): x = the sky clock (s, wrapped at a day), written per frame outside the material.
@group(#{MATERIAL_BIND_GROUP}) @binding(101) var<storage, read> sky_clock: vec4<f32>;

// Glow `g` for a sun-relative azimuth phase, sampled linearly like `0x6d0f50` from the reference's
// six-keyframe wrap-around table at `0xce9af8` (written by `0x6ce210`); 0.125 is the sun bearing.
fn azimuth_glow(phase: f32) -> f32 {
    let p = fract(phase);
    if (p < 0.125) { return mix(0.0, 1.0, (p + 0.125) / 0.25); } // wrap 0.875(g0)→1.125(g1)
    else if (p < 0.375) { return mix(1.0, 0.0, (p - 0.125) / 0.25); }
    else if (p < 0.5) { return mix(0.0, -0.5, (p - 0.375) / 0.125); }
    else if (p < 0.625) { return mix(-0.5, -0.7, (p - 0.5) / 0.125); }
    else if (p < 0.75) { return mix(-0.7, -0.5, (p - 0.625) / 0.125); }
    else if (p < 0.875) { return mix(-0.5, 0.0, (p - 0.75) / 0.125); }
    else { return mix(0.0, 1.0, (p - 0.875) / 0.25); } // wrap 0.875(g0)→1.125(g1)
}

// One mid-ring's warped colour for glow `g` (`0x6d0f50`): `S^2` is the prepass S nested in the
// per-segment S, and 0.7 is the constant at `0x7ffd7c`.
fn warp_one(base: vec3<f32>, g: f32, s: f32) -> vec3<f32> {
    let s2 = s * s;
    if (g >= 0.0) {
        return mix(base, sky.sky1.rgb, (1.0 - g) * s2);
    }
    return mix(mix(base, sky.sky1.rgb, s), sky.sky0.rgb, 0.7 * (-g) * s2);
}

// MONKEY (ambient): the aurora curtains. Two ribbons folding across the sky, sampled on stacked
// horizontal planes so each hangs as a curtain: green-cyan at its sharp lower edge, a magenta
// fringe on top, drifting rays along it. The main ribbon's foot runs ~0.7 units from the eye per
// unit of height, so it arcs across the upper sky (about 35-90 degrees, folding through the
// zenith); a fainter one lies low on the opposite side (about 15-40 degrees). Returns additive
// light, soft-saturated so a curtain seen edge-on stays below white.
fn aurora_hash(n: f32) -> f32 {
    return fract(sin(n * 12.9898) * 43758.5453);
}

fn aurora_noise(x: f32) -> f32 {
    let i = floor(x);
    let f = x - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(aurora_hash(i), aurora_hash(i + 1.0), u);
}

fn aurora_light(dir: vec3<f32>, t: f32, seed: f32) -> vec3<f32> {
    if (dir.y <= 0.03) {
        return vec3<f32>(0.0);
    }
    let ang = seed * 6.2831853;
    let ca = cos(ang);
    let sa = sin(ang);
    var acc = vec3<f32>(0.0);
    // MONKEY (ambient 3): 28 planes over a taller span, each jittered per pixel by up to a plane
    // step, so the thin ribbons below stack into smooth vertical rays without banding. The first
    // cut (16 planes, ribbons ~4x wider, 0.6 gain on Classic) read as a dim blurred green haze.
    let steps = 28;
    let jit = aurora_hash(dot(dir, vec3<f32>(913.1, 0.0, 371.7))) - 0.5;
    for (var i = 0; i < steps; i = i + 1) {
        let fi = clamp((f32(i) + jit) / f32(steps - 1), 0.0, 1.0);
        // The plane's height above the eye, in units of the ribbons' distance scale.
        let h = 1.0 + fi * 2.2;
        let q = dir.xz * (h / dir.y);
        let r = vec2<f32>(ca * q.x - sa * q.y, sa * q.x + ca * q.y);
        // The main ribbon: near overhead, folding slowly; the folds lean a little with height.
        let c1 = 0.7 + 0.9 * sin(r.x * 0.45 + t * 0.021 + seed * 11.0)
            + 0.4 * sin(r.x * 1.1 - t * 0.037 + seed * 5.0) + fi * 0.2;
        let d1 = r.y - c1;
        let rib1 = exp(-d1 * d1 * 30.0) * (1.0 - smoothstep(6.0, 10.0, abs(r.x)));
        // The low ribbon on the far side, thinner and dimmer.
        let c2 = -2.6 + 0.8 * sin(r.x * 0.3 - t * 0.017 + seed * 7.0) - fi * 0.2;
        let d2 = r.y - c2;
        let rib2 = 0.9 * exp(-d2 * d2 * 20.0) * (1.0 - smoothstep(9.0, 14.0, abs(r.x)));
        // Rays drifting along the ribbons, slow pulsing; squared, so they part into streaks.
        let ray = aurora_noise(r.x * 7.0 + t * 0.12 + seed * 31.0);
        let rays = 0.15 + 0.85 * ray * ray
            * (0.55 + 0.45 * aurora_noise(r.x * 0.6 - t * 0.045 + 7.0));
        let green = mix(vec3<f32>(0.10, 1.00, 0.45), vec3<f32>(0.12, 0.80, 0.95), smoothstep(0.1, 0.55, fi));
        let col = mix(green, vec3<f32>(0.80, 0.18, 0.75), smoothstep(0.55, 1.0, fi));
        // Bright sharp base, fading up the curtain; the magenta top stays faint.
        let w = exp(-fi * 2.2) + 0.12;
        acc += col * ((rib1 + rib2) * rays * w);
    }
    let horizon = smoothstep(0.03, 0.2, dir.y);
    let a = acc * (8.0 / f32(steps)) * horizon;
    return a / (vec3<f32>(1.0) + 0.7 * a);
}

// MONKEY (weather 4): the lightning's light in the sky: a broad soft blue-white blob around the
// strike, with a brighter heart. Gamma; zero when no strike glows.
fn lightning_sky(dir: vec3<f32>) -> vec3<f32> {
    let k = sky.flash.w;
    if (k <= 0.0) {
        return vec3<f32>(0.0);
    }
    let c = max(dot(dir, normalize(sky.flash.xyz)), 0.0);
    let broad = pow(c, 5.0);
    let heart = pow(c, 48.0);
    // A wide wash over the whole half of the sky facing the strike, so the open sky under the
    // cloud dome's rim lights with the clouds instead of leaving a dark band below them.
    let wash = 0.3 * (0.35 + 0.65 * c);
    return vec3<f32>(0.6, 0.66, 1.0) * k * (wash + broad * 0.5 + heart * 0.55);
}

// MONKEY (rainbow): the bow around the antisolar point `bow.xyz` at strength `bow.w`. `rgb` is the
// light to add (primary 40.6-42.5 deg red outside, secondary 50-53.6 deg reversed and fainter, the
// brighter sky inside the primary); `a` multiplies the sky for the darker Alexander band between.
fn rainbow_spectrum(t: f32) -> vec3<f32> {
    // t 0 = violet .. 1 = red, a soft hue ramp with a touch of white (the sun disc blurs the bands).
    let h = (1.0 - clamp(t, 0.0, 1.0)) * 0.78;
    let rgb = clamp(abs(fract(vec3<f32>(h) + vec3<f32>(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0,
        vec3<f32>(0.0), vec3<f32>(1.0));
    return mix(rgb, vec3<f32>(1.0), 0.2);
}

fn rainbow_light(dir: vec3<f32>, bow: vec4<f32>) -> vec4<f32> {
    let k = bow.w;
    if (k <= 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let th = degrees(acos(clamp(dot(dir, normalize(bow.xyz)), -1.0, 1.0)));
    if (th < 18.0 || th > 58.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    // The bow stands on the ground and thins where the rain curtain is patchy.
    let ground = smoothstep(-0.01, 0.06, dir.y);
    let patchy = 0.7 + 0.3 * sin(dir.x * 3.1 + dir.z * 2.3 + dir.y * 5.0);
    let t1 = (th - 40.6) / 1.9;
    let w1 = smoothstep(-0.2, 0.2, t1) * (1.0 - smoothstep(0.8, 1.2, t1));
    let t2 = (53.6 - th) / 3.6;
    let w2 = smoothstep(-0.2, 0.2, t2) * (1.0 - smoothstep(0.8, 1.2, t2));
    let inside = smoothstep(22.0, 40.0, th) * (1.0 - smoothstep(40.2, 41.0, th));
    let rgb = rainbow_spectrum(t1) * w1 * 0.5 + rainbow_spectrum(t2) * w2 * 0.16
        + vec3<f32>(inside * 0.07);
    let dark = smoothstep(42.4, 43.4, th) * (1.0 - smoothstep(49.2, 50.2, th));
    let g = k * ground;
    return vec4<f32>(rgb * g * patchy, 1.0 - 0.1 * dark * g);
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let dir = normalize(in.world_position.xyz - view.world_position.xyz);
    let elev = degrees(asin(clamp(dir.y, -1.0, 1.0))); // −90..90, 0 = horizon

    // Dawn/dusk warp (`0x6d0f50`): only the four mid rings, never the apex or the fog rim, and
    // never brighter. The reference bakes it per vertex at 24 azimuth segments and interpolates,
    // hence the lerp of two segments; `+ 0.125` puts the sun bearing at glow phase 0.125.
    var s1 = sky.sky1.rgb;
    var s2c = sky.sky2.rgb;
    var s3 = sky.sky3.rgb;
    var s4 = sky.sky4.rgb;
    let warp_s = sky.warp.x;
    if (warp_s > 0.0) {
        let az = fract((atan2(dir.z, dir.x) - sky.warp.y) / 6.2831853 + 0.125);
        let seg = az * 24.0; // 24 azimuth segments, like the dome vertices
        let s0 = floor(seg);
        let f = seg - s0;
        let g0 = azimuth_glow(s0 / 24.0);
        let g1 = azimuth_glow((s0 + 1.0) / 24.0);
        s1 = mix(warp_one(sky.sky1.rgb, g0, warp_s), warp_one(sky.sky1.rgb, g1, warp_s), f);
        s2c = mix(warp_one(sky.sky2.rgb, g0, warp_s), warp_one(sky.sky2.rgb, g1, warp_s), f);
        s3 = mix(warp_one(sky.sky3.rgb, g0, warp_s), warp_one(sky.sky3.rgb, g1, warp_s), f);
        s4 = mix(warp_one(sky.sky4.rgb, g0, warp_s), warp_one(sky.sky4.rgb, g1, warp_s), f);
    }

    // Elevation gradient, linear between rings like the reference's Gouraud-shaded dome.
    var col: vec3<f32>;
    if (elev <= 0.0) {
        col = sky.fog.rgb; // horizon and below = fog colour (row 7), unwarped
    } else if (elev < 1.8) {
        col = mix(sky.fog.rgb, s4, elev / 1.8);
    } else if (elev < 3.7) {
        col = mix(s4, s3, (elev - 1.8) / (3.7 - 1.8));
    } else if (elev < 9.8) {
        col = mix(s3, s2c, (elev - 3.7) / (9.8 - 3.7));
    } else if (elev < 16.8) {
        col = mix(s2c, s1, (elev - 9.8) / (16.8 - 9.8));
    } else {
        col = mix(s1, sky.sky0.rgb, (elev - 16.8) / (90.0 - 16.8));
    }

    // MONKEY (sky): Enhanced/High. The same stops through a monotone cubic in linear light, then
    // the sun glow and the night sky added in linear light, back to gamma, dithered.
#ifdef SKY_FX
    if (sky.fx.x >= 0.5) {
        let stops = array<vec3<f32>, 6>(
            sky_fx::srgb_to_linear(sky.fog.rgb),
            sky_fx::srgb_to_linear(s4),
            sky_fx::srgb_to_linear(s3),
            sky_fx::srgb_to_linear(s2c),
            sky_fx::srgb_to_linear(s1),
            sky_fx::srgb_to_linear(sky.sky0.rgb),
        );
        var lin = sky_fx::smooth_gradient(elev, stops);
        // MONKEY (fix-sky): the Modern fog horizon goes into the gradient, in linear light, BEFORE
        // the glow and stars, so the fog wall meets the dome without a seam and the sunset halo is
        // not erased at 0° (the Classic tail below applies it to `col` instead).
        if (fog_hook::fog_is_modern(sky.mf_fog_d)) {
            let far = fog_hook::fog_modern_colour(
                sky.fog.rgb, dir, 1.0e9, sky.mf_fog_b, sky.mf_fog_c, sky.mf_fog_d,
            );
            let w = 1.0 - smoothstep(0.0, 0.26179939, asin(clamp(dir.y, -1.0, 1.0)));
            lin = mix(lin, sky_fx::srgb_to_linear(far), w);
        }
        // GFX (forever atmosphere): the forward-scatter glow round the sun, the same law the fogged
        // world takes (`fog_hook::fog_atmos_glow`, 0 when off), in linear light; thinned below the
        // horizon like the sun glow. GFX (gfxpick 1124): screened, not added, so it never passes 1.0
        // and fades out where the sky is already near white (the sun's halo keeps its gradation).
        let atmos_glow = fog_hook::fog_atmos_glow(dir, sky.mf_fog_d);
        if (atmos_glow > 0.0) {
            lin = fog_hook::fog_atmos_screen(
                lin,
                sky_fx::srgb_to_linear(sky.mf_fog_b.rgb)
                    * (atmos_glow * smoothstep(-0.12, 0.02, dir.y)),
            );
        }
        // Sun glow: a halo tinted by the sun and fog colours, faded at night and under cloud on the
        // CPU; below the horizon it thins out over the fog band.
        if (sky.fx.w > 0.0) {
            let below = smoothstep(-0.12, 0.02, dir.y);
            lin += sky_fx::srgb_to_linear(sky.glow.rgb)
                * (sky.fx.w * below * sky_fx::sun_glow(dir, normalize(sky.sun.xyz)));
        }
        // Night sky: stars and the Milky Way, fixed to world directions, thinned toward the
        // horizon. The cloud dome draws over this, so clouds hide it where they stand.
        // MONKEY (ambient): the aurora, over the gradient and under the stars and clouds.
        if (sky.aurora.x > 0.0) {
            lin += aurora_light(dir, sky_clock.x, sky.aurora.y) * sky.aurora.x;
        }
        // MONKEY (weather 4): the lightning glow.
        lin += sky_fx::srgb_to_linear(min(lightning_sky(dir), vec3<f32>(1.0)));
        // MONKEY (rainbow): the bow after rain, over the gradient and under the clouds.
        let bow = rainbow_light(dir, sky.bow);
        lin = lin * bow.a + sky_fx::srgb_to_linear(min(bow.rgb, vec3<f32>(1.0)));
        let night = sky.fx.z;
        // The pixel's size in star-grid units; derivatives stay in uniform control flow.
        let px = length(fwidth(dir)) * sky_fx::STAR_GRID * 0.5;
        if (night > 0.0 && dir.y > 0.0) {
            let band = sky_fx::galaxy_band(dir);
            let stars = sky_fx::star_field(dir, sky_clock.x, max(px, 1e-4), band)
                * smoothstep(0.0, 0.2, dir.y);
            let milky = sky_fx::milky_way(dir, band) * 0.05 * smoothstep(0.03, 0.35, dir.y);
            lin += (stars * 0.85 + milky) * night;
        }
        let out = sky_fx::linear_to_srgb(lin) + vec3<f32>(sky_fx::dither_tri(in.position.xy));
        // The horizon is already in: skip the Classic-path tail.
        // GFX (gfxpick 1124): the old clamp with the atmosphere on too. Its HDR excess (up to 2) fed
        // the bloom and the soft glow a disc-sized white source and blew the sky round the sun out.
        return vec4<f32>(clamp(out, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }
#endif

    // Raw gamma out: the reference draws the sky as raw DBC bytes, sRGB off (`0x6d4940`).
    // MONKEY (fog): Modern eases the low band into the world's far fog colour after the Classic
    // gradient (Enhanced/High mixes it in above); Classic fog returns `col` unchanged.
    // MONKEY (ambient): the aurora on the Classic gradient, in gamma.
    if (sky.aurora.x > 0.0) {
        col = col + aurora_light(dir, sky_clock.x, sky.aurora.y) * sky.aurora.x;
    }
    let rgb = fog_hook::fog_sky_horizon(
        col, sky.fog.rgb, dir, sky.mf_fog_b, sky.mf_fog_c, sky.mf_fog_d,
    );
    // MONKEY (weather 4): the lightning glow, AFTER the fog horizon: added before it, the low
    // band was replaced by the (less lifted) fog colour and read as a hard dark band under the
    // lit sky during a flash. Thinned a little below the horizon.
    let glow_w = mix(0.6, 1.0, smoothstep(-0.1, 0.05, dir.y));
    // MONKEY (rainbow): the bow, after the fog horizon like the glow.
    let bow = rainbow_light(dir, sky.bow);
    // GFX (forever atmosphere): the Classic dome takes the same sun glow, in gamma (0 when off).
    let atmos_classic = fog_hook::fog_atmos_glow(dir, sky.mf_fog_d)
        * smoothstep(-0.12, 0.02, dir.y);
    let sky_out = rgb * bow.a + bow.rgb + lightning_sky(dir) * glow_w;
    if (atmos_classic > 0.0) {
        // GFX (gfxpick 1124): screened like the Enhanced dome (never past 1.0).
        let lifted = fog_hook::fog_atmos_screen(sky_out, sky.mf_fog_b.rgb * atmos_classic);
        return vec4<f32>(min(lifted, vec3<f32>(1.0)), 1.0);
    }
    return vec4<f32>(min(sky_out, vec3<f32>(1.0)), 1.0);
}
