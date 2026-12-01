// The cloud dome. Its colour is CPU-side as in the reference: the kernel's `0x6cfb00` port builds
// the image the reference binds as its texture (`0x58ac70`). This stage applies the dome's rim
// fade (`0x6d0530`) and blends the raw gamma texels premultiplied. Depth is the far pin in
// `sky_vertex.wgsl`.
//
// MONKEY (sky): at `skyQuality` 2 the texels get GPU detail and a short sun march.
// Ported from WarcraftXL (https://github.com/WarcraftXL) by iThorgrim — module wxl-retail-clouds, Clouds.cpp.

#import bevy_pbr::forward_io::VertexOutput
// MONKEY (weather 4): the eye, for the lightning glow's direction.
#import bevy_pbr::mesh_view_bindings::view
#ifdef SKY_FX_CLOUDS
#import benilla_world::sky_fx
#endif

@group(#{MATERIAL_BIND_GROUP}) @binding(100) var cloud_tex: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(101) var cloud_samp: sampler;

// MONKEY (sky): `fx.x` the sky tier, `.y` reserved, `.zw` the unit direction toward the
// glow body on the sheet (u = world x, v = world z); `lit.rgb` the Light.dbc cloud sun colour
// (gamma), `.w` the march strength (the body's flatness × the glow envelope).
struct CloudFx {
    fx: vec4<f32>,
    lit: vec4<f32>,
    // MONKEY (weather 4): xyz = direction to the lightning glow, w = strength (0 = none).
    flash: vec4<f32>,
};
@group(#{MATERIAL_BIND_GROUP}) @binding(102) var<uniform> cfx: CloudFx;
// MONKEY (polish): x = the sky clock (s, wrapped at a day), written per frame outside the material.
@group(#{MATERIAL_BIND_GROUP}) @binding(103) var<storage, read> sky_clock: vec4<f32>;

#ifdef SKY_FX_CLOUDS
// MONKEY (sky): coverage with detail at a sheet point; `oct` detail octaves.
fn detailed_cover(uv: vec2<f32>, oct: i32) -> f32 {
    let a = textureSampleLevel(cloud_tex, cloud_samp, uv, 0.0).a;
    if (a <= 0.0) {
        return 0.0;
    }
    // MONKEY (visualfix): centred like the pixel's own erosion.
    return sky_fx::cloud_erode(a, sky_fx::cloud_detail(uv, sky_clock.x, oct) + 0.5
        - sky_fx::CLOUD_DETAIL_MEAN);
}
#endif

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let texel = textureSample(cloud_tex, cloud_samp, in.uv);
    var a = texel.a;
    var rgb = texel.rgb;
    // MONKEY (sky): High only (the `SKY_FX_CLOUDS` pipeline); Classic and Enhanced keep the
    // kernel's texels as they are.
#ifdef SKY_FX_CLOUDS
    if (cfx.fx.x >= 1.5) {
        let n = sky_fx::cloud_detail(in.uv, sky_clock.x, 4);
        // MONKEY (visualfix): erode about the detail's mean, so High does not add coverage; the
        // bias lifted every mid-alpha plateau and drew a ring out of a soft hollow in the tile.
        a = sky_fx::cloud_erode(a, n + 0.5 - sky_fx::CLOUD_DETAIL_MEAN);
        // A painterly tone inside the mass from the same detail.
        rgb = rgb * (0.93 + 0.14 * n);
        let strength = cfx.lit.w;
        if (a > 0.003 && strength > 0.0) {
            let sd = cfx.fx.zw;
            let stp = 0.011;
            var occl = detailed_cover(in.uv + sd * stp, 2);
            occl += detailed_cover(in.uv + sd * stp * 2.0, 2) * 0.75;
            occl += detailed_cover(in.uv + sd * stp * 3.5, 2) * 0.5;
            let transmit = exp(-occl * 1.44 * strength);
            // WarcraftXL's ambient floor 0.55, softened toward the painted texel.
            let light = 0.62 + 0.38 * transmit;
            // MONKEY (visualfix): the silver lining reads a wider footprint ahead and is capped,
            // and thin cloud is not self-shadowed: thin cloud before the glow stays a diffuse
            // brightening instead of a dark disc inside a bright, rimmed ring.
            let ahead = 0.5 * (detailed_cover(in.uv + sd * stp * 1.5, 2)
                + detailed_cover(in.uv + sd * stp * 3.0, 2));
            let rim = min(max(ahead - a, 0.0) * (1.0 - a), 0.25) * transmit * strength;
            let body = smoothstep(0.25, 0.85, a);
            rgb = rgb * mix(1.0, light, strength * body) + cfx.lit.rgb * rim * 0.9;
            rgb = min(rgb, vec3<f32>(1.0));
        }
    }
#endif
    // MONKEY (weather 4): lightning lights the cloud mass from inside around the strike: a broad
    // soft blob, strongest in the dense cloud, every tier.
    if (cfx.flash.w > 0.0) {
        let dir = normalize(in.world_position.xyz - view.world_position.xyz);
        let c = max(dot(dir, normalize(cfx.flash.xyz)), 0.0);
        let g = cfx.flash.w * (pow(c, 4.0) * 0.5 + pow(c, 30.0) * 0.6);
        // A cloud never ends darker than the lit sky behind it (sky.wgsl `lightning_sky`): a dense
        // cloud in front of the glowing sky blob otherwise read as a dark smudge with a hard band
        // at the dome's ring.
        let sky_g = cfx.flash.w
            * (0.3 * (0.35 + 0.65 * c) + pow(c, 5.0) * 0.5 + pow(c, 48.0) * 0.55);
        let lift = vec3<f32>(0.62, 0.68, 1.0) * g * (0.45 + 0.55 * a);
        let floor_rgb = vec3<f32>(0.6, 0.66, 1.0) * sky_g * 1.05;
        rgb = min(max(rgb + lift, rgb + floor_rgb), vec3<f32>(max(1.0, max(floor_rgb.b, 1.0))));
    }
#ifdef VERTEX_COLORS
    a *= in.color.a; // the dome's rim fade (ring alphas)
#endif
    // Premultiplied gamma blend; the RGB is already the reference's byte math.
    return vec4<f32>(rgb * a, a);
}
