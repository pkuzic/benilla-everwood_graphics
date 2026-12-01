//! MONKEY (ambient): the procedural sprite textures, built once on the CPU: a soft billowing fog
//! puff, a round glow dot, an irregular ash flake and a white leaf (tinted per vertex). All white
//! RGB with the shape in alpha, gamma bytes (`Rgba8Unorm`, as the effect stream samples them), with
//! a box-filtered mip chain so a distant sprite does not shimmer.

use bevy::asset::RenderAssetUsages;
use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

/// A cheap value-noise lattice hash in [0, 1).
fn hash(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8DA6_B343)
        ^ (y as u32).wrapping_mul(0xD816_3841)
        ^ seed.wrapping_mul(0xCB1A_B31F);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5BD1_E995);
    h ^= h >> 15;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Tileable-free 2-D value noise at `period` cells across the unit square.
fn value_noise(u: f32, v: f32, cells: f32, seed: u32) -> f32 {
    let (x, y) = (u * cells, v * cells);
    let (xi, yi) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let s = |t: f32| t * t * (3.0 - 2.0 * t);
    let (sx, sy) = (s(fx), s(fy));
    let a = hash(xi, yi, seed);
    let b = hash(xi + 1, yi, seed);
    let c = hash(xi, yi + 1, seed);
    let d = hash(xi + 1, yi + 1, seed);
    let top = a + (b - a) * sx;
    let bot = c + (d - c) * sx;
    top + (bot - top) * sy
}

fn fbm(u: f32, v: f32, seed: u32) -> f32 {
    0.5 * value_noise(u, v, 4.0, seed)
        + 0.3 * value_noise(u, v, 8.0, seed + 1)
        + 0.2 * value_noise(u, v, 16.0, seed + 2)
}

fn smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Builds one mip-chained RGBA8 image of `size`² from a per-texel `(rgb, alpha)` function of UV.
fn build(size: u32, texel: impl Fn(f32, f32) -> (f32, f32)) -> Image {
    let mut mip0 = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let u = (x as f32 + 0.5) / size as f32;
            let v = (y as f32 + 0.5) / size as f32;
            let (l, a) = texel(u, v);
            let l = (l.clamp(0.0, 1.0) * 255.0).round() as u8;
            mip0.extend_from_slice(&[l, l, l, (a.clamp(0.0, 1.0) * 255.0).round() as u8]);
        }
    }
    let mut data = mip0.clone();
    let mut levels = 1u32;
    let (mut prev, mut w) = (mip0, size);
    while w > 1 {
        let nw = w / 2;
        let mut next = Vec::with_capacity((nw * nw * 4) as usize);
        for y in 0..nw {
            for x in 0..nw {
                for c in 0..4 {
                    let at = |xx: u32, yy: u32| u32::from(prev[((yy * w + xx) * 4 + c) as usize]);
                    let s = at(2 * x, 2 * y)
                        + at(2 * x + 1, 2 * y)
                        + at(2 * x, 2 * y + 1)
                        + at(2 * x + 1, 2 * y + 1);
                    next.push(((s + 2) / 4) as u8);
                }
            }
        }
        data.extend_from_slice(&next);
        levels += 1;
        prev = next;
        w = nw;
    }
    let mut image = Image::new_uninit(
        Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.data = Some(data);
    image.texture_descriptor.mip_level_count = levels;
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        ..Default::default()
    });
    image
}

/// A soft fog bank puff: an ellipse with a billowing noisy rim, its centre low so the bank is
/// densest near the ground, feathered at the bottom so the quad's ground cut never shows.
pub(super) fn fog_puff() -> Image {
    build(64, |u, v| {
        let (x, y) = (u * 2.0 - 1.0, v * 2.0 - 1.0);
        // The body's centre sits low (y = 0.35, v ≈ 0.68): a bank is densest near the ground and
        // thins upward over the quad's taller upper part.
        let dy = y - 0.35;
        let dy = if dy < 0.0 { dy / 1.35 } else { dy / 0.65 };
        let r = (x * x + dy * dy).sqrt();
        let n = fbm(u, v, 11);
        let body = 1.0 - smooth(0.3, 1.0, r + (n - 0.5) * 0.55);
        // Feather the very bottom edge (v → 1), where the quad meets the terrain.
        let feather = 1.0 - smooth(0.86, 0.99, v);
        let a = body * feather * (0.55 + 0.45 * n);
        (0.9 + 0.1 * n, a)
    })
}

/// A round soft dot with a bright core: embers and dust motes.
pub(crate) fn glow_dot() -> Image {
    build(32, |u, v| {
        let (x, y) = (u * 2.0 - 1.0, v * 2.0 - 1.0);
        let r = (x * x + y * y).sqrt();
        let a = (1.0 - smooth(0.0, 1.0, r)).powf(1.6);
        (1.0, a)
    })
}

/// An irregular ash flake: a ragged blob, slightly mottled.
pub(super) fn ash_flake() -> Image {
    build(32, |u, v| {
        let (x, y) = (u * 2.0 - 1.0, v * 2.0 - 1.0);
        let r = (x * x * 1.3 + y * y).sqrt();
        let n = value_noise(u, v, 6.0, 23);
        let a = 1.0 - smooth(0.45, 0.8, r + (n - 0.5) * 0.5);
        (0.75 + 0.25 * value_noise(u, v, 12.0, 29), a)
    })
}

/// A white leaf with a darker midrib and side veins, stem at the bottom (v = 1), tip at the top.
pub(super) fn leaf() -> Image {
    build(64, |u, v| {
        let x = u * 2.0 - 1.0;
        // t: 0 at the tip, 1 at the leaf's base; the stem runs below.
        let t = (v - 0.06) / 0.78;
        let stem = (v > 0.8) && x.abs() < 0.035 * (1.0 + (1.0 - v) * 4.0);
        let mut a = 0.0;
        let mut l = 1.0;
        if (0.0..=1.0).contains(&t) {
            let half = 0.62 * (std::f32::consts::PI * t).sin().powf(0.75) * (0.55 + 0.45 * t);
            // A serrated rim.
            let half = half * (0.93 + 0.07 * (t * 40.0).sin());
            a = 1.0 - smooth(half - 0.06, half, x.abs());
            // Midrib and side veins darken a little.
            let midrib = 1.0 - smooth(0.0, 0.04, x.abs());
            let side = ((t * 9.0 + x.abs() * 4.0).fract() - 0.5).abs();
            let vein = (1.0 - smooth(0.0, 0.08, side)) * smooth(0.05, 0.2, x.abs());
            l = 1.0 - 0.25 * midrib - 0.12 * vein - 0.1 * x.abs();
        }
        if stem {
            a = 1.0;
            l = 0.7;
        }
        (l, a)
    })
}

/// MONKEY (weather 4): the lightning ribbon: a bright narrow core in a soft wide glow across U,
/// constant along V, so a strip of these quads reads as one continuous channel.
pub(crate) fn bolt_streak() -> Image {
    build(64, |u, _v| {
        let x = (u * 2.0 - 1.0).abs();
        let core = (-x * x * 60.0).exp();
        let glow = (1.0 - smooth(0.0, 1.0, x)).powf(2.2);
        (1.0, (core * 0.85 + glow * 0.35).min(1.0))
    })
}

/// MONKEY (weather 4): a near raindrop seen in motion: a slim vertical capsule (tail up at v = 0,
/// head down at v = 1). The grey channel fakes the glass: a bright rim, a darker refracting core
/// whose lower half is lighter (a drop shows the scene above it upside down, so its belly holds
/// the sky), and a specular dot near the head. Alpha: the rim is opaque, the core half clear.
pub(crate) fn rain_droplet() -> Image {
    build(64, |u, v| {
        let x = (u * 2.0 - 1.0).abs();
        // The capsule's half-width along its length: a thin tail widening into the round head.
        let t = v.clamp(0.0, 1.0);
        let half = 0.22 + 0.62 * smooth(0.0, 0.8, t) * (1.0 - smooth(0.9, 1.0, t) * 0.6);
        let r = x / half.max(0.05);
        let inside = 1.0 - smooth(0.82, 1.0, r);
        if inside <= 0.0 {
            return (1.0, 0.0);
        }
        let rim = smooth(0.55, 0.92, r);
        let belly = smooth(0.35, 0.9, t);
        let core = 0.32 + 0.38 * belly;
        let spec = (1.0 - smooth(0.0, 0.16, ((u - 0.38).powi(2) + (v - 0.78).powi(2)).sqrt()))
            * smooth(0.5, 0.75, t);
        let l = (core + (1.0 - core) * rim * 0.85 + spec).min(1.0);
        // The tail fades (motion blur), the head is denser.
        let a = inside * (0.38 + 0.5 * rim + 0.4 * spec) * (0.35 + 0.65 * smooth(0.0, 0.55, t));
        (l, a.min(1.0))
    })
}

/// MONKEY (weather 4): a thin ripple ring for rain splashes on the ground.
pub(crate) fn ripple_ring() -> Image {
    build(64, |u, v| {
        let (x, y) = (u * 2.0 - 1.0, v * 2.0 - 1.0);
        let r = (x * x + y * y).sqrt();
        let ring = (1.0 - smooth(0.0, 0.12, (r - 0.82).abs())) * (1.0 - smooth(0.95, 1.0, r));
        let inner = (1.0 - smooth(0.0, 0.1, (r - 0.55).abs())) * 0.35;
        (1.0, (ring + inner).min(1.0))
    })
}
