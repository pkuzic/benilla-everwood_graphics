//! MONKEY (forever water): the six painted foam masks of the enhanced water (`WATER.md`, "Forever
//! model"), as one `R8Unorm` array texture with a full mip chain.
//!
//! **Data.** This repository ships no foam art: the `forever-foam` feature is off and the module
//! generates procedural stand-ins of the same layout (six single-channel 256x256 masks), so the
//! water works as is. The layout follows WoW Forever's six painted foam masks
//! (`12fx_water_elwynn_foam_{high,mid,low,rim,depth,river}`, see `THIRD-PARTY.md`); a build with
//! the feature expects them as PNGs under `crates/benilla-assets/data/forever_foam/`, which are
//! not distributed here.

use bevy::asset::RenderAssetUsages;
use bevy::image::Image;
use bevy::render::render_resource::{
    Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
};

/// The array layers, in order: the shader indexes them by these positions
/// (`enhanced_water.wgsl` `FOAM_HIGH` .. `FOAM_RIVER`).
pub const FOAM_LAYERS: [&str; 6] = ["high", "mid", "low", "rim", "depth", "river"];

#[cfg(feature = "forever-foam")]
const FOAM_PNGS: [&[u8]; 6] = [
    include_bytes!("../data/forever_foam/foam_high.png"),
    include_bytes!("../data/forever_foam/foam_mid.png"),
    include_bytes!("../data/forever_foam/foam_low.png"),
    include_bytes!("../data/forever_foam/foam_rim.png"),
    include_bytes!("../data/forever_foam/foam_depth.png"),
    include_bytes!("../data/forever_foam/foam_river.png"),
];

/// The masks' level-0 pixels (square, single channel) and their side.
#[cfg(feature = "forever-foam")]
fn foam_layers() -> (u32, Vec<Vec<u8>>) {
    let mut side = 0;
    let layers = FOAM_PNGS
        .iter()
        .map(|png| {
            let img = image::load_from_memory_with_format(png, image::ImageFormat::Png)
                .expect("embedded foam mask decodes")
                .to_luma8();
            side = img.width();
            assert_eq!(img.width(), img.height(), "foam masks are square");
            img.into_raw()
        })
        .collect();
    (side, layers)
}

/// Procedural stand-ins (open builds): soft value-noise clouds and ridged webs at the painted
/// masks' rough densities, so the shader's coverage maths has something of the same shape.
#[cfg(not(feature = "forever-foam"))]
fn foam_layers() -> (u32, Vec<Vec<u8>>) {
    const SIDE: u32 = 256;
    fn hash(x: i32, y: i32, seed: u32) -> f32 {
        let mut h = (x as u32).wrapping_mul(0x8da6_b343)
            ^ (y as u32).wrapping_mul(0xd816_3841)
            ^ seed.wrapping_mul(0xcb1a_b31f);
        h ^= h >> 13;
        h = h.wrapping_mul(0x5bd1_e995);
        h ^= h >> 15;
        (h & 0xffff) as f32 / 65535.0
    }
    fn noise(x: f32, y: f32, period: i32, seed: u32) -> f32 {
        let (ix, iy) = (x.floor() as i32, y.floor() as i32);
        let (fx, fy) = (x - ix as f32, y - iy as f32);
        let s = |t: f32| t * t * (3.0 - 2.0 * t);
        let w = |a: i32| a.rem_euclid(period);
        let v = |a, b| hash(w(a), w(b), seed);
        let top = v(ix, iy) + (v(ix + 1, iy) - v(ix, iy)) * s(fx);
        let bot = v(ix, iy + 1) + (v(ix + 1, iy + 1) - v(ix, iy + 1)) * s(fx);
        top + (bot - top) * s(fy)
    }
    // (cells across the tile, ridged, threshold)
    let looks = [
        (6, false, 0.55),
        (10, false, 0.45),
        (14, false, 0.35),
        (12, true, 0.70),
        (20, false, 0.45),
        (10, true, 0.62),
    ];
    let layers = looks
        .iter()
        .enumerate()
        .map(|(l, &(cells, ridged, cut))| {
            let mut out = Vec::with_capacity((SIDE * SIDE) as usize);
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let mut v = 0.0;
                    let mut amp = 0.5;
                    for o in 0..3 {
                        let c = cells << o;
                        let f = c as f32 / SIDE as f32;
                        v += amp * noise(x as f32 * f, y as f32 * f, c, (l * 7 + o) as u32);
                        amp *= 0.5;
                    }
                    let v = v / 0.875;
                    let v = if ridged {
                        1.0 - (2.0 * v - 1.0).abs()
                    } else {
                        v
                    };
                    let v = ((v - cut) / (1.0 - cut)).clamp(0.0, 1.0);
                    out.push((v * 255.0) as u8);
                }
            }
            out
        })
        .collect();
    (SIDE, layers)
}

/// The full mip chain of one square single-channel layer, mip 0 first (2x2 box filter).
pub fn mip_chain(side: u32, level0: &[u8]) -> Vec<u8> {
    let mut out = level0.to_vec();
    let mut cur = level0.to_vec();
    let mut size = side as usize;
    while size > 1 {
        let half = size / 2;
        let mut next = vec![0u8; half * half];
        for y in 0..half {
            for x in 0..half {
                let s = |dx: usize, dy: usize| cur[(2 * y + dy) * size + 2 * x + dx] as u32;
                next[y * half + x] = ((s(0, 0) + s(1, 0) + s(0, 1) + s(1, 1) + 2) / 4) as u8;
            }
        }
        out.extend_from_slice(&next);
        cur = next;
        size = half;
    }
    out
}

/// The six masks as one array image (layer-major: each layer's whole mip chain in turn).
pub fn foam_image() -> Image {
    let (side, layers) = foam_layers();
    let mips = side.trailing_zeros() + 1;
    let mut data = Vec::new();
    for layer in &layers {
        data.extend_from_slice(&mip_chain(side, layer));
    }
    let mut image = Image::new_uninit(
        Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: FOAM_LAYERS.len() as u32,
        },
        TextureDimension::D2,
        TextureFormat::R8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_descriptor.mip_level_count = mips;
    image.data = Some(data);
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..Default::default()
    });
    image
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_foam_array_is_complete() {
        let image = foam_image();
        let side = image.texture_descriptor.size.width;
        assert!(side.is_power_of_two() && side >= 128);
        let chain: usize = (0..image.texture_descriptor.mip_level_count)
            .map(|m| ((side >> m).max(1) * (side >> m).max(1)) as usize)
            .sum();
        assert_eq!(
            image.data.as_ref().unwrap().len(),
            chain * FOAM_LAYERS.len()
        );
        assert_eq!(image.texture_descriptor.size.depth_or_array_layers, 6);
    }

    /// Every mask has both foam and open water in it (neither blank nor solid).
    #[test]
    fn every_mask_has_contrast() {
        let (side, layers) = foam_layers();
        for (name, l) in FOAM_LAYERS.iter().zip(&layers) {
            assert_eq!(l.len(), (side * side) as usize);
            let mean = l.iter().map(|v| *v as f32).sum::<f32>() / l.len() as f32;
            let max = *l.iter().max().unwrap();
            assert!(
                mean > 10.0 && mean < 160.0 && max > 200,
                "{name}: mean {mean} max {max}"
            );
        }
    }

    #[test]
    fn mips_average() {
        let chain = mip_chain(2, &[0, 100, 200, 100]);
        assert_eq!(chain, vec![0, 100, 200, 100, 100]);
    }
}
