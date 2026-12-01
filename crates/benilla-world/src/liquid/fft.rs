//! MONKEY (forever water): the live FFT wave layers of the enhanced water (`WATER.md`, "Forever
//! model").
//!
//! WoW Forever draws its lakes, rivers and seas from a few periodic FFT height fields per liquid
//! type (Tessendorf, Phillips spectrum), each a square tile of `L` yards repeated over the world,
//! layered at incommensurate sizes so the repeat never shows. This module is that machinery: the
//! spectrum of every layer is drawn once from a seeded generator, and each frame it is advanced to
//! the water clock and inverted with a 64 x 64 FFT into
//!
//! - the surface slope `(dh/dx, dh/dz)` (the normal),
//! - its square `sx^2 + sz^2`, so a mip of the texture carries the slope VARIANCE of the area it
//!   covers (the shader turns the variance into roughness, `(0.5 var)^0.25`, as Forever does),
//! - foam, accumulated on the folds of the choppy (horizontally displaced) surface: where the
//!   Jacobian `J` of the displacement drops under `1 + bias`, foam is injected and it decays at a
//!   fixed rate: `f += inj (1 - f) max(bias + 1 - J, 0) dt - decay f dt`.
//!
//! MONKEY (water W4-A): the transforms and the maps are WoW Forever's (compute 7568058 / 7568063),
//! the same as the GPU twin (`water_fft.wgsl`): two packed fields, the choppy displacement
//! `Dx + i Dz` and the height with its smoothed twin `h + i h_s` (`h_s = h exp(-k^2/8)`), and from
//! them, by central differences, the slope of `h`, `|grad h_s|^2`, the Jacobian and the two foam
//! sets, written as three sets of array layers (`benilla_assets::WATER_FFT_SETS`): slope
//! `(sx, sz, variance, |grad h_s|^2)` (the variance 0 at level 0 and accumulated by the mips),
//! foam `(f1, f2, f1, f1)`, displacement `(Dx, Dz, h, h_s)`.
//!
//! Choice (owner brief 2026-11-09, "compute FFT or baked layers"): the FFT runs on the CPU, not in
//! a WGSL compute pass. Seven 64 x 64 layers are 21 small 2D transforms a frame (about half a
//! millisecond of one core, split over the compute pool), with no render-graph node, no pipeline
//! that could only fail at run time, deterministic captures, and every line unit-tested here. The
//! result is uploaded into ONE fixed `Rgba16Float` array texture ([`WaterFftImage`]) with
//! `RenderQueue::write_texture`, so the material bind groups never change.
//!
//! The layers are the FFTTile rows Forever binds to its liquid types (`forever_water_re/
//! FINDINGS.md`, `data/liquid_db2.json`): lakes and rivers tiles 20, 24, 122; the sea tiles 96, 45,
//! 44, 46. Forever's own amplitude normalisation was not recovered, so one constant
//! ([`SPECTRUM_SCALE`]) maps its `A` column onto yards, calibrated so the lake layers sum to an RMS
//! slope of about 0.08 - and with the same constant the sea comes out at about 0.16, twice as rough,
//! from Forever's own numbers. The fold gain (choppiness, [`FftTile::chop`]) was not recovered
//! either; it is set per set so foam covers a few percent of a lake and a little more of the sea.

use std::sync::Arc;

use bevy::prelude::*;
use bevy::render::extract_resource::ExtractResource;
use bevy::tasks::{ComputeTaskPool, TaskPool};

use benilla_assets::{
    WATER_FFT_ARRAY, WATER_FFT_LAYERS, WATER_FFT_MIPS, WATER_FFT_N, WATER_FFT_SETS,
};

const N: usize = WATER_FFT_N as usize;
const TAU: f32 = std::f32::consts::TAU;

/// Gravity as Forever's spectrum takes it (`omega = sqrt(9.81 k)`, `Lw = V^2 / 9.81`).
pub const FFT_GRAVITY: f32 = 9.81;
/// The wind bearing, radians from Bevy +X toward +Z: the enhanced water's one temporary wind
/// (`waves::WATER_WIND_DIR`, `enhanced_water.wgsl` `WATER_WIND_DIR`).
pub const FFT_WIND_DIR: f32 = super::waves::WATER_WIND_DIR;
/// Waves running against the wind keep this share of their energy (Forever: x0.07).
pub const COUNTER_WIND: f32 = 0.07;
/// The small-wave damping `exp(-k^2 l^2)`, `l^2` in yd^2 (Forever: `exp(-k^2 / 8)`).
pub const SMALL_WAVE_L2: f32 = 0.125;
/// Maps Forever's Phillips `A` onto yards of amplitude (the per-bin amplitude multiplier).
pub const SPECTRUM_SCALE: f32 = 1.71e-4;

/// MONKEY (wind 2): what the shared wind does to the waves: a height gain, a choppiness gain and
/// the spectrum's heading. Calm is the identity (`WaveWind::CALM`), today's look.
/// MONKEY (water W5): plus the spectrum's WIND SPEED gain (the Phillips cutoff `Lw = V^2 / g`, so
/// a stronger wind moves energy into longer, taller waves), and a separate, sheltered response for
/// the lake/river set (short fetch). The `height`/`chop`/`wind` fields are the SEA set's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaveWind {
    /// Gain on the wave height (the spectrum's amplitude A takes its square).
    pub height: f32,
    /// Gain on the horizontal displacement (choppiness), so the folds and the foam follow.
    pub chop: f32,
    /// The spectrum heading, radians from Bevy +X toward +Z.
    pub heading: f32,
    /// MONKEY (water W5): gain on the sea tiles' spectrum wind speed.
    pub wind: f32,
    /// MONKEY (water W5): the lake/river set's height, chop and wind-speed gains.
    pub lake_height: f32,
    pub lake_chop: f32,
    pub lake_wind: f32,
}

/// MONKEY (water W5): the first sea layer in `FFT_TILES` (0..3 lakes and rivers, 3..7 the sea).
pub const FFT_SEA_FIRST: usize = 3;

/// MONKEY (water W5): the wind speed (yd/s) the shipped spectrum stands for: the wind profile's
/// base speed in fine weather (`wind::WindProfile::default().base_speed`).
pub const SEA_STATE_REF_WIND: f32 = 9.0;

impl WaveWind {
    pub const CALM: Self = Self {
        height: 1.0,
        chop: 1.0,
        heading: FFT_WIND_DIR,
        wind: 1.0,
        lake_height: 1.0,
        lake_chop: 1.0,
        lake_wind: 1.0,
    };

    /// MONKEY (wind 2 / water W5): the waves for a sea-state ratio `gain` (wind speed over
    /// [`SEA_STATE_REF_WIND`]; 1 = fine weather) and the field's heading offset `veer_deg` from its
    /// profile heading.
    /// Sea: spectrum wind x r^0.45 (longer waves), height x r^0.25, chop x (1 + 0.15 (r - 1))
    /// capped 0.85..1.3. Over the shipped spectrum and the sea gain that is Hs ~0.33 yd at r 0.33
    /// (a calm), 1.34 yd at 1, 2.7 yd at 2.2 (heavy rain), 3.15 yd at 2.8 (thunderstorm).
    /// Lakes are sheltered: wind x r^0.2, height x r^0.15,
    /// chop x (1 + 0.05 (r - 1)). The heading follows the veer in full by r 1.7 and not at all at
    /// or under 1, so fine weather is exactly the shipped spectrum.
    pub fn for_gain(gain: f32, veer_deg: f32) -> Self {
        let r = if gain.is_finite() { gain.clamp(0.25, 3.5) } else { 1.0 };
        let follow = ((r - 1.0) / 0.7).clamp(0.0, 1.0);
        Self {
            height: r.powf(0.25),
            chop: (1.0 + 0.15 * (r - 1.0)).clamp(0.85, 1.3),
            heading: FFT_WIND_DIR + veer_deg.clamp(-60.0, 60.0).to_radians() * follow,
            wind: r.powf(0.45),
            lake_height: r.powf(0.15),
            lake_chop: (1.0 + 0.05 * (r - 1.0)).clamp(0.95, 1.1),
            lake_wind: r.powf(0.2),
        }
    }

    /// MONKEY (water W5): (height, chop, wind) gains for layer `i` of `FFT_TILES`.
    pub fn for_layer(&self, i: usize) -> (f32, f32, f32) {
        if i < FFT_SEA_FIRST {
            (self.lake_height, self.lake_chop, self.lake_wind)
        } else {
            (self.height, self.chop, self.wind)
        }
    }
}

/// MONKEY (water W5): the sea state's own clock: waves build and settle slower than the wind.
/// Time constant of the ease of the ratio toward its target, seconds (95 % in ~18 s).
pub const SEA_STATE_TAU: f32 = 6.0;

/// MONKEY (water W5): `WOW_WATER_WIND` (debug A/B): force the sea-state wind, in yd/s or by name
/// (`calm` 3, `breeze` 9 = fine weather, `strong` 16, `storm` 25). Read once.
pub fn forced_sea_wind() -> Option<f32> {
    static W: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *W.get_or_init(|| {
        let w = std::env::var("WOW_WATER_WIND").ok().and_then(|v| parse_sea_wind(&v));
        if let Some(w) = w {
            info!("MONKEY water: sea-state wind forced to {w} yd/s (WOW_WATER_WIND)");
        }
        w
    })
}

/// `WOW_WATER_WIND`'s grammar: a number of yd/s (0..40) or one of the names.
pub fn parse_sea_wind(v: &str) -> Option<f32> {
    match v.trim().to_ascii_lowercase().as_str() {
        "calm" => Some(3.0),
        "breeze" | "fine" => Some(9.0),
        "strong" => Some(16.0),
        "storm" | "gale" => Some(25.0),
        other => other
            .parse::<f32>()
            .ok()
            .filter(|w| w.is_finite())
            .map(|w| w.clamp(0.0, 40.0)),
    }
}

/// MONKEY (water W5): the sea-state ratio's target this frame: the forced wind if any, else the
/// wind profile's base speed times the (already eased) weather gain, over the reference wind.
/// Gusts are left out on purpose: real waves do not follow a gust.
pub fn sea_state_target(base_speed: f32, weather_gain: f32, forced: Option<f32>) -> f32 {
    let u = forced.unwrap_or(base_speed * weather_gain);
    let r = u / SEA_STATE_REF_WIND;
    if r.is_finite() {
        r.clamp(0.25, 3.5)
    } else {
        1.0
    }
}

/// MONKEY (water W5): one frame of the sea state's exponential ease (instant when `dt` <= 0).
pub fn ease_sea_state(current: f32, target: f32, dt: f32) -> f32 {
    if !dt.is_finite() || dt <= 0.0 || !current.is_finite() {
        return target;
    }
    current + (target - current) * (1.0 - (-dt / SEA_STATE_TAU).exp())
}

impl Default for WaveWind {
    fn default() -> Self {
        Self::CALM
    }
}

/// One FFT layer: Forever's FFTTile row.
#[derive(Clone, Copy, Debug)]
pub struct FftTile {
    /// FFTTile id, for the record.
    pub id: u32,
    /// F0: the tile's size in yards.
    pub size: f32,
    /// F1: the Phillips constant A.
    pub amplitude: f32,
    /// F2: wind speed (yd/s).
    pub wind: f32,
    /// F3: the wind-alignment exponent, `|k^ . w^|^exp`.
    pub align_exp: f32,
    /// The horizontal-displacement gain the Jacobian is measured at (ours, see the module doc).
    pub chop: f32,
    /// F4..F9: two foam sets of (bias, injection, decay); injection 0 is no foam.
    pub foam: [[f32; 3]; 2],
}

/// Choppiness of the lake/river set and of the sea set.
pub const CHOP_LAKE: f32 = 1.2;
pub const CHOP_OCEAN: f32 = 4.0;

/// The layers, in texture-layer order: 0..3 lakes and rivers, 3..7 the sea. Within a set the
/// layer the Enhanced tier skips comes last (High draws it too): the finest lake layer, the
/// longest sea layer.
/// `enhanced_water.wgsl` `FFT_TILE_SIZE` mirrors the sizes (pinned by a test).
pub const FFT_TILES: [FftTile; WATER_FFT_LAYERS as usize] = [
    FftTile {
        id: 20,
        size: 32.0,
        amplitude: 7689.0,
        wind: 3.0,
        align_exp: 3.0,
        chop: CHOP_LAKE,
        foam: [[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]],
    },
    FftTile {
        id: 24,
        size: 64.0,
        amplitude: 50000.0,
        wind: 4.0,
        align_exp: 3.0,
        chop: CHOP_LAKE,
        foam: [[-0.16, 12.0, 3.0], [-0.16, 2.0, 2.0]],
    },
    FftTile {
        id: 122,
        size: 16.0,
        amplitude: 30000.0,
        wind: 3.0,
        align_exp: 1.8,
        chop: CHOP_LAKE,
        foam: [[-1.0, 0.0, 1.0], [-0.158, 1.0, 0.506]],
    },
    FftTile {
        id: 96,
        size: 32.0,
        amplitude: 200000.0,
        wind: 6.0,
        align_exp: 4.0,
        chop: CHOP_OCEAN,
        foam: [[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]],
    },
    FftTile {
        id: 45,
        size: 256.0,
        amplitude: 36000.0,
        wind: 5.0,
        align_exp: 1.8,
        chop: CHOP_OCEAN,
        foam: [[-0.29, 12.0, 0.9], [-0.36, 100.0, 0.7]],
    },
    FftTile {
        id: 44,
        size: 128.0,
        amplitude: 42000.0,
        wind: 2.0,
        align_exp: 1.8,
        chop: CHOP_OCEAN,
        foam: [[-1.0, 0.0, 1.0], [-0.163, 0.445, 0.3]],
    },
    FftTile {
        id: 46,
        size: 512.0,
        amplitude: 16000.0,
        wind: 6.0,
        align_exp: 1.8,
        chop: CHOP_OCEAN,
        foam: [[-0.2, 20.0, 1.5], [-0.35, 200.0, 0.7]],
    },
];

/// Forever's depth rule for a layer's amplitude: long waves die in the shallows, short ones live.
/// `saturate(tanh(2 depth 2pi / L) (1 - 800/L^2) + 800/L^2)`; mirrored by `fft_depth_amp` in the
/// shader.
pub fn depth_amplitude(depth_yd: f32, tile_size: f32) -> f32 {
    let floor = 800.0 / (tile_size * tile_size);
    ((2.0 * depth_yd.max(0.0) * TAU / tile_size).tanh() * (1.0 - floor) + floor).clamp(0.0, 1.0)
}

/// Forever's shallow ("depth") foam weight: 1 on the last films of water, 0 from ~0.3 yd down.
/// `1 - smoothstep(0, 1, (sqrt(depth) - 0.22) * 3.03)`; mirrored by `depth_foam` in the shader.
pub fn depth_foam(depth_yd: f32) -> f32 {
    let x = ((depth_yd.max(0.0).sqrt() - 0.22) * 3.03).clamp(0.0, 1.0);
    1.0 - x * x * (3.0 - 2.0 * x)
}

/// How the painted low / mid / high foam textures share the FFT foam `f`: `f^0.5`, `f^1.5`,
/// `f^4.5` (low foam shows first, the dense high foam only on the strongest folds).
pub fn foam_band_weights(f: f32) -> [f32; 3] {
    let f = f.clamp(0.0, 1.0);
    [f.powf(0.5), f.powf(1.5), f.powf(4.5)]
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct C {
    re: f32,
    im: f32,
}

impl C {
    const ZERO: C = C { re: 0.0, im: 0.0 };
    fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
    fn mul(self, o: C) -> C {
        C::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
    fn add(self, o: C) -> C {
        C::new(self.re + o.re, self.im + o.im)
    }
    fn sub(self, o: C) -> C {
        C::new(self.re - o.re, self.im - o.im)
    }
    fn scale(self, s: f32) -> C {
        C::new(self.re * s, self.im * s)
    }
    fn conj(self) -> C {
        C::new(self.re, -self.im)
    }
    /// Times i.
    fn i(self) -> C {
        C::new(-self.im, self.re)
    }
}

/// `e^{+2 pi i k / N}` for k < N/2: the inverse transform's twiddles.
fn twiddles() -> Vec<C> {
    (0..N / 2)
        .map(|k| {
            let a = TAU * k as f32 / N as f32;
            C::new(a.cos(), a.sin())
        })
        .collect()
}

/// In-place radix-2 inverse DFT, `x[n] = sum_k X[k] e^{+2 pi i k n / N}` (no 1/N).
fn ifft_1d(data: &mut [C], tw: &[C]) {
    let n = data.len();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            data.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let step = n / len;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let w = tw[k * step];
                let a = data[start + k];
                let b = data[start + k + len / 2].mul(w);
                data[start + k] = a.add(b);
                data[start + k + len / 2] = a.sub(b);
            }
        }
        len <<= 1;
    }
}

/// The 2D inverse DFT of an N x N row-major grid (row = z index), rows then columns.
fn ifft_2d(data: &mut [C], tw: &[C], column: &mut [C]) {
    for row in data.chunks_exact_mut(N) {
        ifft_1d(row, tw);
    }
    for x in 0..N {
        for z in 0..N {
            column[z] = data[z * N + x];
        }
        ifft_1d(column, tw);
        for z in 0..N {
            data[z * N + x] = column[z];
        }
    }
}

/// The signed wave index of FFT bin `i` (0, 1, .. N/2-1, -N/2, .. -1).
fn signed(i: usize) -> f32 {
    if i < N / 2 {
        i as f32
    } else {
        i as f32 - N as f32
    }
}

/// A small deterministic generator (SplitMix64) and Box-Muller normals: the spectrum must be the
/// same on every run and every machine, or captures would differ.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
    fn normal_pair(&mut self) -> (f32, f32) {
        let r = (-2.0 * self.uniform().ln()).sqrt();
        let a = TAU * self.uniform();
        (r * a.cos(), r * a.sin())
    }
}

/// Forever's Phillips spectrum at wave vector `k` (rad/yd, Bevy XZ):
/// `A exp(-1/(k Lw)^2) / k^4 |k^ . w^|^exp`, x0.07 against the wind, small waves damped.
pub fn phillips(kx: f32, kz: f32, tile: &FftTile) -> f32 {
    let k2 = kx * kx + kz * kz;
    if k2 < 1e-12 {
        return 0.0;
    }
    let k = k2.sqrt();
    let lw = tile.wind * tile.wind / FFT_GRAVITY;
    let wind = Vec2::new(FFT_WIND_DIR.cos(), FFT_WIND_DIR.sin());
    let align = (kx * wind.x + kz * wind.y) / k;
    let mut p = tile.amplitude * (-1.0 / (k * lw).powi(2)).exp() / (k2 * k2)
        * align.abs().powf(tile.align_exp)
        * (-k2 * SMALL_WAVE_L2).exp();
    if align < 0.0 {
        p *= COUNTER_WIND;
    }
    p
}

/// One layer's spectrum and its running state.
struct Layer {
    tile: FftTile,
    /// h0(k) and conj(h0(-k)), per bin.
    h0: Vec<C>,
    h0_neg: Vec<C>,
    omega: Vec<f32>,
    /// Per bin: kx, kz, |k| (|k| 1 at the origin to keep divisions finite; its h0 is 0).
    kv: Vec<[f32; 3]>,
    /// The two foam sets, per texel.
    foam: [Vec<f32>; 2],
    /// MONKEY (wind 2): the wind's height and chop gains (CPU path: no heading change).
    height_gain: f32,
    chop_gain: f32,
    /// MONKEY (water W5): the seeded complex normals per bin, and the spectrum wind-speed gain
    /// `h0` was last built at (`h0 = xi sqrt(P(k; wind x gain)) ..`; the phases never change, so
    /// a changing wind grows or calms the waves without a pop).
    xi: Vec<C>,
    wind_gain: f32,
    /// Scratch: the two packed transforms (Forever's 7568058 pair) and a column.
    disp: Vec<C>,
    heights: Vec<C>,
    column: Vec<C>,
    /// This frame's level 0 of the three maps (slope, foam, displacement; `WATER_FFT_SETS`) and
    /// their packed f16 mip chains.
    level0: [Vec<[f32; 4]>; 3],
    packed: [Vec<u8>; 3],
}

impl Layer {
    fn new(tile: FftTile, seed: u64) -> Self {
        let mut rng = Rng(seed);
        let dk = TAU / tile.size;
        let mut kv = vec![[0.0f32; 3]; N * N];
        let mut omega = vec![0.0f32; N * N];
        let mut xi = vec![C::ZERO; N * N];
        for z in 0..N {
            for x in 0..N {
                let (kx, kz) = (signed(x) * dk, signed(z) * dk);
                let k = (kx * kx + kz * kz).sqrt();
                let i = z * N + x;
                kv[i] = [kx, kz, if k > 0.0 { k } else { 1.0 }];
                omega[i] = (FFT_GRAVITY * k).sqrt();
                let (a, b) = rng.normal_pair();
                xi[i] = C::new(a, b);
            }
        }
        let mut layer = Self {
            tile,
            h0: vec![C::ZERO; N * N],
            h0_neg: vec![C::ZERO; N * N],
            omega,
            kv,
            foam: [vec![0.0; N * N], vec![0.0; N * N]],
            height_gain: 1.0,
            chop_gain: 1.0,
            xi,
            wind_gain: 1.0,
            disp: vec![C::ZERO; N * N],
            heights: vec![C::ZERO; N * N],
            column: vec![C::ZERO; N],
            level0: [
                vec![[0.0; 4]; N * N],
                vec![[0.0; 4]; N * N],
                vec![[0.0; 4]; N * N],
            ],
            packed: [Vec::new(), Vec::new(), Vec::new()],
        };
        layer.build_h0();
        layer
    }

    /// `h0` and `conj(h0(-k))` from the stored normals at the current spectrum wind gain.
    /// MONKEY (water W5): split out of `new` so the wind can rebuild it.
    fn build_h0(&mut self) {
        let dk = TAU / self.tile.size;
        let mut tile = self.tile;
        tile.wind *= self.wind_gain;
        for z in 0..N {
            for x in 0..N {
                let i = z * N + x;
                let [kx, kz, _] = self.kv[i];
                // The Nyquist row and column have no conjugate partner: leave them empty so every
                // output field is exactly real.
                let p = if x == N / 2 || z == N / 2 {
                    0.0
                } else {
                    phillips(kx, kz, &tile)
                };
                self.h0[i] = self.xi[i]
                    .scale(std::f32::consts::FRAC_1_SQRT_2 * p.sqrt() * dk * SPECTRUM_SCALE);
            }
        }
        for i in 0..N * N {
            let (x, z) = (i % N, i / N);
            self.h0_neg[i] = self.h0[((N - z) % N) * N + (N - x) % N].conj();
        }
    }

    /// MONKEY (water W5): set the spectrum wind gain, rebuilding `h0` when it moved (by more
    /// than 0.2 %, so an easing sea state rebuilds a few times a second at most).
    fn set_wind_gain(&mut self, gain: f32) {
        let gain = if gain.is_finite() { gain.max(0.05) } else { 1.0 };
        if (gain - self.wind_gain).abs() > 0.002 * self.wind_gain {
            self.wind_gain = gain;
            self.build_h0();
        }
    }

    /// The fields at time `t` (Forever's 7568058): `disp` = Dx + i Dz, the choppy displacement
    /// `i k/|k| h` times the layer's chop; `heights` = h + i h_s, `h_s = h exp(-k^2/8)`.
    fn transform(&mut self, t: f32, tw: &[C]) {
        let chop = self.tile.chop * self.chop_gain; // MONKEY (wind 2)
        for i in 0..N * N {
            let w = self.omega[i] * t;
            let e = C::new(w.cos(), w.sin());
            let h = self.h0[i]
                .mul(e)
                .add(self.h0_neg[i].mul(e.conj()))
                .scale(self.height_gain); // MONKEY (wind 2)
            let [kx, kz, k] = self.kv[i];
            let hf = h.scale(chop / k);
            // i kx hf + i (i kz hf): the real part inverts to Dx, the imaginary part to Dz.
            self.disp[i] = hf.scale(kx).i().add(hf.scale(kz).i().i());
            let k2 = kx * kx + kz * kz;
            self.heights[i] = h.add(h.scale((-0.125 * k2).exp()).i());
        }
        ifft_2d(&mut self.disp, tw, &mut self.column);
        ifft_2d(&mut self.heights, tw, &mut self.column);
    }

    /// Forever's 7568063 at texel (x, z): `(dh/dx, dh/dz, |grad h_s|^2, J)` by central differences
    /// over one texel each side at `0.5 N / L` per yard.
    fn derive(&self, x: usize, z: usize) -> [f32; 4] {
        let m = N - 1;
        let (xp, xm, zp, zm) = ((x + 1) & m, (x + N - 1) & m, (z + 1) & m, (z + N - 1) & m);
        let k = 0.5 * N as f32 / self.tile.size;
        let d = |zz: usize, xx: usize| self.disp[zz * N + xx];
        let h = |zz: usize, xx: usize| self.heights[zz * N + xx];
        let ddx_dx = (d(z, xp).re - d(z, xm).re) * k;
        let ddz_dz = (d(zp, x).im - d(zm, x).im) * k;
        let dh_dx = (h(z, xp).re - h(z, xm).re) * k;
        let dh_dz = (h(zp, x).re - h(zm, x).re) * k;
        let dhs_dx = (h(z, xp).im - h(z, xm).im) * k;
        let dhs_dz = (h(zp, x).im - h(zm, x).im) * k;
        let jac = (ddx_dx + 1.0) * (ddz_dz + 1.0)
            - k * k * (d(z, xp).im - d(z, xm).im) * (d(zp, x).re - d(zm, x).re);
        [dh_dx, dh_dz, dhs_dx * dhs_dx + dhs_dz * dhs_dz, jac]
    }

    /// One frame: transform at `t`, derive the maps, grow the foam over `dt` (7568063:
    /// `F = sat(F + inj (1 - F) max(bias + 1 - J, 0) dt - decay F dt)` per set), write level 0
    /// and the packed chains.
    fn step(&mut self, t: f32, dt: f32, tw: &[C]) {
        self.transform(t, tw);
        let [a, b] = self.tile.foam;
        for z in 0..N {
            for x in 0..N {
                let i = z * N + x;
                let [sx, sz, gs2, jac] = self.derive(x, z);
                let f1 = self.foam[0][i].clamp(0.0, 1.0);
                let f2 = self.foam[1][i].clamp(0.0, 1.0);
                let f1 = (a[1] * (1.0 - f1) * (a[0] + 1.0 - jac).max(0.0) * dt + f1
                    - a[2] * f1 * dt)
                    .clamp(0.0, 1.0);
                let f2 = (b[1] * (1.0 - f2) * (b[0] + 1.0 - jac).max(0.0) * dt + f2
                    - b[2] * f2 * dt)
                    .clamp(0.0, 1.0);
                self.foam[0][i] = f1;
                self.foam[1][i] = f2;
                self.level0[0][i] = [sx, sz, 0.0, gs2];
                self.level0[1][i] = [f1, f2, f1, f1];
                let (d, h) = (self.disp[i], self.heights[i]);
                self.level0[2][i] = [d.re, d.im, h.re, h.im];
            }
        }
        for set in 0..3 {
            self.packed[set] = pack_mips(&self.level0[set], set == 0);
        }
    }

    fn has_foam(&self) -> bool {
        self.tile.foam.iter().any(|f| f[1] > 0.0)
    }

    /// Foam warm-up for a frozen clock: integrate the `seconds` before `t` at `rate` Hz.
    fn warm(&mut self, t: f32, seconds: f32, rate: f32, tw: &[C]) {
        if !self.has_foam() {
            return;
        }
        let steps = (seconds * rate) as i32;
        let dt = 1.0 / rate;
        for s in (1..=steps).rev() {
            self.step(t - s as f32 * dt, dt, tw);
        }
    }
}

/// The level-0 grid and its box-filtered mips, as `Rgba16Float` bytes, mip 0 first. MONKEY (water
/// W4-A): with `variance` (the slope set) the third channel of a coarse texel is its footprint's
/// slope variance (the children's variance plus the spread of their mean slopes), as
/// `water_fft.wgsl` `downsample`.
fn pack_mips(level0: &[[f32; 4]], variance: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(mip_chain_texels() * 8);
    let mut size = N;
    let mut cur = level0.to_vec();
    for mip in 0..WATER_FFT_MIPS as usize {
        for t in &cur {
            for c in t {
                out.extend_from_slice(&half::f16::from_f32(*c).to_le_bytes());
            }
        }
        if mip + 1 == WATER_FFT_MIPS as usize || size == 1 {
            break;
        }
        let half_size = size / 2;
        let mut next = vec![[0.0f32; 4]; half_size * half_size];
        for z in 0..half_size {
            for x in 0..half_size {
                let mut acc = [0.0f32; 4];
                let mut second = 0.0f32;
                for (dx, dz) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let s = cur[(2 * z + dz) * size + 2 * x + dx];
                    for c in 0..4 {
                        acc[c] += 0.25 * s[c];
                    }
                    second += 0.25 * (s[0] * s[0] + s[1] * s[1]);
                }
                if variance {
                    acc[2] += (second - acc[0] * acc[0] - acc[1] * acc[1]).max(0.0);
                }
                next[z * half_size + x] = acc;
            }
        }
        cur = next;
        size = half_size;
    }
    out
}

/// Texels in one layer's mip chain.
pub fn mip_chain_texels() -> usize {
    (0..WATER_FFT_MIPS)
        .map(|m| ((N >> m) * (N >> m)).max(1))
        .sum()
}

/// The main-world FFT state; [`WaterFftUpload`] carries its bytes to the render world.
#[derive(Resource)]
pub(crate) struct WaterFftState {
    layers: Vec<Layer>,
    twiddles: Vec<C>,
    last_t: Option<f32>,
    /// Frozen clock: the time already computed (nothing to redo while it holds).
    frozen_at: Option<f32>,
    /// MONKEY (water W2): the GPU path's N (0 = this CPU path) and its own clocks.
    pub(super) gpu_n: u32,
    pub(super) gpu_last_t: Option<f32>,
    pub(super) gpu_frozen_at: Option<f32>,
}

impl Default for WaterFftState {
    fn default() -> Self {
        Self {
            layers: FFT_TILES
                .iter()
                .enumerate()
                .map(|(i, t)| Layer::new(*t, 0x5EED_0000 + 977 * i as u64))
                .collect(),
            twiddles: twiddles(),
            last_t: None,
            frozen_at: None,
            gpu_n: 0,
            gpu_last_t: None,
            gpu_frozen_at: None,
        }
    }
}

/// What the render world writes into [`benilla_assets::WaterFftImage`]: every layer's chain, layer
/// after layer, and a generation so it is written once.
#[derive(Resource, Clone, ExtractResource)]
pub(crate) struct WaterFftUpload {
    pub image: Handle<Image>,
    pub bytes: Arc<Vec<u8>>,
    pub generation: u64,
}

/// How long the foam of a frozen (capture) clock is warmed up for, and at what rate.
pub(super) const WARM_SECONDS: f32 = 6.0;
pub(super) const WARM_RATE: f32 = 20.0;

impl WaterFftState {
    /// MONKEY (wind 2): the wind's gains for the next [`Self::advance`] (the CPU path keeps its
    /// fixed spectrum heading).
    pub(crate) fn set_wave_wind(&mut self, wave: WaveWind) {
        for (i, layer) in self.layers.iter_mut().enumerate() {
            // MONKEY (water W5): per set (sea / sheltered lake), and the spectrum wind speed.
            let (height, chop, wind) = wave.for_layer(i);
            layer.height_gain = height;
            layer.chop_gain = chop;
            layer.set_wind_gain(wind);
        }
    }

    /// Advance every layer to water time `t`. `frozen`: the clock is pinned (a capture), so the
    /// foam is warmed up once and nothing is recomputed while `t` holds. Returns whether anything
    /// new was computed.
    pub(crate) fn advance(&mut self, t: f32, frozen: bool) -> bool {
        if frozen {
            if self.frozen_at == Some(t) {
                return false;
            }
            self.frozen_at = Some(t);
        }
        let dt = match (frozen, self.last_t) {
            (true, _) => 0.0,
            (false, Some(last)) => (t - last).clamp(0.0, 0.1),
            (false, None) => 0.0,
        };
        // A live clock starts foam-free and builds it within a second; a frozen one never would.
        let warm = frozen;
        self.last_t = Some(t);
        let tw = &self.twiddles;
        let pool = ComputeTaskPool::get_or_init(TaskPool::default);
        pool.scope(|s| {
            for layer in self.layers.iter_mut() {
                s.spawn(async move {
                    if warm {
                        layer.warm(t, WARM_SECONDS, WARM_RATE, tw);
                    }
                    layer.step(t, dt, tw);
                });
            }
        });
        true
    }

    /// Every array layer's packed chain, in array-layer order: set by set
    /// (`WATER_FFT_SETS`), layer by layer within a set.
    pub(crate) fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(WATER_FFT_ARRAY as usize * mip_chain_texels() * 8);
        for set in 0..WATER_FFT_SETS as usize {
            for l in &self.layers {
                out.extend_from_slice(&l.packed[set]);
            }
        }
        out
    }
}

/// Render world (`PrepareResources`): write a new generation of the layers into the fixed texture.
pub(crate) fn upload_water_fft(
    queue: Res<bevy::render::renderer::RenderQueue>,
    images: Res<bevy::render::render_asset::RenderAssets<bevy::render::texture::GpuImage>>,
    upload: Option<Res<WaterFftUpload>>,
    mut last: Local<u64>,
) {
    use bevy::render::render_resource::{
        Extent3d, Origin3d, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect,
    };
    let Some(upload) = upload else { return };
    if upload.generation == *last || upload.bytes.is_empty() {
        return;
    }
    let Some(gpu) = images.get(&upload.image) else {
        return;
    };
    // MONKEY (water W2): the image may be shaped for the GPU path (`fft_gpu`); never write 64^2.
    if gpu.texture.width() != N as u32 || gpu.texture.mip_level_count() != WATER_FFT_MIPS {
        return;
    }
    let chain = mip_chain_texels() * 8;
    if upload.bytes.len() < chain * WATER_FFT_ARRAY as usize {
        return;
    }
    *last = upload.generation;
    for layer in 0..WATER_FFT_ARRAY {
        let mut offset = layer as usize * chain;
        for mip in 0..WATER_FFT_MIPS {
            let size = (N >> mip).max(1) as u32;
            let len = (size * size * 8) as usize;
            queue.write_texture(
                TexelCopyTextureInfo {
                    texture: &gpu.texture,
                    mip_level: mip,
                    origin: Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: TextureAspect::All,
                },
                &upload.bytes[offset..offset + len],
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size * 8),
                    rows_per_image: Some(size),
                },
                Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
            );
            offset += len;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_idft(input: &[C]) -> Vec<C> {
        let n = input.len();
        (0..n)
            .map(|x| {
                let mut acc = C::ZERO;
                for (k, v) in input.iter().enumerate() {
                    let a = TAU * (k * x) as f32 / n as f32;
                    acc = acc.add(v.mul(C::new(a.cos(), a.sin())));
                }
                acc
            })
            .collect()
    }

    #[test]
    fn the_fft_is_the_inverse_dft() {
        let mut rng = Rng(7);
        let input: Vec<C> = (0..N)
            .map(|_| {
                let (a, b) = rng.normal_pair();
                C::new(a, b)
            })
            .collect();
        let mut fast = input.clone();
        ifft_1d(&mut fast, &twiddles());
        for (f, s) in fast.iter().zip(naive_idft(&input)) {
            assert!(
                (f.re - s.re).abs() < 1e-3 && (f.im - s.im).abs() < 1e-3,
                "{f:?} vs {s:?}"
            );
        }
    }

    #[test]
    fn a_single_bin_inverts_to_a_plane_wave() {
        let mut grid = vec![C::ZERO; N * N];
        grid[3 * N + 2] = C::new(1.0, 0.0); // kx = 2, kz = 3
        let mut column = vec![C::ZERO; N];
        ifft_2d(&mut grid, &twiddles(), &mut column);
        for (z, x) in [(0usize, 0usize), (5, 9), (17, 40)] {
            let a = TAU * (2 * x + 3 * z) as f32 / N as f32;
            let v = grid[z * N + x];
            assert!((v.re - a.cos()).abs() < 1e-4 && (v.im - a.sin()).abs() < 1e-4);
        }
    }

    fn rms_slope(layer: &mut Layer, t: f32) -> f32 {
        layer.step(t, 0.0, &twiddles());
        (layer.level0[0].iter().map(|s| s[0] * s[0] + s[1] * s[1]).sum::<f32>() / (N * N) as f32)
            .sqrt()
    }

    /// The packed transform is exact: the slope fields are real, so packing sx + i sz loses
    /// nothing. Checked by transforming i kx h alone and finding no imaginary part.
    #[test]
    fn the_wave_field_is_real() {
        let mut layer = Layer::new(FFT_TILES[1], 3);
        let tw = twiddles();
        let mut only_x: Vec<C> = (0..N * N)
            .map(|i| {
                let e = C::new((layer.omega[i] * 2.0).cos(), (layer.omega[i] * 2.0).sin());
                let h = layer.h0[i].mul(e).add(layer.h0_neg[i].mul(e.conj()));
                h.scale(layer.kv[i][0]).i()
            })
            .collect();
        ifft_2d(&mut only_x, &tw, &mut layer.column);
        let peak = only_x.iter().map(|c| c.re.abs()).fold(0.0, f32::max);
        let leak = only_x.iter().map(|c| c.im.abs()).fold(0.0, f32::max);
        assert!(peak > 1e-3 && leak < peak * 1e-3, "peak {peak} leak {leak}");
    }

    /// The calibration the shader is tuned against: lakes ~0.08 RMS slope, the sea ~0.16.
    #[test]
    fn the_spectrum_is_calibrated() {
        let total = |range: std::ops::Range<usize>| {
            range
                .map(|i| {
                    let mut l = Layer::new(FFT_TILES[i], 0x5EED_0000 + 977 * i as u64);
                    rms_slope(&mut l, 1.0).powi(2)
                })
                .sum::<f32>()
                .sqrt()
        };
        let lake = total(0..3);
        let sea = total(3..7);
        assert!((0.06..0.10).contains(&lake), "lake RMS slope {lake}");
        assert!((0.12..0.21).contains(&sea), "sea RMS slope {sea}");
        assert!(sea > 1.5 * lake);
    }

    /// MONKEY (wind 2): a calm gain is the identity, a gale raises height and chop within caps,
    /// and the heading only follows the veer once the weather has risen.
    #[test]
    fn wave_wind_is_identity_in_calm_and_capped_in_a_gale() {
        assert_eq!(WaveWind::for_gain(1.0, 17.0), WaveWind::CALM);
        let gale = WaveWind::for_gain(3.0, 20.0);
        // MONKEY (water W5): the sea grows by its wind speed (longer waves) and a little height.
        assert!((gale.height - 3f32.powf(0.25)).abs() < 1e-5);
        assert!((gale.wind - 3f32.powf(0.45)).abs() < 1e-5);
        assert!((gale.chop - 1.3).abs() < 1e-5);
        assert!((gale.heading - FFT_WIND_DIR - 20f32.to_radians()).abs() < 1e-5);
        // Lakes are sheltered: every lake gain is smaller than the sea's.
        assert!(gale.lake_height < gale.height && gale.lake_wind < gale.wind);
        assert!(gale.lake_chop < gale.chop);
        let wild = WaveWind::for_gain(99.0, 500.0);
        assert!(wild.height <= 1.4 && wild.chop <= 1.3 && wild.wind <= 1.8);
        assert_eq!(WaveWind::for_gain(f32::NAN, 0.0), WaveWind::CALM);
        // A calm (r < 1) shrinks the sea, never below the floor.
        let calm = WaveWind::for_gain(0.1, 0.0);
        assert!(calm.height < 1.0 && calm.wind < 1.0 && calm.wind > 0.5);
        assert_eq!(calm.heading, FFT_WIND_DIR);
    }

    /// MONKEY (water W5): the sea-state target, its ease and the debug override's grammar.
    #[test]
    fn the_sea_state_follows_the_wind_smoothly() {
        assert_eq!(sea_state_target(SEA_STATE_REF_WIND, 1.0, None), 1.0);
        assert!((sea_state_target(9.0, 2.8, None) - 2.8).abs() < 1e-5);
        assert_eq!(sea_state_target(9.0, 1.0, Some(0.0)), 0.25);
        assert_eq!(sea_state_target(9.0, f32::NAN, None), 1.0);
        assert_eq!(parse_sea_wind("storm"), Some(25.0));
        assert_eq!(parse_sea_wind(" Calm "), Some(3.0));
        assert_eq!(parse_sea_wind("12.5"), Some(12.5));
        assert_eq!(parse_sea_wind("999"), Some(40.0));
        assert_eq!(parse_sea_wind("nope"), None);
        // The ease never overshoots and gets 95 % there in about three time constants.
        let mut r = 1.0;
        for _ in 0..(60.0 * 3.0 * SEA_STATE_TAU) as usize {
            let next = ease_sea_state(r, 2.8, 1.0 / 60.0);
            assert!(next >= r && next <= 2.8);
            r = next;
        }
        assert!(r > 1.0 + 0.94 * 1.8, "{r}");
        assert_eq!(ease_sea_state(1.0, 2.0, 0.0), 2.0);
    }

    /// MONKEY (water W5): a stronger spectrum wind grows the long sea layer smoothly, with the
    /// same phases (every bin keeps its argument), and back again exactly.
    #[test]
    fn the_wind_grows_the_sea_without_a_pop() {
        let mut layer = Layer::new(FFT_TILES[6], 0x5EED_0000 + 977 * 6);
        let calm: Vec<C> = layer.h0.clone();
        let energy = |h: &[C]| h.iter().map(|c| c.re * c.re + c.im * c.im).sum::<f32>();
        layer.set_wind_gain(1.5);
        let windy = layer.h0.clone();
        assert!(energy(&windy) > 2.0 * energy(&calm));
        for (a, b) in calm.iter().zip(&windy) {
            // Same direction in the complex plane: a x b == 0, a . b >= 0.
            let cross = a.re * b.im - a.im * b.re;
            let mags = (a.re * a.re + a.im * a.im).sqrt() * (b.re * b.re + b.im * b.im).sqrt();
            assert!(cross.abs() <= 1e-4 * mags + 1e-30);
            assert!(a.re * b.re + a.im * b.im >= 0.0);
        }
        layer.set_wind_gain(1.0);
        assert_eq!(layer.h0, calm);
    }

    #[test]
    fn the_spectrum_follows_the_wind() {
        let tile = FFT_TILES[1];
        let w = Vec2::new(FFT_WIND_DIR.cos(), FFT_WIND_DIR.sin()) * 0.6;
        let down = phillips(w.x, w.y, &tile);
        let across = phillips(-w.y, w.x, &tile);
        let up = phillips(-w.x, -w.y, &tile);
        assert!(down > 0.0 && across < down * 1e-3);
        assert!((up / down - COUNTER_WIND).abs() < 1e-4);
        assert_eq!(phillips(0.0, 0.0, &tile), 0.0);
    }

    /// Foam: none on an unfolded surface, grows under a fold, stays in 0..1 and decays away.
    #[test]
    fn foam_grows_on_folds_and_decays() {
        let mut layer = Layer::new(FFT_TILES[1], 11);
        let tw = twiddles();
        // A flat sea: every Jacobian is 1, above 1 + bias, so nothing is injected.
        layer.h0.iter_mut().for_each(|c| *c = C::ZERO);
        layer.h0_neg.iter_mut().for_each(|c| *c = C::ZERO);
        layer.step(0.0, 0.1, &tw);
        assert!(layer.foam[0].iter().all(|f| *f == 0.0));
        // A real one, run for a while: some foam, all of it in range.
        let mut layer = Layer::new(FFT_TILES[1], 0x5EED_0000 + 977);
        for s in 0..120 {
            layer.step(s as f32 * 0.05, 0.05, &tw);
        }
        let foam = |t: &[f32; 4]| (t[0] + t[1]).min(1.0);
        let cover =
            layer.level0[1].iter().filter(|t| foam(t) > 0.05).count() as f32 / (N * N) as f32;
        assert!(layer.level0[1]
            .iter()
            .all(|t| (0.0..=1.0).contains(&t[0]) && (0.0..=1.0).contains(&t[1])));
        // MONKEY (water W4-A): 7568063's central-difference Jacobian folds a little less than the
        // analytic one did at N 64 (0.0017 here against the old 0.002 floor).
        assert!(cover > 0.001 && cover < 0.25, "lake foam cover {cover}");
        // Calm it: the foam decays.
        let before: f32 = layer.foam[0].iter().sum();
        layer.h0.iter_mut().for_each(|c| *c = C::ZERO);
        layer.h0_neg.iter_mut().for_each(|c| *c = C::ZERO);
        for _ in 0..20 {
            layer.step(0.0, 0.05, &tw);
        }
        let after: f32 = layer.foam[0].iter().sum();
        assert!(after < before * 0.2, "{before} -> {after}");
    }

    /// MONKEY (water W4-A): the slope map's variance channel is 0 at level 0 (Forever's 7568063
    /// writes 0) and the mips fill it with the footprint's slope variance: the 1x1 mip holds the
    /// whole tile's, which equals the level-0 mean square slope minus the squared mean slope.
    #[test]
    fn mips_carry_the_slope_variance() {
        let mut layer = Layer::new(FFT_TILES[0], 5);
        layer.step(0.5, 0.0, &twiddles());
        assert!(layer.level0[0].iter().all(|t| t[2] == 0.0));
        let bytes = &layer.packed[0];
        assert_eq!(bytes.len(), mip_chain_texels() * 8);
        let last = &bytes[bytes.len() - 8..];
        let ch = |i: usize| half::f16::from_le_bytes([last[2 * i], last[2 * i + 1]]).to_f32();
        let var = ch(2);
        let n = (N * N) as f32;
        let mean_sq = layer.level0[0].iter().map(|s| s[0] * s[0] + s[1] * s[1]).sum::<f32>() / n;
        let mx = layer.level0[0].iter().map(|s| s[0]).sum::<f32>() / n;
        let mz = layer.level0[0].iter().map(|s| s[1]).sum::<f32>() / n;
        let want = mean_sq - mx * mx - mz * mz;
        assert!(var > 1e-5, "the 1x1 mip lost the variance: {var}");
        assert!((var - want).abs() < 0.02 * want + 1e-5, "{var} vs {want}");
    }

    /// MONKEY (water W4-A): the derived slope is the central difference of the height map, and
    /// the displacement pulls toward a crest: past a crest (falling flank, dh/dx < 0) the
    /// displacement points back at it (Dx < 0), so Dx and dh/dx share their sign on average
    /// (h = cos kx: slope -k sin kx, D = -sin kx).
    #[test]
    fn the_derived_maps_follow_the_height() {
        let mut layer = Layer::new(FFT_TILES[1], 9);
        layer.step(1.5, 0.0, &twiddles());
        let k = 0.5 * N as f32 / layer.tile.size;
        let (x, z) = (10usize, 20usize);
        let h = |xx: usize| layer.level0[2][z * N + xx][2];
        let want = (h(x + 1) - h(x - 1)) * k;
        assert!((layer.level0[0][z * N + x][0] - want).abs() < 1e-4);
        let corr: f32 = layer.level0[0]
            .iter()
            .zip(layer.level0[2].iter())
            .map(|(s, d)| s[0] * d[0] + s[1] * d[1])
            .sum();
        assert!(corr > 0.0, "displacement does not lean into the crests: {corr}");
    }

    #[test]
    fn depth_rule_and_foam_weights() {
        // Calm, clear shallows: the long layers die at the waterline, the short one does not.
        assert!(depth_amplitude(0.0, 64.0) < 0.25);
        assert!((depth_amplitude(0.0, 16.0) - 1.0).abs() < 1e-6);
        assert!(depth_amplitude(30.0, 64.0) > 0.999);
        assert!(depth_amplitude(1.0, 64.0) > depth_amplitude(0.3, 64.0));
        // Shallow foam: the last films only.
        assert!((depth_foam(0.0) - 1.0).abs() < 1e-6);
        assert!(depth_foam(0.4) < 1e-6);
        assert!(depth_foam(0.1) > depth_foam(0.2));
        let w = foam_band_weights(0.25);
        assert!(w[0] > w[1] && w[1] > w[2]);
        assert_eq!(foam_band_weights(1.0), [1.0, 1.0, 1.0]);
    }

    /// The shader mirrors the tile sizes and the depth / foam constants: a change on either side
    /// must show here.
    #[test]
    fn the_shader_mirrors_the_tiles() {
        let wgsl = include_str!("../../../benilla-assets/src/shaders/enhanced_water.wgsl");
        let sizes: Vec<String> = FFT_TILES.iter().map(|t| format!("{:.1}", t.size)).collect();
        let line = format!(
            "const FFT_TILE_SIZE: array<f32, 7> = array<f32, 7>({});",
            sizes.join(", ")
        );
        assert!(wgsl.contains(&line), "missing `{line}`");
        assert!(wgsl.contains("(sqrt(max(depth, 0.0)) - 0.22) * 3.03"));
        assert!(wgsl.contains("800.0 / (size * size)"));
        assert!(wgsl.contains(&format!("const WATER_WIND_DIR: f32 = {FFT_WIND_DIR};")));
    }

    #[test]
    fn a_frozen_clock_is_computed_once() {
        let mut s = WaterFftState::default();
        assert!(s.advance(3.0, true));
        let a = s.bytes();
        assert!(!s.advance(3.0, true));
        assert_eq!(a, s.bytes());
        assert!(a.len() == WATER_FFT_ARRAY as usize * mip_chain_texels() * 8);
    }

    /// The live cost: `cargo test --release -p benilla-world --lib fft_cost -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn fft_cost() {
        let mut s = WaterFftState::default();
        s.advance(0.0, false);
        let start = std::time::Instant::now();
        for i in 1..=200 {
            s.advance(i as f32 / 60.0, false);
            std::hint::black_box(s.bytes());
        }
        println!(
            "FFT_COST {:.3} ms per frame",
            start.elapsed().as_secs_f64() * 1000.0 / 200.0
        );
    }
}
