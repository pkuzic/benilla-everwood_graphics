//! MONKEY (weather 4): the visible lightning of a close strike and the cloud glow of every strike.
//!
//! - **Bolt.** On a close strike ([`super::storm`]) a jagged channel is built by midpoint
//!   displacement from the cloud base (150-250 yd above the eye) down to the ground or below the
//!   horizon, 150-600 yd away (clamped inside the far plane), aimed into the camera's view half the
//!   time, with 1-3 side branches that fade toward their tips. It is drawn on the shared effect
//!   stream as camera-facing additive ribbons, a white core over a wide violet-blue halo, depth
//!   tested (hills and buildings hide it, the far-pinned sky never does), fog off with a mild
//!   distance dim instead, so a far bolt reads dimmer but never vanishes. Its brightness follows
//!   the strike's flicker envelope (`WeatherState::lightning`) with a 0.2 s afterglow.
//! - **Cloud glow.** [`LightningGlow`] names the strike's sky direction (the bolt's top, or a
//!   point low on the horizon for a sheet flash) and its strength; the sky dome and the cloud
//!   layer add a broad soft blue-white blob there.
//!
//! Off with the storms (`WOW_STORMS=0`): no strike, no bolt, no glow.

use bevy::camera::Projection;
use bevy::prelude::*;

use crate::particles::buffer::{
    begin_effect_frame, EffectBlend, EffectDrawSpec, EffectFog, EffectLighting, EffectQuads,
    EffectVertex,
};
use crate::view::WorldCamera;
use crate::world_point::TerrainHeights;

use super::snow::smoothstep;
use super::{WeatherState, WeatherTick};

/// The strike's sky glow, read by the sky dome and the cloud layer.
#[derive(Resource, Default, Clone, Copy, Debug)]
pub struct LightningGlow {
    /// Unit direction from the camera to the glow's centre.
    pub dir: Vec3,
    /// 0 (none) .. ~1 (a close strike's leader).
    pub intensity: f32,
}

impl LightningGlow {
    /// The shader uniform: `xyz` the direction, `w` the strength, quantized (1/64 strength steps)
    /// so a fading glow rewrites the materials only per step; zero when off.
    pub fn uniform(&self) -> Vec4 {
        let k = benilla_assets::quantize(self.intensity.clamp(0.0, 1.5), 64.0);
        if k <= 0.0 {
            return Vec4::ZERO;
        }
        let q = |v: f32| benilla_assets::quantize(v, 1024.0);
        Vec4::new(q(self.dir.x), q(self.dir.y), q(self.dir.z), k)
    }
}

/// The afterglow after the last flicker, seconds, and its starting brightness.
const AFTERGLOW_S: f32 = 0.2;
const AFTERGLOW_PEAK: f32 = 0.4;
/// How long a fresh bolt waits for its leader. The strike bumps `lightning_seq` on its first
/// frame, but the leader flicker starts up to 0.1 s later (`storm::Lightning::strike`), so the
/// strike frame often carries no flash yet; without the wait the unlit check cleared the new
/// strands that same frame and about half the bolts never drew (only their flash showed).
const LEADER_WAIT_S: f32 = 0.35;
/// The bolt's distance and cloud-base height above the eye, yd.
const BOLT_DIST: (f32, f32) = (150.0, 600.0);
const BOLT_TOP: (f32, f32) = (150.0, 250.0);
/// The main channel's subdivision levels and roughness (displacement / segment length).
const MAIN_LEVELS: u32 = 7;
const MAIN_ROUGH: f32 = 0.13;
const BRANCH_LEVELS: u32 = 5;
const BRANCH_ROUGH: f32 = 0.16;
/// Ribbon half-widths per yard of distance from the eye (≈ a constant pixel size): the core and
/// the halo, with a floor for the core.
const CORE_PER_YD: f32 = 0.0035;
const CORE_MIN: f32 = 0.45;
const HALO_PER_YD: f32 = 0.017;

/// One polyline of the bolt: points, per-point brightness, width scale.
struct Strand {
    pts: Vec<Vec3>,
    gain: Vec<f32>,
    width: f32,
}

#[derive(Resource)]
struct Bolt {
    strands: Vec<Strand>,
    /// The bolt's top (world), the glow's aim.
    top: Vec3,
    seq: u32,
    /// Seconds since the flash was last above the lit threshold.
    since_lit: f32,
    /// This frame's brightness, 0..1.
    vis: f32,
    /// Seconds a fresh bolt still waits for its leader before the unlit check may clear it.
    wait: f32,
    rng: u32,
    tex: Option<Handle<Image>>,
}

impl Default for Bolt {
    fn default() -> Self {
        Self {
            strands: Vec::new(),
            top: Vec3::ZERO,
            seq: 0,
            since_lit: f32::INFINITY,
            vis: 0.0,
            wait: 0.0,
            rng: 0x6A09_E667,
            tex: None,
        }
    }
}

impl Bolt {
    fn rand(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        (x >> 8) as f32 / (1u32 << 24) as f32
    }

    fn range(&mut self, (lo, hi): (f32, f32)) -> f32 {
        lo + (hi - lo) * self.rand()
    }

    /// One frame of the brightness: the strike's flash, else the afterglow; clears the strands
    /// once both are out, but never while a fresh bolt still waits for its leader.
    fn advance(&mut self, flash: f32, dt: f32) {
        self.wait = (self.wait - dt).max(0.0);
        if flash > 0.03 {
            self.since_lit = 0.0;
            self.wait = 0.0;
        } else {
            self.since_lit += dt;
        }
        let after = AFTERGLOW_PEAK * (1.0 - self.since_lit / AFTERGLOW_S).max(0.0);
        self.vis = flash.max(after);
        if self.vis <= 0.0 && self.since_lit > AFTERGLOW_S && self.wait <= 0.0 {
            self.strands.clear();
        }
    }

    /// Midpoint displacement from `a` to `b`: each level splits every segment and pushes its
    /// midpoint sideways (perpendicular to the segment) by `rough` × the segment's length.
    fn jag(&mut self, a: Vec3, b: Vec3, levels: u32, rough: f32) -> Vec<Vec3> {
        let mut pts = vec![a, b];
        for _ in 0..levels {
            let mut next = Vec::with_capacity(pts.len() * 2);
            for i in 0..pts.len() - 1 {
                let (p, q) = (pts[i], pts[i + 1]);
                next.push(p);
                let d = q - p;
                let len = d.length();
                let dn = d / len.max(1e-4);
                let mut r = Vec3::new(
                    self.rand() - 0.5,
                    (self.rand() - 0.5) * 0.5,
                    self.rand() - 0.5,
                ) * 2.0;
                r -= dn * r.dot(dn);
                next.push((p + q) * 0.5 + r * (len * rough));
            }
            next.push(*pts.last().unwrap());
            pts = next;
        }
        pts
    }

    /// A new bolt around `cam`; `ground` is the terrain under a point, when streamed. `aim`
    /// always puts it in the camera's view (`WOW_LIGHTNING_FORCE`), else half the time.
    fn build(
        &mut self,
        cam: Vec3,
        fwd: Vec3,
        far: f32,
        aim: bool,
        ground: impl Fn(Vec3) -> Option<f32>,
    ) {
        self.strands.clear();
        let fwd_az = fwd.z.atan2(fwd.x);
        let az = if aim {
            fwd_az + self.range((-0.35, 0.35))
        } else if self.rand() < 0.5 {
            fwd_az + self.range((-0.55, 0.55))
        } else {
            self.rand() * std::f32::consts::TAU
        };
        let top_h = self.range(BOLT_TOP).min(far * 0.6);
        // Inside the far plane, with room for the top's height.
        let max_d = ((far * 0.85).powi(2) - top_h * top_h).max(0.0).sqrt().max(far * 0.3);
        let dist = self.range(BOLT_DIST).min(max_d);
        let h = Vec3::new(az.cos(), 0.0, az.sin());
        let side = Vec3::new(-h.z, 0.0, h.x);
        let base = cam + h * dist;
        let lean = side * self.range((-0.25, 0.25)) * top_h + h * self.range((-0.15, 0.15)) * top_h;
        let top = Vec3::new(base.x, cam.y + top_h, base.z) + lean * 0.5;
        // To the ground, or well below the horizon where nothing is streamed: the depth test
        // cuts it at the terrain either way.
        let g = ground(base).unwrap_or(cam.y - 40.0).min(cam.y + 60.0);
        let bottom = Vec3::new(base.x, g - 8.0, base.z) - lean * 0.5;
        let main = self.jag(top, bottom, MAIN_LEVELS, MAIN_ROUGH);
        let n = main.len();
        let gain: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / (n - 1) as f32;
                0.85 + 0.15 * (1.0 - t)
            })
            .collect();
        let main_len = top.distance(bottom);
        let branches = 1 + (self.rand() * 3.0) as usize;
        for _ in 0..branches.min(3) {
            let i = (self.range((0.1, 0.6)) * n as f32) as usize;
            let start = main[i.min(n - 2)];
            let down = (main[(i + 6).min(n - 1)] - start).normalize_or(Vec3::NEG_Y);
            let a = self.rand() * std::f32::consts::TAU;
            let out = Vec3::new(a.cos(), 0.0, a.sin());
            let dir = (down * 0.55 + out * 0.85).normalize_or(down);
            let len = main_len * self.range((0.18, 0.4));
            let pts = self.jag(start, start + dir * len, BRANCH_LEVELS, BRANCH_ROUGH);
            let m = pts.len();
            let peak = self.range((0.5, 0.8));
            let gain = (0..m)
                .map(|k| peak * (1.0 - k as f32 / (m - 1) as f32).powf(1.3))
                .collect();
            self.strands.push(Strand {
                pts,
                gain,
                width: 0.55,
            });
        }
        self.strands.insert(
            0,
            Strand {
                pts: main,
                gain,
                width: 1.0,
            },
        );
        self.top = top;
    }
}

#[allow(clippy::too_many_arguments)] // a Bevy system's full input set
fn update_bolt(
    time: Res<Time<Real>>,
    weather: Res<WeatherState>,
    heights: TerrainHeights,
    // The effect shader discards past the live `farclip` wall, so the bolt stays inside it.
    view_dist: Option<Res<crate::view::ViewDistance>>,
    cam: Query<(&GlobalTransform, &Projection), With<WorldCamera>>,
    mut bolt: ResMut<Bolt>,
    mut glow: ResMut<LightningGlow>,
) {
    let dt = time.delta_secs().min(0.1);
    let Ok((cam_tf, proj)) = cam.single() else {
        return;
    };
    let eye = cam_tf.translation();
    if weather.lightning_seq != bolt.seq {
        bolt.seq = weather.lightning_seq;
        if weather.lightning_sheet {
            bolt.strands.clear();
        } else {
            let far = match proj {
                Projection::Perspective(p) => p.far,
                _ => 1000.0,
            };
            let far = view_dist.as_deref().map_or(far, |v| far.min(v.farclip));
            let fwd = cam_tf.forward().as_vec3();
            bolt.build(eye, fwd, far, super::storm::forced(), |p| heights.under(p));
            bolt.wait = LEADER_WAIT_S;
            if let Some(main) = bolt.strands.first() {
                let (top, end) = (main.pts[0], *main.pts.last().unwrap());
                info!(
                    "lightning bolt #{}: top {:.0} yd away {:.0} yd up, foot {:.0} yd away, {} strands, farclip {:.0}",
                    bolt.seq,
                    (top - eye).xz().length(),
                    top.y - eye.y,
                    (end - eye).xz().length(),
                    bolt.strands.len(),
                    far,
                );
            }
        }
    }
    // `WOW_BOLT_DEBUG=near`: a steady bolt 40-60 yd ahead, rebuilt every 2 s, for render checks.
    if bolt_debug("near") {
        if bolt.strands.is_empty() || bolt.since_lit > 2.0 {
            let fwd = cam_tf.forward().as_vec3();
            bolt.build(eye, fwd, 75.0, true, |p| heights.under(p));
            bolt.since_lit = 0.0;
        }
        bolt.since_lit += dt;
        bolt.vis = 1.0;
        glow.dir = (bolt.top - eye).normalize_or(Vec3::Y);
        glow.intensity = 0.6;
        return;
    }
    let flash = weather.lightning;
    bolt.advance(flash, dt);
    // The glow: at the bolt's top for a close strike, the storm's low direction for a sheet.
    let (dir, k) = if !bolt.strands.is_empty() {
        ((bolt.top - eye).normalize_or(Vec3::Y), bolt.vis)
    } else {
        // A sheet flash is dim on the wire (0.22-0.42): lift it so the horizon cloud reads.
        (weather.lightning_dir, (flash * 1.6).min(0.8))
    };
    glow.dir = dir;
    glow.intensity = k;
}

fn push_bolt(
    mut bolt: ResMut<Bolt>,
    mut images: ResMut<Assets<Image>>,
    cam: Query<(Entity, &GlobalTransform), With<WorldCamera>>,
    mut quads: ResMut<EffectQuads>,
) {
    if bolt.tex.is_none() {
        bolt.tex = Some(images.add(crate::ambient::textures::bolt_streak()));
    }
    if bolt.strands.is_empty() || bolt.vis <= 0.004 {
        return;
    }
    let Ok((cam_entity, cam_tf)) = cam.single() else {
        return;
    };
    let eye = cam_tf.translation();
    let Some(tex) = bolt.tex.as_ref().map(|t| t.id()) else {
        return;
    };
    let spec = EffectDrawSpec {
        cam: cam_entity,
        texture: tex,
        blend: EffectBlend::Add,
        fog: EffectFog::Off,
        lighting: EffectLighting::None,
        anchor: bolt.top,
        bias: 0.0,
        raster_bias: 0,
        raster_slope: 0.0,
        cam_relative: true,
        no_depth_test: bolt_debug("nodepth"),
        main_entity: Entity::PLACEHOLDER,
        light: None,
        clip: None,
    };
    let vis = bolt.vis;
    // The halo first, then the core over it (additive, so the order only matters for the sort).
    for (per_yd, floor, color, alpha) in [
        (HALO_PER_YD, 1.5, [0.62, 0.56, 1.0], 0.75),
        (CORE_PER_YD, CORE_MIN, [1.0, 0.97, 1.0], 1.0),
    ] {
        let start = quads.begin();
        for s in &bolt.strands {
            ribbon(
                &mut quads.verts,
                s,
                eye,
                |d| (d * per_yd).max(floor) * s.width,
                |g, d| {
                    let dim = 1.0 - 0.35 * smoothstep(150.0, 700.0, d);
                    [color[0], color[1], color[2], (alpha * vis * g * dim).min(1.0)]
                },
            );
        }
        if trace_bolt() {
            let first = quads.verts.get(start as usize).map(|v| Vec3::from(v.pos));
            info!(
                "lightning bolt: pushed {} quads (vis {:.2}), first vert (cam-rel) {:?}, ahead {:?}",
                (quads.verts.len() as u32 - start) / 4,
                vis,
                first,
                first.map(|p| p.dot(cam_tf.forward().as_vec3())),
            );
        }
        quads.commit_quads(start, spec_clone(&spec));
    }
}

/// `WOW_BOLT_DEBUG=<word>[,<word>]`: render diagnostics (`near`, `nodepth`).
fn bolt_debug(word: &str) -> bool {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("WOW_BOLT_DEBUG").unwrap_or_default())
        .split(',')
        .any(|w| w.trim() == word)
}

/// `WOW_WEATHER_DUMP` also traces the bolt's draws.
fn trace_bolt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WOW_WEATHER_DUMP").is_ok())
}

fn spec_clone(s: &EffectDrawSpec) -> EffectDrawSpec {
    EffectDrawSpec {
        cam: s.cam,
        texture: s.texture,
        blend: s.blend,
        fog: s.fog,
        lighting: EffectLighting::None,
        anchor: s.anchor,
        bias: s.bias,
        raster_bias: s.raster_bias,
        raster_slope: s.raster_slope,
        cam_relative: s.cam_relative,
        no_depth_test: s.no_depth_test,
        main_entity: s.main_entity,
        light: None,
        clip: s.clip,
    }
}

/// One strand as a continuous camera-facing strip of quads (camera-relative), U across the strip.
fn ribbon(
    out: &mut Vec<EffectVertex>,
    s: &Strand,
    eye: Vec3,
    half_width: impl Fn(f32) -> f32,
    color: impl Fn(f32, f32) -> [f32; 4],
) {
    let n = s.pts.len();
    if n < 2 {
        return;
    }
    // Per-point side vectors, so neighbouring quads share their edge.
    let sides: Vec<Vec3> = (0..n)
        .map(|i| {
            let t = s.pts[(i + 1).min(n - 1)] - s.pts[i.saturating_sub(1)];
            let view = s.pts[i] - eye;
            t.cross(view).normalize_or(Vec3::X) * half_width(view.length())
        })
        .collect();
    for i in 0..n - 1 {
        let (a, b) = (s.pts[i] - eye, s.pts[i + 1] - eye);
        let (sa, sb) = (sides[i], sides[i + 1]);
        let ca = color(s.gain[i], a.length());
        let cb = color(s.gain[i + 1], b.length());
        if ca[3] <= 0.002 && cb[3] <= 0.002 {
            continue;
        }
        // Perimeter order (bl, br, tr, tl).
        for (pos, uv, c) in [
            (a - sa, [0.0, 1.0], ca),
            (a + sa, [1.0, 1.0], ca),
            (b + sb, [1.0, 0.0], cb),
            (b - sb, [0.0, 0.0], cb),
        ] {
            out.push(EffectVertex {
                pos: pos.to_array(),
                uv,
                color: c,
            });
        }
    }
}

pub(super) fn register(app: &mut App) {
    app.init_resource::<Bolt>()
        .init_resource::<LightningGlow>()
        .add_systems(Update, update_bolt.after(WeatherTick))
        .add_systems(PostUpdate, push_bolt.after(begin_effect_frame));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bolt_reaches_from_cloud_to_ground_with_branches() {
        let mut b = Bolt::default();
        b.build(Vec3::ZERO, Vec3::NEG_Z, 1500.0, false, |_| Some(0.0));
        assert!(b.strands.len() >= 2 && b.strands.len() <= 4);
        let main = &b.strands[0];
        assert_eq!(main.pts.len(), (1 << MAIN_LEVELS) + 1);
        assert!(main.pts[0].y >= 100.0, "starts at the cloud base");
        assert!(main.pts.last().unwrap().y < 0.0, "ends at the ground");
        let d = main.pts[0].xz().length();
        assert!((100.0..700.0).contains(&d), "distance {d}");
        // Branches fade to their tips.
        for s in &b.strands[1..] {
            assert!(*s.gain.last().unwrap() < 0.01);
        }
    }

    #[test]
    fn a_fresh_bolt_waits_for_its_late_leader() {
        let mut b = Bolt::default();
        b.build(Vec3::ZERO, Vec3::NEG_Z, 1500.0, true, |_| Some(0.0));
        b.wait = LEADER_WAIT_S;
        let dt = 1.0 / 60.0;
        // The strike frame and the next few carry no flash yet: kept, but not drawn (vis 0).
        for _ in 0..6 {
            b.advance(0.0, dt);
            assert!(!b.strands.is_empty(), "cleared before its leader");
            assert_eq!(b.vis, 0.0);
        }
        b.advance(0.95, dt);
        assert!(b.vis > 0.9 && !b.strands.is_empty());
        // Flash out, afterglow out: gone.
        for _ in 0..30 {
            b.advance(0.0, dt);
        }
        assert!(b.strands.is_empty());
    }

    #[test]
    fn a_short_far_plane_pulls_the_bolt_in() {
        let mut b = Bolt::default();
        for _ in 0..20 {
            b.build(Vec3::ZERO, Vec3::NEG_Z, 400.0, true, |_| None);
            let far = b.strands[0].pts.iter().map(|p| p.length()).fold(0.0, f32::max);
            assert!(far < 400.0 * 1.15, "near the far plane: {far}");
        }
    }
}
