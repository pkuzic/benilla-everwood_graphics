//! MONKEY (breath): modern cold breath. Soft white vapour puffs from the mouth of the player and
//! the nearest breathing units, on a steady rhythm instead of only on the idle clips' `$BTH` key.
//!
//! - **Where**: a unit in a cold area ([`super::breath::BreathEnv`]: the AreaTable cold flag, or a
//!   [`COLD_ZONES`] zone), or anywhere outdoors while the zone weather snows. `WOW_BREATH_FORCE=1`
//!   breathes everywhere (screenshots); `WOW_BREATH=0` turns the lane off and the reference `$BTH`
//!   puff (`ColdBreath.m2`) is all that remains.
//! - **Who**: players and units within [`RANGE`] yd of the player whose display breathes
//!   (`CreatureModelData.Flags & 0x2` clear, the reference's own rule: no skeletons, elementals,
//!   totems), alive, nearest [`MAX_UNITS`] first. Beasts breathe too, as in the reference.
//! - **When**: every [`PERIOD`] s ± a per-unit phase and jitter, [`PERIOD_RUN`] s while moving fast.
//! - **Look**: one camera-facing soft disc per puff, out of the mouth attachment (`0x11`), pushed
//!   forward, swelling and fading over [`LIFE`] s, drifting with the snow wind
//!   (`WeatherState::snow_wind`) or, without snow, a little with the MonkeyFrame wind.
//!
//! The reference `$BTH` handler declines a unit this lane breathes for ([`ModernBreathUnits`]),
//! so the two never double up; units beyond the cap keep the reference puff.
//!
//! Cost: at most [`MAX_UNITS`] attachment lookups per frame and ~`MAX_UNITS · LIFE / PERIOD`
//! (~7) live quads; the fade swaps between [`FADE_STEPS`] shared materials, so no asset churn.

use bevy::asset::RenderAssetUsages;
use bevy::ecs::entity::{EntityHashMap, EntityHashSet};
use bevy::light::{NotShadowCaster, NotShadowReceiver};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

use benilla_world::lighting::MonkeyFrame;
use benilla_world::view::WorldCamera;
use benilla_world::weather::{WeatherKind, WeatherState};
use benilla_world::wmo_portal::UnitWmoRoom;

use crate::entities::{AttachPoints, Creatures};
use crate::net::{NetEntity, ObjectStore, SelfPlayer};
use benilla_protocol::events::EntityKind;

use super::breath::BreathEnv;

/// Zones that always breathe: Dun Morogh, Alterac Mountains, Winterspring, Alterac Valley.
pub(super) const COLD_ZONES: [u32; 4] = [1, 36, 618, 2597];
/// Units farther than this from the player never puff (yd).
const RANGE: f32 = 30.0;
/// The nearest this many units puff.
const MAX_UNITS: usize = 20;
/// Seconds between puffs at rest, and the per-puff jitter around it.
const PERIOD: f32 = 3.5;
const PERIOD_JITTER: f32 = 0.5;
/// Seconds between puffs while moving at running pace (> [`RUN_SPEED`] yd/s).
const PERIOD_RUN: f32 = 1.9;
const RUN_SPEED: f32 = 3.5;
/// A puff's life, seconds.
/// MONKEY (breath 2): longer, larger and denser than the first cut (1.2 s, 0.14-0.6 yd, 0.42),
/// which read as nothing at a normal camera distance.
const LIFE: f32 = 1.7;
/// Disc diameter at birth and at death (yd).
const SIZE_BIRTH: f32 = 0.22;
const SIZE_DEATH: f32 = 0.95;
/// Peak opacity, reached at [`FADE_IN`] s.
const PEAK_ALPHA: f32 = 0.62;
const FADE_IN: f32 = 0.12;
/// Exhale speed out of the mouth (yd/s), its damping per second, and the small rise.
const EXHALE_SPEED: f32 = 0.7;
const EXHALE_DAMP: f32 = 2.2;
const RISE: f32 = 0.12;
/// Fraction of the snow wind a puff rides, and the cap on that drift (yd/s).
const WIND_SHARE: f32 = 0.3;
const WIND_MAX: f32 = 4.0;
/// Without snow, the drift along the MonkeyFrame wind direction (yd/s).
const CALM_DRIFT: f32 = 0.25;
/// The mouth attachment (the `$BTH` tag): a raw `AttachmentID`.
const MOUTH_ATTACH: u16 = 0x11;
/// Opacity steps of the shared material ladder.
const FADE_STEPS: usize = 12;

/// The units this lane breathed for this frame; the `$BTH` handler declines them.
#[derive(Resource, Default)]
pub(super) struct ModernBreathUnits(pub(super) EntityHashSet);

/// Per unit: when it next puffs and where it stood last frame (its pace).
#[derive(Default)]
struct UnitClock {
    next_at: f32,
    last_pos: Vec3,
    speed: f32,
}

#[derive(Resource, Default)]
struct BreathClocks(EntityHashMap<UnitClock>);

/// The shared quad and the opacity ladder, built on first use.
#[derive(Resource)]
struct PuffAssets {
    mesh: Handle<Mesh>,
    mats: Vec<Handle<StandardMaterial>>,
}

/// A live puff.
#[derive(Component)]
struct BreathPuff {
    born: f32,
    vel: Vec3,
    drift: Vec3,
    step: usize,
}

/// MONKEY (breath 2): `WOW_BREATH_DUMP=1` logs the lane once a second (units picked, live puffs,
/// the nearest unit's mouth point against its feet). Read once.
fn dump_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("WOW_BREATH_DUMP").is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0")
    })
}

/// `(enabled, forced)`, read once.
fn env_knobs() -> (bool, bool) {
    static ENV: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| {
        let on = !matches!(
            std::env::var("WOW_BREATH").as_deref().map(str::trim),
            Ok("0") | Ok("off") | Ok("false")
        );
        let force = matches!(
            std::env::var("WOW_BREATH_FORCE").as_deref().map(str::trim),
            Ok("1") | Ok("on") | Ok("true")
        );
        (on, force)
    })
}

/// A stable 0..1 hash of an entity, for its phase and jitter.
fn unit_hash(e: Entity, salt: u32) -> f32 {
    let mut x = (e.to_bits() as u32) ^ ((e.to_bits() >> 32) as u32).wrapping_mul(0x9E37_79B9) ^ salt;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x >> 8) as f32 / (1u32 << 24) as f32
}

/// The soft disc: alpha `(1 − r²)²` with a faint swirl so it is not a perfect circle.
fn puff_image() -> Image {
    const N: u32 = 32;
    let mut data = Vec::with_capacity((N * N * 4) as usize);
    for y in 0..N {
        for x in 0..N {
            let u = (x as f32 + 0.5) / N as f32 * 2.0 - 1.0;
            let v = (y as f32 + 0.5) / N as f32 * 2.0 - 1.0;
            let ang = v.atan2(u);
            let r = (u * u + v * v).sqrt() * (1.0 + 0.08 * (3.0 * ang).sin());
            let a = (1.0 - (r * r).min(1.0)).powi(2);
            data.extend_from_slice(&[255, 255, 255, (a * 255.0) as u8]);
        }
    }
    Image::new(
        Extent3d {
            width: N,
            height: N,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    )
}

fn puff_assets(
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    images: &mut Assets<Image>,
) -> PuffAssets {
    let tex = images.add(puff_image());
    let mats = (0..FADE_STEPS)
        .map(|i| {
            let a = PEAK_ALPHA * (i + 1) as f32 / FADE_STEPS as f32;
            materials.add(StandardMaterial {
                // A slightly cool white, like the snow.
                base_color: Color::srgba(0.93, 0.95, 1.0, a),
                base_color_texture: Some(tex.clone()),
                unlit: true,
                alpha_mode: AlphaMode::Blend,
                cull_mode: None,
                fog_enabled: false,
                ..default()
            })
        })
        .collect();
    PuffAssets {
        mesh: meshes.add(Rectangle::new(1.0, 1.0)),
        mats,
    }
}

/// Opacity over a puff's life `t` (s), 0..1 of the peak.
fn puff_alpha(t: f32) -> f32 {
    if t < FADE_IN {
        t / FADE_IN
    } else {
        let k = ((t - FADE_IN) / (LIFE - FADE_IN)).clamp(0.0, 1.0);
        (1.0 - k).powf(1.4)
    }
}

/// The ladder step for an opacity fraction; `None` = invisible.
fn fade_step(f: f32) -> Option<usize> {
    let i = (f * FADE_STEPS as f32).round() as usize;
    (i > 0).then(|| i.min(FADE_STEPS) - 1)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn emit_breath_puffs(
    mut commands: Commands,
    time: Res<Time>,
    me: Query<&GlobalTransform, With<SelfPlayer>>,
    units: Query<(
        Entity,
        &GlobalTransform,
        &NetEntity,
        Option<&BreathEnv>,
        Option<&ObjectStore>,
        Option<&UnitWmoRoom>,
    )>,
    creatures: Option<Res<Creatures>>,
    weather: Option<Res<WeatherState>>,
    frame: Option<Res<MonkeyFrame>>,
    attach: AttachPoints,
    mut clocks: ResMut<BreathClocks>,
    mut owned: ResMut<ModernBreathUnits>,
    assets: Option<Res<PuffAssets>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut picked: Local<Vec<(f32, Entity)>>,
    // `WOW_BREATH_DUMP`: the live puffs and the 1 s timer (one tuple: Bevy's 16-param cap).
    (live_puffs, mut dump_acc): (Query<(), With<BreathPuff>>, Local<f32>),
) {
    owned.0.clear();
    let (on, force) = env_knobs();
    if !on {
        return;
    }
    let (Ok(me_tf), Some(creatures)) = (me.single(), creatures) else {
        return;
    };
    let now = time.elapsed_secs();
    let dt = time.delta_secs().max(1e-4);
    let snowing = weather
        .as_ref()
        .is_some_and(|w| w.effect_kind == WeatherKind::Snow && w.effect_density > 0.0);
    let center = me_tf.translation();

    picked.clear();
    for (entity, tf, net, env, store, room) in &units {
        if !matches!(net.kind, EntityKind::Player | EntityKind::Unit) {
            continue;
        }
        let d2 = tf.translation().distance_squared(center);
        if d2 > RANGE * RANGE {
            continue;
        }
        let cold = force
            || env.is_some_and(BreathEnv::is_cold)
            // Falling snow breathes outdoors only.
            || (snowing && room.and_then(UnitWmoRoom::room).is_none());
        if !cold {
            continue;
        }
        if !net.display_id.is_none_or(|d| creatures.breathes(d)) {
            continue;
        }
        if store.is_some_and(|s| s.0.unit_reads_dead()) {
            continue;
        }
        picked.push((d2, entity));
    }
    picked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    picked.truncate(MAX_UNITS);
    if dump_enabled() {
        *dump_acc += dt;
        if *dump_acc >= 1.0 {
            *dump_acc = 0.0;
            let nearest = picked.first().and_then(|&(_, e)| units.get(e).ok()).map(|u| {
                let feet = u.1.translation();
                (u.0, feet, attach.point(u.0, MOUTH_ATTACH, feet))
            });
            info!(
                "breath: force {force} snowing {snowing} picked {} live puffs {} assets {} | nearest (entity, feet, mouth) {:?}",
                picked.len(),
                live_puffs.iter().count(),
                assets.is_some(),
                nearest,
            );
        }
    }
    if picked.is_empty() {
        clocks.0.clear();
        return;
    }
    let Some(assets) = assets else {
        // First breath of the session: build the quad and the ladder; puffs start next frame.
        commands.insert_resource(puff_assets(&mut meshes, &mut materials, &mut images));
        return;
    };

    let drift = match weather.as_ref().map(|w| w.snow_wind) {
        Some(w) if w.length_squared() > 1e-4 => (w * WIND_SHARE).clamp_length_max(WIND_MAX),
        _ => frame.as_ref().map_or(Vec3::ZERO, |f| {
            Vec3::new(f.wind_dir[0], 0.0, f.wind_dir[1]) * CALM_DRIFT
        }),
    };

    // Forget units that left the set, so a returning one restarts on its own phase.
    clocks
        .0
        .retain(|e, _| picked.iter().any(|(_, p)| p == e));
    for &(_, entity) in picked.iter() {
        let Ok((_, tf, ..)) = units.get(entity) else {
            continue;
        };
        owned.0.insert(entity);
        let pos = tf.translation();
        let clock = clocks.0.entry(entity).or_insert_with(|| UnitClock {
            next_at: now + unit_hash(entity, 0x51) * PERIOD,
            last_pos: pos,
            speed: 0.0,
        });
        let inst = Vec3::new(pos.x - clock.last_pos.x, 0.0, pos.z - clock.last_pos.z).length() / dt;
        // Smoothed pace, so one jittery frame does not switch rhythm.
        clock.speed += (inst.min(40.0) - clock.speed) * (1.0 - (-dt * 4.0).exp());
        clock.last_pos = pos;
        if now < clock.next_at {
            continue;
        }
        let running = clock.speed > RUN_SPEED;
        let base = if running { PERIOD_RUN } else { PERIOD };
        let jitter = (unit_hash(entity, now.to_bits()) - 0.5) * 2.0 * PERIOD_JITTER;
        clock.next_at = now + (base + jitter * if running { 0.5 } else { 1.0 }).max(1.0);

        let (_, rot, _) = tf.to_scale_rotation_translation();
        let mouth = attach.point(entity, MOUTH_ATTACH, pos);
        // MONKEY (breath 2): the exhale direction is where the mouth sits ahead of the feet (the
        // posed mouth is always forward of the spine), so it follows the model's real facing;
        // `rot * −Z` sent the puffs out sideways, past the cheek. The transform's axis is only
        // the fallback when the mouth is unresolved (the raised-feet stand-in has no offset).
        let ahead = (mouth - pos).with_y(0.0);
        let fwd = if ahead.length_squared() > 0.03 * 0.03 {
            ahead.normalize()
        } else {
            (rot * Vec3::NEG_Z).with_y(0.0).normalize_or_zero()
        };
        commands.spawn((
            Mesh3d(assets.mesh.clone()),
            MeshMaterial3d(assets.mats[0].clone()),
            Transform::from_translation(mouth + fwd * 0.08).with_scale(Vec3::splat(SIZE_BIRTH)),
            BreathPuff {
                born: now,
                vel: fwd * EXHALE_SPEED + Vec3::Y * RISE,
                drift,
                step: 0,
            },
            NotShadowCaster,
            NotShadowReceiver,
        ));
    }
}

fn update_breath_puffs(
    mut commands: Commands,
    time: Res<Time>,
    camera: Query<&Transform, (With<WorldCamera>, Without<BreathPuff>)>,
    weather: Option<Res<WeatherState>>,
    assets: Option<Res<PuffAssets>>,
    mut puffs: Query<(
        Entity,
        &mut Transform,
        &mut BreathPuff,
        &mut MeshMaterial3d<StandardMaterial>,
    )>,
    lighting: Option<Res<benilla_world::lighting::WowLighting>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut last_light: Local<f32>,
) {
    if puffs.is_empty() {
        return;
    }
    let Some(assets) = assets else {
        return;
    };
    // MONKEY (breath 2): the puffs are unlit, so they take the scene's matte brightness (ambient +
    // sun on an up face, floored) in their colour: a white puff glowed at night.
    if let Some(l) = lighting.as_deref() {
        let to_sun = -l.sun_dir.normalize_or(Vec3::NEG_Y);
        let lit = (Vec3::from(l.ambient) + Vec3::from(l.diffuse) * to_sun.y.max(0.0))
            .max_element()
            .clamp(0.3, 1.0);
        if (lit - *last_light).abs() > 0.02 {
            *last_light = lit;
            for (i, h) in assets.mats.iter().enumerate() {
                if let Some(m) = materials.get_mut(h) {
                    let a = PEAK_ALPHA * (i + 1) as f32 / FADE_STEPS as f32;
                    m.base_color = Color::srgba(0.93 * lit, 0.95 * lit, lit, a);
                }
            }
        }
    }
    let now = time.elapsed_secs();
    let dt = time.delta_secs();
    let facing = camera.single().map(|c| c.rotation).ok();
    // Live wind: a gust reaches puffs already in the air.
    let wind = weather
        .as_ref()
        .map(|w| w.snow_wind)
        .filter(|w| w.length_squared() > 1e-4)
        .map(|w| (w * WIND_SHARE).clamp_length_max(WIND_MAX));
    for (entity, mut tf, mut puff, mut mat) in &mut puffs {
        let t = now - puff.born;
        if t >= LIFE {
            commands.entity(entity).despawn();
            continue;
        }
        if let Some(w) = wind {
            puff.drift = w;
        }
        let damp = (-EXHALE_DAMP * dt).exp();
        puff.vel *= damp;
        let step = puff.vel + puff.drift;
        tf.translation += step * dt;
        let k = (t / LIFE).clamp(0.0, 1.0);
        // Swells fast at first (the exhale), then slowly.
        let grow = 1.0 - (1.0 - k) * (1.0 - k);
        tf.scale = Vec3::splat(SIZE_BIRTH + (SIZE_DEATH - SIZE_BIRTH) * grow);
        if let Some(r) = facing {
            tf.rotation = r;
        }
        match fade_step(puff_alpha(t)) {
            Some(i) if i != puff.step || mat.0 != assets.mats[i] => {
                puff.step = i;
                mat.0 = assets.mats[i].clone();
            }
            Some(_) => {}
            None => {
                // Fully faded: drop the quad from the frame until it expires.
                mat.0 = assets.mats[0].clone();
                tf.scale = Vec3::ZERO;
            }
        }
    }
}

pub(super) fn register(app: &mut App) {
    app.init_resource::<ModernBreathUnits>()
        .init_resource::<BreathClocks>()
        .add_systems(
            Update,
            (emit_breath_puffs, update_breath_puffs)
                .chain()
                // This frame's pose for the mouth point, and before the `$BTH` handler reads the
                // owned set (it runs in the driver chain).
                .after(super::drive_animations)
                .before(super::fire_breath),
        );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_puff_fades_in_then_out_within_its_life() {
        assert_eq!(puff_alpha(0.0), 0.0);
        assert!((puff_alpha(FADE_IN) - 1.0).abs() < 1e-6);
        assert!(puff_alpha(LIFE) < 1e-6);
        assert_eq!(fade_step(0.0), None);
        assert_eq!(fade_step(1.0), Some(FADE_STEPS - 1));
    }

    #[test]
    fn the_unit_hash_spreads() {
        let a = unit_hash(Entity::from_bits(5 | (1 << 32)), 0x51);
        let b = unit_hash(Entity::from_bits(6 | (1 << 32)), 0x51);
        assert!((0.0..1.0).contains(&a) && (0.0..1.0).contains(&b));
        assert_ne!(a, b);
    }
}
