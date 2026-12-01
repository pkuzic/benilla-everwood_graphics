//! MONKEY (p0 graphics programme): the cvar bridges of the graphics programme's own settings, each
//! landing on the benilla-world resource its renderer reads. One observer, one arm per cvar;
//! lanes add their rows here rather than to `video.rs`'s reference block.
//!
//! | cvar | values | default | Graphics preset High | resource |
//! |---|---|---|---|---|
//! | `skyDither` | 0 Off / 1 On | 0 | 1 | `benilla_world::ffx_glow::SkyDither` |
//! | `foliageWind` | 0 Off / 1 Grass / 2 Grass + trees | 2 | 2 | `benilla_world::wind::FoliageWind` |
//! | `foliageWindStrength` | 0.25..3 sway gain | 1 | not governed | `benilla_world::wind::FoliageWindStrength` |
//! | `fogModel` | 0 Classic / 1 Modern | 0 | 1 | `benilla_world::lighting::FogModelSetting` |
//! | `rainSurfaces` | 0 Off / 1 On | 1 | 1 | `benilla_world::weather::RainSurfaces` |
//! | `monkeyCullSize` | 0 Off / 0.25..4 | 1 | not governed | `benilla_world::perf_cull` (atomics) |
//! | `monkeyZoneFog` | 0 Off / 1 On | 1 | not governed | `benilla_world::perf_cull` (atomics) |
//! | `monkeyOcclusion` | 0 Off / 1 On | 1 | not governed | `benilla_world::perf_cull` (atomics) |
//! | `atmosphere` | 0 Off / 1 On / 2 Strong | 0 | 1 (Ultra 2) | `benilla_world::lighting::AtmosphereSetting` |

use benilla_world::ffx_glow::SkyDither;
use benilla_world::lighting::FogModelSetting;
use benilla_world::weather::RainSurfaces;
use benilla_world::wind::{FoliageWind, FoliageWindStrength};
use bevy::prelude::*; // MONKEY (wet)

/// The programme's cvar callback, run by `cvars::callbacks::CvarCallbacks` like every row's (the
/// registry's single settings path: a write runs its callback in the call or the frame's sync, so
/// this is not an observer).
pub(crate) fn on_cvar(
    ev: &crate::cvars::CvarChanged,
    mut dither: Mut<'_, SkyDither>,
    mut foliage_wind: Mut<'_, FoliageWind>,
    mut wind_strength: Mut<'_, FoliageWindStrength>, // MONKEY (fix-wind)
    // MONKEY (fog)
    mut fog_model: Mut<'_, FogModelSetting>,
    mut rain: Mut<'_, RainSurfaces>, // MONKEY (wet)
) {
    match ev.key().as_str() {
        "skydither" => {
            let want = ev.num() >= 0.5;
            if dither.0 != want {
                dither.0 = want;
            }
        }
        // MONKEY (wind): numeric tier, live; 0 is the exact no-displacement path.
        "foliagewind" => {
            // Capture-only A/B pin (MONKEY reviewfix-a: gated like `capture_daylight` — dev
            // build AND `WOW_CAPTURE`). Player runs obey the live CVar exactly.
            let requested = foliage_wind_pin()
                .map(f32::from)
                .unwrap_or_else(|| ev.num());
            let want = requested.clamp(0.0, 2.0) as u8;
            if foliage_wind.0 != want {
                foliage_wind.0 = want;
            }
        }
        // MONKEY (fix-wind): the sway gain, live, clamped to the slider's 0.25..3.
        "foliagewindstrength" => {
            let want = FoliageWindStrength::from_cvar(ev.num());
            if *wind_strength != want {
                *wind_strength = want;
            }
        }
        // MONKEY (fog): `WOW_FOGMODEL` still wins for the session (captures).
        "fogmodel" => fog_model.set_from_cvar(ev.num()),
        // MONKEY (wet): wet surfaces + rain ripples.
        "rainsurfaces" => {
            let want = ev.num() >= 0.5;
            if rain.0 != want {
                rain.0 = want;
            }
        }
        _ => {}
    }
}

/// GFX (forever): the WoW Forever look rows. `atmosphere`: haze + sun in-scatter on top of the
/// Modern fog; `WOW_ATMOSPHERE` still wins for the session (captures).
pub(crate) fn on_cvar_forever(
    ev: &crate::cvars::CvarChanged,
    mut atmosphere: Mut<'_, benilla_world::lighting::AtmosphereSetting>,
) {
    if ev.key().as_str() == "atmosphere" {
        atmosphere.set_from_cvar(ev.num());
    }
}

/// MONKEY (perf P1): the long-view cull rows (`benilla_world::perf_cull`); each env override
/// (`WOW_PERF_*`) still wins for the session.
pub(crate) fn on_cvar_perf(ev: &crate::cvars::CvarChanged) {
    match ev.key().as_str() {
        "monkeycullsize" => benilla_world::perf_cull::set_cull_size(ev.num()),
        "monkeyzonefog" => benilla_world::perf_cull::set_zone_fog(ev.num()),
        "monkeyocclusion" => benilla_world::perf_cull::set_occlusion(ev.num()),
        _ => {}
    }
}

/// MONKEY (reviewfix-a): the `WOW_FOLIAGE_WIND` capture pin, only in a dev build under `WOW_CAPTURE`.
fn foliage_wind_pin() -> Option<u8> {
    if !crate::run_mode::dev_affordances() {
        return None;
    }
    FoliageWind::capture_override()
}

/// Registers the programme's cvar bridges. Must be added before `CvarPlugin` so the saved values
/// applied at Startup reach it (the edge `game_plugins.rs` documents for every knob plugin).
pub(crate) struct MonkeyGfxPlugin;

impl Plugin for MonkeyGfxPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SkyDither>()
            // MONKEY (reviewfix-a): the resource is seeded here so a player build never takes the
            // capture pin (the world plugin's `init_resource` keeps whatever is already present).
            .insert_resource(FoliageWind(
                foliage_wind_pin().unwrap_or(FoliageWind::REGISTERED),
            ))
            .init_resource::<FoliageWindStrength>() // MONKEY (fix-wind)
            .init_resource::<FogModelSetting>()
            .init_resource::<benilla_world::lighting::AtmosphereSetting>() // GFX (forever)
            .init_resource::<RainSurfaces>(); // MONKEY (wet)
    }
}
