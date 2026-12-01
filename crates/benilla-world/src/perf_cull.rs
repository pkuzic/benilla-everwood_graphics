//! MONKEY (perf P1): the long-view-distance culling lane's settings.
//!
//! | cvar | values | default | env override (wins for the session) | what |
//! |---|---|---|---|---|
//! | `monkeyCullSize` | 0 off / scale 0.25..4 | 1 | `WOW_PERF_CULL_SIZE` | size-scaled fade of doodads above 7 yd ([`crate::model_fade::SizeCullLaw`]) |
//!
//! Off is the previous behaviour exactly. The settings are process atomics written by the cvar
//! bridge (`benilla-app` `monkey_gfx::on_cvar_perf`) and read by the systems that already own the
//! inputs (the size law is published by `apply_model_visibility`, which holds the far clip), so the
//! lane adds no system and no new resource conflict to the schedule.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// `f32::to_bits(1.0)`.
const ONE_BITS: u32 = 0x3f80_0000;

/// `monkeyCullSize` as last written (the env override applied); `u32::MAX` = not yet written.
static CULL_SIZE: AtomicU32 = AtomicU32::new(u32::MAX);

/// `WOW_PERF_*` as a number (`off`/`false` = 0, `on`/`true` = 1).
fn env_f32(var: &str) -> Option<f32> {
    let v = std::env::var(var).ok()?;
    let v = v.trim();
    if v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") {
        return Some(0.0);
    }
    if v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") {
        return Some(1.0);
    }
    v.parse::<f32>().ok()
}

fn env_cull_size() -> Option<f32> {
    static ENV: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| env_f32("WOW_PERF_CULL_SIZE"))
}

/// Clamp a scale to the cvar's range: under 0.25 is off.
fn clamp_scale(v: f32) -> f32 {
    let v = if v.is_finite() { v.clamp(0.0, 4.0) } else { 1.0 };
    if v < 0.25 {
        0.0
    } else {
        v
    }
}

/// A `monkeyCullSize` write; the env override, when set, wins for the session.
pub fn set_cull_size(v: f32) {
    CULL_SIZE.store(clamp_scale(env_cull_size().unwrap_or(v)).to_bits(), Relaxed);
}

/// The live size-cull scale (0 = off): the cvar, else the env override, else 1.
pub fn cull_size() -> f32 {
    if !crate::model_fade::size_cull_compiled_on() {
        return 0.0;
    }
    match CULL_SIZE.load(Relaxed) {
        u32::MAX => clamp_scale(env_cull_size().unwrap_or(f32::from_bits(ONE_BITS))),
        bits => f32::from_bits(bits),
    }
}

/// Publish this frame's size-cull law; called by the entity visibility authority each frame.
pub(crate) fn publish_size_law(farclip: f32) {
    crate::model_fade::SizeCullLaw {
        scale: cull_size(),
        farclip,
    }
    .publish();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scale_clamps_and_small_is_off() {
        assert_eq!(clamp_scale(0.1), 0.0);
        assert_eq!(clamp_scale(0.25), 0.25);
        assert_eq!(clamp_scale(9.0), 4.0);
        assert_eq!(clamp_scale(f32::NAN), 1.0);
    }
}
