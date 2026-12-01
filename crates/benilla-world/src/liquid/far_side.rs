//! MONKEY (water W2): translucent models on the far side of Enhanced water.
//!
//! The reference draws a model's transparents on the eye's far side of the water plane BEFORE
//! the water pass and lets the translucent water paint over them (`straddle`,
//! `sky_order::FAR_SIDE_BIAS`). Classic still does exactly that. Enhanced water does not blend over
//! the framebuffer: it shows the frame it refracts through (`scene_depth`'s colour copy, taken
//! after the opaque pass), and is opaque past half a yard of water. So a translucent unit - one
//! fading in or out, a stealth-like alpha - lost everything under the surface: the wader's legs,
//! the whole body of a submerged swimmer.
//!
//! Fix, Enhanced only (Classic draws, sorts and uploads exactly as before):
//! - **Order.** In the render world, after the transparent phase is queued and before it is
//!   sorted, every far-side model draw ([`FarSideOfWater`] batches and the straddle split's far
//!   twins) is lifted from the far rung to [`AFTER_WATER_SHIFT`] higher: after the water and its
//!   foam, still before every near-side transparent. Nothing is drawn twice.
//! - **Composite.** The far copy then shades itself as seen through the water
//!   (`wow_model.wgsl`, `WOW_WATER_CLIP`): the stretch of its view ray under the water plane
//!   absorbs it with Forever's lake sigma and adds the water's in-scatter, and the surface's
//!   Fresnel reflection takes its share of the alpha. The switch is the `.x` of rig slot 0's
//!   `straddle::WaterClips` word (slot 0 is never written and its side stays 0, so nothing clips
//!   by it), set here after the clip upload while Enhanced water is in view and cleared once when
//!   it leaves; the plane is the instance's own word.

use std::collections::HashSet;

use bevy::core_pipeline::core_3d::Transparent3d;
use bevy::prelude::*;
use bevy::render::render_phase::{sort_phase_system, ViewSortedRenderPhases};
use bevy::render::renderer::RenderQueue;
use bevy::render::sync_world::MainEntity;
use bevy::render::{Extract, ExtractSchedule, Render, RenderSystems};

use crate::model_render::FarSideOfWater;
use crate::straddle::StraddleTwinOf;

/// How far a far-side draw is lifted in the transparent sort: from the far rung
/// (`FAR_SIDE_BIAS` -4e4, plus a view-z of at most -3e3) to between the foam rung (-1e4 and
/// below) and the near-side transparents (-3e3 and above).
pub(crate) const AFTER_WATER_SHIFT: f32 = 3.35e4;

/// The window a far-side draw's sort distance lies in (the rung, its view-z, its batch slot).
const FAR_RUNG: std::ops::Range<f32> = -4.5e4..-3.5e4;

/// The switch: slot 0's plane lane, the first `f32` of the clip region.
fn composite_switch_offset() -> u64 {
    crate::straddle::region_offset()
}

/// Render world: the main entities drawn on the far side this frame.
#[derive(Resource, Default)]
struct FarSideDraws(HashSet<MainEntity>);

pub(super) fn register_render(render_app: &mut SubApp) {
    render_app
        .init_resource::<FarSideDraws>()
        .add_systems(ExtractSchedule, extract_far_side_draws)
        .add_systems(
            Render,
            (
                defer_far_side_past_water
                    .in_set(RenderSystems::PhaseSort)
                    .before(sort_phase_system::<Transparent3d>),
                flag_composite
                    .in_set(RenderSystems::PrepareResources)
                    .after(crate::straddle::ClipUpload),
            ),
        );
}

fn extract_far_side_draws(
    mut draws: ResMut<FarSideDraws>,
    far: Extract<Query<Entity, Or<(With<FarSideOfWater>, With<StraddleTwinOf>)>>>,
) {
    draws.0.clear();
    draws.0.extend(far.iter().map(MainEntity::from));
}

/// `WOW_WATER_FAR_SIDE=0` turns the fix off (dev A/B: the old order, the old invisible legs).
fn disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("WOW_WATER_FAR_SIDE").as_deref() == Ok("0"))
}

/// The sort lift; a pure function of the draw's distance.
pub(crate) fn lifted(distance: f32) -> f32 {
    if FAR_RUNG.contains(&distance) {
        distance + AFTER_WATER_SHIFT
    } else {
        distance
    }
}

fn defer_far_side_past_water(
    source: Option<Res<super::scene_depth::DepthSource>>,
    draws: Res<FarSideDraws>,
    mut phases: ResMut<ViewSortedRenderPhases<Transparent3d>>,
) {
    if disabled() || !source.is_some_and(|s| s.active) || draws.0.is_empty() {
        return;
    }
    for phase in phases.values_mut() {
        for item in phase.items.iter_mut() {
            if draws.0.contains(&item.entity.1) {
                item.distance = lifted(item.distance);
            }
        }
    }
}

fn flag_composite(
    source: Option<Res<super::scene_depth::DepthSource>>,
    queue: Res<RenderQueue>,
    buffer: Option<Res<crate::lighting::SharedLightBuffer>>,
    mut was: Local<bool>,
) {
    let Some(buffer) = buffer else { return };
    let active = !disabled() && source.is_some_and(|s| s.active);
    // Every active frame (a clip upload rewrites slot 0 with zeros); once on the way out. Classic
    // never writes.
    if active || *was {
        let v: f32 = if active { 1.0 } else { 0.0 };
        queue.write_buffer(&buffer.0, composite_switch_offset(), bytemuck::bytes_of(&v));
    }
    *was = active;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lift_lands_between_the_foam_and_the_near_side() {
        let foam_top = crate::sky_order::FOAM_BIAS; // a foam draw at view-z 0
        let near_floor = crate::sky_order::WORLD_VIEW_Z_FLOOR; // a near draw at the far plane
        for view_z in [0.0, -1.0, -1500.0, -3000.0] {
            for slot in [0.0, -0.99, -0.5] {
                let far = crate::sky_order::FAR_SIDE_BIAS + view_z + slot;
                assert!(FAR_RUNG.contains(&far));
                let up = lifted(far);
                assert!(up > foam_top, "{up} must draw after the foam");
                assert!(up < near_floor, "{up} must draw before the near side");
            }
        }
        // Nothing outside the rung moves: water, foam, near-side, the ground decals' rungs.
        for d in [-2.0e4, -1.0e4, -10.0, 0.0, -5.0e4, -4.8e4] {
            assert_eq!(lifted(d), d);
        }
    }

    #[test]
    fn the_switch_is_slot_zero_which_never_clips() {
        // Slot 0 is never written by the band, so its side stays 0 and its plane lane is free.
        let mut clips = crate::straddle::WaterClips::default();
        clips.set(0, [5.0, 1.0]);
        assert_eq!(clips.word(0), crate::straddle::NO_CLIP);
        assert!(crate::straddle::keeps([1.0, 0.0], -100.0, true));
    }
}
