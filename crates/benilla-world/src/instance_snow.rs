// MONKEY (snow body): per-rig snow load on the six body-local sides (a game-side feeder fills it;
// none in this build, so every row is zero). One `vec2<u32>` a slot in `wow_light` (`rig_snow`): x packs
// front | back << 8 | left << 16 | right << 24, y packs top | bottom << 8, each 0..255. A zero row
// is inert: `wow_model.wgsl` skips the whole snow-body blend, so a snowless unit is bit-identical.
use std::sync::Arc;

use bevy::prelude::*;
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::renderer::RenderQueue;
use bevy::render::{Render, RenderApp, RenderSystems};

use crate::mesh_tag::MAX_RIG_SLOTS;
use crate::rig_palette::RigPaletteMirrors;

// MONKEY (snow body): after the surface rows, before the runtime palette tail.
pub(crate) fn region_offset() -> u64 {
    crate::instance_surface::region_offset() + crate::instance_surface::region_bytes()
}

pub(crate) fn region_bytes() -> u64 {
    MAX_RIG_SLOTS as u64 * 8
}

/// MONKEY (snow body): the per-slot packed side loads, shared with the render world.
#[derive(Resource, Clone, ExtractResource)]
pub struct InstanceSnowParams {
    slots: Arc<Vec<[u32; 2]>>,
    generation: u64,
}

impl Default for InstanceSnowParams {
    fn default() -> Self {
        Self {
            slots: Arc::new(vec![[0; 2]; MAX_RIG_SLOTS]),
            generation: 0,
        }
    }
}

/// Pack six 0..255 side loads (front, back, left, right, top, bottom) into the shader's row.
pub fn pack_sides(s: [u8; 6]) -> [u32; 2] {
    [
        u32::from(s[0]) | u32::from(s[1]) << 8 | u32::from(s[2]) << 16 | u32::from(s[3]) << 24,
        u32::from(s[4]) | u32::from(s[5]) << 8,
    ]
}

impl InstanceSnowParams {
    /// Set a live rig slot's six side loads; slot 0 (no rig) and out-of-range slots are ignored.
    pub fn set(&mut self, slot: u16, sides: [u8; 6]) {
        let i = slot as usize;
        if i == 0 || i >= MAX_RIG_SLOTS {
            return;
        }
        let row = pack_sides(sides);
        if self.slots[i] != row {
            Arc::make_mut(&mut self.slots)[i] = row;
            self.generation = self.generation.wrapping_add(1);
        }
    }

    pub fn clear(&mut self, slot: u16) {
        self.set(slot, [0; 6]);
    }

    pub fn get(&self, slot: u16) -> [u32; 2] {
        self.slots.get(slot as usize).copied().unwrap_or([0; 2])
    }
}

fn upload_instance_snow(
    queue: Res<RenderQueue>,
    shared: Option<Res<crate::lighting::SharedLightBuffer>>,
    mirrors: Option<Res<RigPaletteMirrors>>,
    snow: Res<InstanceSnowParams>,
    mut last: Local<Vec<(bevy::render::render_resource::BufferId, u64)>>,
) {
    let targets: Vec<_> = shared
        .iter()
        .map(|s| &s.0)
        .chain(mirrors.iter().flat_map(|m| m.0.values()))
        .collect();
    last.retain(|(id, _)| targets.iter().any(|b| b.id() == *id));
    for buffer in targets {
        let stamp = (buffer.id(), snow.generation);
        if last.contains(&stamp) {
            continue;
        }
        queue.write_buffer(
            buffer,
            region_offset(),
            bytemuck::cast_slice(snow.slots.as_slice()),
        );
        last.retain(|(id, _)| *id != buffer.id());
        last.push(stamp);
    }
}

pub(crate) fn plugin(app: &mut App) {
    app.init_resource::<InstanceSnowParams>()
        .add_plugins(ExtractResourcePlugin::<InstanceSnowParams>::default());
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render.add_systems(
            Render,
            upload_instance_snow.in_set(RenderSystems::PrepareResources),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_is_inert_and_slot_zero_is_ignored() {
        let mut snow = InstanceSnowParams::default();
        snow.set(0, [255; 6]);
        snow.clear(5);
        assert_eq!(snow.generation, 0);
        snow.set(5, [1, 2, 3, 4, 5, 6]);
        assert_eq!(snow.get(5), [0x0403_0201, 0x0605]);
        snow.clear(5);
        assert_eq!(snow.get(5), [0, 0]);
        assert_eq!(snow.generation, 2);
    }

    // The Rust region order must match `WowLight`'s declaration order in the shader.
    #[test]
    fn the_shader_declares_the_snow_rows_between_surface_and_palettes() {
        let src = include_str!("../../benilla-assets/src/shaders/wow_model.wgsl");
        let surface = src
            .find("rig_surface: array<vec4<f32>, 2048>,")
            .expect("surface table");
        let snow = src
            .find("rig_snow: array<vec2<u32>, 2048>,")
            .expect("snow table");
        let palettes = src
            .find("palettes: array<vec4<f32>>,")
            .expect("palette tail");
        assert!(surface < snow && snow < palettes);
        assert_eq!(region_offset() % 16, 0);
        assert_eq!(region_bytes() % 16, 0, "the palette tail stays 16-byte aligned");
    }
}
