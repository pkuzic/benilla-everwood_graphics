//! MONKEY (post): optional world-camera effects ahead of FFXGlow's gamma clamp.

mod bloom;
// MONKEY (visualfix): crate-visible for `rendered_minute` (volumetric fog).
pub(crate) mod grading;
mod rain_lens; // MONKEY (storms)
mod snow_overlay; // MONKEY (blizzard)
mod sun_shafts;

pub(crate) struct PostPlugin;

impl bevy::prelude::Plugin for PostPlugin {
    fn build(&self, app: &mut bevy::prelude::App) {
        app.add_plugins(bloom::BloomPlugin);
        app.add_plugins(grading::GradingPlugin);
        app.add_plugins(sun_shafts::SunShaftsPlugin);
        app.add_plugins(snow_overlay::SnowOverlayPlugin); // MONKEY (blizzard)
        app.add_plugins(rain_lens::RainLensPlugin); // MONKEY (storms), after the snow pass it orders on
    }
}
