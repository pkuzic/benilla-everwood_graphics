# benilla-water

An optional enhanced water renderer for [benilla](https://github.com/samwhosung/benilla), the Rust +
Bevy reimplementation of the 1.12.1 client. It needs no data changes: everything is derived from
what a 1.12 install already carries (MCLQ liquid depth and MLIQ opacity bytes, their liquid grids, the
`Light.dbc` water and sky rows, the opaque scene depth).

It is a **module on top of the reference water, not a replacement for it**. The reference path
(`Classic`) is untouched and stays byte-identical to upstream; the enhanced path only runs when the
player picks it, and every part of it can be switched off.

## Credits

- **Original project: [WarcraftXL](https://github.com/WarcraftXL)** — the `wxl-experimental-water`
  3.3.5a client extension.
- **Author: iThorgrim.**

The WarcraftXL water module is the design reference for this one, and its author has given
permission to reuse its code here on the condition that the author and the original project are
named. This section is that attribution; it must travel with the module (this file, and the
`enhanced_water.wgsl` header) wherever the module is copied or shared.

Rule for contributors: a file that ports code or a technique from WarcraftXL says so in its header
(`Ported from WarcraftXL (https://github.com/WarcraftXL) by iThorgrim — module <module>, <source
files>.`; blocks inside a file keep their `Portions derived from WarcraftXL ...` line), the
technique is listed in the table below, and the file is listed in
[`THIRD-PARTY.md`](THIRD-PARTY.md), the one table of every WarcraftXL-derived file across the
fork. Do not remove any of them.

| Technique | Status here | From WarcraftXL |
|---|---|---|
| Visual-only wave riding for swimmers (authoritative position never moves) | shipped (`water_fx/bob.rs`) | same principle as `world/Ride.cpp`, implemented independently |
| Shore surf limited by the TERRAIN column, so objects in the water never foam | shipped (authored depth gate, `on_bed`) | principle from `sea/Shore.hpp` |
| Per-channel extinction + scene-copy refraction | shipped (`enhanced_water.wgsl` DEPTH LOOK; bent samples landing on anything in front of the water are refused via the scene depth) | ported from `shaders/Surface.ps.hlsl`, `render/Refraction.cpp` |
| Caustics, two layers at incommensurate scales/rates | REMOVED 2026-11-09 (the Forever model has none) | was ported from `shaders/Surface.ps.hlsl`, `render/Noise.cpp` |
| Screen-space reflection of the scenery | dev-only since 2026-11-09 (`WOW_WATER_REFLECT=1` as the planar mirror's fallback, `=2` alone; the default reflects the sky only): the planar mirror's fallback for water at another height than the mirror plane (a bisected march against the scene depth, not WXL's single probe; a bisected hit still deep behind the depth is a ray passing behind an occluder and marches on) | principle from `shaders/Surface.ps.hlsl` |
| Gerstner trains + breaker index, crest-fold foam | planned | `sea/Spectrum.*`, `sea/Shore.hpp`, `shaders/Wave.hlsli` |
| Specular lobe widened by the normal's screen derivative, distance glints | shipped / planned | `shaders/Surface.ps.hlsl` |

## Forever's composite (W3, 2026-11-13)

The Enhanced surface is WoW Forever's fullscreen water pass ported term by term
(its static resource map, sections 1.4 and 3), in linear space, per liquid type: a
table of Forever's `LiquidTypePBRWater` rows (`WATER_TYPES` in `enhanced_water.wgsl`, picked by
`water_pick_type`: sea 1250, WMO 1290, authored current 1288, still inland 1240). The old ad-hoc
terms (second glint lobe, sun clamp, sheen floor, shallow tint, ripple swing, SCATTER_*/SIGMA_*) are
gone. Live tuning: set `WOW_WATER_TUNE` to a `key = value` file (`sun_gain`, `glint_scale`,
`sun_disk_deg`, `env_gain`, `sigma_gain`, `scatter_gain`, `foam_gain`, `refl_ssr`, `exposure`,
`sky_gain`, `rough_gain`, `type_override`); it is re-read within a second of a change.

## What it does

| Lane | What you see | Main switch |
|---|---|---|
| Quality tiers | `Classic` = the reference water, `Enhanced`, `High` (= Enhanced + scenery reflections) | Video options → Water Quality, cvar `waterQuality`, env `WOW_WATER=0\|1\|2` |
| Planar reflections | OFF by default since 2026-11-09 (Forever reflects the sky only; `WOW_WATER_REFLECT=1` brings it back). High only: the scene drawn a second time from the eye mirrored in the water plane the view looks at (half resolution, clipped at the plane by an oblique near plane, no water, no sun shadow cascades), so docks reflect their undersides and anything above the frame reflects; water at another height falls back to the screen-space march. About +1 ms CPU per frame, GPU about even (the march is skipped where the mirror covers). It REPLACES screen-space reflections on High; there is no player option | dev env `WOW_WATER_REFLECT=0\|1\|2` (0 sky only, the default; 1 planar + screen-space fallback; 2 screen-space only) |
| Waves (2026-11-09) | live FFT wave layers, WoW Forever's spectrum (`liquid/fft.rs`, see "Forever model"); the two long analytic swell bands still move ocean vertices (the CPU mirror contract) | tier |
| Open-sea whitecaps | foam born on the FFT layers' folds (Jacobian accumulation) drawn with the painted low/mid/high masks (2026-11-09; `whitecap_fold` removed) | tier |
| Near mesh refinement | High builds a transient 4x liquid lattice within 64 yd, with an 80 yd release ring | tier |
| Ocean / inland profiles | the sea and lakes/rivers have their own colour, energy and reflectivity | tier |
| WMO pools | exterior canals use a calm drifting profile with outdoor glints; interiors use their authored MOMT colour and room-fog reflection | tier |
| Depth look | light fades per channel over the real path through the water; the bed is seen through it, bent by the waves (no caustics since 2026-11-09) | tier |
| Reflection and glints | sky-only reflection from the zone's sky rows through EnvBRDFApprox at the variance roughness; GGX sun / moon glints on the wave normal; point-light glints | tier |
| Beach surf | a travelling wave front, a lace of foam that dissolves behind it, a swash sheet on the sand | tier |
| Swimmers | wake foam, treading rings and a visual-only bob with the swell | tier |
| Lava glow | magma surfaces emit warm point lights through the lighting module | Advanced Graphics → Lava Glow, `lavaLightGain` |
| Lava HDR | magma partially resists distance fog and feeds the screen-space halo | Advanced Graphics → Bloom, `bloom` (Off/Low/High) |

| Forever look (2026-11-08, SUPERSEDED 2026-11-09 by the "Forever model" below) | tuned toward WoW Forever: clearer shallows under a brown-green tint deepening into a dark, slightly desaturated blue-teal lake body; a low, long swell band that streaks the sky reflection across calm lakes; broken golden facet glints (`glint_facets`, strongest at a low sun); more medium-band chop and a teal lean on the open sea; a thin lace ring on the exact waterline instead of a white stripe; a longer translucent edge film over wet ground | tier |
| Authored river flow | the current authored in the MCLQ `SWFlowv` slots (the MCLQ flow-slot contract, Noggit Cinder) carries the FFT wave layers and the foam masks downstream with a two-phase flow map (2026-11-09: no streaks), and churns white water at rocks and banks, at surface steps and in turbulent runs. Stock tiles (2026-11-10, lane W1): every river and stream of Azeroth and Kalimdor flows by WoW Forever's own per-tile flow maps (feature `forever-flow`, data not included here, see "Stock current" below); lakes and ponds stay still; the open sea drifts gently with the wind | tier; dev env `WOW_FLOW_DEBUG` |
| Floating leaves (2026-11-09) | leaves fall from leafy trees whose canopy overhangs water, land, lie flat, drift downstream with the current (`LiquidFlowField::flow_at`), wander and turn slowly on still water, and fade after 20-40 s or when carried against a bank (`liquid/leaves.rs`, at most 256, drawn as flat lit quads in the effect stream with a procedural leaf atlas) | Enhanced / High only; env `WOW_NO_LEAVES`, census `WOW_LEAVES_LOG=1` |

Rivers have NO derived current (one was tried and removed at the owner's request): water flows only
where a tile carries authored MCLQ flow records. Data path: `benilla-formats` `liquid_flow.rs` (parse
and the contract's weighting) -> `LiquidMesh::flow` -> `liquid/flow.rs` (`LiquidFlowField`, a
per-chunk point table; each ADT water vertex takes the points of the union of the 3x3 chunk
neighbourhoods it lies in, so the field is continuous across chunk borders, and border chunks are
re-evaluated when a neighbour tile streams in) -> the coarse mesh's TANGENT attribute
`(flow.x, flow.z, turbulence, 1)` in Bevy XZ yd/s, only on surfaces whose field is non-zero (stock
data keeps its exact meshes and pipelines) -> `liquid.wgsl` (`VERTEX_TANGENTS`) ->
`WaterFragment.flow` -> `flow_phases` (two copies of the FFT layers and of the foam masks half a
`FLOW_PERIOD` apart, triangle-weighted, each restarting at a hashed offset). WMO liquid has zero flow. Any system
reads the same field on the CPU with the resource method
`LiquidFlowField::flow_at(wow_xy) -> (Vec2 yd/s in WoW XY, turbulence)`.

Known limit, from the contract itself: the weights are normalised by their sum, so at the outer edge
of a lone point's radius the speed drops from full to zero over one liquid cell (4.2 yd), not
smoothly. The High near lattice is rebuilt when a surface's field changes.

Streak look: REMOVED 2026-11-09. The owner called the flow streaks "weird lines" (they were
`FOAM_STREAK` noise stretched 14:1 and snapped to four `FLOW_AXES`, which read as diagonal dashes).
`FOAM_STREAK`, `FLOW_AXES`, `flow_phase`/`water_flow` and the streak noise are deleted; the current
now shows as the wave field and the painted foam travelling with it (see "Forever model").

Floating leaves: trees are collected from the M2 placements every 2 s (wall clock, so a capture's
held game clock still finds them) within 120 yd of the camera, classified by file name
(`leaf_tree_path`: "tree" without dead/burnt/stump/log/palm/...), and kept when water lies under a
9 yd x scale canopy. Spawn rate 0.8/s per water tree, capped at 6/s; a fresh view (or a teleport)
prewarms 30 s so the water already carries leaves. Falling 0.8-1.4 yd/s on a fluttering, tumbling
line from 3-10 yd above the water; afloat they take 0.92 of the current plus a 0.06 yd/s wander
and bob 0.025 yd. Limits: no wind drift while falling; no ocean swell ride (a private sine bob);
outdoor ADT liquid only (no WMO pools); no tree's own M2 particles are involved (1.12's trees carry
no leaf emitters); a leaf is drawn after the water at the foam rung, so it is not refracted or
reflected. Classic stays byte-identical, with two traps found on the way: `WOW_WATER` reaches
`WaterQuality` only in `Last` (the video bridge re-writes the setting in `Update`), so the leaves read
the override themselves; and the module must stay ONE `Update` system (+ one `PostUpdate` push) -
a second `Update` system, even one that returns at once on Classic, re-ordered the schedule enough to
change the Classic `water-noon` frame (measured with per-system registration masks).


### Stock current (2026-11-10, lane W1)

`LiquidFlowField` answers, per vertex and in `flow_at`: the authored MCLQ points of the chunk
neighbourhood if there are any (Noggit wins), else WoW Forever's flow map for that ADT tile, else -
for a chunk that holds an ocean surface - the sea drift, else still.

- **Forever maps.** `world/liquidflow/{azeroth,kalimdor}/<map>_X_Y.blp` from the wowf 1.60.1.70862
  CASC, 256x256 RG, 128 = still. Forever's vertex shader (7552022) decodes `v = c * 1.99219 - 1` and
  samples the waves at `p + frac(t) (G*99.6094 - 50, 50 - R*99.6094)` (WoW x, y), so the water moves
  `50 (-vG, +vR)` yd per flow cycle; texel row 0 = the tile's north edge, column 0 its west edge (the
  ADT lattice). Verified against the 1.12 MCLQ water with the dump example `liquid_tile_dump`: the
  moving texels lie on 1.12 wet cells 76 % of the time in this orientation (the seven other
  dihedral orientations 10-21 %), and the decoded motion runs DOWNHILL on the 1.12 surface (sign
  agreement +0.75; the opposite sign -0.75). Forever paints lakes and ponds 128, so they are still,
  as Crystal Lake by Goldshire. 142 maps, 119 with any current (66 Azeroth, 53 Kalimdor), 0.48 MB
  as grey+alpha PNGs in one blob, `benilla-assets/data/forever_flow/forever_flow.bin` (feature
  `forever-flow`, NOT distributed in this repository: here the feature is off and only authored
  MCLQ currents and the sea drift move the water; see `src/forever_flow.rs`). The terrain
  streamer seats a `ForeverFlowSource` per streamed tile; it leaves with the tile.
- **Speed.** The cycle rate is a runtime constant not in the data: `FOREVER_FLOW_CYCLE_S` = 10 s
  puts the Elwynn and Barrens streams at 0.8-1.6 yd/s. Turbulence is Forever's own `|v| / sqrt 2`.
- **Sea.** Forever has no current on its ocean (no maps, no flow on the ocean types); the open sea
  here drifts `OCEAN_DRIFT_SPEED` 0.35 yd/s along the wave field's wind (`FFT_WIND_DIR`), turbulence
  0.1, on every chunk with an ocean surface (`LiquidFlowOcean`). Lakes never drift.
- The shader and the leaves read this one field.

Debug: `WOW_FLOW_DEBUG="x,y,dx,dy,speed,radius[,turbulence]"` (WoW world coordinates and direction,
yd/s, yd; turbulence defaults to 0.3) injects one flow point every vertex sees. For the Elwynn river
scenes: `WOW_FLOW_DEBUG="-9500,-433,0,1,2.5,80"`.

## Forever model (2026-11-09)

The owner's verdict on the 2026-11-08 look was "still doesn't quite look like WoW Forever", and the
flow streaks read as "weird lines". WoW Forever's water was then reverse engineered (technique only:
`G:\mangos\disposable\forever_water_re\FINDINGS.md`, wowf 1.60.1.70862 shaders and DB2s) and the
Enhanced / High surface rebuilt on it. Everything below is published technique (Tessendorf FFT
waves, the Phillips spectrum, two-phase flow maps, Beer-Lambert absorption with Henyey-Greenstein
in-scatter, Karis' EnvBRDFApprox, GGX); the one Blizzard asset is the foam art (see Provenance).

| Part | Forever | Ours |
|---|---|---|
| Waves | live FFT, 2-4 layers per liquid type from FFTTile | live FFT on the CPU (`liquid/fft.rs`), N = 64, 7 layers: lakes/rivers FFTTile 20, 24, 122 (L 32/64/16 yd), the sea 96, 45, 44, 46 (L 32/256/128/512 yd); Enhanced draws 2 lake / 3 sea layers, High one more |
| Spectrum | `A/k^4 exp(-1/(k Lw)^2) |k.w|^exp`, x0.07 against the wind, `exp(-k^2/8)` | the same, `Lw = V^2/9.81`, `omega = sqrt(9.81 k)`, wind bearing `WATER_WIND_DIR`; one constant `SPECTRUM_SCALE` 1.71e-4 maps Forever's `A` to yards (lakes RMS slope 0.08, the sea 0.16 from Forever's own numbers) |
| Foam source | Jacobian fold accumulation per layer, two (bias, injection, decay) sets | the same per texel, `f += inj (1-f) max(bias+1-J,0) dt - decay f dt`; fold gain (chop) `CHOP_LAKE` 1.2 / `CHOP_OCEAN` 4.0 (not recovered; set for a few % cover) |
| Normal / roughness | `normalize(-sx, -sz, 1)` summed; roughness `(0.5 var)^0.25`, 0.8 under foam | the same; the variance is the mip-filtered `E[s^2] - E[s]^2` of each layer over the pixel footprint plus the screen-space normal variance |
| Depth | `amp = saturate(tanh(2 d 2pi/L)(1-800/L^2) + 800/L^2)` | the same (`fft_depth_amp`), replacing the old shoaling of the detail waves |
| Flow | 256^2 RG flow map per tile, two-phase `frac(t)`, `frac(t+0.5)`; advects waves and foam UVs; amplitude x (1 + speed gain) | Forever's own flow maps (2026-11-10), or the authored MCLQ flow where a chunk has it, per vertex (`LiquidFlowField`, TANGENT); two copies of the wave layers and of the foam masks, `FLOW_PERIOD` 2 s, hashed restart offsets; amplitude x (1 + 0.30 speed)(1 + 0.5 turbulence). No streaks |
| Foam look | six painted 1024^2 masks; low/mid/high by `f^0.5/1.5/4.5`; rim by shore distance; depth foam `smoothstep((sqrt(d)-0.22)*3.03)`; UV `world*tiling + slope*0.001`, scroll (-0.04,-0.03) | the six masks (512^2) shown through coverages (`foam_cover`: the cover raises a threshold through the painted values, so thin cover keeps only lace); tiles `FOAM_TILE_YD` 15/12/10/7.5/6/9 yd; FFT foam `FOAM_FFT` 0.85; inland rim `FOAM_RIM_INLAND` 0.42 over 0.55 yd; depth foam `FOAM_DEPTH` 0.38; the sea's surf train (crest, swash, lip ring) now draws the rim and depth masks; river white water `FOAM_RIVER` 0.70 + a faint drift lace `FOAM_RIVER_DRIFT` 0.16 |
| Colour | `T = exp(-thickness sigma)`, Atlas in-scatter + HG sun | `SIGMA_LAKE` 1/(20, 18, 16), `SIGMA_OCEAN` 1/(5, 12, 20) per yd, Forever's own (2026-11-10, lane W1; the 4-6 yd scaled set 0.24/0.18/0.15 painted a wader's legs out), over the ray path to the pixel's OWN depth, never the clutter ring's far tap (the legs root cause, "Legs in shallows" below); in-scatter LiquidType colours (lake sun/sky/deep #5fb7d4/#9bbfec/#71b2dc, sea #b3dbc6/#48aab0/#336d7c) x ambient `SCATTER_AMBIENT` 0.42 (30 % sky-tinted) + sun `SCATTER_SUN` 0.20 + HG g 0.6 `SCATTER_HG_GAIN` 0.30 + the zenith sky row x the sky-lit colour `SCATTER_SKYLIGHT` 0.22 (a dusk sea went near black without it); 20 % of the zone's Light.dbc deep row |
| Reflection | sky cubemap only, R above the horizon, EnvBRDFApprox, F0 0.02 | the zone's sky rows only (`water_sky`), R clamped to y >= 0.03, blurred toward mid-sky by the roughness, EnvBRDFApprox F0 0.02 |
| Sun | small LUT | GGX at the variance roughness (>= 0.09) on the wave normal, x`SUN_SPEC_GAIN` 5, capped at `SUN_SPEC_MAX` 2.5 (B024), dimmed under foam |
| Refraction | `0.005 slope min(50, thickness)`, fallback in front | the same, with the B025 own-column and same-surface guards kept |
| Shore fade | last 0.5 yd | `saturate(2 thickness)` over the pixel's own column |
| Caustics | none | removed |

### Legs in shallows (2026-11-10, lane W1)

Owner screenshot: a character in a shallow Northshire stream, nothing of the body below the
surface, the water opaque grey. Cause: the bed-clutter ring (`far_depth`, nine taps up to ~1.3 %
of the view height out) takes the FARTHEST depth so a reed grows no contact foam - but a wader's leg
is a few pixels wide too, so its pixels took the bed BEHIND the leg, many yards on across a stream
seen at a slant, and the leg was absorbed over that whole path (at the old 4-6 yd sigma: gone) and
painted over with the body colour. Fix: absorption and the shore fade run over the pixel's own
column (`own_thickness`, the light from a leg crosses only the water in front of it), the ring
keeps only the foam/contact decisions; and the sigma is Forever's again. Capture `water-legs` /
`water-legs-top` (a human wading the Elwynn river) and `name-water` with `WOW_NAME_WATER_DZ=-0.9`
show it. A translucent model's below-water copy (straddle split) was still drawn after the refraction
copy and so not seen through the water - fixed by lane W2, "Lane W2" below.

Gone: `FOAM_STREAK`, `FLOW_AXES` and the streak noise; the lake streak band; `glint_facets`; the
caustic web; the procedural surf lace (`foam_noise` ridges) and the open-sea `whitecap_fold`; the far
normal flattening; the inland reflectivity cap 0.55.

**Choice: CPU FFT.** The brief allowed a WGSL compute FFT or baked looping layers. The CPU wins
here: 7 layers x 3 packed complex 64^2 transforms a frame (slope `sx + i sz`, `Dxx + i Dzz`,
`Dxz + i h`) split over the compute pool, no render-graph node or pipeline that only fails at run
time, deterministic captures (a frozen clock computes once, after a 6 s foam warm-up), and every
line unit-tested. The bytes (`Rgba16Float`, full mip chain, ~300 KB) go into ONE fixed array
texture (`WaterFftImage`, binding 108) by `RenderQueue::write_texture` in the render world, so the
material bind groups never change. It runs only while enhanced water is in view.

**Reflections.** `WaterReflections` now defaults to 0 = sky only. `WOW_WATER_REFLECT=1` brings
back the planar mirror (with the screen-space march as its fallback), `=2` the march alone; both
High only, dev switches, published to the shader as `WaterParams.mirror.w`. The mirror camera stays
inactive at 0, so High no longer pays its ~1 ms.

**Foam data.** The layout is WoW Forever's six painted masks
(`xtextures/12_water/elwynn/12fx_water_elwynn_foam_{high,mid,low,rim,depth,river}`, credited in
`THIRD-PARTY.md`). This repository ships no foam art: `benilla-assets`' `forever-foam` feature is
off and `src/forever_foam.rs` generates procedural stand-ins of the same layout, so the water
works without any extra data.

Cost (2026-11-09, i5-9600KF / RTX 3070, 1600x900): the CPU FFT is 0.75 ms a frame across the
compute pool (`fft::tests::fft_cost`, ignored; it runs only while enhanced water is in view, and a
frozen capture clock computes it once). Whole frame on `water-lake` (High, `WOW_FPS_PROBE=300`):
6.77 ms mean before, 5.71 ms after - the planar mirror camera no longer runs by default, which more
than pays for the extra texture taps.

Knobs live at the top of the FFT / foam / colour blocks in `enhanced_water.wgsl` (`FFT_GAIN_*`,
`FLOW_*`, `FOAM_*`, `SIGMA_*`, `SCATTER_*`, `SUN_*`, `REFRACT_*`) and in `liquid/fft.rs`
(`FFT_TILES`, `SPECTRUM_SCALE`, `CHOP_*`, `SMALL_WAVE_L2`). `fft.rs`'s
`the_shader_mirrors_the_tiles` pins the tile sizes and the depth / foam constants between the two.

Limits: Forever's per-layer amplitude normalisation, its FFT size and runtime wind, the Atlas
constants and the 38-float LiquidType mapping were not recovered (the colours' roles are a reading);
the sea path was not studied in Forever (its layers are reused as bound); flow is per vertex, not a
256^2 map per tile; the sky reflection is the zone's two sky rows, not a cubemap with clouds.


### Lane W2 (2026-11-11): fading units, swim flicker, sparkle, thin water, GPU FFT

- **Fading units under Enhanced water** (`liquid/far_side.rs`, `wow_model.wgsl` `far_water_seen`).
  Cause: the reference draws a translucent model's far side of the water plane BEFORE the water and
  lets the translucent water paint over it. Classic still does; Enhanced water does not blend over
  the framebuffer - it shows the frame it refracts (the copy taken after the opaque pass) and is
  opaque past half a yard - so a fading or stealth-like unit lost everything under the surface.
  Fix, Enhanced only: in the render world, after the transparent phase is queued and before it is
  sorted, every far-side model draw (`FarSideOfWater` batches and the straddle split's far twins,
  extracted each frame) is lifted from the far rung (-4e4) by `AFTER_WATER_SHIFT` 3.35e4, after the
  water and its foam and still before every near-side transparent; nothing is drawn twice. The far
  copy then composites the water over itself: the stretch of its view ray under the plane absorbs
  it with Forever's lake sigma and adds the water's in-scatter, and the surface's Fresnel (F0 0.02,
  total internal reflection from below) takes its share of the alpha. The switch is the `.x` of rig
  slot 0's `WaterClips` word (slot 0 never clips; written after the clip upload while Enhanced water
  is in view, cleared once when it leaves); the plane is the instance's own word, which now keeps
  the waterline `[plane, 0]` (side 0 = no clip) for a model wholly on one side. Dev A/B:
  `WOW_WATER_FAR_SIDE=0`. Proof: real client, a stealthed (`.aura 1784`) GM wading the Elwynn
  stream - legs gone with `=0`, seen to the feet with the fix. `WOW_CAPTURE_SUBJECT_FADE=0.5` fades
  the `water-legs` capture wader, but that fixture body is never water-classified (no straddle, no
  far side: it draws whole after the water, unattenuated, with or without the fix) - a capture gap.
- **Sun sparkle** (`enhanced_water.wgsl` `GLINT_*`): a second, sharp GGX lobe on the facet normal
  with its tilt exaggerated (`GLINT_TILT`), thresholded so each lit facet is a hard-edged spark, in
  the sun's own colour; inland water, full on a current, `GLINT_STILL` on still water.
- **Thin water top-down** (`THIN_EDGE_YD`, `INLAND_SHEEN_FLOOR`, `SHALLOW_TINT`, `RIPPLE_*`): the
  shore fade runs over 0.06 yd instead of Forever's half yard, the inland surface keeps a floor of
  sky sheen, the last yard carries a faint in-scatter tint, and the wave slope along the sun's
  bearing swings the bed's brightness and the sheen, so a hand-deep stream reads as moving water.
- **GPU FFT** (`liquid/fft_gpu.rs`, `liquid/water_fft.wgsl`): the seven layers in compute - the
  spectrum advanced to the clock, the packed transforms inverted along rows and columns in
  workgroup memory (radix 2), the Jacobian foam, level 0 and the mip chain written straight into
  `WaterFftImage`, reshaped to N x N x 7 with `log2 N + 1` mips. N: Enhanced 256, High 512;
  `WOW_WATER_FFT=64|128|256|512|cpu`; the CPU 64 path stays as the fallback (no compute, no
  `Rgba16Float` storage). The spectrum is a stateless hash (not the CPU path's SplitMix64), so the
  GPU sea is a different draw of the same spectrum. Nothing on the CPU samples the wave field (the
  vertex swell is `waves.rs`; the leaves read `LiquidFlowField`), so nothing reads back.
  No new main-world system: `update_water_depth` picks N and publishes the steps; one render-world
  system records them. `WOW_WATER_FFT_LIVE=1` advances the layers every frame under a capture
  (the cost probe).
  GPU cost per frame (RTX 3070, 1600x900, `water-ocean`, all seven layers; measured by recording
  the step 61 and 128 times a frame with `WOW_WATER_FFT_REPEAT` above the vsync floor): N 64 about
  0.02 ms (below the probe's resolution), N 256 about 0.22 ms, N 512 about 0.97 ms; CPU-side
  nothing. The CPU 64 path costs about 1.4 ms of CPU a frame on a loaded machine (0.75 ms idle).

### Lane W5 (2026-11-21): physical sea waves, wind-driven sea state

Owner: "Forever looks like actual physical waves forming; our waves should depend on wind strength".
Diagnosis: the lakes' `wave_gain` 0.3 also flattened the sea to
Hs ~0.4 yd, the vertex stage read the displacement at the 4.17 yd lattice's mip even on the fine
mesh (Enhanced had none), and the wind never changed the spectrum's wind speed.
- **Sea gain** (`enhanced_water.wgsl` `wave_gain_at`, tune `f`): the open sea ramps from
  `wave_gain` at the waterline to `sea_gain` (1.0, Hs ~1.3 yd / RMS slope ~0.17 in fine weather)
  over 0.5..6 yd of depth; `sea_chop` 0.4 scales its horizontal vertex displacement (sharp crests,
  no overfolds); `sea_foam` 0.5 weights its fold foam. ADT displacement dies over the last 1.5 yd
  of depth (`SHORE_DISP_YD`): no swell through a beach. Lakes are unchanged.
- **Near lattice** (`liquid/lod.rs`): Enhanced builds it too; fine vertices carry `FINE_MARK` 0.5
  in UV1.y; within 40 yd the vertex stage reads the displacement at the 1 yd lattice's detail,
  blending back to the coarse mip and the edge stitch by 60 yd (the coarse border is beyond 64).
- **Ocean normal** adds the Gerstner swell's slope (`swell_grad`): the geometry it moves is lit.
- **Sea state** (`liquid/fft.rs` `WaveWind::for_gain`, `sea_state_target`, `ease_sea_state`): ratio
  r = (wind profile base speed x the eased weather gain) / 9 yd/s, eased again with tau 6 s.
  Sea: spectrum wind x r^0.45 (longer waves), height x r^0.25, chop x (1 + 0.15 (r - 1)) <= 1.3;
  lakes (sheltered): wind x r^0.2, height x r^0.15. Hs ~0.33 yd calm, 1.34 fine, 2.7 heavy rain,
  3.15 thunderstorm. Phases are fixed (GPU hash, CPU stored normals): no pops.
  `WOW_WATER_WIND=<yd/s>|calm|breeze|strong|storm` forces it (instant); `WOW_WIND_FORCE` still
  drives it through the wind's gain.

## Where the code lives

- **Shader**: `crates/benilla-assets/src/shaders/enhanced_water.wgsl` - the whole module on the GPU
  side, an importable library (`benilla::enhanced_water`) with its own bindings: 103 scene depth,
  104 `WaterParams` (`benilla_assets::WaterUniform`), 105 the shared light buffer (a second
  read-only view of upstream's binding 90), 106 the scene colour (for refraction and reflection), 107 the planar mirror (`liquid/mirror.rs`), 108/109 the FFT wave layers and their repeating sampler (`liquid/fft.rs`), 110 the painted foam masks (`forever_foam.rs`). Upstream's `liquid.wgsl` carries three hooks only: the
  `#import`, `water_swell` in its vertex stage, and the `water_active()` branch at the top of its
  fragment stage, which returns the module's result as-is (the module fogs its own surface terms
  only: the scene it refracts and reflects is already fogged). Keep it that way: new
  water code goes in the module, not in `liquid.wgsl`.
- **Assets** (`crates/benilla-assets/src`): `water_depth.rs` (`WaterUniform`, the scene-depth image,
  `WaterFftImage`, `WaterFoamImage`), `materials.rs` (`LiquidExt` fields 103-110, shader
  registration), `lib.rs` (`WaterQuality`, `WaterReflections`), `forever_foam.rs` (the foam
  masks; procedural stand-ins here, see "Foam data").
- **World** (`crates/benilla-world/src`): `liquid/scene_depth.rs` (copies the opaque depth AND colour after
  the main opaque pass), `liquid/mirror.rs` (the planar mirror camera, its plane vote and binding 107),
  `liquid/waves.rs` (the CPU mirror of the vertex swell), `liquid/surface.rs`
  (per-kind material parameters and the opt-in `WOW_WATER_PROBE` WMO classification/depth log),
  `liquid/lod.rs` (High-only 4x near-grid swap), `liquid/fft.rs` (the FFT wave layers, advanced
  inside `scene_depth::update_water_depth` and uploaded by `upload_water_fft` in the render world),
  `water_fx/bob.rs` (swimmer bob), `lighting/lava_light.rs`.
- **App** (`crates/benilla-app/src`): the setting in `cvars.rs` / `video.rs`, the options rows in
  `assets/ui/OptionsFrame.xml`, the capture scenes `water-*` and `lava-*` in `capture/scenarios.rs`.

## Invariants worth knowing before editing

- `Classic` must stay byte-identical: capture `water-noon` with `WOW_WATER=0` and compare with the
  baseline before and after any edit.
- Classic trap (2026-11-09): adding a main-world system can reorder the schedule and change the
  Classic frame (see Floating leaves). The FFT layers therefore add NO main-world system: they are
  advanced inside `scene_depth::update_water_depth` (Last) and written by a render-world system
  (`upload_water_fft`, `PrepareResources`). `forever2-classic-noon.png` = `classic-after-noon.png`
  byte for byte. The new bindings 108-110 change every liquid pipeline's layout but not Classic's
  output.
- The CPU swell (`liquid/waves.rs`) and the shader's `WATER_WAVES` table are one contract.
- MLIQ's per-vertex byte is an opacity-ramp coordinate, not water depth; enhanced WMO water uses
  reconstructed scene depth for its column measurement.
- Every screen derivative in `enhanced_water()` is taken at the top of the function (WGSL
  uniformity); WGSL only fails at pipeline creation, so verify by running a `water-*` scene.
- Never rotate a noise domain by a per-pixel angle at world coordinates (~1e4 yd): it shears.
- The temporary water wind is `WATER_WIND_DIR`; all wind-aligned shader terms derive from it until
  the weather lane supplies shared wind.
- Run one GPU capture at a time, and run `cargo test` in a shell WITHOUT `WOW_DATA` exported.
- The planar mirror is read at the water pixel's own screen position, flipped vertically: the mirror
  camera is the reflected eye rolled half a turn (a proper rotation, so culling and winding stay as they
  are). It must keep the world camera's view key (HDR, MSAA, perspective, shadow filter) or every
  pipeline compiles a second time; it never draws water (`drop_water_from_mirror`).
- The waterline foam is now drawn from the painted masks through `foam_cover` (2026-11-09); the
  lesson below still holds: never stack near-solid covers on the same band of depth. History: the
  beach foam's `lace` was RIDGED noise (`1 - |2n - 1|`), bright over most of its area: a
  threshold below ~0.75 keeps nearly all of it. The solid cream waterline band (beach-top captures,
  survived three alpha passes) was the swash's young sheet, its solid `0.35 * lip` line and the lip
  ring - three near-solid layers on the same 0.02..0.14 yd of depth, summing to `FOAM_MAX`; the colour
  normalisation at a thin film then paints those pixels pure foam colour. Bisected 2026-11-09 with a
  temporary shader mask: all foam off removes the band entirely, the lip ring and the swash each
  carry about half; reflection, specular, caustics, the shore-crest brightening and the wet-bed
  darkening contribute nothing. Fix: only the lace ridges pass (lip ring `0.78..0.90` over
  0.004..0.065 yd, `FOAM_LIP_LACE` 0.50; swash `0.62..0.94`; the lip line laced), and the wet film
  under the last 0.35 yd darkens the bed to 0.70 (0.80 before). Tune alphas without fixing coverage
  and the band comes back.
- `WOW_WATER_MIRROR_LOG=1` prints the mirror's verdict once a second (plane, votes, active).
