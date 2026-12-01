# Third-party credits

Code and techniques this fork takes from other projects, with the files they landed in. Vendored
components under `third_party/` carry their own licences beside them and are listed in `README.md`.

## WoW Forever (water)

The Enhanced/High water's look and much of its shading follow **WoW Forever**, a modern-engine
client of the same 1.12 world. What this repository takes from it:

- **Shaders, translated.** The water vertex shader, depth prepass and composite
  (`crates/benilla-assets/src/shaders/enhanced_water.wgsl`, the `enhanced_water_forever` path) and
  the FFT wave synthesis (`crates/benilla-world/src/liquid/water_fft.wgsl`,
  `crates/benilla-world/src/liquid/fft.rs`, `crates/benilla-world/src/liquid/fft_gpu.rs`) are
  translated from WoW Forever's water shaders, line for line where the comments say so.
- **Constants.** The per-liquid-type `LiquidTypePBRWater` values (extinction, scatter, foam
  tilings, glint bias) in `enhanced_water.wgsl` and `crates/benilla-assets/src/water_depth.rs` are
  WoW Forever's, recovered from its client.
- **Data layouts, not data.** The foam-mask layout (`crates/benilla-assets/src/forever_foam.rs`) and
  the per-tile flow-map format (`crates/benilla-assets/src/forever_flow.rs`) follow WoW Forever's
  painted foam textures and `world/liquidflow` maps. The textures and maps themselves are NOT in this
  repository: the `forever-foam` / `forever-flow` features are off, the foam masks are procedural
  stand-ins, and only currents authored in the ADT (and the sea drift) move the water.
- **Technique.** The per-tile depth and shoreline-distance field (`crates/benilla-world/src/liquid/shore.rs`),
  sky-only reflection with GGX sun glints, absorption with in-scatter, and the surface-wake field
  (`crates/benilla-world/src/liquid/wake.rs`) follow WoW Forever's water model.

WoW Forever's own art and data belong to their owners (including Blizzard Entertainment); keep this
section beside any copy of the files above. Classic, Enhanced and High stay selectable under
Water Quality; Classic is the 1.12 reference path and uses none of this.

## WarcraftXL

- **Project: [WarcraftXL](https://github.com/WarcraftXL)** — client extensions for the **3.3.5a**
  (build 12340) client, written in C++ with D3D9 / HLSL.
- **Author: iThorgrim.**

WarcraftXL's code is reused here on the condition that the author and the original project are
named. This file, and the header line in each file below, is that attribution; keep both wherever
the code is copied or shared.

**Rule for contributors.** A file that ports code or a technique from WarcraftXL carries this line
in its header:

```
Ported from WarcraftXL (https://github.com/WarcraftXL) by iThorgrim — module <module>, <source files>.
```

and gets a row in the table below. Blocks inside a file that port a specific routine also say so
where they stand. Do not remove either.

| Benilla file | WarcraftXL module | Source files | What was taken |
|---|---|---|---|
| `crates/benilla-assets/src/shaders/enhanced_water.wgsl` (DEPTH LOOK block) | `wxl-experimental-water` | `shaders/Surface.ps.hlsl`, `render/Refraction.cpp` | Per-channel Beer-Lambert extinction over the view path through the water column, the body as a lerp from scattered colour to what is behind by the transmittance, normal-bent scene-copy refraction scaled by the water depth (ported) |
| `crates/benilla-assets/src/shaders/enhanced_water.wgsl` (HIGH reflections) | `wxl-experimental-water` | `shaders/Surface.ps.hlsl` | Screen-space reflection of the scene copy along an almost-planar normal (dev-only since 2026-11-09, `WOW_WATER_REFLECT`), masked by the screen edge and by rays turning back toward the eye (principle; ours is a bisected march against the scene depth, not a single probe) |
| `crates/benilla-assets/src/shaders/enhanced_water.wgsl` (beach surf, `on_bed`) | `wxl-experimental-water` | `sea/Shore.hpp`, `shaders/Shore.hlsli` | Shore surf limited by the terrain column, so objects standing in the water never foam (principle) |
| `crates/benilla-assets/src/shaders/enhanced_water.wgsl` (Gerstner swell) + `crates/benilla-world/src/liquid/waves.rs` | `wxl-experimental-water` | `shaders/Surface.ps.hlsl`, `sea/Spectrum.*`, `sea/Ocean.*` | Gerstner displacement of the long ocean swell; the CPU swimmer sample inverts the same displacement (ported). The fold-driven crest whitecaps were removed 2026-11-09 (FFT fold foam replaced them) |
| `crates/benilla-world/src/water_fx/bob.rs` | `wxl-experimental-water` | `world/Ride.cpp` | Visual-only wave riding for swimmers; the authoritative position never moves (principle, implemented independently) |
| `crates/benilla-app/src/post/grading.rs` + `crates/benilla-app/src/post/grading.wgsl` | `wxl-retail-grading` | `Grading.cpp`, `shaders/Grading.ps.hlsl` | 32³ LUT convention, strength control and strip lookup mathematics, with the strip uploaded as a native 3D texture (ported; used with the author's permission, attribution required) |
| `crates/benilla-world/src/shaders/sky_fx.wgsl` | `wxl-retail-clouds` | `Clouds.cpp`, `Clouds.hpp` | Domain-warped billow fbm (quintic value noise, 0.6 cotton blend, 0.55 octave gain) for the cloud detail |
| `crates/benilla-world/src/sky_fx.rs` | `wxl-retail-clouds` | `Clouds.cpp`, `Clouds.hpp` | The High cloud-detail tier and the sun-march inputs it feeds the sky and cloud materials (ported) |
| `crates/benilla-world/src/shaders/cloud.wgsl` | `wxl-retail-clouds` | `Clouds.cpp` | The 3-tap march toward the sun (self-shadow, ambient floor) and the one-tap silver lining |
| `crates/benilla-world/src/clouds/layer.rs` (`update_cloud_fx`) | `wxl-retail-clouds` | `Clouds.cpp` | March direction = the sun projected on the sheet, strength folded by its flatness (noon clouds evenly lit) |
| `crates/benilla-world/src/wind/mod.rs` | `wxl-experimental-wind` | `field/Wind.hpp`, `field/Wind.cpp` | Stateless three-sine gust and veer field, default profile, and weather gain (ported) |
| `crates/benilla-assets/src/shaders/wind_hook.wgsl` | `wxl-experimental-wind` | `grass/GrassWind.hpp`, `grass/GrassWind.cpp` | Two-wave grass sway, gust response, lean, blade phase/variance, distance fade and radial parting (ported; extended to eight benders) |
| `crates/benilla-assets/src/shaders/wow_model.wgsl` (MONKEY wind hook) | `wxl-experimental-wind` | `grass/GrassWind.cpp` | Grass vertex displacement call seam (technique) |
| `crates/benilla-world/src/clutter.rs` (MONKEY wind attributes) | `wxl-experimental-wind` | `grass/GrassWind.cpp` | Per-blade bend weight and per-tuft phase inputs (technique; height replaces WXL's unverified texture-V weight) |

Planned (not yet in the tree): breaker index from `sea/Shore.hpp`, `shaders/Wave.hlsli`.
The lane that ports one adds its row here.

## AMD FidelityFX Super Resolution 1.0 (FSR 1)

- **Project: [GPUOpen-Effects/FidelityFX-FSR](https://github.com/GPUOpen-Effects/FidelityFX-FSR)** —
  the published FSR 1.0 algorithm (`ffx_fsr1.h`): EASU, edge-adaptive spatial upsampling, and RCAS,
  robust contrast-adaptive sharpening.
- Copyright (c) 2021 Advanced Micro Devices, Inc. Released under the **MIT licence**.
- Landed in `crates/benilla-world/src/shaders/ffx_glow.wgsl` (MONKEY perf 1115): a WGSL
  re-implementation of the published algorithm for the optional `upscaler` cvar (render scale below 1),
  not AMD's source. The header comment there carries the same notice.

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
> associated documentation files (the "Software"), to deal in the Software without restriction,
> including without limitation the rights to use, copy, modify, merge, publish, distribute,
> sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions: the above copyright notice and this
> permission notice shall be included in all copies or substantial portions of the Software. THE
> SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
