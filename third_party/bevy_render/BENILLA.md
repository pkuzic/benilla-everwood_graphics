# benilla's `bevy_render` fork — what differs from upstream, and how to check

Upstream: [`bevyengine/bevy`](https://github.com/bevyengine/bevy) (`crates/bevy_render`), MIT OR
Apache-2.0, version `0.18.1`, the version the workspace lock resolves to. Wired in through
`[patch.crates-io]` in the workspace root. The crate is copied from the cargo registry as published
(`src/`, `Cargo.toml`, `README.md`, the two licence files); `Cargo.toml.orig`, `Cargo.lock` and the
cargo bookkeeping files are not copied. Every hunk is marked `BENILLA:`.

## Why a fork exists at all

MONKEY (pipecache). About one launch in twenty crashed 30-75 s in, while the world
loaded, on a thread of the NVIDIA Vulkan driver's shader compiler (`nvgpucomp64.dll`). The client
cuts pipeline compilation at load by persisting a Vulkan pipeline cache across launches
(`crates/benilla-app/src/pipeline_disk_cache.rs`). Upstream's `PipelineCache` builds every
`RenderPipelineDescriptor` / `ComputePipelineDescriptor` itself with `cache: None` and offers no
field, hook or setting to change that, and the descriptors are built inside the pipeline task, so
nothing outside the crate can reach them.

## The patch — `src/render_resource/pipeline_cache.rs`

- `PipelineCache` gains a private field `wgpu_pipeline_cache: Option<WgpuWrapper<wgpu::PipelineCache>>`,
  `None` from `PipelineCache::new` (upstream behaviour).
- `PipelineCache::set_wgpu_pipeline_cache(Option<wgpu::PipelineCache>)` sets it;
  `PipelineCache::wgpu_pipeline_cache()` reads it back.
- `start_create_render_pipeline` / `start_create_compute_pipeline` clone the handle into the task
  and pass it as the descriptor's `cache` instead of `None`.

Nothing else differs. With no cache set the crate behaves exactly as upstream.

## How to check / re-base

`git diff --no-index <cargo registry>/bevy_render-0.18.1/src third_party/bevy_render/src` shows only
the hunks above. On a bevy upgrade, copy the new published crate and re-apply them (search for
`cache: None` in `pipeline_cache.rs`), or drop the fork if upstream has grown a cache hook.
