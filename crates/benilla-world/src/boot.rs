//! The tuned Bevy boot: the `DefaultPlugins` set every benilla binary stands on. The engine tuning
//! is shared; the `Window` is the caller's.

use bevy::app::{PluginGroupBuilder, TaskPoolOptions, TaskPoolPlugin};
use bevy::prelude::*;

use crate::thread_qos;

/// `DefaultPlugins` with benilla's engine tuning applied, around the caller's primary window.
pub fn tuned_default_plugins(primary_window: Window) -> PluginGroupBuilder {
    DefaultPlugins
        .set(WindowPlugin {
            primary_window: Some(primary_window),
            ..default()
        })
        // Deliberately no `AssetPlugin::file_path`: a baked source path resolves only on the build
        // machine. Every shader is embedded (`embedded://<crate>/shaders/…`), so no root is read.
        // Quiet wgpu/naga; the ring keeps the last stderr lines for the crash report (`log_ring`).
        .set(bevy::log::LogPlugin {
            filter: "wgpu=error,naga=warn".into(),
            custom_layer: |_| Some(Box::new(crate::log_ring::LogRing)),
            ..default()
        })
        // MONKEY (pipecache): `$WOW_SYNC_PIPELINES=1` compiles each pipeline on the
        // render thread instead of on the async pool, so the driver compiles one at a time (a
        // diagnostic and fallback for the NVIDIA shader-compiler crash at load). Default off.
        .set(bevy::render::RenderPlugin {
            synchronous_pipeline_compilation: sync_pipelines_env(),
            ..default()
        })
        // Asset loads parse synchronously on the IO pool, and Bevy's default 4 threads saturate on
        // a dense teleport. Workers spawn at default QoS, behind any background build:
        // compute is user-interactive, IO and async compute user-initiated, and
        // `ThreadQosPlugin` promotes the render thread from inside.
        .set(TaskPoolPlugin {
            task_pool_options: {
                let sizes = PoolSizes::resolve(
                    bevy::tasks::available_parallelism(),
                    std::env::var("WOW_THREADS").ok().as_deref(),
                    std::env::var("WOW_COMPUTE_THREADS").ok().as_deref(),
                );
                // `min == max` pins each pool to exactly the computed size (the policy's own
                // clamp), so Bevy's percent/remaining arithmetic cannot shrink compute.
                let pin = |n: usize, qos| bevy::app::TaskPoolThreadAssignmentPolicy {
                    min_threads: n,
                    max_threads: n,
                    percent: 1.0,
                    on_thread_spawn: Some(std::sync::Arc::new(move || {
                        thread_qos::promote_current_thread(qos)
                    })),
                    on_thread_destroy: None,
                };
                TaskPoolOptions {
                    io: pin(sizes.io, thread_qos::QosClass::UserInitiated),
                    async_compute: pin(sizes.async_compute, thread_qos::QosClass::UserInitiated),
                    compute: pin(sizes.compute, thread_qos::QosClass::UserInteractive),
                    ..default()
                }
            },
        })
        // Logged from a plugin that builds after `LogPlugin` and `TaskPoolPlugin` (this function
        // runs before the subscriber exists); it reads the pools' real sizes back.
        .add_after::<TaskPoolPlugin>(PoolLogPlugin)
        // Sound is kira behind our own mixer; `bevy_audio` is off by feature (workspace
        // `Cargo.toml`). Kept though they look idle: gizmos (bowstring, fishing line), sprites (the
        // FrameXML quad pass), picking, TextPlugin (glue text), PostProcessPlugin (glow bloom) and
        // ScenePlugin (avian's collider backend reads `SceneSpawner`); the ForwardDecal family is
        // registered inside `PbrPlugin::build`, so it cannot be disabled on its own.
        //
        // M2/WMO/ADT load through our own `mpq://` loaders; there is no glTF.
        .disable::<bevy::gltf::GltfPlugin>()
        // No bevy AA: no Fxaa/TAA/SMAA/CAS component anywhere (MSAA is core render, unaffected).
        .disable::<bevy::anti_alias::AntiAliasPlugin>()
        // No gamepad input; 1.12's bindings are keyboard/mouse.
        .disable::<bevy::gilrs::GilrsPlugin>()
}

/// MONKEY (pipecache): `$WOW_SYNC_PIPELINES=1` turns synchronous pipeline
/// compilation on.
pub fn sync_pipelines_env() -> bool {
    sync_pipelines_value(std::env::var("WOW_SYNC_PIPELINES").ok().as_deref())
}

/// [`sync_pipelines_env`] on the variable's value: only `1` turns it on.
fn sync_pipelines_value(v: Option<&str>) -> bool {
    v.map(str::trim) == Some("1")
}

/// Logs the live task pool sizes once at startup.
struct PoolLogPlugin;

impl Plugin for PoolLogPlugin {
    fn build(&self, _app: &mut App) {
        use bevy::tasks::{AsyncComputeTaskPool, ComputeTaskPool, IoTaskPool};
        info!(
            "task pools: io={} async_compute={} compute={} (logical cores {})",
            IoTaskPool::get().thread_num(),
            AsyncComputeTaskPool::get().thread_num(),
            ComputeTaskPool::get().thread_num(),
            bevy::tasks::available_parallelism()
        );
    }
}

/// Final thread counts of the three Bevy task pools.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolSizes {
    pub io: usize,
    pub async_compute: usize,
    pub compute: usize,
}

impl PoolSizes {
    /// Size the pools for `logical` cores. Compute runs the multi-threaded schedule and the
    /// render-world asset preparation, and the main thread waits on it, so it gets
    /// `logical - 2` threads (minimum 2). IO threads mostly block on file reads: half the cores,
    /// 2..=6. Async compute (bakes) is 1..=2, so a bake never takes cores from compute. The pools
    /// may total slightly more than `logical`; IO threads sleep most of the time.
    /// `wow_threads == Some("1")` serialises the frame's systems (diagnostic); `wow_compute`
    /// (`WOW_COMPUTE_THREADS=N`, N >= 1) overrides the compute size for A/B tests.
    pub fn resolve(logical: usize, wow_threads: Option<&str>, wow_compute: Option<&str>) -> Self {
        let logical = logical.max(1);
        let mut compute = logical.saturating_sub(2).max(2);
        if let Some(n) = wow_compute.and_then(|v| v.trim().parse::<usize>().ok()).filter(|n| *n >= 1) {
            compute = n;
        }
        if wow_threads == Some("1") {
            compute = 1;
        }
        PoolSizes {
            io: (logical / 2).clamp(2, 6),
            async_compute: (logical / 4).clamp(1, 2),
            compute,
        }
    }
}

#[cfg(test)]
mod pool_size_tests {
    use super::PoolSizes;

    #[test]
    fn sizes_over_core_counts() {
        // (cores, io, async_compute, compute)
        for (c, io, ac, comp) in [(2, 2, 1, 2), (4, 2, 1, 2), (6, 3, 1, 4), (8, 4, 2, 6), (12, 6, 2, 10), (16, 6, 2, 14)] {
            let s = PoolSizes::resolve(c, None, None);
            assert_eq!((s.io, s.async_compute, s.compute), (io, ac, comp), "cores {c}");
            assert!(s.compute >= 2);
        }
    }

    #[test]
    fn overrides() {
        assert_eq!(PoolSizes::resolve(6, None, Some("3")).compute, 3);
        assert_eq!(PoolSizes::resolve(6, None, Some("0")).compute, 4);
        assert_eq!(PoolSizes::resolve(6, None, Some("x")).compute, 4);
        assert_eq!(PoolSizes::resolve(6, Some("1"), Some("5")).compute, 1);
    }
}

// MONKEY (pipecache): the `WOW_SYNC_PIPELINES` parse.
#[cfg(test)]
mod sync_pipelines_tests {
    use super::sync_pipelines_value;

    #[test]
    fn only_one_turns_synchronous_compilation_on() {
        assert!(sync_pipelines_value(Some("1")));
        assert!(sync_pipelines_value(Some(" 1 ")));
        for off in [None, Some(""), Some("0"), Some("true"), Some("yes"), Some("2")] {
            assert!(!sync_pipelines_value(off), "{off:?}");
        }
    }
}
