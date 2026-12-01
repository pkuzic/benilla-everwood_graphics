//! MONKEY (perf P5): split a rig/animation system's per-unit loop across the
//! compute pool without changing what it computes or the order its shared writes land in.
//!
//! The caller collects its query items (in query order) into a slice; [`run`] walks it in fixed
//! contiguous chunks, one task each, and every unit pushes its shared writes (commands, anchor
//! seats, debug marks) into its chunk's own buffer. The buffers are joined in chunk order, so the
//! caller applies them in exactly the order the serial loop would have. Per-unit work only: the
//! closure may read shared data and write the unit it is handed, nothing else.
//!
//! `WOW_PERF_RIG_PAR=0` runs every loop serially on the main thread (the old path);
//! `WOW_PERF_RIG_PAR_MIN=<n>` (default [`DEFAULT_MIN_UNITS`]) is the unit count below which a
//! loop stays serial (a scope costs a few tens of µs, a handful of units less).

use bevy::prelude::*;
use bevy::tasks::ComputeTaskPool;

/// Fewer units than this run serially: the scope would cost more than it saves.
pub const DEFAULT_MIN_UNITS: usize = 24;

/// The smallest chunk handed to a task.
const MIN_CHUNK: usize = 8;

/// The switch, as a resource so a test (or a tool) can force either path; absent, the env decides.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct RigPar {
    /// `false`: every loop serial (`WOW_PERF_RIG_PAR=0`).
    pub on: bool,
    /// Loops over fewer units stay serial.
    pub min_units: usize,
}

impl RigPar {
    /// The env's choice, read once.
    pub fn from_env() -> Self {
        static ENV: std::sync::OnceLock<RigPar> = std::sync::OnceLock::new();
        *ENV.get_or_init(|| RigPar {
            on: crate::perf_switch::enabled("WOW_PERF_RIG_PAR"),
            min_units: std::env::var("WOW_PERF_RIG_PAR_MIN")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(DEFAULT_MIN_UNITS),
        })
    }

    /// The resource when present, else the env.
    pub fn of(res: Option<&RigPar>) -> Self {
        res.copied().unwrap_or_else(Self::from_env)
    }

    /// Serial whatever the count (a system's trace mode, whose log lines must keep their order).
    pub fn serial() -> Self {
        RigPar {
            on: false,
            min_units: usize::MAX,
        }
    }

    /// Whether a loop over `n` units splits (and how many chunks), given the pool.
    pub fn chunks_for(&self, n: usize) -> usize {
        if !self.on || n < self.min_units.max(2) {
            return 1;
        }
        let Some(pool) = ComputeTaskPool::try_get() else {
            return 1;
        };
        // The calling thread works the scope too.
        let threads = pool.thread_num().max(1) + 1;
        threads.min(n.div_ceil(MIN_CHUNK)).max(1)
    }
}

/// Run `f` over `items` (in place), serially or in contiguous chunks on the compute pool; every
/// output a unit pushes lands in `out` in item order either way. Returns the chunk count used
/// (1 = serial on this thread).
pub fn run<T, O, F>(par: RigPar, items: &mut [T], out: &mut Vec<O>, f: F) -> usize
where
    T: Send,
    O: Send,
    F: Fn(&mut T, &mut Vec<O>) + Sync,
{
    let chunks = par.chunks_for(items.len());
    if chunks <= 1 {
        for it in items.iter_mut() {
            f(it, out);
        }
        return 1;
    }
    let size = items.len().div_ceil(chunks);
    let mut outs: Vec<Vec<O>> = Vec::new();
    outs.resize_with(items.len().div_ceil(size), Vec::new);
    let f = &f;
    ComputeTaskPool::get().scope(|s| {
        for (chunk, o) in items.chunks_mut(size).zip(outs.iter_mut()) {
            s.spawn(async move {
                for it in chunk.iter_mut() {
                    f(it, o);
                }
            });
        }
    });
    for mut o in outs {
        out.append(&mut o);
    }
    items.len().div_ceil(size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::tasks::TaskPool;

    fn pool() {
        ComputeTaskPool::get_or_init(TaskPool::default);
    }

    #[test]
    fn outputs_keep_item_order_whatever_the_split() {
        pool();
        let par = RigPar {
            on: true,
            min_units: 2,
        };
        let mut items: Vec<u64> = (0..500).collect();
        let mut out = Vec::new();
        let used = run(par, &mut items, &mut out, |x, o| {
            *x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(7);
            if *x % 3 == 0 {
                o.push(*x);
            }
            o.push(!*x);
        });
        let mut items2: Vec<u64> = (0..500).collect();
        let mut out2 = Vec::new();
        assert_eq!(
            run(RigPar::serial(), &mut items2, &mut out2, |x, o| {
                *x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(7);
                if *x % 3 == 0 {
                    o.push(*x);
                }
                o.push(!*x);
            }),
            1
        );
        assert_eq!(items, items2);
        assert_eq!(out, out2);
        if ComputeTaskPool::get().thread_num() > 0 {
            assert!(used > 1, "500 units split");
        }
    }

    #[test]
    fn small_loops_and_the_off_switch_stay_serial() {
        pool();
        let on = RigPar {
            on: true,
            min_units: 24,
        };
        assert_eq!(on.chunks_for(0), 1);
        assert_eq!(on.chunks_for(23), 1, "below the threshold");
        let off = RigPar {
            on: false,
            min_units: 0,
        };
        assert_eq!(off.chunks_for(10_000), 1, "WOW_PERF_RIG_PAR=0");
        if ComputeTaskPool::get().thread_num() > 0 {
            assert!(on.chunks_for(24) > 1, "at the threshold it splits");
            // Never a chunk below the minimum chunk size.
            assert!(on.chunks_for(24) <= 24usize.div_ceil(MIN_CHUNK));
        }
    }
}
