//! MONKEY (pipecache): the Vulkan pipeline cache, kept on disk across launches.
//!
//! About one launch in twenty crashed 30-75 s in, while the world loaded, on a thread of the
//! NVIDIA Vulkan driver's shader compiler. Every render and compute pipeline Bevy's
//! `PipelineCache` creates now passes one shared `wgpu::PipelineCache` (the hook is the vendored
//! `third_party/bevy_render`, see its `BENILLA.md`), whose data is read from
//! `benilla-config/GpuCache/<wgpu key>.bin` at boot and written back while the world loads and at
//! exit, so a second launch hands the driver pipelines it has already compiled.
//!
//! - `$WOW_PIPELINE_CACHE=0` turns it off. Otherwise it is on wherever the device has
//!   `Features::PIPELINE_CACHE` (Vulkan); elsewhere (DX12, Metal, GL, headless) it is a no-op.
//! - The file is wgpu's own cache blob (which wgpu-core checks for its version, the adapter and
//!   the driver's `pipelineCacheUUID`) inside our envelope ([`encode`] / [`decode`]): a magic, the
//!   adapter + driver key and a length and hash of the blob. wgpu-core keeps no hash of the body,
//!   so a torn or foreign file would otherwise reach the driver; any mismatch starts fresh.
//! - Saves go to a per-process temp file, then a rename, so a reader never sees half a file.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bevy::prelude::*;
use bevy::render::render_resource::{CachedPipelineState, PipelineCache};
use bevy::render::renderer::{RenderAdapterInfo, RenderDevice};
use bevy::render::{Render, RenderApp, RenderSystems};

/// The envelope's magic: benilla pipeline cache, envelope version 1.
const MAGIC: &[u8; 8] = b"BNLPIPE1";

/// A file larger than this is not read (no plausible cache is; a bad file must not eat memory).
const MAX_FILE_BYTES: u64 = 1 << 30;

/// How long the set of compiled pipelines must stay unchanged before an autosave.
const QUIET_FOR: Duration = Duration::from_secs(8);

/// While pipelines keep arriving, the longest a new one waits for an autosave.
const SAVE_AT_LEAST_EVERY: Duration = Duration::from_secs(45);

/// How often the render world counts its compiled pipelines.
const COUNT_EVERY: Duration = Duration::from_secs(1);

pub(crate) struct PipelineDiskCachePlugin;

impl Plugin for PipelineDiskCachePlugin {
    fn build(&self, app: &mut App) {
        crate::shutdown::on_app_exit(app, save_on_exit.into_configs());
    }

    // `finish`, not `build`: Bevy's `RenderPlugin::finish` creates the device and inserts the
    // render world's `PipelineCache`, and no pipeline compiles before the first `Render`.
    fn finish(&self, app: &mut App) {
        if !enabled_value(std::env::var("WOW_PIPELINE_CACHE").ok().as_deref()) {
            info!("pipeline cache: disabled (WOW_PIPELINE_CACHE=0)");
            return;
        }
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return; // headless: no renderer
        };
        let world = render_app.world();
        let (Some(device), Some(info)) = (
            world.get_resource::<RenderDevice>(),
            world.get_resource::<RenderAdapterInfo>(),
        ) else {
            return;
        };
        let info: &wgpu::AdapterInfo = &info.0;
        if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            info!(
                "pipeline cache: off ({:?} device has no PIPELINE_CACHE)",
                info.backend
            );
            return;
        }
        let Some(file_key) = wgpu::util::pipeline_cache_key(info) else {
            info!("pipeline cache: off (no cache key for {:?})", info.backend);
            return;
        };
        let Some(path) = crate::local_state::pipeline_cache_path(&file_key) else {
            info!("pipeline cache: off (no state folder for this run)");
            return;
        };
        let key = envelope_key(info);
        let bytes = read_capped(&path);
        let loaded = match &bytes {
            Ok(Some(b)) => decode(&key, b),
            Ok(None) => Err(Fresh::NoFile),
            Err(e) => Err(Fresh::Unreadable(e.to_string())),
        };
        // SAFETY: wgpu asks that `data` came from `PipelineCache::get_data`. It is that blob, as
        // [`save`] wrote it, behind a matching key, length and hash; wgpu-core re-checks its own
        // header (version, adapter, driver UUID) and with `fallback` starts empty on any mismatch.
        let cache = unsafe {
            device
                .wgpu_device()
                .create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some("benilla pipeline cache"),
                    data: loaded.as_ref().ok().copied(),
                    fallback: true,
                })
        };
        match &loaded {
            Ok(data) => info!(
                "pipeline cache: loaded {} bytes from {}",
                data.len(),
                path.display()
            ),
            Err(why) => info!("pipeline cache: fresh ({why}) at {}", path.display()),
        }
        let disk = DiskCache(Arc::new(Inner {
            cache: cache.clone(),
            path,
            key,
            ready: AtomicUsize::new(0),
            saved: AtomicUsize::new(0),
            saving: AtomicBool::new(false),
            write: Mutex::new(()),
        }));
        let render_world = render_app.world_mut();
        render_world
            .resource_mut::<PipelineCache>()
            .set_wgpu_pipeline_cache(Some(cache));
        render_world.insert_resource(disk.clone());
        render_app.add_systems(Render, autosave.in_set(RenderSystems::Cleanup));
        app.insert_resource(disk);
    }
}

/// The cache and where it goes, shared by the render world's autosave and the main world's exit
/// save.
#[derive(Resource, Clone)]
struct DiskCache(Arc<Inner>);

struct Inner {
    cache: wgpu::PipelineCache,
    path: PathBuf,
    key: String,
    /// Compiled pipelines the render world last counted.
    ready: AtomicUsize,
    /// [`Self::ready`] as of the last completed save.
    saved: AtomicUsize,
    /// An autosave thread is running.
    saving: AtomicBool,
    /// Serialises writes, so the exit save waits out an autosave in flight.
    write: Mutex<()>,
}

impl Inner {
    /// Writes the cache if pipelines compiled since the last save. Blocking.
    fn save(&self, why: &str) {
        let _w = self
            .write
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ready = self.ready.load(Ordering::Acquire);
        if ready <= self.saved.load(Ordering::Acquire) {
            return;
        }
        let Some(data) = self.cache.get_data() else {
            return;
        };
        let bytes = encode(&self.key, &data);
        match write_replace(&self.path, &bytes) {
            Ok(()) => {
                self.saved.store(ready, Ordering::Release);
                info!(
                    "pipeline cache: saved {} bytes ({ready} pipelines, {why}) to {}",
                    bytes.len(),
                    self.path.display()
                );
            }
            Err(e) => warn!(
                "pipeline cache: save to {} failed: {e}",
                self.path.display()
            ),
        }
    }
}

/// When to autosave, on the count of compiled pipelines sampled over time.
#[derive(Default)]
struct SavePolicy {
    /// Count at the last sample, and when it last changed.
    count: usize,
    changed_at: Option<Duration>,
    /// When the oldest pipeline not yet saved appeared.
    pending_since: Option<Duration>,
    /// Count handed to the last save.
    saved: usize,
}

impl SavePolicy {
    /// One sample at `now` (any monotonic origin): true when a save is due, which the policy then
    /// counts as done. Due once the count has grown past the last save and then held still for
    /// [`QUIET_FOR`], or has been growing for [`SAVE_AT_LEAST_EVERY`] since the oldest unsaved one.
    fn tick(&mut self, now: Duration, count: usize) -> bool {
        if count != self.count {
            self.count = count;
            self.changed_at = Some(now);
        }
        if count <= self.saved {
            self.pending_since = None;
            return false;
        }
        let pending = *self.pending_since.get_or_insert(now);
        let quiet = self
            .changed_at
            .is_none_or(|at| now.saturating_sub(at) >= QUIET_FOR);
        if quiet || now.saturating_sub(pending) >= SAVE_AT_LEAST_EVERY {
            self.saved = count;
            self.pending_since = None;
            true
        } else {
            false
        }
    }
}

/// Render world, every frame: counts compiled pipelines once a second and autosaves on a thread
/// of its own when [`SavePolicy`] says so.
fn autosave(
    pipelines: Res<PipelineCache>,
    disk: Res<DiskCache>,
    mut policy: Local<SavePolicy>,
    mut clock: Local<Option<(Instant, Instant)>>,
) {
    let now = Instant::now();
    let (start, last) = clock.get_or_insert((now, now - COUNT_EVERY));
    if now.duration_since(*last) < COUNT_EVERY {
        return;
    }
    *last = now;
    let count = pipelines
        .pipelines()
        .filter(|p| matches!(p.state, CachedPipelineState::Ok(_)))
        .count();
    disk.0.ready.store(count, Ordering::Release);
    if !policy.tick(now.duration_since(*start), count) {
        return;
    }
    if disk.0.saving.swap(true, Ordering::AcqRel) {
        return; // one in flight; the next due tick, or the exit, catches up
    }
    let inner = disk.0.clone();
    let spawned = std::thread::Builder::new()
        .name("pipeline-cache-save".into())
        .spawn(move || {
            inner.save("autosave");
            inner.saving.store(false, Ordering::Release);
        });
    if let Err(e) = spawned {
        disk.0.saving.store(false, Ordering::Release);
        warn!("pipeline cache: could not start the save thread: {e}");
    }
}

/// Main world, once on the exit frame: a last blocking save of anything compiled since.
fn save_on_exit(mut exits: MessageReader<AppExit>, disk: Option<Res<DiskCache>>) {
    if exits.read().next().is_none() {
        return;
    }
    if let Some(disk) = disk {
        disk.0.save("exit");
    }
}

/// `$WOW_PIPELINE_CACHE`: on unless `0` (or `off` / `false`).
fn enabled_value(v: Option<&str>) -> bool {
    !matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// The adapter and driver the blob belongs to: a GPU, driver or backend change starts fresh.
fn envelope_key(info: &wgpu::AdapterInfo) -> String {
    format!(
        "{:?}|{:04x}|{:04x}|{}|{}|{}",
        info.backend, info.vendor, info.device, info.name, info.driver, info.driver_info
    )
}

/// Why a launch starts with an empty cache.
#[derive(Debug, PartialEq, Eq)]
enum Fresh {
    NoFile,
    Unreadable(String),
    NotOurs,
    OtherDevice,
    Torn,
    Corrupt,
}

impl std::fmt::Display for Fresh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Fresh::NoFile => f.write_str("no cache file yet"),
            Fresh::Unreadable(e) => write!(f, "cache file unreadable: {e}"),
            Fresh::NotOurs => f.write_str("not a benilla pipeline cache"),
            Fresh::OtherDevice => f.write_str("GPU or driver changed"),
            Fresh::Torn => f.write_str("cache file truncated"),
            Fresh::Corrupt => f.write_str("cache file corrupt"),
        }
    }
}

/// The envelope: `MAGIC`, key length (u32 LE), key, blob length (u64 LE), blob hash (u64 LE),
/// blob.
fn encode(key: &str, blob: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(MAGIC.len() + 4 + key.len() + 16 + blob.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(key.len() as u32).to_le_bytes());
    out.extend_from_slice(key.as_bytes());
    out.extend_from_slice(&(blob.len() as u64).to_le_bytes());
    out.extend_from_slice(&hash64(blob).to_le_bytes());
    out.extend_from_slice(blob);
    out
}

/// The blob inside `file`, if the envelope is whole and was written for `key`.
fn decode<'f>(key: &str, file: &'f [u8]) -> Result<&'f [u8], Fresh> {
    let rest = file.strip_prefix(MAGIC.as_slice()).ok_or(Fresh::NotOurs)?;
    let (klen, rest) = take(rest, 4).ok_or(Fresh::Torn)?;
    let klen = u32::from_le_bytes(klen.try_into().unwrap()) as usize;
    let (k, rest) = take(rest, klen).ok_or(Fresh::Torn)?;
    if k != key.as_bytes() {
        return Err(Fresh::OtherDevice);
    }
    let (len, rest) = take(rest, 8).ok_or(Fresh::Torn)?;
    let (hash, blob) = take(rest, 8).ok_or(Fresh::Torn)?;
    let len = u64::from_le_bytes(len.try_into().unwrap());
    if (blob.len() as u64) < len {
        return Err(Fresh::Torn);
    }
    if blob.len() as u64 != len || hash64(blob) != u64::from_le_bytes(hash.try_into().unwrap()) {
        return Err(Fresh::Corrupt);
    }
    Ok(blob)
}

fn take(b: &[u8], n: usize) -> Option<(&[u8], &[u8])> {
    (b.len() >= n).then(|| b.split_at(n))
}

/// FNV-1a over 8-byte words, then the tail bytes: corruption detection, not security.
fn hash64(b: &[u8]) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ b.len() as u64;
    let mut words = b.chunks_exact(8);
    for w in &mut words {
        h = (h ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(PRIME);
        h ^= h >> 29;
    }
    for &byte in words.remainder() {
        h = (h ^ byte as u64).wrapping_mul(PRIME);
    }
    h
}

/// The file's bytes, `None` when it does not exist; one past [`MAX_FILE_BYTES`] is an error.
fn read_capped(path: &Path) -> std::io::Result<Option<Vec<u8>>> {
    match std::fs::metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
        Ok(m) if m.len() > MAX_FILE_BYTES => {
            return Err(std::io::Error::other(format!("{} bytes, too large", m.len())))
        }
        Ok(_) => {}
    }
    std::fs::read(path).map(Some)
}

/// Writes `bytes` to a temp file of this process's own beside `path`, then renames it over
/// `path`: two clients sharing a state folder never write into one temp file, and a reader sees
/// the old file or the new one, whole.
fn write_replace(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    let result = (|| {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_envelope_round_trips() {
        let blob: Vec<u8> = (0..10_007u32).map(|i| (i * 31 % 251) as u8).collect();
        let file = encode("Vulkan|10de|2484|RTX|610.47|", &blob);
        assert_eq!(decode("Vulkan|10de|2484|RTX|610.47|", &file), Ok(&blob[..]));
        assert_eq!(decode("k", &encode("k", &[])), Ok(&[][..]));
    }

    #[test]
    fn a_foreign_torn_or_corrupt_file_starts_fresh() {
        let file = encode("key-a", b"some pipeline bytes");
        assert_eq!(decode("key-b", &file), Err(Fresh::OtherDevice));
        assert_eq!(decode("key-a", b"WGPUPLCH...."), Err(Fresh::NotOurs));
        assert_eq!(decode("key-a", b""), Err(Fresh::NotOurs));
        for cut in [9, 12, 17, 25, file.len() - 1] {
            assert_eq!(decode("key-a", &file[..cut]), Err(Fresh::Torn), "cut {cut}");
        }
        let mut longer = file.clone();
        longer.push(0);
        assert_eq!(decode("key-a", &longer), Err(Fresh::Corrupt));
        let mut flipped = file.clone();
        *flipped.last_mut().unwrap() ^= 0x40;
        assert_eq!(decode("key-a", &flipped), Err(Fresh::Corrupt));
        // A key length past the end is torn, not a panic.
        let mut huge = MAGIC.to_vec();
        huge.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(decode("key-a", &huge), Err(Fresh::Torn));
    }

    #[test]
    fn the_hash_sees_every_byte_and_the_length() {
        let a = vec![0u8; 64];
        let mut b = a.clone();
        b[37] = 1;
        assert_ne!(hash64(&a), hash64(&b));
        assert_ne!(hash64(&a), hash64(&a[..63]));
        assert_ne!(hash64(&[]), hash64(&[0]));
    }

    #[test]
    fn the_switch_is_on_unless_zero() {
        assert!(enabled_value(None));
        assert!(enabled_value(Some("1")));
        assert!(enabled_value(Some("")));
        for off in ["0", " 0 ", "off", "OFF", "false"] {
            assert!(!enabled_value(Some(off)), "{off}");
        }
    }

    #[test]
    fn a_write_replaces_the_whole_file_and_leaves_no_temp() {
        let dir = std::env::temp_dir().join(format!("benilla-pipecache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("GpuCache").join("wgpu_pipeline_cache_vulkan_1_2.bin");
        assert!(read_capped(&path).unwrap().is_none());
        write_replace(&path, &encode("k", b"first, longer contents")).unwrap();
        write_replace(&path, &encode("k", b"second")).unwrap();
        let back = read_capped(&path).unwrap().unwrap();
        assert_eq!(decode("k", &back), Ok(&b"second"[..]));
        let left: Vec<_> = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(left.len(), 1, "{left:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn autosave_waits_for_a_quiet_spell_or_a_long_load() {
        let s = Duration::from_secs;
        let mut p = SavePolicy::default();
        assert!(!p.tick(s(0), 0), "nothing compiled");
        assert!(!p.tick(s(1), 10));
        assert!(!p.tick(s(5), 10), "still settling");
        assert!(p.tick(s(9), 10), "quiet for 8 s");
        assert!(!p.tick(s(20), 10), "already saved");
        // A long load that keeps compiling saves every 45 s from its oldest unsaved pipeline.
        let mut n = 10;
        let mut saves = vec![];
        for t in 21..120 {
            n += 1;
            if p.tick(s(t), n) {
                saves.push(t);
            }
        }
        assert_eq!(saves, vec![66, 112]);
        assert!(!p.tick(s(121), n));
        assert!(p.tick(s(127), n), "quiet after the load");
    }
}
