//! The update walk (`0x765650`), each linked frame's per-frame update in the reference's order: the
//! nine strata from the bottom up (`0x7656c8`–`0x765793`), each stratum's levels from 0 up
//! (the bound re-read after each level, `0x765774`), and each level's list of linked frames from its
//! tail (`0x7656e5`–`0x765707`). Every link is a head insert (`0x7648c9`), so a level walks oldest
//! link first: the order of [`Frame::insertion_seq`](crate::widget::Frame::insertion_seq).
//!
//! The walk is live. It saves the next frame before each call (`0x765707`), and a hide that
//! unlinks that frame moves the cursor past it (`0x76498f`), so a frame hidden before its turn is
//! not updated. A frame linked while its own level is being walked is staged until that level
//! ends (`0x76489b`, spliced at `0x76573e`) and so waits a tick, as does one linked into a level
//! already walked; one linked into a level still ahead is updated there, after that level's
//! older links.
//!
//! A frame's turn is its kind's update (`vtable+0x38`, `0x765710`): the `OnUpdate`, then, for a
//! kind with a [`KindUpdate`], that kind's engine work, so whatever it fires runs in the frame's
//! place, ahead of every frame walked after it.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::widget::{FrameHandle, KindUpdate};

use super::{editbox, event, messageframe, scrollframe, statusbar, tooltip, Model, UiScript};

/// A place in the walk: stratum, level, then within the level the frames linked before the walk
/// began (0, by link stamp) ahead of those linked during it (1, by the order they linked).
type Place = (u8, u16, u8, u64);

/// MONKEY (perf P4): the walk's starting list, kept across ticks. It is a pure function of the
/// OnUpdate list, the walked kinds, the plates and each of their frames' (visible, strata, level,
/// link stamp), so it stands while its [`WalkKey`] does: the arena's link generation (every link,
/// hide, strata or level write, create and destroy), the OnUpdate list's joins and length (a
/// `SetScript` adds through a join, a clear shortens it), and the plate count (plates are never
/// removed). `WOW_PERF_UI_WALK=0` runs the old walk, which rebuilt it into a map every tick.
#[derive(Clone, Default)]
pub(crate) struct WalkCache {
    key: Option<WalkKey>,
    /// Ascending by place, one entry per place.
    list: Vec<(Place, FrameHandle)>,
    /// How many walks rebuilt the list, for the tests' "no change, no work".
    pub(crate) rebuilds: u64,
    /// How many walks reused it.
    pub(crate) reuses: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct WalkKey {
    links: u64,
    joins: u64,
    on_update_len: usize,
    plates: usize,
}

fn walk_key(model: &Model) -> WalkKey {
    WalkKey {
        links: model.arena.link_generation(),
        joins: model.on_update_joins,
        on_update_len: model.on_update_frames.len(),
        plates: model.nameplates.plate_count(),
    }
}

thread_local! {
    /// A test's pin of the walk path: `Some(true)` the old walk, `Some(false)` the cached one.
    static LEGACY_PIN: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the old per-tick map walk runs: `WOW_PERF_UI_WALK=0`, or this thread's test pin.
fn legacy_walk() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    LEGACY_PIN.get().unwrap_or_else(|| {
        *ENV.get_or_init(|| std::env::var("WOW_PERF_UI_WALK").is_ok_and(|v| v.trim() == "0"))
    })
}

/// Pin this thread's walk path (tests): `Some(true)` the old walk, `Some(false)` the cached one,
/// `None` back to the environment.
#[cfg(test)]
pub(crate) fn pin_legacy_walk(legacy: Option<bool>) {
    LEGACY_PIN.set(legacy);
}

impl UiScript {
    /// Run the walk: each frame's `OnUpdate(self, elapsed)` (`0x76b2c0`, reading the handler when
    /// its turn comes), then its kind's own update ([`Self::kind_update`]).
    pub(super) fn update_walk(&mut self, elapsed: f32) {
        if legacy_walk() {
            self.update_walk_legacy(elapsed);
        } else {
            self.update_walk_cached(elapsed);
        }
    }

    /// MONKEY (perf P4): the walk over the cached starting list ([`WalkCache`]) merged with the
    /// places taken during it: the order and the per-turn rules of [`Self::update_walk_legacy`],
    /// each `OnUpdate` fired through one [`event::UpdateFire`] for the whole walk.
    fn update_walk_cached(&mut self, elapsed: f32) {
        // The places taken during the walk; each is past the place being walked when taken.
        let mut extra: BTreeMap<Place, FrameHandle> = BTreeMap::new();
        let (base, renumbers, mut joins) = {
            let mut model = self.model_mut();
            if model
                .on_update_frames
                .iter()
                .any(|&h| model.arena.frame(h).is_none())
            {
                let arena = &model.arena;
                let live: Vec<FrameHandle> = model
                    .on_update_frames
                    .iter()
                    .copied()
                    .filter(|&h| arena.frame(h).is_some())
                    .collect();
                model.on_update_frames = live;
            }
            let key = walk_key(&model);
            let mut cache = std::mem::take(&mut model.walk_cache);
            if cache.key == Some(key) {
                cache.reuses += 1;
            } else {
                cache.rebuilds += 1;
                cache.list.clear();
                let m = &*model;
                for h in m
                    .on_update_frames
                    .iter()
                    .copied()
                    .chain(m.arena.walked_kinds().iter().copied())
                    .chain(m.nameplates.frames())
                {
                    if let Some(f) = m.arena.frame(h).filter(|f| f.effective_visible) {
                        let place = (f.strata as u8, f.level, 0, u64::from(f.insertion_seq));
                        cache.list.push((place, h));
                    }
                }
                // As the map's inserts did: by place, a repeated place keeping its last handle.
                cache.list.sort_by_key(|e| e.0);
                cache.list.dedup_by(|later, kept| {
                    if later.0 == kept.0 {
                        kept.1 = later.1;
                        true
                    } else {
                        false
                    }
                });
                cache.key = Some(key);
            }
            // Out of the model for the walk, back after it: the key stays, so a handler's write
            // that moves the key makes the next walk rebuild.
            let base = std::mem::take(&mut cache.list);
            model.walk_cache = cache;
            model.arena.open_link_log();
            (base, model.arena.renumbers(), model.on_update_joins)
        };
        // Built on the first mid-walk join only: every frame placed when the walk began.
        let mut seen: Option<HashSet<FrameHandle>> = None;
        let fire = event::UpdateFire::new(&self.lua);
        let mut relinked: HashMap<FrameHandle, u64> = HashMap::new();
        let mut links = 0u64;
        let mut at = 0usize;
        loop {
            // The smaller of the list's next and the walk's own; a tie (a joined frame at a place
            // still in the list) takes the later insert, as the map's overwrite did.
            let next_extra = extra.first_key_value().map(|(p, _)| *p);
            let (place, h) = match (base.get(at), next_extra) {
                (None, None) => break,
                (Some(&b), None) => {
                    at += 1;
                    b
                }
                (Some(&b), Some(p)) if b.0 < p => {
                    at += 1;
                    b
                }
                (Some(&b), Some(p)) => {
                    if b.0 == p {
                        at += 1;
                    }
                    extra.pop_first().expect("peeked")
                }
                (None, Some(_)) => extra.pop_first().expect("peeked"),
            };
            let (on_update, kind_update) = {
                let mut model = self.model_mut();
                let Some(f) = model.arena.frame(h) else {
                    continue;
                };
                let here = f.effective_visible
                    && match place.2 {
                        0 => !relinked.contains_key(&h),
                        _ => relinked.get(&h) == Some(&place.3),
                    };
                let kind_update = f.kind.kind_update().filter(|_| here);
                let on_update = here
                    && model
                        .scripts
                        .get(&h)
                        .is_some_and(|s| s.contains("OnUpdate"));
                if here {
                    super::nameplate::update(&mut model, h, elapsed);
                }
                (on_update.then(|| model.frame_id(h)), kind_update)
            };
            if let Some(id) = on_update {
                let r = match &fire {
                    Ok(ctx) => event::fire_update_with(&self.lua, ctx, id, elapsed),
                    Err(_) => event::fire_update_handler(&self.lua, id, elapsed),
                };
                if let Err(e) = r {
                    self.push_error(e);
                }
            }
            if let Some(k) = kind_update {
                self.kind_update(k, h, elapsed);
            }
            let mut model = self.model_mut();
            for linked in model.arena.take_linked() {
                links += 1;
                relinked.insert(linked, links);
                let Some(f) = model.arena.frame(linked) else {
                    continue;
                };
                if (f.strata as u8, f.level) > (place.0, place.1) {
                    extra.insert((f.strata as u8, f.level, 1, links), linked);
                }
            }
            if model.on_update_joins != joins {
                joins = model.on_update_joins;
                if model.arena.renumbers() == renumbers {
                    let seen = seen.get_or_insert_with(|| base.iter().map(|&(_, h)| h).collect());
                    let joined: Vec<FrameHandle> = model
                        .on_update_frames
                        .iter()
                        .copied()
                        .filter(|h| !seen.contains(h) && !relinked.contains_key(h))
                        .collect();
                    for j in joined {
                        seen.insert(j);
                        let Some(f) = model.arena.frame(j).filter(|f| f.effective_visible) else {
                            continue;
                        };
                        let at = (f.strata as u8, f.level, 0, u64::from(f.insertion_seq));
                        if at > place {
                            extra.insert(at, j);
                        }
                    }
                }
            }
        }
        let mut model = self.model_mut();
        model.arena.close_link_log();
        model.walk_cache.list = base;
    }

    /// The walk as it ran before the cache (`WOW_PERF_UI_WALK=0`): the starting list rebuilt into
    /// a map every tick.
    fn update_walk_legacy(&mut self, elapsed: f32) {
        let mut ahead: BTreeMap<Place, FrameHandle> = BTreeMap::new();
        let (renumbers, mut joins, mut seen) = {
            let mut model = self.model_mut();
            // `SetScript` keeps the OnUpdate list; a destroyed frame's handle compacts out here.
            if model
                .on_update_frames
                .iter()
                .any(|&h| model.arena.frame(h).is_none())
            {
                let arena = &model.arena;
                let live: Vec<FrameHandle> = model
                    .on_update_frames
                    .iter()
                    .copied()
                    .filter(|&h| arena.frame(h).is_some())
                    .collect();
                model.on_update_frames = live;
            }
            // Only frames with an `OnUpdate` or a kind's own update do anything when walked.
            let mut seen = HashSet::new();
            // The plates' own update (`0x7cb950`) runs whether or not an addon set an `OnUpdate`.
            let plates: Vec<FrameHandle> = model.nameplates.frames().collect();
            for &h in model
                .on_update_frames
                .iter()
                .chain(model.arena.walked_kinds())
                .chain(&plates)
            {
                if let Some(f) = model.arena.frame(h).filter(|f| f.effective_visible) {
                    let place = (f.strata as u8, f.level, 0, u64::from(f.insertion_seq));
                    ahead.insert(place, h);
                    seen.insert(h);
                }
            }
            model.arena.open_link_log();
            (model.arena.renumbers(), model.on_update_joins, seen)
        };
        // Each frame linked during the walk, by the number of its latest link.
        let mut relinked: HashMap<FrameHandle, u64> = HashMap::new();
        let mut links = 0u64;
        while let Some((place, h)) = ahead.pop_first() {
            let (on_update, kind_update) = {
                let mut model = self.model_mut();
                let Some(f) = model.arena.frame(h) else {
                    continue;
                };
                // Still at this place: linked, and not relinked since the place was taken.
                let here = f.effective_visible
                    && match place.2 {
                        0 => !relinked.contains_key(&h),
                        _ => relinked.get(&h) == Some(&place.3),
                    };
                // Fixed before the `OnUpdate` runs: one virtual call does both, so a frame that
                // hides itself in its `OnUpdate` still takes its kind's update.
                let kind_update = f.kind.kind_update().filter(|_| here);
                let on_update = here
                    && model
                        .scripts
                        .get(&h)
                        .is_some_and(|s| s.contains("OnUpdate"));
                // The plate's override runs first and tail-calls the script (`0x7cb950`).
                if here {
                    super::nameplate::update(&mut model, h, elapsed);
                }
                (on_update.then(|| model.frame_id(h)), kind_update)
            };
            if let Some(id) = on_update {
                if let Err(e) = event::fire_update_handler(&self.lua, id, elapsed) {
                    self.push_error(e);
                }
            }
            if let Some(k) = kind_update {
                self.kind_update(k, h, elapsed);
            }
            let mut model = self.model_mut();
            for linked in model.arena.take_linked() {
                links += 1;
                relinked.insert(linked, links);
                let Some(f) = model.arena.frame(linked) else {
                    continue;
                };
                if (f.strata as u8, f.level) > (place.0, place.1) {
                    ahead.insert((f.strata as u8, f.level, 1, links), linked);
                }
            }
            // A frame that gained an `OnUpdate` keeps its place if the walk has not passed it. Its
            // stamp compares with the walk's only while no renumber came between; else it waits.
            if model.on_update_joins != joins {
                joins = model.on_update_joins;
                if model.arena.renumbers() == renumbers {
                    let joined: Vec<FrameHandle> = model
                        .on_update_frames
                        .iter()
                        .copied()
                        .filter(|h| !seen.contains(h) && !relinked.contains_key(h))
                        .collect();
                    for j in joined {
                        seen.insert(j);
                        let Some(f) = model.arena.frame(j).filter(|f| f.effective_visible) else {
                            continue;
                        };
                        let at = (f.strata as u8, f.level, 0, u64::from(f.insertion_seq));
                        if at > place {
                            ahead.insert(at, j);
                        }
                    }
                }
            }
        }
        self.model_mut().arena.close_link_log();
    }

    /// A kind's engine work after its `OnUpdate`, in its place in the walk.
    fn kind_update(&mut self, kind: KindUpdate, h: FrameHandle, elapsed: f32) {
        match kind {
            // The flush (`0x77a7a1`), so the events an edit raised fire in the box's place, then
            // the caret blink.
            KindUpdate::EditBox => editbox::update(&self.lua, h, elapsed),
            // The fade (`0x530b9c`), whose end hides the tooltip in its place.
            KindUpdate::Tooltip => tooltip::update(&self.lua, h, elapsed),
            // The scene clock (`0x76d843`), whose completions fire `OnAnimFinished` here.
            KindUpdate::Model => self.advance_pane(h, elapsed),
            // The line fades (`0x7862b0`, `0x788476`), counted only while the frame is shown.
            KindUpdate::MessageFrame | KindUpdate::ScrollingMessageFrame => {
                messageframe::update(&mut self.model_mut(), h, elapsed);
                messageframe::fire_scroll_changes(&self.lua, h);
            }
            // A marked range's recompute (`0x787152`), whose change fires `OnScrollRangeChanged`.
            KindUpdate::ScrollFrame => scrollframe::update(&self.lua, h),
            // The fill (`0x783449`), the bar texture's coordinates written in the frame's place.
            KindUpdate::StatusBar => statusbar::update(&mut self.model_mut(), h),
        }
    }
}
