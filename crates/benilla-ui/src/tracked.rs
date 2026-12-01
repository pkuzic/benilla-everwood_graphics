//! MONKEY (perf P4): [`Tracked`], a value whose every mutable access is counted, so a reader that
//! saw a count can tell that nothing changed since without looking at the value. It backs the UI
//! paint's draw key ([`crate::script::UiScript::draw_key`]): the extract's inputs are held in
//! `Tracked` maps, which give out `&mut` only through counting methods. There is no `DerefMut`, so
//! the compiler finds every write; a write site that needs the bare map calls [`Tracked::as_mut`],
//! which counts once, conservatively, for whatever that borrow then does.
//!
//! Each count also keeps the caller's source line ([`Tracked::last_change`]), so the paint's
//! `WOW_PERF_UI_DIRTY_LOG=1` can name the write that cost a frame its skip.

use std::borrow::Borrow;
use std::collections::hash_map::{Entry, IterMut, ValuesMut};
use std::collections::HashMap;
use std::hash::Hash;
use std::ops::Deref;
use std::panic::Location;

/// A value with a change counter; reads go through `Deref`, writes through the counting methods.
#[derive(Clone, Debug, Default)]
pub struct Tracked<T> {
    value: T,
    changes: u64,
    last: Option<&'static Location<'static>>,
}

impl<T> Deref for Tracked<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T> Tracked<T> {
    pub fn new(value: T) -> Tracked<T> {
        Tracked {
            value,
            changes: 0,
            last: None,
        }
    }

    /// How many counted writes there were; equal across two reads means no write between them.
    #[inline]
    pub fn changes(&self) -> u64 {
        self.changes
    }

    /// Where the last counted write came from.
    pub fn last_change(&self) -> Option<&'static Location<'static>> {
        self.last
    }

    /// Count a write the caller makes some other way.
    #[inline]
    #[track_caller]
    pub fn note(&mut self) {
        self.changes = self.changes.wrapping_add(1);
        self.last = Some(Location::caller());
    }

    /// The bare value, mutably, counted once whatever the borrow does.
    #[inline]
    #[track_caller]
    pub fn as_mut(&mut self) -> &mut T {
        self.note();
        &mut self.value
    }

    /// Replace the value, counted.
    #[track_caller]
    pub fn set(&mut self, value: T) {
        self.note();
        self.value = value;
    }
}

impl<K: Eq + Hash, V> Tracked<HashMap<K, V>> {
    /// `HashMap::get_mut`, counted when the key is there.
    #[inline]
    #[track_caller]
    pub fn get_mut<Q>(&mut self, k: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if self.value.contains_key(k) {
            self.note();
        }
        self.value.get_mut(k)
    }

    /// `HashMap::entry`, counted.
    #[inline]
    #[track_caller]
    pub fn entry(&mut self, k: K) -> Entry<'_, K, V> {
        self.note();
        self.value.entry(k)
    }

    /// `HashMap::insert`, counted.
    #[inline]
    #[track_caller]
    pub fn insert(&mut self, k: K, v: V) -> Option<V> {
        self.note();
        self.value.insert(k, v)
    }

    /// `HashMap::remove`, counted when something went.
    #[inline]
    #[track_caller]
    pub fn remove<Q>(&mut self, k: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let out = self.value.remove(k);
        if out.is_some() {
            self.note();
        }
        out
    }

    /// `HashMap::retain` over shared values, counted when something went. A retain that edits
    /// values goes through [`Tracked::as_mut`].
    #[track_caller]
    pub fn retain(&mut self, mut keep: impl FnMut(&K, &V) -> bool) {
        let before = self.value.len();
        self.value.retain(|k, v| keep(k, v));
        if self.value.len() != before {
            self.note();
        }
    }

    /// `HashMap::values_mut`, counted.
    #[track_caller]
    pub fn values_mut(&mut self) -> ValuesMut<'_, K, V> {
        self.note();
        self.value.values_mut()
    }

    /// `HashMap::iter_mut`, counted.
    #[track_caller]
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        self.note();
        self.value.iter_mut()
    }

    /// `HashMap::clear`, counted when it held anything.
    #[track_caller]
    pub fn clear(&mut self) {
        if !self.value.is_empty() {
            self.note();
        }
        self.value.clear();
    }
}

impl<T: PartialEq> PartialEq for Tracked<T> {
    fn eq(&self, other: &Tracked<T>) -> bool {
        self.value == other.value
    }
}

impl<K: Eq + Hash, V: PartialEq> PartialEq<HashMap<K, V>> for Tracked<HashMap<K, V>> {
    fn eq(&self, other: &HashMap<K, V>) -> bool {
        self.value == *other
    }
}

#[cfg(test)]
mod tests {
    use super::Tracked;
    use std::collections::HashMap;

    #[test]
    fn every_write_counts_and_reads_do_not() {
        let mut m: Tracked<HashMap<u32, u32>> = Tracked::default();
        let mut n = m.changes();
        let mut bumped = |m: &Tracked<HashMap<u32, u32>>, what: &str| {
            assert!(m.changes() > n, "{what} counts");
            n = m.changes();
        };
        m.insert(1, 1);
        bumped(&m, "insert");
        *m.entry(2).or_default() += 1;
        bumped(&m, "entry");
        *m.get_mut(&1).unwrap() = 5;
        bumped(&m, "get_mut");
        m.values_mut().for_each(|v| *v += 1);
        bumped(&m, "values_mut");
        m.iter_mut().for_each(|(_, v)| *v += 1);
        bumped(&m, "iter_mut");
        m.as_mut().insert(3, 3);
        bumped(&m, "as_mut");
        m.retain(|&k, _| k != 3);
        bumped(&m, "retain that drops");
        m.remove(&2);
        bumped(&m, "remove that drops");
        m.set(HashMap::new());
        bumped(&m, "set");
        m.insert(9, 9);
        bumped(&m, "insert");
        m.clear();
        bumped(&m, "clear");
        // Reads and no-op writes do not.
        let still = m.changes();
        let _ = m.get(&1);
        let _ = m.len();
        assert!(m.get_mut(&1).is_none());
        assert!(m.remove(&1).is_none());
        m.retain(|_, _| true);
        m.clear();
        assert_eq!(m.changes(), still);
        assert!(m.last_change().is_some_and(|l| l.file().ends_with("tracked.rs")));
    }
}
