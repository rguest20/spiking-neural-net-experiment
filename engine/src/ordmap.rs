//! An insertion-ordered map with Python `dict` semantics.
//!
//! Updating an existing key keeps its position; deleting and reinserting a key
//! moves it to the end. Several reductions in the brain depend on that order.

use std::collections::HashMap;
use std::hash::Hash;

#[derive(Clone)]
pub struct OrdMap<K: Eq + Hash + Copy, V: Copy> {
    entries: Vec<Option<(K, V)>>,
    index: HashMap<K, usize>,
}

impl<K: Eq + Hash + Copy, V: Copy> Default for OrdMap<K, V> {
    fn default() -> Self {
        OrdMap { entries: Vec::new(), index: HashMap::new() }
    }
}

impl<K: Eq + Hash + Copy, V: Copy> OrdMap<K, V> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn contains(&self, key: &K) -> bool {
        self.index.contains_key(key)
    }

    pub fn get(&self, key: &K) -> Option<V> {
        self.index.get(key).map(|&i| self.entries[i].unwrap().1)
    }

    pub fn insert(&mut self, key: K, value: V) {
        if let Some(&i) = self.index.get(&key) {
            self.entries[i] = Some((key, value));
        } else {
            self.index.insert(key, self.entries.len());
            self.entries.push(Some((key, value)));
        }
    }

    pub fn remove(&mut self, key: &K) -> Option<V> {
        let i = self.index.remove(key)?;
        let old = self.entries[i].take().map(|(_, v)| v);
        if self.entries.len() > 32 && self.index.len() * 2 < self.entries.len() {
            self.compact();
        }
        old
    }

    fn compact(&mut self) {
        self.entries.retain(|entry| entry.is_some());
        self.index.clear();
        for (i, entry) in self.entries.iter().enumerate() {
            self.index.insert(entry.unwrap().0, i);
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.index.clear();
    }

    /// A snapshot of the entries in insertion order.
    pub fn items(&self) -> Vec<(K, V)> {
        self.entries.iter().flatten().copied().collect()
    }

    pub fn iter(&self) -> impl Iterator<Item = (K, V)> + '_ {
        self.entries.iter().flatten().copied()
    }

    pub fn keys(&self) -> Vec<K> {
        self.iter().map(|(k, _)| k).collect()
    }
}
