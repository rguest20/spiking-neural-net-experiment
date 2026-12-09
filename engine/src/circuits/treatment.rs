//! Explicit research control: construction-time threshold diversity, optional
//! sleep-time threshold regulation, and work measurement (`MeasuredLattice`).
//!
//! This is a scientific intervention installed by an experiment harness. It is
//! not part of the ordinary environment interface.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use crate::lattice::Edge;
use crate::node::Id;
use crate::math::ordmap::OrdMap;
use crate::math::rng::PyRandom;

pub const SLEEP_INTERVAL: i64 = 32;

#[derive(Clone)]
pub struct Treatment {
    pub spread: f64,
    pub rng: PyRandom,
    pub sleep_on_reset: bool,
    pub track_paths: bool,
    /// Construction thresholds, in installation order.
    pub original: OrdMap<Id, f64>,
    pub initial: HashMap<Id, f64>,
    pub training: bool,
    pub window: i64,
    /// Work counters in first-use order, like a Python `Counter`.
    pub work: Vec<(&'static str, i64)>,
    pub spike_counts: HashMap<Id, i64>,
    pub blank_spikes: HashMap<Id, i64>,
    pub propagated: HashSet<Edge>,
    pub sleep_seconds: f64,
}

impl Treatment {
    pub fn new(seed: i128, spread: f64, sleep_on_reset: bool, track_paths: bool) -> Self {
        Treatment {
            spread,
            rng: PyRandom::new(seed),
            sleep_on_reset,
            track_paths,
            original: OrdMap::new(),
            initial: HashMap::new(),
            training: false,
            window: 0,
            work: Vec::new(),
            spike_counts: HashMap::new(),
            blank_spikes: HashMap::new(),
            propagated: HashSet::new(),
            sleep_seconds: 0.0,
        }
    }

    pub fn count(&mut self, key: &'static str, amount: i64) {
        match self.work.iter_mut().find(|(k, _)| *k == key) {
            Some(entry) => entry.1 += amount,
            None => self.work.push((key, amount)),
        }
    }

    /// Multiplicative threshold factor for a newly measured cell; consumes a draw only with diversity.
    pub fn variation(&mut self) -> Option<f64> {
        if self.spread != 0.0 {
            Some(1.0 + self.spread * self.rng.uniform(-1.0, 1.0))
        } else {
            None
        }
    }

    pub fn timer() -> Instant {
        Instant::now()
    }
}
