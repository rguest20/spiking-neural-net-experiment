//! Error-driven growth of conjunction cells (`ConjunctionGrowth`).

use std::collections::HashMap;

use crate::lattice::Lattice;
use crate::node::Id;
use crate::math::ordmap::OrdMap;

#[derive(Clone, Copy, Default)]
pub struct PairStatistic {
    pub error: f64,
    pub count: i64,
}

#[derive(Clone)]
pub struct ConjunctionGrowth {
    pub rate: f64,
    pub threshold: f64,
    pub minimum: i64,
    pub pairs: HashMap<(Id, Id), PairStatistic>,
    pub grown: OrdMap<(Id, Id), Id>,
}

impl ConjunctionGrowth {
    pub fn new(threshold: f64) -> Self {
        ConjunctionGrowth { rate: 0.2, threshold, minimum: 8, pairs: HashMap::new(), grown: OrdMap::new() }
    }

    /// Observe co-active pairs; `active` is sorted by position by the caller.
    pub fn observe(
        &mut self,
        lattice: &Lattice,
        active: &[Id],
        error: f64,
        relative_drive: Option<&HashMap<Id, f64>>,
        existing: Option<&OrdMap<(Id, Id), Id>>,
    ) -> Option<(Id, Id)> {
        let mut active = active.to_vec();
        lattice.sort_by_pos(&mut active);
        let mut best = None;
        let mut best_error = 0.0;
        for (index, &first) in active.iter().enumerate() {
            for &second in &active[index + 1..] {
                let pair = (first, second);
                if self.grown.contains(&pair) || existing.is_some_and(|e| e.contains(&pair)) {
                    continue;
                }
                let statistic = self.pairs.entry(pair).or_default();
                let mut signal = error;
                if let Some(drive) = relative_drive {
                    // Prefer a weakly represented feature alongside a stronger contributor.
                    signal *= (drive[&first] - drive[&second]).abs();
                }
                statistic.error += self.rate * (signal - statistic.error);
                statistic.count += 1;
                if statistic.count >= self.minimum && statistic.error.abs() >= self.threshold && statistic.error.abs() > best_error {
                    best = Some(pair);
                    best_error = statistic.error.abs();
                }
            }
        }
        best
    }
}
