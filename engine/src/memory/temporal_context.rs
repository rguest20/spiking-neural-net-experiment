//! Recurrent sensory activity and local context affinity for consolidated readout contacts.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::node::Pos;

pub type ContextPattern = Arc<[(Pos, f64)]>;

const TRACE_TICKS: f64 = 256.0;
const TRACE_INPUT_STEP: f64 = 0.025;
const CURRENT_INPUT_GAIN: f64 = 0.4;

#[derive(Clone, Default)]
pub struct TemporalContext {
    slow: BTreeMap<Pos, f64>,
    pub pattern: ContextPattern,
    last_tick: Option<i64>,
}

impl TemporalContext {
    pub fn observe(&mut self, mut active: Vec<Pos>, tick: i64) {
        active.sort_unstable();
        active.dedup();
        let elapsed = self
            .last_tick
            .map_or(1, |previous| (tick - previous).max(1));
        let retain = (-(elapsed as f64) / TRACE_TICKS).exp();
        self.last_tick = Some(tick);
        for value in self.slow.values_mut() {
            *value *= retain;
        }
        self.slow.retain(|_, value| *value >= 1e-6);
        for &position in &active {
            *self.slow.entry(position).or_default() += TRACE_INPUT_STEP;
        }

        let length = self
            .slow
            .values()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        let input = CURRENT_INPUT_GAIN / (active.len().max(1) as f64).sqrt();
        let mut mixed: Vec<_> = self
            .slow
            .iter()
            .map(|(&position, &value)| {
                let immediate = if active.binary_search(&position).is_ok() {
                    input
                } else {
                    0.0
                };
                (
                    position,
                    (1.0 - CURRENT_INPUT_GAIN) * value / length + immediate,
                )
            })
            .collect();
        let length = mixed
            .iter()
            .map(|(_, v)| v * v)
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        for (_, value) in &mut mixed {
            *value /= length;
        }
        self.pattern = mixed.into();
    }

    pub fn gain(&self, anchor: &ContextPattern) -> f64 {
        if self.pattern.is_empty() {
            return 1.0;
        }
        let mut left = self.pattern.iter().peekable();
        let mut right = anchor.iter().peekable();
        let mut overlap = 0.0;
        while let (Some((pos, value)), Some((other, reference))) = (left.peek(), right.peek()) {
            match pos.cmp(other) {
                std::cmp::Ordering::Less => {
                    left.next();
                }
                std::cmp::Ordering::Greater => {
                    right.next();
                }
                std::cmp::Ordering::Equal => {
                    overlap += value * reference;
                    left.next();
                    right.next();
                }
            }
        }
        let similarity = overlap.clamp(0.0, 1.0);
        0.35 + 0.65 * similarity * similarity * similarity
    }
}
