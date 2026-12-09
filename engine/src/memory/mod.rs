//! Hippocampal-entorhinal-inspired temporal context and sequence/replay circuits.
//!
//! Leaky context, efference copy and replay use recent neural activity and
//! contacts in the shared lattice, not an external store of task solutions.

pub mod prediction;
pub(crate) mod temporal_context;
