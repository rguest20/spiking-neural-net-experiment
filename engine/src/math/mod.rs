//! Deterministic numerical primitives shared by the neural domains.
//!
//! These preserve CPython's iteration, arithmetic and RNG behaviour; they
//! model no biological mechanism and own no neural state.

pub mod ordmap;
pub mod pymath;
pub mod rng;
