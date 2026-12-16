//! Subset of `microsolv-core/src/nep4.rs` (multi-step-reactions-harness, MIT): only the
//! solute-solvent embedding constant that the qdock-lite rigid pair energy uses. The NEP4/NEP5
//! model loader and evaluator (and the 6-DOF embedding refine that needs the remaining
//! embedding constants) are not included.

/// Exponent of the exponential VdW wall of the analytical solute-solvent embedding potential.
pub(crate) const EMBED_BETA_REP: f64 = 15.0;
