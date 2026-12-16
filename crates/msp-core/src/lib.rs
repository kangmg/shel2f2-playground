//! `msp_core`: Rust core of microsolvation-playground.
//!
//! Extracted from multi-step-reactions-harness `crates/microsolv-core` (MIT):
//! - `shellff`: polarizable intermolecular + intramolecular force field (verbatim copy)
//! - `qdock`, `multipole_gk`: qdock-lite rigid placement (He/Kr dual-probe basins, beam growth,
//!   PT-MC, rigid polish) and the per-element tables it relies on
//! - `embed`: the one embedding constant of `nep4.rs` that qdock needs
//!
//! New here: `table_json` (released-table loader), `refdata` (ported Stage-0 reference data),
//! `topo` (fragments, formal charges), `model`, `optimize` (generic L-BFGS) and `microsolv`
//! (iterative growth). The Python bindings (feature `python`) implement the `msp_core` API of
//! `DESIGN.md`.

pub mod embed;
pub mod microsolv;
pub mod model;
pub mod multipole_gk;
pub mod optimize;
pub mod qdock;
pub mod refdata;
pub mod shellff;
pub mod table_json;
pub mod topo;

/// Run a parallel section (the harness sizes a cached pool from the scheduler environment;
/// here rayon's global pool, sized by `RAYON_NUM_THREADS`, is used).
#[cfg(feature = "rayon")]
pub(crate) fn run_in_rayon_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    f()
}

#[cfg(feature = "python")]
mod python;
