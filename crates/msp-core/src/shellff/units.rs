//! Unit conversions between the crate-facing convention (Angstrom, eV, e) and the
//! atomic units (bohr, hartree, e) used inside the shellff kernels.

pub const BOHR_TO_ANGSTROM: f64 = 0.529177210903;
pub const ANGSTROM_TO_BOHR: f64 = 1.0 / BOHR_TO_ANGSTROM;
pub const HARTREE_TO_EV: f64 = 27.211386245988;
pub const EV_TO_HARTREE: f64 = 1.0 / HARTREE_TO_EV;
