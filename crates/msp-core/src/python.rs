//! PyO3 bindings: the `msp_core` API of `DESIGN.md`.
#![allow(clippy::useless_conversion)]

use std::sync::{Arc, Mutex};

use numpy::{AllowTypeChange, PyArray1, PyArray2, PyArrayLike2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::microsolv::{self, MicrosolvOptions, Progress};
use crate::model::{build_model_with_overlay, isolated_charges, total_dipole};
use crate::optimize::{Eval, Lbfgs, LbfgsOptions};
use crate::shellff::pbc::{
    cuda_device_count, cuda_is_available, eval_model_pbc_with_dynamics, ChargeDynamics, PbcBackend,
};
use crate::shellff::units::ANGSTROM_TO_BOHR;
use crate::shellff::{
    detect_fragments_pbc, unwrap_positions_pbc, FarFieldMode, GraphReference, PbcOptions,
    PbcRecipMethod, ShellOptions, ShellffModel, SolidOverlaySpec,
};
use crate::table_json::{typed_table_from_json, LoadedTable, DEFAULT_TABLE_JSON};
use crate::topo::{assign_formal_charges, detect_fragments};

fn verr(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn points(arr: &PyArrayLike2<'_, f64, AllowTypeChange>, n: Option<usize>, what: &str) -> PyResult<Vec<[f64; 3]>> {
    let a = arr.as_array();
    if a.ncols() != 3 || n.is_some_and(|n| a.nrows() != n) {
        return Err(verr(format!(
            "{what} must have shape ({}, 3), got {:?}",
            n.map_or("N".to_string(), |n| n.to_string()),
            a.shape()
        )));
    }
    let v: Vec<[f64; 3]> = a.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
    if v.iter().flatten().any(|x| !x.is_finite()) {
        return Err(verr(format!("{what} must be finite")));
    }
    Ok(v)
}

fn rows<'py>(py: Python<'py>, v: &[[f64; 3]]) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a = numpy::ndarray::Array2::from_shape_vec((v.len(), 3), v.iter().flatten().copied().collect())
        .map_err(verr)?;
    Ok(PyArray2::from_owned_array_bound(py, a))
}

fn vec1<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_slice_bound(py, v)
}

/// A released shellff parameter table.
#[pyclass(name = "ShellffTable", module = "msp_core", frozen)]
#[derive(Clone)]
struct PyShellffTable {
    inner: Arc<LoadedTable>,
}

#[pymethods]
impl PyShellffTable {
    /// Parse the JSON text of a released table (`shellff-parameters`, format_version 2).
    #[staticmethod]
    fn from_json(text: &str) -> PyResult<Self> {
        Ok(Self {
            inner: Arc::new(typed_table_from_json(text).map_err(verr)?),
        })
    }

    /// The table shipped inside the extension (2026.12.10).
    #[staticmethod]
    fn default() -> PyResult<Self> {
        Self::from_json(DEFAULT_TABLE_JSON)
    }

    #[getter]
    fn table_version(&self) -> String {
        self.inner.table_version.clone()
    }

    #[getter]
    fn typing_version(&self) -> String {
        self.inner.table.typing_version.clone()
    }

    #[getter]
    fn status(&self) -> String {
        self.inner.status.clone()
    }

    #[getter]
    fn has_solid_overlay(&self) -> bool {
        self.inner.solid_overlay.is_some()
    }

    #[getter]
    fn solid_overlay_name(&self) -> Option<String> {
        self.inner.solid_overlay.as_ref().map(|o| o.name.clone())
    }

    /// Return a new table with a `shellff-solid-overlay-1` JSON attached (all base molecular
    /// parameters remain frozen and bit-identical).
    fn with_solid_overlay(&self, overlay_json: &str) -> PyResult<Self> {
        let ov = SolidOverlaySpec::from_json(overlay_json).map_err(verr)?;
        Ok(Self {
            inner: Arc::new(self.inner.with_solid_overlay(ov)),
        })
    }

    fn __repr__(&self) -> String {
        match &self.inner.solid_overlay {
            Some(ov) => format!(
                "ShellffTable(table_version={:?}, solid_overlay={:?})",
                self.inner.table_version, ov.name
            ),
            None => format!("ShellffTable(table_version={:?})", self.inner.table_version),
        }
    }
}

fn parse_z(z: &Bound<'_, PyAny>) -> PyResult<Vec<i32>> {
    let v: Vec<i64> = z.extract()?;
    v.into_iter()
        .map(|x| i32::try_from(x).ok().filter(|&x| x > 0).ok_or_else(|| verr("atomic numbers must be positive")))
        .collect()
}

fn parse_fragments(f: Option<&Bound<'_, PyAny>>, z: &[i32], pos: &[[f64; 3]]) -> PyResult<Vec<u32>> {
    match f {
        Some(f) if !f.is_none() => {
            let v: Vec<i64> = f.extract()?;
            if v.len() != z.len() {
                return Err(verr("fragment_ids must match z length"));
            }
            v.into_iter()
                .map(|x| u32::try_from(x).map_err(|_| verr("fragment_ids must be >= 0")))
                .collect()
        }
        _ => detect_fragments(z, pos).map_err(verr),
    }
}

/// Per-atom formal charges: an array (per atom), a number (total charge, distributed by
/// `topo::assign_formal_charges`) or None (all zero).
fn parse_formal(
    q: Option<&Bound<'_, PyAny>>,
    z: &[i32],
    pos: &[[f64; 3]],
    frag: &[u32],
) -> PyResult<Vec<f64>> {
    match q {
        None => assign_formal_charges(z, pos, frag, 0.0).map_err(verr),
        Some(q) if q.is_none() => assign_formal_charges(z, pos, frag, 0.0).map_err(verr),
        Some(q) => {
            if let Ok(total) = q.extract::<f64>() {
                if q.hasattr("__len__")? {
                    // 0-d numpy arrays extract as numbers but are not per-atom lists
                    if let Ok(v) = q.extract::<Vec<f64>>() {
                        return per_atom(v, z.len());
                    }
                }
                return assign_formal_charges(z, pos, frag, total).map_err(verr);
            }
            per_atom(q.extract::<Vec<f64>>()?, z.len())
        }
    }
}

fn per_atom(v: Vec<f64>, n: usize) -> PyResult<Vec<f64>> {
    if v.len() != n {
        return Err(verr("formal_charges must match z length"));
    }
    Ok(v)
}

/// shellff model: topology, atom types, electronegativities and intramolecular parameters
/// are fixed at the reference geometry `pos` and reused for every evaluation.
///
/// `ShellffModel(table, z, pos, fragment_ids=None, formal_charges=None)`; `fragment_ids=None`
/// detects fragments from covalent connectivity; `formal_charges` is a per-atom array, a total
/// charge (number) or None (neutral).
#[pyclass(name = "ShellffModel", module = "msp_core", frozen)]
struct PyShellffModel {
    inner: Arc<ShellffModel>,
    z: Vec<i32>,
    frag: Vec<u32>,
    qf: Vec<f64>,
}

fn parse_cell(cell: Option<&Bound<'_, PyAny>>) -> PyResult<Option<[[f64; 3]; 3]>> {
    match cell {
        None => Ok(None),
        Some(c) if c.is_none() => Ok(None),
        Some(c) => {
            let arr: PyArrayLike2<'_, f64, AllowTypeChange> = c.extract()?;
            let pts = points(&arr, Some(3), "cell")?;
            Ok(Some([pts[0], pts[1], pts[2]]))
        }
    }
}

fn mat3<'py>(py: Python<'py>, m: &[[f64; 3]; 3]) -> PyResult<Bound<'py, PyArray2<f64>>> {
    rows(py, m)
}

fn parse_slab_axis(slab_axis: Option<&Bound<'_, PyAny>>) -> PyResult<Option<usize>> {
    match slab_axis {
        None => Ok(None),
        Some(v) if v.is_none() => Ok(None),
        Some(v) => {
            if v.is_instance_of::<pyo3::types::PyBool>() {
                return Err(verr("slab_axis must be None, 0/1/2, or 'x'/'y'/'z' (not bool)"));
            }
            if let Ok(idx) = v.extract::<i64>() {
                return match idx {
                    0..=2 => Ok(Some(idx as usize)),
                    _ => Err(verr("slab_axis integer must be 0, 1, or 2")),
                };
            }
            if let Ok(s) = v.extract::<String>() {
                return match s.to_ascii_lowercase().as_str() {
                    "x" | "a" | "0" => Ok(Some(0)),
                    "y" | "b" | "1" => Ok(Some(1)),
                    "z" | "c" | "2" => Ok(Some(2)),
                    _ => Err(verr(format!(
                        "unknown slab_axis {s:?}; expected 0/1/2 or 'x'/'y'/'z'"
                    ))),
                };
            }
            Err(verr("slab_axis must be None, 0/1/2, or 'x'/'y'/'z'"))
        }
    }
}

fn parse_pbc_backend(spec: &str) -> PyResult<PbcBackend> {
    let s = spec.trim().to_ascii_lowercase();
    if s == "cpu" {
        return Ok(PbcBackend::Cpu);
    }
    if s == "cuda" {
        return Ok(PbcBackend::cuda(0));
    }
    if s == "cuda-mixed" {
        return Ok(PbcBackend::cuda_mixed(0));
    }
    if let Some(rest) = s.strip_prefix("cuda:") {
        let dev: i32 = rest.parse().map_err(|_| {
            verr(format!(
                "invalid CUDA device in pbc_backend {spec:?}; expected 'cuda:N' with non-negative integer N"
            ))
        })?;
        if dev < 0 {
            return Err(verr("CUDA device index must be >= 0"));
        }
        return Ok(PbcBackend::cuda(dev));
    }
    if let Some(rest) = s.strip_prefix("cuda-mixed:") {
        let dev: i32 = rest.parse().map_err(|_| {
            verr(format!(
                "invalid CUDA device in pbc_backend {spec:?}; expected 'cuda-mixed:N' with non-negative integer N"
            ))
        })?;
        if dev < 0 {
            return Err(verr("CUDA device index must be >= 0"));
        }
        return Ok(PbcBackend::cuda_mixed(dev));
    }
    Err(verr(format!(
        "pbc_backend must be 'cpu', 'cuda', 'cuda:N', 'cuda-mixed', or 'cuda-mixed:N' (got {spec:?})"
    )))
}

#[allow(clippy::too_many_arguments)]
fn parse_pbc_options(
    r_cut_ewald: Option<f64>,
    r_cut_disp: Option<f64>,
    ewald_tol: Option<f64>,
    pbc_method: Option<&str>,
    spme_grid_spacing: Option<f64>,
    spme_order: Option<usize>,
    slab_axis: Option<usize>,
) -> PyResult<PbcOptions> {
    let mut opts = match pbc_method.map(|s| s.to_ascii_lowercase()).as_deref() {
        None | Some("direct") | Some("exact") => PbcOptions::default(),
        Some("spme") | Some("pme") => PbcOptions::spme(),
        Some(other) => {
            return Err(verr(format!(
                "unknown pbc_method {other:?}; expected 'direct' or 'spme'"
            )));
        }
    };
    if let Some(v) = r_cut_ewald {
        opts.r_cut_ewald = v * ANGSTROM_TO_BOHR;
    }
    if let Some(v) = r_cut_disp {
        opts.r_cut_disp = v * ANGSTROM_TO_BOHR;
    }
    if let Some(v) = ewald_tol {
        opts.ewald_tol = v;
    }
    if let PbcRecipMethod::Spme {
        ref mut grid_spacing,
        ref mut spline_order,
    } = opts.recip_method
    {
        if let Some(gs) = spme_grid_spacing {
            *grid_spacing = gs * ANGSTROM_TO_BOHR;
        }
        if let Some(ord) = spme_order {
            *spline_order = ord;
        }
    }
    opts.slab_axis = slab_axis;
    opts.validate().map_err(verr)?;
    Ok(opts)
}

#[allow(clippy::too_many_arguments)]
fn parse_shell_options_override(
    base: ShellOptions,
    far_field: Option<&str>,
    fmm_theta: Option<f64>,
    fmm_leaf_size: Option<usize>,
    cutoff_rcut: Option<f64>,
    cutoff_alpha: Option<f64>,
    warm_start_order: Option<usize>,
    pcg_tol: Option<f64>,
    tcg_steps: Option<usize>,
) -> PyResult<ShellOptions> {
    let mut opts = base;
    match far_field.map(|s| s.to_ascii_lowercase()).as_deref() {
        None | Some("exact") => {}
        Some("fmm") | Some("tree") => {
            let theta = fmm_theta.unwrap_or(0.45);
            let leaf_size = fmm_leaf_size.unwrap_or(32);
            if !(theta.is_finite() && theta > 0.0 && theta < 1.0) {
                return Err(verr("fmm_theta must be finite and in (0, 1)"));
            }
            if leaf_size == 0 {
                return Err(verr("fmm_leaf_size must be >= 1"));
            }
            opts.far_field = FarFieldMode::Fmm { theta, leaf_size };
        }
        Some("cutoff") | Some("wolf") => {
            let r_cut = cutoff_rcut.unwrap_or(12.0) * ANGSTROM_TO_BOHR;
            let alpha = cutoff_alpha.unwrap_or(0.25) / ANGSTROM_TO_BOHR;
            if !(r_cut.is_finite() && r_cut > 0.0) {
                return Err(verr("cutoff_rcut must be finite and > 0"));
            }
            if !(alpha.is_finite() && alpha >= 0.0) {
                return Err(verr("cutoff_alpha must be finite and >= 0"));
            }
            opts.far_field = FarFieldMode::Cutoff { r_cut, alpha };
        }
        Some(other) => {
            return Err(verr(format!(
                "unknown far_field {other:?}; expected 'exact', 'fmm', or 'cutoff'"
            )));
        }
    }
    if let Some(ord) = warm_start_order {
        if ord == 0 || ord > 6 {
            return Err(verr("warm_start_order must be in 1..=6"));
        }
        opts.warm_start_order = ord;
    }
    if let Some(tol) = pcg_tol {
        if !(tol.is_finite() && tol > 0.0) {
            return Err(verr("pcg_tol must be finite and > 0"));
        }
        opts.pcg_tol = tol;
    }
    if let Some(steps) = tcg_steps {
        opts.tcg_steps = steps;
    }
    Ok(opts)
}

impl PyShellffModel {
    #[allow(clippy::too_many_arguments)]
    fn eval_pbc_dict<'py>(
        &self,
        py: Python<'py>,
        pos: &[[f64; 3]],
        cell: &[[f64; 3]; 3],
        pbc_opts: PbcOptions,
        shell_opts: ShellOptions,
        backend: PbcBackend,
        electric_field: [f64; 3],
        dynamics: Option<ChargeDynamics>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let model = &self.inner;
        let r = py
            .allow_threads(|| {
                eval_model_pbc_with_dynamics(
                    model, pos, cell, pbc_opts, shell_opts, backend, electric_field, dynamics,
                )
            })
            .map_err(verr)?;
        let d = PyDict::new_bound(py);
        d.set_item("energy", r.energy_ev)?;
        d.set_item("forces", rows(py, &r.forces)?)?;
        d.set_item("virial", mat3(py, &r.virial_ev)?)?;
        d.set_item("stress", mat3(py, &r.stress_ev_a3)?)?;
        d.set_item("charges", vec1(py, &r.charges))?;
        d.set_item("dipoles", rows(py, &r.dipoles)?)?;
        d.set_item("pcg_iters", r.stats.pcg_iterations)?;
        if let Some(info) = r.prediction {
            d.set_item("charge_prediction", info.mode.as_str())?;
            d.set_item("charge_residual", info.relative_residual)?;
        }
        let t = &r.terms;
        let terms = PyDict::new_bound(py);
        for (k, v) in [
            ("charge_functional", t.charge_functional),
            ("exchange_repulsion", t.exchange_repulsion),
            ("dispersion", t.dispersion),
            ("inter", t.inter()),
            ("intra", t.intra.total()),
        ] {
            terms.set_item(k, v)?;
        }
        d.set_item("terms", terms)?;
        Ok(d)
    }

    fn eval_dict<'py>(
        &self,
        py: Python<'py>,
        pos: &[[f64; 3]],
        shell_opts: ShellOptions,
    ) -> PyResult<Bound<'py, PyDict>> {
        let model = &self.inner;
        let r = py
            .allow_threads(|| model.eval_with_options(pos, shell_opts))
            .map_err(verr)?;
        let d = PyDict::new_bound(py);
        d.set_item("energy", r.energy_ev)?;
        d.set_item("forces", rows(py, &r.forces)?)?;
        d.set_item("charges", vec1(py, &r.charges))?;
        d.set_item("dipoles", rows(py, &r.dipoles)?)?;
        d.set_item("dipole", vec1(py, &total_dipole(&r, pos)))?;
        d.set_item("pcg_iters", r.stats.pcg_iterations)?;
        let t = &r.terms;
        let terms = PyDict::new_bound(py);
        for (k, v) in [
            ("charge_functional", t.charge_functional),
            ("exchange_repulsion", t.exchange_repulsion),
            ("dispersion", t.dispersion),
            ("inter", t.inter()),
            ("intra", t.intra.total()),
        ] {
            terms.set_item(k, v)?;
        }
        d.set_item("terms", terms)?;
        Ok(d)
    }
}

fn parse_graph_reference(
    graph_bonds: Option<&Bound<'_, PyAny>>,
    graph_angles: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<GraphReference>> {
    let has_bonds = graph_bonds.is_some_and(|x| !x.is_none());
    let has_angles = graph_angles.is_some_and(|x| !x.is_none());
    if !has_bonds && !has_angles {
        return Ok(None);
    }
    let mut g = GraphReference::new();
    if let Some(gb) = graph_bonds.filter(|x| !x.is_none()) {
        let entries: Vec<(i64, i64, f64)> = gb
            .extract()
            .map_err(|_| verr("graph_bonds must be a sequence of (i, j, r0_angstrom) tuples"))?;
        for (i, j, r0_ang) in entries {
            let (Ok(iu), Ok(ju)) = (usize::try_from(i), usize::try_from(j)) else {
                return Err(verr("graph_bonds indices must be >= 0"));
            };
            g.set_bond(iu, ju, r0_ang * ANGSTROM_TO_BOHR)
                .map_err(verr)?;
        }
    }
    if let Some(ga) = graph_angles.filter(|x| !x.is_none()) {
        let entries: Vec<(i64, i64, i64, f64)> = ga
            .extract()
            .map_err(|_| verr("graph_angles must be a sequence of (i, j, k, theta0_rad) tuples"))?;
        for (i, j, k, theta0_rad) in entries {
            let (Ok(iu), Ok(ju), Ok(ku)) =
                (usize::try_from(i), usize::try_from(j), usize::try_from(k))
            else {
                return Err(verr("graph_angles indices must be >= 0"));
            };
            g.set_angle(iu, ju, ku, theta0_rad).map_err(verr)?;
        }
    }
    Ok((!g.is_empty()).then_some(g))
}

#[cfg(all(feature = "cuda-skip-miri", not(miri)))]
#[pyclass(module = "msp_core", name = "_WaterMD")]
struct PyWaterMd(crate::shellff::water_md::Runner);

#[cfg(all(feature = "cuda-skip-miri", not(miri)))]
#[pymethods]
impl PyWaterMd {
    fn advance<'py>(&mut self, py: Python<'py>, steps: u64) -> PyResult<Bound<'py, PyDict>> {
        let md = &mut self.0;
        py.allow_threads(|| md.advance(steps)).map_err(verr)?;
        let d = PyDict::new_bound(py);
        let frame = &md.frame;
        d.set_item("positions", rows(py, &frame.iter().map(|a| a.r).collect::<Vec<_>>())?)?;
        d.set_item("velocities", rows(py, &frame.iter().map(|a| a.v).collect::<Vec<_>>())?)?;
        d.set_item("forces", rows(py, &frame.iter().map(|a| a.f).collect::<Vec<_>>())?)?;
        d.set_item("charges", vec1(py, &frame.iter().map(|a| a.q).collect::<Vec<_>>()))?;
        d.set_item("step", md.status.step)?;
        d.set_item("charge_residual", md.status.last)?;
        d.set_item("max_residual", md.status.maximum)?;
        d.set_item("fallbacks", md.fallbacks)?;
        d.set_item("propagated", md.propagated)?;
        d.set_item("force_evaluations", md.force_evaluations)?;
        Ok(d)
    }
}

#[pymethods]
impl PyShellffModel {
    #[new]
    #[pyo3(signature = (table, z, pos, fragment_ids=None, formal_charges=None, *, graph_bonds=None, graph_angles=None, atom_solid_types=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        table: &PyShellffTable,
        z: &Bound<'_, PyAny>,
        pos: PyArrayLike2<'_, f64, AllowTypeChange>,
        fragment_ids: Option<&Bound<'_, PyAny>>,
        formal_charges: Option<&Bound<'_, PyAny>>,
        graph_bonds: Option<&Bound<'_, PyAny>>,
        graph_angles: Option<&Bound<'_, PyAny>>,
        atom_solid_types: Option<Vec<Option<String>>>,
    ) -> PyResult<Self> {
        let z = parse_z(z)?;
        let pos = points(&pos, Some(z.len()), "pos")?;
        let frag = parse_fragments(fragment_ids, &z, &pos)?;
        let qf = parse_formal(formal_charges, &z, &pos, &frag)?;
        let graph = parse_graph_reference(graph_bonds, graph_angles)?;
        let inner = build_model_with_overlay(
            &table.inner,
            &z,
            &pos,
            &frag,
            &qf,
            graph.as_ref(),
            atom_solid_types.as_deref(),
        )
        .map_err(verr)?;
        Ok(Self {
            inner: Arc::new(inner),
            z,
            frag,
            qf,
        })
    }

    #[getter]
    fn n_atoms(&self) -> usize {
        self.z.len()
    }

    #[getter]
    fn z(&self) -> Vec<i32> {
        self.z.clone()
    }

    #[getter]
    fn fragment_ids(&self) -> Vec<u32> {
        self.frag.clone()
    }

    #[getter]
    fn formal_charges(&self) -> Vec<f64> {
        self.qf.clone()
    }

    #[getter]
    fn atom_types(&self) -> Option<Vec<&'static str>> {
        self.inner.atom_types.clone()
    }

    #[cfg(all(feature = "cuda-skip-miri", not(miri)))]
    #[pyo3(signature = (
        pos, velocities, masses, cell, dt, field, mixed, spacing, pcg_tol, tolerance, xl,
        decay, noise, seed, inner_steps, water_predictor,
        *, fixed=None, slab_axis=None, r_cut_ewald=None, r_cut_disp=None, spme_order=6, fast_reciprocal=false,
        constrain_xh=false, hmr_mass=None, corrector_steps=0, device=0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn _water_md(
        &self, py: Python<'_>, pos: PyArrayLike2<'_, f64, AllowTypeChange>,
        velocities: PyArrayLike2<'_, f64, AllowTypeChange>, masses: Vec<f64>,
        cell: &Bound<'_, PyAny>, dt: f64, field: [f64; 3], mixed: bool,
        spacing: f64, pcg_tol: f64, tolerance: f64, xl: f64,
        decay: f64, noise: f64, seed: u64, inner_steps: i32, water_predictor: bool,
        fixed: Option<Vec<u8>>, slab_axis: Option<&Bound<'_, PyAny>>,
        r_cut_ewald: Option<f64>, r_cut_disp: Option<f64>, spme_order: usize, fast_reciprocal: bool,
        constrain_xh: bool, hmr_mass: Option<f64>, corrector_steps: i32, device: i32,
    ) -> PyResult<PyWaterMd> {
        use crate::shellff::water_md::{Runner, Settings};
        let pos = points(&pos, Some(self.z.len()), "positions")?;
        let vel = points(&velocities, Some(self.z.len()), "velocities")?;
        let cell = parse_cell(Some(cell))?.ok_or_else(|| verr("CUDA water MD requires a cell"))?;
        let slab_ax = parse_slab_axis(slab_axis)?;
        let pbc = parse_pbc_options(
            r_cut_ewald, r_cut_disp, None, Some("spme"), Some(spacing), Some(spme_order), slab_ax,
        )?;
        let fixed_mask = fixed.unwrap_or_else(|| vec![0u8; self.z.len()]);
        let backend = if mixed { PbcBackend::cuda_mixed(device) } else { PbcBackend::cuda(device) };
        let settings = Settings {
            cell, pbc, backend, field, dt, tolerance, xl, decay, noise, seed,
            inner_steps, water_predictor, fast_reciprocal, constrain_xh, hmr_mass, corrector_steps,
        };
        py.allow_threads(|| {
            let mut model = self.inner.as_ref().clone();
            model.options.pcg_tol = pcg_tol;
            Runner::new(model, &self.z, pos, vel, masses, fixed_mask, settings)
        }).map(PyWaterMd).map_err(verr)
    }

    /// Drift and inner force updates between two full ShellFF half kicks.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn _respa_inner<'py>(
        &self,
        py: Python<'py>,
        pos: PyArrayLike2<'py, f64, AllowTypeChange>,
        momenta: PyArrayLike2<'py, f64, AllowTypeChange>,
        masses: Vec<f64>,
        cell: &Bound<'py, PyAny>,
        timestep: f64,
        steps: usize,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let mut pos = points(&pos, Some(self.z.len()), "pos")?;
        let mut momenta = points(&momenta, Some(self.z.len()), "momenta")?;
        let cell = parse_cell(Some(cell))?.ok_or_else(|| verr("r-RESPA requires a cell"))?;
        let model = &self.inner;
        py.allow_threads(|| {
            crate::shellff::respa::inner_steps(
                model, &mut pos, &mut momenta, &masses, cell, timestep, steps,
            )
        }).map_err(verr)?;
        Ok((rows(py, &pos)?, rows(py, &momenta)?))
    }

    /// Energy (eV), forces (eV/A), charges (e), induced dipoles (e A), total dipole
    /// `sum q r + sum mu` (e A), `pcg_iters`, and energy terms (eV) at `pos` (A).
    /// When `cell` (3x3 lattice vectors in A, rows = a, b, c) is given, evaluates under 3D
    /// Periodic Boundary Conditions (`pbc_method="direct"` default, or `"spme"` for `O(N log N)` FFT)
    /// and also returns `virial` (3x3, eV) and `stress` (3x3, eV/A^3).
    /// `electric_field` sets a uniform Cartesian field in V/A under PBC.
    /// Keep mobile ions unwrapped for continuous field energy.
    /// Opt-in non-periodic linear-scaling modes: `far_field="fmm"` (`O(N)` symmetric Cartesian FMM)
    /// or `far_field="cutoff"` (`O(N)` Wolf/DSF cutoff). Opt-in MD acceleration: `warm_start_order=4`
    /// (ASPC extrapolation), `pcg_tol`, and `tcg_steps`. For periodic MD,
    /// `charge_predict_tol` enables a guarded atomic predictor with up to six corrections.
    /// `xl_charge_tol` enables fixed-step auxiliary Verlet dynamics. Every successful
    /// periodic evaluation advances one step. `xl_kappa` sets (omega * dt)^2.
    #[pyo3(signature = (
        pos,
        cell=None,
        *,
        r_cut_ewald=None,
        r_cut_disp=None,
        ewald_tol=None,
        pbc_method=None,
        spme_grid_spacing=None,
        spme_order=None,
        far_field=None,
        fmm_theta=None,
        fmm_leaf_size=None,
        cutoff_rcut=None,
        cutoff_alpha=None,
        warm_start_order=None,
        pcg_tol=None,
        tcg_steps=None,
        pbc_backend="cpu",
        electric_field=None,
        slab_axis=None,
        charge_predict_tol=None,
        xl_charge_tol=None,
        xl_kappa=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn eval<'py>(
        &self,
        py: Python<'py>,
        pos: PyArrayLike2<'py, f64, AllowTypeChange>,
        cell: Option<&Bound<'py, PyAny>>,
        r_cut_ewald: Option<f64>,
        r_cut_disp: Option<f64>,
        ewald_tol: Option<f64>,
        pbc_method: Option<&str>,
        spme_grid_spacing: Option<f64>,
        spme_order: Option<usize>,
        far_field: Option<&str>,
        fmm_theta: Option<f64>,
        fmm_leaf_size: Option<usize>,
        cutoff_rcut: Option<f64>,
        cutoff_alpha: Option<f64>,
        warm_start_order: Option<usize>,
        pcg_tol: Option<f64>,
        tcg_steps: Option<usize>,
        pbc_backend: &str,
        electric_field: Option<[f64; 3]>,
        slab_axis: Option<&Bound<'py, PyAny>>,
        charge_predict_tol: Option<f64>,
        xl_charge_tol: Option<f64>,
        xl_kappa: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let backend = parse_pbc_backend(pbc_backend)?;
        let pos = points(&pos, Some(self.z.len()), "pos")?;
        let dynamics = match (charge_predict_tol, xl_charge_tol) {
            (Some(_), Some(_)) => {
                return Err(verr("choose either charge_predict_tol or xl_charge_tol"));
            }
            (_, None) if xl_kappa.is_some() => return Err(verr("xl_kappa requires xl_charge_tol")),
            (Some(tolerance), None) => Some(ChargeDynamics::Predictor { tolerance }),
            (None, Some(tolerance)) => Some(ChargeDynamics::Extended {
                tolerance,
                kappa: xl_kappa.unwrap_or(0.8),
            }),
            (None, None) => None,
        };
        let warm_start_order = warm_start_order.or(charge_predict_tol.map(|_| 4));
        let shell_opts = parse_shell_options_override(
            self.inner.options,
            far_field,
            fmm_theta,
            fmm_leaf_size,
            cutoff_rcut,
            cutoff_alpha,
            warm_start_order,
            pcg_tol,
            tcg_steps,
        )?;
        let slab_ax = parse_slab_axis(slab_axis)?;
        if let Some(cell_mat) = parse_cell(cell)? {
            let pbc_opts = parse_pbc_options(
                r_cut_ewald,
                r_cut_disp,
                ewald_tol,
                pbc_method,
                spme_grid_spacing,
                spme_order,
                slab_ax,
            )?;
            return self.eval_pbc_dict(
                py, &pos, &cell_mat, pbc_opts, shell_opts, backend, electric_field.unwrap_or([0.0; 3]),
                dynamics,
            );
        }
        if slab_ax.is_some() {
            return Err(verr("slab_axis requires a periodic cell"));
        }
        if dynamics.is_some() {
            return Err(verr("charge_predict_tol and xl_charge_tol require a periodic cell"));
        }
        if electric_field.is_some() {
            return Err(verr("electric_field requires a periodic cell"));
        }
        if backend != PbcBackend::Cpu {
            return Err(verr("a CUDA pbc_backend requires a periodic cell"));
        }
        self.eval_dict(py, &pos, shell_opts)
    }

    /// Clear cached PCG / ASPC warm-start history.
    fn reset_warm_start(&self) {
        self.inner.reset_warm_start();
    }

    /// Charges of every fragment equilibrated on its own at `pos`.
    fn isolated_charges<'py>(
        &self,
        py: Python<'py>,
        pos: PyArrayLike2<'py, f64, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let pos = points(&pos, Some(self.z.len()), "pos")?;
        Ok(vec1(py, &isolated_charges(&self.inner, &pos).map_err(verr)?))
    }

    fn __repr__(&self) -> String {
        format!(
            "ShellffModel(n_atoms={}, n_fragments={}, charge={:+})",
            self.z.len(),
            self.frag.iter().copied().max().map_or(0, |m| m + 1),
            self.qf.iter().sum::<f64>()
        )
    }
}

fn wants_stop(ret: &Bound<'_, PyAny>) -> bool {
    ret.extract::<bool>().map(|b| !b).unwrap_or(false) && !ret.is_none()
}

/// L-BFGS geometry optimisation with shellff (charges re-solved every step). Supports both
/// non-periodic clusters (`cell=None`) and 3D periodic cells (`cell` 3x3 lattice vectors in A,
/// rows = a, b, c). The GIL is released between callback calls; `callback(step, energy, fmax, pos)`
/// runs at step 0, every `report_every` steps and at the end, and stops the run by returning False.
#[pyfunction]
#[pyo3(signature = (
    model,
    pos,
    fmax=0.05,
    max_steps=500,
    report_every=1,
    callback=None,
    cell=None,
    *,
    r_cut_ewald=None,
    r_cut_disp=None,
    ewald_tol=None,
    pbc_method=None,
    spme_grid_spacing=None,
    spme_order=None,
    far_field=None,
    fmm_theta=None,
    fmm_leaf_size=None,
    cutoff_rcut=None,
    cutoff_alpha=None,
    warm_start_order=None,
    pcg_tol=None,
    tcg_steps=None,
    pbc_backend="cpu",
    electric_field=None,
    slab_axis=None,
))]
#[allow(clippy::too_many_arguments)]
fn optimize<'py>(
    py: Python<'py>,
    model: &PyShellffModel,
    pos: PyArrayLike2<'py, f64, AllowTypeChange>,
    fmax: f64,
    max_steps: usize,
    report_every: usize,
    callback: Option<Bound<'py, PyAny>>,
    cell: Option<&Bound<'py, PyAny>>,
    r_cut_ewald: Option<f64>,
    r_cut_disp: Option<f64>,
    ewald_tol: Option<f64>,
    pbc_method: Option<&str>,
    spme_grid_spacing: Option<f64>,
    spme_order: Option<usize>,
    far_field: Option<&str>,
    fmm_theta: Option<f64>,
    fmm_leaf_size: Option<usize>,
    cutoff_rcut: Option<f64>,
    cutoff_alpha: Option<f64>,
    warm_start_order: Option<usize>,
    pcg_tol: Option<f64>,
    tcg_steps: Option<usize>,
    pbc_backend: &str,
    electric_field: Option<[f64; 3]>,
    slab_axis: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let pos0 = points(&pos, Some(model.z.len()), "pos")?;
    if !(fmax > 0.0 && fmax.is_finite()) {
        return Err(verr("fmax must be > 0"));
    }
    let backend = parse_pbc_backend(pbc_backend)?;
    let shell_opts = parse_shell_options_override(
        model.inner.options,
        far_field,
        fmm_theta,
        fmm_leaf_size,
        cutoff_rcut,
        cutoff_alpha,
        warm_start_order,
        pcg_tol,
        tcg_steps,
    )?;
    let slab_ax = parse_slab_axis(slab_axis)?;
    let cell_mat = parse_cell(cell)?;
    let pbc_opts = if cell_mat.is_some() {
        parse_pbc_options(
            r_cut_ewald,
            r_cut_disp,
            ewald_tol,
            pbc_method,
            spme_grid_spacing,
            spme_order,
            slab_ax,
        )?
    } else {
        if slab_ax.is_some() {
            return Err(verr("slab_axis requires a periodic cell"));
        }
        if electric_field.is_some() {
            return Err(verr("electric_field requires a periodic cell"));
        }
        if backend != PbcBackend::Cpu {
            return Err(verr("a CUDA pbc_backend requires a periodic cell"));
        }
        PbcOptions::default()
    };
    let field = electric_field.unwrap_or([0.0; 3]);
    let inner: &ShellffModel = &model.inner;
    let mut opt = py
        .allow_threads(|| {
            Lbfgs::new(
                move |p: &[[f64; 3]]| -> Result<Eval, String> {
                    if let Some(c) = cell_mat {
                        let r = eval_model_pbc_with_dynamics(
                            inner, p, &c, pbc_opts, shell_opts, backend, field, None,
                        )
                        .map_err(|e| e.to_string())?;
                        Ok(Eval {
                            energy: r.energy_ev,
                            forces: r.forces,
                        })
                    } else {
                        let r = inner
                            .eval_with_options(p, shell_opts)
                            .map_err(|e| e.to_string())?;
                        Ok(Eval {
                            energy: r.energy_ev,
                            forces: r.forces,
                        })
                    }
                },
                pos0,
                LbfgsOptions::default(),
            )
        })
        .map_err(verr)?;
    let every = report_every.max(1);
    let call = |opt_steps: usize, e: f64, fm: f64, p: &[[f64; 3]]| -> PyResult<bool> {
        match &callback {
            Some(cb) => Ok(!wants_stop(&cb.call1((opt_steps, e, fm, rows(py, p)?))?)),
            None => Ok(true),
        }
    };
    let mut stopped = !call(0, opt.energy, opt.fmax(), &opt.pos)?;
    let mut last_reported = 0;
    let mut eff_fmax = fmax;
    let mut escapes = 0usize;
    let post_escape_tol = if fmax <= 2.0e-3 { 1.0e-5 } else { 5.0e-4 };
    loop {
        while !stopped && opt.fmax() > eff_fmax && opt.steps < max_steps {
            let target = (opt.steps + every).min(max_steps);
            let o = &mut opt;
            let tol = eff_fmax;
            py.allow_threads(move || -> Result<(), String> {
                while o.fmax() > tol && o.steps < target {
                    o.step()?;
                }
                Ok(())
            })
            .map_err(verr)?;
            last_reported = opt.steps;
            stopped = !call(opt.steps, opt.energy, opt.fmax(), &opt.pos)?;
        }
        if !stopped
            && opt.opts.escape_saddles
            && opt.fmax() <= eff_fmax
            && opt.steps < max_steps
            && escapes < 6
        {
            let o = &mut opt;
            let escaped = py
                .allow_threads(move || o.try_escape_saddle(-2.0e-4))
                .map_err(verr)?;
            if escaped {
                escapes += 1;
                eff_fmax = eff_fmax.min(post_escape_tol);
                if opt.steps.is_multiple_of(every) {
                    last_reported = opt.steps;
                    stopped = !call(opt.steps, opt.energy, opt.fmax(), &opt.pos)?;
                }
                continue;
            }
        }
        break;
    }
    if last_reported != opt.steps && callback.is_some() {
        call(opt.steps, opt.energy, opt.fmax(), &opt.pos)?;
    }
    let fm = opt.fmax();
    let d = if let Some(c) = cell_mat {
        model.eval_pbc_dict(py, &opt.pos, &c, pbc_opts, shell_opts, backend, field, None)?
    } else {
        model.eval_dict(py, &opt.pos, shell_opts)?
    };
    d.set_item("pos", rows(py, &opt.pos)?)?;
    d.set_item("steps", opt.steps)?;
    d.set_item("converged", fm <= fmax)?;
    d.set_item("fmax", fm)?;
    d.set_item("stopped", stopped)?;
    Ok(d)
}

fn progress_dict<'py>(py: Python<'py>, p: &Progress) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("k", p.k)?;
    d.set_item("n_solvent", p.n_solvent)?;
    d.set_item("n_candidates", p.n_candidates)?;
    d.set_item("best_energy", p.best_energy)?;
    d.set_item("best_interaction_energy", p.best_interaction_energy)?;
    d.set_item("message", &p.message)?;
    if !p.pos.is_empty() {
        d.set_item("z", p.z.clone())?;
        d.set_item("pos", rows(py, &p.pos)?)?;
    }
    Ok(d)
}

/// Iterative microsolvation (qdock-lite placement + shellff relaxation, beam search).
/// Returns clusters best first: dicts with z, pos, fragment_ids, formal_charges, energy,
/// interaction_energy, charges, ref_pos (reference geometry of the model that produced
/// `energy`), fmax, converged. `callback(stage, info)` reports progress
/// (stages "solute", "solvent", "grow", "done"); returning False cancels (RuntimeError).
#[pyfunction]
#[pyo3(signature = (solute_z, solute_pos, solute_charge, solvent_z, solvent_pos, n_solvent, table,
                    seed=0, beam=4, n_out=8, callback=None, solute_ref_pos=None, solvent_ref_pos=None))]
#[allow(clippy::too_many_arguments)]
fn microsolvate<'py>(
    py: Python<'py>,
    solute_z: &Bound<'py, PyAny>,
    solute_pos: PyArrayLike2<'py, f64, AllowTypeChange>,
    solute_charge: f64,
    solvent_z: &Bound<'py, PyAny>,
    solvent_pos: PyArrayLike2<'py, f64, AllowTypeChange>,
    n_solvent: usize,
    table: &PyShellffTable,
    seed: u64,
    beam: usize,
    n_out: usize,
    callback: Option<PyObject>,
    solute_ref_pos: Option<PyArrayLike2<'py, f64, AllowTypeChange>>,
    solvent_ref_pos: Option<PyArrayLike2<'py, f64, AllowTypeChange>>,
) -> PyResult<Bound<'py, PyList>> {
    let sz = parse_z(solute_z)?;
    let sp = points(&solute_pos, Some(sz.len()), "solute_pos")?;
    let sref = match &solute_ref_pos {
        Some(arr) => Some(points(arr, Some(sz.len()), "solute_ref_pos")?),
        None => None,
    };
    let vz = parse_z(solvent_z)?;
    let vp = points(&solvent_pos, Some(vz.len()), "solvent_pos")?;
    let vref = match &solvent_ref_pos {
        Some(arr) => Some(points(arr, Some(vz.len()), "solvent_ref_pos")?),
        None => None,
    };
    if (solute_charge - solute_charge.round()).abs() > 1e-9 {
        return Err(verr("solute_charge must be an integer"));
    }
    let opts = MicrosolvOptions {
        n_solvent,
        beam: beam.max(1),
        n_out: n_out.max(1),
        seed,
        ..MicrosolvOptions::default()
    };
    let table = table.inner.clone();
    let py_err: Mutex<Option<PyErr>> = Mutex::new(None);
    let result = py.allow_threads(|| {
        let mut progress = |p: &Progress| -> bool {
            let Some(cb) = &callback else { return true };
            Python::with_gil(|py| {
                let r = progress_dict(py, p).and_then(|info| cb.call1(py, (p.stage, info)));
                match r {
                    Ok(ret) => !wants_stop(ret.bind(py)),
                    Err(e) => {
                        *py_err.lock().unwrap() = Some(e);
                        false
                    }
                }
            })
        };
        microsolv::microsolvate_with_refs(
            &table,
            &sz,
            &sp,
            sref.as_deref(),
            solute_charge,
            &vz,
            &vp,
            vref.as_deref(),
            &opts,
            &mut progress,
        )
    });
    if let Some(e) = py_err.lock().unwrap().take() {
        return Err(e);
    }
    let clusters = result.map_err(|e| {
        if e == "cancelled" {
            PyRuntimeError::new_err("microsolvate cancelled by callback")
        } else {
            verr(e)
        }
    })?;
    let out = PyList::empty_bound(py);
    for c in clusters {
        let d = PyDict::new_bound(py);
        d.set_item("z", c.z)?;
        d.set_item("pos", rows(py, &c.pos)?)?;
        d.set_item("fragment_ids", c.fragment_ids)?;
        d.set_item("formal_charges", vec1(py, &c.formal_charges))?;
        d.set_item("energy", c.energy)?;
        d.set_item("interaction_energy", c.interaction_energy)?;
        d.set_item("charges", vec1(py, &c.charges))?;
        d.set_item("ref_pos", rows(py, &c.ref_pos)?)?;
        d.set_item("fmax", c.fmax)?;
        d.set_item("converged", c.converged)?;
        out.append(d)?;
    }
    Ok(out)
}

/// Fragment ids from covalent connectivity (shellff bond rule); supports optional periodic `cell` (3x3, A).
#[pyfunction(name = "detect_fragments")]
#[pyo3(signature = (z, pos, cell=None))]
fn py_detect_fragments(
    z: &Bound<'_, PyAny>,
    pos: PyArrayLike2<'_, f64, AllowTypeChange>,
    cell: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<u32>> {
    let z = parse_z(z)?;
    let pos = points(&pos, Some(z.len()), "pos")?;
    if let Some(cell_mat) = parse_cell(cell)? {
        return detect_fragments_pbc(&z, &pos, &cell_mat).map_err(verr);
    }
    detect_fragments(&z, &pos).map_err(verr)
}

/// Per-atom formal charges summing to `total_charge` (ionic monatomic fragments first, then
/// the charged shellff types of the largest fragment).
#[pyfunction(name = "formal_charges")]
#[pyo3(signature = (z, pos, total_charge, fragment_ids=None))]
fn py_formal_charges(
    z: &Bound<'_, PyAny>,
    pos: PyArrayLike2<'_, f64, AllowTypeChange>,
    total_charge: f64,
    fragment_ids: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<f64>> {
    let z = parse_z(z)?;
    let pos = points(&pos, Some(z.len()), "pos")?;
    let frag = parse_fragments(fragment_ids, &z, &pos)?;
    assign_formal_charges(&z, &pos, &frag, total_charge).map_err(verr)
}

/// Pure-topology `shellff-typing-2` atom types of one or more fragments at `pos`.
#[pyfunction(name = "atom_types")]
#[pyo3(signature = (z, pos, formal_charges=None))]
fn py_atom_types(
    z: &Bound<'_, PyAny>,
    pos: PyArrayLike2<'_, f64, AllowTypeChange>,
    formal_charges: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<&'static str>> {
    let z = parse_z(z)?;
    let pos = points(&pos, Some(z.len()), "pos")?;
    let frag = detect_fragments(&z, &pos).map_err(verr)?;
    let qf = parse_formal(formal_charges, &z, &pos, &frag)?;
    let bonds = crate::shellff::provisional::detect_bonds(&z, &pos, &frag).map_err(verr)?;
    crate::shellff::typing::atom_types(&z, &bonds, Some(&qf)).map_err(verr)
}

/// Unwrap atomic coordinates (A) per covalent fragment across 3D periodic boundaries using
/// valence-safe bond perception and exact triclinic minimum-image displacements.
#[pyfunction(name = "unwrap_fragments")]
#[pyo3(signature = (z, pos, fragment_ids, cell))]
fn py_unwrap_fragments<'py>(
    py: Python<'py>,
    z: &Bound<'py, PyAny>,
    pos: PyArrayLike2<'py, f64, AllowTypeChange>,
    fragment_ids: &Bound<'py, PyAny>,
    cell: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let z = parse_z(z)?;
    let pos = points(&pos, Some(z.len()), "pos")?;
    let frag = parse_fragments(Some(fragment_ids), &z, &pos)?;
    let cell_mat = parse_cell(Some(cell))?.ok_or_else(|| verr("cell must be a (3, 3) array"))?;
    let unw = unwrap_positions_pbc(&z, &pos, &frag, &cell_mat).map_err(verr)?;
    rows(py, &unw)
}

/// Whether at least one CUDA device is available in this build and runtime.
#[pyfunction(name = "cuda_is_available")]
fn py_cuda_is_available() -> bool {
    cuda_is_available()
}

/// Number of CUDA devices visible to this build and runtime (0 on CPU-only builds).
#[pyfunction(name = "cuda_device_count")]
fn py_cuda_device_count() -> i32 {
    cuda_device_count()
}

#[pymodule]
fn msp_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyShellffTable>()?;
    m.add_class::<PyShellffModel>()?;
    m.add_function(wrap_pyfunction!(optimize, m)?)?;
    m.add_function(wrap_pyfunction!(microsolvate, m)?)?;
    m.add_function(wrap_pyfunction!(py_detect_fragments, m)?)?;
    m.add_function(wrap_pyfunction!(py_unwrap_fragments, m)?)?;
    m.add_function(wrap_pyfunction!(py_formal_charges, m)?)?;
    m.add_function(wrap_pyfunction!(py_atom_types, m)?)?;
    m.add_function(wrap_pyfunction!(py_cuda_is_available, m)?)?;
    m.add_function(wrap_pyfunction!(py_cuda_device_count, m)?)?;
    m.add("DEFAULT_TABLE_JSON", DEFAULT_TABLE_JSON)?;
    m.add("TYPING_VERSION", crate::shellff::typing::TYPING_VERSION)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
