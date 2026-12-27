use std::ffi::{c_int, c_void};
use std::ptr::NonNull;

use super::params::{CoulombKernel, ShellOptions, ShellSystem};
use super::pbc::Cell;
use super::spme::{bspline_moduli_sq, mesh_dimensions};
use super::ssqe::LocalAtomFrame;
use super::ShellffError;

#[repr(C)]
struct Atom {
    position: [f64; 3],
    fractional: [f64; 3],
    slater: f64,
    inv_sqrt_alpha: f64,
    core: f64,
    formal: f64,
    permanent: [f64; 3],
    quadrupole: [[f64; 3]; 3],
    shift: [i32; 3],
    fragment: u32,
    has_mu: c_int,
    has_q: c_int,
}

#[repr(C)]
struct NearPair {
    atom: u32,
    depth: u32,
}

#[repr(C)]
pub(super) struct Mesh {
    dims: [c_int; 3],
    order: c_int,
    k_hinv: [[f64; 3]; 3],
    recip: [[f64; 3]; 3],
    prefactor: f64,
    inv_4k2: f64,
    has_mu: c_int,
    has_quad: c_int,
    has_formal: c_int,
}

#[repr(C)]
struct Geometry {
    h: [[f64; 3]; 3],
    reach: [f64; 3],
    cutoff2: f64,
    kappa: f64,
    thole: f64,
    pen14: f64,
    slater: c_int,
    penetrate: c_int,
    polarize: c_int,
    v3: c_int,
}

#[repr(C)]
#[derive(Clone, Default)]
pub(super) struct Summary {
    pub core_phi: f64,
    pub core_energy: f64,
    pub quad_phi: f64,
    pub dipole_phi: f64,
    pub dipole_field: [f64; 3],
    pub formal_phi: f64,
    pub formal_gradient: [f64; 3],
}

#[repr(C)]
#[derive(Clone, Default)]
pub(super) struct Derivatives {
    pub gradient: [f64; 3],
    pub dipole: [f64; 3],
    pub quadrupole: [[f64; 3]; 3],
}

const _: () = {
    assert!(std::mem::size_of::<Atom>() == 200);
    assert!(std::mem::size_of::<NearPair>() == 8);
    assert!(std::mem::size_of::<Geometry>() == 144);
    assert!(std::mem::size_of::<Mesh>() == 192);
    assert!(std::mem::size_of::<Summary>() == 88);
    assert!(std::mem::size_of::<Derivatives>() == 120);
};

// SAFETY: repr(C) data matches the definitions in pbc_ewald_types.cuh.
unsafe extern "C" {
    fn shellff_cuda_ewald_build(
        geo: *const Geometry,
        mesh: *const Mesh,
        moduli: *const f64,
        atoms: *const Atom,
        n: c_int,
        near_offsets: *const c_int,
        near: *const NearPair,
        near_count: c_int,
        trial: *const f64,
        device: c_int,
        handle: *mut *mut c_void,
        count: *mut c_int,
    ) -> c_int;

    fn shellff_cuda_ewald_finish(
        handle: *mut c_void,
        summary: *mut Summary,
        fields: *mut f64,
    ) -> c_int;

    fn shellff_cuda_ewald_gradient(
        handle: *mut c_void,
        q: *const f64,
        induced: *const [f64; 3],
        total: *const [f64; 3],
        derivatives: *mut Derivatives,
        virial: *mut [[f64; 3]; 3],
    ) -> c_int;

    fn shellff_cuda_ewald_release(handle: *mut c_void);
}

pub(super) struct Frame<'a> {
    pub sys: &'a ShellSystem,
    pub positions: &'a [[f64; 3]],
    pub shifts: &'a [[i32; 3]],
    pub cell: &'a Cell,
    pub options: &'a ShellOptions,
    pub kappa: f64,
    pub cutoff: f64,
    pub polarize: bool,
    pub multipoles: &'a [LocalAtomFrame],
    pub grid_spacing: f64,
    pub spline_order: usize,
    pub recip_quadrupoles: bool,
    pub device: i32,
}

// A fused submission has no host fence until finish or Drop. Keep all source
// allocations alive, including the candidate [q, induced, total].
struct Uploads {
    _atoms: Vec<Atom>,
    _near_offsets: Vec<c_int>,
    _near: Vec<NearPair>,
    _moduli: Vec<f64>,
    trial: Vec<f64>,
}

pub(super) struct Prepared {
    handle: NonNull<c_void>,
    count: c_int,
    pub summary: Vec<Summary>,
    uploads: Option<Box<Uploads>>,
    trial_fields: Option<Vec<f64>>,
}

fn size_error() -> ShellffError {
    ShellffError::InvalidInput(
        "periodic CUDA Ewald dimensions exceed the kernel index range".into(),
    )
}

pub(super) fn mesh_data(
    cell: &Cell, grid_spacing: f64, spline_order: usize, kappa: f64,
    has_mu: bool, has_quad: bool, has_formal: bool,
) -> Result<(Mesh, Vec<f64>), ShellffError> {
    if cell
        .perp_widths
        .iter()
        .any(|&w| w / grid_spacing > f64::from(c_int::MAX) / 64.0)
    {
        return Err(size_error());
    }
    let dims = mesh_dimensions(cell, grid_spacing);
    let grid_size = dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));
    if grid_size.is_none_or(|size| size > (c_int::MAX - 128) as usize) {
        return Err(size_error());
    }
    let mesh = Mesh {
        dims: dims.map(|d| d as c_int),
        order: spline_order as c_int,
        k_hinv: cell
            .h_inv
            .map(|row| std::array::from_fn(|a| row[a] * dims[a] as f64)),
        recip: cell.recip,
        prefactor: 4.0 * std::f64::consts::PI / cell.volume,
        inv_4k2: 1.0 / (4.0 * kappa * kappa),
        has_mu: c_int::from(has_mu),
        has_quad: c_int::from(has_quad),
        has_formal: c_int::from(has_formal),
    };
    let moduli: Vec<f64> = dims
        .into_iter()
        .flat_map(|d| bspline_moduli_sq(d, spline_order))
        .collect();
    Ok((mesh, moduli))
}

impl Prepared {
    pub(super) fn build(
        frame: Frame<'_>,
        mut trial: Option<Vec<f64>>,
    ) -> Result<Self, ShellffError> {
        let Frame {
            sys,
            positions,
            shifts,
            cell,
            options,
            kappa,
            cutoff,
            polarize,
            multipoles,
            grid_spacing,
            spline_order,
            recip_quadrupoles,
            device,
        } = frame;
        let n = c_int::try_from(positions.len()).map_err(|_| size_error())?;
        // The device indexes one lane count per atom and thread in a 64-thread block.
        if n > c_int::MAX / 64 {
            return Err(size_error());
        }
        let reach = cell.perp_widths.map(|width| {
            let r = cutoff / width;
            r + 64.0 * f64::EPSILON * (1.0 + r)
        });
        // Bound the image-range conversions and the worst-case 64-bit prefix sum.
        let max_images = reach
            .iter()
            .map(|&r| (2.0 * r).ceil() + 1.0)
            .product::<f64>();
        let max_pairs = f64::from(n) * (f64::from(n) + 1.0) * 0.5;
        if reach.iter().any(|&r| !r.is_finite() || r >= 1.0e9)
            || max_pairs * (max_images + 1.0) >= i64::MAX as f64
        {
            return Err(size_error());
        }
        let (mesh, moduli) = mesh_data(
            cell, grid_spacing, spline_order, kappa,
            multipoles.iter().any(|f| f.has_mu),
            recip_quadrupoles && multipoles.iter().any(|f| f.has_q),
            sys.q_formal.iter().any(|&q| q != 0.0),
        )?;
        let slater = options.kernel == CoulombKernel::Slater;
        let geo = Geometry {
            h: cell.h,
            reach,
            cutoff2: cutoff * cutoff,
            kappa,
            thole: options.a_thole,
            pen14: sys.intra_pen_14,
            slater: c_int::from(slater),
            penetrate: c_int::from(slater && options.core_penetration),
            polarize: c_int::from(polarize),
            v3: c_int::from(sys.v3_physics),
        };

        let mut atoms = Vec::with_capacity(positions.len());
        let mut near_offsets = Vec::with_capacity(positions.len() + 1);
        let mut near = Vec::new();
        for (i, &position) in positions.iter().enumerate() {
            let fractional = cell.cart_to_frac(position);
            let shift = shifts[i];
            if fractional
                .iter()
                .any(|&v| !v.is_finite() || v.abs() >= 1.0e8)
                || shift.iter().any(|s| s.unsigned_abs() >= 1_000_000_000)
            {
                return Err(size_error());
            }
            let moments = multipoles.get(i);
            atoms.push(Atom {
                position,
                fractional,
                slater: sys.slater_a[i],
                inv_sqrt_alpha: if polarize {
                    1.0 / sys.alpha[i].sqrt()
                } else {
                    0.0
                },
                core: sys.z_val[i],
                formal: sys.q_formal[i],
                permanent: moments.map_or([0.0; 3], |m| m.mu_perm),
                quadrupole: moments.map_or([[0.0; 3]; 3], |m| m.q_tens),
                shift,
                fragment: sys.frag[i],
                has_mu: c_int::from(moments.is_some_and(|m| m.has_mu)),
                has_q: c_int::from(moments.is_some_and(|m| m.has_q)),
            });
            near_offsets.push(c_int::try_from(near.len()).map_err(|_| size_error())?);
            if sys.v3_physics {
                if let Some(row) = sys.intra_near.get(i) {
                    near.extend(row.iter().map(|&(atom, depth)| NearPair {
                        atom,
                        depth: depth.into(),
                    }));
                }
            }
        }
        let near_count = c_int::try_from(near.len()).map_err(|_| size_error())?;
        if near_count > c_int::MAX - 64 {
            return Err(size_error());
        }
        near_offsets.push(near_count);
        if let Some(values) = &mut trial {
            let n = positions.len();
            if values.len() != 4 * n || !polarize || n == 0 {
                return Err(ShellffError::InvalidInput(
                    "invalid CUDA XL candidate".into(),
                ));
            }
            for (i, atom) in atoms.iter().enumerate() {
                for k in 0..3 {
                    values.push(values[n + 3 * i + k] + atom.permanent[k]);
                }
            }
        }
        let summary = vec![Summary::default(); positions.len()];
        let mut handle = std::ptr::null_mut();
        let mut count = 0;

        // SAFETY: the arrays match n, near_count and the summed mesh dimensions.
        // The trial has 7*n values. Without a trial, build synchronizes all
        // uploads. Otherwise Prepared owns them until its stream is synchronized.
        let rc = unsafe {
            shellff_cuda_ewald_build(
                &geo,
                &mesh,
                moduli.as_ptr(),
                atoms.as_ptr(),
                n,
                near_offsets.as_ptr(),
                near.as_ptr(),
                near_count,
                trial.as_ref().map_or(std::ptr::null(), |v| v.as_ptr()),
                device,
                &mut handle,
                &mut count,
            )
        };
        match rc {
            0 => {}
            -1 => {
                return Err(ShellffError::InvalidInput(
                    "atoms coincide under periodic boundary conditions".into(),
                ));
            }
            -2 => return Err(size_error()),
            10000.. => {
                return Err(ShellffError::Backend(format!(
                    "cuFFT setup failed (error {})",
                    rc - 10000
                )))
            }
            _ => {
                return Err(ShellffError::Backend(format!(
                    "CUDA Ewald pair setup failed (error {rc})"
                )));
            }
        }
        let handle = NonNull::new(handle).ok_or_else(|| {
            ShellffError::Backend("CUDA Ewald returned an empty workspace".into())
        })?;
        let uploads = trial.map(|trial| {
            Box::new(Uploads {
                _atoms: atoms,
                _near_offsets: near_offsets,
                _near: near,
                _moduli: moduli,
                trial,
            })
        });
        Ok(Self {
            uploads,
            trial_fields: None,
            handle,
            count,
            summary,
        })
    }

    pub(super) fn finish(&mut self) -> Result<(), ShellffError> {
        let mut fields = self
            .uploads
            .as_ref()
            .map(|_| vec![0.0; 4 * self.summary.len()]);
        // SAFETY: there are n summaries and, for a trial, 4*n field values.
        // Native downloads complete before releasing either mutable borrow.
        let rc = unsafe {
            shellff_cuda_ewald_finish(
                self.handle.as_ptr(),
                self.summary.as_mut_ptr(),
                fields
                    .as_mut()
                    .map_or(std::ptr::null_mut(), |v| v.as_mut_ptr()),
            )
        };
        if rc == -1 {
            return Err(ShellffError::InvalidInput(
                "atoms coincide under periodic boundary conditions".into(),
            ));
        }
        self.trial_fields = fields;
        if rc != 0 {
            return Err(ShellffError::Backend(format!(
                "CUDA Ewald fields failed (error {rc})"
            )));
        }
        Ok(())
    }

    // The mesh and pair kernels omit the atom-local diagonal of the operator.
    pub(super) fn take_trial_fields(
        &mut self,
        sys: &ShellSystem,
        self_q: f64,
        self_mu: f64,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let mut fields = self.trial_fields.take()?;
        let uploads = self.uploads.as_ref()?;
        let n = self.summary.len();
        for i in 0..n {
            fields[i] += (sys.eta[i] - self_q) * uploads.trial[i];
            let diagonal = 1.0 / sys.alpha[i] - self_mu;
            for k in n + 3 * i..n + 3 * i + 3 {
                fields[k] += diagonal * uploads.trial[k];
            }
        }
        let mu = fields.split_off(n);
        Some((fields, mu))
    }

    pub(super) fn handle(&self) -> *const c_void {
        self.handle.as_ptr()
    }

    pub(super) fn count(&self) -> c_int {
        self.count
    }

    pub(super) fn gradient(
        &mut self,
        q: &[f64],
        induced: &[[f64; 3]],
        total: &[[f64; 3]],
    ) -> Result<(Vec<Derivatives>, [[f64; 3]; 3]), ShellffError> {
        let n = self.summary.len();
        if q.len() != n || induced.len() != n || total.len() != n {
            return Err(ShellffError::InvalidInput(
                "inconsistent CUDA Ewald gradient lengths".into(),
            ));
        }
        let mut derivatives = vec![Derivatives::default(); n];
        let mut virial = [[0.0; 3]; 3];
        // SAFETY: the live handle belongs to this frame, each slice has n atoms,
        // and CUDA synchronizes before it releases the borrowed arrays.
        let rc = unsafe {
            shellff_cuda_ewald_gradient(
                self.handle.as_ptr(),
                q.as_ptr(),
                induced.as_ptr(),
                total.as_ptr(),
                derivatives.as_mut_ptr(),
                &mut virial,
            )
        };
        if rc >= 10000 {
            return Err(ShellffError::Backend(format!(
                "cuFFT gradient failed (error {})",
                rc - 10000
            )));
        }
        if rc != 0 {
            return Err(ShellffError::Backend(format!(
                "CUDA Ewald gradient failed (error {rc})"
            )));
        }
        Ok((derivatives, virial))
    }
}

impl Drop for Prepared {
    fn drop(&mut self) {
        // SAFETY: this is the sole owner of the opaque workspace on its CUDA thread.
        unsafe { shellff_cuda_ewald_release(self.handle.as_ptr()) };
    }
}
