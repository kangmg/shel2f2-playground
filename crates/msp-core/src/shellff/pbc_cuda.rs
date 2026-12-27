use std::ffi::{c_int, c_void};
use std::ptr::NonNull;

use super::params::{ShellOptions, ShellSystem, ShellffError};
use super::pbc::Cell;

pub(super) struct ShortRange<'a> {
    pub sys: &'a ShellSystem,
    pub options: &'a ShellOptions,
    pub cell: &'a Cell,
    pub positions: &'a [[f64; 3]],
    pub shifts: &'a [[i32; 3]],
    pub cutoff: f64,
    pub mixed: bool,
    pub device: i32,
}

#[repr(C)]
struct Atom {
    pos: [f64; 3],
    frac: [f64; 3],
    sqrt_width: f64,
    repulsion: f64,
    sqrt_c6: f64,
    sqrt_q: f64,
    shift: [i32; 3],
    fragment: u32,
}

#[repr(C)]
struct Geometry {
    h: [[f64; 3]; 3],
    reach: [f64; 3],
    cutoff2: f64,
    switch_on: f64,
    cutoff: f64,
    s6: f64,
    s8: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PairSum {
    exchange: f64,
    dispersion: f64,
    gradient: [f64; 3],
    virial: [[f64; 3]; 3],
}

const _: () = {
    assert!(std::mem::size_of::<Atom>() == 96);
    assert!(std::mem::size_of::<Geometry>() == 136);
    assert!(std::mem::size_of::<PairSum>() == 112);
};

// SAFETY: these repr(C) layouts match the CUDA translation unit's types.
unsafe extern "C" {
    fn shellff_cuda_device_count() -> c_int;
    fn shellff_cuda_short_range_submit(
        atoms: *const Atom,
        size: c_int,
        geo: *const Geometry,
        mixed: c_int,
        device: c_int,
        handle: *mut *mut c_void,
    ) -> c_int;
    fn shellff_cuda_short_range_wait(handle: *mut c_void, output: *mut PairSum) -> c_int;
    fn shellff_cuda_short_range_destroy(handle: *mut c_void);
}

pub(super) fn device_count() -> i32 {
    // SAFETY: shellff_cuda_device_count calls cudaGetDeviceCount and returns 0 on error.
    let count = unsafe { shellff_cuda_device_count() };
    count.max(0)
}

pub(super) struct Job {
    handle: NonNull<c_void>,
    atoms: Vec<Atom>,
}

impl Drop for Job {
    fn drop(&mut self) {
        // SAFETY: this job owns the handle. CUDA finishes reading atoms
        // before recycling the workspace and before Rust drops the vector.
        unsafe { shellff_cuda_short_range_destroy(self.handle.as_ptr()) };
    }
}

fn cuda_status(status: c_int) -> Result<(), ShellffError> {
    if status == 0 {
        Ok(())
    } else {
        Err(ShellffError::Backend(format!(
            "CUDA short-range evaluation failed (CUDA error {status})"
        )))
    }
}

pub(super) fn submit(input: ShortRange<'_>) -> Result<Option<Job>, ShellffError> {
    let ShortRange {
        sys,
        options,
        cell,
        positions,
        shifts,
        cutoff,
        mixed,
        device,
    } = input;
    let size = i32::try_from(positions.len())
        .ok()
        .filter(|&count| count <= i32::MAX - 64)
        .ok_or_else(|| {
            ShellffError::InvalidInput("CUDA atom count exceeds the kernel limit".into())
        })?;
    let max_cart = positions
        .iter()
        .flatten()
        .fold(0.0_f64, |max, &x| max.max(x.abs()));
    let reach = std::array::from_fn(|axis| {
        let range = cutoff / cell.perp_widths[axis];
        let projection_scale = cell.h_inv.iter().map(|row| row[axis].abs()).sum::<f64>() * max_cart;
        range + 64.0 * f64::EPSILON * (1.0 + projection_scale) * (1.0 + range)
    });
    if reach
        .iter()
        .any(|range| !range.is_finite() || *range >= f64::from(i32::MAX - 2))
    {
        return Err(ShellffError::InvalidInput(
            "CUDA periodic image range exceeds i32".into(),
        ));
    }
    if size == 0 {
        return Ok(None);
    }
    let geo = Geometry {
        h: cell.h,
        reach,
        cutoff2: cutoff * cutoff,
        switch_on: (cutoff - 3.0).max(0.5 * cutoff),
        cutoff,
        s6: options.s6,
        s8: options.s8,
    };
    let atoms: Vec<Atom> = positions
        .iter()
        .enumerate()
        .map(|(i, &pos)| Atom {
            pos,
            frac: cell.cart_to_frac(pos),
            sqrt_width: sys.slater_a[i].sqrt(),
            repulsion: sys.rep_k[i],
            sqrt_c6: sys.c6[i].sqrt(),
            sqrt_q: sys.sqrt_q[i],
            shift: shifts[i],
            fragment: sys.frag[i],
        })
        .collect();
    let mut handle = std::ptr::null_mut();
    // SAFETY: atoms contains size initialized repr(C) elements, and geo and
    // the handle output live for the call. On success Job keeps atoms alive
    // until destroy synchronizes. The native error path synchronizes itself.
    let status = unsafe {
        shellff_cuda_short_range_submit(
            atoms.as_ptr(),
            size,
            &geo,
            i32::from(mixed),
            device,
            &mut handle,
        )
    };
    cuda_status(status)?;
    let handle = NonNull::new(handle)
        .ok_or_else(|| ShellffError::Backend("CUDA returned an empty job handle".into()))?;
    Ok(Some(Job { handle, atoms }))
}

impl Job {
    pub(super) fn accumulate(
        self,
        gradient: &mut [[f64; 3]],
        virial: &mut [[f64; 3]; 3],
    ) -> Result<(f64, f64), ShellffError> {
        let mut output = vec![PairSum::default(); self.atoms.len()];
        // SAFETY: output has exactly the initialized extent recorded at
        // submission. Copy and synchronization complete before wait returns.
        let status =
            unsafe { shellff_cuda_short_range_wait(self.handle.as_ptr(), output.as_mut_ptr()) };
        cuda_status(status)?;

        let mut exchange = 0.0;
        let mut dispersion = 0.0;
        for (atom, out) in gradient.iter_mut().zip(output) {
            exchange += out.exchange;
            dispersion += out.dispersion;
            for a in 0..3 {
                atom[a] += out.gradient[a];
                for b in 0..3 {
                    virial[a][b] += out.virial[a][b];
                }
            }
        }
        Ok((exchange, dispersion))
    }
}
