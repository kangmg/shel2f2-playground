# %% [markdown]
# # ShellFF water dimer: optimization, Hessian and MD
# One isolated, neutral water dimer, three ways to look at it. Follow the LBFGSLineSearch
# relaxation and partial charges, calculate harmonic IR from a projected Hessian,
# then compare it with IR from three 20 ps classical NVE trajectories on the same potential.
# All three animations are exported by **aseview**, not generated from the plots.
# Reproduce the full run with the repository's **ShellFF comparison notebook**
# GitHub Actions workflow, which uses `uv`, the pinned ShellFF build and Chromium.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.optimize import LBFGSLineSearch
from aseview import MolecularViewer, NormalViewer
from IPython.display import Image, display
from PIL import Image as PILImage
from microsolvation_playground import ShellffCalculator, ShellffEngine, md

OUT = Path('shellff_media')
OUT.mkdir(exist_ok=True)
LABELS = ['O₁', 'H₁a', 'H₁b', 'O₂', 'H₂a', 'H₂b']
plt.rcParams.update({'figure.dpi': 105, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': .2, 'font.size': 10})


def show_plot(fig, filename):
    p = OUT / filename
    fig.savefig(p, dpi=145, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    display(Image(filename=str(p)))


def show_gif(viewer, filename, n=None, fps=12):
    p = OUT / filename
    params = {} if n is None else {'frames': n}
    # Playwright uses a synchronous API; Jupyter's kernel already has an event loop.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(viewer.save_gif, str(p), width=580, height=340,
                    fps=fps, quality='medium', timeout_ms=90000, **params).result()
    with PILImage.open(p) as img:
        assert img.format == 'GIF' and img.n_frames > 1, f'Not animated: {filename}'
        print(f'aseview {filename}: {img.n_frames} frames, {img.width} × {img.height}')
    display(Image(data=p.read_bytes(), format='gif'))


# %% [markdown]
# ## 1. LBFGSLineSearch relaxation: energy, fmax and partial charge
# `fmax` is the largest Cartesian force norm on a single atom. Save a snapshot
# at every accepted LBFGSLineSearch step, including the starting geometry. The intentionally
# perturbed initial dimer is the same starting geometry as the introductory demo.

# %%
atoms = Atoms('OHHOHH', positions=[
    [0, 0, 0], [.960, 0, 0], [-.240, .930, 0], [2.900, 0, 0],
    [3.200, .890, .200], [3.200, -.480, .770],
])
atoms.calc = ShellffCalculator(charge=0, pcg_tol=1e-12)
opt_frames, opt_e, opt_f, opt_q = [], [], [], []


def record():
    energy, forces, charges = (atoms.get_potential_energy(), atoms.get_forces(), atoms.get_charges())
    snap = atoms.copy()
    snap.calc = SinglePointCalculator(snap, energy=energy, forces=forces, charges=charges)
    opt_frames.append(snap)
    opt_e.append(energy)
    opt_f.append(np.linalg.norm(forces, axis=1).max())
    opt_q.append(charges.copy())


limit = 0.002
optimizer = LBFGSLineSearch(atoms, logfile=None, maxstep=0.12)
optimizer.attach(record, interval=1)
assert optimizer.run(fmax=limit, steps=400), 'LBFGSLineSearch did not converge'
opt_q = np.asarray(opt_q)
assert len(opt_frames) == optimizer.nsteps + 1 and opt_f[-1] <= limit
print(f'LBFGSLineSearch: {optimizer.nsteps} steps; fmax {opt_f[0]:.5f} → {opt_f[-1]:.5f} eV/Å; '
      f'energy change {(opt_e[-1]-opt_e[0])*1000:.2f} meV; O···O {atoms.get_distance(0, 3):.4f} Å')
fig, axs = plt.subplots(1, 3, figsize=(10, 2.9), layout='constrained')
axs[0].plot((np.asarray(opt_e) - opt_e[-1]) * 1000, color='#4058bc')
axs[0].set(ylabel='E − E(final) (meV)')
axs[1].semilogy(np.maximum(opt_f, 1e-12), color='#9a4b30', label='max atomic norm')
axs[1].axhline(limit, ls='--', color='gray', label='LBFGS target')
axs[1].set(ylabel='fmax (eV/Å)'); axs[1].legend(fontsize=8)
for j, label in enumerate(LABELS):
    axs[2].plot((opt_q[:, j] - opt_q[0, j]) * 1000, label=label)
axs[2].set(ylabel='Atomic charge shift (milli-e)'); axs[2].legend(ncols=2, fontsize=7)
for ax in axs:
    ax.set_xlabel('LBFGS step')
show_plot(fig, 'optimization_history.png')
idx_opt = np.unique(np.rint(np.linspace(0, len(opt_frames)-1, min(28, len(opt_frames)))).astype(int))
opt_view = MolecularViewer([opt_frames[j] for j in idx_opt], showCell=False, showHBond=True)
show_gif(opt_view, 'shellff_optimization.gif', len(idx_opt), fps=8)

# %% [markdown]
# ## 2. Hessian and harmonic IR
# Central differences of analytic ShellFF forces and total dipoles at ±0.005 Å.
# Mass-weight the Cartesian Hessian and project out the three translations and
# three rotations. The 12 internal modes of this nonlinear six-atom cluster
# have relative intensities proportional to |∂μ/∂Q|². The dipole includes the
# model's geometry-dependent charges and polarization. Repeat at ±0.0025 Å to
# check finite-difference sensitivity. The animation is the strongest computed mode.

# %%
x0 = atoms.positions.copy()
masses = atoms.get_masses()
root_mass = np.sqrt(np.repeat(masses, 3))
r = x0 - np.average(x0, axis=0, weights=masses)
rigid = [np.broadcast_to(v, x0.shape).ravel() * root_mass for v in np.eye(3)]
rigid += [np.cross(v, r).ravel() * root_mass for v in np.eye(3)]
u, sv, _ = np.linalg.svd(np.asarray(rigid).T, full_matrices=True)
assert np.count_nonzero(sv > sv[0] * 1e-10) == 6
internal = u[:, 6:]
eng_h = ShellffEngine.from_atoms(atoms.numbers, x0, charge=0)


def harmonic(step):
    columns, dipoles = [], []
    for axis in np.eye(x0.size).reshape(-1, *x0.shape):
        eng_h.reset_warm_start()
        a = eng_h.compute(x0 + step * axis, pcg_tol=1e-12)
        eng_h.reset_warm_start()
        b = eng_h.compute(x0 - step * axis, pcg_tol=1e-12)
        columns.append(-(a['forces'] - b['forces']).ravel() / (2 * step))
        dipoles.append((a['dipole'] - b['dipole']) / (2 * step))
    h = np.column_stack(columns)
    asym = np.linalg.norm(h - h.T) / np.linalg.norm(h)
    mw = (h + h.T) / (2 * np.outer(root_mass, root_mass))
    eig, basis = np.linalg.eigh(internal.T @ mw @ internal)
    nu = np.sign(eig) * np.sqrt(np.abs(eig) / md.AMU_A2_FS2_TO_EV) * 1e15 / (2 * np.pi * 2.99792458e10)
    normal = (internal @ basis) / root_mass[:, None]
    response = np.asarray(dipoles).T @ normal
    intensity = np.sum(response**2, axis=0)
    return nu, normal.T.reshape(-1, *x0.shape), intensity, asym


nu, modes, intensity, asym = harmonic(.005)
nu_small, _, _, _ = harmonic(.0025)
assert np.isfinite(nu).all() and np.isfinite(intensity).all() and asym < .02
real = nu > 0
assert np.count_nonzero(real) >= 10 and np.max(intensity[real]) > 0
peak_mode = np.flatnonzero(real)[np.argmax(intensity[real])]
print(f'Hessian antisymmetric residual: {asym:.2e}. Max frequency shift at half-step: '
      f'{np.max(abs(nu-nu_small)):.2f} cm⁻¹. Negative (imaginary) modes: {sum(~real)}.')
print('Mode  cm⁻¹    relative IR')
for i in range(len(nu)):
    print(f'{i+1:>4} {nu[i]:>7.1f}   {intensity[i]/intensity[peak_mode]:.4f}')
np.savetxt(OUT/'harmonic_modes.csv', np.c_[np.arange(1, len(nu)+1), nu, nu_small, intensity],
           delimiter=',', header='mode,wavenumber_cm-1,wavenumber_half_step_cm-1,intensity_e2_per_amu', comments='')
mode_vector = modes[peak_mode] / np.max(np.linalg.norm(modes[peak_mode], axis=1))
normal_view = NormalViewer(atoms.copy(), mode_vectors=[mode_vector],
                           frequencies=[float(nu[peak_mode])], n_frames=30, showCell=False)
print(f'Animated strongest harmonic mode: {nu[peak_mode]:.1f} cm⁻¹ (cartoon amplitude, not thermal motion)')
show_gif(normal_view, 'shellff_hessian_mode.gif', 30, fps=12)

# %% [markdown]
# ## 3. 20 ps × 3 NVE: energies, fmax, dipole and charge history
# Velocity Verlet with a 0.5 fs step and initial kinetic temperature of 100 K
# (seeds 17, 29, 43); no thermostat. The histories and GIF below show seed 17;
# spectra use all three seeds. The observer records charge and force on each engine
# call, so the histories are synchronized to the integration steps. Monomer labels
# refer to the original atom groups; partial charges are model quantities, not
# directly measurable atomic charges. The inset-free curves are not smoothed.

# %%
eng_md = ShellffEngine.from_atoms(atoms.numbers, x0, charge=0)
q_history, f_history = [], []


def observe(pos):
    data = eng_md.compute(pos, warm_start_order=4, pcg_tol=1e-9)
    q_history.append(data['charges'].copy())
    f_history.append(np.linalg.norm(data['forces'], axis=1).max())
    return data


dt, steps = .5, 40000
seeds = (17, 29, 43)
replicas = []
for seed in seeds:
    q_history.clear()
    f_history.clear()
    eng_md.reset_warm_start()
    run = md.nve_velocity_verlet(observe, eng_md.z, x0, dt_fs=dt, steps=steps,
                                 temp_k=100, seed=seed, save_coords_every=400)
    q, f = np.asarray(q_history), np.asarray(f_history)
    assert len(q) == steps + 1 and len(run['frames']) == 101
    assert all(np.isfinite(v).all() for v in (run['etot'], run['dipoles'], q, f))
    assert np.max(np.abs(q.sum(axis=1))) < 1e-6
    span = np.ptp(run['etot']) * 1000
    oo_max = max(np.linalg.norm(p[0] - p[3]) for p in run['frames'])
    print(f'Seed {seed}: NVE energy span {span:.4f} meV; largest sampled O···O {oo_max:.3f} Å.')
    replicas.append((run, q, f))
traj, q_history, f_history = replicas[0]
t = np.arange(steps+1) * dt / 1000
e_dev = (traj['etot'] - traj['etot'][0]) * 1000
dipole = np.linalg.norm(traj['dipoles'], axis=1) * 4.8032047
q_a = q_history[:, :3].sum(axis=1)
q_total = q_history.sum(axis=1)
assert len(q_history) == steps+1 and len(traj['frames']) == 101
assert all(np.isfinite(v).all() for v in (e_dev, q_history, f_history, dipole))
assert np.abs(q_total).max() < 1e-6 and np.ptp(q_a) > 1e-8
print(f'NVE energy span {np.ptp(e_dev):.4f} meV; max |Q_total| {np.abs(q_total).max():.2e} e; '
      f'water-1 net-charge swing {np.ptp(q_a)*1000:.3f} milli-e; '
      f'largest per-atom charge swing {np.ptp(q_history, axis=0).max()*1000:.3f} milli-e.')
fig, axs = plt.subplots(3, 2, figsize=(10, 7.2), layout='constrained', sharex=True)
axs[0,0].plot(t, (traj['epot']-traj['epot'][0])*1000, alpha=.76, label='potential')
axs[0,0].plot(t, (traj['ekin']-traj['ekin'][0])*1000, alpha=.7, label='kinetic'); axs[0,0].legend(fontsize=8)
axs[0,0].set(ylabel='Energy shift (meV)')
axs[0,1].plot(t, e_dev, color='#9a4b30'); axs[0,1].set(ylabel='Total energy shift (meV)')
axs[1,0].plot(t, f_history, color='#5861a8'); axs[1,0].set(ylabel='fmax (eV/Å)')
axs[1,1].plot(t, dipole, color='#267f76'); axs[1,1].set(ylabel='Dipole magnitude (D)')
for j, label in enumerate(LABELS):
    axs[2,0].plot(t, (q_history[:,j] - q_history[0,j])*1000, label=label, alpha=.76)
axs[2,0].set(ylabel='Atomic charge shift (milli-e)'); axs[2,0].legend(ncols=3, fontsize=7)
axs[2,1].plot(t, q_a*1000, label='water 1'); axs[2,1].plot(t, (q_total-q_a)*1000, label='water 2')
axs[2,1].set(ylabel='Net monomer charge (milli-e)'); axs[2,1].legend(fontsize=8)
for ax in axs[-1]:
    ax.set_xlabel('Time (ps)')
show_plot(fig, 'md_history.png')
np.savetxt(OUT/'md_history.csv', np.c_[t, traj['epot'], traj['ekin'], e_dev, f_history, dipole, q_a, q_total, q_history], delimiter=',',
           header='time_ps,potential_eV,kinetic_eV,total_shift_meV,fmax_eV_per_A,dipole_D,q_water1_e,q_total_e,q_O1,q_H1a,q_H1b,q_O2,q_H2a,q_H2b', comments='')
md_frames = [Atoms(atoms.symbols, positions=p) for p in traj['frames']]
# Uniform sample of 51 snapshots at 400 fs intervals; display cadence is not real time.
md_view = MolecularViewer(md_frames[::2], showCell=False, showHBond=True)
show_gif(md_view, 'shellff_md.gif', len(md_frames[::2]), fps=14)

# %% [markdown]
# ## 4. Harmonic IR, ensemble MD IR and trajectory-length sensitivity
# For each length, use the first 2, 10 or 20 ps from each of the three runs.
# Average unnormalized dipole-velocity power across seeds before normalizing.
# The prefixes are nested, not independent samples. The nominal Fourier spacings
# are 16.7, 3.34 and 1.67 cm⁻¹ respectively, before zero-padding and Hann window
# broadening. We apply a common 8 cm⁻¹ display smoothing to all MD curves.
# The harmonic 22 cm⁻¹ envelope is just a visual guide. Intensities are relative.
# Three seeds probe reproducibility; the seed range is not a confidence interval.

# %%
lengths = (2, 10, 20)
results = {}
print('Length   Fourier spacing   Mean-spectrum O–H peak   Individual seed peak range')
for length in lengths:
    n = round(length * 1000 / dt) + 1
    spectra = [md.dacf_ir_spectrum(run['dipoles'][:n], dt_fs=dt, max_cm1=4300,
                                   smooth_cm1=8) for run, _, _ in replicas]
    freq = spectra[0]['freq_cm1']
    assert all(np.array_equal(freq, entry['freq_cm1']) for entry in spectra)
    raw = np.stack([entry['intensity_raw'] for entry in spectra])
    mean = raw.mean(axis=0)
    assert np.isfinite(raw).all() and mean.max() > 0
    band = (freq >= 3000) & (freq <= 4200)
    peaks = freq[band][np.argmax(raw[:, band], axis=1)]
    peak = freq[band][np.argmax(mean[band])]
    print(f'{length:>2} ps       {1e12/(2.99792458e10*length):6.2f} cm⁻¹'
          f'           {peak:7.1f} cm⁻¹         {peaks.min():.1f}–{peaks.max():.1f} cm⁻¹')
    results[length] = (freq, mean / mean.max(), raw / mean.max())

freq, md_ir, seed_curves = results[20]
gauss = np.exp(-0.5*((freq[:,None]-nu[real])/(22/2.35482))**2) @ intensity[real]
gauss /= gauss.max()
fig, (ax, bx) = plt.subplots(2, 1, figsize=(9.6, 6.4), layout='constrained')
ax.plot(freq, md_ir, color='#3057aa', lw=1.15, label='20 ps × 3, mean power')
ax.plot(freq, gauss, color='#a85824', lw=1.1, label='Hessian, 22 cm⁻¹ envelope')
ax.vlines(nu[real], 0, intensity[real] / intensity[peak_mode], color='#777c85', lw=.8, alpha=.65, label='Harmonic sticks')
ax.set(xlim=(0, 4300), ylabel='Relative IR intensity')
ax.legend(fontsize=8, loc='upper center', ncols=3)
for length, color in zip(lengths, ('#9a68a6', '#368571', '#3057aa')):
    w, curve, _ = results[length]
    bx.plot(w, curve, color=color, lw=1.1, label=f'{length} ps × 3')
bx.set(xlabel='Wavenumber (cm⁻¹)', ylabel='Relative IR intensity', xlim=(3000, 4200), title='O–H stretching region: sensitivity to trajectory length')
ax.set_xlabel('Wavenumber (cm⁻¹)')
bx.legend(fontsize=8)
show_plot(fig, 'ir_comparison.png')
for length, (w, y, members) in results.items():
    np.savetxt(OUT/f'ir_{length}ps.csv', np.c_[w, y, members.T], delimiter=',',
               header='wavenumber_cm-1,mean_relative_ir,seed17,seed29,seed43', comments='')
print('Band maxima can switch between overlapping stretches; differences are not paired mode shifts.')
