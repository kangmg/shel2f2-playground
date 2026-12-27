"""Unified molecular dynamics interface and legacy integrators for ShellFF."""
from __future__ import annotations

import warnings
from operator import index

import numpy as np
from ase import units
from ase.md.md import MolecularDynamics

from microsolvation_playground.engines.shellff_config import (
    MD_OVERRIDE_KEYS,
    ShellffConfig,
    canonical_device,
    classify_md_system,
    cuda_is_available,
    is_cuda_md_cell_compatible,
    is_hmr_safe,
    md_preset,
    normalize_electric_field,
    normalize_hmr_mass,
    normalize_mode,
    normalize_slab_axis,
    parse_device,
    parse_legacy_pbc_backend,
    reject_unknown_kwargs,
    validate_cuda_index,
)

from . import ShellffCalculator, ShellffEngine


class ShellffRESPA(MolecularDynamics):
    """Reversible multiple-time-step integrator for periodic ShellFF.

    .. deprecated::
        Prefer :class:`ShellffMD`, which dispatches automatically between the
        GPU-resident CUDA integrator and CPU/ASE r-RESPA dynamics.

    The timestep is the outer interval in ASE units. The Rust inner loop
    advances intramolecular forces with timestep / inner_steps.
    Charges, observers and the ASE step counter update at outer boundaries.
    Positive friction (in inverse ASE time units) enables symmetric Langevin
    thermostat half steps. No center-of-mass motion is removed.
    """

    def __init__(self, atoms, timestep, *, inner_steps, friction=0.0,
                 temperature_K=None, rng=None, _warn=True, **kwargs):
        if _warn:
            warnings.warn(
                "ShellffRESPA is deprecated as a direct entry point; use ShellffMD instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.inner_steps = index(inner_steps)
        if self.inner_steps < 1 or not 0 < timestep < np.inf:
            raise ValueError("inner_steps and timestep must be positive")
        if not 0 <= friction < np.inf:
            raise ValueError("friction must be finite and nonnegative")
        if friction and (temperature_K is None or not 0 <= temperature_K < np.inf):
            raise ValueError("positive friction requires a nonnegative temperature_K")
        if not friction and temperature_K is not None:
            raise ValueError("temperature_K requires positive friction")
        if not isinstance(atoms.calc, ShellffCalculator):
            raise TypeError("ShellffRESPA requires ShellffCalculator")
        if not atoms.pbc.all() or atoms.constraints:
            raise ValueError("ShellffRESPA requires unconstrained atoms with 3D PBC")
        masses = atoms.get_masses()
        if not np.all(np.isfinite(masses) & (masses > 0)):
            raise ValueError("masses must be finite and positive")
        self._cell = atoms.cell.array.copy()
        self._mass = masses
        self._calculator = atoms.calc
        self._timestep = timestep
        self._rng = np.random.default_rng() if rng is None else rng
        self._decay = np.exp(-0.5 * friction * timestep)
        self._noise = None
        if friction:
            variance = -np.expm1(-friction * timestep) * units.kB * temperature_K
            self._noise = np.sqrt(variance * masses[:, None])
        super().__init__(atoms, timestep, **kwargs)
        self._calculator.reset_warm_start()

    def _thermostat(self, momenta):
        if self._noise is not None:
            momenta *= self._decay
            momenta += self._noise * self._rng.standard_normal(momenta.shape)

    def step(self, forces=None):
        atoms = self.atoms
        if (atoms.calc is not self._calculator or self.dt != self._timestep
                or not np.array_equal(atoms.cell.array, self._cell)
                or not np.array_equal(atoms.get_masses(), self._mass)
                or atoms.constraints or not atoms.pbc.all()):
            raise ValueError("ShellffRESPA requires fixed cell, masses, timestep and calculator with no constraints")
        if forces is None or self._calculator._engine is None:
            forces = atoms.get_forces(md=True)
        p = atoms.get_momenta()
        self._thermostat(p)
        p += 0.5 * self.dt * forces
        if self.inner_steps == 1:
            pos = atoms.get_positions() + self.dt * p / self._mass[:, None]
        else:
            pos, p = self._calculator._engine.model._respa_inner(
                atoms.positions, p, self._mass, self._cell, self.dt, self.inner_steps
            )
        atoms.set_positions(pos)
        forces = atoms.get_forces(md=True)
        p += 0.5 * self.dt * forces
        self._thermostat(p)
        atoms.set_momenta(p)
        return forces


class ShellffCudaMD:
    """Legacy GPU-resident, fixed-cell ShellFF v3 dynamics.

    .. deprecated::
        Use :class:`ShellffMD` with ``device='auto'`` or ``device='cuda:N'``
        and ``mode='accurate' | 'default' | 'fast' | 'turbo'`` instead.
    """

    def __init__(self, atoms, timestep, *, fragment_ids=None, formal_charges=None,
                 electric_field=(0., 0., 0.), spme_grid_spacing=0.45, mixed=False,
                 xl_charge_tol=1e-3, xl_kappa=0.8, pcg_tol=1e-10,
                 friction=0., temperature_K=None, seed=0, inner_steps=1, water_predictor=False,
                 overlay=None, atom_solid_types=None, slab_axis=None,
                 r_cut_ewald=None, r_cut_disp=None, spme_order=6, fast_reciprocal=False,
                 constrain_xh=False, hmr_mass=None, corrector_steps=0, device="cuda:0"):
        from ase.constraints import FixAtoms

        warnings.warn(
            "ShellffCudaMD is deprecated and will be removed in a future release; "
            "use ShellffMD(..., device='cuda:0') instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        dev_kind, dev_idx = parse_device(device)
        if dev_kind != "cuda" or dev_idx is None:
            raise ValueError(f"ShellffCudaMD requires a CUDA device ('cuda' or 'cuda:N'), got {device!r}")

        if not atoms.pbc.all():
            raise ValueError("ShellffCudaMD requires 3D PBC")
        fixed_mask = np.zeros(len(atoms), dtype=np.uint8)
        for cons in atoms.constraints:
            if isinstance(cons, FixAtoms):
                fixed_mask[np.asarray(cons.index, dtype=np.int64)] = 1
            else:
                raise ValueError("ShellffCudaMD supports only FixAtoms constraints")
        if not 0 < timestep < np.inf or not 0 <= friction < np.inf:
            raise ValueError("a positive timestep and nonnegative friction are required")
        if friction and (temperature_K is None or not 0 <= temperature_K < np.inf):
            raise ValueError("positive friction requires a nonnegative temperature_K")
        if not friction and temperature_K is not None:
            raise ValueError("temperature_K requires positive friction")
        self._inner_steps = index(inner_steps)
        if self.inner_steps < 1:
            raise ValueError("inner_steps must be positive")
        if water_predictor and self._inner_steps == 1:
            raise ValueError("water_predictor requires inner_steps > 1")
        if fragment_ids is None:
            fragment_ids = atoms.arrays.get("fragment_id")
        if formal_charges is None:
            formal_charges = atoms.arrays.get("formal_q")
        if atom_solid_types is None and "shellff_type" in atoms.arrays:
            atom_solid_types = [
                None if (x is None or str(x).strip() in ("", "_", "None")) else str(x)
                for x in atoms.arrays["shellff_type"]
            ]
        if "charge" in atoms.info:
            q = int(atoms.info["charge"])
        elif formal_charges is not None:
            q = int(round(float(np.asarray(formal_charges, dtype=np.float64).sum())))
        else:
            q = 0
        engine = ShellffEngine(device="cpu", mode="accurate", overlay=overlay).setup(
            atoms.numbers, atoms.positions, charge=q, cell=atoms.cell.array,
            fragment_ids=fragment_ids, formal_charges=formal_charges,
            atom_solid_types=atom_solid_types,
        )
        if not hasattr(engine.model, "_water_md"):
            raise RuntimeError("ShellffCudaMD requires a CUDA build with cuda-skip-miri")
        inner_dt = timestep / self.inner_steps
        decay = np.exp(-friction * inner_dt)
        noise = np.sqrt(-np.expm1(-2 * friction * inner_dt) * units.kB * (temperature_K or 0.))
        vels = atoms.get_velocities().copy()
        vels[fixed_mask != 0] = 0.0
        self._md = engine.model._water_md(
            atoms.positions, vels, atoms.get_masses(), atoms.cell.array,
            timestep, electric_field, mixed, spme_grid_spacing, pcg_tol, xl_charge_tol,
            xl_kappa, decay, noise, index(seed), self.inner_steps, water_predictor,
            fixed=fixed_mask.tolist(), slab_axis=slab_axis,
            r_cut_ewald=r_cut_ewald, r_cut_disp=r_cut_disp,
            spme_order=index(spme_order), fast_reciprocal=bool(fast_reciprocal),
            constrain_xh=bool(constrain_xh), hmr_mass=hmr_mass, corrector_steps=index(corrector_steps),
            device=dev_idx,
        )
        self._template = atoms.copy()
        self.nsteps = 0
        self.dt = timestep

    @property
    def inner_steps(self):
        """Number of integration substeps per full force interval."""
        return self._inner_steps

    def run(self, steps):
        """Advance a continuous trajectory and return an independent snapshot."""
        steps = index(steps)
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        result = self._md.advance(steps)
        self.nsteps = result["step"]
        result["inner_step"] = self.nsteps * self.inner_steps
        return result

    def get_atoms(self, steps=0):
        """Advance by steps and copy the frame to ASE with cached forces and charges."""
        from ase.calculators.singlepoint import SinglePointCalculator

        frame = self.run(steps)
        atoms = self._template.copy()
        atoms.set_positions(frame["positions"])
        atoms.set_velocities(frame["velocities"])
        atoms.calc = SinglePointCalculator(atoms, forces=frame["forces"], charges=frame["charges"])
        for key in ("step", "inner_step", "force_evaluations", "charge_residual",
                    "max_residual", "propagated", "fallbacks"):
            atoms.info[key] = frame[key]
        return atoms


class ShellffMD:
    """Unified molecular dynamics runner for ShellFF (GPU-resident CUDA & CPU/ASE).

    Automatically classifies the system (water/ions/solid+water vs general organic vs
    pure bond-free solid), resolves the ``device`` and ``mode`` preset, and dispatches:

    * **GPU-resident CUDA MD** (``backend="cuda-md"``) when the resolved device is CUDA,
      the system is orthorhombic 3D PBC with cell sides > 9 Å, and constraints are absent
      or ``FixAtoms`` only.
    * **CPU / ASE fallback** (``backend="respa-cpu" | "respa-cuda" | "ase-cpu" | "ase-cuda"``)
      using :class:`ShellffRESPA` or ASE ``VelocityVerlet`` / ``Langevin`` backed by
      :class:`ShellffCalculator` for 0D systems, triclinic cells, small boxes, or CPU runs.

    All detailed parameters default to ``None`` (inherit from ``mode`` preset). Any explicit
    non-``None`` keyword overrides only that parameter with precedence
    ``explicit kwarg > ShellffConfig > mode preset > default``.
    """

    def __init__(
        self,
        atoms,
        timestep: float | None = None,
        *,
        device: str | None = None,
        mode: str | None = None,
        config: ShellffConfig | None = None,
        temperature_K: float | None = None,
        friction: float | None = None,
        seed: int | None = None,
        charge: int | None = None,
        fragment_ids=None,
        formal_charges=None,
        overlay=None,
        atom_solid_types=None,
        precision: str | None = None,
        pbc_method: str | None = None,
        spme_order: int | None = None,
        spme_grid_spacing: float | None = None,
        ewald_tol: float | None = None,
        r_cut_ewald: float | None = None,
        r_cut_disp: float | None = None,
        slab_axis: int | str | None = None,
        electric_field=None,
        pcg_tol: float | None = None,
        warm_start_order: int | None = None,
        tcg_steps: int | None = None,
        far_field: str | None = None,
        fmm_theta: float | None = None,
        fmm_leaf_size: int | None = None,
        cutoff_rcut: float | None = None,
        cutoff_alpha: float | None = None,
        xl_charge_tol: float | None = None,
        xl_kappa: float | None = None,
        inner_steps: int | None = None,
        water_predictor: bool | None = None,
        fast_reciprocal: bool | None = None,
        constrain_xh: bool | None = None,
        hmr_mass: float | bool | None = None,
        corrector_steps: int | None = None,
        mixed: bool | None = None,
        pbc_backend: str | None = None,
        **extra_kwargs,
    ):
        from ase.constraints import FixAtoms
        from ase.md.langevin import Langevin
        from ase.md.verlet import VelocityVerlet

        reject_unknown_kwargs(extra_kwargs, MD_OVERRIDE_KEYS, "ShellffMD()")

        if mode is not None and config is not None:
            raise ValueError("cannot specify both 'mode' and 'config'")
        if config is not None and not isinstance(config, ShellffConfig):
            raise TypeError(f"config must be a ShellffConfig instance, got {type(config).__name__}")

        # Deprecated legacy kwargs
        legacy_device: str | None = None
        legacy_precision: str | None = None
        if pbc_backend is not None:
            warnings.warn(
                "`pbc_backend` is deprecated; use `device` and `precision` instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            legacy_device, legacy_precision = parse_legacy_pbc_backend(pbc_backend)
            if device is not None:
                raise ValueError("cannot specify both 'device' and deprecated 'pbc_backend'")
            if precision is not None:
                raise ValueError("cannot specify both 'precision' and deprecated 'pbc_backend'")
        if mixed is not None:
            warnings.warn(
                "`mixed` is deprecated; use `precision='mixed'` or `precision='fp64'` instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            if precision is not None or legacy_precision is not None:
                raise ValueError("cannot specify both 'mixed' and 'precision'/'pbc_backend'")
            if not isinstance(mixed, (bool, np.bool_)):
                raise ValueError("mixed must be a bool")
            legacy_precision = "mixed" if bool(mixed) else "fp64"

        # Resolve requested device and mode
        if legacy_device is not None:
            req_device = legacy_device
        elif device is not None:
            req_device = canonical_device(device)
        elif config is not None:
            req_device = config.device
        else:
            req_device = "auto"

        if config is not None:
            req_mode = config.mode
        elif mode is not None:
            req_mode = normalize_mode(mode)
        else:
            req_mode = "default"

        # Gather explicit overrides (explicit kwarg > config)
        raw_overrides: dict[str, object] = {
            "precision": legacy_precision if legacy_precision is not None else precision,
            "pbc_method": pbc_method,
            "spme_order": spme_order,
            "spme_grid_spacing": spme_grid_spacing,
            "ewald_tol": ewald_tol,
            "r_cut_ewald": r_cut_ewald,
            "r_cut_disp": r_cut_disp,
            "slab_axis": slab_axis,
            "electric_field": electric_field,
            "pcg_tol": pcg_tol,
            "warm_start_order": warm_start_order,
            "tcg_steps": tcg_steps,
            "far_field": far_field,
            "fmm_theta": fmm_theta,
            "fmm_leaf_size": fmm_leaf_size,
            "cutoff_rcut": cutoff_rcut,
            "cutoff_alpha": cutoff_alpha,
            "xl_charge_tol": xl_charge_tol,
            "xl_kappa": xl_kappa,
            "timestep": timestep,
            "inner_steps": inner_steps,
            "water_predictor": water_predictor,
            "fast_reciprocal": fast_reciprocal,
            "constrain_xh": constrain_xh,
            "hmr_mass": hmr_mass,
            "corrector_steps": corrector_steps,
            "temperature_K": temperature_K,
            "friction": friction,
            "seed": seed,
        }
        explicit: dict[str, object] = {}
        if config is not None:
            for k in MD_OVERRIDE_KEYS:
                v = getattr(config, k)
                if v is not None:
                    explicit[k] = v
        for k, v in raw_overrides.items():
            if v is not None:
                explicit[k] = v

        # Validate explicit inputs early through ShellffConfig
        validated_explicit = ShellffConfig(device=req_device, mode=req_mode, **explicit)
        explicit_norm: dict[str, object] = {k: getattr(validated_explicit, k) for k in explicit}

        # Validate atoms count, periodicity, masses, constraints
        if len(atoms) == 0:
            raise ValueError("ShellffMD requires at least one atom")
        pbc = np.asarray(atoms.get_pbc(), dtype=bool)
        if pbc.any() and not pbc.all():
            raise ValueError("ShellffMD requires either 3D PBC (all True) or 0D (all False) pbc")
        is_pbc = bool(pbc.all())
        if not is_pbc:
            pbc_only = [
                k for k in ("slab_axis", "electric_field", "xl_charge_tol", "xl_kappa")
                if explicit_norm.get(k) is not None
            ]
            if pbc_only:
                raise ValueError(
                    f"{', '.join(pbc_only)} require 3D periodic boundary conditions (atoms.pbc = True)"
                )
        masses = np.asarray(atoms.get_masses(), dtype=np.float64)
        if not np.all(np.isfinite(masses) & (masses > 0.0)):
            raise ValueError("masses must be finite and positive")

        fixed_mask = np.zeros(len(atoms), dtype=np.uint8)
        only_fix_atoms = True
        for cons in atoms.constraints:
            if isinstance(cons, FixAtoms):
                fixed_mask[np.asarray(cons.index, dtype=np.int64)] = 1
            else:
                only_fix_atoms = False
        has_constraints = bool(atoms.constraints)

        # Resolve topology metadata symmetrically with ShellffCalculator
        if fragment_ids is None and "fragment_id" in atoms.arrays:
            fragment_ids = atoms.arrays["fragment_id"]
        if formal_charges is None and "formal_q" in atoms.arrays:
            formal_charges = atoms.arrays["formal_q"]
        if atom_solid_types is None and "shellff_type" in atoms.arrays:
            atom_solid_types = [
                None if (x is None or str(x).strip() in ("", "_", "None")) else str(x)
                for x in atoms.arrays["shellff_type"]
            ]
        if charge is not None:
            q = int(charge)
        elif "charge" in atoms.info:
            q = int(atoms.info["charge"])
        elif formal_charges is not None:
            q = int(round(float(np.asarray(formal_charges, dtype=np.float64).sum())))
        else:
            q = 0

        cell_arr = np.asarray(atoms.cell.array, dtype=np.float64) if is_pbc else None
        setup_engine = ShellffEngine(device="cpu", mode="accurate", overlay=overlay).setup(
            atoms.numbers,
            atoms.positions,
            charge=q,
            cell=cell_arr,
            fragment_ids=fragment_ids,
            formal_charges=formal_charges,
            atom_solid_types=atom_solid_types,
        )
        system_kind = classify_md_system(atoms.numbers, setup_engine.fragment_ids)
        hmr_safe = is_hmr_safe(atoms.numbers, masses, setup_engine.fragment_ids)
        self.system_kind = system_kind

        # Determine CUDA device & GPU-resident eligibility
        dev_kind, dev_idx = parse_device(req_device)
        if dev_kind == "cuda":
            assert dev_idx is not None
            validate_cuda_index(dev_idx)
            if not is_pbc:
                raise ValueError(
                    "CUDA device requires 3D periodic boundary conditions (atoms.pbc = True); "
                    "use device='auto' or device='cpu' for 0D systems"
                )
            resolved_dev = f"cuda:{dev_idx}"
        elif dev_kind == "cpu":
            resolved_dev = "cpu"
        else:  # "auto"
            cuda_ok = cuda_is_available()
            cuda_md_geom = (
                is_pbc
                and cell_arr is not None
                and is_cuda_md_cell_compatible(cell_arr)
                and only_fix_atoms
                and hasattr(setup_engine.model, "_water_md")
                and explicit_norm.get("pbc_method") != "direct"
                and explicit_norm.get("tcg_steps") in (None, 0)
            )
            if cuda_ok and cuda_md_geom:
                resolved_dev = "cuda:0"
            elif (
                cuda_ok
                and is_pbc
                and explicit_norm.get("slab_axis") is None
                and explicit_norm.get("pbc_method") != "direct"
            ):
                resolved_dev = "cuda:0"
            else:
                resolved_dev = "cpu"

        on_cuda = resolved_dev.startswith("cuda")
        use_cuda_md = (
            on_cuda
            and is_pbc
            and cell_arr is not None
            and is_cuda_md_cell_compatible(cell_arr)
            and only_fix_atoms
            and hasattr(setup_engine.model, "_water_md")
            and explicit_norm.get("pbc_method") != "direct"
            and explicit_norm.get("tcg_steps") in (None, 0)
        )
        can_respa = is_pbc and not has_constraints

        # Reject explicit GPU-resident-only knobs when running on CPU / ASE fallback
        if not use_cuda_md:
            gpu_only_reasons = []
            if explicit_norm.get("constrain_xh") is True:
                gpu_only_reasons.append("constrain_xh=True")
            hmr_exp = explicit_norm.get("hmr_mass")
            if isinstance(hmr_exp, float) and hmr_exp > 0.0:
                gpu_only_reasons.append(f"hmr_mass={hmr_exp}")
            if explicit_norm.get("water_predictor") is True:
                gpu_only_reasons.append("water_predictor=True")
            if explicit_norm.get("fast_reciprocal") is True:
                gpu_only_reasons.append("fast_reciprocal=True")
            if (explicit_norm.get("corrector_steps") or 0) > 0:
                gpu_only_reasons.append(f"corrector_steps={explicit_norm['corrector_steps']}")
            if gpu_only_reasons:
                raise ValueError(
                    f"{', '.join(gpu_only_reasons)} require the GPU-resident CUDA MD backend "
                    "(CUDA device + orthorhombic 3D PBC cell with sides > 9 A + FixAtoms/unconstrained); "
                    f"resolved device is {resolved_dev!r}"
                )
            if on_cuda and explicit_norm.get("slab_axis") is not None:
                raise ValueError(
                    "slab_axis on CUDA requires the GPU-resident CUDA MD backend "
                    "(orthorhombic 3D PBC cell with sides > 9 A + FixAtoms/unconstrained); "
                    "use device='cpu' for triclinic or small-cell slab MD"
                )
            if not can_respa and (explicit_norm.get("inner_steps") or 1) > 1:
                raise ValueError(
                    "inner_steps > 1 on the CPU/ASE backend requires unconstrained 3D PBC atoms"
                )

        # Merge preset + explicit overrides
        preset = md_preset(
            req_mode,
            system_kind=system_kind,
            use_cuda_md=use_cuda_md,
            on_cuda=on_cuda,
            can_respa=can_respa,
            hmr_safe=hmr_safe,
        )
        merged: dict[str, object] = {**preset, "device": resolved_dev, "mode": req_mode}
        for k, v in explicit_norm.items():
            if k == "hmr_mass" and v is False:
                merged["hmr_mass"] = None
            else:
                merged[k] = v

        # Thermostat defaults: temperature_K without friction -> friction = 0.01 / units.fs
        eff_temp = merged.get("temperature_K")
        eff_fric = merged.get("friction")
        if eff_temp is not None and eff_fric is None:
            eff_fric = 0.01 / units.fs
            merged["friction"] = eff_fric
        elif eff_temp is None and eff_fric is None:
            eff_fric = 0.0
            merged["friction"] = 0.0
        if eff_fric and eff_temp is None:
            raise ValueError("positive friction requires temperature_K")
        if not eff_fric and eff_temp is not None:
            raise ValueError(
                "temperature_K requires positive friction (omit friction to default to 0.01 / fs)"
            )

        # If user explicitly set inner_steps=1 without explicitly setting water_predictor=True,
        # turn off preset-inherited water_predictor cleanly; explicit water_predictor=True errors.
        if merged.get("inner_steps") == 1 and merged.get("water_predictor") is True:
            if explicit_norm.get("water_predictor") is True:
                raise ValueError("water_predictor=True requires inner_steps > 1")
            merged["water_predictor"] = False

        # Validate xl_kappa requires xl_charge_tol
        if merged.get("xl_kappa") is not None and merged.get("xl_charge_tol") is None:
            raise ValueError("xl_kappa requires xl_charge_tol")

        # Validate precision on CPU
        if not on_cuda and merged.get("precision") == "mixed":
            raise ValueError(
                f"precision='mixed' is only supported on CUDA devices (resolved device is {resolved_dev!r})"
            )

        # Validate constrain_xh + inner_steps > 1
        if merged.get("constrain_xh") is True and int(merged.get("inner_steps") or 1) > 1:
            raise ValueError(
                "constrain_xh=True cannot be combined with inner_steps > 1 "
                "(pass inner_steps=1 or constrain_xh=False)"
            )

        # Normalize electric_field default for GPU-resident MD
        if merged.get("electric_field") is None:
            merged["electric_field"] = (0.0, 0.0, 0.0) if use_cuda_md else None

        # Validate final resolved ShellffConfig
        resolved_cfg = ShellffConfig(**merged)

        self._config: ShellffConfig = resolved_cfg
        self._resolved_device: str = resolved_dev
        self._template = atoms.copy()
        self.atoms = atoms.copy()
        self.dt = float(resolved_cfg.timestep)
        self._inner_steps = int(resolved_cfg.inner_steps or 1)
        self.nsteps = 0
        self._observers: list[list] = []

        # Build execution engine
        self._md = None
        self._ase_dyn = None
        self._ase_calc: ShellffCalculator | None = None
        self._ase_force_evals = 0
        self._ase_propagated = 0
        self._ase_fallbacks = 0
        self._ase_last_res = 0.0
        self._ase_max_res = 0.0

        if use_cuda_md:
            _, cuda_idx = parse_device(resolved_dev)
            assert cuda_idx is not None
            inner_dt = self.dt / self._inner_steps
            fric = float(resolved_cfg.friction or 0.0)
            temp_k = float(resolved_cfg.temperature_K or 0.0)
            decay = float(np.exp(-fric * inner_dt))
            noise = float(np.sqrt(-np.expm1(-2.0 * fric * inner_dt) * units.kB * temp_k))
            vels = self.atoms.get_velocities().copy()
            vels[fixed_mask != 0] = 0.0
            self.atoms.set_velocities(vels)
            efield = list(resolved_cfg.electric_field or (0.0, 0.0, 0.0))
            self._md = setup_engine.model._water_md(
                self.atoms.positions,
                vels,
                masses,
                cell_arr,
                self.dt,
                efield,
                resolved_cfg.precision == "mixed",
                float(resolved_cfg.spme_grid_spacing),
                float(resolved_cfg.pcg_tol),
                float(resolved_cfg.xl_charge_tol),
                float(resolved_cfg.xl_kappa),
                decay,
                noise,
                int(resolved_cfg.seed or 0),
                self._inner_steps,
                bool(resolved_cfg.water_predictor),
                fixed=fixed_mask.tolist(),
                slab_axis=resolved_cfg.slab_axis,
                r_cut_ewald=resolved_cfg.r_cut_ewald,
                r_cut_disp=resolved_cfg.r_cut_disp,
                spme_order=int(resolved_cfg.spme_order or 6),
                fast_reciprocal=bool(resolved_cfg.fast_reciprocal),
                constrain_xh=bool(resolved_cfg.constrain_xh),
                hmr_mass=resolved_cfg.hmr_mass if isinstance(resolved_cfg.hmr_mass, float) else None,
                corrector_steps=int(resolved_cfg.corrector_steps or 0),
                device=cuda_idx,
            )
            self._backend = "cuda-md"
            self._sync_atoms_from_frame(self._read_cuda_frame(0))
        else:
            calc_kwargs = {
                "device": resolved_dev,
                "mode": req_mode,
                "precision": resolved_cfg.precision,
                "pbc_method": resolved_cfg.pbc_method if is_pbc else None,
                "spme_order": resolved_cfg.spme_order if is_pbc else None,
                "spme_grid_spacing": resolved_cfg.spme_grid_spacing if is_pbc else None,
                "ewald_tol": resolved_cfg.ewald_tol if is_pbc else None,
                "r_cut_ewald": resolved_cfg.r_cut_ewald if is_pbc else None,
                "r_cut_disp": resolved_cfg.r_cut_disp if is_pbc else None,
                "slab_axis": resolved_cfg.slab_axis if is_pbc else None,
                "electric_field": resolved_cfg.electric_field if is_pbc else None,
                "pcg_tol": resolved_cfg.pcg_tol,
                "warm_start_order": resolved_cfg.warm_start_order,
                "tcg_steps": resolved_cfg.tcg_steps,
                "far_field": resolved_cfg.far_field if not is_pbc else None,
                "fmm_theta": resolved_cfg.fmm_theta if not is_pbc else None,
                "fmm_leaf_size": resolved_cfg.fmm_leaf_size if not is_pbc else None,
                "cutoff_rcut": resolved_cfg.cutoff_rcut if not is_pbc else None,
                "cutoff_alpha": resolved_cfg.cutoff_alpha if not is_pbc else None,
                "xl_charge_tol": resolved_cfg.xl_charge_tol if is_pbc else None,
                "xl_kappa": resolved_cfg.xl_kappa if (is_pbc and resolved_cfg.xl_charge_tol is not None) else None,
            }
            self._ase_calc = ShellffCalculator(
                charge=q,
                fragment_ids=fragment_ids,
                formal_charges=formal_charges,
                overlay=overlay,
                atom_solid_types=atom_solid_types,
                **calc_kwargs,
            )
            self.atoms.calc = self._ase_calc
            rng = np.random.default_rng(int(resolved_cfg.seed or 0))
            fric = float(resolved_cfg.friction or 0.0)
            if can_respa and self._inner_steps > 1:
                self._ase_dyn = ShellffRESPA(
                    self.atoms,
                    self.dt,
                    inner_steps=self._inner_steps,
                    friction=fric,
                    temperature_K=resolved_cfg.temperature_K if fric > 0.0 else None,
                    rng=rng,
                    _warn=False,
                )
                self._backend = "respa-cuda" if on_cuda else "respa-cpu"
            elif fric > 0.0:
                self._ase_dyn = Langevin(
                    self.atoms,
                    self.dt,
                    temperature_K=float(resolved_cfg.temperature_K),
                    friction=fric,
                    fixcm=False,
                    rng=rng,
                )
                self._backend = "ase-cuda" if on_cuda else "ase-cpu"
            else:
                self._ase_dyn = VelocityVerlet(self.atoms, self.dt)
                self._backend = "ase-cuda" if on_cuda else "ase-cpu"
            # Prime initial forces/charges cleanly
            self.atoms.get_forces(md=True)
            self._record_ase_step_stats(initial=True)

    @property
    def config(self) -> ShellffConfig:
        """Resolved immutable :class:`ShellffConfig` for this MD run."""
        return self._config

    @property
    def resolved_device(self) -> str:
        """Resolved execution device (``'cpu'`` or ``'cuda:N'``)."""
        return self._resolved_device

    @property
    def backend(self) -> str:
        """Resolved dynamics backend (``'cuda-md'``, ``'respa-cpu'``, ``'respa-cuda'``, ``'ase-cpu'``, ``'ase-cuda'``)."""
        return self._backend

    @property
    def inner_steps(self) -> int:
        """Number of integration substeps per full force interval."""
        return self._inner_steps

    def attach(self, func, interval: int = 1, *args, **kwargs) -> None:
        """Attach an observer ``func(*args, **kwargs)`` called every ``interval`` outer steps."""
        iv = index(interval)
        if iv < 1:
            raise ValueError("observer interval must be >= 1")
        self._observers.append([func, iv, args, kwargs, False])

    def _call_observers(self, step: int) -> None:
        for entry in self._observers:
            func, iv, args, kwargs, step0_done = entry
            if step == 0:
                if not step0_done:
                    entry[4] = True
                    func(*args, **kwargs)
            elif step % iv == 0:
                func(*args, **kwargs)

    def _read_cuda_frame(self, steps: int) -> dict:
        result = self._md.advance(steps)
        self.nsteps = int(result["step"])
        result["inner_step"] = self.nsteps * self._inner_steps
        return result

    def _sync_atoms_from_frame(self, frame: dict) -> None:
        from ase.calculators.singlepoint import SinglePointCalculator

        self.atoms.set_positions(frame["positions"])
        self.atoms.set_velocities(frame["velocities"])
        self.atoms.calc = SinglePointCalculator(
            self.atoms,
            forces=frame["forces"],
            charges=frame["charges"],
        )

    def _record_ase_step_stats(self, *, initial: bool = False) -> None:
        self._ase_force_evals += 1
        res = self._ase_calc.results if self._ase_calc is not None else {}
        if "charge_residual" in res:
            rval = float(res["charge_residual"])
            self._ase_last_res = rval
            if rval > self._ase_max_res:
                self._ase_max_res = rval
        if not initial and "charge_prediction" in res:
            pred = res["charge_prediction"]
            if pred == "propagated":
                self._ase_propagated += 1
            elif pred == "fallback":
                self._ase_fallbacks += 1

    def _snapshot_ase(self) -> dict:
        res = self._ase_calc.results
        return {
            "positions": self.atoms.get_positions().copy(),
            "velocities": self.atoms.get_velocities().copy(),
            "forces": np.asarray(res["forces"], dtype=np.float64).copy(),
            "charges": np.asarray(res["charges"], dtype=np.float64).copy(),
            "step": self.nsteps,
            "inner_step": self.nsteps * self._inner_steps,
            "force_evaluations": self._ase_force_evals,
            "charge_residual": self._ase_last_res,
            "max_residual": self._ase_max_res,
            "propagated": self._ase_propagated,
            "fallbacks": self._ase_fallbacks,
        }

    def run(self, steps: int) -> dict:
        """Advance the trajectory by ``steps`` outer intervals and return a state snapshot."""
        steps = index(steps)
        if steps < 0:
            raise ValueError("steps must be nonnegative")

        if self._observers and self.nsteps == 0:
            self._call_observers(0)

        if self._md is not None:
            if steps == 0 or not self._observers:
                frame = self._read_cuda_frame(steps)
                self._sync_atoms_from_frame(frame)
                return frame
            remaining = steps
            frame = None
            while remaining > 0:
                # Batch up to the next step where any observer fires
                next_delta = min(iv - (self.nsteps % iv) for _, iv, _, _, _ in self._observers)
                chunk = min(remaining, next_delta)
                frame = self._read_cuda_frame(chunk)
                remaining -= chunk
                self._sync_atoms_from_frame(frame)
                self._call_observers(self.nsteps)
            assert frame is not None
            return frame

        # CPU / ASE fallback path
        for _ in range(steps):
            self._ase_dyn.step()
            self.nsteps += 1
            self._record_ase_step_stats()
            if self._observers:
                self._call_observers(self.nsteps)
        return self._snapshot_ase()

    def get_atoms(self, steps: int = 0):
        """Advance by ``steps`` and return an independent ASE ``Atoms`` snapshot."""
        from ase.calculators.singlepoint import SinglePointCalculator

        frame = self.run(steps)
        atoms = self._template.copy()
        atoms.set_positions(frame["positions"])
        atoms.set_velocities(frame["velocities"])
        sp_kwargs = {"forces": frame["forces"], "charges": frame["charges"]}
        if self._ase_calc is not None and "energy" in self._ase_calc.results:
            sp_kwargs["energy"] = float(self._ase_calc.results["energy"])
        atoms.calc = SinglePointCalculator(atoms, **sp_kwargs)
        for key in (
            "step",
            "inner_step",
            "force_evaluations",
            "charge_residual",
            "max_residual",
            "propagated",
            "fallbacks",
        ):
            atoms.info[key] = frame[key]
        return atoms
