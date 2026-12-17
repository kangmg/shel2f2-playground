"""Task implementations run inside the worker subprocess. ``emit(type, payload)`` streams events."""
from __future__ import annotations

import time

import numpy as np

from . import chem, ir, md, optim, solvents
from .engines import get_engine

DEBYE_PER_EA = 4.80320471
AUTO_FULL_MAX_ATOMS = 40      # hessian="auto": full Hessian up to this many atoms, else solute + first shell


class TaskError(RuntimeError):
    pass


def load_structure(spec: dict) -> dict:
    st = spec.get("structure") or {}
    fmt = st.get("format", "xyz")
    if fmt != "xyz":
        raise TaskError(f"unsupported structure format {fmt!r}")
    parsed = chem.parse_xyz(st.get("text", ""))
    charge = int(st.get("charge", parsed.get("charge", 0)) or 0)
    spin = st.get("spin", parsed.get("spin"))
    n_elec = int(parsed["z"].sum()) - charge
    spin = int(spin) if spin else (1 if n_elec % 2 == 0 else 2)
    out = {"z": parsed["z"], "pos": parsed["pos"], "charge": charge, "spin": spin,
           "fragment_ids": None, "formal_charges": None, "ref_pos": None}
    n = len(parsed["z"])
    if st.get("ref_pos") is not None:
        ref = np.asarray(st["ref_pos"], dtype=np.float64)
        if ref.shape != (n, 3) or not np.all(np.isfinite(ref)):
            raise TaskError(f"ref_pos must be {n} x 3 finite numbers")
        out["ref_pos"] = ref
    for key in ("fragment_ids", "formal_charges"):
        if st.get(key) is not None:
            if len(st[key]) != n:
                raise TaskError(f"{key} has {len(st[key])} entries for {n} atoms")
            out[key] = np.asarray(st[key], dtype=np.int64 if key == "fragment_ids" else np.float64)
    return out


def _engine(params: dict, default: str = "shellff"):
    name = params.get("engine", default)
    device = params.get("device", "cpu")
    if device not in ("cpu", "cuda"):
        raise TaskError(f"device must be cpu or cuda, got {device!r}")
    return get_engine(name, device=device)


def _setup(engine, s: dict, pos=None):
    return engine.setup(s["z"], s["pos"] if pos is None else pos, charge=s["charge"], spin=s["spin"],
                        fragment_ids=s["fragment_ids"], formal_charges=s["formal_charges"],
                        ref_pos=s["ref_pos"])


def _ref_out(eng, s) -> dict:
    """Topology a later job needs to rebuild the same shellff model (reference geometry etc.)."""
    if eng.name != "shellff":
        return {}
    return {"ref_pos": np.round(eng.ref_pos, 8).tolist(),
            "fragment_ids": np.asarray(eng.fragment_ids).tolist(),
            "formal_charges": np.asarray(eng.formal_charges, dtype=float).tolist()}


def _fmax(forces) -> float:
    return float(np.linalg.norm(np.asarray(forces).reshape(-1, 3), axis=1).max())


def _props(r: dict) -> dict:
    out = {"energy": float(r["energy"]), "fmax": _fmax(r["forces"])}
    if r.get("charges") is not None:
        out["charges"] = np.round(np.asarray(r["charges"], dtype=np.float64), 5).tolist()
    if r.get("dipole") is not None:
        d = np.asarray(r["dipole"], dtype=np.float64)
        out["dipole"] = np.round(d, 6).tolist()
        out["dipole_debye"] = float(np.linalg.norm(d) * DEBYE_PER_EA)
    return out


class _Throttle:
    def __init__(self, dt=0.25):
        self.dt, self.t = dt, 0.0

    def ready(self, force=False):
        now = time.monotonic()
        if force or now - self.t >= self.dt:
            self.t = now
            return True
        return False


def singlepoint(spec, emit):
    s = load_structure(spec)
    params = spec.get("params") or {}
    eng = _engine(params)
    emit("log", {"message": f"engine {eng.name} on {getattr(eng, 'device', 'cpu')}"})
    _setup(eng, s)
    r = eng.compute(s["pos"])
    res = _props(r)
    res.update(_ref_out(eng, s))
    res.update({"engine": eng.name, "forces": np.round(np.asarray(r["forces"]), 6).tolist(),
                "xyz": chem.write_xyz(s["z"], s["pos"], f"E={res['energy']:.6f} eV engine={eng.name}")})
    return res


def _run_opt(eng, s, params, emit, label="opt", progress_base=0.0, progress_span=1.0):
    is_shellff = eng.name == "shellff"
    fmax = float(params.get("fmax", 0.05 if is_shellff else 0.02))
    max_steps = int(params.get("max_steps", 500))
    frames = []
    thr = _Throttle()

    def cb(step, energy, fm, pos):
        pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
        frames.append((int(step), float(energy), pos.copy()))
        emit("progress", {"stage": label, "step": int(step), "max_steps": max_steps, "energy": float(energy),
                          "fmax": float(fm), "fraction": progress_base + progress_span * min(1.0, step / max_steps)})
        if thr.ready(step == 0):
            emit("frame", {"pos": np.round(pos, 5).tolist(), "label": f"{label} step {step}"})
        return True

    if is_shellff and hasattr(eng, "optimize"):
        o = eng.optimize(s["pos"], fmax=fmax, max_steps=max_steps, callback=cb)
    else:
        o = optim.lbfgs(eng.compute, s["pos"], fmax=fmax, max_steps=max_steps, callback=cb)
    pos = np.asarray(o["pos"], dtype=np.float64).reshape(-1, 3)
    emit("frame", {"pos": np.round(pos, 5).tolist(), "label": f"{label} final"})
    emit("log", {"message": f"{label}: {'converged' if o['converged'] else 'NOT converged'} in {o['steps']} "
                            f"steps, E = {o['energy']:.6f} eV, fmax = {o['fmax']:.4f} eV/A (target {fmax})"})
    return o, pos, frames


def _trajectory_xyz(z, frames, limit=300):
    if len(frames) > limit:
        idx = np.unique(np.linspace(0, len(frames) - 1, limit).round().astype(int))
        frames = [frames[i] for i in idx]
    return "".join(chem.write_xyz(z, p, f"step={st} E={e:.6f} eV") for st, e, p in frames)


def optimize(spec, emit):
    s = load_structure(spec)
    params = spec.get("params") or {}
    eng = _engine(params)
    emit("log", {"message": f"optimising {len(s['z'])} atoms with {eng.name}"})
    _setup(eng, s)
    o, pos, frames = _run_opt(eng, s, params, emit)
    r = eng.compute(pos)
    res = _props(r)
    res.update(_ref_out(eng, s))
    res.update({"engine": eng.name, "steps": int(o["steps"]), "converged": bool(o["converged"]),
                "pos": np.round(pos, 8).tolist(),
                "xyz": chem.write_xyz(s["z"], pos, f"E={res['energy']:.6f} eV engine={eng.name} optimised"),
                "trajectory_xyz": _trajectory_xyz(s["z"], frames)})
    return res


def microsolvate(spec, emit):
    import msp_core

    from .engines.shellff import TABLE_VERSION, check_elements, load_table

    s = load_structure(spec)
    check_elements(s["z"])
    params = spec.get("params") or {}
    name = params.get("solvent", "water")
    n_solv = int(params.get("n_solvent", 4))
    if not 1 <= n_solv <= 64:
        raise TaskError("n_solvent must be between 1 and 64")
    try:
        sz, spos, sfc, sinfo = solvents.arrays(name)
    except KeyError as exc:
        raise TaskError(str(exc)) from None
    check_elements(sz)
    emit("log", {"message": f"microsolvating {len(s['z'])}-atom solute (charge {s['charge']:+d}) with "
                            f"{n_solv} x {sinfo['name']} ({sinfo['formula']}), shellff table {TABLE_VERSION}"})
    table = load_table()

    thr = _Throttle(0.3)

    def cb(stage, info):
        info = dict(info or {})
        payload = {"stage": str(stage), **{k: v for k, v in info.items()
                                            if isinstance(v, (int, float, str, bool)) and k != "message"}}
        if info.get("n_solvent"):
            payload["fraction"] = min(1.0, float(info.get("k", 0)) / float(info["n_solvent"]))
        emit("progress", payload)
        if info.get("message"):
            emit("log", {"message": f"[{stage}] {info['message']}"})
        if info.get("pos") is not None and info.get("z") is not None and thr.ready(stage == "done"):
            emit("frame", {"pos": np.round(np.asarray(info["pos"], dtype=np.float64), 5).tolist(),
                           "symbols": [chem.SYMBOLS[int(k)] for k in info["z"]],
                           "label": f"{stage}: {info.get('k', '')}/{info.get('n_solvent', '')} solvent"})
        return True

    from . import refgeom
    from .engines.shellff import prepare_topology

    if s["ref_pos"] is None:
        sol_frag, sol_fc = prepare_topology(s["z"], s["pos"], int(s["charge"]), s["fragment_ids"], s["formal_charges"])
        solute_ref_pos = refgeom.resolve_reference_positions(s["z"], s["pos"], sol_frag, sol_fc)
    else:
        solute_ref_pos = s["ref_pos"]
    solvent_ref_pos = refgeom.resolve_single_fragment(sz, spos, 0)
    clusters = msp_core.microsolvate(
        s["z"], s["pos"], int(s["charge"]), sz, spos, n_solv, table,
        seed=int(params.get("seed", 0)), beam=int(params.get("beam", 4)), n_out=int(params.get("n_out", 8)),
        callback=cb, solute_ref_pos=solute_ref_pos, solvent_ref_pos=solvent_ref_pos)
    out = []
    for rank, c in enumerate(clusters):
        z = np.asarray(c["z"], dtype=np.int64)
        pos = np.asarray(c["pos"], dtype=np.float64).reshape(-1, 3)
        frag = np.asarray(c["fragment_ids"], dtype=np.int64)
        fc = np.asarray(c["formal_charges"], dtype=np.float64)
        ref = np.asarray(c.get("ref_pos", c["pos"]), dtype=np.float64).reshape(-1, 3)
        item = {"rank": rank + 1, "energy": float(c["energy"]), "ref_pos": np.round(ref, 8).tolist(),
                "interaction_energy": float(c["interaction_energy"]),
                "n_atoms": int(len(z)), "fragment_ids": frag.tolist(), "formal_charges": fc.tolist(),
                "pos": np.round(pos, 6).tolist(), "symbols": [chem.SYMBOLS[int(k)] for k in z],
                "xyz": chem.write_xyz(z, pos, f"rank={rank + 1} E={float(c['energy']):.6f} eV "
                                              f"Eint={float(c['interaction_energy']):.6f} eV solvent={sinfo['name']} "
                                              f"n={n_solv} charge={s['charge']}")}
        if c.get("charges") is not None:
            item["charges"] = np.round(np.asarray(c["charges"], dtype=np.float64), 5).tolist()
        for key in ("fmax", "converged"):
            if c.get(key) is not None:
                item[key] = float(c[key]) if key == "fmax" else bool(c[key])
        out.append(item)
    if out:
        emit("frame", {"pos": out[0]["pos"], "symbols": out[0]["symbols"], "label": "best cluster"})
    return {"engine": "shellff", "solvent": sinfo["name"], "n_solvent": n_solv, "charge": s["charge"],
            "clusters": out,
            "all_xyz": "".join(c["xyz"] for c in out)}


def ir_task(spec, emit):
    s = load_structure(spec)
    params = spec.get("params") or {}
    eng = _engine(params)
    step = float(params.get("step", 0.01))
    fwhm = float(params.get("fwhm", 10.0))
    if not 1e-4 <= step <= 0.05:
        raise TaskError("finite-difference step must be between 0.0001 and 0.05 A")
    n = len(s["z"])
    scope = params.get("hessian", "auto")
    if scope not in ("auto", "full", "partial"):
        raise TaskError("hessian must be auto, full or partial")
    if scope == "auto":
        scope = "full" if n <= AUTO_FULL_MAX_ATOMS else "partial"
    cutoff = float(params.get("shell_cutoff", 3.5))
    if not 0.0 <= cutoff <= 10.0:
        raise TaskError("shell_cutoff must be between 0 and 10 A")
    emit("log", {"message": f"IR with {eng.name} on {getattr(eng, 'device', 'cpu')}: {scope} Hessian "
                            f"(step {step} A), Lorentzian FWHM {fwhm} cm-1"})
    _setup(eng, s)
    pos = s["pos"]
    opt_info = None
    if params.get("optimize", True):
        p = dict(params)
        p.setdefault("fmax", 1e-3 if eng.name == "shellff" else 0.01)
        o, pos, _ = _run_opt(eng, s, p, emit, label="pre-optimisation", progress_span=0.3)
        opt_info = {"steps": int(o["steps"]), "converged": bool(o["converged"]), "fmax": float(o["fmax"])}
    base = 0.3 if opt_info else 0.0

    def prog(done, total):
        if done == total or done % max(1, total // 50) == 0:
            emit("progress", {"stage": "finite differences", "done": done, "total": total,
                              "fraction": base + (1 - base) * done / total})

    active = None
    if scope == "partial":
        frag_for_shell = eng.fragment_ids if getattr(eng, "fragment_ids", None) is not None else s["fragment_ids"]
        active = chem.shell_atoms(s["z"], pos, frag_for_shell, cutoff)
        emit("log", {"message": f"partial Hessian: {len(active)} of {n} atoms displaced (solute + molecules "
                                f"within {cutoff} A), {6 * len(active)} force calls"})
    else:
        emit("log", {"message": f"full Hessian: {6 * n} force calls"})
    res = ir.ir_spectrum(eng.compute, s["z"], pos, step=step, fwhm=fwhm, progress=prog, active=active)
    res["shell_cutoff"] = cutoff if scope == "partial" else None
    r0 = eng.compute(pos)
    res.update(_props(r0))
    res.update(_ref_out(eng, s))
    res.update({"engine": eng.name, "pre_optimisation": opt_info, "pos": np.round(pos, 8).tolist(),
                "symbols": [chem.SYMBOLS[int(k)] for k in s["z"]],
                "xyz": chem.write_xyz(s["z"], pos, f"E={res['energy']:.6f} eV engine={eng.name} IR geometry"),
                "intensity_note": "intensities |dmu/dQ|^2 normalised to the strongest real mode = 1"})
    if not res["has_intensities"]:
        emit("log", {"message": f"{eng.name} gave no dipole: frequencies only"})
    if res["n_imaginary"]:
        emit("log", {"message": f"{res['n_imaginary']} imaginary mode(s): the geometry is not a minimum"})
    return res


def md_ir_task(spec, emit):
    s = load_structure(spec)
    params = spec.get("params") or {}
    eng = _engine(params)
    steps = int(params.get("steps", 1200))
    dt_fs = float(params.get("dt_fs", 0.5))
    temp_k = float(params.get("temp_k", 300.0))
    fwhm = float(params.get("fwhm", 12.0))
    ensemble = str(params.get("ensemble", "nve")).lower()
    seed = int(params.get("seed", 0))
    if not 16 <= steps <= 50000:
        raise TaskError("MD steps must be between 16 and 50000")
    if not 0.05 <= dt_fs <= 2.0:
        raise TaskError("dt_fs must be between 0.05 and 2.0 fs")
    if not 1.0 <= temp_k <= 2000.0:
        raise TaskError("temp_k must be between 1 and 2000 K")
    if ensemble not in ("nve", "nvt"):
        raise TaskError("ensemble must be nve or nvt")

    emit("log", {"message": f"MD DACF IR with {eng.name} ({ensemble.upper()}, {steps} steps, dt={dt_fs} fs, T={temp_k} K)"})
    _setup(eng, s)
    pos = s["pos"]
    opt_info = None
    if params.get("optimize", True):
        p = dict(params)
        p.setdefault("fmax", 0.01 if eng.name == "shellff" else 0.02)
        o, pos, _ = _run_opt(eng, s, p, emit, label="pre-optimisation", progress_span=0.2)
        opt_info = {"steps": int(o["steps"]), "converged": bool(o["converged"]), "fmax": float(o["fmax"])}
    base = 0.2 if opt_info else 0.0

    thr = _Throttle(0.3)
    save_every = max(1, steps // 100)
    md_frames = []
    step_counter = [0]

    def traced_compute(p_cur):
        r = eng.compute(p_cur)
        st_i = step_counter[0]
        step_counter[0] += 1
        if st_i == steps or st_i % max(1, steps // 40) == 0:
            emit("progress", {"stage": f"{ensemble.upper()} MD", "done": min(st_i, steps), "total": steps,
                              "energy": float(r["energy"]), "fraction": base + (1.0 - base) * min(1.0, st_i / steps)})
        if st_i % save_every == 0:
            md_frames.append((st_i, float(r["energy"]), np.asarray(p_cur, dtype=np.float64).copy()))
            if thr.ready(st_i == 0):
                emit("frame", {"pos": np.round(p_cur, 5).tolist(), "label": f"MD step {st_i}/{steps}"})
        return r

    if ensemble == "nve":
        traj = md.nve_velocity_verlet(traced_compute, s["z"], pos, dt_fs=dt_fs, steps=steps, temp_k=temp_k, seed=seed)
        etot_std = float(np.std(traj["etot"]) * 1000.0 / max(len(s["z"]), 1))
    else:
        traj = md.langevin_md(traced_compute, s["z"], pos, dt_fs=dt_fs, steps=steps, temp_k=temp_k, seed=seed)
        etot_std = None

    dacf = md.dacf_ir_spectrum(traj["dipoles"], dt_fs=dt_fs, max_cm1=4000.0, smooth_cm1=fwhm, temp_k=temp_k)
    has_int = bool(np.any(np.abs(traj["dipoles"]) > 0.0))
    pos_final = np.asarray(traj["pos_final"], dtype=np.float64)
    r_fin = eng.compute(pos_final)
    emit("frame", {"pos": np.round(pos_final, 5).tolist(), "label": f"MD final ({steps * dt_fs:.1f} fs)"})

    res = {
        "spectrum": {"x": np.round(dacf["freq_cm1"], 2).tolist(), "y": np.round(dacf["intensity_norm"], 5).tolist()},
        "frequencies": [],
        "intensity": [],
        "intensity_km_mol": [],
        "reduced_masses": [],
        "displacements": [],
        "n_modes": 0,
        "n_imaginary": 0,
        "linear": False,
        "fwhm": fwhm,
        "has_intensities": has_int,
        "hessian": f"md_dacf_{ensemble}",
        "ensemble": ensemble,
        "steps": steps,
        "dt_fs": dt_fs,
        "temp_k": temp_k,
        "mean_temperature_K": float(np.mean(traj["temperature_K"])),
        "etot_std_meV_per_atom": etot_std,
        "quantum_correction": dacf["quantum_correction"],
        "trajectory_xyz": _trajectory_xyz(s["z"], md_frames),
    }
    res.update(_props(r_fin))
    res.update(_ref_out(eng, s))
    res.update({
        "engine": eng.name,
        "pre_optimisation": opt_info,
        "pos": np.round(pos_final, 8).tolist(),
        "symbols": [chem.SYMBOLS[int(k)] for k in s["z"]],
        "xyz": chem.write_xyz(s["z"], pos_final, f"E={res['energy']:.6f} eV engine={eng.name} MD final"),
        "intensity_note": "dynamic DACF IR |FFT(dmu/dt)|^2 normalised to strongest band = 1",
    })
    return res


TASKS = {"singlepoint": singlepoint, "optimize": optimize, "microsolvate": microsolvate, "ir": ir_task, "md_ir": md_ir_task}
