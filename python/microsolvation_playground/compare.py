"""Engine comparison groups: one job spec -> one child job per engine (and optionally per bare solute),
plus the pure helpers that summarise them (combined spectra, CSV, RMSD). Runs in the server process.

Group spec::

    {"task": "ir" | "optimize", "structure": {...}, "params": {...},
     "engines": ["shellff", "mena", "orbmol", "aimnet2"], "bare_solute": false, "parallel": false}
"""
from __future__ import annotations

import io

import numpy as np

from . import chem, ir

COMPARE_TASKS = ("ir", "optimize")
ENGINE_ORDER = ("shellff", "mena", "orbmol", "aimnet2", "toy")
# Fixed categorical colour per engine, light / dark steps: dataviz reference palette slots 1-3, and a plum
# for aimnet2 (the palette's slot 4, yellow, fails the all-pairs gates next to orange; this one passes
# all-pairs for the four engines on #ffffff, #1b1c1f and the aseview black #000000).
ENGINE_COLORS = {
    "shellff": {"light": "#257de0", "dark": "#338ced"},
    "mena": {"light": "#f47230", "dark": "#e76624"},
    "orbmol": {"light": "#00b894", "dark": "#00a888"},
    "aimnet2": {"light": "#c434a0", "dark": "#bd2d9a"},
    "toy": {"light": "#6a4ce2", "dark": "#9887ef"},      # test engine only
}
TOP_N = 10


class CompareError(ValueError):
    pass


def engine_color(name: str, mode: str = "dark") -> str:
    return ENGINE_COLORS.get(name, {"light": "#666666", "dark": "#9c9c9c"})[mode]


def child_specs(spec: dict, known: set[str]) -> list[dict]:
    """Validate a group spec; return [{"key", "engine", "variant", "spec"}] in run order."""
    if not isinstance(spec, dict):
        raise CompareError("compare spec must be a JSON object")
    task = spec.get("task", "ir")
    if task not in COMPARE_TASKS:
        raise CompareError(f"task must be one of {', '.join(COMPARE_TASKS)}")
    st = spec.get("structure")
    if not isinstance(st, dict) or not isinstance(st.get("text"), str) or not st["text"].strip():
        raise CompareError("structure.text (XYZ) is required")
    params = spec.get("params") or {}
    if not isinstance(params, dict):
        raise CompareError("params must be an object")
    engines = spec.get("engines")
    if not isinstance(engines, list) or not engines or not all(isinstance(e, str) for e in engines):
        raise CompareError("engines must be a non-empty list of engine names")
    unknown = [e for e in engines if e not in known]
    if unknown:
        raise CompareError(f"unknown engine(s): {', '.join(unknown)}")
    seen = []
    for e in engines:
        if e not in seen:
            seen.append(e)
    engines = sorted(seen, key=lambda e: ENGINE_ORDER.index(e) if e in ENGINE_ORDER else 99)
    params = {k: v for k, v in params.items() if k != "engine"}
    params.setdefault("device", "cpu")
    out = [{"key": e, "engine": e, "variant": "input", "spec": {"task": task, "structure": st,
                                                                  "params": {**params, "engine": e}}}
           for e in engines]
    if spec.get("bare_solute") and task == "ir":
        bare = bare_solute_structure(st)
        out += [{"key": f"{e}:solute", "engine": e, "variant": "solute",
                 "spec": {"task": task, "structure": bare, "params": {**params, "engine": e}}} for e in engines]
    return out


def bare_solute_structure(st: dict) -> dict:
    """The solute alone (fragment of atom 0) with its share of charge and shellff topology."""
    try:
        parsed = chem.parse_xyz(st["text"])
    except chem.StructureError as exc:
        raise CompareError(str(exc)) from None
    z, pos = parsed["z"], parsed["pos"]
    n = len(z)
    frag = st.get("fragment_ids")
    if frag is not None and len(frag) != n:
        raise CompareError("fragment_ids length does not match the structure")
    mask = chem.solute_mask(z, pos, frag)
    if mask.all():
        raise CompareError("the structure is a single fragment: there is no solvent to remove")
    total = int(st.get("charge", parsed.get("charge", 0)) or 0)
    fc = st.get("formal_charges")
    if fc is not None and len(fc) == n:
        charge = int(round(float(np.sum(np.asarray(fc, dtype=float)[mask]))))
    else:
        charge = total
    idx = np.flatnonzero(mask)
    out = {"format": "xyz", "text": chem.write_xyz(z[idx], pos[idx], "bare solute"), "charge": charge}
    for key in ("fragment_ids", "formal_charges", "ref_pos"):
        if st.get(key) is not None and len(st[key]) == n:
            out[key] = [st[key][i] for i in idx]
    return out


# ---------------- geometry ----------------
def kabsch_rmsd(a, b, mask=None) -> float:
    """RMSD after optimal superposition (centroids + Kabsch rotation) of the selected atoms."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 3)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 3)
    if a.shape != b.shape:
        raise ValueError("structures have different atom counts")
    if mask is not None:
        a, b = a[np.asarray(mask)], b[np.asarray(mask)]
    if len(a) == 0:
        return float("nan")
    a = a - a.mean(0)
    b = b - b.mean(0)
    h = a.T @ b
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    diff = a @ r.T - b
    return float(np.sqrt((diff ** 2).sum(1).mean()))


def rmsd_pair(z, a, b) -> dict:
    heavy = np.asarray(z) > 1
    return {"all": kabsch_rmsd(a, b), "heavy": kabsch_rmsd(a, b, heavy) if heavy.any() else None}


# ---------------- spectra ----------------
def top_modes(result: dict, n: int = TOP_N) -> list[dict]:
    """Strongest ``n`` real modes by normalised intensity, returned sorted by frequency."""
    f = np.asarray(result.get("frequencies") or [], dtype=float)
    inten = result.get("intensity")
    if inten is None or not len(f):
        return []
    i = np.asarray(inten, dtype=float)
    km = np.asarray(result.get("intensity_km_mol") or np.full(len(f), np.nan), dtype=float)
    real = np.flatnonzero(f > 0)
    best = real[np.argsort(-i[real], kind="stable")][:n]
    best = best[np.argsort(f[best], kind="stable")]
    return [{"mode": int(k) + 1, "frequency": float(f[k]), "intensity": float(i[k]),
             "intensity_km_mol": float(km[k])} for k in best]


def combined_spectra(results: dict[str, dict], step: float = 1.0) -> dict:
    """One wavenumber grid for every result with intensities; each series normalised to max 1."""
    usable = {k: r for k, r in results.items() if r and r.get("intensity") is not None}
    if not usable:
        return {"x": [], "series": {}}
    fmax = max((max([f for f in r["frequencies"] if f > 0], default=0.0) for r in usable.values()), default=0.0)
    hi = max(4000.0, fmax + 200.0)
    x = None
    series = {}
    for k, r in usable.items():
        x, y = ir.lorentzian_spectrum(r["frequencies"], r["intensity"], fwhm=float(r.get("fwhm", 10.0)),
                                      x_min=0.0, x_max=hi, step=step)
        series[k] = np.round(y, 6).tolist()
    return {"x": np.round(x, 6).tolist(), "series": series}


def combined_csv(combined: dict) -> str:
    keys = list(combined["series"])
    buf = io.StringIO()
    buf.write(",".join(["wavenumber_cm-1"] + [f"{k.replace(':', '_')}_normalised" for k in keys]) + "\n")
    for j, x in enumerate(combined["x"]):
        buf.write(",".join([f"{x:g}"] + [f"{combined['series'][k][j]:.6f}" for k in keys]) + "\n")
    return buf.getvalue()


def modes_csv(result: dict) -> str:
    f = result.get("frequencies") or []
    i = result.get("intensity")
    km = result.get("intensity_km_mol")
    buf = io.StringIO()
    buf.write("mode,frequency_cm-1,intensity_normalised,intensity_km_mol\n")
    for k, fk in enumerate(f):
        buf.write(f"{k + 1},{fk:.4f},{'' if i is None else f'{i[k]:.6f}'},"
                  f"{'' if km is None else f'{km[k]:.6f}'}\n")
    return buf.getvalue()


# ---------------- group summaries ----------------
def _input_geometry(spec: dict):
    try:
        p = chem.parse_xyz(spec["structure"]["text"])
        return p["z"], p["pos"]
    except Exception:  # noqa: BLE001
        return None, None


def _child_base(c: dict) -> dict:
    job = c["job"]
    r = job.result or {}
    return {"key": c["key"], "engine": c["engine"], "variant": c["variant"], "job_id": job.id,
            "state": job.state, "error": job.error, "elapsed_s": r.get("elapsed_s"),
            "color": ENGINE_COLORS.get(c["engine"]), "energy": r.get("energy"),
            "fmax": r.get("fmax"), "n_atoms": r.get("n_atoms") or (len(r["pos"]) if r.get("pos") else None)}


def group_summary(group, include_spectra: bool = True) -> dict:
    """JSON summary of a comparison group (states, per-engine numbers, combined spectra or RMSDs)."""
    z0, pos0 = _input_geometry(group.spec)
    out = {"id": group.id, "task": group.task, "created": group.created,
           "state": "done" if group.finished else "running", "children": []}
    results = {}
    for c in group.children:
        row = _child_base(c)
        r = c["job"].result
        if r and r.get("pos") is not None and c["variant"] == "input" and pos0 is not None \
                and len(r["pos"]) == len(pos0):
            row["rmsd_to_input"] = rmsd_pair(z0, r["pos"], pos0)
        if r and group.task == "ir":
            km = r.get("intensity_km_mol")
            row.update({"n_modes": r.get("n_modes"), "n_imaginary": r.get("n_imaginary"),
                        "hessian": r.get("hessian", "full"), "n_force_calls": r.get("n_force_calls"),
                        "has_intensities": r.get("has_intensities"), "fwhm": r.get("fwhm"),
                        "max_km_mol": float(max(km)) if km else None, "top_modes": top_modes(r),
                        "frequencies": r.get("frequencies"), "intensity": r.get("intensity"),
                        "intensity_km_mol": km, "pre_optimisation": r.get("pre_optimisation")})
            results[c["key"]] = r
        elif r and group.task == "optimize":
            row.update({"steps": r.get("steps"), "converged": r.get("converged")})
            results[c["key"]] = r
        out["children"].append(row)
    if group.task == "ir" and include_spectra:
        out["combined"] = combined_spectra(results)
    if group.task == "optimize":
        keys = [k for k, r in results.items() if r.get("pos") is not None]
        mats = {"all": [], "heavy": []}
        for a in keys:
            ra, rh = [], []
            for b in keys:
                d = rmsd_pair(z0, results[a]["pos"], results[b]["pos"]) if z0 is not None else {"all": None, "heavy": None}
                ra.append(d["all"])
                rh.append(d["heavy"])
            mats["all"].append(ra)
            mats["heavy"].append(rh)
        out["rmsd"] = {"keys": keys, **mats}
    return out


def overlay_frames(group, include_input: bool = False) -> list[dict]:
    """Frames for the optimisation overlay: optional grey input, then each finished engine."""
    z0, pos0 = _input_geometry(group.spec)
    sym = [chem.SYMBOLS[int(k)] for k in z0] if z0 is not None else None
    frames = []
    if include_input and sym is not None:
        frames.append({"key": "input", "symbols": sym, "pos": pos0, "color": "#9c9c9c", "opacity": 0.35})
    for c in group.children:
        r = c["job"].result
        if r and r.get("pos") is not None and c["variant"] == "input":
            frames.append({"key": c["key"], "symbols": r.get("symbols") or sym, "pos": r["pos"],
                           "color": engine_color(c["engine"], "dark")})
    return frames
