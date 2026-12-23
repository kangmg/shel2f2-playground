# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "marimo==0.23.11",
#   "aseview==0.0.28",
#   "ase>=3.24,<4",
#   "numpy>=1.26,<3",
#   "altair>=5.5,<7",
#   "msp-core @ git+https://github.com/kangmg/shel2f2-playground.git@c7520ae74a29737439104e642a31934db7dbe75a#subdirectory=crates/msp-core",
# ]
# ///
import marimo

__generated_with = "0.23.11"
app = marimo.App(width="medium")


@app.cell
def _():
    import csv
    import html
    import importlib.util
    import io
    import sys
    import tempfile
    from pathlib import Path, PurePosixPath
    from urllib.request import urlopen
    from zipfile import ZipFile

    import marimo as mo
    return Path, PurePosixPath, ZipFile, csv, html, importlib, io, mo, sys, tempfile, urlopen


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # ShellFF: water-dimer dynamics and infrared absorption

    Relax a neutral gas-phase water dimer with **ShellFF + ASE**, run a short
    microcanonical trajectory, and calculate a relative IR spectrum from the
    molecular dipole sampled along that trajectory. Explore the motion in 3D
    with **aseview**, then check how well the integrator conserves total energy.

    **Run locally:** `uv run --with marimo==0.23.11 marimo edit --sandbox notebooks/shellff_md_ir.py` from the
    repository root. The first run builds the pinned Rust extension, so install
    Rust (`cargo`/`rustc`) and the platform's native linker first. On molab,
    install the pinned `msp-core` URL from the script header in the Packages
    sidebar if the notebook did not resolve its dependencies automatically.
    """)
    return


@app.cell
def _(Path, PurePosixPath, ZipFile, importlib, io, mo, sys, tempfile, urlopen):
    # The wheel contains msp_core only. Use the matching checkout, or fetch only
    # its Python wrapper files from the same immutable source commit on molab.
    shellff_commit = "c7520ae74a29737439104e642a31934db7dbe75a"
    wanted = ("python", "microsolvation_playground")

    def add_shellff_wrapper():
        if importlib.util.find_spec(wanted[1]) is not None:
            return
        # Only an exact revision is safe to pair with the pinned binary.
        from subprocess import DEVNULL, run
        for parent in (Path.cwd(), *Path.cwd().parents):
            candidate = parent.joinpath(*wanted, "__init__.py")
            if candidate.is_file():
                try:
                    git_head = run(["git", "-C", str(parent), "rev-parse", "HEAD"],
                                   capture_output=True, text=True, check=False).stdout.strip()
                    clean = run(["git", "-C", str(parent), "diff", "--quiet", "HEAD", "--", "python/microsolvation_playground"],
                                stdout=DEVNULL, stderr=DEVNULL, check=False).returncode == 0
                except FileNotFoundError:
                    break
                if git_head == shellff_commit and clean:
                    sys.path.insert(0, str(parent / "python"))
                    return
        url = f"https://codeload.github.com/kangmg/shel2f2-playground/zip/{shellff_commit}"
        with urlopen(url, timeout=45) as response:
            contents = response.read(25_000_001)
        if len(contents) > 25_000_000:
            raise RuntimeError("Pinned ShellFF source archive exceeds the notebook limit")
        target = Path(tempfile.mkdtemp(prefix="shellff-wrapper-"))
        with ZipFile(io.BytesIO(contents)) as archive:
            for member in archive.infolist():
                parts = PurePosixPath(member.filename).parts
                if parts[1:3] != wanted or member.is_dir():
                    continue
                relative = parts[2:]
                if any(part in {".", ".."} or ":" in part or "\\" in part for part in relative):
                    raise ValueError("Unexpected path in the ShellFF source archive")
                output = target.joinpath(*relative)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(archive.read(member))
        if not target.joinpath(wanted[1], "__init__.py").is_file():
            raise RuntimeError("Python wrapper missing from the pinned ShellFF archive")
        sys.path.insert(0, str(target))

    native_available = importlib.util.find_spec("msp_core") is not None
    mo.stop(not native_available, mo.callout(mo.md(
        "**ShellFF's native core is not installed.** Add this package in the molab Packages sidebar "
        "(requires Rust and a linker), or use the local sandbox command above.\n\n"
        f"```text\nmsp-core @ git+https://github.com/kangmg/shel2f2-playground.git@{shellff_commit}#subdirectory=crates/msp-core\n```"
    ), kind="warn"))
    add_shellff_wrapper()
    return (shellff_commit,)


@app.cell
def _(shellff_commit):
    import altair as alt
    import numpy as np
    from ase import Atoms
    from ase.optimize import LBFGSLineSearch
    from aseview import MolecularViewer
    from microsolvation_playground import ShellffCalculator, ShellffEngine, md

    # Keep this cell downstream of dependency bootstrap.
    _ = shellff_commit
    return Atoms, LBFGSLineSearch, MolecularViewer, ShellffCalculator, ShellffEngine, alt, md, np


@app.cell
def _(Atoms, LBFGSLineSearch, ShellffCalculator, np):
    # Order: donor OHH, acceptor OHH. Starting coordinates in Å.
    dimer = Atoms("OHHOHH", positions=[
        [0.000, 0.000, 0.000], [0.960, 0.000, 0.000], [-0.240, 0.930, 0.000],
        [2.900, 0.000, 0.000], [3.200, 0.890, 0.200], [3.200, -0.480, 0.770],
    ])
    dimer.calc = ShellffCalculator(charge=0)
    opt_converged = bool(LBFGSLineSearch(dimer, logfile=None).run(fmax=0.015, steps=150))
    fmax = float(np.linalg.norm(dimer.get_forces(), axis=1).max())
    oo = dimer.get_distance(0, 3)
    return dimer, fmax, oo, opt_converged


@app.cell(hide_code=True)
def _(fmax, mo, oo, opt_converged):
    status = mo.md(f"## 1. Relax the gas-phase dimer\nLBFGSLineSearch {'converged' if opt_converged else 'hit the step limit'} · O···O: **{oo:.3f} Å** · max force: **{fmax:.3f} eV/Å**")
    mo.stop(not opt_converged, mo.vstack([status, mo.callout("Relaxation did not converge; NVE was not started.", kind="warn")]))
    status
    return


@app.cell(hide_code=True)
def _(mo):
    form = mo.ui.dictionary({
        "temperature": mo.ui.slider(50, 300, step=25, value=100, show_value=True, label="Velocity distribution (K)"),
        "duration": mo.ui.dropdown(options={"1 ps": 1, "2 ps": 2, "4 ps": 4}, value="2 ps", label="NVE duration"),
        "dt": mo.ui.dropdown(options={"0.25 fs": 0.25, "0.50 fs": 0.5}, value="0.50 fs", label="Timestep"),
        "seed": mo.ui.number(0, 9999, value=17, label="Seed"),
    }).form(show_clear_button=False, submit_button_label="Run NVE")
    mo.vstack([mo.md("## 2. Run velocity-Verlet MD\nThe temperature sets the starting velocity distribution; there is no thermostat. Defaults run when the notebook loads."), form])
    return (form,)


@app.cell
def _(ShellffEngine, dimer, form, md, np, opt_converged, mo):
    mo.stop(not opt_converged)
    config = form.value or {"temperature": 100, "duration": 2, "dt": 0.5, "seed": 17}
    dt = float(config["dt"])
    step_count = round(float(config["duration"]) * 1000 / dt)
    stride = max(1, step_count // 100)
    engine = ShellffEngine.from_atoms(dimer.numbers, dimer.positions, charge=0)
    engine.reset_warm_start()
    trajectory = md.nve_velocity_verlet(
        lambda p: engine.compute(p, warm_start_order=4, pcg_tol=1e-9),
        engine.z, engine.pos, dt_fs=dt, steps=step_count,
        temp_k=float(config["temperature"]), seed=int(config["seed"] or 0), save_coords_every=stride,
    )
    dipoles = trajectory["dipoles"]
    assert np.isfinite(dipoles).all() and np.linalg.norm(np.ptp(dipoles, axis=0)) > 0, "Missing or invalid dipole trajectory"
    assert np.isfinite(trajectory["etot"]).all(), "Nonfinite total energy"
    spectrum = md.dacf_ir_spectrum(dipoles, dt_fs=dt, max_cm1=4200, smooth_cm1=0)
    return dt, spectrum, step_count, stride, trajectory


@app.cell(hide_code=True)
def _(Atoms, MolecularViewer, dimer, dt, html, mo, stride, trajectory):
    frames = [Atoms(dimer.symbols, positions=p) for p in trajectory["frames"]]
    viewer = MolecularViewer(frames, showCell=False, showHBond=True)
    viewer_html = viewer.get_html()
    mo.vstack([
        mo.md(f"## 3. Inspect the trajectory in aseview\n{len(frames)} saved frames, {dt * stride:g} fs apart. Use the play and frame controls to inspect the motion."),
        mo.Html(f'<iframe title="aseview water-dimer trajectory" style="width:100%;height:580px;border:1px solid #9aa4b7;border-radius:8px" sandbox="allow-scripts" srcdoc="{html.escape(viewer_html, quote=True)}"></iframe>'),
    ])
    return (viewer_html,)


@app.cell(hide_code=True)
def _(alt, csv, dt, io, mo, np, spectrum, step_count, trajectory, viewer_html):
    freq = spectrum["freq_cm1"]
    ir = spectrum["intensity_norm"]
    energy_shift = (trajectory["etot"] - trajectory["etot"][0]) * 1000
    times = np.arange(step_count + 1) * dt / 1000
    ir_chart = alt.Chart(alt.Data(values=[{"nu": float(x), "I": float(y)} for x, y in zip(freq, ir)])).mark_line().encode(
        x=alt.X("nu:Q", title="Wavenumber (cm⁻¹)"), y=alt.Y("I:Q", title="Relative IR intensity"), tooltip=["nu:Q", "I:Q"]
    ).properties(height=240)
    ix = np.linspace(0, step_count, min(step_count + 1, 1001)).astype(int)
    energy_chart = alt.Chart(alt.Data(values=[{"t": float(times[j]), "E": float(energy_shift[j])} for j in ix])).mark_line(color="#cc6234").encode(
        x=alt.X("t:Q", title="Time (ps)"), y=alt.Y("E:Q", title="Δ total energy (meV)"), tooltip=["t:Q", "E:Q"]
    ).properties(height=160)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["wavenumber_cm-1", "relative_intensity"])
    writer.writerows(zip(freq, ir))
    spacing = 1e15 / (2.99792458e10 * step_count * dt)
    mo.vstack([
        mo.md(f"## 4. IR spectrum and NVE check\n{step_count:,} steps at {dt:g} fs · nominal unpadded Fourier spacing **{spacing:.1f} cm⁻¹**. The Hann window broadens bands; zero-padding does not improve resolution. Peak-to-peak total-energy variation: **{np.ptp(energy_shift):.3f} meV**."),
        mo.ui.altair_chart(ir_chart), mo.ui.altair_chart(energy_chart),
        mo.hstack([mo.download(buf.getvalue().encode(), filename="shellff_dimer_ir.csv", label="Download IR CSV", mimetype="text/csv"), mo.download(viewer_html.encode(), filename="shellff_aseview.html", label="Download aseview HTML", mimetype="text/html")], justify="start"),
        mo.md("**Scope:** one short classical CPU trajectory with relative intensities, not an experimental fit, converged spectrum, or GPU speed result. Repeat with a smaller timestep and independent seeds before interpreting weak features. The GPU follow-up would batch independent trajectories and compare force, dipole, energy conservation and throughput against this CPU reference."),
    ])
    return


if __name__ == "__main__":
    app.run()
