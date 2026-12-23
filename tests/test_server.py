"""Server API tests: real HTTP server in a thread, real worker subprocesses.

The toy engine needs nothing; the shellff end-to-end tests run when ``msp_core`` is importable.
"""
import http.client
import importlib.util
import json
import os
import threading

import numpy as np
import pytest

WATER = "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"
CO2 = "3\nCO2\nC 0 0 0\nO 0 0 1.16\nO 0 0 -1.16\n"
ACETATE = ("7\nacetate\nC 0 0 0\nC 1.53 0 0\nO 2.13 1.1 0\nO 2.13 -1.1 0\n"
           "H -0.37 1.02 0\nH -0.37 -0.51 0.89\nH -0.37 -0.51 -0.89\n")
HAS_SHELLFF = importlib.util.find_spec("msp_core") is not None
needs_shellff = pytest.mark.skipif(not HAS_SHELLFF, reason="msp_core not built")


@pytest.fixture(scope="module")
def server():
    os.environ["MSP_TOY_ENGINE"] = "1"
    os.environ["MSP_ML_PYTHON"] = "/nonexistent"   # do not probe the torch venv in tests
    from microsolvation_playground.server import make_server

    httpd, app = make_server(port=0, max_parallel=2)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield app.port
    httpd.shutdown()
    app.jobs.shutdown()
    httpd.server_close()


def req(port, method, path, body=None, headers=None):
    h = {"Host": f"127.0.0.1:{port}"}
    if body is not None:
        h.update({"Content-Type": "application/json", "X-MSP": "1"})
    h.update(headers or {})
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request(method, path, body=None if body is None else json.dumps(body), headers=h)
    r = c.getresponse()
    data = r.read()
    c.close()
    is_json = r.getheader("Content-Type", "").startswith("application/json")
    return r.status, (json.loads(data) if data and is_json else data)


def sse(port, job_id):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    c.request("GET", f"/api/jobs/{job_id}/events", headers={"Host": f"localhost:{port}"})
    r = c.getresponse()
    assert r.status == 200 and r.getheader("Content-Type").startswith("text/event-stream")
    events, kind = [], None
    for raw in r:
        line = raw.decode().rstrip("\n")
        if line.startswith("event: "):
            kind = line[7:]
        elif line.startswith("data: "):
            events.append((kind, json.loads(line[6:])))
            if kind == "state" and events[-1][1]["state"] in ("done", "failed", "cancelled"):
                break
    c.close()
    return events


def run(port, spec):
    st, body = req(port, "POST", "/api/jobs", spec)
    assert st == 201, body
    ev = sse(port, body["id"])
    errors = [d for k, d in ev if k == "error"]
    assert ev[-1][1]["state"] == "done", errors
    return dict(ev)["result"], ev


def test_static_and_catalog(server):
    st, body = req(server, "GET", "/")
    assert st == 200 and b"microsolvation playground" in body
    assert req(server, "GET", "/vendor/3Dmol-min.js")[0] == 200
    assert req(server, "GET", "/../server.py")[0] == 404
    st, body = req(server, "GET", "/api/solvents")
    assert st == 200 and len(body["solvents"]) == 190
    st, body = req(server, "GET", "/api/engines")
    names = {e["name"]: e for e in body["engines"]}
    assert names["toy"]["available"] and {"shellff", "mena", "orbmol"} <= set(names)
    assert names["shellff"]["available"] == HAS_SHELLFF


def test_security_checks(server):
    assert req(server, "GET", "/api/solvents", headers={"Host": "evil.example:80"})[0] == 403
    assert req(server, "POST", "/api/structure", {"text": WATER}, headers={"X-MSP": "0"})[0] == 403
    assert req(server, "POST", "/api/structure", {"text": WATER}, headers={"Origin": "http://evil.example"})[0] == 403
    assert req(server, "POST", "/api/structure", {"text": WATER},
               headers={"Origin": f"http://127.0.0.1:{server}"})[0] == 200


def test_structure_endpoint(server):
    st, body = req(server, "POST", "/api/structure", {"text": WATER, "charge": 0})
    assert st == 200 and body["formula"] == "H2O" and body["n_atoms"] == 3 and body["spin"] == 1
    assert body["shellff_supported"]
    st, body = req(server, "POST", "/api/structure", {"text": "1\n\nFe 0 0 0\n", "charge": 2})
    assert st == 200 and body["shellff_supported"]
    st, body = req(server, "POST", "/api/structure", {"text": "1\n\nPd 0 0 0\n", "charge": 2})
    assert st == 200 and body["shellff_supported"]
    assert req(server, "POST", "/api/structure", {"text": "garbage"})[0] == 400


def test_toy_singlepoint_streams_result(server):
    res, ev = run(server, {"task": "singlepoint", "structure": {"format": "xyz", "text": WATER, "charge": 0},
                           "params": {"engine": "toy"}})
    assert res["engine"] == "toy" and abs(res["energy"]) < 1e-12 and len(res["charges"]) == 3
    kinds = [k for k, _ in ev]
    assert kinds[0] == "state" and "log" in kinds


def test_toy_ir_failure_and_bad_requests(server):
    res, _ = run(server, {"task": "ir", "structure": {"text": WATER}, "params": {"engine": "toy", "optimize": False}})
    assert res["n_modes"] == 3 and max(res["intensity"]) == pytest.approx(1.0)
    assert max(res["spectrum"]["y"]) == pytest.approx(1.0)
    st, body = req(server, "POST", "/api/jobs", {"task": "ir", "structure": {"text": WATER},
                                                 "params": {"engine": "toy", "step": 5}})
    ev = sse(server, body["id"])
    assert ev[-1][1]["state"] == "failed" and any(k == "error" for k, _ in ev)
    assert req(server, "POST", "/api/jobs", {"task": "nope", "structure": {"text": WATER}})[0] == 400
    assert req(server, "POST", "/api/jobs/0123456789abcdef/cancel", {})[0] == 404


@needs_shellff
def test_shellff_singlepoint_optimize_ir_water(server):
    sp, _ = run(server, {"task": "singlepoint", "structure": {"text": WATER}, "params": {"engine": "shellff"}})
    assert sp["engine"] == "shellff" and sum(sp["charges"]) == pytest.approx(0, abs=1e-4)
    opt, ev = run(server, {"task": "optimize", "structure": {"text": WATER}, "params": {}})
    assert opt["converged"] and opt["fmax"] < 0.05 and any(k == "frame" for k, _ in ev)
    ir, _ = run(server, {"task": "ir", "structure": {"text": WATER}, "params": {"engine": "shellff"}})
    f = np.array(ir["frequencies"])
    assert ir["n_modes"] == 3 and ir["n_imaginary"] == 0 and np.all(np.diff(f) > 0)
    d = np.array(ir["displacements"])          # bend < symmetric stretch < antisymmetric stretch
    ax = int(np.argmax(np.abs(np.array(ir["pos"])[1] - np.array(ir["pos"])[2])))  # H-H axis
    assert d[1][1][ax] == pytest.approx(-d[1][2][ax], abs=1e-3)
    assert d[2][1][ax] == pytest.approx(d[2][2][ax], abs=1e-3)
    assert max(ir["intensity"]) == pytest.approx(1.0)


@needs_shellff
def test_shellff_co2_symmetric_stretch_inactive(server):
    ir, _ = run(server, {"task": "ir", "structure": {"text": CO2}, "params": {"engine": "shellff"}})
    f, i = np.array(ir["frequencies"]), np.array(ir["intensity"])
    assert ir["linear"] and ir["n_modes"] == 4
    assert i[2] < 1e-4 and f[0] == pytest.approx(f[1], rel=1e-3)   # bends degenerate; sym stretch dark


@needs_shellff
def test_shellff_microsolvate_then_ir_on_cluster(server):
    ms, ev = run(server, {"task": "microsolvate", "structure": {"text": ACETATE, "charge": -1},
                          "params": {"solvent": "water", "n_solvent": 2, "beam": 2, "n_out": 3}})
    assert len(ms["clusters"]) >= 1 and ms["clusters"][0]["interaction_energy"] < 0
    c = ms["clusters"][0]
    assert len(c["ref_pos"]) == c["n_atoms"] == 13 and sum(c["formal_charges"]) == pytest.approx(-1)
    assert any(k == "progress" for k, _ in ev)
    st = {"text": c["xyz"], "charge": -1, "ref_pos": c["ref_pos"], "fragment_ids": c["fragment_ids"],
          "formal_charges": c["formal_charges"]}
    sp, _ = run(server, {"task": "singlepoint", "structure": st, "params": {"engine": "shellff"}})
    assert sp["energy"] == pytest.approx(c["energy"], abs=1e-4)   # model rebuilt from ref_pos
    ir, _ = run(server, {"task": "ir", "structure": st, "params": {"engine": "shellff", "fmax": 0.005}})
    assert ir["n_modes"] == 3 * 13 - 6 and max(ir["intensity"]) == pytest.approx(1.0)


@needs_shellff
def test_shellff_rejects_unsupported_elements(server):
    # Elements Z = 1..86 (including Fe, Pd, Al, Cu, Sn, Cr, Os) are now supported; check Fe2+ succeeds
    sp, _ = run(server, {"task": "singlepoint", "structure": {"text": "1\n\nFe 0 0 0\n",
                                                               "charge": 2}, "params": {"engine": "shellff"}})
    assert sp["engine"] == "shellff" and np.isfinite(sp["energy"])


DIMER = ("6\nwater dimer\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"
         "O 0 0 3.1173\nH 0 0.7572 2.5308\nH 0 -0.7572 2.5308\n")
HAS_ASEVIEW = importlib.util.find_spec("aseview") is not None


def run_group(port, spec):
    st, body = req(port, "POST", "/api/compare", spec)
    assert st == 201, body
    for j in body["jobs"]:
        sse(port, j["id"])                        # wait for each child to finish
    st, summ = req(port, "GET", f"/api/compare/{body['id']}")
    assert st == 200 and summ["state"] == "done"
    return body, summ


def test_toy_ir_compare_unavailable_engine_does_not_block(server):
    body, summ = run_group(server, {"task": "ir", "structure": {"text": DIMER}, "engines": ["mena", "toy"],
                                    "params": {"optimize": False, "hessian": "partial", "shell_cutoff": 1.0},
                                    "bare_solute": True})
    keys = [c["key"] for c in summ["children"]]
    assert keys == ["mena", "toy", "mena:solute", "toy:solute"]
    by = {c["key"]: c for c in summ["children"]}
    assert by["mena"]["state"] == "failed" and "not available" in by["mena"]["error"]
    assert by["toy"]["state"] == "done" and by["toy"]["hessian"] == "partial" and by["toy"]["n_force_calls"] == 18
    assert by["toy"]["n_modes"] == 9 and by["toy:solute"]["n_modes"] == 3
    assert by["toy"]["rmsd_to_input"]["all"] == pytest.approx(0, abs=1e-6)
    assert len(by["toy"]["top_modes"]) <= 10 and by["toy"]["color"]["light"].startswith("#")
    assert set(summ["combined"]["series"]) == {"toy", "toy:solute"}
    st, csv = req(server, "GET", f"/api/compare/{body['id']}/spectrum.csv")
    assert st == 200 and csv.decode().splitlines()[0] == "wavenumber_cm-1,toy_normalised,toy_solute_normalised"
    st, csv = req(server, "GET", f"/api/compare/{body['id']}/modes.csv?key=toy")
    assert st == 200 and len(csv.decode().splitlines()) == 10
    assert req(server, "GET", f"/api/compare/{body['id']}/modes.csv?key=mena")[0] == 404
    assert req(server, "POST", "/api/compare", {"task": "ir", "structure": {"text": DIMER},
                                                "engines": ["nope"]})[0] == 400
    assert req(server, "GET", "/api/compare/0123456789abcdef")[0] == 404
    # modes are animated in the page's own viewer: there is no aseview normal-mode page any more
    assert req(server, "GET", f"/api/jobs/{by['toy']['job_id']}/modes.html?mode=1")[0] == 404


def test_compare_unsupported_element_fails_one_row_only(server):
    nacl_water = "4\nNa+ water\nNa 0 0 -2.3\nO 0 0 0.1173\nH 0 0.7572 0.7\nH 0 -0.7572 0.7\n"
    body, summ = run_group(server, {"task": "ir", "structure": {"text": nacl_water, "charge": 1},
                                    "engines": ["aimnet2", "toy"], "params": {"optimize": False}})
    by = {c["key"]: c for c in summ["children"]}
    assert [c["key"] for c in summ["children"]] == ["aimnet2", "toy"]
    assert by["aimnet2"]["state"] == "failed" and by["aimnet2"]["error"] == "aimnet2: unsupported element Na"
    assert by["toy"]["state"] == "done" and by["toy"]["n_modes"] == 6
    st, info = req(server, "POST", "/api/structure", {"text": nacl_water, "charge": 1})
    assert st == 200 and info["aimnet2_supported"] is False and any("aimnet2 cannot treat Na" in n for n in info["notes"])


def test_toy_optimize_compare_rmsd_and_overlay(server):
    body, summ = run_group(server, {"task": "optimize", "structure": {"text": WATER}, "engines": ["toy", "orbmol"],
                                    "params": {"fmax": 0.02}})
    by = {c["key"]: c for c in summ["children"]}
    assert by["toy"]["state"] == "done" and by["toy"]["converged"] and by["orbmol"]["state"] == "failed"
    assert summ["rmsd"]["keys"] == ["toy"] and summ["rmsd"]["all"] == [[pytest.approx(0, abs=1e-9)]]
    st, eng = req(server, "GET", "/api/engines")
    assert "aseview" in eng["viewers"] and eng["engine_colors"]["mena"]["dark"] == "#e76624"
    if HAS_ASEVIEW:
        st, html = req(server, "GET", f"/api/compare/{body['id']}/overlay.html?input=1")
        assert st == 200 and b"aseview-settings" in html
    assert req(server, "GET", f"/api/compare/{body['id']}/spectrum.csv")[0] == 409


def test_structure_endpoint_hessian_estimate(server):
    st, body = req(server, "POST", "/api/structure", {"text": DIMER, "shell_cutoff": 1.0})
    est = body["hessian_estimate"]
    assert st == 200 and est["solute_atoms"] == 3 and est["shell_atoms"] == 3 and est["has_solvent"]
    assert est["full_force_calls"] == 36 and est["partial_force_calls"] == 18


@needs_shellff
def test_server_v030_engine_label_21_elements_and_md_ir_job(server):
    st, eng = req(server, "GET", "/api/engines")
    assert st == 200
    names = {e["name"]: e for e in eng["engines"]}
    assert names["shellff"]["label"] == "shellff 2026.12.10 (Rust)"

    st, info_zn = req(server, "POST", "/api/structure", {"text": "1\n\nZn 0 0 0\n", "charge": 2})
    assert st == 200 and info_zn["shellff_supported"] is True

    st, info_fe = req(server, "POST", "/api/structure", {"text": "1\n\nFe 0 0 0\n", "charge": 2})
    assert st == 200 and info_fe["shellff_supported"] is True

    md_res, ev = run(server, {
        "task": "md_ir",
        "structure": {"text": WATER, "charge": 0},
        "params": {
            "engine": "shellff",
            "ensemble": "nve",
            "steps": 300,
            "dt_fs": 0.5,
            "temp_k": 300.0,
            "optimize": True,
        },
    })
    assert md_res["engine"] == "shellff"
    assert md_res["quantum_correction"] == "harmonic_dipole_velocity_Ramirez2004"
    assert md_res["etot_std_meV_per_atom"] < 0.25
    assert len(md_res["spectrum"]["x"]) > 50 and max(md_res["spectrum"]["y"]) == pytest.approx(1.0)
    assert "3\n" in md_res["trajectory_xyz"] and any(k == "progress" for k, _ in ev)

