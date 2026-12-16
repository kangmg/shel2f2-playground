"""Local HTTP server: static page + JSON API + Server-Sent Events. Binds to 127.0.0.1 only.

Security model (single local user): the Host header must name 127.0.0.1/localhost on our port
(blocks DNS rebinding); state-changing requests must carry ``X-MSP: 1`` and, when the browser
sends an Origin, it must be our own origin (blocks cross-site requests: a custom header cannot be
sent cross-origin without a CORS preflight, which we never grant).
"""
from __future__ import annotations

import json
import mimetypes
import re
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import __version__, chem, compare, solvents, structview
from .jobs import EngineProbe, JobManager

STATIC = Path(__file__).resolve().parent / "static"
MAX_BODY = 4 * 1024 * 1024
_JOB_RE = re.compile(r"^/api/jobs/([0-9a-f]{16})(/events|/cancel|/modes\.html)?$")
_GROUP_RE = re.compile(r"^/api/compare/([0-9a-f]{16})(/cancel|/spectrum\.csv|/modes\.csv|/overlay\.html)?$")
# aseview pages carry their own inline script bundle; they may only be framed by our page.
VIEWER_CSP = ("default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; style-src 'unsafe-inline'; "
              "img-src data: blob:; worker-src blob:; connect-src 'none'; frame-ancestors 'self'; base-uri 'none'")


class App:
    def __init__(self, port: int, max_parallel: int = 2):
        self.port = port
        self.probe = EngineProbe()
        self.jobs = JobManager(self.probe, max_parallel=max_parallel)

    def allowed_hosts(self) -> set[str]:
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    def allowed_origins(self) -> set[str]:
        return {f"http://{h}" for h in self.allowed_hosts()}


class Handler(BaseHTTPRequestHandler):
    server_version = f"microsolvation-playground/{__version__}"
    protocol_version = "HTTP/1.1"
    app: App  # set on the subclass made by make_server

    def log_request(self, code="-", size="-"):  # quiet: only errors
        try:
            if int(code) >= 400:
                super().log_request(code, size)
        except (TypeError, ValueError):
            pass

    # ---------- helpers ----------
    def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        self._send(status, json.dumps(obj, allow_nan=False).encode(), "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status)

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        if host in self.app.allowed_hosts():
            return True
        self._error(HTTPStatus.FORBIDDEN, "bad Host header")
        return False

    def _write_ok(self) -> bool:
        if self.headers.get("X-MSP") != "1":
            self._error(HTTPStatus.FORBIDDEN, "missing X-MSP header")
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin.lower() not in self.app.allowed_origins():
            self._error(HTTPStatus.FORBIDDEN, "cross-origin request refused")
            return False
        site = self.headers.get("Sec-Fetch-Site")
        if site is not None and site not in ("same-origin", "none"):
            self._error(HTTPStatus.FORBIDDEN, "cross-site request refused")
            return False
        return True

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ValueError("request body too large")
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            raise ValueError("Content-Type must be application/json")
        raw = self.rfile.read(n) if n else b""
        return json.loads(raw.decode("utf-8") or "{}")

    # ---------- routing ----------
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._host_ok():
            return
        url = urlsplit(self.path)
        path, query = url.path, parse_qs(url.query)
        if path == "/api/engines":
            info = dict(self.app.probe.get(refresh="refresh" in query))
            info["viewers"] = {"aseview": structview.version()}
            info["engine_colors"] = compare.ENGINE_COLORS
            return self._json(info)
        if path == "/api/solvents":
            return self._json({"solvents": solvents.summary()})
        if path.startswith("/api/solvents/"):
            try:
                s = solvents.get(path.rsplit("/", 1)[1])
            except KeyError as exc:
                return self._error(404, str(exc))
            return self._json({**s, "xyz": chem.write_xyz(s["z"], s["coords"], s["name"])})
        if path == "/api/jobs":
            return self._json({"jobs": [j.summary() for j in self.app.jobs.jobs.values()]})
        if path == "/api/health":
            return self._json({"ok": True, "version": __version__})
        m = _JOB_RE.match(path)
        if m and m.group(2) == "/events":
            return self._sse(m.group(1), query)
        if m and m.group(2) == "/modes.html":
            return self._modes_html(m.group(1), query)
        g = _GROUP_RE.match(path)
        if g:
            return self._group_get(g.group(1), g.group(2), query)
        if m and m.group(2) is None:
            job = self.app.jobs.get(m.group(1))
            if job is None:
                return self._error(404, "no such job")
            return self._json({**job.summary(), "spec": job.spec})
        if path.startswith("/api/"):
            return self._error(404, "not found")
        return self._static(path)

    def do_POST(self):
        if not self._host_ok() or not self._write_ok():
            return
        path = urlsplit(self.path).path
        try:
            body = self._body()
        except (ValueError, UnicodeDecodeError) as exc:
            return self._error(400, f"bad request: {exc}")
        if path == "/api/jobs":
            try:
                job = self.app.jobs.submit(body)
            except ValueError as exc:
                return self._error(400, str(exc))
            return self._json({"id": job.id, "state": job.state}, 201)
        if path == "/api/compare":
            try:
                group = self.app.jobs.submit_group(body)
            except ValueError as exc:
                return self._error(400, str(exc))
            return self._json({"id": group.id, "task": group.task,
                               "jobs": [{"key": c["key"], "engine": c["engine"], "variant": c["variant"],
                                         "id": c["job"].id, "state": c["job"].state} for c in group.children]},
                              201)
        g = _GROUP_RE.match(path)
        if g and g.group(2) == "/cancel":
            if not self.app.jobs.cancel_group(g.group(1)):
                return self._error(404, "no such comparison")
            return self._json({"ok": True})
        if path == "/api/structure":
            try:
                parsed = chem.parse_xyz(str(body.get("text", "")))
                charge = int(body.get("charge", parsed.get("charge", 0)) or 0)
                spin = body.get("spin") or parsed.get("spin")
                info = chem.describe(parsed["z"], parsed["pos"], charge, int(spin) if spin else None)
                frag = body.get("fragment_ids")
                if frag is not None and len(frag) != len(parsed["z"]):
                    frag = None
                cutoff = float(body.get("shell_cutoff", 3.5))
                solute = chem.solute_mask(parsed["z"], parsed["pos"], frag)
                shell = chem.shell_atoms(parsed["z"], parsed["pos"], frag, cutoff)
                info["hessian_estimate"] = {"solute_atoms": int(solute.sum()), "shell_atoms": int(len(shell)),
                                            "shell_cutoff": cutoff, "has_solvent": bool(not solute.all()),
                                            "full_force_calls": 6 * len(parsed["z"]),
                                            "partial_force_calls": 6 * int(len(shell))}
            except (chem.StructureError, ValueError, TypeError) as exc:
                return self._error(400, str(exc))
            info["comment"] = parsed["comment"]
            from .engines.shellff import SUPPORTED_Z

            bad = sorted({chem.SYMBOLS[int(k)] for k in parsed["z"] if int(k) not in SUPPORTED_Z})
            info["shellff_supported"] = not bad
            if bad:
                info["notes"].append(f"shellff cannot treat {', '.join(bad)} (supported: H, Li, B, C, N, O, F, "
                                     "Na, P, S, Cl, K, Br); use Mena or OrbMol for IR")
            return self._json(info)
        m = _JOB_RE.match(path)
        if m and m.group(2) == "/cancel":
            if not self.app.jobs.cancel(m.group(1)):
                return self._error(404, "no such job")
            return self._json({"ok": True})
        return self._error(404, "not found")

    def do_PUT(self):
        self._error(405, "method not allowed")

    do_DELETE = do_PATCH = do_PUT

    def do_OPTIONS(self):  # never grant CORS preflights
        self._error(403, "CORS not allowed")

    # ---------- static ----------
    def _static(self, path: str):
        if path in ("", "/"):
            path = "/index.html"
        try:
            target = (STATIC / path.lstrip("/")).resolve()
            target.relative_to(STATIC)
        except (ValueError, OSError):
            return self._error(404, "not found")
        if not target.is_file():
            return self._error(404, "not found")
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        extra = {}
        if target.suffix == ".html":
            extra["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            extra["X-Frame-Options"] = "DENY"
        self._send(200, target.read_bytes(), ctype, extra)

    # ---------- comparison groups & aseview pages ----------
    def _viewer_html(self, html: str):
        self._send(200, html.encode("utf-8"), "text/html; charset=utf-8",
                   {"Content-Security-Policy": VIEWER_CSP, "X-Frame-Options": "SAMEORIGIN"})

    def _csv(self, text: str, name: str):
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        self._send(200, text.encode("utf-8"), "text/csv; charset=utf-8",
                   {"Content-Disposition": f'attachment; filename="{safe}"'})

    def _modes_html(self, job_id: str, query: dict):
        job = self.app.jobs.get(job_id)
        if job is None:
            return self._error(404, "no such job")
        r = job.result
        if not r or r.get("task") != "ir" or r.get("displacements") is None:
            return self._error(409, "job has no IR result")
        if structview.version() is None:
            return self._error(501, "aseview is not installed")
        try:
            mode = int((query.get("mode") or ["0"])[0])
        except ValueError:
            mode = 0
        try:
            html = structview.normal_modes_html(r["symbols"], r["pos"], r["displacements"], r["frequencies"],
                                                mode_index=mode, title=f"{r.get('engine')} normal modes")
        except (ValueError, TypeError, ImportError) as exc:
            return self._error(500, f"aseview: {exc}")
        return self._viewer_html(html)

    def _group_get(self, group_id: str, what: str | None, query: dict):
        group = self.app.jobs.get_group(group_id)
        if group is None:
            return self._error(404, "no such comparison")
        if what is None:
            return self._json(compare.group_summary(group, include_spectra="nospectra" not in query))
        if what == "/spectrum.csv":
            if group.task != "ir":
                return self._error(409, "not an IR comparison")
            combined = compare.group_summary(group)["combined"]
            if not combined["series"]:
                return self._error(409, "no finished spectra yet")
            return self._csv(compare.combined_csv(combined), "ir_compare_spectra.csv")
        if what == "/modes.csv":
            key = (query.get("key") or [""])[0]
            child = next((c for c in group.children if c["key"] == key), None)
            if child is None or not child["job"].result:
                return self._error(404, "no finished result for that engine")
            return self._csv(compare.modes_csv(child["job"].result), f"ir_{key}_modes.csv")
        if what == "/overlay.html":
            if structview.version() is None:
                return self._error(501, "aseview is not installed")
            frames = compare.overlay_frames(group, include_input=(query.get("input") or ["0"])[0] == "1")
            if not frames:
                return self._error(409, "no finished structures yet")
            try:
                html = structview.overlay_html(frames, title="optimised structures")
            except (ValueError, TypeError, ImportError) as exc:
                return self._error(500, f"aseview: {exc}")
            return self._viewer_html(html)
        return self._error(404, "not found")

    # ---------- SSE ----------
    def _sse(self, job_id: str, query: dict):
        job = self.app.jobs.get(job_id)
        if job is None:
            return self._error(404, "no such job")
        start = 0
        last = self.headers.get("Last-Event-ID") or (query.get("from") or [None])[0]
        if last is not None:
            try:
                start = int(last) + (1 if self.headers.get("Last-Event-ID") else 0)
            except ValueError:
                start = 0
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        idx = start
        try:
            self.wfile.write(b"retry: 2000\n\n")
            self.wfile.flush()
            while True:
                with job.cond:
                    if idx >= len(job.events) and not job.finished:
                        job.cond.wait(15.0)
                    batch = job.events[idx:]
                    finished = job.finished
                if batch:
                    chunks = []
                    for seq, kind, data in batch:
                        payload = json.dumps(data, allow_nan=False)
                        chunks.append(f"id: {seq}\nevent: {kind}\ndata: {payload}\n\n")
                    self.wfile.write("".join(chunks).encode())
                    self.wfile.flush()
                    idx += len(batch)
                elif not finished:
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                if finished and idx >= len(job.events):
                    break
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_server(port: int = 8765, max_parallel: int = 2) -> tuple[Server, App]:
    httpd = Server(("127.0.0.1", port), Handler)  # placeholder handler, replaced below
    real_port = httpd.server_address[1]
    app = App(real_port, max_parallel=max_parallel)
    handler = type("BoundHandler", (Handler,), {"app": app})
    httpd.RequestHandlerClass = handler
    app.probe.start()
    return httpd, app


def serve(port: int = 8765, open_browser: bool = True, max_parallel: int = 2) -> None:
    httpd, app = make_server(port, max_parallel)
    url = f"http://127.0.0.1:{app.port}/"
    print(f"microsolvation-playground {__version__} on {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        import webbrowser

        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("stopping", flush=True)
    finally:
        app.jobs.shutdown()
        httpd.server_close()
        time.sleep(0.1)
