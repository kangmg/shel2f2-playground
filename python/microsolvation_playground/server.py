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

from . import __version__, chem, solvents
from .jobs import EngineProbe, JobManager

STATIC = Path(__file__).resolve().parent / "static"
MAX_BODY = 4 * 1024 * 1024
_JOB_RE = re.compile(r"^/api/jobs/([0-9a-f]{16})(/events|/cancel)?$")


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
            return self._json(self.app.probe.get(refresh="refresh" in query))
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
        if path == "/api/structure":
            try:
                parsed = chem.parse_xyz(str(body.get("text", "")))
                charge = int(body.get("charge", parsed.get("charge", 0)) or 0)
                spin = body.get("spin") or parsed.get("spin")
                info = chem.describe(parsed["z"], parsed["pos"], charge, int(spin) if spin else None)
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
