"""Job manager: one worker subprocess per job, events kept in memory for SSE relay.

Engines that need PyTorch may live in a different interpreter (default: <project>/.venv-ml);
the worker for a job runs in whichever interpreter can import the job's engine.
"""
from __future__ import annotations

import collections
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

PKG_PARENT = Path(__file__).resolve().parents[1]      # .../python
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASKS = ("singlepoint", "optimize", "microsolvate", "ir", "md_ir")
TERMINAL = ("done", "failed", "cancelled")


def ml_python() -> str | None:
    env = os.environ.get("MSP_ML_PYTHON")
    if env:
        return env if Path(env).exists() else None
    for cand in (PROJECT_ROOT / ".venv-ml" / "bin" / "python", PROJECT_ROOT / ".venv-ml" / "Scripts" / "python.exe"):
        if cand.exists():
            return str(cand)
    return None


def worker_env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PKG_PARENT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    return env


class EngineProbe:
    """Runs ``python -m microsolvation_playground.engines`` in each candidate interpreter (cached)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._result: dict | None = None
        self._thread: threading.Thread | None = None

    def interpreters(self) -> list[str]:
        out = [sys.executable]
        ml = ml_python()
        # compare unresolved paths: venv interpreters are symlinks to the same base Python
        if ml and os.path.abspath(ml) != os.path.abspath(sys.executable):
            out.append(ml)
        return out

    def _run(self) -> dict:
        from .engines import registry

        per_py = {}
        for py in self.interpreters():
            try:
                cp = subprocess.run([py, "-m", "microsolvation_playground.engines"], capture_output=True,
                                    text=True, timeout=180, env=worker_env())
                per_py[py] = json.loads(cp.stdout.strip().splitlines()[-1]) if cp.returncode == 0 else \
                    {"error": cp.stderr.strip()[-500:]}
            except Exception as exc:  # noqa: BLE001
                per_py[py] = {"error": str(exc)}
        engines = []
        for name, info in registry().items():
            entry = {"name": name, "label": info["label"], "charges": info["charges"],
                     "license": info.get("license"), "available": False, "python": None,
                     "devices": [], "reason": None}
            reasons = []
            for py, res in per_py.items():
                e = (res.get("engines") or {}).get(name)
                if e and e["importable"]:
                    entry.update(available=True, python=py,
                                 devices=[d for d in info["devices"] if d == "cpu" or res.get("cuda")])
                    break
                reasons.append(f"{py}: " + (f"missing {', '.join(e['missing'])}" if e else res.get("error", "?")))
            if not entry["available"]:
                entry["reason"] = "; ".join(reasons)
            engines.append(entry)
        return {"engines": engines, "interpreters": self.interpreters(), "probed_at": time.time()}

    def start(self):
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._fill, daemon=True)
                self._thread.start()

    def _fill(self):
        res = self._run()
        with self._lock:
            self._result = res

    def get(self, refresh: bool = False, wait: float = 180.0) -> dict:
        if refresh:
            with self._lock:
                self._result = None
        if self._result is None:
            self.start()
            if self._thread is not None:
                self._thread.join(wait)
        return self._result or {"engines": [], "pending": True}

    def python_for(self, engine: str) -> str:
        for e in self.get()["engines"]:
            if e["name"] == engine:
                if not e["available"]:
                    raise ValueError(f"engine {engine!r} is not available: {e['reason']}")
                return e["python"]
        raise ValueError(f"unknown engine {engine!r}")


class Job:
    def __init__(self, spec: dict):
        self.id = uuid.uuid4().hex[:16]
        self.spec = spec
        self.created = time.time()
        self.state = "queued"
        self.events: list[tuple[int, str, dict]] = []
        self.cond = threading.Condition()
        self.proc: subprocess.Popen | None = None
        self.cancelled = False
        self.got_result = False
        self.got_error = False
        self.result: dict | None = None
        self.error: str | None = None
        self.stderr_tail: collections.deque = collections.deque(maxlen=60)

    def add(self, kind: str, data: dict) -> None:
        with self.cond:
            self.events.append((len(self.events), kind, data))
            self.cond.notify_all()

    def set_state(self, state: str, **extra) -> None:
        self.state = state
        self.add("state", {"state": state, **extra})

    @property
    def finished(self) -> bool:
        return self.state in TERMINAL

    def summary(self) -> dict:
        return {"id": self.id, "task": self.spec.get("task"), "state": self.state, "created": self.created,
                "n_events": len(self.events)}


class Group:
    """An engine comparison: child jobs created up front, run one after another (or in parallel)."""

    def __init__(self, spec: dict, children: list[dict]):
        self.id = uuid.uuid4().hex[:16]
        self.spec = spec
        self.task = spec.get("task", "ir")
        self.created = time.time()
        self.children = children          # [{"key", "engine", "variant", "job": Job}]
        self.cancelled = False

    @property
    def finished(self) -> bool:
        return all(c["job"].finished for c in self.children)


def job_engine(spec: dict) -> str:
    if spec.get("task") == "microsolvate":
        return "shellff"
    return (spec.get("params") or {}).get("engine", "shellff")


class JobManager:
    def __init__(self, probe: EngineProbe | None = None, max_parallel: int = 2, keep: int = 100):
        self.probe = probe or EngineProbe()
        self.jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._sem = threading.Semaphore(max_parallel)
        self._lock = threading.Lock()
        self.keep = keep
        self.groups: dict[str, Group] = {}
        self._group_order: list[str] = []

    def validate(self, spec: dict) -> None:
        if not isinstance(spec, dict):
            raise ValueError("job spec must be a JSON object")
        if spec.get("task") not in TASKS:
            raise ValueError(f"task must be one of {', '.join(TASKS)}")
        st = spec.get("structure")
        if not isinstance(st, dict) or not isinstance(st.get("text"), str) or not st["text"].strip():
            raise ValueError("structure.text (XYZ) is required")
        if len(st["text"]) > 2_000_000:
            raise ValueError("structure too large")
        if spec.get("params") is not None and not isinstance(spec["params"], dict):
            raise ValueError("params must be an object")

    def submit(self, spec: dict) -> Job:
        self.validate(spec)
        python = self.probe.python_for(job_engine(spec))
        job = Job(spec)
        with self._lock:
            self.jobs[job.id] = job
            self._order.append(job.id)
            while len(self._order) > self.keep:
                old = self.jobs.get(self._order[0])
                if old is not None and not old.finished:
                    break
                self.jobs.pop(self._order.pop(0), None)
        job.set_state("queued", task=spec["task"], engine=job_engine(spec))
        threading.Thread(target=self._run, args=(job, python), daemon=True).start()
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    # ---------- engine comparison groups ----------
    def _register(self, job: Job) -> None:
        with self._lock:
            self.jobs[job.id] = job
            self._order.append(job.id)

    def submit_group(self, spec: dict) -> Group:
        """Validate, create every child job (queued) and start the runner thread.

        An engine that is unavailable, or cannot treat an element of the structure, becomes a child that
        has already failed with the reason, so it never blocks the others.
        """
        from . import chem, compare
        from .engines import registry, unsupported_elements

        items = compare.child_specs(spec, set(registry()))
        for it in items:
            self.validate(it["spec"])
        runs = []
        for it in items:
            job = Job(it["spec"])
            self._register(job)
            it["job"] = job
            try:
                bad = unsupported_elements(it["engine"], chem.parse_xyz(it["spec"]["structure"]["text"])["z"])
                if bad:     # fail before starting a worker; the other engines continue
                    raise ValueError(f"{it['engine']}: unsupported element{'s' if len(bad) > 1 else ''} "
                                     f"{', '.join(bad)}")
                python = self.probe.python_for(it["engine"])
            except (ValueError, chem.StructureError) as exc:
                job.set_state("queued", task=it["spec"]["task"], engine=it["engine"])
                job.error = str(exc)
                job.add("error", {"message": job.error})
                job.set_state("failed")
                continue
            job.set_state("queued", task=it["spec"]["task"], engine=it["engine"])
            runs.append((job, python))
        group = Group(spec, items)
        with self._lock:
            self.groups[group.id] = group
            self._group_order.append(group.id)
            while len(self._group_order) > self.keep:
                self.groups.pop(self._group_order.pop(0), None)
        if spec.get("parallel"):
            for job, python in runs:
                threading.Thread(target=self._run, args=(job, python), daemon=True).start()
        else:
            threading.Thread(target=self._run_sequential, args=(runs,), daemon=True).start()
        return group

    def _run_sequential(self, runs) -> None:
        for job, python in runs:
            self._run(job, python)

    def get_group(self, group_id: str) -> Group | None:
        return self.groups.get(group_id)

    def cancel_group(self, group_id: str) -> bool:
        group = self.groups.get(group_id)
        if group is None:
            return False
        group.cancelled = True
        for c in group.children:
            self.cancel(c["job"].id)
        return True

    def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if job is None:
            return False
        if job.finished:
            return True
        job.cancelled = True
        proc = job.proc
        if proc is not None and proc.poll() is None:
            _kill_tree(proc)
        elif job.state == "queued":
            job.set_state("cancelled")
        return True

    def shutdown(self) -> None:
        for job in list(self.jobs.values()):
            if job.proc is not None and job.proc.poll() is None:
                _kill_tree(job.proc, grace=0.5)

    def _run(self, job: Job, python: str) -> None:
        with self._sem:
            if job.cancelled:
                if not job.finished:
                    job.set_state("cancelled")
                return
            kwargs = {}
            if os.name == "posix":
                kwargs["start_new_session"] = True
            else:
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            try:
                job.proc = subprocess.Popen(
                    [python, "-m", "microsolvation_playground.worker"], stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=worker_env(), cwd=str(PROJECT_ROOT),
                    text=True, encoding="utf-8", errors="replace", bufsize=1, **kwargs)
            except OSError as exc:
                job.add("error", {"message": f"could not start worker: {exc}"})
                job.set_state("failed")
                return
            job.set_state("running", pid=job.proc.pid, python=python)
            err_thread = threading.Thread(target=self._pump_stderr, args=(job,), daemon=True)
            err_thread.start()
            try:
                job.proc.stdin.write(json.dumps(job.spec))
                job.proc.stdin.close()
            except OSError:
                pass
            for line in job.proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                    kind, data = ev["type"], ev.get("data") or {}
                except (ValueError, KeyError, TypeError):
                    job.add("log", {"message": line[:500], "stream": "stdout"})
                    continue
                if kind == "result":
                    job.got_result = True
                    job.result = data
                elif kind == "error":
                    job.got_error = True
                    job.error = job.error or str(data.get("message", "error"))
                job.add(kind, data)
            code = job.proc.wait()
            err_thread.join(2.0)
            if job.cancelled:
                job.set_state("cancelled")
            elif job.got_result and code == 0:
                job.set_state("done")
            else:
                if not job.got_error:
                    tail = "\n".join(job.stderr_tail)
                    job.error = f"worker exited with code {code}"
                    job.add("error", {"message": job.error, "stderr": tail[-3000:]})
                job.set_state("failed", code=code)

    @staticmethod
    def _pump_stderr(job: Job) -> None:
        last = 0.0
        for line in job.proc.stderr:
            line = line.rstrip()
            if not line:
                continue
            seg = line.split("\r")[-1][:500]  # progress bars: keep the last carriage-return segment
            job.stderr_tail.append(seg)
            now = time.monotonic()
            if now - last > 0.05:  # do not flood the page with library chatter
                last = now
                job.add("log", {"message": seg, "stream": "stderr"})


def _kill_tree(proc: subprocess.Popen, grace: float = 3.0) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except (ProcessLookupError, PermissionError, OSError):
        return

    def later():
        try:
            proc.wait(grace)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except (ProcessLookupError, PermissionError, OSError):
                pass
    threading.Thread(target=later, daemon=True).start()
