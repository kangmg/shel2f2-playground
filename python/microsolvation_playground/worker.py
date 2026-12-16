"""Job worker: ``python -m microsolvation_playground.worker`` reads one job JSON on stdin and writes
JSON-line events on stdout: {"type": "log"|"progress"|"frame"|"result"|"error", "data": {...}}.

Anything libraries print to stdout is redirected to stderr so it cannot corrupt the event stream.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback

import numpy as np


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def main() -> int:
    # private copy of the real stdout for events; fd 1 then points at stderr
    out = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    lock = threading.Lock()

    def emit(kind: str, data: dict) -> None:
        line = json.dumps({"type": kind, "t": time.time(), "data": data}, default=_jsonable,
                          allow_nan=False)
        with lock:
            out.write(line + "\n")
            out.flush()

    try:
        spec = json.loads(sys.stdin.read())
        from . import tasks

        task = spec.get("task")
        if task not in tasks.TASKS:
            raise tasks.TaskError(f"unknown task {task!r}; expected one of {', '.join(tasks.TASKS)}")
        emit("log", {"message": f"worker pid {os.getpid()} python {sys.version.split()[0]} task {task}"})
        t0 = time.time()
        result = tasks.TASKS[task](spec, emit)
        result["elapsed_s"] = round(time.time() - t0, 3)
        result["task"] = task
        emit("result", result)
        return 0
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        sys.stderr.write(tb)
        try:
            emit("error", {"message": f"{type(exc).__name__}: {exc}", "traceback": tb[-4000:]})
        except Exception:  # noqa: BLE001
            pass
        return 1
    finally:
        out.flush()


if __name__ == "__main__":
    sys.exit(main())
