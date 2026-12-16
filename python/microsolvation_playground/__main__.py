"""``python -m microsolvation_playground [--port N] [--no-browser]``"""
from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="microsolvation_playground",
                                 description="Local web playground (binds to 127.0.0.1 only).")
    ap.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (default 8765; 0 = any free port)")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    ap.add_argument("--max-parallel", type=int, default=2, help="jobs running at the same time (default 2)")
    ap.add_argument("--ml-python", help="interpreter with torch + mena-lab / orb-models "
                                        "(default: $MSP_ML_PYTHON or <project>/.venv-ml)")
    args = ap.parse_args(argv)
    if args.ml_python:
        import os

        os.environ["MSP_ML_PYTHON"] = args.ml_python
    from .server import serve

    try:
        serve(port=args.port, open_browser=not args.no_browser, max_parallel=max(1, args.max_parallel))
    except OSError as exc:
        print(f"could not start on 127.0.0.1:{args.port}: {exc} (try --port 0)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
