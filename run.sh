#!/usr/bin/env bash
# Start the microsolvation playground on 127.0.0.1 (default port 8765) and open the browser.
# Extra arguments go to the server, e.g. ./run.sh --port 9000 --no-browser
cd "$(dirname "$0")"
exec env -u CONDA_PREFIX PYTHONPATH=python .venv/bin/python -m microsolvation_playground "$@"
