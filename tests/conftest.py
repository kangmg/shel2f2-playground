import sys
from pathlib import Path

PY = Path(__file__).resolve().parent.parent / "python"
if str(PY) not in sys.path:
    sys.path.insert(0, str(PY))
