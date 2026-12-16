import json
import sys

from . import probe

print(json.dumps(probe(check_cuda="--no-cuda" not in sys.argv)))
