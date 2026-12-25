"""Print every score compactly, so results can be read from a notebook log.

One line per evaluation run: `SCORES path score/turns/status ...`, users in test-set order.
"""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
for f in sorted(root.glob("*_t4/seed*/*/run*.jsonl")):
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    print("SCORES", f.relative_to(root).with_suffix(""),
          *(f"{(r.get('score') or 0):.3g}/{r.get('n_turns', 0)}/{(r.get('status') or '-')[0]}" for r in rows))
for f in sorted(root.glob("*_t4/seed*/stopping/*.json")):
    print("STOPPING", f.relative_to(root), json.dumps(json.loads(f.read_text())))
