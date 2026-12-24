"""Reading and writing instances as JSONL."""

from __future__ import annotations

import json
from pathlib import Path

from .schema import Instance


def save_split(splits: dict[str, list[Instance]], out: str | Path) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(x.to_dict(), ensure_ascii=False) + "\n" for x in items)


def load(path: str | Path, limit: int | None = None) -> list[Instance]:
    with open(path) as f:
        items = [Instance.from_dict(json.loads(line)) for line in f]
    return items[:limit]


def write_jsonl(path: str | Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]
