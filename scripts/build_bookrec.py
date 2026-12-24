"""Build BookRec from the public Amazon Reviews 2023 Books files.

    python scripts/build_bookrec.py --out data/bookrec

Streams both files from Hugging Face, so nothing large is kept on disk. The paper starts from an
"existing user-disjoint partition" that it does not name; here users are split by a hash of their id.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bluepen.data import save_split
from bluepen.tasks import bookrec

BASE = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/"


def h(text: str) -> float:
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16) / 16**12


def lines(source: str, max_bytes: int | None):
    """Yield raw lines from a local path or URL."""
    cmd = ["cat", source] if Path(source).exists() else ["curl", "-sSfL", "--retry", "5", source]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=1 << 20)
    seen = 0
    for line in proc.stdout:
        seen += len(line)
        if max_bytes and seen > max_bytes:
            proc.kill()
            return
        yield line
    if proc.wait() != 0:
        raise RuntimeError(f"reading {source} failed")


def user_blocks(source, max_bytes):
    """The review file is grouped by user."""
    uid, block = None, []
    for line in lines(source, max_bytes):
        m = re.search(rb'"user_id": "([^"]+)"', line)
        if not m:
            continue
        if m.group(1) != uid:
            if uid is not None:
                yield uid.decode(), block
            uid, block = m.group(1), []
        block.append(line)
    if uid is not None and not max_bytes:
        yield uid.decode(), block


def slim(d: dict) -> dict:
    author = d.get("author")
    author = author.get("name") if isinstance(author, dict) else author
    text = " ".join(d.get("description") or []) or " ".join(d.get("features") or [])
    details = d.get("details") or {}
    date = f"{details.get('Publisher', '')} {details.get('Publication date', '')} {d.get('subtitle') or ''}"
    year = re.findall(r"\b(1[89]\d\d|20[0-2]\d)\b", date)
    return {"asin": d["parent_asin"], "title": (d.get("title") or "").strip(), "author": author or "",
            "categories": [c for c in d.get("categories") or [] if c != "Books"],
            "synopsis": re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()[:600],
            "n_ratings": d.get("rating_number") or 0, "year": int(year[0]) if year else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/bookrec")
    p.add_argument("--reviews", default=BASE + "review_categories/Books.jsonl")
    p.add_argument("--meta", default=BASE + "meta_categories/meta_Books.jsonl")
    p.add_argument("--max-review-bytes", type=int, help="read only the start of the review file")
    p.add_argument("--n-train", type=int, default=800)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--oversample", type=float, default=4.0)
    p.add_argument("--pool-rate", type=float, default=0.12, help="share of the catalogue kept for distractors")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    want = {"train": int(a.n_train * a.oversample), "test": int(a.n_test * a.oversample)}
    eligible = {"train": [], "test": []}  # reservoir of (priority, uid, lines)
    n_users = 0
    for uid, block in user_blocks(a.reviews, a.max_review_bytes):
        n_users += 1
        if not 25 <= len(block) <= 1000:
            continue
        split = "test" if h(f"split-{uid}") < 0.2 else "train"
        eligible[split].append((h(f"{a.seed}-order-{uid}"), uid, block))
        if len(eligible[split]) > 3 * want[split]:
            eligible[split] = sorted(eligible[split])[: want[split]]
    users = {}
    for split, rows in eligible.items():
        users[split] = []
        for _, uid, block in sorted(rows)[: want[split]]:
            parsed = [json.loads(x) for x in block]
            users[split].append((uid, [
                {"asin": r["parent_asin"], "rating": r["rating"], "title": r["title"], "text": r["text"],
                 "timestamp": r["timestamp"], "year": 1970 + int(r["timestamp"] / 1000 / 31557600)} for r in parsed]))
    print(f"scanned {n_users} users, kept", {k: len(v) for k, v in users.items()}, flush=True)

    needed = {r["asin"] for rows in users.values() for _, rs in rows for r in rs}
    meta, pool = {}, []
    for line in lines(a.meta, None):
        m = re.search(rb'"parent_asin": "([^"]+)"', line)
        asin = m.group(1).decode() if m else ""
        in_pool = h("pool-" + asin) < a.pool_rate
        if asin in needed or in_pool:
            b = slim(json.loads(line))
            if asin in needed:
                meta[asin] = b
            if in_pool and bookrec.complete(b):
                pool.append(b)
    print(f"metadata for {len(meta)}/{len(needed)} read books, {len(pool)} possible distractors", flush=True)

    index = bookrec.DistractorIndex(pool)
    out = {}
    for split, n in (("train", a.n_train), ("test", a.n_test)):
        out[split] = []
        for uid, reviews in users[split]:
            inst = bookrec.make_instance(uid, reviews, meta, index, a.seed)
            if inst:
                out[split].append(inst)
            if len(out[split]) == n:
                break
        print(split, len(out[split]), "of", n, flush=True)
    save_split(out, a.out)


if __name__ == "__main__":
    main()
