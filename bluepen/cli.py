"""Command line entry point: ``python -m bluepen <command> [--config file] [key=value ...]``."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import httpx

from .config import load_config
from .data import save_split
from .tasks import TASKS

OFFLINE = ("sft", "dpo", "sdpo_offpolicy")


def build_data(cfg, n_train: int, n_test: int) -> None:
    from .backends import make_backend

    if cfg.task == "exercise":
        if cfg.backend == "scripted":
            from .scripted import write_backstory as source
        else:
            source = make_backend(cfg)[1]
        splits = TASKS["exercise"].build(source, n_train, n_test, cfg.seed)
    elif cfg.task == "mediq":
        mediq = TASKS["mediq"]
        rows = []
        for name in mediq.HF_FILES:
            r = httpx.get(mediq.HF_URL.format(name), follow_redirects=True, timeout=120).raise_for_status()
            rows += [json.loads(line) for line in r.text.split("\n") if line.strip()]
        splits = mediq.build(rows, n_train, n_test, cfg.seed)
    else:
        raise SystemExit("BookRec streams 35 GB, so it has its own script: python scripts/build_bookrec.py")
    save_split(splits, cfg.data_dir)
    print({k: len(v) for k, v in splits.items()}, "->", cfg.data_dir)


def main() -> None:
    p = argparse.ArgumentParser(prog="bluepen")
    p.add_argument("command", choices=("data", "train", "eval", "stopping"))
    p.add_argument("--config")
    p.add_argument("--method", help="method name for eval output (default: the config's method)")
    p.add_argument("--checkpoint", help="trained weights; omit for prompted methods")
    p.add_argument("--eval-dir", help="where eval transcripts go (default: results/<task>)")
    p.add_argument("--n-train", type=int, default=800)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("overrides", nargs="*")
    a = p.parse_intermixed_args()  # allows key=value after the flags
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_config(a.config, a.overrides)
    method = a.method or cfg.method
    eval_dir = a.eval_dir or str(Path("results") / cfg.task)
    if a.command == "data":
        build_data(cfg, a.n_train, a.n_test)
    elif a.command == "train":
        if cfg.method in OFFLINE:
            from .offline import train_offline as run
        else:
            from .train import train as run
        print("saved", run(cfg))
    elif a.command == "eval":
        from .evaluate import evaluate

        evaluate(cfg, method, a.checkpoint, eval_dir)
    else:
        from .evaluate import stopping_study

        print(json.dumps(stopping_study(cfg, method, a.checkpoint, eval_dir), indent=2))


if __name__ == "__main__":
    main()
