"""Run the T4 experiments inside a Kaggle time limit, and carry on in the next session.

    python scripts/run_kaggle.py --hours 8 [--stages exercise,mediq] [--list] [key=value ...]

Finished parts are skipped. When time runs out the current part is killed; training continues from
its last saved state. Copy `runs/` and `results/` from the previous session's output to resume.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ["--config", "configs/kaggle_t4.yaml"]
SEEDS = (1234, 1, 2)
PROMPTED = ("oracle", "prompted", "prompted_profile", "self_refine")
OFFLINE = ("sft", "dpo", "sdpo_offpolicy")
ABLATIONS = ("priv_only", "critique_only", "conv_critique")
# BookRec ranks ten sets per user after one long text. With 64 users at once those texts pushed each other out of the
# server's prefix cache, and requests ran into the client's time limit.
TASK_OVERRIDES = {"bookrec": ["workers=12"]}


def plan(tasks: list[str]) -> list[tuple[str, str, int]]:
    """(task, method, seed): the main comparison, repeats and extras on the first task, then the other tasks."""
    first = tasks[0]
    main, others = ([(t, m, SEEDS[0]) for t in ts for m in (*PROMPTED[:2], "grpo", "bluepen")]
                    for ts in ([first], tasks[1:]))
    repeats = [(first, m, s) for s in SEEDS[1:] for m in ("grpo", "bluepen")]
    extras = [(first, m, SEEDS[0]) for m in (*PROMPTED[2:], *OFFLINE, *ABLATIONS)]
    return main + repeats + extras + others


class OutOfTime(Exception):
    pass


def run(cmd: list[str], deadline: float) -> None:
    left = deadline - time.time()
    if left < 60:
        raise OutOfTime
    print("+", " ".join(cmd), flush=True)
    try:
        subprocess.run([sys.executable, "-m", "bluepen", *cmd], cwd=ROOT, check=True, timeout=left)
    except subprocess.TimeoutExpired as e:
        raise OutOfTime from e


def make_data(task: str, extra: list[str], deadline: float) -> None:
    if (ROOT / "data" / task / "train.jsonl").exists():
        return
    if task == "bookrec":
        raise FileNotFoundError("build data/bookrec with scripts/build_bookrec.py")
    # Enough users for every step here, and quicker to generate than the paper's sets.
    run(["data", *CONFIG, f"task={task}", f"data_dir=data/{task}", "--n-train", "200", "--n-test", "60", *extra],
        deadline)


def scored(path: Path) -> bool:
    """An evaluation file exists and at most half of its users failed; otherwise it is worth running again."""
    if not path.exists():
        return False
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    return 2 * sum(r["score"] is None for r in rows) <= len(rows)


def do(task: str, method: str, seed: int, runs: int, extra: list[str], deadline: float) -> None:
    out, ckpt = f"results/{task}_t4/seed{seed}", []
    overrides = [f"task={task}", f"data_dir=data/{task}", f"seed={seed}", *TASK_OVERRIDES.get(task, []), *extra]
    evaluated = scored(ROOT / out / method / f"run{runs - 1}.jsonl")
    study = method in ("prompted", "grpo", "bluepen")
    if evaluated and (not study or (ROOT / out / "stopping" / f"{method}.json").exists()):
        return
    train_dir = f"runs/{task}_{method}_{seed}"
    if method not in PROMPTED:
        ckpt = ["--checkpoint", f"{train_dir}/final"]
        if not (ROOT / train_dir / "done").exists():
            run(["train", *CONFIG, *overrides, f"method={method}", f"out_dir={train_dir}"], deadline)
            (ROOT / train_dir / "done").touch()
    if not evaluated:
        run(["eval", *CONFIG, *overrides, "--method", method, *ckpt, "--eval-dir", out], deadline)
    if study:
        run(["stopping", *CONFIG, *overrides, "--method", method, *ckpt, "--eval-dir", out], deadline)
    shutil.rmtree(ROOT / train_dir / "final", ignore_errors=True)  # Kaggle keeps only 20 GB


def serve(model: str, port: int = 8000) -> subprocess.Popen:
    """Start the frozen LLM on the second GPU and wait until it answers. VLLM can name the executable."""
    log = open(ROOT / "llm.log", "w")
    server = subprocess.Popen(
        [os.environ.get("VLLM", "vllm"), "serve", model, "--port", str(port), "--dtype", "half", "--max-model-len", "8192",
         "--gpu-memory-utilization", "0.92", "--enable-prefix-caching"],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"}, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(180):
        if server.poll() is not None:
            break
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5)
            return server
        except OSError:
            time.sleep(5)
    server.kill()
    raise SystemExit("the LLM server did not start:\n" + (ROOT / "llm.log").read_text()[-3000:])


def main() -> None:
    sys.path.insert(0, str(ROOT))
    from bluepen.config import load_config

    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=float, default=8.0)
    p.add_argument("--stages", type=lambda x: x.split(","), default=["exercise", "mediq", "bookrec"])
    p.add_argument("--list", action="store_true", help="print the plan and exit")
    p.add_argument("--no-serve", action="store_true", help="an LLM server is already running")
    p.add_argument("overrides", nargs="*")
    a = p.parse_intermixed_args()
    deadline = time.time() + a.hours * 3600
    jobs = plan(a.stages)
    if a.list:
        print("\n".join(f"{t:9} {m:16} seed {s}" for t, m, s in jobs))
        return
    cfg = load_config(ROOT / CONFIG[1], a.overrides)
    server = None if a.no_serve else serve(cfg.llm_model)
    try:
        failed = []
        for job in jobs:
            t = time.time()
            try:
                make_data(job[0], a.overrides, deadline)
                do(*job, cfg.eval_runs, a.overrides, deadline)
                print("finished", *job, f"({(time.time() - t) / 60:.1f} min)", flush=True)
            except (subprocess.CalledProcessError, FileNotFoundError) as e:  # keep the GPU busy with the rest
                failed.append(job)
                print("FAILED", *job, e, flush=True)
        print("ALL DONE" if not failed else f"DONE, but these failed: {failed}")
    except OutOfTime:
        print("OUT OF TIME: run again with this session's output to continue")
    finally:
        if server:
            server.terminate()


if __name__ == "__main__":
    main()
