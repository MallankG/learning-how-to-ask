"""Summarise an evaluation directory.

    python scripts/analyze.py results/exercise [--llm-url http://localhost:8000/v1 --llm-model NAME]

Reads <eval_dir>/<method>/run*.jsonl and writes summary.json, summary.md, analysis.json and
summary.png next to them. Without an LLM, bundling uses a crude rule and question types are skipped.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bluepen import analysis, stats
from bluepen.data import read_jsonl, write_jsonl
from bluepen.llm import OpenAIChat

LABELS = {
    "prompted": "Prompted", "prompted_profile": "Prompted w/ profile", "self_refine": "Prompted self-refine",
    "sft": "SFT", "dpo": "DPO", "grpo": "GRPO", "sdpo_offpolicy": "Off-policy SDPO",
    "priv_only": "Privileged info only", "critique_only": "Critiques only",
    "conv_critique": "Conversation-level critique", "bluepen": "BluePen", "oracle": "Oracle (hidden info)"}
ABLATIONS = ("priv_only", "critique_only", "conv_critique")
BASELINES = ("prompted", "prompted_profile", "self_refine", "sft", "dpo", "grpo", "sdpo_offpolicy")
COLORS = {"bluepen": "#2a78d6", "other": "#8a8a85"}


def load(eval_dir: Path) -> dict[str, list[list[dict]]]:
    out = {}
    for name in LABELS:
        files = sorted((eval_dir / name).glob("run*.jsonl"), key=lambda p: int(re.search(r"\d+", p.stem).group()))
        if files:
            out[name] = [read_jsonl(f) for f in files]
    return out


def score_of(row: dict) -> float:
    if row["status"] == "failed" or row["score"] is None:
        return float("nan")
    return row["metrics"]["hit1"] if row["task"] == "bookrec" else row["score"]


def matrix(runs: list[list[dict]], users: list[str], value) -> np.ndarray:
    maps = [{r["uid"]: value(r) for r in run} for run in runs]
    return np.array([[m.get(u, np.nan) for m in maps] for u in users], float)


def summarise(data: dict) -> dict:
    users = sorted({r["uid"] for runs in data.values() for run in runs for r in run})
    scores = {m: matrix(runs, users, score_of) for m, runs in data.items()}
    methods = {}
    for m, runs in data.items():
        mean, std = stats.run_mean_std(scores[m])
        methods[m] = {"score": mean, "score_std": std, "n_runs": len(runs),
                      "n_conversations": int(sum(map(len, runs))),
                      "n_failed": int(sum(np.isnan(score_of(r)) for run in runs for r in run))}
        if m != "oracle":
            turns = matrix(runs, users, lambda r: np.nan if np.isnan(score_of(r)) else r["n_turns"])
            methods[m]["turns"], methods[m]["turns_std"] = stats.run_mean_std(turns)
    first = next(iter(data.values()))[0][0]
    return {"task": first["task"], "metric": "HIT@1" if first["task"] == "bookrec" else "gold probability",
            "n_users": len(users), "methods": methods,
            "test": stats.compare_to_strongest(scores, "bluepen", list(BASELINES))}


def markdown(s: dict) -> str:
    ranked = sorted((m for m in s["methods"] if m != "oracle"), key=lambda m: -s["methods"][m]["score"])
    test = s["test"]
    lines = [f"### {s['task']} ({s['metric']} x 100, {s['n_users']} users)", "",
             "| Method | Score ↑ | Turns ↓ |", "|---|---|---|"]
    for m, v in s["methods"].items():
        cell = f"{100 * v['score']:.2f}{'*' if m == 'bluepen' and test and test['significant'] else ''}"
        cell += f" ± {100 * v['score_std']:.2f}"
        cell = f"**{cell}**" if m == (ranked or [None])[0] else cell
        turns = f"{v['turns']:.2f} ± {v['turns_std']:.2f}" if "turns" in v else "n/a"
        lines.append(f"| {LABELS[m]} | {cell} | {turns} |")
    lines += ["", "Mean ± sample std of the per-run averages. Bold: best excluding the oracle."]
    if test:
        p = "undefined" if test["p"] is None else f"{test['p']:.4g}"
        lines.append(f"\\* p < 0.05. One-sided paired t-test, BluePen vs {LABELS[test['baseline']]} "
                     f"(strongest baseline): difference {100 * test['diff']:.2f}, p = {p}, n = {test['n']}.")
    failed = sum(v["n_failed"] for v in s["methods"].values())
    if failed:
        lines.append(f"{failed} conversation(s) had technical failures and are left out.")
    return "\n".join(lines) + "\n"


def analyse(data: dict, annotator: str, n_perm: int) -> dict:
    data = {m: runs for m, runs in data.items() if m != "oracle"}
    out = {"bundling_source": annotator, "methods": {}, "tests": {}}
    for m, runs in data.items():
        multi = len(runs) > 1
        out["methods"][m] = {
            "lexical_diversity_bits": analysis.lexical_diversity(runs)["mean"] if multi else None,
            "tokens_per_question": analysis.question_length(runs),
            "bundled_turns": analysis.bundling_rate(runs),
            "question_types": analysis.question_type_distributions(runs)}
    if "bluepen" not in data:
        return out
    # Exploratory tests against GRPO and Prompted. Holm covers the comparisons in this directory;
    # the paper corrects over six (three tasks x two baselines).
    for metric in ("lexical_diversity", "length", "bundling"):
        tests = {}
        for other in ("grpo", "prompted"):
            if other not in data:
                continue
            a, b = data["bluepen"], data[other]
            if metric == "lexical_diversity":
                if len(a) != len(b) or len(a) < 2:
                    continue
                tests[other] = stats.lexical_swap_test(analysis.lexical_kernel(a, b)[0], n_perm)
            else:
                users = sorted({r["uid"] for r in a[0]} & {r["uid"] for r in b[0]})
                x, y = (analysis.conversation_scores(d, metric, users) for d in (a, b))
                tests[other] = stats.swap_test(x, y, "less", n_perm)
        done = [t for t in tests.values() if t["p"] is not None]
        for t, p in zip(done, stats.holm([t["p"] for t in done])):
            t["p_holm"] = float(p)
        out["tests"][metric] = tests
    return out


def figure(s: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(s["methods"])[::-1]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 0.42 * len(names) + 1.5), layout="constrained")
    for ax, key, scale, title in ((axes[0], "score", 100, f"{s['metric']} (x100), higher is better"),
                                  (axes[1], "turns", 1, "Turns per conversation")):
        for y, m in enumerate(names):
            v = s["methods"][m]
            if key not in v:
                ax.annotate("n/a", (0, y), xytext=(4, 0), textcoords="offset points", va="center", color="#6b6b66")
                continue
            color = COLORS["bluepen" if m == "bluepen" else "other"]
            x, err = scale * v[key], scale * v[f"{key}_std"]
            ax.errorbar(x, y, xerr=err, fmt="o", ms=8, color=color, elinewidth=2)
            ax.annotate(f"{x:.1f}", (x + err, y), xytext=(8, 0), textcoords="offset points", va="center",
                        color="#33332f", fontsize=9)
        ax.set_xlim(left=0)
        ax.margins(x=0.15)
        ax.set_title(title, loc="left", fontsize=10, color="#33332f")
        ax.grid(axis="x", color="#e6e6e1", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#55554f")
    axes[0].set_yticks(range(len(names)), [LABELS[m] for m in names])
    axes[0].set_ylim(-0.6, len(names) - 0.4)
    fig.supxlabel("Dots: mean over evaluation runs. Bars: ±1 std over runs.", fontsize=8, color="#6b6b66")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("eval_dir", type=Path)
    p.add_argument("--llm-url")
    p.add_argument("--llm-model", default="Qwen/Qwen3.8-27B")
    p.add_argument("--permutations", type=int, default=stats.N_PERMUTATIONS)
    a = p.parse_args()
    data = load(a.eval_dir)
    if not data:
        sys.exit(f"no <method>/run*.jsonl files under {a.eval_dir}")

    summary = summarise(data)
    (a.eval_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (a.eval_dir / "summary.md").write_text(markdown(summary))
    figure(summary, a.eval_dir / "summary.png")

    rows = [r for m, runs in data.items() if m != "oracle" for run in runs for r in run]
    if a.llm_url:
        analysis.annotate_rows(OpenAIChat(a.llm_url, a.llm_model), rows)
        write_jsonl(a.eval_dir / "annotations.jsonl",
                    ({k: r[k] for k in ("method", "run", "uid", "annotation")} for r in rows))
    else:
        analysis.add_rule_based_counts(rows)
    result = analyse(data, a.llm_model if a.llm_url else "rule-based approximation (not the paper's annotator)",
                     a.permutations)
    (a.eval_dir / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    print(markdown(summary))


if __name__ == "__main__":
    main()
