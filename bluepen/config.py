"""One flat, typed config. YAML files and ``key=value`` overrides both end up here."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    task: str = "exercise"
    data_dir: str = "data/exercise"
    out_dir: str = "runs/debug"
    # bluepen | grpo | priv_only | critique_only | conv_critique | sft | dpo | sdpo_offpolicy
    method: str = "bluepen"

    model: str = "Qwen/Qwen2.5-7B-Instruct"
    device: str = "cuda:0"
    ref_device: str = "cuda:0"
    dtype: str = "bfloat16"
    lora: dict | None = None
    amp: bool = False  # fp16 autocast for generation and teacher passes, for GPUs without bf16
    gradient_checkpointing: bool = True
    gen_batch: int = 64
    micro_batch: int = 8
    micro_tokens: int = 16384

    # Frozen simulator and evaluator: "openai" (any OpenAI-style server) or "scripted" (rules, exercise only)
    backend: str = "openai"
    llm_url: str = "http://localhost:8000/v1"
    llm_model: str = "Qwen/Qwen3.8-27B"
    llm_key_env: str = "LLM_API_KEY"
    workers: int = 64
    sim_temperature: float = 0.7
    two_step_user: bool = False  # simpler simulator prompts for small models, with the same limits
    cooperative: bool = False

    seed: int = 1234
    steps: int = 100
    users_per_step: int = 8
    group_size: int = 8
    max_turns: int = 20
    cap_penalty: float = 0.20  # reward lost by running into max_turns
    max_new_tokens: int = 128
    token_budget: int = 4096
    temperature: float = 0.7
    lr: float = 5e-7
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    kl_coef: float = 1e-3
    entropy_coef: float = 1e-4
    lam: float = 0.1
    top_k: int = 64
    critique_tokens: int = 160
    eval_every: int = 5
    save_every: int = 25
    state_every: int = 0  # save a resumable training state every N steps (about 12 bytes per parameter)
    # Section 6 study: self-distillation without GRPO, with or without the stop tokens.
    grpo: bool = True
    distill_stop: bool = False

    # Offline baselines. The paper gives no optimiser settings for these, so they are our defaults.
    offline_samples: int = 8
    offline_epochs: int = 1
    offline_batch: int = 8
    offline_lr: float = 1e-5
    dpo_beta: float = 0.1

    eval_runs: int = 5
    eval_users: int | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    values = yaml.safe_load(Path(path).read_text()) or {} if path else {}
    for item in overrides or []:
        key, _, value = item.partition("=")
        values[key] = yaml.safe_load(value)
    known = {f.name: f for f in fields(Config)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    for k, v in values.items():
        if isinstance(v, str) and isinstance(getattr(Config, k, None), float):
            values[k] = float(v)  # YAML reads 5e-7 as a string
    return Config(**values)
