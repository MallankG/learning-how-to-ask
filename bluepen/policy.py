"""The trainable model: batched generation plus token-level scoring."""

from __future__ import annotations

import contextlib
import ctypes
import sys
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.integrations import sdpa_attention

from . import STOP


def avoid_slow_attention(device: str) -> None:
    """Without padding, transformers asks torch for grouped-query attention, which only flash attention and
    the slow quadratic-memory kernel support. A T4 has no flash attention, so repeat the keys instead."""
    if str(device).startswith("cuda") and torch.cuda.get_device_capability(device) < (8, 0):
        sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False


@dataclass
class Sample:
    """One model turn: a prompt and the exact tokens the model generated after it."""

    prompt: list[int]
    response: list[int]


def pack(samples: list) -> list[list]:
    """Merge turns whose prompt extends the previous turn, so shared history is computed once.

    This applies when the chat template only appends (ExercisePred). Tasks that re-render the
    history inside one user message simply get packs of one.
    """
    packs: list[list] = []
    for s in samples:
        if packs:
            last = packs[-1][-1]
            seen = last.prompt + last.response
            if len(s.prompt) > len(seen) and s.prompt[: len(seen)] == seen:
                packs[-1].append(s)
                continue
        packs.append([s])
    return packs


def pack_length(p: list) -> int:
    return len(p[-1].prompt) + len(p[-1].response)


def flatten(items: list) -> list:
    return [s for x in items for s in (x if isinstance(x, list) else [x])]


class Policy:
    def __init__(self, name: str, device: str = "cpu", dtype: str = "bfloat16", gen_batch: int = 64,
                 lora: dict | None = None, checkpoint: str | None = None, trainable: bool = False,
                 gradient_checkpointing: bool = False, amp: bool = False):
        avoid_slow_attention(device)
        self.tok = AutoTokenizer.from_pretrained(name)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        path = checkpoint if checkpoint and not lora else name
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype)).to(device)
        if lora:
            from peft import LoraConfig, PeftModel, get_peft_model

            if checkpoint:
                self.model = PeftModel.from_pretrained(self.model, checkpoint, is_trainable=trainable)
            else:
                self.model = get_peft_model(self.model, LoraConfig(task_type="CAUSAL_LM", **lora))
            for p in self.model.parameters():
                if p.requires_grad:
                    p.data = p.data.float()
        self.lora, self.device, self.gen_batch = bool(lora), device, gen_batch
        self.eot = self.tok.convert_tokens_to_ids("<|im_end|>")
        if not isinstance(self.eot, int) or self.eot == self.tok.unk_token_id:
            self.eot = self.tok.eos_token_id
        self.model.eval()  # Qwen has no dropout; eval mode keeps teacher and student comparable
        self.checkpointing, self.amp = gradient_checkpointing, amp
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable({"use_reentrant": False})
            self.model.enable_input_require_grads()

    # ------------------------------------------------------------------ text helpers
    def encode(self, messages: list[dict]) -> list[int]:
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True).strip()

    def content_length(self, ids: list[int]) -> int:
        """Number of tokens before the end-of-turn marker."""
        return len(ids) - 1 if ids and ids[-1] == self.eot else len(ids)

    def autocast(self):
        """fp16 for passes without gradients, when `amp` is set. Training passes keep the model's own dtype."""
        return torch.autocast("cuda", torch.float16) if self.amp else contextlib.nullcontext()

    # ------------------------------------------------------------------ generation
    @torch.no_grad()
    def generate(self, prompts: list[list[int]], max_new_tokens: int, temperature: float) -> list[list[int]]:
        """Returns generated ids including the end-of-turn token when it was produced."""
        out: list[list[int] | None] = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for s in range(0, len(order), self.gen_batch):
            idx = order[s:s + self.gen_batch]
            width = max(len(prompts[i]) for i in idx)
            ids = torch.full((len(idx), width), self.tok.pad_token_id)
            mask = torch.zeros_like(ids)
            for row, i in enumerate(idx):
                ids[row, width - len(prompts[i]):] = torch.tensor(prompts[i])
                mask[row, width - len(prompts[i]):] = 1
            sampling = {"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0} \
                if temperature > 0 else {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
            with self.autocast():
                gen = self.model.generate(
                    input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                    max_new_tokens=max_new_tokens, eos_token_id=self.eot, pad_token_id=self.tok.pad_token_id,
                    repetition_penalty=1.0, **sampling)[:, width:].tolist()
            for row, i in enumerate(idx):
                seq = gen[row]
                out[i] = seq[: seq.index(self.eot) + 1] if self.eot in seq else seq
            release_memory()
        return out

    # ------------------------------------------------------------------ scoring
    def response_logits(self, items: list, model=None) -> list[torch.Tensor]:
        """Float logits at each response position, one (len(response), vocab) tensor per sample.

        ``items`` holds samples or packs of samples (see ``pack``); results follow sample order.
        """
        packs = [x if isinstance(x, list) else [x] for x in items]
        model = model or self.model
        if model is self.model and self.checkpointing:  # transformers checkpoints only in training mode
            model.train(torch.is_grad_enabled())
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        device = next(base.parameters()).device
        width = max(pack_length(p) for p in packs)
        ids = torch.full((len(packs), width), self.tok.pad_token_id)
        mask = torch.zeros_like(ids)
        for r, p in enumerate(packs):
            seq = p[-1].prompt + p[-1].response
            ids[r, : len(seq)] = torch.tensor(seq)
            mask[r, : len(seq)] = 1
        hidden = base.model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)[0]
        rows = [hidden[r, len(s.prompt) - 1: len(s.prompt) + len(s.response) - 1]
                for r, p in enumerate(packs) for s in p]
        logits = base.lm_head(torch.cat(rows)).float()  # only response positions reach the vocabulary
        return list(logits.split([len(s.response) for p in packs for s in p]))

    def response_logps(self, items: list, model=None) -> list[torch.Tensor]:
        """Log-probabilities of the response tokens, one tensor per sample."""
        out = []
        for s, lg in zip(flatten(items), self.response_logits(items, model)):
            t = torch.tensor(s.response, device=lg.device)
            out.append(F.log_softmax(lg, -1).gather(1, t[:, None])[:, 0])
        return out

    def save(self, path: str) -> None:
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)


def release_memory() -> None:
    """Give freed heap pages back to the OS. glibc otherwise holds several GB in CPU training."""
    if sys.platform == "linux" and not torch.cuda.is_available():
        with contextlib.suppress(OSError, AttributeError):
            ctypes.CDLL("libc.so.6").malloc_trim(0)


def classify_turn(text: str) -> str:
    """'stop' for the bare stop sequence, 'violation' when it is mixed with text, else 'question'."""
    if text == STOP:
        return "stop"
    return "violation" if STOP in text or not text else "question"


def microbatches(samples: list, size: int, max_tokens: int, length=lambda s: len(s.prompt) + len(s.response)):
    """Groups of similar length, bounded by count and by padded token total."""
    batch, longest = [], 0
    for s in sorted(samples, key=length):
        n = max(longest, length(s))
        if batch and (len(batch) >= size or n * (len(batch) + 1) > max_tokens):
            yield batch
            batch, n = [], length(s)
        batch.append(s)
        longest = n
    if batch:
        yield batch
