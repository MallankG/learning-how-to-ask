"""Time the policy with and without fp16 autocast, and measure how far apart the two are."""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bluepen.policy import Policy, Sample

policy = Policy("Qwen/Qwen2.5-0.5B-Instruct", "cuda:0", "float32")
text = "".join(p.read_text() for p in sorted(Path(__file__).resolve().parents[1].glob("bluepen/*.py")))
ids = policy.tok(text)["input_ids"]
prompts = [ids[i * 50:i * 50 + 1500] for i in range(64)]
full = None
for policy.amp in (False, True):
    t0 = time.time()
    policy.generate(prompts, 96, 0.0)
    t1 = time.time()
    logps = []
    with torch.no_grad(), policy.autocast():
        for i in range(0, 64, 4):
            batch = [Sample(p, ids[:20]) for p in prompts[i:i + 4]]
            logps += [x.float().log_softmax(-1).cpu() for x in policy.response_logits(batch)]
    print(f"amp={policy.amp} generate {t1 - t0:.1f}s score {time.time() - t1:.1f}s", flush=True)
    if full:
        kl = [float((a.exp() * (a - b)).sum(-1).mean()) for a, b in zip(full, logps)]
        print(f"KL(fp32 || fp16) mean {sum(kl) / len(kl):.2e} max {max(kl):.2e}")
    full = logps
