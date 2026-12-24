"""AdamW with full-precision master weights in host memory.

At a learning rate of 5e-7 most updates are smaller than bfloat16 can represent, so stepping bf16
weights directly would silently drop them. The optimiser therefore keeps fp32 weights and moments on
the CPU and copies the rounded result back. This also lets a 7B model train on one 96 GB GPU.
"""

from __future__ import annotations

import math

import torch


class MasterAdamW:
    def __init__(self, params, lr: float, weight_decay: float = 0.0, betas=(0.9, 0.999), grad_clip: float = 1.0):
        self.params = [p for p in params if p.requires_grad]
        # Copying is only needed for low-precision or off-host parameters.
        self.master = [p if p.dtype == torch.float32 and p.device.type == "cpu"
                       else p.detach().float().cpu().requires_grad_() for p in self.params]
        self.opt = torch.optim.AdamW(self.master, lr=lr, weight_decay=weight_decay, betas=betas,
                                     foreach=False)  # foreach needs a second copy of everything
        self.grad_clip = grad_clip

    def step(self) -> float:
        for p, m in zip(self.params, self.master):
            if m is not p:
                m.grad = None if p.grad is None else p.grad.detach().float().cpu()
        norm = float(torch.nn.utils.clip_grad_norm_(self.master, self.grad_clip or float("inf")))
        if math.isfinite(norm):
            self.opt.step()
            with torch.no_grad():
                for p, m in zip(self.params, self.master):
                    if m is not p:
                        p.copy_(m)
        self.zero_grad()
        return norm

    def state_dict(self) -> dict:
        return {"master": [m.detach() for m in self.master], "opt": self.opt.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        with torch.no_grad():
            for p, m, saved in zip(self.params, self.master, state["master"], strict=True):
                m.copy_(saved)
                if m is not p:
                    p.copy_(m)
        self.opt.load_state_dict(state["opt"])

    def zero_grad(self) -> None:
        for p in [*self.params, *self.master]:
            p.grad = None
