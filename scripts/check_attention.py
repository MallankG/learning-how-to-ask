"""Show which attention kernel the policy can use on this GPU, and why the others are refused."""

import time
import warnings

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM

warnings.simplefilter("always")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float32).to("cuda:0")
print("ATT", model.config._attn_implementation, "torch", torch.__version__, "efficient enabled",
      torch.backends.cuda.mem_efficient_sdp_enabled())
ids = torch.randint(100, 1000, (8, 1500), device="cuda:0")
mask = torch.ones_like(ids)
mask[0, :100] = 0
for amp in (False, True):
    for kind in ("default", SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            with torch.no_grad(), torch.autocast("cuda", torch.float16, enabled=amp):
                for _ in range(2):  # the first pass warms up
                    t = time.time()
                    if kind == "default":
                        model.model(input_ids=ids, attention_mask=mask)
                    else:
                        with sdpa_kernel(kind):
                            model.model(input_ids=ids, attention_mask=mask)
                    torch.cuda.synchronize()
            print(f"ATT amp={amp} {kind}: {time.time() - t:.2f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        except RuntimeError as e:
            print(f"ATT amp={amp} {kind}: {str(e)[:150]}")
