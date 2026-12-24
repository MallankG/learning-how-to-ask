# Learning How to Ask

A reimplementation of BluePen, from [Learning How to Ask: Closing the User Information Gap Through Multi-Turn Interactions](https://arxiv.org/abs/2612.17625) (Joshi et al., 2026). The authors had not released training code when this was written (24 December 2026), so everything here is built from the paper's text and appendices.

## Why

When a user is new, an assistant knows nothing about them and has to ask. Training on the final result alone ("was the recommendation good?") does not say which question helped, or when to stop asking.

BluePen adds a second signal. After each practice conversation, the model reads private information about the user and writes a short critique of each of its own questions. It then learns from how its word choices would change if it had seen that critique. At test time there is no private information and no critique.

## How it works

One training step (`bluepen/train.py`):

1. **Talk.** Sample 8 users and 8 conversations each. A frozen model plays the user (`simulator.py`), with fixed limits on how wordy, open and attentive that user is.
2. **Score.** A frozen evaluator attempts the real task from the transcript alone (`tasks/`). Long conversations lose reward.
3. **Critique.** The model being trained critiques each question, with the private information in view (`critique.py`).
4. **Learn.** Loss = GRPO loss + 0.1 x critique loss (`losses.py`). GRPO rewards conversations that beat others with the same user. The critique loss pulls the model's next-word probabilities towards the ones it gives after reading the critique.

| Task | Hidden information | Score |
|---|---|---|
| `exercise` | A made-up person's backstory | Probability given to the right one of 8 strategies |
| `mediq` | A patient case | Probability given to the right answer |
| `bookrec` | A real reader's past Amazon reviews | HIT@1 over ten sets of ten books (training uses MRR) |

Methods: `bluepen`, `grpo`, `sft`, `dpo`, `sdpo_offpolicy`, `prompted`, `prompted_profile`, `self_refine`, `oracle`, and the Table 2 ablations `priv_only`, `critique_only`, `conv_critique`.

## What has and has not been run

**The paper's results are not reproduced here.** There was no GPU budget, so nothing below confirms or contradicts the paper.

| Part | State |
|---|---|
| GRPO and BluePen training, 0.5B model, `exercise` with a rule-based user | Run on CPU, results below |
| Prompted baseline, oracle and stopping study, same setting | Run on CPU, results below |
| `mediq` and `bookrec` data builds (800 train and 200 test users each) | Built and checked, no model run on them |
| Offline baselines, self-refine, prompted profile and ablations | Unit tests only |
| 7B policy with the 27B simulator, `run_paper.sh`, `serve_llm.sh` | Never run |
| Question labelling with a real model, human pilot study | Never run |

`bookrec` was built from the first 6 GB of the Amazon book reviews, not the whole file.

## Small CPU result

<!-- RESULTS -->

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest
```

**Small CPU experiment** (no GPU, no API key):

```bash
scripts/run_cpu_small.sh
```

**Paper settings.** You need a GPU for the 7B model and one for the 27B simulator, plus `pip install vllm`:

```bash
scripts/serve_llm.sh                 # in one terminal
scripts/run_paper.sh exercise        # or mediq, bookrec
```

Any OpenAI-style server works as the simulator: set `llm_url=`, `llm_model=` and the `LLM_API_KEY` environment variable. Every setting in `bluepen/config.py` can be changed as `key=value` on the command line.

## Evaluation

`scripts/analyze.py <results dir>` writes a Table 1 style summary, significance tests and the question analysis.

| Paper | Code |
|---|---|
| Table 1, five runs per user, paired t-test | `evaluate.py`, `stats.py` |
| Table 2 ablations | `critique.py` |
| Figure 3, stopping earlier or later | `evaluate.py: stopping_study` |
| Figure 4, word diversity, question length, bundled questions | `analysis.py` |
| Figure 5, question types | `analysis.py: annotate_rows` |
| Figure 7, teacher-student gap | `teacher_gap` in each run's `metrics.jsonl` |
| Pilot study scoring | `pilot.py` (scoring only; the study needs real participants) |

## Where the paper was unclear

These are choices made here, and they could move the numbers:

- **Prompts.** The main prompts come from Appendix F. The paper does not print prompts for the profile and self-refine baselines, the off-policy SDPO teacher, two of the ablations, the backstory writer, the pilot rating predictor, or the wording of the simulator's behaviour levels. Those are ours.
- **Offline baselines.** No learning rate, epoch count or DPO beta is given. Defaults are in `config.py`.
- **Protocol violations.** The paper gives them zero training reward but does not say how evaluation scores them. Here the transcript before the violation is scored.
- **End-of-turn token.** It counts in the GRPO loss but not in the critique loss.
- **BookRec users.** The paper uses an unnamed existing user split. Here users are split by a hash of their id.
- **KL penalty.** Computed exactly over the vocabulary, averaged over generated tokens.

## What I learned

<!-- LEARNED -->

## Data

Nothing is stored in this repo. `exercise` is generated, `mediq` downloads from [stellalisy/mediQ](https://huggingface.co/datasets/stellalisy/mediQ) (CC BY 4.0), and `bookrec` is built from [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023).
