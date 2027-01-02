# Learning How to Ask

A reimplementation of BluePen, from [Learning How to Ask: Closing the User Information Gap Through Multi-Turn Interactions](https://arxiv.org/abs/2612.17625) (Joshi et al., 2026). The authors had not released training code when this was written (24 December 2026), so everything here is built from the paper's text and appendices.

![Bar chart of the Kaggle scores. On exercise: untrained 28.1, GRPO 41.0, BluePen 33.7. On mediq: untrained 33.9, GRPO 38.5, BluePen 27.7](docs/images/kaggle-result.png)

Drawn from the table in [Kaggle result](#kaggle-result), which explains the limits of these runs.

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

**The paper's results are not reproduced here.** Everything ran on a CPU or Kaggle's free GPUs with much smaller models, so nothing below confirms or contradicts the paper.

| Part | State |
|---|---|
| GRPO and BluePen training, 0.5B model, `exercise` with a rule-based user | Run on CPU, results below |
| Prompted baseline, oracle and stopping study, same setting | Run on CPU, results below |
| GRPO and BluePen, 0.5B model, `exercise` and `mediq` with a 7B model as user and judge | Run on Kaggle, results below: 3 training runs each |
| `bookrec` | Untrained model and oracle evaluated on Kaggle; GRPO partly trained, BluePen not trained |
| Offline baselines, self-refine, prompted profile and the three ablations | One run each on Kaggle, `exercise`; three of them also on `mediq` |
| 7B policy with the 27B simulator, `run_paper.sh`, `serve_llm.sh` | Never run |
| Question labelling with a real model, human pilot study | Never run |

`bookrec` was built from the first 6 GB of the Amazon book reviews, not the whole file.

## Kaggle result

Qwen2.5-0.5B asks, Qwen2.5-7B plays the user and the judge. 20 training steps with 32 conversations each, 60 unseen users, 3 test runs.

| Task | Untrained | GRPO | BluePen | Given the hidden information |
|---|---|---|---|---|
| `exercise` (mean of 3 training runs) | 28.1 | 41.0 | 33.7 | 100.0 |
| `mediq` (mean of 3 training runs) | 33.9 | 33.2 | 31.8 | 44.4 |

BluePen does not beat GRPO on either task, unlike in the paper. On `exercise` GRPO led in all three training runs, by 14.4, 2.6 and 5.0 points. Three runs are too few to be sure of the size of that lead, or that it is real (p = 0.18 across runs).

On `mediq` the two are level, and neither beats the untrained model. In two of the six training runs, one per method, the model learned to ask nothing at all. That costs almost no score, because the 7B judge gains little from the answers.

Two ablations beat BluePen's 30.6 from the same seed: private information without a critique (38.3), and one critique for the whole conversation instead of one per question (38.4). That suggests the 0.5B model's critiques of single questions do not help here, but each was one run.

`bookrec` is a weak test in this setup: given a reader's real past reviews, the 7B judge ranked books no better than chance. The other baselines, intervals and caveats are in [`results/kaggle_t4`](results/kaggle_t4).

This setup differs from the paper in more than size:

- The simulated user works in two steps (`TwoStepUser`, ours). The 7B model could not reliably fill in the paper's nine-line form.
- Conversations stop at 8 questions, not 20, and there is no penalty for reaching that limit. With the paper's penalty, both methods learned to ask nothing on `exercise` ([first attempt](results/kaggle_first_try)).
- Generation and critique scoring use 16-bit numbers; training uses 32-bit.

To run it, turn on GPU T4 x2 and internet in a Kaggle notebook and use the command at the top of `scripts/kaggle_session.sh`.

## Small CPU result

Qwen2.5-0.5B, 12 training steps with 12 conversations each, a rule-based user, 40 unseen users, 3 test runs. Score is the probability given to the right exercise strategy, times 100.

| Method | Score | Questions asked |
|---|---|---|
| Untrained model | 18.8 | 7.6 |
| GRPO | 24.9 | 8.0 (the limit) |
| BluePen | 28.6 | 6.7 |
| Given the hidden information | 100 | n/a |

**Do not read this as "BluePen beats GRPO".**

- Both trained models mostly learned one thing: ask about health. They found out whether the user has a physical limitation in 95 to 97% of conversations (31% untrained), and the other four useful facts in 5% or fewer.
- BluePen's lead comes from 6 of the 40 users. It tied GRPO on 28 and was at most 2 points lower on 5. The one-sided paired t-test gives p = 0.0097, but it only covers which users were tested. Each method was trained once, and a second training run could reverse the order.
- About a third of BluePen's questions repeat an earlier one word for word (a fifth for GRPO).
- BluePen chose to stop in a third of conversations. GRPO never did. The stopping study covers only 14 BluePen conversations, too few to conclude anything.
- A first try at learning rate 2e-5 made GRPO repeat the same text. I stopped it after 13 of 16 planned steps and trained both methods at 5e-6 for 12 steps instead. Its logs are in `first_try_lr2e-5/`.

All transcripts and tables are in [`results/exercise_cpu_small`](results/exercise_cpu_small).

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

- **A good average can hide a narrow skill.** Both models scored higher by finding one easy, valuable question. Counting which facts each method uncovered showed this; the score did not.
- **The critic has to be good.** In the critiques I read, the 0.5B model praised nearly every question, even absurd ones. BluePen's extra signal is only as useful as those critiques, so a model this small is a weak test of the idea.
- **Check transcripts during training, not only the score.** The collapse at the higher learning rate was obvious in the conversations and hidden in the noisy scores.
- **One training run is not a result.** GRPO won the first `mediq` run by 10 points and lost the next two. Its lead on `exercise` ranged from 2.6 to 14.4 points depending only on the seed.
- **Check the ceiling before training.** Scoring the judge with all the hidden information first would have shown that it cannot do `bookrec`, before hours of GPU time went into it.
- **A penalty can teach the wrong lesson.** Shortening conversations made the paper's length penalty so common that asking nothing paid best, and training found that quickly.
- **Save resumable state early.** One shutdown cost seven training steps.

## Data

Nothing is stored in this repo. `exercise` is generated, `mediq` downloads from [stellalisy/mediQ](https://huggingface.co/datasets/stellalisy/mediQ) (CC BY 4.0), and `bookrec` is built from [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023).

## License

[MIT License with Claude Restriction](LICENSE). This covers the code here. The datasets keep their own licenses.
