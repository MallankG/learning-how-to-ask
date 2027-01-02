# Kaggle T4 results (sessions 1 to 4, 25 to 28 December 2026)

Config: `configs/kaggle_t4.yaml`. A 0.5B model asks the questions; a 7B model plays the user and the judge.
60 unseen users, 3 evaluation runs averaged per user. Score out of 100.

## Main comparison

| Task | Training run | Untrained | GRPO | BluePen | Given the hidden information |
|---|---|---|---|---|---|
| ExercisePred | seed 1234 | 28.1 | 45.0 | 30.6 | 100.0 |
| ExercisePred | seed 1 | | 39.5 | 36.9 | |
| ExercisePred | seed 2 | | 38.6 | 33.6 | |
| ExercisePred | **mean of 3** | 28.1 | **41.0** | **33.7** | 100.0 |
| MediQ | seed 1234 | 33.9 | 38.5 | 27.7 | 44.4 |
| MediQ | seed 1 | | 31.7 (asks nothing) | 36.0 | |
| MediQ | seed 2 | | 29.5 | 31.6 (asks nothing) | |
| MediQ | **mean of 3** | 33.9 | **33.2** | **31.8** | 44.4 |

Paired differences over users, with a 95% bootstrap interval and a two-sided sign-flip test:

| Task | Comparison | Difference | 95% interval | p |
|---|---|---|---|---|
| ExercisePred | GRPO - BluePen, seed 1234 | 14.4 | 9.7 to 19.5 | < 0.001 |
| ExercisePred | GRPO - BluePen, seed 1 | 2.6 | -1.9 to 7.7 | 0.31 |
| ExercisePred | GRPO - BluePen, seed 2 | 5.0 | 1.1 to 9.0 | 0.02 |
| ExercisePred | GRPO - untrained, 3 seeds averaged | 12.9 | 9.1 to 16.8 | < 0.001 |
| ExercisePred | BluePen - untrained, 3 seeds averaged | 5.6 | 2.3 to 9.1 | 0.002 |
| MediQ | GRPO - BluePen, seed 1234 | 10.3 | 4.0 to 16.4 | 0.003 |
| MediQ | GRPO - BluePen, seed 1 | -5.6 | -13.4 to 2.1 | 0.16 |
| MediQ | GRPO - BluePen, seed 2 | -2.2 | -8.1 to 3.6 | 0.48 |

These tests cover which users were tested, not the luck of a training run. Treating the three ExercisePred training
runs as the sample instead, the GRPO lead is 7.3 points with p = 0.18 (paired t-test, n = 3): the same direction every
time, but too few runs to be sure of it.

On MediQ there is no difference to speak of: 0.8 points on average with the sign changing between seeds (p = 0.88),
and neither method beats the untrained model on average. The clear GRPO lead from the first MediQ run did not repeat.

**Two of the six MediQ training runs collapsed**: GRPO with seed 1 stopped asking questions by step 3, and BluePen with
seed 2 by step 4. This happened without the turn-cap penalty. A model that asks nothing scores about 31.7 on MediQ,
close to the untrained model's 33.9 with almost 8 questions, so the reward hardly pays for asking.

## Other methods, ExercisePred, seed 1234 only

| Method | Score | Questions asked | Difference from untrained (95% interval) |
|---|---|---|---|
| Ablation: private information, no critique (`priv_only`) | 38.3 | 8.0 | 10.2 (6.8 to 13.9) |
| Ablation: one critique for the whole conversation (`conv_critique`) | 38.4 | 8.0 | 10.3 (5.4 to 15.8) |
| Ablation: critique, no private information (`critique_only`) | 33.4 | 8.0 | 5.3 (0.6 to 10.0) |
| SFT | 29.2 | 7.9 | 1.1 (-3.6 to 5.9) |
| Self-refine | 28.4 | 7.7 | 0.2 (-3.6 to 4.3) |
| Untrained | 28.1 | 7.7 | |
| DPO | 25.5 | 8.0 | -2.7 (-6.1 to 0.6) |
| Off-policy SDPO | 19.5 | 7.0 | -8.7 (-12.7 to -4.8) |
| Prompted profile | 15.5 | 2.3 | -12.6 (-17.3 to -8.6) |

GRPO and BluePen scored 45.0 and 30.6 with this seed. `priv_only` beat BluePen by 7.7 points (2.9 to 13.1) and
`conv_critique` by 7.8 (3.0 to 12.7), while GRPO beat all three ablations. That fits the idea that the 0.5B model's
critiques of single questions are too poor to help. But seed 1234 was BluePen's worst of three, and each ablation was
trained once. None of these comparisons is corrected for multiple tests.

Three of these also ran on MediQ with seed 1234: prompted profile 36.4, SFT 35.1 and self-refine 33.4, against 33.9
for the untrained model.

## BookRec (not finished)

Score is MRR times 100: 100 means the right book is always ranked first, and ranking at random gives 29.3.

| Method | Score |
|---|---|
| Untrained model | 36.5 |
| Given the reader's full past reviews | 30.7 |

The judge does no better than chance when it reads a reader's real reviews, and worse than with an 8-question interview
(5.9 points, 3.3 to 8.7). So the 7B judge cannot use long reviews to rank books, and this setup is a weak test of the
paper's BookRec claims. GRPO training stopped at step 13 of 20 when the session ended, with no sign of its score rising
(41 at step 1, 28 at step 13, noisy). BluePen has not been trained on it.

## Limits

- Failed user or judge calls are left out: none on ExercisePred; on MediQ 12 of 180 conversations for untrained, 12, 0
  and 9 for GRPO and 6, 22 and 0 for BluePen (seeds 1234, 1, 2).
- GRPO and BluePen asked either the maximum 8 questions in almost every conversation or none at all, so this says
  nothing about learning when to stop.
- In session 1, 141 of 180 BookRec evaluations given the hidden information failed. With fewer parallel requests and a
  longer time limit, 3 of 180 did. The table uses the later runs.
- Numbers were computed from the `SCORES` lines in the run's log. Transcripts are in the Kaggle notebook's output.
