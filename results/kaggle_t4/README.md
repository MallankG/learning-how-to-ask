# Kaggle T4 results (sessions 1 and 2, 25 to 27 December 2026)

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

Paired differences over users, with a 95% bootstrap interval and a two-sided sign-flip test:

| Task | Comparison | Difference | 95% interval | p |
|---|---|---|---|---|
| ExercisePred | GRPO - BluePen, seed 1234 | 14.4 | 9.7 to 19.5 | < 0.001 |
| ExercisePred | GRPO - BluePen, seed 1 | 2.6 | -1.9 to 7.7 | 0.31 |
| ExercisePred | GRPO - BluePen, seed 2 | 5.0 | 1.1 to 9.0 | 0.02 |
| ExercisePred | GRPO - untrained, 3 seeds averaged | 12.9 | 9.1 to 16.8 | < 0.001 |
| ExercisePred | BluePen - untrained, 3 seeds averaged | 5.6 | 2.3 to 9.1 | 0.002 |
| MediQ | GRPO - BluePen | 10.3 | 4.0 to 16.4 | 0.003 |
| MediQ | GRPO - untrained | 4.2 | -1.7 to 10.2 | 0.17 |
| MediQ | BluePen - untrained | -6.1 | -11.0 to -1.1 | 0.02 |

These tests cover which users were tested, not the luck of a training run. Treating the three ExercisePred training
runs as the sample instead, the GRPO lead is 7.3 points with p = 0.18 (paired t-test, n = 3): the same direction every
time, but too few runs to be sure of it.

## Other methods, ExercisePred, seed 1234 only

| Method | Score | Questions asked | Difference from untrained (95% interval) |
|---|---|---|---|
| Ablation: private information, no critique (`priv_only`) | 38.3 | 8.0 | 10.2 (6.8 to 13.9) |
| SFT | 29.2 | 7.9 | 1.1 (-3.6 to 5.9) |
| Self-refine | 28.4 | 7.7 | 0.2 (-3.6 to 4.3) |
| Untrained | 28.1 | 7.7 | |
| DPO | 25.5 | 8.0 | -2.7 (-6.1 to 0.6) |
| Off-policy SDPO | 19.5 | 7.0 | -8.7 (-12.7 to -4.8) |
| Prompted profile | 15.5 | 2.3 | -12.6 (-17.3 to -8.6) |

`priv_only` beat BluePen with the same seed by 7.7 points (2.9 to 13.1). That fits the idea that the 0.5B model's
critiques are too poor to help, but it is one training run. None of these comparisons is corrected for multiple tests.

## Limits

- Failed user or judge calls are left out: on MediQ 12 of 180 conversations each for untrained and GRPO and 6 for
  BluePen, none on ExercisePred. One MediQ user has no GRPO score.
- GRPO and BluePen asked the maximum 8 questions in almost every conversation, so this says nothing about learning
  when to stop.
- `critique_only` and `conv_critique` have no scores yet.
- BookRec is not finished. Two untrained runs scored about 37. The run given the hidden information is unusable:
  141 of its 180 evaluations failed.
- Numbers were computed from the `SCORES` lines in the run's log. Transcripts are in the Kaggle notebook's output.
