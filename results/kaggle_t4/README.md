# Kaggle T4 session 1 (25 to 26 December 2026)

Config: `configs/kaggle_t4.yaml`. A 0.5B model asks the questions; a 7B model plays the user and the judge.
One training run per method (seed 1234), 60 unseen users, 3 evaluation runs averaged per user. Score out of 100.

| Task | Untrained | GRPO | BluePen | Given the hidden information |
|---|---|---|---|---|
| ExercisePred | 28.1 | 45.0 | 30.6 | 100.0 |
| MediQ | 33.9 | 38.5 | 27.7 | 44.4 |

Paired differences over users, with a 95% bootstrap interval and a two-sided sign-flip test:

| Task | Comparison | Difference | 95% interval | p |
|---|---|---|---|---|
| ExercisePred | GRPO - BluePen | 14.4 | 9.7 to 19.5 | < 0.001 |
| ExercisePred | GRPO - untrained | 16.9 | 11.5 to 22.2 | < 0.001 |
| ExercisePred | BluePen - untrained | 2.5 | -1.8 to 6.6 | 0.28 |
| MediQ | GRPO - BluePen | 10.3 | 4.0 to 16.4 | 0.003 |
| MediQ | GRPO - untrained | 4.2 | -1.7 to 10.2 | 0.17 |
| MediQ | BluePen - untrained | -6.1 | -11.0 to -1.1 | 0.02 |

These intervals cover which users were tested. They do not cover the luck of a single training run.

- Conversations whose user or judge call failed are left out: on MediQ 12 of 180 each for untrained and GRPO and 6 for
  BluePen, none on ExercisePred. One MediQ user has no GRPO score.
- Both trained models used all 8 questions in every conversation, so this says nothing about learning when to stop.
- BookRec was not finished. Two untrained runs scored about 37. The run given the hidden information is unusable:
  141 of its 180 evaluations failed.
- Numbers were computed from the `SCORES` lines in the run's log. Transcripts are still in the Kaggle notebook's output.
