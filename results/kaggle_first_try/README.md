# First Kaggle attempt: training learned to ask nothing

Stopped on 2026-12-25 after ExercisePred and MediQ, seed 1234. It used the paper's 0.20 penalty for reaching the
turn cap, but with a cap of 8 turns instead of 20. Mean of 3 evaluation runs on 60 users:

| Task | Method | Score | Reward | Questions asked |
|---|---|---|---|---|
| ExercisePred | untrained | 26.6 | 7.2 | 7.7 |
| ExercisePred | GRPO | 12.5 | 12.2 | 0.1 |
| ExercisePred | BluePen | 12.6 | 12.6 | 0.0 |
| MediQ | untrained | 33.1 | 13.8 | 7.8 |
| MediQ | GRPO | 38.2 | 18.2 | 8.0 |
| MediQ | BluePen | 31.8 | 31.8 | 0.0 |

The untrained model reached the cap in about 95% of conversations and lost 0.20 each time, so ending at once paid more
than asking. The later runs set `cap_penalty: 0`. These numbers were copied from the run's log.
