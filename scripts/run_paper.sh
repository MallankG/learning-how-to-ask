#!/usr/bin/env bash
# Table 1 and Table 2 for one task at the paper's settings. Start scripts/serve_llm.sh first.
#   scripts/run_paper.sh exercise|mediq|bookrec
# This has never been run at full scale; see "What has and has not been run" in the README.
set -euo pipefail
cd "$(dirname "$0")/.."
TASK=${1:?task}
C="--config configs/paper.yaml"
O="task=$TASK data_dir=data/$TASK"
OUT=results/${TASK}_paper
if [ ! -f "data/$TASK/train.jsonl" ]; then
  if [ "$TASK" = bookrec ]; then python scripts/build_bookrec.py --out data/bookrec; else python -m bluepen data $C $O; fi
fi
for m in oracle prompted prompted_profile self_refine; do
  python -m bluepen eval $C --method $m --eval-dir "$OUT" $O
done
for m in sft dpo sdpo_offpolicy grpo bluepen priv_only critique_only conv_critique; do
  python -m bluepen train $C $O method=$m out_dir="runs/$TASK/$m"
  python -m bluepen eval $C --method $m --checkpoint "runs/$TASK/$m/final" --eval-dir "$OUT" $O
done
python -m bluepen stopping $C --method prompted --eval-dir "$OUT" $O
for m in grpo bluepen; do
  python -m bluepen stopping $C --method $m --checkpoint "runs/$TASK/$m/final" --eval-dir "$OUT" $O
done
python scripts/analyze.py "$OUT" --llm-url http://localhost:8000/v1
