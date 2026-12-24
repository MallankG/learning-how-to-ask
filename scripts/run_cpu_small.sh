#!/usr/bin/env bash
# The small CPU experiment in the README: about two hours on 4 cores.
set -euo pipefail
cd "$(dirname "$0")/.."
C="--config configs/cpu_small.yaml"
OUT=results/exercise_cpu_small
[ -f data/exercise_scripted/train.jsonl ] || python -m bluepen data $C
for m in grpo bluepen; do
  python -m bluepen train $C method=$m out_dir=runs/cpu_$m
done
python -m bluepen eval $C --method oracle --eval-dir $OUT
python -m bluepen eval $C --method prompted --eval-dir $OUT
for m in grpo bluepen; do
  python -m bluepen eval $C --method $m --checkpoint runs/cpu_$m/final --eval-dir $OUT
done
for m in prompted grpo bluepen; do
  ckpt=(); [ $m = prompted ] || ckpt=(--checkpoint runs/cpu_$m/final)
  python -m bluepen stopping $C --method $m "${ckpt[@]}" --eval-dir $OUT
done
python scripts/analyze.py $OUT
