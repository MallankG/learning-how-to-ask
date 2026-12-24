#!/usr/bin/env bash
# The small CPU experiment in the README: about two hours on 4 cores and 15 GB of memory.
# Finished parts are skipped, so it can be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."
C="--config configs/cpu_small.yaml"
OUT=results/exercise_cpu_small
[ -f data/exercise_scripted/train.jsonl ] || python -m bluepen data $C
for m in grpo bluepen; do
  [ -d runs/cpu_$m/final ] || python -m bluepen train $C method=$m out_dir=runs/cpu_$m
done
for m in oracle prompted; do
  [ -f $OUT/$m/run2.jsonl ] || python -m bluepen eval $C --method $m --eval-dir $OUT
done
for m in grpo bluepen; do
  [ -f $OUT/$m/run2.jsonl ] || python -m bluepen eval $C --method $m --checkpoint runs/cpu_$m/final --eval-dir $OUT
done
for m in prompted grpo bluepen; do
  ckpt=(); [ $m = prompted ] || ckpt=(--checkpoint runs/cpu_$m/final)
  python -m bluepen stopping $C --method $m "${ckpt[@]}" --eval-dir $OUT
done
python scripts/analyze.py $OUT
