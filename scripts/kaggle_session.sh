#!/usr/bin/env bash
# One headless Kaggle session (GPU T4 x2, internet on). In a notebook cell:
#   !git clone -q https://github.com/MallankG/learning-how-to-ask repo; bash repo/scripts/kaggle_session.sh 11
# To resume, attach the previous version's output as an input: its data/, runs/ and results/ are copied back.
set -u
cd "$(dirname "$0")/.."
git log --oneline -n 1
prev=$(find /kaggle/input -type d -path '*repo/results' 2>/dev/null | head -n 1)
[ -n "$prev" ] && cp -r "$(dirname "$prev")"/{data,runs,results} . && echo "resuming from $prev"

pip install -q uv 2>&1 | tail -n 1
pip install -q transformers==5.27.1 2>&1 | tail -n 1  # older versions copy the whole cache at every token
uv venv -q /tmp/v && uv pip install -q --python /tmp/v/bin/python vllm  # its own venv: versions clash with Kaggle's

if [ ! -f data/bookrec/train.jsonl ]; then  # CPU only, so it runs beside the first experiments
  (python scripts/build_bookrec.py --out /tmp/bookrec --max-review-bytes 6000000000 --n-train 800 --n-test 200 \
     > bookrec.log 2>&1 && mkdir -p data && mv /tmp/bookrec data/bookrec) &
fi
VLLM=/tmp/v/bin/vllm python scripts/run_kaggle.py --hours "${1:-11}" "${@:2}" 2>&1 \
  | grep --line-buffered -v -e "Loading weights" -e "HTTP Request"
tail -n 3 bookrec.log 2>/dev/null
python scripts/kaggle_scores.py results
