#!/usr/bin/env bash
# Print a notebook cell that unpacks this repo on Kaggle (the repo is private, so it cannot be cloned there).
set -euo pipefail
cd "$(dirname "$0")/.."
echo "import base64, io, os, tarfile"
echo "B = '$(git ls-files bluepen configs scripts pyproject.toml | tar cf - -T - | xz -9e | base64 -w0)'"
cat <<'P'
os.makedirs('/kaggle/working/repo', exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(B)), mode='r:xz').extractall('/kaggle/working/repo')
P
