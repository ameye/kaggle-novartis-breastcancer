#!/usr/bin/env bash
# Download the Novartis breast-cancer competition data into data/
# Auth: kaggle CLI 2.x OAuth (`kaggle auth login --no-launch-browser`) — no token in chat.
set -euo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)"
PY="/opt/data/venv-kaggle/bin/python"
KAGGLE="/opt/data/venv-kaggle/bin/kaggle"
cd "$DIR/data"
env -u PYTHONPATH "$KAGGLE" competitions download -c novartis-breastcancer -p "$DIR/data"
env -u PYTHONPATH "$PY" - <<'PY'
import zipfile, os
z = zipfile.ZipFile("novartis-breastcancer.zip")
z.extractall(".")
z.close()
os.remove("novartis-breastcancer.zip")
PY
ls -la "$DIR/data" "$DIR/data/train" "$DIR/data/test"
