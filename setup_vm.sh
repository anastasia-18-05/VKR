#!/usr/bin/env bash
set -euo pipefail

python3 -m venv "$HOME/.venvs/vkr"
PY="$HOME/.venvs/vkr/bin/python"
"$PY" -m pip install --quiet --upgrade pip
# CUDA 12.6 build; leave the separate CV environment unchanged.
"$PY" -m pip install --quiet torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
"$PY" -m pip install --quiet -r /content/VKR/requirements.txt
"$PY" -m pip check
"$PY" - <<'PY'
import sys
import torch
import numpy
import scipy
import matplotlib
print('VKR Python:', sys.executable)
print('Versions:', torch.__version__, numpy.__version__, scipy.__version__, matplotlib.__version__)
PY
