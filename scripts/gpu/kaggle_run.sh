#!/usr/bin/env bash
# GPU experiment steps for a Kaggle notebook cell:  !bash scripts/gpu/kaggle_run.sh
#
# Run it from the root of the cloned repository (docs/gpu.md, Kaggle section). The script
# holds no secrets. The GitHub token is only needed for the git clone, done in the notebook
# before this script runs.
#
# Environment variables (all optional):
#   START, END      inclusive day range, YYYY-MM-DD (default: the pilot week)
#   PERIOD          period name passed to build_dataset.py: main or pilot (default main)
#   MODELS          space-separated model config names (default: gru lstm transformer)
#   MAX_MINUTES     per-run wall-clock budget written into each run (default 240)
#   WORKERS         build_dataset.py worker processes (default 2)
#   OUT_TGZ         archive path (default /kaggle/working/results.tgz)
#   SKIP_INSTALL    1 to skip uv install and uv sync (used by the Modal app)
#
# Requires the trainer device change described in docs/gpu.md. Until it lands,
# `--set device=cuda` is rejected with "unknown config keys".

set -euo pipefail

START="${START:-2024-03-01}"
END="${END:-2024-03-07}"
PERIOD="${PERIOD:-main}"
MODELS="${MODELS:-gru lstm transformer}"
MAX_MINUTES="${MAX_MINUTES:-240}"
WORKERS="${WORKERS:-2}"
OUT_TGZ="${OUT_TGZ:-/kaggle/working/results.tgz}"
SKIP_INSTALL="${SKIP_INSTALL:-0}"

if [ ! -f pyproject.toml ] || [ ! -f scripts/gpu/kaggle_run.sh ]; then
    echo "run this from the root of the repository clone" >&2
    exit 1
fi

# 1. uv, then the locked environment. torch is installed separately so that the CUDA
#    build from PyPI is used; the lock pins the CPU build (torch 2.15.0+cpu).
if [ "$SKIP_INSTALL" != "1" ]; then
    if ! command -v uv >/dev/null 2>&1; then
        pip install -q uv
    fi
    uv sync --frozen --no-install-package torch
    TORCH_VERSION="${TORCH_VERSION:-$(awk -F'"' '/^name = "torch"/ {getline; print $2; exit}' uv.lock | sed 's/+.*//')}"
    uv pip install --python .venv "torch==${TORCH_VERSION}"
fi

# --no-sync stops uv run from re-installing the CPU torch wheel from the lock.
RUN="uv run --no-sync"

# 2. Fail early if there is no GPU, so no time is spent on a CPU run by mistake.
$RUN python -c "import sys, torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)"

# 3. Days in the range, one --dates argument each (download_ais.py takes explicit days).
DAYS=()
day="$START"
while [[ "$day" < "$END" || "$day" == "$END" ]]; do
    DAYS+=("$day")
    day="$(date -I -d "$day + 1 day")"
done
echo "downloading ${#DAYS[@]} day(s): ${START} .. ${END}"
$RUN python scripts/download_ais.py --config configs/download.yaml --dates "${DAYS[@]}"

# 4. Windows and splits. Output goes to data/processed/<config_hash>/<period>/.
$RUN python scripts/build_dataset.py \
    --config configs/data.yaml \
    --period "$PERIOD" \
    --daily-dir data/interim/daily \
    --interim-root data/interim \
    --out-root data/processed \
    --workers "$WORKERS"

DATA_DIR="$(ls -dt data/processed/*/"$PERIOD" 2>/dev/null | head -n 1 || true)"
if [ -z "$DATA_DIR" ]; then
    echo "no processed directory found for period ${PERIOD}" >&2
    exit 1
fi
echo "training on ${DATA_DIR}"

# 5. Train each model on the full data: no window subsampling, GPU device.
for model in $MODELS; do
    $RUN python scripts/train.py \
        --config "configs/models/${model}.yaml" \
        --data-dir "$DATA_DIR" \
        --set device=cuda \
        --set max_windows=null \
        --set max_minutes="$MAX_MINUTES" \
        --set name="${model}_${PERIOD}_gpu"
done

# 6. Evaluation. scripts/evaluate.py is added in Phase 4 (PLAN.md). Until then this step is
#    skipped; the trained runs are still archived below.
if [ -f scripts/evaluate.py ]; then
    $RUN python scripts/evaluate.py --runs runs --out reports/results
else
    echo "scripts/evaluate.py is not in this branch yet (Phase 4); skipping evaluation"
fi

# 7. Archive the outputs. last.pt (optimiser state) is left out; best.pt is kept.
archive_paths=()
for path in runs reports/results; do
    if [ -e "$path" ]; then
        archive_paths+=("$path")
    fi
done
tar -czf "$OUT_TGZ" --exclude='*/last.pt' --exclude='*.tmp' "${archive_paths[@]}"
echo "wrote $OUT_TGZ ($(du -h "$OUT_TGZ" | cut -f1))"
