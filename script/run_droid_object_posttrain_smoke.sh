#!/usr/bin/bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/scratch/project/prj-02-phai-lab/lulin/post/bin/python}"

cd "${ROOT_DIR}"

"${PYTHON_BIN}" -m pytest \
  tests/test_droid_object_conversion.py \
  tests/test_lerobot_object_dataset.py \
  tests/test_object_condition_model.py \
  tests/test_object_condition_server.py -v

if [[ -n "${DATASET_ROOT:-}" ]]; then
  NGPU="${NGPU:-1}" CONFIG_NAME="${CONFIG_NAME:-droid_train}" \
    bash script/run_va_posttrain.sh \
    --dataset-path "${DATASET_ROOT}" \
    --empty-emb-path "${DATASET_ROOT}/empty_emb.pt" \
    --num-steps "${NUM_STEPS:-1}" \
    --batch-size "${BATCH_SIZE:-1}" \
    --gradient-accumulation-steps "${GRAD_ACC_STEPS:-1}" \
    --load-worker "${LOAD_WORKER:-0}" \
    --enable-wandb false
else
  echo "DATASET_ROOT is not set; skipped distributed posttrain smoke run after unit tests."
fi
