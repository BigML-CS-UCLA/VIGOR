#!/usr/bin/env bash
# SDPO LCB v6 loading -> test-case split -> Parquet conversion.
set -euo pipefail

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT_DIR"
if [[ ${1:-} == --help ]]; then
    printf '%s\n' \
        'Usage: DATA_ROOT=/path/to/lcb_v6 bash examples/data_preprocess/prepare_code.sh' \
        'Optional: PYTHON_BIN (python3).' \
        'Uses the same February-April 2025 problems for train and validation.' \
        'Training keeps about half the tests (seed 0); validation keeps all tests.' \
        'Requires a trusted dataset: upstream LCB test decoding uses pickle.'
    exit 0
fi
DATA_ROOT=${DATA_ROOT:-"$ROOT_DIR/datasets/lcb_v6"}
mkdir -p "$DATA_ROOT"
DATA_ROOT=$(cd -- "$DATA_ROOT" && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}
export PYTHONPATH="$ROOT_DIR/examples/data_preprocess/coding:$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

"$PYTHON_BIN" -m data.load_dataset \
    --dataset_name livecodebench/code_generation_lite-v6 --output_path "$DATA_ROOT/lcb_v6.json"
"$PYTHON_BIN" -m data.split_tests --json_path "$DATA_ROOT/lcb_v6.json" --output_dir "$DATA_ROOT"
"$PYTHON_BIN" -m data.preprocess --data_source "$DATA_ROOT"
printf 'Prepared coding data under %s\n' "$DATA_ROOT"