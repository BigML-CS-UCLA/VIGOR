#!/usr/bin/env bash
# GRESO math preparation adapted for the VIGOR release.
set -euo pipefail

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT_DIR"
if [[ ${1:-} == --help ]]; then
    printf '%s\n' \
        'Usage: DATA_ROOT=/path/to/math-data bash examples/data_preprocess/prepare_math.sh' \
        'Optional: PYTHON_BIN (python3), TRAIN_SIZE (7500), TEST_SIZE (5000),' \
        '          GAOKAO_JSONL (existing local Gaokao JSONL; otherwise downloaded).' \
        'Downloads datasets and creates all Parquet paths used by the math launcher.'
    exit 0
fi
DATA_ROOT=${DATA_ROOT:-"$ROOT_DIR/datasets/math"}
mkdir -p "$DATA_ROOT"
DATA_ROOT=$(cd -- "$DATA_ROOT" && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

if [[ -n ${GAOKAO_JSONL:-} ]]; then
    [[ -f "$GAOKAO_JSONL" ]] || { printf 'Missing GAOKAO_JSONL: %s\n' "$GAOKAO_JSONL" >&2; exit 2; }
else
    GAOKAO_JSONL="$DATA_ROOT/raw/gaokao-2023en-test.jsonl"
    if [[ ! -f "$GAOKAO_JSONL" ]]; then
        mkdir -p "$(dirname -- "$GAOKAO_JSONL")"
        curl --fail --location --retry 3 \
            'https://raw.githubusercontent.com/Infini-AI-Lab/GRESO/a767ef03ab047a5d69e3523b644a70661f61c227/raw-data/gaokao-2023en-test.jsonl' \
            --output "$GAOKAO_JSONL.part"
        mv -- "$GAOKAO_JSONL.part" "$GAOKAO_JSONL"
    fi
fi

"$PYTHON_BIN" examples/data_preprocess/math/lighteval_math.py \
    --local_dir "$DATA_ROOT/lighteval-math" \
    --train_size "${TRAIN_SIZE:-7500}" --test_size "${TEST_SIZE:-5000}"
for dataset in math500 amc aime2024 minervamath; do
    "$PYTHON_BIN" "examples/data_preprocess/math/test_${dataset}.py" --local_dir "$DATA_ROOT/$dataset"
done
"$PYTHON_BIN" examples/data_preprocess/math/test_gaokao.py \
    --jsonl_path "$GAOKAO_JSONL" --local_dir "$DATA_ROOT/gaokao"
"$PYTHON_BIN" examples/data_preprocess/math/test_olympiad.py --local_dir "$DATA_ROOT/olympiadbench"
printf 'Prepared math data under %s\n' "$DATA_ROOT"