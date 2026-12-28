# Data preparation sources

Run these scripts from the repository's Python environment; preparation does not need GPUs.
Dependencies are included in the main [requirements.txt](../../requirements.txt).
Use `PYTHON_BIN` to select the interpreter. The wrappers can be run with Bash;
`--help` does not start Python or download anything.

## Math: GRESO

[prepare_math.sh](prepare_math.sh) adapts seven preprocessing scripts from
[Infini-AI-Lab/GRESO](https://github.com/Infini-AI-Lab/GRESO/tree/main/examples/data_preprocess).
The source scripts and their original copyright/license headers are retained.
Changes are limited to local helper imports, output-directory creation and the
new portable wrapper; prompts, dataset labels and answer extraction are unchanged.
The Apache-2.0 extraction helper is bundled as [math/math_dataset.py](math/math_dataset.py),
not installed as a reward function. Original reward files are unchanged.

Sources: `xDAN2099/lighteval-MATH`, `HuggingFaceH4/MATH-500`,
`AI-MO/aimo-validation-amc`, `HuggingFaceH4/aime_2024`,
`math-ai/minervamath`, `math-ai/olympiadbench`, and GRESO's
[Gaokao JSONL](https://github.com/Infini-AI-Lab/GRESO/blob/a767ef03ab047a5d69e3523b644a70661f61c227/raw-data/gaokao-2023en-test.jsonl).
Gaokao is downloaded only if no existing `GAOKAO_JSONL` is supplied.
MATH defaults to 7,500 train / 5,000 original test examples; the training launcher
uses the six separate evaluation sets, not the original MATH test split.

The exported MATH source label is `xDAN2099/lighteval-MATH`; like the historical
`greso-xDAN2099/lighteval-MATH` label, it routes to the existing `latex_math`
fallback. Other labels remain those of the copied GRESO scripts; do not relabel
datasets without checking reward routing.

## Coding: SDPO

[prepare_code.sh](prepare_code.sh) includes the LCB v6 dependency subset from
[lasgroup/SDPO](https://github.com/lasgroup/SDPO/tree/main/data), licensed under
[Apache-2.0](coding/LICENSE). Loading and formatting entry points are narrowed
to LCB v6; unrelated dataset branches/imports are removed. The remaining helpers,
test split and Parquet conversion are copied unchanged.

The loader uses `livecodebench/code_generation_lite` revision `refs/pr/6`, with
`2025-02-01 <= contest_date < 2025-05-01`, and retains SDPO's prompt formatting
and private-test decoding. Public examples remain in problem statements.
`split_tests.py` uses seed 0 and retains `max(1, floor(0.5 * number_of_tests))`
tests per training problem. Validation uses the same problems with all tests,
not a disjoint problem split. The Parquet files keep `data_source=livecodebench`,
JSON tests in `reward_model.ground_truth` and `extra_info.split`.

## Safety and licensing

These are source-only copies; no datasets or checkpoints are bundled.
Dataset licenses remain those of their original providers. GRESO does not have
a top-level LICENSE in the inspected repository; keep the original per-file
notices and review upstream/dataset terms before redistribution.
GRESO's legacy loaders may execute Hugging Face dataset scripts; SDPO's LCB
decoder uses `pickle.loads`. Only use trusted sources in an isolated environment.
Do not replace the pinned LCB revision or date/test split silently.
