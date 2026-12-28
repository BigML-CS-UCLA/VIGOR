<h1 align="center">VIGOR: Learning as Reasoning Unfolds</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2607.22002"><b>📜 Paper</b></a> •
  <a href="https://arxiv.org/pdf/2607.22002"><b>PDF</b></a> •
  <a href="https://arxiv.org/html/2607.22002v1"><b>Paper HTML</b></a>
</p>

Code for **[Learning as Reasoning Unfolds: Progressive Rollout Allocation for Efficient Reinforcement Learning](https://arxiv.org/abs/2607.22002)**.

**Heyang Jiang, Henry Liu, Baharan Mirzasoleiman** · UCLA

## 💡 Introduction

Rollout generation is a major cost in reinforcement learning with verifiable
rewards, yet many responses provide little learning signal. **VIGOR (VarIance
Guided Online Rollout allocation)** starts with a small rollout budget for all
prompts and progressively allocates additional responses to those with the
highest group reward variance, until a fixed total budget is reached.

Rather than generating a large candidate pool and filtering it afterward,
VIGOR uses reward signals that emerge during generation to focus computation
on informative prompts. All generated responses are retained for the final
update, keeping the underlying GRPO optimization pipeline unchanged.

<p align="center">
  <img src="docs/images/vigor-method.png" width="1000" alt="VIGOR progressively allocates rollouts using online reward variance" />
  <br>
  <em>VIGOR overview (Figure 3 in the paper): progressive variance-guided rollout allocation instead of uniform sampling.</em>
</p>

## 📊 Main Results

<p align="center">
  <img src="docs/images/vigor-results.svg" width="1000" alt="VIGOR rollout efficiency on coding and mathematical reasoning" />
  <br>
  <em>Figure 1 in the paper. Left: Qwen3-8B on LiveCodeBench v6. Right: Qwen2.5-3B on six math benchmarks.</em>
</p>

The paper reports:
- **Up to 2.3× fewer rollouts** to reach target accuracy on math.
- **1.49× fewer rollouts** to reach GRPO's final coding full pass rate.
- **+3.4 percentage points** in coding average test pass rate.

This release includes VIGOR and the GRPO baseline, with launchers for
**Qwen2.5-3B on math** and **Qwen3-8B on coding**.

## 🚀 Quick Start

### Setup

Create a Python environment, then install the unified requirements from the
repository root. vLLM, FlashAttention and the math/data preparation dependencies
are included in the requirements:

```bash
conda create -n vigor python=3.10.16
conda activate vigor
pip install -r requirements.txt
```

### Data

**Math:** training uses the MATH training split from
[xDAN2099/lighteval-MATH](https://huggingface.co/datasets/xDAN2099/lighteval-MATH)
(7,500 examples by default). Evaluation uses MATH500, AMC, AIME2024, Gaokao,
Minerva Math and OlympiadBench. The included preparation scripts are adapted
from [GRESO](https://github.com/Infini-AI-Lab/GRESO):

```bash
DATA_ROOT=/path/to/math-data bash examples/data_preprocess/prepare_math.sh
```

This generates the training and six evaluation Parquet paths expected by the
math launcher. Gaokao's raw JSONL is downloaded from GRESO, or supplied through
`GAOKAO_JSONL`.

**Coding:** we use **LiveCodeBench v6** and follow
[SDPO's data-loading and preprocessing procedure](https://github.com/lasgroup/SDPO/blob/main/data/README.md).
Training and validation use the same problems: training samples approximately
half the tests per problem, while validation uses all tests. Set `DATA_ROOT` to
the prepared LCB v6 directory containing `train.parquet` and `test.parquet`.

```bash
DATA_ROOT=/path/to/lcb_v6 bash examples/data_preprocess/prepare_code.sh
```

The included SDPO subset performs loading, test-case splitting and Parquet
conversion. Use the same `DATA_ROOT` for preparation and training. Both wrappers
accept `PYTHON_BIN` and `--help`; see [data preparation notes](examples/data_preprocess/README.md)
for sources, changes and licensing. Only use trusted datasets: the inherited
loaders may execute dataset scripts and decode pickled LCB tests. Datasets and
model checkpoints are not bundled.

### Training

**Math — Qwen2.5-3B:**

```bash
DATA_ROOT=/path/to/math-data METHOD=vigor \
  bash examples/grpo_trainer/run_qwen2_5_3b_math.sh
```

**Coding — Qwen3-8B:**

```bash
DATA_ROOT=/path/to/lcb_v6 METHOD=vigor \
  bash examples/grpo_trainer/run_qwen3_8b_code.sh
```

Set `METHOD=baseline` to run fixed-sampling GRPO. Both scripts accept `MODEL`,
`NNODES`, `GPUS_PER_NODE`, `OUTPUT_DIR`, `LOGGER` and `PYTHON_BIN` overrides,
plus trailing Hydra arguments such as `trainer.total_epochs=2`.
Use `--help` for launcher options.

The included launchers use **four refinement rounds** with an initial budget
of **2 responses**, retaining half the active prompts and doubling the new
responses each round: **2 → 4 → 8 → 16**. This is an experimental configuration,
not the definition of VIGOR. Its total budget matches GRPO with eight responses
per prompt; prompts retained through all rounds accumulate 30 responses.

The launchers align VIGOR and baseline update minibatches using
`actor_rollout_ref.actor.mean_rollout_n`, while retaining verl's prompt-count
interpretation of `ppo_mini_batch_size`. Adjust the configured mean when changing
the rollout schedule; see the scripts for hyperparameters and hardware defaults.

Configure node/GPU counts for your allocation; these scripts do not start a
cluster. The coding launcher defaults to 16 nodes × 1 GPU for VIGOR and
8 nodes × 1 GPU for the baseline; the math launcher defaults to 1 node × 8 GPUs.
Launcher defaults are editable and are not identical to every paper experiment;
for example, both math modes default to 10 epochs (pass `trainer.total_epochs=50`
for a longer baseline run).

### Evaluation

Validation runs automatically during training. Math uses the preserved reward
functions, including Math-Verify. For coding, `score` measures whether all tests
pass, while `acc` measures the fraction of tests passed. The default core
validation metric prefers `acc`; use validation `reward` metrics for full pass
rate. The [coding runner](verl/utils/reward_score/feedback/code.py) executes
generated code and is **not a security sandbox**; use an isolated environment.

## ☕ Citation

If you find this work useful, please cite:

```bibtex
@article{jiang2026learning,
  title={Learning as Reasoning Unfolds: Progressive Rollout Allocation for Efficient Reinforcement Learning},
  author={Jiang, Heyang and Liu, Henry and Mirzasoleiman, Baharan},
  journal={arXiv preprint arXiv:2607.22002},
  year={2026},
  url={https://arxiv.org/abs/2607.22002}
}
```

## 🙏 Acknowledgments

We thank the authors and contributors of
[verl](https://github.com/volcengine/verl) for the training framework, and
[GRESO](https://github.com/Infini-AI-Lab/GRESO)
([paper](https://arxiv.org/abs/2506.02177)) for the math data preparation scripts, and
[SDPO](https://github.com/lasgroup/SDPO)
([paper](https://arxiv.org/abs/2601.20802)) for their open-source coding environment
and data preparation pipeline, which our coding setup follows. We also thank
the vLLM, Math-Verify and LiveCodeBench teams for their tools and benchmarks.

See [LICENSE](LICENSE) and [Notice.txt](Notice.txt) for license information.