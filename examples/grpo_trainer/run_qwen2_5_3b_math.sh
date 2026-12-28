#!/usr/bin/env bash
# One entry point for VIGOR and the fixed-sampling baseline.
set -euo pipefail

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT_DIR"

if [[ ${1:-} == --help ]]; then
    printf '%s\n' \
        'Required: DATA_ROOT with lighteval-math/train.parquet and the six test datasets.' \
        'Optional: METHOD=vigor (default) or baseline; MODEL; NNODES; GPUS_PER_NODE;' \
        '          OUTPUT_DIR; LOGGER (default: ["console"]); PYTHON_BIN.' \
        'Additional arguments are passed through as Hydra overrides.' \
        'VIGOR: 160 prompts, new responses [2,4,8,16], 1280 responses per step.' \
        'Baseline: 160 prompts, 8 responses per prompt, 1280 responses per step.'
    exit 0
fi

: "${DATA_ROOT:?Set DATA_ROOT to the directory containing the prepared math datasets}"
METHOD=${METHOD:-vigor}
MODEL=${MODEL:-Qwen/Qwen2.5-3B}
NNODES=${NNODES:-1}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
OUTPUT_DIR=${OUTPUT_DIR:-"$ROOT_DIR/checkpoints/qwen2.5-3b-math-$METHOD"}
LOGGER=${LOGGER:-'["console"]'}
PYTHON_BIN=${PYTHON_BIN:-python3}
mini_batch_size=32  # Prompt-equivalent minibatch, for both methods.
mean_rollout_n=8  # Average responses per input prompt across all rollout rounds.

case "$METHOD" in
    vigor)
        rollout_n=2
        method_args=(
            +trainer.use_variance_selection_ablation=True
            +trainer.num_refinement_iterations=4
            +trainer.selection_multiplier=1
        )
        ;;
    baseline)
        rollout_n=8
        method_args=(+trainer.use_variance_selection_ablation=False)
        ;;
    *)
        printf 'Unsupported METHOD: %s (expected vigor or baseline)\n' "$METHOD" >&2
        exit 2
        ;;
esac

train_files="['${DATA_ROOT}/lighteval-math/train.parquet']"
test_files="['${DATA_ROOT}/math500/test.parquet', '${DATA_ROOT}/amc/test.parquet', '${DATA_ROOT}/aime2024/test.parquet', '${DATA_ROOT}/gaokao/test.parquet', '${DATA_ROOT}/minervamath/test.parquet', '${DATA_ROOT}/olympiadbench/test.parquet']"

exec "$PYTHON_BIN" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    trainer.val_before_train=True \
    +trainer.val_reward_threshold=0.95 \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=160 \
    +data.use_pandas_dataset=True \
    data.max_prompt_length=1536 \
    data.max_response_length=2560 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.shuffle=True \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size="$mini_batch_size" \
    +actor_rollout_ref.actor.mean_rollout_n="$mean_rollout_n" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n="$rollout_n" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.val_kwargs.n=4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.7 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1 \
    algorithm.use_kl_in_reward=False \
    "${method_args[@]}" \
    trainer.critic_warmup=0 \
    trainer.logger="$LOGGER" \
    trainer.project_name=rl_select_math \
    trainer.experiment_name="qwen2.5-3b-math-$METHOD" \
    trainer.n_gpus_per_node="$GPUS_PER_NODE" \
    trainer.nnodes="$NNODES" \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.default_local_dir="$OUTPUT_DIR" \
    trainer.total_epochs=10 \
    "$@"