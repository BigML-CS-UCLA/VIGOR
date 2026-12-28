#!/usr/bin/env bash
# Qwen3-8B LiveCodeBench v6: VIGOR and fixed-sampling GRPO settings.
set -euo pipefail

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT_DIR"

if [[ ${1:-} == --help ]]; then
    printf '%s\n' \
        'Required: DATA_ROOT pointing to prepared LCB v6 train.parquet and test.parquet.' \
        'Optional: METHOD=vigor (default) or baseline; MODEL; NNODES; GPUS_PER_NODE;' \
        '          OUTPUT_DIR; LOGGER (default: ["console"]); PYTHON_BIN.' \
        'Original GPU topology defaults: vigor=16 nodes x1 GPU; baseline=8 nodes x1 GPU.' \
        'Override topology for your allocation; adjust minibatch settings if required.' \
        'Additional arguments are passed through as Hydra overrides.' \
        'VIGOR: 64 prompts, new responses [2,4,8,16], 512 responses per step.' \
        'Baseline: 64 prompts, 8 responses per prompt, 512 responses per step.'
    exit 0
fi

: "${DATA_ROOT:?Set DATA_ROOT to the prepared LCB v6 dataset directory}"
METHOD=${METHOD:-vigor}
MODEL=${MODEL:-Qwen/Qwen3-8B}
GPUS_PER_NODE=${GPUS_PER_NODE:-1}
OUTPUT_DIR=${OUTPUT_DIR:-"$ROOT_DIR/checkpoints/qwen3-8b-code-$METHOD"}
LOGGER=${LOGGER:-'["console"]'}
PYTHON_BIN=${PYTHON_BIN:-python3}
mini_batch_size=2  # Prompt-equivalent minibatch, for both methods.
mean_rollout_n=8  # Average responses per input prompt across all rollout rounds.

case "$METHOD" in
    vigor)
        NNODES=${NNODES:-16}
        rollout_n=2
        method_args=(
            +trainer.use_variance_selection_ablation=True
            +trainer.num_refinement_iterations=4
            +trainer.selection_multiplier=1
        )
        ;;
    baseline)
        NNODES=${NNODES:-8}
        rollout_n=8
        method_args=(+trainer.use_variance_selection_ablation=False)
        ;;
    *)
        printf 'Unsupported METHOD: %s (expected vigor or baseline)\n' "$METHOD" >&2
        exit 2
        ;;
esac

train_files="['${DATA_ROOT}/train.parquet']"
test_files="['${DATA_ROOT}/test.parquet']"

exec "$PYTHON_BIN" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    trainer.val_before_train=True \
    +max_model_len=10240 \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=64 \
    data.max_prompt_length=2048 \
    data.max_response_length=8192 \
    data.filter_overlong_prompts=True \
    data.trust_remote_code=True \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    data.shuffle=True \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size="$mini_batch_size" \
    +actor_rollout_ref.actor.mean_rollout_n="$mean_rollout_n" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=10240 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
    actor_rollout_ref.rollout.max_num_batched_tokens=10240 \
    actor_rollout_ref.rollout.max_model_len=10240 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.n="$rollout_n" \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.n=4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    "${method_args[@]}" \
    trainer.logger="$LOGGER" \
    trainer.project_name=rl_select_code \
    trainer.experiment_name="qwen3-8b-code-lcb-v6-$METHOD" \
    trainer.n_gpus_per_node="$GPUS_PER_NODE" \
    trainer.nnodes="$NNODES" \
    trainer.save_freq=5 \
    trainer.test_freq=5 \
    trainer.default_local_dir="$OUTPUT_DIR" \
    trainer.total_epochs=31 \
    "$@"