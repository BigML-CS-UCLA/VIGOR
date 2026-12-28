# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Single Process Actor
"""

import logging
import os

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import DTensor

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.utils.attention_utils import index_first_axis, pad_input, rearrange, unpad_input
from verl.utils.device import get_device_id, get_device_name
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outputs_and_unpad, ulysses_pad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor
from verl.workers.config import ActorConfig

__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class DataParallelPPOActor(BasePPOActor):
    """FSDP DataParallel PPO Actor or Ref worker

    Args:
        config (ActorConfig): Actor config
        actor_module (nn.Module): Actor or ref module
        actor_optimizer (torch.optim.Optimizer, optional): Actor optimizer. Defaults to None.
    """

    def __init__(self, config: ActorConfig, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        role = "Ref" if actor_optimizer is None else "Actor"

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        if self.config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  # use torch compile by default
            else entropy_from_logits
        )
        self.device_name = get_device_name()

    def _forward_micro_batch(
        self, micro_batch, temperature, calculate_entropy=False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
        """
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            from verl.utils.model import extract_multi_modal_inputs

            multi_modal_inputs = extract_multi_modal_inputs(micro_batch["multi_modal_inputs"])

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
                    input_ids.unsqueeze(-1), attention_mask
                )  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = (
                        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)

                if "image_bound" in multi_modal_inputs:
                    from verl.utils.dataset.vision_utils import process_multi_modal_inputs_for_minicpmo

                    multi_modal_inputs = process_multi_modal_inputs_for_minicpmo(
                        input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs
                    )

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = hasattr(
                        getattr(self.actor_module, "module", self.actor_module).config, "vision_config"
                    )
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    inplace_backward = True
                    if calculate_entropy:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)
                        else:
                            entropy_rmpad = torch.utils.checkpoint.checkpoint(
                                self.compute_entropy_from_logits, logits_rmpad
                            )

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outputs_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outputs_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)
                        else:
                            entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)

            return entropy, log_probs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        if use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(
                    model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                )
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)

        if use_dynamic_bsz:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
            if calculate_entropy:
                entropys = restore_dynamic_batch(entropys, batch_idx_list)

        return log_probs, entropys

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error

        select_keys = [
            "responses",
            "response_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
        ]
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        # Include pre-computed IS weights if present in batch
        # Weights are computed centrally in trainer and added to batch when algorithm.rollout_is=True
        if "rollout_is_weights" in data.batch.keys():
            select_keys.append("rollout_is_weights")

        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        mini_batches = data.split(self.config.ppo_mini_batch_size)

        on_policy = len(mini_batches) == 1 and self.config.ppo_epochs == 1

        metrics = {}
        for _ in range(self.config.ppo_epochs):
            for batch_idx, mini_batch in enumerate(mini_batches):
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    )
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for micro_batch in micro_batches:
                    micro_batch = micro_batch.to(get_device_id())
                    micro_batch_metrics = {}
                    model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                    response_mask = model_inputs["response_mask"]
                    old_log_prob = model_inputs["old_log_probs"]
                    advantages = model_inputs["advantages"]

                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    if self.config.use_dynamic_bsz:
                        loss_scale_factor = response_mask.shape[0] / self.config.ppo_mini_batch_size
                    else:
                        loss_scale_factor = 1 / self.gradient_accumulation

                    # all return: (bsz, response_length)
                    calculate_entropy = False
                    if entropy_coeff != 0:
                        calculate_entropy = True
                    entropy, log_prob = self._forward_micro_batch(
                        model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                    )

                    # for fully_async_policy recipe
                    if hasattr(self.config, "use_rollout_log_probs") and self.config.use_rollout_log_probs:
                        old_log_prob = model_inputs["old_log_probs"]
                    else:
                        if on_policy:
                            old_log_prob = log_prob.detach()
                        else:
                            old_log_prob = model_inputs["old_log_probs"]

                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    # vanilla -> verl.trainer.ppo.core_algos.compute_policy_loss_vanilla

                    # Extract pre-computed rollout importance sampling weights if present
                    # Weights are computed centrally in trainer and added when algorithm.rollout_is=True
                    rollout_is_weights = model_inputs.get("rollout_is_weights", None)

                    # NOTE: Both mismatch diagnostic metrics (PPL, KL, etc.) and IS weight metrics
                    # are computed centrally in ray_trainer.py for consistency and efficiency.
                    # This ensures metrics are computed uniformly across all batches at the trainer level
                    # and avoids redundant computation across workers and micro-batches.

                    # gpg -> verl.trainer.ppo.core_algos.compute_policy_loss_gpg
                    # clip_cov -> verl.trainer.ppo.core_algos.compute_policy_loss_clip_cov
                    policy_loss_fn = get_policy_loss_fn(loss_mode)

                    # Compute policy loss (all functions return 4 values)
                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        loss_agg_mode=loss_agg_mode,
                        config=self.config,
                        rollout_is_weights=rollout_is_weights,
                    )

                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        # compute policy loss
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss

                    if self.config.use_kl_loss:
                        ref_log_prob = model_inputs["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(
                            logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type
                        )
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        micro_batch_metrics["actor/kl_loss"] = kl_loss.detach().item() * loss_scale_factor
                        micro_batch_metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = policy_loss * loss_scale_factor
                    else:
                        loss = policy_loss * loss_scale_factor
                    loss.backward()

                    micro_batch_metrics.update(
                        {
                            "actor/pg_loss": pg_loss.detach().item() * loss_scale_factor,
                            "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                            "actor/ppo_kl": ppo_kl.detach().item(),
                            "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                        }
                    )
                    append_to_dict(metrics, micro_batch_metrics)

                grad_norm = self._optimizer_step()
                mini_batch_metrics = {"actor/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, mini_batch_metrics)
        self.actor_optimizer.zero_grad()
        return metrics

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_v_proj_lora_gradients(self, data: DataProto):
        """为每个数据点计算最后一层 v_proj LoRA B 矩阵的梯度向量作为表示"""
        # make sure we are in training mode
        self.actor_module.train()
        
        # 清空之前可能残留的梯度
        self.actor_optimizer.zero_grad()

        temperature = data.meta_info["temperature"]

        # 选择所有需要的字段用于完整的损失计算
        select_keys = [
            "responses",
            "response_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
        ]
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        if "rollout_is_weights" in data.batch.keys():
            select_keys.append("rollout_is_weights")

        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        # 使用FSDP的summon_full_params来临时获取完整参数（256维而非64维分片）
        # 这样每个rank都能访问完整参数来计算梯度
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        
        # 先找到最后一层的 v_proj lora_B 参数（不需要summon，直接找参数对象）
        target_param = None
        target_param_name = None
        layer_params = {}
        
        for name, param in self.actor_module.named_parameters():
            if "self_attn" in name and "v_proj" in name and "lora_B" in name:
                import re
                match = re.search(r'layers\.(\d+)', name)
                if match:
                    layer_idx = int(match.group(1))
                    layer_params[layer_idx] = (name, param)
        
        if layer_params:
            max_layer_idx = max(layer_params.keys())
            target_param_name, target_param = layer_params[max_layer_idx]

        if target_param is None:
            # 如果没找到 LoRA 参数，返回空结果
            data.batch["v_proj_lora_b_gradients"] = None
            data.meta_info["v_proj_lora_b_param_name"] = None
            data.meta_info["error"] = "No v_proj LoRA B parameter found"
            return data
        
        # 确保目标参数需要梯度
        if not target_param.requires_grad:
            data.batch["v_proj_lora_b_gradients"] = None
            data.meta_info["v_proj_lora_b_param_name"] = target_param_name
            data.meta_info["error"] = f"Target parameter {target_param_name} does not require grad"
            return data

        # 为每个样本计算梯度
        all_gradients = []
        
        # 分割为 micro batches
        if self.config.use_dynamic_bsz:
            max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
            micro_batches, _ = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batch_size = self.config.ppo_micro_batch_size_per_gpu
            micro_batches = data.split(micro_batch_size)
        
        # 直接使用分片参数计算梯度（每个rank的参数是64维分片）
        # ONE_TO_ALL dispatch保证所有rank处理相同的160个样本
        
        # 使用 FSDP 的 no_sync 上下文管理器来防止参数在多次 backward 之间被释放
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        
        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            batch_size = micro_batch.batch["responses"].shape[0]
            
            # 构建整个 micro_batch 的模型输入
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            
            entropy_coeff = self.config.entropy_coeff
            loss_agg_mode = self.config.loss_agg_mode
            
            # 改为每个样本单独前向传播和反向传播，避免 FSDP 参数管理问题
            for sample_idx in range(batch_size):
                # 清零梯度
                self.actor_optimizer.zero_grad()
                
                # 提取单个样本的输入
                sample_inputs = {}
                for key, value in model_inputs.items():
                    if isinstance(value, torch.Tensor):
                        sample_inputs[key] = value[sample_idx:sample_idx+1]
                    else:
                        # 处理 non_tensor_batch (如 multi_modal_inputs)
                        sample_inputs[key] = value
                
                # 单独前向传播这个样本
                calculate_entropy = (entropy_coeff != 0)
                entropy, log_prob = self._forward_micro_batch(
                    sample_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                )
                
                # 计算这个样本的损失
                sample_response_mask = sample_inputs["response_mask"]
                sample_old_log_prob = sample_inputs.get("old_log_probs")
                sample_advantages = sample_inputs.get("advantages")
                
                if sample_old_log_prob is not None and sample_advantages is not None:
                    # 使用 PPO 损失
                    sample_rollout_is_weights = sample_inputs.get("rollout_is_weights", None)
                    
                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    policy_loss_fn = get_policy_loss_fn(loss_mode)
                    
                    pg_loss, _, _, _ = policy_loss_fn(
                        old_log_prob=sample_old_log_prob,
                        log_prob=log_prob,
                        advantages=sample_advantages,
                        response_mask=sample_response_mask,
                        loss_agg_mode=loss_agg_mode,
                        config=self.config,
                        rollout_is_weights=sample_rollout_is_weights,
                    )
                    
                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=sample_response_mask, loss_agg_mode=loss_agg_mode)
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss
                    
                    if self.config.use_kl_loss:
                        sample_ref_log_prob = sample_inputs.get("ref_log_prob")
                        if sample_ref_log_prob is not None:
                            kld = kl_penalty(
                                logprob=log_prob, ref_logprob=sample_ref_log_prob, kl_penalty=self.config.kl_loss_type
                            )
                            kl_loss = agg_loss(loss_mat=kld, loss_mask=sample_response_mask, loss_agg_mode=loss_agg_mode)
                            policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                    
                    sample_loss = policy_loss
                else:
                    # 如果没有 old_log_probs 和 advantages，使用简单的损失
                    masked_log_prob = log_prob * sample_response_mask
                    sample_loss = -masked_log_prob.sum() / (sample_response_mask.sum() + 1e-10)
                
                # 使用 backward() + .grad 访问梯度（FSDP 兼容）
                # 反向传播会触发 FSDP 的 backward hook，正确管理参数生命周期
                sample_loss.backward()
                
                # 立即访问并复制梯度（在 FSDP 清理参数前）
                if target_param.grad is not None:
                    grad = target_param.grad.detach().clone().cpu()
                    grad_vector = grad.flatten()
                    all_gradients.append(grad_vector)
                else:
                    # 参数不在计算图中，使用零向量
                    grad_shape = target_param.shape
                    zero_grad = torch.zeros(grad_shape).flatten().cpu()
                    all_gradients.append(zero_grad)

        # 将所有梯度堆叠成矩阵 (num_samples, grad_dim)
        if all_gradients:
            gradient_matrix = torch.stack(all_gradients, dim=0)  # (num_samples, grad_dim)
        else:
            gradient_matrix = None

        # 在原始 data 的 batch 中添加梯度张量
        data.batch["v_proj_lora_b_gradients"] = gradient_matrix
        
        # 在 meta_info 中添加额外信息
        data.meta_info["v_proj_lora_b_param_name"] = target_param_name
        data.meta_info["num_samples"] = len(all_gradients)
        
        if gradient_matrix is not None:
            data.meta_info["gradient_shape"] = list(gradient_matrix.shape)
            data.meta_info["original_param_shape"] = list(target_param.shape)
        
        # 最后清空梯度，避免影响后续训练
        self.actor_optimizer.zero_grad()
        
        return data
    
    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_v_proj_lora_gradients_batchwise(self, data: DataProto):
        """为每个数据点计算最后一层 v_proj LoRA B 矩阵的梯度向量（经过优化的批量版）"""
        self.actor_module.train()
        self.actor_optimizer.zero_grad()

        # 1. 寻找目标模块 (LoRA B)
        target_module = None
        target_param_name = None
        layer_params = {}
        
        # 遍历 named_modules 而不是 named_parameters 来获取层对象用于注册 hook
        for name, module in self.actor_module.named_modules():
            if "self_attn" in name and "v_proj" in name and "lora_B" in name:
                import re
                match = re.search(r'layers\.(\d+)', name)
                if match:
                    layer_idx = int(match.group(1))
                    layer_params[layer_idx] = (name, module)
        
        if layer_params:
            max_layer_idx = max(layer_params.keys())
            target_param_name, target_module = layer_params[max_layer_idx]

        if target_module is None:
            data.meta_info["error"] = "No v_proj LoRA B module found"
            return data

        # 2. 定义并注册 Hooks 来捕获中间变量
        # 使用字典存储捕获的 tensor，key 为 'input' 和 'grad_output'
        captured_data = {}

        def forward_hook(module, input, output):
            # input 是 tuple，通常 (tensor, )，我们需要 detach 防止内存泄漏
            inp = input[0].detach()
            captured_data['input'] = inp
            # 记录原始形状用于调试
            captured_data['input_shape'] = inp.shape

        def backward_hook(module, grad_input, grad_output):
            # grad_output 是 tuple (tensor, )
            g_out = grad_output[0].detach()
            captured_data['grad_output'] = g_out
            captured_data['grad_output_shape'] = g_out.shape

        # 注册 hooks
        handle_fwd = target_module.register_forward_hook(forward_hook)
        handle_bwd = target_module.register_full_backward_hook(backward_hook)

        # 准备数据选择
        select_keys = ["responses", "response_mask", "input_ids", "attention_mask", 
                       "position_ids", "old_log_probs", "advantages"]
        if self.config.use_kl_loss: select_keys.append("ref_log_prob")
        if "rollout_is_weights" in data.batch.keys(): select_keys.append("rollout_is_weights")
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []
        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        all_gradients = []
        temperature = data.meta_info["temperature"]

        # Micro-batch 分割
        if self.config.use_dynamic_bsz:
            max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
            micro_batches, _ = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(self.config.ppo_micro_batch_size_per_gpu)

        try:
            for micro_batch in micro_batches:
                micro_batch = micro_batch.to(get_device_id())
                captured_data.clear() # 清空上一轮 hook 数据
                self.actor_optimizer.zero_grad()
                
                # 记录原始批次大小和 attention_mask（用于 remove_padding 情况）
                original_batch_size = micro_batch.batch["responses"].shape[0]
                attention_mask = micro_batch.batch.get("attention_mask", None)

                # --- 3. 批量前向传播 (One Pass) ---
                # 构建输入
                model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                
                # Forward (会触发 forward_hook)
                entropy_coeff = self.config.entropy_coeff
                # self.use_remove_padding = False
                entropy, log_prob = self._forward_micro_batch(
                    model_inputs, temperature=temperature, calculate_entropy=(entropy_coeff != 0)
                )

                # --- 4. 批量 Loss 计算 ---
                # 注意：这里我们需要一个标量 Loss 来进行 backward，
                # 但我们需要确保这个 Loss 是 batch 中所有样本 Loss 的和（或均值）。
                # 标准的 backward 会将梯度传播回每一层。
                
                response_mask = model_inputs["response_mask"]
                old_log_probs = model_inputs.get("old_log_probs")
                advantages = model_inputs.get("advantages")

                if old_log_probs is not None and advantages is not None:
                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    policy_loss_fn = get_policy_loss_fn(loss_mode)
                    
                    # 计算 PPO Loss (通常返回 batch 维度的 loss 向量或标量，这里我们需要确保它包含所有样本的信息)
                    pg_loss, _, _, _ = policy_loss_fn(
                        old_log_prob=old_log_probs,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        loss_agg_mode=self.config.loss_agg_mode, # 确保这里没有 reduce 为 mean 导致梯度极小，不过即使 mean 也可以
                        config=self.config,
                        rollout_is_weights=model_inputs.get("rollout_is_weights", None),
                    )

                    # 组合各项 Loss
                    total_loss = pg_loss
                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(entropy, response_mask, self.config.loss_agg_mode)
                        total_loss = total_loss - entropy_loss * entropy_coeff
                    
                    if self.config.use_kl_loss:
                        ref_log_prob = model_inputs.get("ref_log_prob")
                        if ref_log_prob is not None:
                            kld = kl_penalty(
                                logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type
                            )
                            kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=self.config.loss_agg_mode)
                            total_loss = total_loss + kl_loss * self.config.kl_loss_coef

                    # 确保 loss 是标量用于 backward (通常是 .sum() 或 .mean())
                    if total_loss.dim() > 0:
                        loss_to_backward = total_loss.sum()
                    else:
                        loss_to_backward = total_loss
                else:
                    # Fallback loss
                    masked_log_prob = log_prob * response_mask
                    loss_to_backward = -masked_log_prob.sum()

                # --- 5. 批量反向传播 (One Pass) ---
                # 这会触发 backward_hook，捕获 grad_output
                loss_to_backward.backward()

                # --- 6. 计算 Per-Sample Gradients ---
                if 'input' in captured_data and 'grad_output' in captured_data:
                    # Inputs: [Batch, Seq_Len, In_Dim]
                    # Grad_Outputs: [Batch, Seq_Len, Out_Dim]
                    inp = captured_data['input']
                    g_out = captured_data['grad_output']
                    
                    # DEBUG: 记录 input 和 grad_output 的形状
                    # if 'debug_inp_shapes' not in data.meta_info:
                    #     data.meta_info['debug_inp_shapes'] = []
                    #     data.meta_info['debug_gout_shapes'] = []
                    #     data.meta_info['debug_use_remove_padding'] = self.use_remove_padding
                    #     data.meta_info['debug_original_batch_sizes'] = []
                    # data.meta_info['debug_inp_shapes'].append(list(inp.shape))
                    # data.meta_info['debug_gout_shapes'].append(list(g_out.shape))
                    # data.meta_info['debug_original_batch_sizes'].append(original_batch_size)
                    
                    # 处理 use_remove_padding 的情况
                    if self.use_remove_padding and inp.shape[0] == 1:
                        # 当使用 remove_padding 时，inp shape 是 [1, total_nnz, hidden_dim]
                        # 需要根据 attention_mask 将其重建为 [batch, seq_len, hidden_dim]
                        from verl.utils.attention_utils import pad_input, rearrange
                        
                        # 首先需要找到 unpad 时使用的 indices
                        # 重新计算 indices 和 cu_seqlens
                        input_ids = model_inputs["input_ids"]
                        batch_size, seqlen = input_ids.shape
                        from verl.utils.attention_utils import unpad_input
                        _, indices, cu_seqlens, *_ = unpad_input(
                            input_ids.unsqueeze(-1), attention_mask
                        )
                        
                        # 使用 pad_input 恢复原始形状
                        # inp: [1, total_nnz, hidden_dim] -> squeeze -> [total_nnz, hidden_dim]
                        inp_restored = pad_input(
                            hidden_states=inp.squeeze(0),
                            indices=indices,
                            batch=batch_size,
                            seqlen=seqlen,
                        )  # [batch, seqlen, hidden_dim]
                        
                        g_out_restored = pad_input(
                            hidden_states=g_out.squeeze(0),
                            indices=indices,
                            batch=batch_size,
                            seqlen=seqlen,
                        )  # [batch, seqlen, hidden_dim]
                        
                        # 使用恢复后的张量计算梯度
                        per_sample_grads = torch.einsum("bso,bsi->boi", g_out_restored, inp_restored)
                    else:
                        # 标准情况：直接使用 einsum
                        # b=batch, s=sequence, i=input_dim, o=output_dim
                        # 结果: [Batch, Out_Dim, In_Dim] -> 对应 LoRA B 的形状
                        per_sample_grads = torch.einsum("bso,bsi->boi", g_out, inp)
                    
                    # 移至 CPU 并 Flatten
                    # [Batch, Out_Dim * In_Dim]
                    grads_flat = per_sample_grads.flatten(start_dim=1).cpu()
                    all_gradients.append(grads_flat)
                else:
                    # 异常处理：如果没有捕获到（可能是 requires_grad=False 或计算图中断）
                    bs = original_batch_size
                    param_size = target_module.weight.numel() # LoRA B 应该是 Linear
                    all_gradients.append(torch.zeros(bs, param_size))

        finally:
            # 清理 Hooks，防止内存泄漏或影响后续训练
            handle_fwd.remove()
            handle_bwd.remove()

        # 堆叠结果
        if all_gradients:
            gradient_matrix = torch.cat(all_gradients, dim=0) # (Total_Samples, Grad_Dim)
        else:
            gradient_matrix = None

        # DEBUG: 记录 all_gradients 的详细信息
        # data.meta_info["debug_all_gradients_length"] = len(all_gradients)
        # data.meta_info["debug_all_gradients_shapes"] = [list(g.shape) for g in all_gradients]
        # data.meta_info["debug_expected_batch_size"] = len(data)
        # if gradient_matrix is not None:
        #     data.meta_info["debug_gradient_matrix_shape"] = list(gradient_matrix.shape)
        
        # 暂时注释掉赋值，避免 batch size 不匹配错误
        data.batch["v_proj_lora_b_gradients"] = gradient_matrix
        data.meta_info["v_proj_lora_b_param_name"] = target_param_name
        data.meta_info["num_samples"] = gradient_matrix.shape[0] if gradient_matrix is not None else 0
        
        self.actor_optimizer.zero_grad()
        # self.use_remove_padding = True  
        return data
