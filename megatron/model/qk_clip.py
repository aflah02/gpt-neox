# Copyright (c) 2026, EleutherAI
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

"""Post-update QK-Clip for standard multi-head attention (Kimi K2, §2)."""

import torch
import torch.distributed as dist
from deepspeed.utils import safe_get_full_fp32_param, safe_set_full_fp32_param

from megatron import mpu
from megatron.model.transformer import ParallelSelfAttention


def _fp16_master_params(optimizer):
    """Non-ZeRO FP16 wrappers store FP32 copies outside the ZeRO accessors."""
    masters = {}
    for i, group in enumerate(getattr(optimizer, "fp16_groups", ())):
        if hasattr(optimizer, "fp32_groups_flat"):
            flat = optimizer.fp32_groups_flat[i]
            copies = flat.split([p.numel() for p in group])
        else:
            copies = optimizer.fp32_groups[i]
        masters.update((p, master.view_as(p)) for p, master in zip(group, copies))
    return masters


def _scale_qk(param, scale, masters):
    if param is None or not param.requires_grad:
        return

    # Update the optimizer's authoritative weights before casting to the model
    # dtype. Rounding the model back into FP32 would lose optimizer precision.
    master = safe_get_full_fp32_param(param)  # BF16 or ZeRO stages 1 and 2
    target = master if master is not None else masters.get(param, param)

    # NeoX packs both weight and bias as [local head, Q/K/V, head dim, ...].
    target.view(scale.numel(), 3, -1)[:, :2].mul_(scale[:, None, None])
    if master is not None:
        safe_set_full_fp32_param(param, master)
    if target is not param:
        param.copy_(target)


@torch.no_grad()
def apply_qk_clip(model, optimizer, threshold, *, step_applied):
    """Consume all microbatch maxima once, including on skipped updates."""
    projections = []
    maxima = []
    for layer in model.modules():
        if isinstance(layer, ParallelSelfAttention):
            softmax = layer.scale_mask_softmax
            if softmax.max_logits is not None:
                projections.append(layer.query_key_value)
                maxima.append(softmax.max_logits)
                softmax.max_logits = None

    if not step_applied or not maxima:
        return

    # Tensor-parallel ranks own different heads and pipeline stages own
    # different layers. Only data-parallel replicas share these projections.
    maxima = torch.stack(maxima)
    if dist.is_initialized() and mpu.get_data_parallel_world_size() > 1:
        dist.all_reduce(
            maxima, op=dist.ReduceOp.MAX, group=mpu.get_data_parallel_group()
        )

    # Avoid gathering FP32 parameters for layers that need no clipping.
    exceeds = maxima > threshold
    active = exceeds.any(dim=1).nonzero().flatten().tolist()
    if not active:
        return
    masters = _fp16_master_params(optimizer)
    scales = torch.where(exceeds, threshold / maxima, 1.0).sqrt()
    for i in active:
        _scale_qk(projections[i].weight, scales[i], masters)
        _scale_qk(projections[i].bias, scales[i], masters)
