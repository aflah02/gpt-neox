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

from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.qk_clip import apply_qk_clip
from megatron.model.transformer import ParallelSelfAttention
from megatron.neox_arguments import NeoXArgs
from tests.unit.test_qk_layernorm import _spawn_two_ranks

pytestmark = pytest.mark.cpu


def _args(**overrides):
    args = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=3,
        hidden_size=8,
        num_attention_heads=2,
        seq_length=2,
        max_position_embeddings=2,
        attention_dropout=0.0,
        apply_query_key_layer_scaling=True,
    )
    args.update(overrides)
    return NeoXArgs(**args)


@pytest.mark.parametrize("threshold", [0, -1.0, float("inf"), float("nan"), True])
def test_threshold_must_be_positive_and_finite(threshold):
    with pytest.raises(ValueError, match="qk_clip_threshold"):
        _args(qk_clip_threshold=threshold)


@pytest.mark.parametrize(
    "options",
    [
        dict(attention_config=[[["flash"], "all"]]),
        dict(attention_config=[[["global", "global", "mamba"], 1]]),
        dict(te_mha=True),
        dict(te_fp8_mha=True),
        dict(num_kv_heads=1),
        dict(use_qk_norm=True),
        dict(zero_optimization={"stage": 3}),
    ],
)
def test_requires_standard_mha(options):
    with pytest.raises(ValueError, match="qk_clip_threshold"):
        _args(qk_clip_threshold=100.0, **options)


def _attention(**kwargs):
    return ParallelSelfAttention(
        _args(**kwargs),
        attention_mask_func=gpt2_attention_mask_func,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=2,
    )


@pytest.fixture
def cpu_attention(monkeypatch):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    return _attention


def test_tracking_preserves_forward_backward_and_checkpoint_keys(cpu_attention):
    plain = cpu_attention()
    clipped = cpu_attention(qk_clip_threshold=0.01, num_kv_heads=2)
    clipped.load_state_dict(plain.state_dict())
    x = torch.randn(2, 2, 8, requires_grad=True)
    mask = torch.ones(2, 2, dtype=torch.bool).triu(1)
    expected, _ = plain(x, mask)
    actual = checkpoint(lambda h: clipped(h, mask)[0], x, use_reentrant=True)
    maxima = clipped.scale_mask_softmax.max_logits.clone()
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    expected.sum().backward()
    for p, q in zip(plain.parameters(), clipped.parameters()):
        torch.testing.assert_close(p.grad, q.grad)
    assert plain.scale_mask_softmax.max_logits is None
    assert not clipped.scale_mask_softmax.max_logits.requires_grad
    torch.testing.assert_close(clipped.scale_mask_softmax.max_logits, maxima)
    assert plain.state_dict().keys() == clipped.state_dict().keys()


@pytest.mark.parametrize("bias", ["all", "none"])
def test_clip_accumulated_logits_after_update(cpu_attention, bias):
    layer = cpu_attention(qk_clip_threshold=4, use_bias_in_attn_linear=bias)
    softmax = layer.scale_mask_softmax
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
    mask = torch.ones(2, 2, dtype=torch.bool).triu(1)
    # Layer scaling multiplies scores by two. The masked future token and
    # large negative logits must not trigger clipping in the second head.
    scores = torch.tensor([[[[8.0, 50.0], [1.0, 0.0]], [[-70.0, 99.0], [1.0, -2.0]]]])
    softmax(scores.clone(), mask)
    softmax(torch.ones_like(scores) * 2, mask)
    layer.eval()
    softmax(scores * 10, mask)
    layer.train()
    torch.testing.assert_close(softmax.max_logits, torch.tensor([16.0, 4.0]))

    for p in layer.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    expected = {name: p.detach().clone() for name, p in layer.named_parameters()}
    for name, param in expected.items():
        if name.startswith("query_key_value."):
            param[:8] *= 0.5  # Head 0's Q and K rows, each of width 4.
    apply_qk_clip(layer, optimizer, 4, step_applied=True)
    assert softmax.max_logits is None
    for name, p in layer.named_parameters():
        torch.testing.assert_close(p, expected[name], rtol=0, atol=0)


def test_skipped_step_discards_statistics(cpu_attention):
    layer = cpu_attention(qk_clip_threshold=1.0)
    before = layer.query_key_value.weight.detach().clone()
    layer.scale_mask_softmax(torch.full((1, 2, 2, 2), 50.0), None)
    apply_qk_clip(layer, None, 1.0, step_applied=False)
    layer.scale_mask_softmax(torch.full((1, 2, 2, 2), -50.0), None)
    apply_qk_clip(layer, None, 1.0, step_applied=True)
    torch.testing.assert_close(layer.query_key_value.weight, before)


@pytest.mark.parametrize("flat", [False, True])
def test_fp16_master_weights_retain_precision(cpu_attention, flat):
    layer = cpu_attention(qk_clip_threshold=1.0).half()
    params = list(layer.query_key_value.parameters())
    masters = [torch.full_like(p, 1.0001, dtype=torch.float32) for p in params]
    with torch.no_grad():
        for p, master in zip(params, masters):
            p.copy_(master)
    optimizer = SimpleNamespace(fp16_groups=[params])
    if flat:
        optimizer.fp32_groups_flat = [torch.cat([m.flatten() for m in masters])]
    else:
        optimizer.fp32_groups = [masters]
    layer.scale_mask_softmax(torch.tensor([[[[0.0]], [[2.0]]]]), None)
    apply_qk_clip(layer, optimizer, 1.0, step_applied=True)
    expected = [torch.full_like(m, 1.0001) for m in masters]
    for p, target in zip(params, expected):
        target[12:20] *= 0.5
        torch.testing.assert_close(p, target.half())
    if flat:
        torch.testing.assert_close(
            optimizer.fp32_groups_flat[0], torch.cat([m.flatten() for m in expected])
        )
    else:
        torch.testing.assert_close(optimizer.fp32_groups[0], expected)


def _check_data_parallel_max(rank, world_size, store_path):
    dist.init_process_group(
        "gloo",
        store=dist.FileStore(str(store_path), world_size),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        mpu.initialize_model_parallel(1)
        layer = _attention(qk_clip_threshold=1.0)
        weight = layer.query_key_value.weight
        before = weight.detach().clone()
        scores = torch.zeros(1, 2, 1, 1)
        scores[0, rank] = 2 if rank == 0 else 8
        layer.scale_mask_softmax(scores, None)
        apply_qk_clip(layer, None, 1.0, step_applied=True)
        before[:8] *= 0.5
        before[12:20] *= 0.25
        torch.testing.assert_close(weight, before)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


def test_maximum_is_shared_across_data_parallel_replicas(tmp_path):
    _spawn_two_ranks(_check_data_parallel_max, tmp_path)
