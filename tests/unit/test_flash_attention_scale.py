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

import sys
import types
from contextlib import nullcontext

import pytest
import torch

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import (
    ParallelSelfAttention,
    _get_attention_scaling,
    _get_softmax_scale,
)
from megatron.neox_arguments import NeoXArgs
from megatron.neox_arguments import arguments as neox_arguments

HIDDEN_SIZE = 64
SEQ_LENGTH = 8
DOCUMENT_BOUNDARIES = (0, 3, SEQ_LENGTH)
MUP = dict(parameterization="mup", mup_base_hidden_size=32)
CONFIGS = {
    "sp": {},
    "sp-layer-scaling": dict(apply_query_key_layer_scaling=True),
    "mup": MUP,
    "mup-attn-temp": dict(MUP, mup_attn_temp=0.5),
    "mup-gqa": dict(MUP, num_kv_heads=2, mup_attn_temp=2.0),
    "mup-layer-scaling": dict(
        MUP, apply_query_key_layer_scaling=True, mup_attn_temp=0.5
    ),
    "completep": dict(MUP, parameterization="completep", mup_base_num_layers=2),
}
BACKENDS = [
    pytest.param("reference", marks=pytest.mark.cpu),
    pytest.param(
        "flash-attn",
        marks=[
            pytest.mark.unforked,
            pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
        ],
    ),
]


def _causal_mask(seq_length, device):
    return torch.ones(seq_length, seq_length, dtype=torch.bool, device=device).triu(1)


def _reference_flash_attn_func(
    q, k, v, dropout_p=0.0, softmax_scale=None, causal=False
):
    # flash_attn_func in PyTorch: [b, s, heads, head_dim] inputs, fewer K/V heads
    # under GQA, and q.shape[-1] ** -0.5 when softmax_scale is None.
    assert dropout_p == 0.0
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    k, v = (t.repeat_interleave(q.shape[2] // t.shape[2], dim=2) for t in (k, v))
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * softmax_scale
    if causal:
        scores = scores.masked_fill(_causal_mask(q.shape[1], q.device), -torch.inf)
    return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v)


def _reference_flash_attn_varlen_func(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, **kwargs
):
    # flash_attn_varlen_func in PyTorch: [tokens, heads, head_dim] inputs, where
    # each sequence attends within its own cu_seqlens span.
    assert torch.equal(cu_seqlens_q, cu_seqlens_k)
    bounds = cu_seqlens_q.tolist()
    return torch.cat(
        [
            _reference_flash_attn_func(
                q[start:end][None], k[start:end][None], v[start:end][None], **kwargs
            )[0]
            for start, end in zip(bounds[:-1], bounds[1:])
        ]
    )


def _setup_backend(monkeypatch, backend):
    """Return (device, precision, tolerance) for the Flash Attention backend."""
    if backend == "flash-attn":
        pytest.importorskip("flash_attn")
        return "cuda", "fp16", 1e-2

    interface = types.ModuleType("flash_attn.flash_attn_interface")
    interface.flash_attn_func = _reference_flash_attn_func
    interface.flash_attn_varlen_func = _reference_flash_attn_varlen_func
    triton = types.ModuleType("flash_attn.flash_attn_triton")
    triton.flash_attn_func = None  # ALiBi fallback for old flash-attn, unused here
    package = types.ModuleType("flash_attn")
    package.flash_attn_interface = interface
    package.flash_attn_triton = triton
    for module in (package, interface, triton):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return "cpu", "fp32", 1e-5


def _make_attention(monkeypatch, attention_type, precision, **updates):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    # Attention dropout is disabled, so no CUDA RNG stream is needed.
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    # Argument validation reads the installed flash-attn version.
    monkeypatch.setattr(neox_arguments, "version", lambda _: "2.6.3")
    args = NeoXArgs(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        precision=precision,
        num_layers=4,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=4,
        seq_length=SEQ_LENGTH,
        max_position_embeddings=SEQ_LENGTH,
        pos_emb="none",
        attention_config=[[[attention_type], "all"]],
        attention_dropout=0.0,
        **updates,
    )
    return ParallelSelfAttention(
        args,
        attention_mask_func=gpt2_attention_mask_func,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        # Layer 3, so apply_query_key_layer_scaling sets coeff to 3.
        layer_number=3,
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("config", CONFIGS.values(), ids=CONFIGS.keys())
@torch.no_grad()
def test_flash_attention_matches_global_attention(monkeypatch, backend, config):
    device, precision, tol = _setup_backend(monkeypatch, backend)
    torch.manual_seed(1234)
    global_attention = _make_attention(monkeypatch, "global", precision, **config)
    flash_attention = _make_attention(monkeypatch, "flash", precision, **config)
    flash_attention.load_state_dict(global_attention.state_dict())
    global_attention.to(device).eval()
    flash_attention.to(device)

    def global_output(x):
        return global_attention(x, _causal_mask(x.shape[0], device))[0]

    dtype = global_attention.dense.weight.dtype
    x = 4 * torch.randn(SEQ_LENGTH, 2, HIDDEN_SIZE, device=device, dtype=dtype)
    expected = global_output(x)
    # Training mode calls flash_attn_func and eval mode flash_attn_varlen_func.
    for training in (True, False):
        flash_attention.train(training)
        actual = flash_attention(x, None)[0]
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)

    # Packed documents call flash_attn_varlen_func with their boundaries.
    x = x[:, :1]
    spans = list(zip(DOCUMENT_BOUNDARIES[:-1], DOCUMENT_BOUNDARIES[1:]))
    actual = flash_attention(
        x,
        None,
        cu_seqlens=torch.tensor(DOCUMENT_BOUNDARIES, dtype=torch.int32, device=device),
        num_documents=torch.tensor(len(spans)),
        max_seqlen=torch.tensor(max(end - start for start, end in spans)),
    )[0]
    expected = torch.cat([global_output(x[start:end]) for start, end in spans])
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


@pytest.mark.cpu
@pytest.mark.parametrize("head_dim", [64, 80, 96, 128, 256])
@pytest.mark.parametrize("layer_number", [0, 1, 7, 47])
@pytest.mark.parametrize("apply_query_key_layer_scaling", [False, True])
def test_sp_softmax_scale_matches_flash_attn_default(
    head_dim, layer_number, apply_query_key_layer_scaling
):
    norm_factor, coeff = _get_attention_scaling(
        head_dim,
        layer_number,
        apply_query_key_layer_scaling,
        mup=False,
        mup_attn_temp=1.0,
    )
    # flash-attn uses head_dim ** -0.5 when softmax_scale is None and hands the
    # kernel a float32, so the kernel sees the same scale as before.
    scale = torch.tensor(_get_softmax_scale(norm_factor, coeff), dtype=torch.float32)
    assert scale == torch.tensor(head_dim**-0.5, dtype=torch.float32)


@pytest.mark.cpu
@pytest.mark.parametrize("mup_attn_temp", [1.0, 0.5, 2.0])
@pytest.mark.parametrize("apply_query_key_layer_scaling", [False, True])
def test_mup_softmax_scale_is_inverse_head_dim_over_temperature(
    mup_attn_temp, apply_query_key_layer_scaling
):
    norm_factor, coeff = _get_attention_scaling(
        128,
        5,
        apply_query_key_layer_scaling,
        mup=True,
        mup_attn_temp=mup_attn_temp,
    )
    assert _get_softmax_scale(norm_factor, coeff) == pytest.approx(
        1 / (128 * mup_attn_temp)
    )


@pytest.mark.cpu
@pytest.mark.parametrize(
    "updates, expected_error",
    [
        (
            dict(attention_config=[[["local"], "all"]]),
            "supports global and flash attention only.*local",
        ),
        (dict(te_mha=True), "does not support Transformer Engine attention"),
    ],
)
def test_parameterization_rejects_other_attention(monkeypatch, updates, expected_error):
    monkeypatch.setattr(neox_arguments, "version", lambda _: "2.6.3")
    with pytest.raises(ValueError, match=expected_error):
        NeoXArgs(
            global_num_gpus=1,
            train_micro_batch_size_per_gpu=1,
            num_layers=2,
            hidden_size=HIDDEN_SIZE,
            num_attention_heads=4,
            max_position_embeddings=SEQ_LENGTH,
            **MUP,
            **updates,
        )
