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

"""Multi-latent attention (multi_latent_attention), checked against a reference
written from DeepSeek-V2's Hugging Face modeling code."""

import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron import mpu
from megatron.logging import _transformer_flops_per_iteration
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import ParallelSelfAttention
from megatron.model.utils import mark_norms_for_sequence_parallel_grad_sync
from megatron.neox_arguments import NeoXArgs
from megatron.neox_arguments.arguments import _validate_mla_args
from tests.unit.test_qk_layernorm import _spawn_two_ranks, _tp_rank
from tools.ckpts.convert_neox_to_hf import create_config

pytestmark = pytest.mark.cpu

SEQ_LENGTH = 6
BATCH = 2
HIDDEN_SIZE = 32
NUM_HEADS = 4
MLA = dict(
    multi_latent_attention=True,
    q_lora_rank=16,
    kv_lora_rank=8,
    qk_head_dim=8,
    qk_pos_emb_head_dim=4,
    v_head_dim=6,  # Unlike the query/key heads, to catch a mixed-up width.
    use_bias_in_attn_linear="none",
)
ROTARY_BASE = 10000


def assert_close(actual, expected, rtol=1.0e-5, atol=1.0e-5):
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------


def validate_mla_args(**overrides):
    args = dict(
        multi_latent_attention=True,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_head_dim=128,
        qk_pos_emb_head_dim=64,
        v_head_dim=128,
        num_attention_heads=128,
        num_kv_heads=None,
        head_dim=None,
        model_parallel_size=8,
        pos_emb="rotary",
        rotary_pct=1.0,
        rotary_proportional=False,
        rope_fusion=False,
        use_qk_norm=False,
        use_v_norm=False,
        use_bias_in_attn_linear="none",
    )
    args.update(overrides)
    _validate_mla_args(**args)


@pytest.mark.parametrize(
    "overrides",
    [
        {},  # DeepSeek-V3
        {"q_lora_rank": None, "num_attention_heads": 16, "model_parallel_size": 2},
        {"num_kv_heads": 128},
        # Nothing to check without MLA.
        {"multi_latent_attention": False, "head_dim": 64, "pos_emb": "alibi"},
    ],
)
def test_mla_validation_accepts(overrides):
    validate_mla_args(**overrides)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"kv_lora_rank": 0}, "kv_lora_rank > 0"),
        ({"v_head_dim": None}, "v_head_dim > 0"),
        ({"q_lora_rank": 0}, "q_lora_rank must be greater than zero"),
        ({"qk_pos_emb_head_dim": 63}, "must be even"),
        ({"head_dim": 192}, "head_dim is not used"),
        ({"num_kv_heads": 8}, "num_kv_heads"),
        ({"te_mha": True}, "te_mha"),
        ({"use_qk_norm": True}, "use_qk_norm"),
        ({"use_v_norm": True}, "use_v_norm"),
        ({"use_bias_in_attn_linear": "all"}, "use_bias_in_attn_linear='none'"),
        ({"use_bias_in_attn_linear": "qkv"}, "use_bias_in_attn_linear='none'"),
        ({"pos_emb": "alibi"}, "pos_emb: rotary"),
        ({"rotary_pct": 0.5}, "rotary_pct: 1"),
        ({"rotary_proportional": True}, "rotary_proportional"),
        ({"rope_fusion": True}, "rope_fusion"),
        ({"q_lora_rank": 1532}, r"q_lora_rank \(1532\)"),
        ({"kv_lora_rank": 510}, r"kv_lora_rank \+ qk_pos_emb_head_dim \(574\)"),
    ],
)
def test_mla_validation_rejects(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_mla_args(**overrides)


def _neox_args(**overrides):
    args = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=NUM_HEADS,
        seq_length=SEQ_LENGTH,
        max_position_embeddings=SEQ_LENGTH,
        pos_emb="rotary",
        rotary_emb_base=ROTARY_BASE,
        norm="rmsnorm",
        rms_norm_epsilon=1.0e-6,
        attention_dropout=0.0,
        **MLA,
    )
    args.update(overrides)
    return NeoXArgs(**args)


def test_neox_args_validate_mla():
    # MLA head widths need not divide hidden_size.
    args = _neox_args(hidden_size=36)
    assert args.multi_latent_attention
    with pytest.raises(ValueError, match="use_bias_in_attn_linear='none'"):
        _neox_args(use_bias_in_attn_linear="all")
    with pytest.raises(ValueError, match="num_kv_heads"):
        _neox_args(num_kv_heads=2)


def test_hf_export_rejects_mla():
    with pytest.raises(NotImplementedError, match="multi_latent_attention"):
        create_config(
            {
                "multi-latent-attention": True,
                "num-attention-heads": 4,
                "hidden-size": 32,
            },
            architecture="llama",
        )


# ---------------------------------------------------------------------------
# Reference implementation (DeepSeek-V2's modeling code, written out)
# ---------------------------------------------------------------------------


def _full_weights(attention):
    """The layer's weights by role, as full (unsharded) tensors."""
    weights = {
        "kv_down": attention.linear_kv_down_proj.weight,
        "kv_norm": attention.kv_layernorm.scale,
        "kv_up": attention.linear_kv_up_proj.weight,
        "dense": attention.dense.weight,
    }
    if attention.q_lora_rank is None:
        weights["q"] = attention.linear_q_proj.weight
    else:
        weights["q_down"] = attention.linear_q_down_proj.weight
        weights["q_norm"] = attention.q_layernorm.scale
        weights["q_up"] = attention.linear_q_up_proj.weight
    return weights


def _rms_norm(x, scale, eps=1.0e-6):
    return scale * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _reference_rope(x, positions, base=ROTARY_BASE):
    """DeepSeek-V2's apply_rotary_pos_emb on x [s, b, heads, d]."""
    d = x.shape[-1]
    inv_freq = 1.0 / (base ** (torch.arange(0, d, 2).float() / d))
    freqs = torch.outer(positions.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)[:, None, None, :]
    # DeepSeek's checkpoints interleave each rotary pair.
    x = x.unflatten(-1, (d // 2, 2)).transpose(-1, -2).flatten(-2)
    x1, x2 = x.chunk(2, dim=-1)
    return x * emb.cos() + torch.cat((-x2, x1), dim=-1) * emb.sin()


def _reference_mla(w, x, cfg, positions=None):
    """Causal MLA over x [s, b, h] with full weights w; returns [s, b, h]."""
    s, b, _ = x.shape
    n, qk, pe, v = (
        NUM_HEADS,
        cfg["qk_head_dim"],
        cfg["qk_pos_emb_head_dim"],
        cfg["v_head_dim"],
    )
    positions = torch.arange(s) if positions is None else positions

    if "q" in w:
        q = x @ w["q"].T
    else:
        q = _rms_norm(x @ w["q_down"].T, w["q_norm"]) @ w["q_up"].T
    q_nope, q_pe = q.view(s, b, n, qk + pe).split([qk, pe], dim=-1)

    compressed, k_pe = (x @ w["kv_down"].T).split([cfg["kv_lora_rank"], pe], dim=-1)
    kv = _rms_norm(compressed, w["kv_norm"]) @ w["kv_up"].T
    k_nope, value = kv.view(s, b, n, qk + v).split([qk, v], dim=-1)

    q_pe = _reference_rope(q_pe, positions)
    k_pe = _reference_rope(k_pe.unsqueeze(2), positions).expand(-1, -1, n, -1)
    query = torch.cat((q_nope, q_pe), dim=-1)
    key = torch.cat((k_nope, k_pe), dim=-1)

    scores = torch.einsum("sbnd,tbnd->bnst", query, key) / math.sqrt(qk + pe)
    causal = torch.ones(s, s, dtype=torch.bool).triu(1)
    probs = scores.masked_fill(causal, float("-inf")).softmax(-1)
    context = torch.einsum("bnst,tbnd->sbnd", probs, value).reshape(s, b, n * v)
    return context @ w["dense"].T


# ---------------------------------------------------------------------------
# ParallelSelfAttention
# ---------------------------------------------------------------------------


def _make_attention(monkeypatch, use_cache=False, **overrides):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    # Attention dropout is disabled, so the CPU test needs no CUDA RNG stream.
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    args = _neox_args(**overrides)
    torch.manual_seed(1234)
    attention = ParallelSelfAttention(
        args,
        attention_mask_func=gpt2_attention_mask_func,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=0,
        rotary=True,
        use_cache=use_cache,
    )
    with torch.no_grad():
        # Non-trivial latent norm weights, so a skipped norm is caught.
        for norm in (attention.kv_layernorm, getattr(attention, "q_layernorm", None)):
            if norm is not None:
                norm.scale.copy_(torch.linspace(0.5, 1.5, norm.scale.numel()))
    return attention.eval()


def _causal_mask(length):
    return torch.ones(length, length, dtype=torch.bool).triu(1)


@pytest.mark.parametrize("q_lora_rank", [16, None], ids=["q-latent", "q-direct"])
def test_mla_matches_reference(monkeypatch, q_lora_rank):
    attention = _make_attention(monkeypatch, q_lora_rank=q_lora_rank)
    cfg = {**MLA, "q_lora_rank": q_lora_rank}

    expected_shapes = {
        "linear_kv_down_proj.weight": [8 + 4, HIDDEN_SIZE],
        "kv_layernorm.scale": [8],
        "linear_kv_up_proj.weight": [NUM_HEADS * (8 + 6), 8],
        "dense.weight": [HIDDEN_SIZE, NUM_HEADS * 6],
    }
    if q_lora_rank is None:
        expected_shapes["linear_q_proj.weight"] = [NUM_HEADS * 12, HIDDEN_SIZE]
    else:
        expected_shapes["linear_q_down_proj.weight"] = [16, HIDDEN_SIZE]
        expected_shapes["q_layernorm.scale"] = [16]
        expected_shapes["linear_q_up_proj.weight"] = [NUM_HEADS * 12, 16]
    shapes = {name: list(p.shape) for name, p in attention.named_parameters()}
    assert shapes == expected_shapes

    hidden_states = torch.randn(SEQ_LENGTH, BATCH, HIDDEN_SIZE, requires_grad=True)
    output, bias = attention(hidden_states, _causal_mask(SEQ_LENGTH))
    assert bias is None
    reference_input = hidden_states.detach().clone().requires_grad_()
    weights = {
        k: v.detach().clone().requires_grad_()
        for k, v in _full_weights(attention).items()
    }
    expected = _reference_mla(weights, reference_input, cfg)
    assert_close(output, expected)

    # Gradients too, for every weight and the input.
    coefficients = torch.randn_like(expected)
    (output * coefficients).sum().backward()
    (expected * coefficients).sum().backward()
    assert_close(hidden_states.grad, reference_input.grad)
    for name, parameter in _full_weights(attention).items():
        assert_close(parameter.grad, weights[name].grad)


@pytest.mark.parametrize("q_lora_rank", [16, None], ids=["q-latent", "q-direct"])
@torch.no_grad()
def test_mla_cached_decoding_caches_latents_and_matches_full_forward(
    monkeypatch, q_lora_rank
):
    attention = _make_attention(monkeypatch, use_cache=True, q_lora_rank=q_lora_rank)
    hidden_states = torch.randn(SEQ_LENGTH, 1, HIDDEN_SIZE)
    mask = _causal_mask(SEQ_LENGTH)

    full_output, full_present = attention(hidden_states, mask)[0]
    # The cache holds the key/value latent and the shared rotary key, not keys/values.
    assert full_present.shape == (SEQ_LENGTH, 1, 8 + 4)

    prefix = SEQ_LENGTH - 2
    output, present = attention(hidden_states[:prefix], mask[:prefix, :prefix])[0]
    outputs = [output]
    for position in range(prefix, SEQ_LENGTH):
        output, present = attention(
            hidden_states[position : position + 1],
            mask[position : position + 1, : position + 1],
            layer_past=present,
        )[0]
        outputs.append(output)

    assert_close(torch.cat(outputs), full_output)
    assert_close(present, full_present)


def _fake_flash_attn_func(q, k, v, dropout_p, softmax_scale=None, causal=False):
    """flash_attn_func on [b, s, heads, d], which needs one head width for Q, K and V."""
    assert q.shape[-1] == k.shape[-1] == v.shape[-1]
    assert dropout_p == 0.0 and causal
    softmax_scale = softmax_scale or 1.0 / math.sqrt(q.shape[-1])
    scores = torch.einsum("bsnd,btnd->bnst", q, k) * softmax_scale
    mask = torch.ones(q.shape[1], k.shape[1], dtype=torch.bool).triu(1)
    probs = scores.masked_fill(mask, float("-inf")).softmax(-1)
    return torch.einsum("bnst,btnd->bsnd", probs, v)


def _fake_flash_attn_varlen_func(
    q, k, v, cu_seqlens_q, cu_seqlens_k, max_q, max_k, dropout_p=0.0, **kwargs
):
    """flash_attn_varlen_func on packed [t, heads, d]: causal attention per document."""
    assert torch.equal(cu_seqlens_q, cu_seqlens_k)
    bounds = cu_seqlens_q.tolist()
    return torch.cat(
        [
            _fake_flash_attn_func(
                q[None, a:b], k[None, a:b], v[None, a:b], dropout_p, **kwargs
            )[0]
            for a, b in zip(bounds[:-1], bounds[1:])
        ]
    )


def _fake_apply_rotary_emb(x, cos, sin, cu_seqlens, max_seqlen):
    """flash_attn's apply_rotary_emb (rotating halves) on packed [t, heads, d]."""
    bounds = cu_seqlens.tolist()
    positions = torch.cat(
        [torch.arange(b - a) for a, b in zip(bounds[:-1], bounds[1:])]
    )
    cos, sin = cos[positions][:, None], sin[positions][:, None]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def _use_fake_flash_attention(attention):
    attention.use_flash_attention = True
    attention.flash_qkv_fn = _fake_flash_attn_func
    attention.flash_varlen_qkv_fn = _fake_flash_attn_varlen_func
    attention.flash_apply_rotary_fn = _fake_apply_rotary_emb
    return attention.train()  # Training mode takes flash_attn_func.


@pytest.mark.parametrize("v_head_dim", [6, 16], ids=["pad-v", "pad-qk"])
def test_mla_flash_attention_pads_heads_to_one_width(monkeypatch, v_head_dim):
    cfg = {**MLA, "v_head_dim": v_head_dim}
    attention = _use_fake_flash_attention(_make_attention(monkeypatch, **cfg))
    hidden_states = torch.randn(SEQ_LENGTH, BATCH, HIDDEN_SIZE)
    weights = _full_weights(attention)
    with torch.no_grad():
        output, _ = attention(hidden_states, None)
        assert_close(output, _reference_mla(weights, hidden_states, cfg))


@torch.no_grad()
def test_mla_packed_sequences_match_each_document(monkeypatch):
    attention = _use_fake_flash_attention(_make_attention(monkeypatch))
    lengths = [2, 4]
    hidden_states = torch.randn(sum(lengths), 1, HIDDEN_SIZE)
    cu_seqlens = torch.tensor(
        [0, 2, 6, 6], dtype=torch.int32
    )  # Padded past num_documents.
    output, _ = attention(
        hidden_states,
        None,
        cu_seqlens=cu_seqlens,
        num_documents=torch.tensor(2),
        max_seqlen=torch.tensor(max(lengths)),
    )
    weights = _full_weights(attention)
    expected = torch.cat(
        [_reference_mla(weights, doc, MLA) for doc in hidden_states.split(lengths)]
    )
    assert_close(output, expected)


# ---------------------------------------------------------------------------
# Tensor and sequence parallelism
# ---------------------------------------------------------------------------


def _shard(weight, rank, world_size, dim=0):
    return weight.chunk(world_size, dim=dim)[rank]


def _run_mla_tensor_parallel_test(rank, world_size, store_path):
    with _tp_rank(rank, world_size, store_path) as device:
        # Attention dropout is disabled, so the CPU test needs no CUDA RNG stream.
        mpu.get_cuda_rng_tracker().fork = nullcontext
        for sequence_parallel in (False, True):
            args = NeoXArgs(
                global_num_gpus=world_size,
                train_micro_batch_size_per_gpu=BATCH,
                use_cpu_initialization=True,
                num_layers=1,
                hidden_size=HIDDEN_SIZE,
                num_attention_heads=NUM_HEADS,
                seq_length=SEQ_LENGTH,
                max_position_embeddings=SEQ_LENGTH,
                pos_emb="rotary",
                rotary_emb_base=ROTARY_BASE,
                norm="rmsnorm",
                rms_norm_epsilon=1.0e-6,
                attention_dropout=0.0,
                sequence_parallel=sequence_parallel,
                **MLA,
            )
            attention = ParallelSelfAttention(
                args,
                attention_mask_func=gpt2_attention_mask_func,
                init_method=torch.nn.init.xavier_uniform_,
                output_layer_init_method=torch.nn.init.xavier_uniform_,
                layer_number=0,
                rotary=True,
            ).to(device)
            mark_norms_for_sequence_parallel_grad_sync(attention, args)

            # The same full weights and inputs on both ranks.
            generator = torch.Generator().manual_seed(0)
            full = {
                "q_down": torch.randn(16, HIDDEN_SIZE, generator=generator),
                "q_norm": torch.rand(16, generator=generator) + 0.5,
                "q_up": torch.randn(NUM_HEADS * 12, 16, generator=generator),
                "kv_down": torch.randn(8 + 4, HIDDEN_SIZE, generator=generator),
                "kv_norm": torch.rand(8, generator=generator) + 0.5,
                "kv_up": torch.randn(NUM_HEADS * 14, 8, generator=generator),
                "dense": torch.randn(HIDDEN_SIZE, NUM_HEADS * 6, generator=generator),
            }
            full = {k: (v / 4).to(device).requires_grad_() for k, v in full.items()}
            hidden_states = torch.randn(
                SEQ_LENGTH, BATCH, HIDDEN_SIZE, generator=generator
            ).to(device)
            coefficients = torch.randn(
                SEQ_LENGTH, BATCH, HIDDEN_SIZE, generator=generator
            ).to(device)

            # Column-parallel weights are split by output row, the dense layer by input.
            column_parallel = {"q_down", "q_up", "kv_down", "kv_up"}
            local = _full_weights(attention)
            with torch.no_grad():
                for name, parameter in local.items():
                    if name in column_parallel:
                        parameter.copy_(_shard(full[name], rank, world_size))
                    elif name == "dense":
                        parameter.copy_(_shard(full[name], rank, world_size, dim=1))
                    else:
                        parameter.copy_(full[name])

            local_input = hidden_states.clone()
            local_coefficients = coefficients
            if sequence_parallel:
                local_input = _shard(local_input, rank, world_size)
                local_coefficients = _shard(coefficients, rank, world_size)
            local_input.requires_grad_()
            output, _ = attention(local_input, _causal_mask(SEQ_LENGTH).to(device))
            (output * local_coefficients).sum().backward()

            reference_input = hidden_states.clone().requires_grad_()
            expected = _reference_mla(full, reference_input, MLA)
            (expected * coefficients).sum().backward()

            if sequence_parallel:
                expected = _shard(expected, rank, world_size)
                expected_input_grad = _shard(reference_input.grad, rank, world_size)
            else:
                expected_input_grad = reference_input.grad
            assert_close(output, expected, atol=1e-4, rtol=1e-4)
            assert_close(local_input.grad, expected_input_grad, atol=1e-4, rtol=1e-4)
            for name, parameter in local.items():
                expected_grad = full[name].grad
                if name in column_parallel:
                    expected_grad = _shard(expected_grad, rank, world_size)
                elif name == "dense":
                    expected_grad = _shard(expected_grad, rank, world_size, dim=1)
                assert_close(parameter.grad, expected_grad, atol=1e-4, rtol=1e-4)


def test_mla_tensor_and_sequence_parallel_match_reference(tmp_path):
    # Includes the gradient of the shared rotary key, which every rank uses only
    # for its own heads.
    _spawn_two_ranks(_run_mla_tensor_parallel_test, tmp_path)


# ---------------------------------------------------------------------------
# FLOPs
# ---------------------------------------------------------------------------


def _flops_args(**overrides):
    args = dict(
        padded_vocab_size=1000,
        train_batch_size=2,
        seq_length=64,
        hidden_size=HIDDEN_SIZE,
        num_layers=3,
        num_attention_heads=NUM_HEADS,
        head_dim=None,
        num_kv_heads=None,
        multi_latent_attention=False,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


@pytest.mark.parametrize("q_lora_rank", [16, None], ids=["q-latent", "q-direct"])
def test_mla_flops(q_lora_rank):
    args = _flops_args(**{**MLA, "q_lora_rank": q_lora_rank})
    h, s, n = HIDDEN_SIZE, args.seq_length, NUM_HEADS
    # Megatron-core's mla_projection_flops_per_token.
    if q_lora_rank is None:
        q_term = h * n * 12
    else:
        q_term = 16 * (h + n * 12 + 1)
    projections = 2 * (q_term + 8 * (h + n * (8 + 6) + 1) + h * 4 + n * 6 * h)
    attention = 2 * s * n * (12 + 6)
    mlp = 16 * h * h
    logits = 1.5 * h * args.padded_vocab_size
    tokens = args.train_batch_size * s
    expected = 3 * tokens * (args.num_layers * (projections + attention + mlp) + logits)
    assert math.isclose(_transformer_flops_per_iteration(args, 3), expected)


def test_flops_without_mla_are_unchanged():
    args = _flops_args(num_kv_heads=2)
    h, s = HIDDEN_SIZE, args.seq_length
    q, kv = 1.0, 0.5
    expected = (
        24
        * 3
        * args.train_batch_size
        * s
        * args.num_layers
        * h**2
        * (
            (q + kv + 4.0) / 6.0
            + (s / (6.0 * h)) * q
            + args.padded_vocab_size / (16.0 * args.num_layers * h)
        )
    )
    assert _transformer_flops_per_iteration(args, 3) == expected
