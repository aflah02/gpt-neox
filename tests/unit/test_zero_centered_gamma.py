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

"""Tests for `zero_centered_gamma` (LayerNorm1P / Gemma-style RMSNorm weights)."""

import sys
import types
from contextlib import nullcontext
from functools import partial

import pytest
import torch

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.norms import LayerNorm1P, get_norm
from megatron.model.transformer import NormPipe, ParallelTransformerLayer
from megatron.model.utils import get_params_for_weight_decay_optimization
from megatron.neox_arguments import NeoXArgs

HIDDEN = 8


def make_args(**overrides):
    args = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=2,
        seq_length=4,
        max_position_embeddings=4,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )
    args.update(overrides)
    return NeoXArgs(**args)


def affine(norm):
    """The (scale, bias) parameters of a NeoX norm; bias is None if it has none."""
    norm = getattr(norm, "norm", norm)  # unwrap the Transformer Engine wrappers
    scale = getattr(norm, "scale", None)
    if not isinstance(scale, torch.nn.Parameter):
        scale = norm.weight
    bias = getattr(norm, "bias", None)
    return scale, bias if isinstance(bias, torch.nn.Parameter) else None


def set_affine(norm, scale, bias):
    norm_scale, norm_bias = affine(norm)
    with torch.no_grad():
        norm_scale.copy_(scale)
        if norm_bias is not None:
            norm_bias.copy_(bias)


def assert_same_function(zero_centered, plain, x):
    """Outputs and gradients (input and scale) of the two norms match."""
    x_zc, x_plain = x.clone().requires_grad_(), x.clone().requires_grad_()
    out_zc, out_plain = zero_centered(x_zc), plain(x_plain)
    torch.testing.assert_close(out_zc, out_plain)
    grad = torch.randn_like(out_zc)
    out_zc.backward(grad)
    out_plain.backward(grad)
    torch.testing.assert_close(x_zc.grad, x_plain.grad)
    torch.testing.assert_close(affine(zero_centered)[0].grad, affine(plain)[0].grad)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("norm", "use_bias_in_norms"),
    [("layernorm", True), ("layernorm", False), ("rmsnorm", True)],
)
def test_zero_centered_norm_equals_plain_norm_with_weight_plus_one(
    norm, use_bias_in_norms
):
    torch.manual_seed(0)
    zc_class, eps = get_norm(
        make_args(
            norm=norm, use_bias_in_norms=use_bias_in_norms, zero_centered_gamma=True
        )
    )
    plain_class, _ = get_norm(make_args(norm=norm, use_bias_in_norms=use_bias_in_norms))
    zero_centered, plain = zc_class(HIDDEN, eps=eps), plain_class(HIDDEN, eps=eps)

    offset, bias = 0.1 * torch.randn(HIDDEN), torch.randn(HIDDEN)
    set_affine(zero_centered, offset, bias)
    set_affine(plain, offset + 1, bias)
    assert_same_function(zero_centered, plain, torch.randn(3, 2, HIDDEN))


@pytest.mark.cpu
@pytest.mark.parametrize("norm", ["layernorm", "rmsnorm"])
def test_fresh_zero_centered_norm_has_identity_scale(norm):
    zc_class, eps = get_norm(make_args(norm=norm, zero_centered_gamma=True))
    plain_class, _ = get_norm(make_args(norm=norm))
    zero_centered, plain = zc_class(HIDDEN, eps=eps), plain_class(HIDDEN, eps=eps)

    assert torch.equal(affine(zero_centered)[0], torch.zeros(HIDDEN))
    x = torch.randn(3, 2, HIDDEN)
    torch.testing.assert_close(zero_centered(x), plain(x))


@pytest.mark.cpu
def test_layer_norm_1p_reset_parameters_zeroes_the_offset():
    norm = LayerNorm1P(HIDDEN)
    with torch.no_grad():
        norm.weight.fill_(0.5)
        norm.bias.fill_(0.5)
    norm.reset_parameters()
    assert torch.equal(norm.weight, torch.zeros(HIDDEN))
    assert torch.equal(norm.bias, torch.zeros(HIDDEN))


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("norm", "fusion", "module", "name", "kwarg"),
    [
        (
            "layernorm",
            True,
            "fused_layer_norm",
            "MixedFusedLayerNorm",
            "apply_layernorm_1p",
        ),
        ("rmsnorm", True, "fused_layer_norm", "MixedFusedRMSNorm", "apply_rmsnorm_1p"),
        (
            "te_layernorm",
            False,
            "transformer_engine",
            "TELayerNorm",
            "zero_centered_gamma",
        ),
        ("te_rmsnorm", False, "transformer_engine", "TERMSNorm", "zero_centered_gamma"),
    ],
)
def test_get_norm_passes_the_flag_to_fused_and_te_norms(
    monkeypatch, norm, fusion, module, name, kwarg
):
    # The fused and Transformer Engine norms need CUDA extensions, so stand in
    # for their modules to check what get_norm builds.
    norm_class = type(name, (), {})
    fake_module = types.ModuleType(f"megatron.model.{module}")
    setattr(fake_module, name, norm_class)
    monkeypatch.setitem(sys.modules, f"megatron.model.{module}", fake_module)
    args = types.SimpleNamespace(
        norm=norm,
        layernorm_fusion=fusion,
        rmsnorm_fusion=fusion,
        layernorm_epsilon=1e-5,
        rms_norm_epsilon=1e-6,
        use_bias_in_norms=True,
        zero_centered_gamma=True,
    )

    built, _ = get_norm(args)
    assert isinstance(built, partial)
    assert built.func is norm_class and built.keywords == {kwarg: True}

    args.zero_centered_gamma = False
    assert get_norm(args)[0] is norm_class


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("implementation", ["fused", "transformer_engine"])
@pytest.mark.parametrize("family", ["layernorm", "rmsnorm"])
def test_fused_unfused_and_te_zero_centered_norms_agree(family, implementation):
    if implementation == "fused":
        pytest.importorskip("apex")
        pytest.importorskip("fused_layer_norm_cuda")
        args = make_args(
            norm=family, zero_centered_gamma=True, **{f"{family}_fusion": True}
        )
    else:
        pytest.importorskip("transformer_engine")
        args = make_args(norm=f"te_{family}", zero_centered_gamma=True)
    hidden = 64
    torch.manual_seed(0)
    reference_class, eps = get_norm(make_args(norm=family, zero_centered_gamma=True))
    other_class, other_eps = get_norm(args)
    assert other_eps == eps
    reference = reference_class(hidden, eps=eps).cuda()
    other = other_class(hidden, eps=eps).cuda()

    assert torch.count_nonzero(affine(other)[0]) == 0
    offset, bias = 0.1 * torch.randn(hidden), torch.randn(hidden)
    set_affine(reference, offset, bias)
    set_affine(other, offset, bias)
    assert_same_function(other, reference, torch.randn(5, 2, hidden, device="cuda"))


@pytest.mark.cpu
@pytest.mark.parametrize("norm", ["layernorm", "rmsnorm"])
def test_weight_decay_shrinks_the_offset_not_the_scale(norm):
    lr, weight_decay, steps = 0.1, 0.1, 10
    effective_scales = []
    for zero_centered_gamma in (True, False):
        # Leave norms out of weight_decay_exclude so their weights are decayed.
        args = make_args(
            norm=norm,
            zero_centered_gamma=zero_centered_gamma,
            weight_decay=weight_decay,
            weight_decay_exclude=["biases"],
        )
        norm_class, eps = get_norm(args)
        model = torch.nn.ModuleDict({"norm": norm_class(HIDDEN, eps=eps)})
        scale, _ = affine(model["norm"])
        stored_offset = 1.0 if zero_centered_gamma else 0.0
        with torch.no_grad():
            scale.fill_(1.5 - stored_offset)  # both norms start with a scale of 1.5

        decay, no_decay = get_params_for_weight_decay_optimization(model, args)
        assert any(param is scale for param in decay["params"])
        optimizer = torch.optim.AdamW([decay, no_decay], lr=lr)
        for _ in range(steps):
            # Zero gradients isolate the decay: Adam's own update is then zero.
            for param in model.parameters():
                param.grad = torch.zeros_like(param)
            optimizer.step()
        effective_scales.append(scale.detach() + stored_offset)

    shrink = (1 - lr * weight_decay) ** steps
    zero_centered_scale, plain_scale = effective_scales
    # Decay pulls the zero-centred scale towards 1 and the plain scale towards 0.
    torch.testing.assert_close(
        zero_centered_scale, torch.full((HIDDEN,), 1 + 0.5 * shrink)
    )
    torch.testing.assert_close(plain_scale, torch.full((HIDDEN,), 1.5 * shrink))


@pytest.mark.cpu
def test_layer_norm_1p_is_exempt_from_weight_decay_by_default():
    args = make_args(zero_centered_gamma=True, weight_decay=0.1)
    norm_class, eps = get_norm(args)
    model = torch.nn.ModuleDict(
        {"norm": norm_class(HIDDEN, eps=eps), "linear": torch.nn.Linear(HIDDEN, HIDDEN)}
    )
    assert isinstance(model["norm"], LayerNorm1P)
    decay, no_decay = get_params_for_weight_decay_optimization(model, args)
    assert decay["params"] == [model["linear"].weight]


@pytest.mark.cpu
@pytest.mark.parametrize("norm", ["scalenorm", "non_parametric_layernorm"])
def test_zero_centered_gamma_rejects_norms_without_a_scale(norm):
    with pytest.raises(ValueError, match="zero_centered_gamma"):
        make_args(norm=norm, zero_centered_gamma=True)
    with pytest.raises(ValueError, match="zero_centered_gamma"):
        get_norm(make_args(norm=norm), zero_centered_gamma=True)


def build_layer(monkeypatch, **overrides):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    # Attention dropout is disabled, so the CPU test needs no CUDA RNG stream.
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    args = make_args(use_qk_norm=True, **overrides)
    torch.manual_seed(0)
    layer = ParallelTransformerLayer(
        args,
        attention_mask_func=gpt2_attention_mask_func,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=0,
    )
    # The final norm, as GPT2ModelPipe builds it.
    norm_class, eps = get_norm(args)
    final_norm = NormPipe(norm_class, args.hidden_size, eps)
    return args, layer, final_norm


@pytest.mark.cpu
@pytest.mark.parametrize("norm", ["layernorm", "rmsnorm"])
def test_flag_covers_layer_and_final_norms_but_not_qk_norms(monkeypatch, norm):
    _, layer, final_norm = build_layer(monkeypatch, norm=norm, zero_centered_gamma=True)
    for module in (
        layer.input_layernorm,
        layer.post_attention_layernorm,
        final_norm.norm,
    ):
        assert torch.count_nonzero(affine(module)[0]) == 0
    for module in (layer.attention.q_layernorm, layer.attention.k_layernorm):
        scale = affine(module)[0]
        assert torch.equal(scale, torch.ones_like(scale))
        assert not isinstance(module, LayerNorm1P)
        assert not getattr(module, "zero_centered_gamma", False)


@pytest.mark.cpu
@pytest.mark.parametrize("norm", ["layernorm", "rmsnorm"])
def test_fresh_zero_centered_layer_matches_fresh_plain_layer(monkeypatch, norm):
    args, zero_centered, zc_final = build_layer(
        monkeypatch, norm=norm, zero_centered_gamma=True
    )
    _, plain, plain_final = build_layer(monkeypatch, norm=norm)
    # Same parameter names, so checkpoints keep their layout.
    assert zero_centered.state_dict().keys() == plain.state_dict().keys()
    assert zc_final.state_dict().keys() == plain_final.state_dict().keys()

    x = torch.randn(args.seq_length, 1, args.hidden_size)
    mask = torch.ones(args.seq_length, args.seq_length, dtype=torch.bool).triu(1)
    with torch.no_grad():
        torch.testing.assert_close(
            zc_final(zero_centered(x, mask)), plain_final(plain(x, mask))
        )


# --- Hugging Face conversion ------------------------------------------------


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("architecture", "norm"), [("neox", "layernorm"), ("llama", "rmsnorm")]
)
@pytest.mark.parametrize("key", ["zero-centered-gamma", "zero_centered_gamma"])
def test_hf_export_rejects_zero_centered_gamma(tmp_path, architecture, norm, key):
    from tools.ckpts.convert_neox_to_hf import convert

    config = {"norm": norm, "model-parallel-size": 1, key: True}
    with pytest.raises(NotImplementedError, match="zero_centered_gamma"):
        convert(str(tmp_path), config, str(tmp_path / "hf"), architecture=architecture)
