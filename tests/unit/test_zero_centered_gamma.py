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


def randomize_norms(hf_model):
    torch.manual_seed(0)
    with torch.no_grad():
        for name, param in hf_model.named_parameters():
            if "norm" in name:
                param.copy_(1 + 0.1 * torch.randn_like(param))


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("key", "shifted"),
    [
        ("input_layernorm.weight", True),
        ("input_layernorm.scale", True),
        ("mlp.layer_norm_weight", True),
        ("norm.scale", True),
        ("input_layernorm.bias", False),
        ("mlp.layer_norm_bias", False),
    ],
)
def test_export_shifts_norm_scales_but_not_biases(key, shifted):
    from tools.ckpts.convert_neox_to_hf import norm_state_to_hf

    state = 0.1 * torch.randn(HIDDEN, dtype=torch.bfloat16)
    expected = state.float() + 1 if shifted else state
    torch.testing.assert_close(norm_state_to_hf(key, state, True), expected)
    assert norm_state_to_hf(key, state, False) is state


@pytest.mark.cpu
def test_gpt_neox_checkpoint_round_trips_through_zero_centered_neox(tmp_path):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    from tools.ckpts.convert_hf_to_sequential import convert_hf_to_sequential
    from tools.ckpts.convert_neox_to_hf import convert

    hf_model = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            vocab_size=512,  # CharLevelTokenizer
            hidden_size=HIDDEN,
            intermediate_size=4 * HIDDEN,
            num_hidden_layers=1,
            num_attention_heads=2,
            max_position_embeddings=16,
            tie_word_embeddings=False,
        )
    )
    randomize_norms(hf_model)
    hf_state = hf_model.state_dict()

    neox_state = {}
    convert_hf_to_sequential(hf_model, neox_state, zero_centered_gamma=True)
    for neox_key, hf_key in [
        (
            "sequential.2.input_layernorm.weight",
            "gpt_neox.layers.0.input_layernorm.weight",
        ),
        (
            "sequential.2.post_attention_layernorm.weight",
            "gpt_neox.layers.0.post_attention_layernorm.weight",
        ),
        ("sequential.4.norm.weight", "gpt_neox.final_layer_norm.weight"),
    ]:
        torch.testing.assert_close(neox_state[neox_key], hf_state[hf_key] - 1)
    torch.testing.assert_close(
        neox_state["sequential.4.norm.bias"], hf_state["gpt_neox.final_layer_norm.bias"]
    )

    ckpt_dir = tmp_path / "neox"
    ckpt_dir.mkdir()
    torch.save({"module": neox_state}, ckpt_dir / "mp_rank_00_model_states.pt")
    config = {
        "num-layers": 1,
        "hidden-size": HIDDEN,
        "num-attention-heads": 2,
        "max-position-embeddings": 16,
        "model-parallel-size": 1,
        "tokenizer-type": "CharLevelTokenizer",
        "norm": "layernorm",
        "no-weight-tying": True,
        "zero-centered-gamma": True,
    }
    exported = convert(
        str(ckpt_dir), config, str(tmp_path / "hf"), sequential=True, precision="fp32"
    ).state_dict()
    for key, value in hf_state.items():
        if key in exported:
            torch.testing.assert_close(exported[key], value, msg=key)


@pytest.mark.cpu
@pytest.mark.parametrize("tp", [1, 2])
def test_llama_import_subtracts_one_for_zero_centered_neox(monkeypatch, tp):
    from transformers import LlamaConfig, LlamaForCausalLM
    from tools.ckpts import convert_hf_llama_to_neox

    hf_model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=HIDDEN,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            tie_word_embeddings=False,
        )
    )
    randomize_norms(hf_model)
    hf_state = hf_model.state_dict()
    # convert_model reads the layer count from the script's module-level model.
    monkeypatch.setattr(convert_hf_llama_to_neox, "model", hf_model, raising=False)

    for zero_centered_gamma, shift in ((True, 1), (False, 0)):
        ranks = convert_hf_llama_to_neox.convert_model(
            hf_state, hf_model.config, tp, zero_centered_gamma
        )
        for rank in ranks:
            for neox_key, hf_key in [
                (
                    "sequential.2.input_layernorm.scale",
                    "model.layers.0.input_layernorm.weight",
                ),
                (
                    "sequential.2.post_attention_layernorm.scale",
                    "model.layers.0.post_attention_layernorm.weight",
                ),
                ("sequential.4.norm.scale", "model.norm.weight"),
            ]:
                torch.testing.assert_close(rank[neox_key], hf_state[hf_key] - shift)
