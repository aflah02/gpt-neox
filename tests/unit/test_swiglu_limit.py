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

"""Clamped SwiGLU: DeepSeek-V4's swiglu_limit and SwiGLU-step (Step-3.5-Flash,
Step-5)."""

import pytest
import torch
import torch.nn.functional as F

from megatron import mpu
from megatron.model.activations import clamped_swiglu
from megatron.model.transformer import ParallelMLP, swiglu_limit_for_layer
from megatron.neox_arguments import NeoXArgs
from megatron.neox_arguments.arguments import _validate_swiglu_limit
from tools.ckpts import convert_neox_to_hf


def reference(x, gate, limit, clamp_after_silu):
    """The reference implementations' formulas, with plain autograd."""
    x = x.clamp(min=-limit, max=limit)
    if clamp_after_silu:  # Step-3.5-Flash / Step-5
        return F.silu(gate).clamp(max=limit) * x
    return F.silu(gate.clamp(max=limit)) * x  # DeepSeek-V4


def inputs_around(limit, dtype=torch.float64):
    """x and gate values that cover both sides of every clamp bound, including
    values exactly at the bound, beyond it, and in between."""
    values = torch.tensor(
        [-3 * limit, -limit, -0.5 * limit, -1.0, 0.0, 0.5, 1.0, 0.9 * limit]
        + [limit, 1.01 * limit, 1.5 * limit, 3 * limit],
        dtype=dtype,
    )
    x, gate = torch.meshgrid(values, values, indexing="ij")
    return x.reshape(-1).clone(), gate.reshape(-1).clone()


@pytest.mark.cpu
@pytest.mark.parametrize("clamp_after_silu", [False, True])
@pytest.mark.parametrize("limit", [7.0, 10.0])
def test_forward_and_backward_match_reference(limit, clamp_after_silu):
    x, gate = inputs_around(limit)
    # Step's gate clamp acts on silu(gate), so also hit silu(gate) == limit,
    # the bound itself.
    root = torch.tensor(limit, dtype=torch.float64)
    for _ in range(60):
        root = limit / torch.sigmoid(root)
    x = torch.cat([x, torch.tensor([0.5], dtype=torch.float64)])
    gate = torch.cat([gate, root.reshape(1)])
    x.requires_grad_()
    gate.requires_grad_()
    grad_output = torch.randn_like(x)

    out = clamped_swiglu(x, gate, limit, clamp_after_silu)
    expected = reference(x, gate, limit, clamp_after_silu)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(
        torch.autograd.grad(out, (x, gate), grad_output),
        torch.autograd.grad(expected, (x, gate), grad_output),
    )


@pytest.mark.cpu
@pytest.mark.parametrize("clamp_after_silu", [False, True])
def test_gradcheck(clamp_after_silu):
    torch.manual_seed(0)
    # Wide enough to hit every clamp; random values land on a kink with
    # probability zero.
    x = (torch.randn(64, dtype=torch.float64) * 4).requires_grad_()
    gate = (torch.randn(64, dtype=torch.float64) * 4).requires_grad_()
    limit = 3.0
    assert torch.autograd.gradcheck(
        lambda a, b: clamped_swiglu(a, b, limit, clamp_after_silu), (x, gate)
    )


@pytest.mark.cpu
def test_clamp_placement_differs_between_deepseek_and_step():
    limit = 7.0
    x = torch.tensor([1.0, 100.0, -100.0])
    gate = torch.tensor([100.0, 1.0, 1.0])
    # DeepSeek-V4: silu(min(gate, 7)) ~= 6.994, the gate never reaches 7.
    deepseek = clamped_swiglu(x, gate, limit, clamp_after_silu=False)
    torch.testing.assert_close(deepseek[0], F.silu(torch.tensor(limit)))
    # SwiGLU-step: min(silu(gate), 7) == 7 exactly.
    step = clamped_swiglu(x, gate, limit, clamp_after_silu=True)
    assert step[0].item() == limit
    # Both clamp the linear half to [-7, 7].
    expected = F.silu(torch.tensor(1.0)) * torch.tensor([limit, -limit])
    for out in (deepseek, step):
        torch.testing.assert_close(out[1:], expected)


@pytest.mark.cpu
@pytest.mark.parametrize("clamp_after_silu", [False, True])
def test_low_precision_rounds_once_from_fp32(clamp_after_silu):
    torch.manual_seed(0)
    x = (torch.randn(256) * 8).to(torch.bfloat16).requires_grad_()
    gate = (torch.randn(256) * 8).to(torch.bfloat16).requires_grad_()
    out = clamped_swiglu(x, gate, 7.0, clamp_after_silu)
    assert out.dtype == torch.bfloat16
    expected = reference(x.float(), gate.float(), 7.0, clamp_after_silu)
    assert torch.equal(out, expected.to(torch.bfloat16))

    grad_output = torch.randn(256).to(torch.bfloat16)
    grads = torch.autograd.grad(out, (x, gate), grad_output)
    x32 = x.detach().float().requires_grad_()
    gate32 = gate.detach().float().requires_grad_()
    expected_grads = torch.autograd.grad(
        reference(x32, gate32, 7.0, clamp_after_silu),
        (x32, gate32),
        grad_output.float(),
    )
    for grad, expected_grad in zip(grads, expected_grads):
        assert grad.dtype == torch.bfloat16
        # fp32 products may round in a different order, so allow 1 bf16 ulp
        torch.testing.assert_close(grad, expected_grad.to(torch.bfloat16))


@pytest.mark.cpu
def test_only_inputs_are_saved_for_backward():
    x = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)
    out = clamped_swiglu(x, gate, 7.0, True)
    saved = out.grad_fn.saved_tensors
    assert len(saved) == 2
    assert all(t.dtype == torch.bfloat16 for t in saved)


def make_args(**overrides):
    config = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=2,
        hidden_size=8,
        intermediate_size=48,
        num_attention_heads=2,
        max_position_embeddings=4,
        activation="swiglu",
        use_bias_in_mlp=False,
        mlp_multiple_of=8,
    )
    config.update(overrides)
    return NeoXArgs(**config)


def make_mlp(monkeypatch, args, layer_number=None):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    torch.manual_seed(0)
    return ParallelMLP(
        args,
        init_method=torch.nn.init.normal_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        multiple_of=args.mlp_multiple_of,
        layer_number=layer_number,
    )


def expected_mlp_output(mlp, x, limit, clamp_after_silu):
    projected, _ = mlp.linear1(x)
    # NeoX's gated layout: the linear half first, the gate second
    linear, gate = projected.chunk(2, dim=-1)
    if limit is None:
        activated = F.silu(gate) * linear
    else:
        activated = reference(linear, gate, limit, clamp_after_silu)
    return mlp.linear2(activated)[0]


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("activation", "clamp_after_silu"), [("swiglu", False), ("swiglu_step", True)]
)
def test_parallel_mlp_applies_the_clamp(monkeypatch, activation, clamp_after_silu):
    limit = 1.5  # small, so the random init actually hits it
    args = make_args(activation=activation, swiglu_limit=limit)
    mlp = make_mlp(monkeypatch, args, layer_number=0)
    x = torch.randn(4, 2, args.hidden_size, requires_grad=True)

    output, _ = mlp(x)
    projected, _ = mlp.linear1(x)
    assert (projected.abs() > limit).any()
    expected = expected_mlp_output(mlp, x, limit, clamp_after_silu)
    torch.testing.assert_close(output, expected)
    unclamped = expected_mlp_output(mlp, x, None, clamp_after_silu)
    assert not torch.allclose(output, unclamped)

    inputs = (x, mlp.linear1.weight, mlp.linear2.weight)
    grad_output = torch.randn_like(output)
    torch.testing.assert_close(
        torch.autograd.grad(output, inputs, grad_output),
        torch.autograd.grad(expected, inputs, grad_output),
    )


@pytest.mark.cpu
def test_per_layer_limits(monkeypatch):
    # Like Step-3.5-Flash's swiglu_limits: 0 leaves a layer unclamped.
    args = make_args(activation="swiglu_step", swiglu_limit=[0.0, 1.5], num_layers=2)
    assert swiglu_limit_for_layer(args, 0) is None
    assert swiglu_limit_for_layer(args, 1) == 1.5
    x = torch.randn(4, 2, args.hidden_size)
    for layer_number, limit in ((0, None), (1, 1.5)):
        mlp = make_mlp(monkeypatch, args, layer_number=layer_number)
        assert mlp.activation_func.swiglu_limit == limit
        torch.testing.assert_close(
            mlp(x)[0], expected_mlp_output(mlp, x, limit, clamp_after_silu=True)
        )
    with pytest.raises(ValueError, match="layer_number"):
        make_mlp(monkeypatch, args)


@pytest.mark.cpu
def test_unclamped_swiglu_is_unchanged(monkeypatch):
    args = make_args()
    assert args.swiglu_limit is None
    mlp = make_mlp(monkeypatch, args)
    assert mlp.activation_func.swiglu_limit is None
    x = torch.randn(4, 2, args.hidden_size)
    torch.testing.assert_close(mlp(x)[0], expected_mlp_output(mlp, x, None, False))


def validate(**overrides):
    kwargs = dict(
        swiglu_limit=10.0,
        activation="swiglu",
        num_layers=3,
        moe_num_experts=1,
        te_layernorm_mlp=False,
    )
    kwargs.update(overrides)
    _validate_swiglu_limit(**kwargs)


def test_valid_settings():
    validate()
    validate(swiglu_limit=7)
    validate(activation="swiglu_step", swiglu_limit=7.0)
    validate(activation="swiglu_step", swiglu_limit=[0.0, None, 7])
    validate(swiglu_limit=None)
    validate(swiglu_limit=None, activation="gelu")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"swiglu_limit": None, "activation": "swiglu_step"}, "requires swiglu_limit"),
        ({"activation": "gelu"}, "activation='swiglu' or 'swiglu_step'"),
        ({"activation": "gegelu"}, "activation='swiglu' or 'swiglu_step'"),
        ({"swiglu_limit": 0}, "positive number"),
        ({"swiglu_limit": -1.0}, "positive number"),
        ({"swiglu_limit": True}, "positive number"),
        ({"swiglu_limit": "10"}, "positive number"),
        ({"swiglu_limit": [7.0, 7.0]}, r"one entry per layer \(3\), got 2"),
        ({"swiglu_limit": [7.0, -1.0, 0.0]}, "entries must be"),
        ({"swiglu_limit": [7.0, "7", 0.0]}, "entries must be"),
        ({"moe_num_experts": 8}, "not supported with MoE"),
        ({"te_layernorm_mlp": True}, "te_layernorm_mlp"),
    ],
)
def test_invalid_settings(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate(**overrides)


@pytest.mark.cpu
def test_neox_args_validates_swiglu_limit():
    assert make_args(swiglu_limit=10.0).swiglu_limit == 10.0
    assert make_args(swiglu_limit=[7, 0]).swiglu_limit == [7, 0]
    with pytest.raises(ValueError, match="requires swiglu_limit"):
        make_args(activation="swiglu_step")
    with pytest.raises(ValueError, match="only used by"):
        make_args(activation="gelu", swiglu_limit=10.0)


@pytest.mark.parametrize("architecture", ["neox", "llama", "mistral"])
@pytest.mark.parametrize(
    ("activation", "swiglu_limit"),
    [("swiglu", 10.0), ("swiglu_step", 7.0), ("swiglu_step", [0.0, 7.0])],
)
def test_hf_export_rejects_clamped_swiglu(architecture, activation, swiglu_limit):
    config = {
        "num-layers": 2,
        "hidden-size": 8,
        "num-attention-heads": 2,
        # Mistral's export rejects attention biases before anything else
        "use-bias-in-attn-linear": "none",
        "activation": activation,
        "swiglu-limit": swiglu_limit,
    }
    with pytest.raises(NotImplementedError, match="no SwiGLU clamp"):
        convert_neox_to_hf.create_config(config, architecture=architecture)
