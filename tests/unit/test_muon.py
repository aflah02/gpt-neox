# Copyright (c) 2027, EleutherAI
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

"""Muon (megatron.muon), ported from NVIDIA Emerging-Optimizers and Megatron-LM."""

import multiprocessing
import os
import socket
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import pytest
import torch

from megatron import muon
from megatron.muon import Muon
from megatron.optimizers import MultiOptimizer

pytestmark = pytest.mark.cpu

HPARAMS = dict(
    lr=0.02,
    momentum=0.95,
    weight_decay=0.01,
    fp32_matmul_prec="highest",
)


def _reference_newton_schulz(x, coefficients):
    """Plain quintic Newton-Schulz, written out from the Muon recipe."""
    X = x / x.norm()
    transpose = X.size(0) > X.size(1)
    if transpose:
        X = X.T
    for a, b, c in coefficients:
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if transpose else X


def _reference_muon_step(p, grad, state, nesterov=False):
    """One Muon step on a separate matrix, as Emerging-Optimizers' Muon does it with
    Megatron's defaults (quintic, 5 steps, spectral scale)."""
    lr, momentum, wd = HPARAMS["lr"], HPARAMS["momentum"], HPARAMS["weight_decay"]
    p.mul_(1 - lr * wd)
    m = state.setdefault(id(p), torch.zeros_like(p))
    m.lerp_(grad, 1 - momentum)
    u = grad.lerp(m, momentum) if nesterov else m
    orth = _reference_newton_schulz(u, muon._COEFFICIENT_SETS["quintic"])
    p.sub_(lr * orth * max(p.shape) ** 0.5)


@pytest.mark.parametrize("coefficient_type", ["simple", "quintic"])
@pytest.mark.parametrize("shape", [(48, 32), (32, 48)])
def test_newton_schulz_matches_reference(coefficient_type, shape):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(0))
    coefficients = muon._COEFFICIENT_SETS[coefficient_type]
    with muon.fp32_matmul_precision("highest"):
        got = muon.newton_schulz(x, 5, coefficient_type)
    want = _reference_newton_schulz(x, (coefficients * 5)[:5])
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_newton_schulz_approximately_orthogonalizes():
    x = torch.randn(64, 40, generator=torch.Generator().manual_seed(0))
    with muon.fp32_matmul_precision("highest"):
        singular_values = torch.linalg.svdvals(
            muon.newton_schulz(x, 8, "polar_express")
        )
    assert (singular_values > 0.8).all() and (singular_values < 1.2).all()


def test_coefficient_schedules():
    sets = muon._COEFFICIENT_SETS["polar_express"]
    schedule = list(muon.get_coefficient_iterator(12, sets, mode="repeat_penultimate"))
    assert schedule[:7] == sets[:7]
    assert schedule[7:11] == [sets[-2]] * 4 and schedule[-1] == sets[-1]
    with pytest.raises(ValueError, match="cubic5"):
        Muon(
            [torch.nn.Parameter(torch.randn(2, 2))],
            coefficient_type="cubic5",
            num_ns_steps=8,
        )


def _qkv_setup(gqa, seed=0):
    g = torch.Generator().manual_seed(seed)
    hidden, heads, head_dim, kv_heads = 32, 4, 8, 2
    q = torch.randn(heads * head_dim, hidden, generator=g) / 6
    kv_rows = (kv_heads if gqa else heads) * head_dim
    k = torch.randn(kv_rows, hidden, generator=g) / 6
    v = torch.randn(kv_rows, hidden, generator=g) / 6
    if gqa:
        fused = torch.cat([q, k, v])
        shapes = (heads * head_dim, kv_rows, kv_rows)
    else:
        fused = torch.stack([t.view(heads, head_dim, hidden) for t in (q, k, v)], 1)
        fused = fused.reshape(-1, hidden)
        shapes = (head_dim, head_dim, head_dim)

    def unfuse(t):
        if gqa:
            return list(t.split(list(shapes)))
        return list(
            t.view(heads, 3, head_dim, hidden).transpose(0, 1).reshape(3, -1, hidden)
        )

    return [q, k, v], fused, shapes, unfuse


@pytest.mark.parametrize("gqa", [False, True])
@pytest.mark.parametrize("nesterov", [False, True])
def test_split_qkv_matches_separate_matrices(gqa, nesterov):
    separate, fused, shapes, unfuse = _qkv_setup(gqa)
    p = torch.nn.Parameter(fused.clone())
    p.use_muon, p.qkv_split_shapes = True, shapes
    optimizer = Muon([p], nesterov=nesterov, **HPARAMS)
    reference = [t.clone() for t in separate]
    state = {}
    g = torch.Generator().manual_seed(1)
    for _ in range(5):
        p.grad = torch.randn(p.shape, generator=g)
        for r, grad in zip(reference, unfuse(p.grad)):
            _reference_muon_step(r, grad, state, nesterov)
        optimizer.step()
    for got, want in zip(unfuse(p.detach()), reference):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_split_qkv_off_orthogonalizes_the_fused_matrix():
    _, fused, shapes, _ = _qkv_setup(False)
    p = torch.nn.Parameter(fused.clone())
    p.use_muon, p.qkv_split_shapes = True, shapes
    Muon([p], split_qkv=False, **HPARAMS)
    reference = fused.clone()
    p.grad = torch.randn(p.shape, generator=torch.Generator().manual_seed(1))
    Muon([p], split_qkv=False, **HPARAMS).step()
    _reference_muon_step(reference, p.grad, {})
    torch.testing.assert_close(p.detach(), reference, rtol=1e-5, atol=1e-6)


def test_muon_state_is_one_buffer():
    p = torch.nn.Parameter(torch.randn(8, 4))
    p.use_muon = True
    optimizer = Muon([p], **HPARAMS)
    p.grad = torch.randn(8, 4)
    optimizer.step()
    assert set(optimizer.state[p]) == {"exp_avg"}


@pytest.mark.parametrize("shape, marked", [((4,), True), ((4, 4), False)])
def test_muon_takes_only_marked_matrices(shape, marked):
    p = torch.nn.Parameter(torch.randn(shape))
    p.use_muon = marked
    with pytest.raises(ValueError, match="use_muon"):
        Muon([p])


# ---------------------------------------------------------------------------
# MultiOptimizer
# ---------------------------------------------------------------------------


def _multi_setup(seed=0):
    """Muon on two matrices, AdamW on an embedding (decayed) and a norm (not)."""
    g = torch.Generator().manual_seed(seed)
    dense = torch.nn.Parameter(torch.randn(32, 24, generator=g) / 5)
    up = torch.nn.Parameter(torch.randn(48, 32, generator=g) / 5)
    dense.use_muon = up.use_muon = True
    embedding = torch.nn.Parameter(torch.randn(50, 32, generator=g))
    norm = torch.nn.Parameter(torch.ones(32))
    muon_opt = Muon([{"params": [dense, up]}], **HPARAMS)
    adamw = torch.optim.AdamW(
        [{"params": [embedding]}, {"params": [norm], "weight_decay": 0.0}],
        lr=0.001,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )
    return [dense, up, embedding, norm], muon_opt, adamw


def _train(params, optimizer, steps, seed):
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        for p in params:
            p.grad = torch.randn(p.shape, generator=g)
        optimizer.step()


def test_multi_optimizer_steps_each_group_with_its_optimizer():
    params, muon_opt, adamw = _multi_setup()
    combined = MultiOptimizer([muon_opt, adamw])
    ref_params, ref_muon, ref_adamw = _multi_setup()
    assert combined.param_groups == muon_opt.param_groups + adamw.param_groups
    g = torch.Generator().manual_seed(1)
    for _ in range(4):
        for p, r in zip(params, ref_params):
            p.grad = torch.randn(p.shape, generator=g)
            r.grad = p.grad.clone()
        combined.step()
        ref_muon.step()
        ref_adamw.step()
    for p, r in zip(params, ref_params):
        torch.testing.assert_close(p.detach(), r.detach())
    assert combined.state is muon_opt.state is adamw.state


def test_multi_optimizer_steps_narrowed_groups():
    # ZeRO sets param_groups to one group at a time before each step
    params, muon_opt, adamw = _multi_setup()
    combined = MultiOptimizer([muon_opt, adamw])
    ref_params, ref_muon, ref_adamw = _multi_setup()
    for p, r in zip(params, ref_params):
        p.grad = torch.ones_like(p)
        r.grad = torch.ones_like(r)
    groups = combined.param_groups
    for group in groups:
        combined.param_groups = [group]
        combined.step()
    combined.param_groups = groups
    ref_muon.step()
    ref_adamw.step()
    for p, r in zip(params, ref_params):
        torch.testing.assert_close(p.detach(), r.detach())


def test_multi_optimizer_state_dict_round_trip():
    params, muon_opt, adamw = _multi_setup()
    combined = MultiOptimizer([muon_opt, adamw])
    _train(params, combined, 3, seed=1)
    saved = deepcopy(combined.state_dict())
    saved_params = [p.detach().clone() for p in params]
    _train(params, combined, 3, seed=2)

    resumed_params, resumed_muon, resumed_adamw = _multi_setup()
    resumed = MultiOptimizer([resumed_muon, resumed_adamw])
    with torch.no_grad():
        for r, p in zip(resumed_params, saved_params):
            r.copy_(p)
    resumed.load_state_dict(saved)
    assert resumed.param_groups[0] is resumed_muon.param_groups[0]
    assert resumed.state is resumed_muon.state is resumed_adamw.state
    _train(resumed_params, resumed, 3, seed=2)
    for p, r in zip(params, resumed_params):
        torch.testing.assert_close(p.detach(), r.detach())


# ---------------------------------------------------------------------------
# Multi-process tests (gloo on CPU)
# ---------------------------------------------------------------------------


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(worker, nprocs, *args):
    context = multiprocessing.get_context("spawn")
    port = _free_port()
    with ProcessPoolExecutor(nprocs, mp_context=context) as pool:
        futures = [
            pool.submit(worker, rank, nprocs, port, *args) for rank in range(nprocs)
        ]
        return [f.result(timeout=600) for f in futures]


def _init_dist(rank, world_size, port):
    import deepspeed

    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
    )
    torch.set_num_threads(1)
    deepspeed.init_distributed(dist_backend="gloo", auto_mpi_discovery=False)


def _grad_module():
    """Matrices (one with a fused QKV), an embedding, a norm and a bias."""
    _, fused, shapes, _ = _qkv_setup(False)
    g = torch.Generator().manual_seed(2)
    module = torch.nn.Module()
    module.embedding = torch.nn.Parameter(torch.randn(50, 32, generator=g))
    module.qkv = torch.nn.Parameter(fused.clone())
    module.qkv.use_muon, module.qkv.qkv_split_shapes = True, shapes
    module.dense = torch.nn.Parameter(torch.randn(32, 32, generator=g) / 6)
    module.dense.use_muon = True
    module.up = torch.nn.Parameter(torch.randn(80, 32, generator=g) / 6)
    module.up.use_muon = True
    module.norm = torch.nn.Parameter(torch.ones(32))
    module.bias = torch.nn.Parameter(torch.zeros(80))
    return module


def _optimizer(module, nesterov=True):
    """Muon for the matrices and AdamW for the rest, as get_optimizer builds them."""
    muon_opt = Muon(
        [{"params": [module.qkv, module.dense, module.up]}],
        nesterov=nesterov,
        **HPARAMS,
    )
    adamw = torch.optim.AdamW(
        [
            {"params": [module.embedding]},
            {"params": [module.norm, module.bias], "weight_decay": 0.0},
        ],
        lr=0.001,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )
    return MultiOptimizer([muon_opt, adamw])


class _GradModel(torch.nn.Module):
    """loss = sum_p <p, G_p(step)>, so every rank gets exactly the gradients G_p."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, step):
        loss = 0
        for p, grad in zip(self.module.parameters(), _grads(int(step), self.module)):
            loss = loss + (p.float() * grad).sum()
        return loss


def _grads(step, module):
    g = torch.Generator().manual_seed(1000 + step)
    # bf16-representable, so bf16 training sees them exactly
    return [
        (torch.randn(p.shape, generator=g) * 0.05).bfloat16().float()
        for p in module.parameters()
    ]


def _deepspeed_worker(rank, world_size, port, mode):
    import deepspeed
    import torch.distributed as dist

    _init_dist(rank, world_size, port)
    module = _grad_module()
    bf16 = mode != "fp32"
    reference = _grad_module()
    with torch.no_grad():
        for r, p in zip(reference.parameters(), module.parameters()):
            r.copy_(p.bfloat16().float() if bf16 else p)
    ref_optimizer = _optimizer(reference)

    optimizer = _optimizer(module)
    config = {
        "train_micro_batch_size_per_gpu": 1,
        "zero_allow_untested_optimizer": True,
        "zero_optimization": {
            "stage": {"fp32": 0, "bf16": 0, "zero1": 1, "zero2": 2}[mode],
            # Small buckets, so partitions split matrices mid-row
            "reduce_bucket_size": 500,
            "allgather_bucket_size": 500,
        },
    }
    if bf16:
        config["bf16"] = {"enabled": True}
        config["data_types"] = {"grad_accum_dtype": "fp32"}
    engine, ds_optimizer, _, _ = deepspeed.initialize(
        model=_GradModel(module), optimizer=optimizer, config=config
    )
    for step in range(1, 6):
        engine.backward(engine(torch.tensor(step)))
        engine.step()
        for r, grad in zip(reference.parameters(), _grads(step, reference)):
            r.grad = grad
        ref_optimizer.step()

    worst = 0.0
    for p, r in zip(module.parameters(), reference.parameters()):
        full = p.get_full_hp_param() if mode != "fp32" else p.detach()
        worst = max(worst, (full.float() - r).abs().max().item())
    result = dict(
        wrapper=type(ds_optimizer).__name__,
        partitioned=bool(optimizer.optimizers[0]._layouts),
        worst=worst,
        moved=min(
            (p.detach().float() - q).abs().max().item()
            for p, q in zip(module.parameters(), _grad_module().parameters())
        ),
    )
    dist.barrier()
    return result


@pytest.mark.parametrize(
    "mode, wrapper",
    [
        ("fp32", "MultiOptimizer"),
        ("bf16", "BF16_Optimizer"),
        ("zero1", "BF16_Optimizer"),
        ("zero2", "DeepSpeedZeroOptimizer"),
    ],
)
def test_deepspeed_partitions_match_whole_parameters(mode, wrapper):
    for result in _spawn(_deepspeed_worker, 2, mode):
        assert result["wrapper"] == wrapper
        assert result["partitioned"] == (mode != "fp32")
        assert result["worst"] < 1e-6
        assert result["moved"] > 1e-3


def _neox_config(**overrides):
    from tests.common import BASE_CONFIG

    config = deepcopy(BASE_CONFIG)
    config.update(
        global_num_gpus=1,
        hidden_size=64,
        num_layers=2,
        num_attention_heads=4,
        seq_length=16,
        max_position_embeddings=16,
        pipe_parallel_size=0,
        use_cpu_initialization=True,
        precision="fp32",
        checkpoint_activations=False,
        partition_activations=False,
        tokenizer_type="CharLevelTokenizer",
        attention_config=[[["global"], "all"]],
        norm="rmsnorm",
        activation="swiglu",
        intermediate_size=384,  # gated width 128 per branch, divisible by TP
        use_qk_norm=True,
        qk_norm_separate=True,
        use_bias_in_attn_linear="none",
        use_bias_in_mlp=False,
        init_method="fan_in",
        output_layer_init_method="fan_in",
        weight_decay=0.01,
        gradient_clipping=1.0,
        zero_optimization={"stage": 0},
        optimizer={
            "type": "muon",
            "params": {"lr": 0.02, "fp32_matmul_prec": "highest"},
        },
        muon_scalar_optimizer={
            "type": "adam",
            "params": {"lr": 0.002, "betas": [0.9, 0.95]},
        },
    )
    config.update(overrides)
    return config


def _stub_apex():
    """CPU stand-in for Apex FusedAdam (AdamW), which NeoX's adam type builds first."""
    import sys
    import types

    apex = types.ModuleType("apex")
    apex.optimizers = types.ModuleType("apex.optimizers")
    apex.optimizers.FusedAdam = torch.optim.AdamW
    sys.modules.update({"apex": apex, "apex.optimizers": apex.optimizers})


def _neox_model(tp, config):
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
    from megatron import mpu
    from megatron.model import GPT2ModelPipe
    from megatron.neox_arguments import NeoXArgs

    config = dict(config, model_parallel_size=tp, global_num_gpus=tp)
    args = NeoXArgs.from_dict(config)
    args.build_tokenizer()
    topology = PipeModelDataParallelTopology(num_pp=1, num_mp=tp, num_dp=1)
    mpu.initialize_model_parallel(tp, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(1234)
    torch.manual_seed(0)
    return args, GPT2ModelPipe(neox_args=args, topology=topology).to_sequential()


def _load_sharded(model, full_state, rank, world_size):
    """Load a one-rank state dict into this rank's shards. NeoX's CPU init splits the
    gated MLP's master weight in another order than its forward uses, so a sharded
    model isn't the same function as a one-rank model with the same seed."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            full = full_state[name]
            if "linear1" in name and full.shape[0] != p.shape[0]:
                halves = [h.chunk(world_size)[rank] for h in full.chunk(2)]
                full = torch.cat(halves)
            elif getattr(p, "model_parallel", False) and full.shape != p.shape:
                full = full.chunk(world_size, dim=p.partition_dim)[rank]
            p.copy_(full)


def _neox_tp_worker(rank, world_size, port, config, state_path):
    import torch.distributed as dist
    from megatron.model.gpt2_model import cross_entropy
    from megatron.training import get_optimizer

    _init_dist(rank, world_size, port)
    _stub_apex()
    args, model = _neox_model(world_size, config)
    if world_size == 1:
        torch.save(model.state_dict(), state_path)
    else:
        _load_sharded(model, torch.load(state_path), rank, world_size)
    optimizer, _ = get_optimizer(model, args)
    tokens = torch.randint(0, 256, (4, 17), generator=torch.Generator().manual_seed(1))
    inputs = (
        tokens[:, :-1],
        torch.arange(16).expand(4, -1),
        torch.ones(1, 1, 16, 16).tril() < 0.5,
    )
    labels = (tokens[:, 1:], torch.ones(4, 16))
    losses = []
    for _ in range(4):
        loss = cross_entropy(model(inputs), labels)
        losses.append(loss.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    losses.append(cross_entropy(model(inputs), labels).item())
    dist.barrier()
    return losses


@pytest.mark.parametrize(
    "tp_mode, exclude",
    [("duplicated", None), ("distributed", None), ("duplicated", [])],
)
def test_tensor_parallel_neox_model_matches_one_rank(tmp_path, tp_mode, exclude):
    config = _neox_config(muon_2d_exclude=exclude)
    config["optimizer"]["params"]["tp_mode"] = tp_mode
    state_path = str(tmp_path / "model.pt")
    (single,) = _spawn(_neox_tp_worker, 1, config, state_path)
    sharded = _spawn(_neox_tp_worker, 2, config, state_path)
    assert single[-1] < single[0]
    for losses in sharded:
        assert losses == pytest.approx(single, rel=1e-5, abs=1e-5)


def test_blockwise_tensor_parallel_differs_from_one_rank(tmp_path):
    # Blockwise orthogonalizes each shard, so its update depends on the TP size
    config = _neox_config()
    config["optimizer"]["params"]["tp_mode"] = "blockwise"
    state_path = str(tmp_path / "model.pt")
    (single,) = _spawn(_neox_tp_worker, 1, config, state_path)
    sharded = _spawn(_neox_tp_worker, 2, config, state_path)
    assert sharded[0][0] == pytest.approx(single[0], rel=1e-5)
    assert sharded[0][-1] != pytest.approx(single[-1], rel=1e-5)


def _mark_worker(rank, world_size, port, num_kv_heads):
    """qkv_split_shapes cut the fused projection where the forward pass does."""
    import torch.distributed as dist
    from megatron.model.transformer import ParallelMLP, ParallelSelfAttention
    from megatron.model.utils import mark_muon_params

    _init_dist(rank, world_size, port)
    _, model = _neox_model(1, _neox_config(num_kv_heads=num_kv_heads))
    mark_muon_params(model)
    attention = next(m for m in model.modules() if isinstance(m, ParallelSelfAttention))
    mlp = next(m for m in model.modules() if isinstance(m, ParallelMLP))

    captured = {}

    def capture_qk(q, k):
        captured["q"], captured["k"] = q, k
        return q, k

    def capture_v(v):
        captured["v"] = v
        return v

    attention.qk_norm = capture_qk
    attention.v_norm = capture_v
    weight = attention.query_key_value.weight
    shapes = weight.qkv_split_shapes
    rows, cols = weight.shape
    groups = rows // sum(shapes)
    original = weight.detach().clone()
    x = torch.randn(16, 2, 64)
    mask = torch.ones(1, 1, 16, 16).tril() < 0.5
    feeds = []
    for j in range(3):
        with torch.no_grad():
            kept = torch.zeros(groups, sum(shapes), cols)
            view = original.view(groups, sum(shapes), cols)
            start = sum(shapes[:j])
            kept[:, start : start + shapes[j]] = view[:, start : start + shapes[j]]
            weight.copy_(kept.view(rows, cols))
        attention(x, mask)
        feeds.append([bool(captured[n].abs().sum() > 0) for n in ("q", "k", "v")])

    marked = {n for n, p in model.named_parameters() if getattr(p, "use_muon", False)}
    result = dict(
        feeds=feeds,
        marked=sorted(marked),
        linear1_whole=not hasattr(mlp.linear1.weight, "qkv_split_shapes"),
    )
    dist.barrier()
    return result


def _marked_worker(rank, world_size, port, overrides):
    import torch.distributed as dist
    from megatron.model.utils import mark_muon_params

    _init_dist(rank, world_size, port)
    config = _neox_config(**overrides)
    args, model = _neox_model(1, config)
    mark_muon_params(model, args.muon_2d_exclude)
    # up to the layer index stripped: "...2.attention.dense.weight" -> "attention.dense.weight"
    marked = set()
    for n, p in model.named_parameters():
        if getattr(p, "use_muon", False):
            parts = n.split(".")
            index = next(i for i, part in enumerate(parts) if part.isdigit())
            marked.add(".".join(parts[index + 1 :]))
    result = dict(exclude=args.muon_2d_exclude, marked=sorted(marked))
    dist.barrier()
    return result


ATTENTION = {"attention.query_key_value.weight", "attention.dense.weight"}
MLP = {"mlp.linear1.weight", "mlp.linear2.weight"}
EMBEDDING = {"word_embeddings.weight"}
OUTPUT = {"final_linear.weight"}


@pytest.mark.parametrize(
    "overrides, exclude, marked",
    [
        ({}, ["input_embeddings", "output_layer"], ATTENTION | MLP),
        (dict(muon_2d_exclude=[]), [], ATTENTION | MLP | EMBEDDING | OUTPUT),
        (
            dict(muon_2d_exclude=["output_layer"]),
            ["output_layer"],
            ATTENTION | MLP | EMBEDDING,
        ),
        (
            dict(muon_2d_exclude=["input_embeddings", "output_layer", "attention"]),
            ["input_embeddings", "output_layer", "attention"],
            MLP,
        ),
        (dict(muon_2d_exclude=["mlp"]), ["mlp"], ATTENTION | EMBEDDING | OUTPUT),
        (
            dict(pos_emb="learned"),
            ["input_embeddings", "position_embeddings", "output_layer"],
            ATTENTION | MLP,
        ),
        (
            dict(pos_emb="learned", muon_2d_exclude=["output_layer"]),
            ["output_layer"],
            ATTENTION | MLP | EMBEDDING | {"position_embeddings.weight"},
        ),
        # Tied weights: the embedding is also the output layer
        (
            dict(no_weight_tying=False, muon_2d_exclude=[]),
            [],
            ATTENTION | MLP | EMBEDDING,
        ),
        (
            dict(no_weight_tying=False),
            ["input_embeddings", "output_layer"],
            ATTENTION | MLP,
        ),
    ],
)
def test_muon_2d_exclude(overrides, exclude, marked):
    (result,) = _spawn(_marked_worker, 1, overrides)
    assert result["exclude"] == exclude
    assert set(result["marked"]) == marked


@pytest.mark.parametrize("num_kv_heads", [None, 2])
def test_mark_muon_params(num_kv_heads):
    (result,) = _spawn(_mark_worker, 1, num_kv_heads)
    assert result["feeds"] == [
        [True, False, False],
        [False, True, False],
        [False, False, True],
    ]
    suffixes = sorted({".".join(n.split(".")[-3:]) for n in result["marked"]})
    assert suffixes == [
        "attention.dense.weight",
        "attention.query_key_value.weight",
        "mlp.linear1.weight",
        "mlp.linear2.weight",
    ]
    assert result["linear1_whole"]


def _routing_worker(
    rank, world_size, port, scalar, weight_decay=0.01, muon_2d_exclude=None
):
    import torch.distributed as dist
    from megatron.training import get_learning_rate_scheduler, get_optimizer

    _init_dist(rank, world_size, port)
    _stub_apex()
    config = _neox_config(
        muon_scalar_optimizer=scalar,
        weight_decay=weight_decay,
        muon_2d_exclude=muon_2d_exclude,
    )
    args, model = _neox_model(1, config)
    optimizer, param_groups = get_optimizer(model, args)
    scheduler = get_learning_rate_scheduler(optimizer, args)
    scheduler.step(5)
    inner = getattr(optimizer, "optimizers", [optimizer])
    groups = []
    for opt in inner:
        for g in opt.param_groups:
            groups.append(
                dict(
                    optimizer=type(opt).__name__,
                    muon=sorted({getattr(p, "use_muon", False) for p in g["params"]}),
                    shapes=[tuple(p.shape) for p in g["params"]],
                    lr=g["lr"],
                    weight_decay=g["weight_decay"],
                    extra={k: g[k] for k in ("betas", "momentum") if k in g},
                )
            )
    result = dict(
        combined=type(optimizer).__name__,
        groups=groups,
        returned=len(param_groups),
        muon_lr=optimizer.param_groups[0]["lr"],
    )
    dist.barrier()
    return result


def test_muon_scalar_optimizer_routing():
    scalar = {
        "type": "lion",
        "params": {"lr": 0.001, "betas": [0.9, 0.99], "weight_decay": 0.2},
    }
    (result,) = _spawn(_routing_worker, 1, scalar)
    assert result["combined"] == "MultiOptimizer"
    muon_groups = [g for g in result["groups"] if g["optimizer"] == "Muon"]
    lion_groups = [g for g in result["groups"] if g["optimizer"] == "Lion"]
    assert len(muon_groups) + len(lion_groups) == result["returned"] == 3
    assert [g["muon"] for g in muon_groups] == [[True]]
    assert all(g["muon"] == [False] for g in lion_groups)
    # Lion follows the schedule at 0.001 / 0.02 of the Muon lr
    muon_lr = result["muon_lr"]
    assert 0 < muon_lr < 0.02
    assert muon_groups[0]["lr"] == muon_lr and muon_groups[0]["weight_decay"] == 0.01
    assert sorted(g["weight_decay"] for g in lion_groups) == [0.0, 0.2]
    for g in lion_groups:
        assert g["lr"] == pytest.approx(muon_lr * 0.05)
        assert g["extra"]["betas"] == [0.9, 0.99]


def test_excluded_matrices_use_the_scalar_optimizer():
    (result,) = _spawn(_routing_worker, 1, None, 0.01, ["input_embeddings", "mlp"])
    muon = [g for g in result["groups"] if g["optimizer"] == "Muon"]
    scalar = [g for g in result["groups"] if g["optimizer"] != "Muon"]
    # The output layer (vocab padded to 512) stays with Muon
    assert [g["shapes"] for g in muon] == [[(192, 64), (64, 64)] * 2 + [(512, 64)]]
    assert sorted(s for g in scalar for s in g["shapes"] if len(s) == 2) == sorted(
        [(256, 64), (64, 128)] * 2 + [(512, 64)]
    )


def test_scalar_weight_decay_without_muon_weight_decay():
    scalar = {"type": "sgd", "params": {"weight_decay": 0.1}}
    (result,) = _spawn(_routing_worker, 1, scalar, 0.0)
    muon_groups = [g for g in result["groups"] if g["optimizer"] == "Muon"]
    sgd_groups = [g for g in result["groups"] if g["optimizer"] == "SGD"]
    assert [g["weight_decay"] for g in muon_groups] == [0.0]
    assert sorted(g["weight_decay"] for g in sgd_groups) == [0.0, 0.1]


def test_weight_decay_exclude_allowed_with_only_scalar_weight_decay():
    from megatron.neox_arguments import NeoXArgs

    config = _neox_config(
        weight_decay=0.0,
        weight_decay_exclude=["norms", "biases", "input_embeddings"],
        muon_scalar_optimizer={"type": "adam", "params": {"weight_decay": 0.1}},
    )
    args = NeoXArgs.from_dict(config)
    assert args.weight_decay_exclude == ["norms", "biases", "input_embeddings"]
    config["muon_scalar_optimizer"]["params"]["weight_decay"] = 0.0
    with pytest.raises(ValueError, match="cannot be set when"):
        NeoXArgs.from_dict(config)


def test_muon_scalar_optimizer_defaults_to_adam():
    (result,) = _spawn(_routing_worker, 1, None)
    scalar_groups = [g for g in result["groups"] if g["optimizer"] != "Muon"]
    assert {g["optimizer"] for g in scalar_groups} == {"AdamW"}  # the Apex stub
    for g in scalar_groups:
        assert g["lr"] == pytest.approx(result["muon_lr"])
        assert tuple(g["extra"]["betas"]) == (0.9, 0.999)
    assert sorted(g["weight_decay"] for g in scalar_groups) == [0.0, 0.01]


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(precision="fp16"), "fp32 and bfloat16"),
        (dict(zero_optimization={"stage": 3}), "ZeRO stages 0-2"),
        (
            dict(
                zero_optimization={"stage": 2, "offload_optimizer": {"device": "cpu"}}
            ),
            "offload",
        ),
        (dict(te_columnparallel=True), "Transformer Engine"),
        (
            dict(parameterization="mup", mup_base_hidden_size=32),
            "adam and lion optimizers",
        ),
        (
            dict(muon_scalar_optimizer={"type": "sm3", "params": {}}),
            '"adam", "lion" or "sgd"',
        ),
        (
            dict(muon_scalar_optimizer={"type": "adam", "lr": 0.1}),
            'must be {"type"',
        ),
        (
            dict(muon_scalar_optimizer={"type": "adam", "params": {"lr": -1.0}}),
            "lr must be positive",
        ),
        (
            dict(optimizer={"type": "muon", "params": {"lr": 0.02, "eps": 1e-8}}),
            "muon_scalar_optimizer",
        ),
        (
            dict(optimizer={"type": "adam", "params": {"lr": 0.001}}),
            "only applies with optimizer type muon",
        ),
        (
            dict(
                optimizer={"type": "adam", "params": {"lr": 0.001}},
                muon_scalar_optimizer=None,
                muon_2d_exclude=["mlp"],
            ),
            "muon_2d_exclude only applies with optimizer type muon",
        ),
        (dict(muon_2d_exclude=["norms"]), "Unknown `muon_2d_exclude` group"),
        (
            dict(no_weight_tying=False, muon_2d_exclude=["input_embeddings"]),
            "List both 'input_embeddings' and 'output_layer'",
        ),
        (
            dict(muon_2d_exclude=["position_embeddings"]),
            "requires learned position",
        ),
    ],
)
def test_validation_rejects_unsupported_configs(overrides, message):
    from megatron.neox_arguments import NeoXArgs

    with pytest.raises(ValueError, match=message):
        NeoXArgs.from_dict(_neox_config(**overrides))


def test_validation_accepts_bf16_zero1():
    from megatron.neox_arguments import NeoXArgs

    args = NeoXArgs.from_dict(
        _neox_config(precision="bfloat16", zero_optimization={"stage": 1})
    )
    assert args.optimizer_type == "muon"
