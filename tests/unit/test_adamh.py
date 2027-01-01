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

"""AdamH (megatron.optimizers.AdamH) against Levanter's update rule."""

import multiprocessing
import os
import socket
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import pytest
import torch

from megatron.optimizers import AdamH

pytestmark = pytest.mark.cpu

HPARAMS = dict(lr=0.0063, adam_lr=0.000656, betas=(0.9, 0.98), eps=1e-8)


def _reference_step(matrices, others, grads, state, step, max_grad_norm):
    """Levanter's AdamH on separate matrices (levanter/optim/adamh.py and
    norm_preserving_update), and plain Adam on the rest. Clipping is by the global
    norm of each kind, as in its optax.multi_transform."""
    lr, adam_lr, (b1, b2), eps = (
        HPARAMS["lr"],
        HPARAMS["adam_lr"],
        HPARAMS["betas"],
        HPARAMS["eps"],
    )
    for kind, params in (("adamh", matrices), ("adam", others)):
        kind_grads = [grads[id(p)] for p in params]
        if max_grad_norm:
            norm = torch.sqrt(sum((g.double() ** 2).sum() for g in kind_grads))
            if norm >= max_grad_norm:
                kind_grads = [g / norm * max_grad_norm for g in kind_grads]
        for p, g in zip(params, kind_grads):
            m, v = state.setdefault(id(p), (torch.zeros_like(p), torch.zeros_like(p)))
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            u = (m / (1 - b1**step)) / ((v / (1 - b2**step)).sqrt() + eps)
            if kind == "adam":
                p.sub_(adam_lr * u)
                continue
            p_norm = p.norm()
            new = p - lr * u * p_norm / torch.clamp(u.norm(), min=1e-10)
            p.copy_(new / new.norm() * p_norm)


def _fused_setup(seed=0):
    """Separate matrices and the same values fused the way NeoX stores them."""
    g = torch.Generator().manual_seed(seed)
    hidden, heads, head_dim, kv_heads, ffn = 32, 4, 8, 2, 40

    def matrix(rows, cols):
        return torch.randn(rows, cols, generator=g) / cols**0.5

    mha = [matrix(heads * head_dim, hidden) for _ in range(3)]
    gqa = [matrix(heads * head_dim, hidden)] + [
        matrix(kv_heads * head_dim, hidden) for _ in range(2)
    ]
    gated = [matrix(ffn, hidden) for _ in range(2)]
    dense, down = matrix(hidden, heads * head_dim), matrix(hidden, ffn)
    embedding, norm = matrix(50, hidden), torch.ones(hidden)

    # MHA rows are [head, (q, k, v), head_dim]
    mha_fused = torch.stack([m.view(heads, head_dim, hidden) for m in mha], dim=1)
    mha_fused = mha_fused.reshape(3 * heads * head_dim, hidden)
    fused = {
        "mha": (
            mha_fused,
            tuple(
                ((3 * h + j) * head_dim, (3 * h + j + 1) * head_dim, j)
                for h in range(heads)
                for j in range(3)
            ),
        ),
        "gqa": (
            torch.cat(gqa),
            ((0, 32, 0), (32, 48, 1), (48, 64, 2)),
        ),
        "gated": (torch.cat(gated), ((0, ffn, 0), (ffn, 2 * ffn, 1))),
        "dense": (dense, ((0, hidden, 0),)),
        "down": (down, ((0, hidden, 0),)),
        "embedding": (embedding, None),
        "norm": (norm, None),
    }
    separate = [*mha, *gqa, *gated, dense, down]

    def unfuse(name, tensor):
        if name == "mha":
            return list(
                tensor.view(heads, 3, head_dim, hidden)
                .transpose(0, 1)
                .reshape(3, -1, hidden)
            )
        if name == "gqa":
            return list(tensor.split([32, 16, 16]))
        if name == "gated":
            return list(tensor.split([ffn, ffn]))
        return [tensor]

    return fused, separate, [embedding, norm], unfuse


def _fused_params(fused):
    params = {}
    for name, (value, row_blocks) in fused.items():
        p = torch.nn.Parameter(value.clone())
        if row_blocks is not None:
            p.adamh_row_blocks = row_blocks
        params[name] = p
    return params


@pytest.mark.parametrize("max_grad_norm", [0.0, 0.1])
def test_matches_levanter_on_separate_matrices(max_grad_norm):
    fused, separate, others, unfuse = _fused_setup()
    params = _fused_params(fused)
    optimizer = AdamH(list(params.values()), max_grad_norm=max_grad_norm, **HPARAMS)
    ref_matrices = [m.clone() for m in separate]
    ref_others = [o.clone() for o in others]
    ref_state = {}

    g = torch.Generator().manual_seed(1)
    for step in range(1, 11):
        ref_grads = {}
        for name, p in params.items():
            p.grad = torch.randn(p.shape, generator=g) * 0.05
        grads_by_name = {n: unfuse(n, p.grad) for n, p in params.items()}
        flat = [grads_by_name[n] for n in ("mha", "gqa", "gated", "dense", "down")]
        for m, grad in zip(ref_matrices, [t for ts in flat for t in ts]):
            ref_grads[id(m)] = grad
        for o, name in zip(ref_others, ("embedding", "norm")):
            ref_grads[id(o)] = params[name].grad
        optimizer.step()
        _reference_step(
            ref_matrices, ref_others, ref_grads, ref_state, step, max_grad_norm
        )

    ours = [
        t
        for n in ("mha", "gqa", "gated", "dense", "down")
        for t in unfuse(n, params[n].detach())
    ]
    for got, want in zip(ours, ref_matrices):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    for name, want in zip(("embedding", "norm"), ref_others):
        torch.testing.assert_close(params[name].detach(), want, rtol=1e-5, atol=1e-6)


def test_each_block_keeps_its_norm():
    fused, separate, _, unfuse = _fused_setup()
    params = _fused_params(fused)
    norms = [m.norm() for m in separate]
    optimizer = AdamH(list(params.values()), **dict(HPARAMS, lr=0.1))
    for _ in range(5):
        for p in params.values():
            p.grad = torch.randn_like(p)
        optimizer.step()
    after = [
        t.norm()
        for n in ("mha", "gqa", "gated", "dense", "down")
        for t in unfuse(n, params[n].detach())
    ]
    torch.testing.assert_close(torch.stack(after), torch.stack(norms))
    assert not torch.equal(params["mha"].detach(), fused["mha"][0])


def test_rejects_bad_row_blocks():
    p = torch.nn.Parameter(torch.randn(6, 4))
    p.adamh_row_blocks = ((0, 3, 0), (4, 6, 1))
    with pytest.raises(ValueError, match="cover the rows"):
        AdamH([p])
    p.adamh_row_blocks = ((0, 3, 0),)
    with pytest.raises(ValueError, match="all 6 rows"):
        AdamH([p])


def test_clipping_needs_one_param_group():
    a, b = torch.nn.Parameter(torch.randn(3, 3)), torch.nn.Parameter(torch.randn(3))
    with pytest.raises(ValueError, match="one param group"):
        AdamH([{"params": [a]}, {"params": [b]}], max_grad_norm=1.0)
    AdamH([{"params": [a]}, {"params": [b]}])


def test_adam_lr_follows_the_scheduler():
    # The scheduler only sets group["lr"]; the Adam step scales with it
    p = torch.nn.Parameter(torch.zeros(4))
    optimizer = AdamH([p], lr=0.01, adam_lr=0.002)
    optimizer.param_groups[0]["lr"] = 0.005
    p.grad = torch.ones(4)
    optimizer.step()
    torch.testing.assert_close(p.detach(), torch.full((4,), -0.001), rtol=1e-4, atol=0)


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


def _grad_model_setup():
    fused, _, _, _ = _fused_setup()
    module = torch.nn.Module()
    for name, p in _fused_params(fused).items():
        module.register_parameter(name, p)
    return module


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
    kwargs = dict(HPARAMS, max_grad_norm=0.1)
    module = _grad_model_setup()
    bf16 = mode != "fp32"
    reference = _grad_model_setup()
    with torch.no_grad():
        for r, p in zip(reference.parameters(), module.parameters()):
            r.copy_(p.bfloat16().float() if bf16 else p)
    ref_optimizer = AdamH(list(reference.parameters()), **kwargs)

    optimizer = AdamH(list(module.parameters()), **kwargs)
    config = {
        "train_micro_batch_size_per_gpu": 1,
        "gradient_clipping": 0.0,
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
    for step in range(1, 7):
        engine.backward(engine(torch.tensor(step)))
        engine.step()
        for r, grad in zip(reference.parameters(), _grads(step, reference)):
            r.grad = grad
        ref_optimizer.step()

    partitioned = {layout.partitioned for layout in optimizer._layouts.values()}
    worst = 0.0
    for p, r in zip(module.parameters(), reference.parameters()):
        full = p.get_full_hp_param() if mode != "fp32" else p.detach()
        worst = max(worst, (full.float() - r).abs().max().item())
    result = dict(
        wrapper=type(ds_optimizer).__name__,
        partitioned=sorted(partitioned),
        worst=worst,
        norms=optimizer.grad_norms.tolist(),
        ref_norms=ref_optimizer.grad_norms.tolist(),
    )
    dist.barrier()
    return result


@pytest.mark.parametrize(
    "mode, wrapper",
    [
        ("fp32", "AdamH"),
        ("bf16", "BF16_Optimizer"),
        ("zero1", "BF16_Optimizer"),
        ("zero2", "DeepSpeedZeroOptimizer"),
    ],
)
def test_deepspeed_partitions_match_whole_parameters(mode, wrapper):
    for result in _spawn(_deepspeed_worker, 2, mode):
        assert result["wrapper"] == wrapper
        assert result["partitioned"] == [mode != "fp32"]
        assert result["worst"] < 1e-6
        assert result["norms"] == pytest.approx(result["ref_norms"], rel=1e-9)


def _pipeline_worker(rank, world_size, port):
    """Two pipeline stages hold different parameters; the clipping norms span both,
    and a tied copy that DeepSpeed marks replicated counts once."""
    import torch.distributed as dist

    _init_dist(rank, world_size, port)
    fused, _, _, _ = _fused_setup()
    params = _fused_params(fused)
    names = [["mha", "gated", "embedding"], ["gqa", "dense", "down", "norm"]][rank]
    local = [params[n] for n in names]
    tied = torch.nn.Parameter(
        torch.randn(7, 5, generator=torch.Generator().manual_seed(3))
    )
    tied.ds_pipe_replicated = rank == 1
    optimizer = AdamH(
        local + [tied],
        max_grad_norm=0.1,
        pipe_parallel_group=dist.group.WORLD,
        **HPARAMS
    )
    g = torch.Generator().manual_seed(1)
    grads = {n: torch.randn(p.shape, generator=g) for n, p in params.items()}
    tied_grad = torch.randn(7, 5, generator=g)
    for n, p in zip(names, local):
        p.grad = grads[n]
    tied.grad = tied_grad
    optimizer.step()
    result = dict(norms=optimizer.grad_norms.tolist())
    dist.barrier()
    return result


def test_pipeline_stages_share_clipping_norms():
    results = _spawn(_pipeline_worker, 2)
    fused, _, _, _ = _fused_setup()
    params = _fused_params(fused)
    g = torch.Generator().manual_seed(1)
    grads = {n: torch.randn(p.shape, generator=g) for n, p in params.items()}
    tied_grad = torch.randn(7, 5, generator=g)
    adamh = sum(
        grads[n].double().pow(2).sum() for n in ("mha", "gqa", "gated", "dense", "down")
    )
    adam = sum(grads[n].double().pow(2).sum() for n in ("embedding", "norm"))
    adam = adam + tied_grad.double().pow(2).sum()
    for result in results:
        assert result["norms"] == pytest.approx(
            [adamh.sqrt().item(), adam.sqrt().item()]
        )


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
        weight_decay=0.0,
        gradient_clipping=0.0,
        zero_optimization={"stage": 0},
        optimizer={
            "type": "adamh",
            "params": {
                "lr": 0.02,
                "adam_lr": 0.002,
                "betas": [0.9, 0.95],
                "max_grad_norm": 0.5,
            },
        },
    )
    config.update(overrides)
    return config


def _neox_model(tp, config):
    import deepspeed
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
    """Load a one-rank state dict into this rank's shards. NeoX's CPU init splits
    the gated MLP's master weight in another order than its forward uses, so a
    sharded model isn't the same function as a one-rank model with the same seed."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            full = full_state[name]
            if "linear1" in name and full.shape[0] != p.shape[0]:
                # One rank holds [x; gate]; each rank holds its slice of both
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


def test_tensor_parallel_neox_model_matches_one_rank(tmp_path):
    config = _neox_config()
    state_path = str(tmp_path / "model.pt")
    (single,) = _spawn(_neox_tp_worker, 1, config, state_path)
    sharded = _spawn(_neox_tp_worker, 2, config, state_path)
    assert single[-1] < single[0]
    for losses in sharded:
        assert losses == pytest.approx(single, rel=1e-5)


def _mark_worker(rank, world_size, port, num_kv_heads):
    """Each row block of the fused projections feeds exactly one of Q, K, V (or of
    the gated MLP's halves) in the forward pass."""
    import torch.distributed as dist
    from megatron.model.transformer import ParallelMLP, ParallelSelfAttention
    from megatron.model.utils import mark_adamh_params

    _init_dist(rank, world_size, port)
    _, model = _neox_model(1, _neox_config(num_kv_heads=num_kv_heads))
    mark_adamh_params(model)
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
    x = torch.randn(16, 2, 64)
    mask = torch.ones(1, 1, 16, 16).tril() < 0.5
    feeds = []
    blocks = sorted({b for _, _, b in weight.adamh_row_blocks})
    original = weight.detach().clone()
    for block in blocks:
        with torch.no_grad():
            weight.zero_()
            for start, end, b in weight.adamh_row_blocks:
                if b == block:
                    weight[start:end] = original[start:end]
        attention(x, mask)
        feeds.append([bool(captured[n].abs().sum() > 0) for n in ("q", "k", "v")])

    up_blocks = mlp.linear1.weight.adamh_row_blocks
    result = dict(
        feeds=feeds,
        mlp=[list(b) for b in up_blocks],
        mlp_rows=mlp.linear1.weight.shape[0],
        embedding_marked=any(
            hasattr(p, "adamh_row_blocks")
            for n, p in model.named_parameters()
            if "word_embeddings" in n or "norm" in n
        ),
        readout_marked=any(
            hasattr(p, "adamh_row_blocks")
            for n, p in model.named_parameters()
            if "final_linear" in n
        ),
    )
    dist.barrier()
    return result


@pytest.mark.parametrize("num_kv_heads", [None, 2])
def test_mark_adamh_params_splits_fused_projections(num_kv_heads):
    (result,) = _spawn(_mark_worker, 1, num_kv_heads)
    assert result["feeds"] == [
        [True, False, False],
        [False, True, False],
        [False, False, True],
    ]
    half = result["mlp_rows"] // 2
    assert result["mlp"] == [[0, half, 0], [half, 2 * half, 1]]
    assert not result["embedding_marked"]
    assert result["readout_marked"]


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(weight_decay=0.1), "weight_decay: 0"),
        (dict(gradient_clipping=1.0), "gradient_clipping: 0"),
        (dict(precision="fp16"), "fp32 and bfloat16"),
        (dict(zero_optimization={"stage": 3}), "ZeRO stages 0-2"),
        (
            dict(
                zero_optimization={"stage": 2, "offload_optimizer": {"device": "cpu"}}
            ),
            "offload",
        ),
        (dict(te_columnparallel=True), "Transformer Engine"),
        (dict(attention_config=[[["global", "mamba"], 1]]), "attention layers only"),
    ],
)
def test_validation_rejects_unsupported_configs(overrides, message):
    from megatron.neox_arguments import NeoXArgs

    with pytest.raises(ValueError, match=message):
        NeoXArgs.from_dict(_neox_config(**overrides))


def test_validation_accepts_delphi_style_config():
    from megatron.neox_arguments import NeoXArgs

    args = NeoXArgs.from_dict(
        _neox_config(precision="bfloat16", zero_optimization={"stage": 1})
    )
    assert args.optimizer_type == "adamh"
