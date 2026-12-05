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

"""Parameter sharing between transformer layers (num_unique_layers, param_sharing_style)."""

import faulthandler
import multiprocessing
import os
import socket
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from multiprocessing.connection import wait
from time import monotonic
from types import SimpleNamespace

import pytest
import torch

from megatron.model.norms import RMSNorm
from megatron.model.utils import (
    mark_norms_for_sequence_parallel_grad_sync,
    share_parameters,
)
from megatron.utils import get_unique_layer_index

pytestmark = pytest.mark.cpu

SEQ = 8
TIMEOUT_SECONDS = 300


def _config(**overrides):
    from tests.common import BASE_CONFIG

    config = deepcopy(BASE_CONFIG)
    config.update(
        global_num_gpus=1,
        hidden_size=16,
        num_layers=4,
        num_attention_heads=4,
        seq_length=SEQ,
        max_position_embeddings=SEQ,
        pipe_parallel_size=0,
        use_cpu_initialization=True,
        precision="fp32",
        checkpoint_activations=False,
        partition_activations=False,
        tokenizer_type="CharLevelTokenizer",
        attention_config=[[["global"], "all"]],
        scaled_upper_triang_masked_softmax_fusion=False,
        bias_gelu_fusion=False,
        rope_fusion=False,
        layernorm_fusion=False,
        optimizer={"type": "adam", "params": {"lr": 1e-3}},
    )
    config.update(overrides)
    return config


def _args(**overrides):
    from megatron.neox_arguments import NeoXArgs

    return NeoXArgs.from_dict(_config(**overrides))


def _owners(num_layers, num_unique_layers, style):
    """The first layer of each layer's unique layer."""
    first = {}
    return [
        first.setdefault(
            get_unique_layer_index(i, num_layers, num_unique_layers, style), i
        )
        for i in range(num_layers)
    ]


@pytest.mark.parametrize(
    ("style", "expected"),
    [("grouped", [0, 1, 2, 0, 1, 2]), ("spaced", [0, 0, 1, 1, 2, 2])],
)
def test_unique_layer_index(style, expected):
    assert [get_unique_layer_index(i, 6, 3, style) for i in range(6)] == expected
    assert [get_unique_layer_index(i, 6, None, style) for i in range(6)] == list(
        range(6)
    )


@pytest.mark.parametrize("style", ["grouped", "spaced"])
def test_arguments_accept_layers_that_match(style):
    _args(num_unique_layers=2, param_sharing_style=style)
    _args(num_unique_layers=1, param_sharing_style=style)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        # grouped shares layers 0 and 2, which are global and gmlp here
        (
            dict(
                num_unique_layers=2,
                attention_config=[[["global", "global", "gmlp", "gmlp"], 1]],
            ),
            "share parameters",
        ),
        # spaced shares layers 0 and 1, which alternate global and gmlp
        (
            dict(
                num_unique_layers=2,
                param_sharing_style="spaced",
                attention_config=[[["global", "gmlp"], "all"]],
            ),
            "share parameters",
        ),
        # spaced shares layers 0 and 1, but only even layers are MoE
        (
            dict(
                num_unique_layers=2,
                param_sharing_style="spaced",
                moe_num_experts=2,
                moe_expert_interval=2,
            ),
            "share parameters",
        ),
        (dict(num_unique_layers=3), "divisible"),
        (dict(num_unique_layers=8), "smaller or equal"),
        (dict(num_unique_layers=0), "at least 1"),
    ],
)
def test_arguments_reject_layers_that_differ(overrides, message):
    with pytest.raises(ValueError, match=message):
        _args(**overrides)


def test_arguments_reject_unknown_sharing_style():
    with pytest.raises(ValueError):
        _args(num_unique_layers=2, param_sharing_style="interleaved")


def test_share_parameters_rejects_different_modules():
    with pytest.raises(ValueError, match="weight"):
        share_parameters(torch.nn.Linear(2, 3), torch.nn.Linear(2, 4))


def test_shared_norm_gets_one_sequence_parallel_hook():
    norms = torch.nn.ModuleList([RMSNorm(4), RMSNorm(4)])
    share_parameters(norms[0], norms[1])
    mark_norms_for_sequence_parallel_grad_sync(
        norms, SimpleNamespace(sequence_parallel=True)
    )
    assert len(norms[0].scale._backward_hooks) == 1


def _init_single_rank():
    import deepspeed
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
    from megatron import mpu

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK="0",
        LOCAL_RANK="0",
        WORLD_SIZE="1",
    )
    deepspeed.init_distributed(dist_backend="gloo", auto_mpi_discovery=False)
    topology = PipeModelDataParallelTopology(num_pp=1, num_mp=1, num_dp=1)
    mpu.initialize_model_parallel(1, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(1234)
    return topology


def _build(topology, seed=0, **overrides):
    from megatron.model import GPT2ModelPipe
    from megatron.model.transformer import ParallelTransformerLayerPipe

    args = _args(**overrides)
    args.build_tokenizer()
    torch.manual_seed(seed)
    model = GPT2ModelPipe(neox_args=args, topology=topology).to_sequential()
    layers = [
        m for m in model.sequential if isinstance(m, ParallelTransformerLayerPipe)
    ]
    return model, layers


def _inputs(tokens, start=0, stop=SEQ):
    mask = torch.ones(1, 1, SEQ, SEQ).tril() < 0.5
    positions = torch.arange(SEQ).expand(tokens.size(0), -1)
    return (
        tokens[:, start:stop],
        positions[:, start:stop],
        mask[..., start:stop, :stop],
    )


def _check_sequential_model(style):
    topology = _init_single_rank()
    owners = _owners(4, 2, style)
    shared, layers = _build(topology, num_unique_layers=2, param_sharing_style=style)

    # every layer keeps its own layer number and uses its unique layer's parameters
    assert [layer.layer_number for layer in layers] == [0, 1, 2, 3]
    for layer, owner in zip(layers, owners):
        for (name, p), (owner_name, owner_p) in zip(
            layer.named_parameters(), layers[owner].named_parameters()
        ):
            assert name == owner_name and p is owner_p
    other = next(i for i, owner in enumerate(owners) if owner != 0)
    assert not {id(p) for p in layers[0].parameters()} & {
        id(p) for p in layers[other].parameters()
    }

    # the model holds as many parameters as a model with two layers
    count = lambda model: sum(p.numel() for p in model.parameters())
    assert count(shared) == count(_build(topology, num_layers=2)[0])

    # the same as a four-layer model with the shared weights copied into each layer,
    # where each shared weight gets the sum of the four-layer model's gradients
    full, full_layers = _build(topology, seed=1)
    full.load_state_dict(shared.state_dict())
    tokens = torch.randint(
        0, 256, (2, SEQ + 1), generator=torch.Generator().manual_seed(1)
    )
    for model in (shared, full):
        logits = model(_inputs(tokens))
        torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), tokens[:, 1:].flatten()
        ).backward()
    torch.testing.assert_close(shared(_inputs(tokens)), full(_inputs(tokens)))
    for i in sorted(set(owners)):
        for name, p in layers[i].named_parameters():
            expected = sum(
                dict(full_layers[j].named_parameters())[name].grad
                for j in range(4)
                if owners[j] == i
            )
            torch.testing.assert_close(p.grad, expected)

    # loading a checkpoint keeps the layers tied
    loaded, loaded_layers = _build(
        topology, seed=2, num_unique_layers=2, param_sharing_style=style
    )
    loaded.load_state_dict(shared.state_dict())
    for layer, owner in zip(loaded_layers, owners):
        for p, owner_p in zip(layer.parameters(), loaded_layers[owner].parameters()):
            assert p is owner_p
    torch.testing.assert_close(loaded(_inputs(tokens)), shared(_inputs(tokens)))

    # each layer caches its own keys and values: decoding the last token from the cache
    # gives the same logits as a full forward pass
    shared.inference_mode(use_cache=True)
    with torch.no_grad():
        shared.clear_cache()
        expected = shared(_inputs(tokens))[:, -1]
        shared.clear_cache()
        shared(_inputs(tokens, stop=SEQ - 1))
        assert layers[0].layer_past is not layers[owners.index(0, 1)].layer_past
        decoded = shared(_inputs(tokens, start=SEQ - 1))[:, -1]
    torch.testing.assert_close(decoded, expected)


@pytest.mark.parametrize("style", ["grouped", "spaced"])
def test_sequential_model_shares_layers(style):
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=context) as pool:
        pool.submit(_check_sequential_model, style).result()


def _check_pipeline_stage(rank, port, style):
    import deepspeed
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
    from megatron import mpu
    from megatron.model import GPT2ModelPipe
    from megatron.model.transformer import ParallelTransformerLayerPipe

    torch.set_num_threads(1)
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE="2",
    )
    deepspeed.init_distributed(dist_backend="gloo", auto_mpi_discovery=False)
    topology = PipeModelDataParallelTopology(num_pp=2, num_mp=1, num_dp=1)
    mpu.initialize_model_parallel(1, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(1234)

    args = _args(
        global_num_gpus=2,
        pipe_parallel_size=2,
        pipe_partition_method="type:transformer",
        num_unique_layers=2,
        param_sharing_style=style,
    )
    args.build_tokenizer()
    # initialize the stages differently, so that syncing them shows
    torch.manual_seed(rank)
    model = GPT2ModelPipe(neox_args=args, topology=topology)
    layers = [
        m for m in model.forward_funcs if isinstance(m, ParallelTransformerLayerPipe)
    ]
    assert [layer.layer_number for layer in layers] == [2 * rank, 2 * rank + 1]

    if style == "spaced":
        # layers [0, 1] and [2, 3] share parameters, and each pair is on one stage
        assert model._shared_layer_comms == []
        for p, q in zip(layers[0].parameters(), layers[1].parameters()):
            assert p is q
        return

    # grouped: layers 0 and 2, and layers 1 and 3, share parameters across the stages
    assert len(model._shared_layer_comms) == 2
    shared = [p for _, _, params in model._shared_layer_comms for p in params]
    assert {id(p) for p in shared} == {id(p) for p in model.parameters()} - {
        id(p)
        for m in model.forward_funcs
        if not isinstance(m, ParallelTransformerLayerPipe)
        and isinstance(m, torch.nn.Module)
        for p in m.parameters()
    }
    for layer in layers:
        flat = torch.cat([p.detach().flatten() for p in layer.parameters()])
        gathered = [torch.empty_like(flat) for _ in range(2)]
        torch.distributed.all_gather(gathered, flat)
        torch.testing.assert_close(gathered[0], gathered[1])
    assert all(p.ds_pipe_replicated == (rank == 1) for p in shared)

    assert [id(p) for p, _ in model.get_tied_weights_and_groups()] == [
        id(p) for p in shared
    ]
    for p in shared:
        p.grad = torch.full_like(p, rank + 1.0)
    model.allreduce_tied_weight_gradients()
    for p in shared:
        torch.testing.assert_close(p.grad, torch.full_like(p, 3.0))


def _run_pipeline_stage(rank, port, style):
    faulthandler.dump_traceback_later(TIMEOUT_SECONDS, exit=True)
    _check_pipeline_stage(rank, port, style)


@pytest.mark.parametrize("style", ["grouped", "spaced"])
def test_pipeline_stages_share_layers(style):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=_run_pipeline_stage, args=(rank, port, style))
        for rank in range(2)
    ]
    for process in processes:
        process.start()
    deadline = monotonic() + TIMEOUT_SECONDS
    try:
        # stop as soon as one stage fails, since the other then waits on it forever
        while any(p.is_alive() for p in processes) and monotonic() < deadline:
            if any(p.exitcode not in (None, 0) for p in processes):
                break
            wait([p.sentinel for p in processes if p.is_alive()], timeout=1)
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
            process.join()
    assert [p.exitcode for p in processes] == [0, 0]
