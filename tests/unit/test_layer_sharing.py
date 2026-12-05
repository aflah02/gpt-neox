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

"""Layers that share parameters: num_unique_layers and param_sharing_style."""

import multiprocessing
import os
import socket
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import pytest
import torch

from megatron.neox_arguments import NeoXArgs

pytestmark = pytest.mark.cpu

PATTERNS = {"grouped": [0, 1, 0, 1], "spaced": [0, 0, 1, 1]}


def _args(**overrides):
    config = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        num_layers=4,
        hidden_size=8,
        num_attention_heads=4,
        seq_length=8,
        max_position_embeddings=8,
    )
    config.update(overrides)
    return NeoXArgs(**config)


@pytest.mark.parametrize(
    ("style", "expected"),
    [("grouped", [0, 1, 2, 0, 1, 2]), ("spaced", [0, 0, 1, 1, 2, 2])],
)
def test_unique_layer_index(style, expected):
    args = _args(num_layers=6, num_unique_layers=3, param_sharing_style=style)
    assert args.shares_layer_parameters()
    assert [args.get_unique_layer_index(i) for i in range(6)] == expected


@pytest.mark.parametrize("num_unique_layers", [None, 4])
def test_no_sharing_without_fewer_unique_layers(num_unique_layers):
    args = _args(num_unique_layers=num_unique_layers, param_sharing_style="spaced")
    assert not args.shares_layer_parameters()
    assert [args.get_unique_layer_index(i) for i in range(4)] == [0, 1, 2, 3]


def test_shared_layers_need_one_attention_type():
    # layers 0, 2 are attention and 1, 3 gMLP: grouped sharing pairs like with like
    alternating = [[["global", "gmlp"], 2]]
    _args(num_unique_layers=2, attention_config=alternating)
    with pytest.raises(ValueError, match="same attention type"):
        _args(
            num_unique_layers=2,
            param_sharing_style="spaced",
            attention_config=alternating,
        )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (dict(num_unique_layers=0), "at least 1"),
        (dict(num_unique_layers=3), "divisible"),
        (dict(num_unique_layers=2, moe_num_experts=2), "MoE"),
        (
            dict(num_unique_layers=2, global_num_gpus=2, pipe_parallel_size=2),
            "pipe_parallel_size > 1",
        ),
        (
            dict(num_unique_layers=2, attention_config=[[["rwkv"], 4]]),
            "RWKV",
        ),
        (
            dict(num_unique_layers=2, param_sharing_style="interleaved"),
            "types cannot be validated",
        ),
    ],
)
def test_invalid_sharing_is_rejected(overrides, match):
    with pytest.raises(ValueError, match=match):
        _args(**overrides)


def _init_distributed(port):
    import deepspeed
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
    from megatron import mpu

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


def _model_args(**overrides):
    from tests.common import BASE_CONFIG

    config = deepcopy(BASE_CONFIG)
    config.update(
        global_num_gpus=1,
        num_layers=4,
        hidden_size=16,
        num_attention_heads=4,
        seq_length=8,
        max_position_embeddings=8,
        use_cpu_initialization=True,
        precision="fp32",
        checkpoint_activations=False,
        partition_activations=False,
        tokenizer_type="CharLevelTokenizer",
        attention_config=[[["global"], "all"]],
        no_weight_tying=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    config.update(overrides)
    args = NeoXArgs.from_dict(config)
    args.build_tokenizer()
    return args


def _sharing_pattern(layers):
    from megatron.model.transformer import SharedParallelTransformerLayerPipe

    shared = [l for l in layers if isinstance(l, SharedParallelTransformerLayerPipe)]
    unique = list(dict.fromkeys(shared))
    assert all(layer.num_uses == shared.count(layer) for layer in unique)
    return [unique.index(layer) for layer in shared]


def _num_params(model):
    return sum(p.numel() for p in model.parameters())


def _check_model(port):
    from megatron.model import GPT2ModelPipe

    topology = _init_distributed(port)
    two_layers = GPT2ModelPipe(_model_args(num_layers=2), topology=topology)
    tokens = torch.randint(0, 256, (2, 8), generator=torch.Generator().manual_seed(1))
    positions = torch.arange(8).expand(2, -1)
    mask = torch.ones(1, 1, 8, 8).tril() < 0.5

    for style, pattern in PATTERNS.items():
        args = _model_args(num_unique_layers=2, param_sharing_style=style)
        pipe = GPT2ModelPipe(args, topology=topology)
        assert _sharing_pattern(pipe.forward_funcs) == pattern
        assert _num_params(pipe) == _num_params(two_layers)
        model = pipe.to_sequential()
        assert _sharing_pattern(model.sequential) == pattern
        assert _num_params(model) == _num_params(two_layers)

        # an unshared model with the shared weights copied to each depth computes the same
        unshared = GPT2ModelPipe(_model_args(), topology=topology).to_sequential()
        unshared.load_state_dict(model.state_dict())
        with torch.no_grad():
            expected = unshared((tokens, positions, mask))
            torch.testing.assert_close(model((tokens, positions, mask)), expected)

        for m in (pipe, model):
            _check_cached_decoding(m, tokens, positions, mask)


def _check_cached_decoding(model, tokens, positions, mask):
    """Decoding token by token with the KV cache gives the logits of a full forward,
    which needs one cache per depth that a shared layer runs at."""
    model.inference_mode(use_cache=False)
    with torch.no_grad():
        expected = model((tokens, positions, mask))
        model.inference_mode(use_cache=True)
        model.clear_cache()
        logits = [model((tokens[:, :5], positions[:, :5], mask[..., :5, :5]))]
        for t in range(5, 8):
            step = tokens[:, t : t + 1], positions[:, t : t + 1]
            logits.append(model((*step, mask[..., t : t + 1, : t + 1])))
    torch.testing.assert_close(torch.cat(logits, dim=1), expected)


def test_model_shares_layers():
    context = multiprocessing.get_context("spawn")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with ProcessPoolExecutor(1, mp_context=context) as pool:
        pool.submit(_check_model, port).result()
