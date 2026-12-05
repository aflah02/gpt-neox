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

"""Tests for the `blocksparse` attention type (Phi-3-small's sparse layers)."""

import __future__
import ast
import faulthandler
import functools
import math
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from megatron import mpu
from megatron.model.blocksparse_attention import (
    FLEX_ATTENTION_AVAILABLE,
    BlockSparseAttention,
    blocksparse_attention_mask,
    blocksparse_mask,
    head_sliding_step,
)
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.positional_embeddings import apply_rotary_pos_emb_torch
from megatron.model.transformer import ParallelSelfAttention, ParallelTransformerLayer
from megatron.neox_arguments import NeoXArgs
from megatron.neox_arguments import arguments as neox_arguments

# Phi-3-small's blocksparse settings, with its 32 query heads
PHI3_SMALL = dict(block_size=64, num_local_blocks=16, vert_stride=8)
PHI3_SMALL_HEADS = 32
# A small pattern, so short sequences span many blocks and stripes
SMALL = dict(block_size=16, num_local_blocks=3, vert_stride=4)

HF_REPO = "microsoft/Phi-3-small-8k-instruct"
HF_REVISION = "188b876e997ee4055df01afe46274c14c400fe40"
HF_KERNEL_FILE = "triton_flash_blocksparse_attn.py"

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ),
]
IMPLS = [
    "sdpa",
    pytest.param(
        "flex",
        marks=pytest.mark.skipif(
            not FLEX_ATTENTION_AVAILABLE, reason="FlexAttention needs torch>=2.5"
        ),
    ),
]


@functools.lru_cache(maxsize=None)
def _loop_mask(num_heads, seq_len, block_size, num_local_blocks, vert_stride, homo):
    """The pattern as Phi-3-small describes it, one query and key at a time."""
    step = 0 if homo else max(1, vert_stride // num_heads)

    def attends(head, q, k):
        q_block, k_block = q // block_size, k // block_size
        return k <= q and (
            q_block - k_block < num_local_blocks
            or (k_block + head * step + 1) % vert_stride == 0
        )

    return torch.tensor(
        [
            [[attends(head, q, k) for k in range(seq_len)] for q in range(seq_len)]
            for head in range(num_heads)
        ]
    )


def _reference_attention(query, key, value, mask, scale):
    """Softmax attention with the mask applied to the scores, GQA by repeating K/V."""
    group = query.size(1) // key.size(1)
    key = key.repeat_interleave(group, dim=1)
    value = value.repeat_interleave(group, dim=1)
    scores = (query @ key.transpose(-1, -2)) * scale
    scores = scores.masked_fill(~mask.to(scores.device), float("-inf"))
    return scores.softmax(dim=-1) @ value


# ---------------------------------------------------------------------------
# The mask, against HF's _get_sparse_attn_mask
# ---------------------------------------------------------------------------


def _load_functions(path, names):
    """Defines ``names``, and the module-level functions they call, from a source file.

    Phi-3-small's kernel file imports triton and defines GPU kernels, so only the
    mask helpers run here, with a stand-in for ``triton.cdiv``.
    """
    tree = ast.parse(Path(path).read_text())
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    needed, pending = set(), list(names)
    while pending:
        name = pending.pop()
        if name not in needed:
            needed.add(name)
            pending.extend(
                node.id
                for node in ast.walk(functions[name])
                if isinstance(node, ast.Name) and node.id in functions
            )

    namespace = {"triton": SimpleNamespace(cdiv=lambda a, b: -(-a // b))}
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            continue
        if any(module.split(".")[0] == "triton" for module in modules):
            continue
        try:
            exec(compile(ast.Module([node], []), str(path), "exec"), namespace)
        except ImportError:
            pass

    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in needed:
            node.decorator_list = []
            selected.append(node)
    code = compile(
        ast.Module(selected, []),
        str(path),
        "exec",
        flags=__future__.annotations.compiler_flag,
        dont_inherit=True,
    )
    exec(code, namespace)
    return [namespace[name] for name in names]


@pytest.fixture(scope="module")
def hf_sparse_attn_mask():
    hub = pytest.importorskip("huggingface_hub")
    try:
        path = hub.hf_hub_download(HF_REPO, HF_KERNEL_FILE, revision=HF_REVISION)
    except Exception as error:  # offline, or the Hub is unreachable
        pytest.skip(f"could not download {HF_KERNEL_FILE}: {error}")
    (function,) = _load_functions(path, ["_get_sparse_attn_mask"])
    return function


def _hf_dense_mask(hf_function, num_heads, q_len, kv_len, pattern, homo):
    """HF's token-level mask, as ``[num_heads, q_len, kv_len]`` booleans."""
    _, _, dense = hf_function(
        num_heads,
        q_len,
        kv_len,
        torch.float32,
        torch.device("cpu"),
        pattern["block_size"],
        pattern["num_local_blocks"],
        pattern["vert_stride"],
        homo,
        True,
    )
    return dense.reshape(-1, q_len, kv_len).expand(num_heads, -1, -1).bool()


MASK_CASES = [
    # num_heads, pattern, sequence lengths (with and without a partial last block)
    pytest.param(
        PHI3_SMALL_HEADS, PHI3_SMALL, (1024, 1100, 1280, 1301), id="phi3-small"
    ),
    pytest.param(6, SMALL, (16, 50, 160, 203), id="small-step-1"),
    # 2 heads and vert_stride 8 give a head sliding step of 4
    pytest.param(
        2,
        dict(block_size=16, num_local_blocks=2, vert_stride=8),
        (96, 200),
        id="small-step-4",
    ),
]


@pytest.mark.cpu
@pytest.mark.parametrize("homo", [True, False], ids=["homo", "hetero"])
@pytest.mark.parametrize("num_heads, pattern, seq_lens", MASK_CASES)
def test_mask_matches_hf(hf_sparse_attn_mask, num_heads, pattern, seq_lens, homo):
    step = head_sliding_step(num_heads, pattern["vert_stride"], homo)
    block_size = pattern["block_size"]
    for seq_len in seq_lens:
        # HF pads training inputs on the right to a multiple of 64 for its kernel, and
        # the dense mask it returns only lines up with token positions at such
        # lengths, so ask for the padded length and keep the real tokens.
        padded = math.ceil(seq_len / block_size) * block_size
        hf_mask = _hf_dense_mask(
            hf_sparse_attn_mask, num_heads, padded, padded, pattern, homo
        )[:, :seq_len, :seq_len]
        # Decoding with a KV cache: the queries are the last q_len positions.
        for q_len in (seq_len, 1, min(37, seq_len)):
            mask = blocksparse_attention_mask(
                q_len, seq_len, num_heads, **pattern, head_step=step
            )
            expected = hf_mask[:, seq_len - q_len :]
            assert torch.equal(mask.expand_as(expected), expected), (seq_len, q_len)
            if seq_len % block_size == 0:
                direct = _hf_dense_mask(
                    hf_sparse_attn_mask, num_heads, q_len, seq_len, pattern, homo
                )
                assert torch.equal(mask.expand_as(direct), direct), (seq_len, q_len)


@pytest.mark.cpu
@pytest.mark.parametrize("homo", [True, False], ids=["homo", "hetero"])
@pytest.mark.parametrize("seq_len", [16, 75, 96])
def test_mask_matches_loop_reference(seq_len, homo):
    num_heads = 3
    step = head_sliding_step(num_heads, SMALL["vert_stride"], homo)
    expected = _loop_mask(num_heads, seq_len, **SMALL, homo=homo)
    mask = blocksparse_attention_mask(
        seq_len, seq_len, num_heads, **SMALL, head_step=step
    )
    assert torch.equal(mask.expand_as(expected), expected)
    # One tensor-parallel rank's heads, and decoding the last 5 tokens
    rank_mask = blocksparse_attention_mask(
        5, seq_len, 2, **SMALL, head_step=step, head_start=1
    )
    assert torch.equal(rank_mask.expand(2, -1, -1), expected[1:, -5:])


@pytest.mark.cpu
def test_phi3_small_pattern():
    assert head_sliding_step(PHI3_SMALL_HEADS, 8, homo_head_pattern=False) == 1
    assert head_sliding_step(PHI3_SMALL_HEADS, 8, homo_head_pattern=True) == 0
    keys = torch.arange(8192)

    def attended(head, query=8191):
        return blocksparse_mask(torch.tensor(query), keys, head, **PHI3_SMALL)

    for head in range(PHI3_SMALL_HEADS):
        mask = attended(head)
        # The last 16 blocks (1,024 tokens), plus one 64-token block in every 8
        # among the 112 blocks before them.
        assert mask[-1024:].all()
        assert mask.sum() == 1024 + 14 * 64
        assert torch.equal(mask, attended(head % 8))
    # Head 0's stripes are blocks 7, 15, ...; head 1's are blocks 6, 14, ...
    assert attended(0)[7 * 64 : 8 * 64].all() and not attended(0)[6 * 64 : 7 * 64].any()
    assert attended(1)[6 * 64 : 7 * 64].all() and not attended(1)[7 * 64 : 8 * 64].any()
    assert attended(7)[:64].all()
    # Causal: nothing after the query
    assert not attended(0, query=100)[101:].any()


# ---------------------------------------------------------------------------
# Forward and backward against dense softmax attention
# ---------------------------------------------------------------------------


@pytest.mark.cpu
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("homo", [True, False], ids=["homo", "hetero"])
@pytest.mark.parametrize("head_start", [0, 4], ids=["rank0", "rank1"])
@pytest.mark.parametrize("q_len, kv_len", [(150, 150), (128, 128), (5, 150)])
def test_attention_matches_dense_reference(
    device, impl, homo, head_start, q_len, kv_len
):
    # 8 query heads and 2 KV heads in the model; this rank has 4 and 1 of them.
    total_heads, local_heads, local_kv_heads, head_dim = 8, 4, 1, 16
    torch.manual_seed(0)
    query = torch.randn(2, local_heads, q_len, head_dim, device=device)
    key = torch.randn(2, local_kv_heads, kv_len, head_dim, device=device)
    value = torch.randn(2, local_kv_heads, kv_len, head_dim, device=device)
    scale = 0.3
    attention = BlockSparseAttention(
        num_heads=total_heads,
        head_start=head_start,
        homo_head_pattern=homo,
        softmax_scale=scale,
        **SMALL,
    )
    mask = _loop_mask(total_heads, kv_len, **SMALL, homo=homo)[
        head_start : head_start + local_heads, kv_len - q_len :
    ]
    inputs = [x.requires_grad_() for x in (query, key, value)]
    references = [x.detach().clone().requires_grad_() for x in (query, key, value)]
    output = attention(*inputs, impl=impl)
    expected = _reference_attention(*references, mask, scale)
    tolerance = (
        dict(atol=1e-5, rtol=1e-4) if device == "cpu" else dict(atol=1e-3, rtol=1e-3)
    )
    torch.testing.assert_close(output, expected, **tolerance)

    probe = torch.randn_like(output)
    grads = torch.autograd.grad((output * probe).sum(), inputs)
    expected_grads = torch.autograd.grad((expected * probe).sum(), references)
    for grad, expected_grad in zip(grads, expected_grads):
        torch.testing.assert_close(grad, expected_grad, **tolerance)


# ---------------------------------------------------------------------------
# ParallelSelfAttention with GQA, at TP=1 and TP=2
# ---------------------------------------------------------------------------

# Collectives give up after _TP_TIMEOUT and a hung worker dumps its stack then;
# the test fails if the workers haven't finished by _TEST_TIMEOUT.
_TP_TIMEOUT = timedelta(seconds=120)
_TEST_TIMEOUT = 2 * _TP_TIMEOUT.total_seconds()
HIDDEN, HEADS, SEQ, BATCH = 64, 8, 150, 2


@contextmanager
def _model_parallel(rank, world_size, store_path):
    # NCCL when there is a GPU per rank, otherwise gloo on CPU so this runs in CPU CI.
    use_cuda = torch.cuda.device_count() >= world_size
    if use_cuda:
        torch.cuda.set_device(rank)
    else:
        torch.set_num_threads(1)
    store = dist.FileStore(str(store_path), world_size)
    store.set_timeout(_TP_TIMEOUT)
    dist.init_process_group(
        backend="nccl" if use_cuda else "gloo",
        store=store,
        rank=rank,
        world_size=world_size,
        timeout=_TP_TIMEOUT,
    )
    try:
        mpu.initialize_model_parallel(world_size)
        yield torch.device("cuda", rank) if use_cuda else torch.device("cpu")
        # Tear down together: gloo can hang destroying a group whose peer has
        # already exited.
        dist.barrier()
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


def _run_worker(rank, world_size, store_path, worker, kwargs):
    faulthandler.dump_traceback_later(_TP_TIMEOUT.total_seconds())
    try:
        with _model_parallel(rank, world_size, store_path) as device:
            worker(rank, world_size, device, **kwargs)
    finally:
        faulthandler.cancel_dump_traceback_later()


def _spawn(world_size, tmp_path, worker, **kwargs):
    deadline = monotonic() + _TEST_TIMEOUT
    context = mp.spawn(
        _run_worker,
        args=(world_size, tmp_path / "tp-store", worker, kwargs),
        nprocs=world_size,
        join=False,
    )
    try:
        while not context.join(timeout=max(0, deadline - monotonic())):
            if monotonic() >= deadline:
                pytest.fail(f"{worker.__name__} timed out")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.kill()
        for process in context.processes:
            process.join(timeout=5)


def _neox_args(world_size, device, **overrides):
    args = dict(
        global_num_gpus=world_size,
        model_parallel_size=world_size,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=device.type == "cpu",
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        seq_length=SEQ,
        max_position_embeddings=SEQ,
        pos_emb="none",
        use_bias_in_attn_linear="none",
        attention_dropout=0.0,
        attention_config=[[["blocksparse"], 1]],
        blocksparse_block_size=SMALL["block_size"],
        blocksparse_num_local_blocks=SMALL["num_local_blocks"],
        blocksparse_vert_stride=SMALL["vert_stride"],
    )
    args.update(overrides)
    return NeoXArgs(**args)


def _qkv_shard(wq, wk, wv, rank, world_size, num_kv_heads):
    """This rank's rows of ParallelSelfAttention's fused QKV weight."""
    head_dim = HIDDEN // HEADS

    def heads(weight, count):
        per_rank = count // world_size
        return weight.view(count, head_dim, HIDDEN)[
            rank * per_rank : (rank + 1) * per_rank
        ]

    q, k, v = heads(wq, HEADS), heads(wk, num_kv_heads), heads(wv, num_kv_heads)
    if num_kv_heads == HEADS:
        # MHA interleaves each head's Q, K and V
        return torch.stack((q, k, v), dim=1).reshape(-1, HIDDEN)
    # GQA keeps all of this rank's Q heads, then its K heads, then its V heads
    return torch.cat([x.reshape(-1, HIDDEN) for x in (q, k, v)])


def _module_worker(rank, world_size, device, num_kv_heads, homo):
    head_dim = HIDDEN // HEADS
    args = _neox_args(
        world_size,
        device,
        num_kv_heads=num_kv_heads,
        blocksparse_homo_head_pattern=homo,
    )
    attention = ParallelSelfAttention(
        args,
        attention_mask_func=gpt2_attention_mask_func,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=0,
    )
    assert attention.use_blocksparse_attention

    # The same full-model weights and inputs on every rank
    generator = torch.Generator().manual_seed(1234)
    randn = lambda *shape: torch.randn(*shape, generator=generator).to(device)
    wq = (randn(HIDDEN, HIDDEN) * 0.2).requires_grad_()
    wk = (randn(num_kv_heads * head_dim, HIDDEN) * 0.2).requires_grad_()
    wv = (randn(num_kv_heads * head_dim, HIDDEN) * 0.2).requires_grad_()
    wo = (randn(HIDDEN, HIDDEN) * 0.2).requires_grad_()
    x = randn(SEQ, BATCH, HIDDEN)
    probe = randn(SEQ, BATCH, HIDDEN)

    columns = slice(rank * HIDDEN // world_size, (rank + 1) * HIDDEN // world_size)
    with torch.no_grad():
        attention.query_key_value.weight.copy_(
            _qkv_shard(wq, wk, wv, rank, world_size, num_kv_heads)
        )
        attention.dense.weight.copy_(wo[:, columns])

    # Reference: the whole layer on one device, with plain softmax attention
    reference_x = x.clone().requires_grad_()

    def project(weight, count):
        return (
            (reference_x @ weight.T)
            .view(SEQ, BATCH, count, head_dim)
            .permute(1, 2, 0, 3)
        )

    context = _reference_attention(
        project(wq, HEADS),
        project(wk, num_kv_heads),
        project(wv, num_kv_heads),
        _loop_mask(HEADS, SEQ, **SMALL, homo=homo),
        1 / math.sqrt(head_dim),
    )
    expected = context.permute(2, 0, 1, 3).reshape(SEQ, BATCH, HIDDEN) @ wo.T
    (expected * probe).sum().backward()

    inputs = x.clone().requires_grad_()
    output, bias = attention(inputs, None)
    assert bias is None
    (output * probe).sum().backward()

    if device.type == "cpu":
        tolerance = dict(atol=2e-5, rtol=1e-4)
        # Weight gradients sum over every token (and, for K/V, every grouped query
        # head), so float32 rounding differs a little more between the two paths.
        grad_tolerance = dict(atol=1e-4, rtol=1e-3)
    else:
        tolerance = grad_tolerance = dict(atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(output, expected, **tolerance)
    # ColumnParallelLinear all-reduces the input gradient across ranks
    torch.testing.assert_close(inputs.grad, reference_x.grad, **grad_tolerance)
    torch.testing.assert_close(
        attention.query_key_value.weight.grad,
        _qkv_shard(wq.grad, wk.grad, wv.grad, rank, world_size, num_kv_heads),
        **grad_tolerance,
    )
    torch.testing.assert_close(
        attention.dense.weight.grad, wo.grad[:, columns], **grad_tolerance
    )

    # Decoding the last tokens one at a time with a KV cache gives the same outputs
    attention.use_cache = True
    prefix = SEQ - 3
    with torch.no_grad():
        (output, present), _ = attention(x[:prefix], None)
        outputs = [output]
        for position in range(prefix, SEQ):
            (output, present), _ = attention(
                x[position : position + 1], None, layer_past=present
            )
            outputs.append(output)
    torch.testing.assert_close(torch.cat(outputs), expected.detach(), **tolerance)


@pytest.mark.cpu
@pytest.mark.parametrize("world_size", [1, 2], ids=["tp1", "tp2"])
@pytest.mark.parametrize("num_kv_heads", [2, HEADS], ids=["gqa", "mha"])
@pytest.mark.parametrize("homo", [True, False], ids=["homo", "hetero"])
def test_parallel_self_attention_matches_reference(
    tmp_path, world_size, num_kv_heads, homo
):
    _spawn(world_size, tmp_path, _module_worker, num_kv_heads=num_kv_heads, homo=homo)


# ---------------------------------------------------------------------------
# Configuration: mixed per layer, GQA, unsupported options
# ---------------------------------------------------------------------------


def _config(monkeypatch, **overrides):
    # The flash layers only need flash-attn's version to be checked.
    monkeypatch.setattr(neox_arguments, "version", lambda _: "2.6.3")
    args = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        num_layers=4,
        hidden_size=64,
        num_attention_heads=8,
        num_kv_heads=2,
        seq_length=128,
        max_position_embeddings=128,
        pos_emb="rotary",
        attention_config=[[["blocksparse", "flash"], 2]],
    )
    args.update(overrides)
    return NeoXArgs(**args)


@pytest.mark.cpu
def test_config_accepts_blocksparse_mixed_with_flash_and_gqa(monkeypatch):
    args = _config(monkeypatch)
    assert args.attention_config == ["blocksparse", "flash"] * 2
    assert args.num_kv_heads == 2
    assert (
        args.blocksparse_block_size,
        args.blocksparse_num_local_blocks,
        args.blocksparse_vert_stride,
        args.blocksparse_homo_head_pattern,
    ) == (64, 16, 8, False)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"blocksparse_block_size": 0}, "blocksparse_block_size must be a positive"),
        ({"blocksparse_num_local_blocks": 0}, "num_local_blocks must be a positive"),
        ({"blocksparse_vert_stride": 0}, "vert_stride must be a positive"),
        ({"pos_emb": "alibi"}, "does not support pos_emb alibi"),
        ({"attention_dropout": 0.1}, "does not support attention_dropout"),
        ({"sliding_window_width": 64}, "does not support sliding_window_width"),
        ({"te_mha": True}, "does not support te_mha"),
        (
            {"attn_softmax_clipping": True},
            "not supported by attention types: blocksparse, flash",
        ),
    ],
)
def test_config_rejects_unsupported_blocksparse_options(
    monkeypatch, overrides, message
):
    with pytest.raises(ValueError, match=message):
        _config(monkeypatch, **overrides)


@pytest.fixture
def single_rank(monkeypatch):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)


def _layers(args):
    return [
        ParallelTransformerLayer(
            args,
            attention_mask_func=gpt2_attention_mask_func,
            init_method=torch.nn.init.xavier_uniform_,
            output_layer_init_method=torch.nn.init.xavier_uniform_,
            layer_number=layer_number,
            rotary=True,
        )
        for layer_number in range(args.num_layers)
    ]


def _check_blocksparse_layer(layer, hidden_states, atol):
    """The layer's attention output matches dense attention under the blocksparse mask."""
    attention = layer.attention
    with torch.no_grad():
        query, key, value = attention.gqa_project(hidden_states, None)
        seq_len = hidden_states.size(0)
        cos, sin = attention.rotary_emb(value, seq_len=seq_len)
        query, key = apply_rotary_pos_emb_torch(query, key, cos, sin)
        pattern = attention.blocksparse_attention
        mask = _loop_mask(
            query.size(2),
            seq_len,
            pattern.block_size,
            pattern.num_local_blocks,
            pattern.vert_stride,
            homo=pattern.head_step == 0,
        )
        context = _reference_attention(
            *(x.permute(1, 2, 0, 3).float() for x in (query, key, value)),
            mask,
            pattern.softmax_scale,
        )
        context = context.permute(2, 0, 1, 3).flatten(2).to(hidden_states.dtype)
        expected, _ = attention.dense(context)
        output, _ = attention(hidden_states, None)
    torch.testing.assert_close(output.float(), expected.float(), atol=atol, rtol=atol)


@pytest.mark.cpu
def test_blocksparse_layers_mix_with_other_layers(monkeypatch, single_rank):
    # On CPU the dense layers use global attention; the CUDA test below uses flash.
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    args = _config(
        monkeypatch,
        attention_config=[[["blocksparse", "global"], 2]],
        use_cpu_initialization=True,
        seq_length=100,
        blocksparse_block_size=16,
        blocksparse_num_local_blocks=2,
        blocksparse_vert_stride=4,
    )
    layers = _layers(args)
    assert [layer.attention.use_blocksparse_attention for layer in layers] == [
        True,
        False,
    ] * 2
    torch.manual_seed(0)
    hidden_states = torch.randn(100, 2, 64, requires_grad=True)
    causal_mask = torch.ones(100, 100, dtype=torch.bool).triu(1)[None, None]
    output = hidden_states
    for layer in layers:
        output = layer(output, causal_mask)
    output.square().mean().backward()
    assert torch.isfinite(hidden_states.grad).all()
    for layer in layers:
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in layer.parameters()
        )
    _check_blocksparse_layer(layers[0], torch.randn(100, 2, 64), atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_blocksparse_layers_mix_with_flash(monkeypatch, single_rank):
    pytest.importorskip("flash_attn")
    torch.cuda.set_device(0)
    args = _config(
        monkeypatch,
        precision="bfloat16",
        seq_length=1100,
        max_position_embeddings=1100,
    )
    layers = [layer.cuda() for layer in _layers(args)]
    assert [layer.attention.use_flash_attention for layer in layers] == [
        False,
        True,
    ] * 2
    torch.manual_seed(0)
    hidden_states = torch.randn(
        1100, 2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    output = hidden_states
    for layer in layers:
        output = layer(output, None)
    output.float().square().mean().backward()
    assert torch.isfinite(hidden_states.grad).all()
    _check_blocksparse_layer(
        layers[0],
        torch.randn(1100, 2, 64, device="cuda", dtype=torch.bfloat16),
        atol=2e-2,
    )
