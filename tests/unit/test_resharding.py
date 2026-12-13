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

"""Parameter layouts used to reshard checkpoints to other parallel layouts."""

import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import (
    ParallelLinear,
    ParallelMLP,
    ParallelSelfAttention,
)
from megatron.neox_arguments import NeoXArgs
from megatron.resharding import (
    PIPE_NAMING,
    SEQUENTIAL_NAMING,
    build_param_specs,
    canonical_param_name,
    merge_param_specs,
    run_param_name,
    tp_slice,
    universal_checkpoint_info,
)

pytestmark = pytest.mark.cpu


def _neox_args(**overrides):
    args = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        seq_length=8,
        max_position_embeddings=8,
        pos_emb="rotary",
        attention_dropout=0.0,
        mlp_multiple_of=16,
    )
    args.update(overrides)
    return NeoXArgs(**args)


@pytest.fixture
def tp2(monkeypatch):
    """Build modules as TP rank 0 of 2, on the CPU."""
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 2)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)


def _attention(args):
    return ParallelSelfAttention(
        args,
        attention_mask_func=gpt2_attention_mask_func,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=0,
        rotary=True,
    )


def _mlp(args):
    return ParallelMLP(
        args,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        multiple_of=args.mlp_multiple_of,
    )


# ---------------------------------------------------------------- names


@pytest.mark.parametrize(
    "name, canonical",
    [
        (
            "sequential.0.word_embeddings.weight",
            "tied_modules.embed.word_embeddings.weight",
        ),
        ("sequential.3.attention.dense.weight", "3.attention.dense.weight"),
        ("sequential.7.norm.weight", "7.norm.weight"),
    ],
)
def test_sequential_names_map_to_pipeline_names(name, canonical):
    assert (
        canonical_param_name(name, SEQUENTIAL_NAMING, tied_embedding_index=0)
        == canonical
    )
    assert run_param_name(canonical, SEQUENTIAL_NAMING, tied_embedding_index=0) == name


def test_untied_sequential_embedding_keeps_its_layer_index():
    name = "sequential.0.word_embeddings.weight"
    canonical = canonical_param_name(name, SEQUENTIAL_NAMING)
    assert canonical == "0.word_embeddings.weight"
    assert run_param_name(canonical, SEQUENTIAL_NAMING) == name


def test_pipeline_names_are_canonical():
    name = "tied_modules.embed.word_embeddings.weight"
    assert canonical_param_name(name, PIPE_NAMING) == name
    assert run_param_name(name, PIPE_NAMING) == name


def test_names_reject_other_layouts():
    with pytest.raises(ValueError):
        canonical_param_name("3.attention.dense.weight", SEQUENTIAL_NAMING)
    with pytest.raises(ValueError):
        canonical_param_name("3.attention.dense.weight", "zigzag")
    with pytest.raises(ValueError):
        run_param_name("tied_modules.embed.word_embeddings.weight", SEQUENTIAL_NAMING)


# ---------------------------------------------------------------- module layouts


def test_gqa_projection_is_split_part_by_part(tp2):
    args = _neox_args(num_kv_heads=2)
    specs = build_param_specs(_attention(args), 2, PIPE_NAMING)
    qkv = specs["query_key_value.weight"]
    # 32 query rows, then 16 key and 16 value rows (2 KV heads of size 8).
    assert qkv["shape"] == [64, 32]
    assert qkv["partition_dim"] == 0 and qkv["parts"] == [32, 16, 16]
    assert specs["query_key_value.bias"]["parts"] == [32, 16, 16]
    assert specs["dense.weight"]["partition_dim"] == 1
    # The row-parallel bias is added after the reduce, so every rank has it.
    assert specs["dense.bias"]["partition_dim"] is None


def test_mha_projection_is_a_plain_split(tp2):
    specs = build_param_specs(_attention(_neox_args()), 2, PIPE_NAMING)
    qkv = specs["query_key_value.weight"]
    assert qkv["shape"] == [96, 32]
    assert qkv["partition_dim"] == 0 and qkv["parts"] is None


def test_gated_mlp_splits_value_and_gate_separately(tp2):
    args = _neox_args(activation="swiglu")
    mlp = _mlp(args)
    specs = build_param_specs(mlp, 2, PIPE_NAMING)
    full = mlp.linear1.weight.shape[0] * 2
    assert specs["linear1.weight"]["parts"] == [full // 2, full // 2]
    assert specs["linear2.weight"]["partition_dim"] == 1


def test_ungated_mlp_is_a_plain_split(tp2):
    specs = build_param_specs(_mlp(_neox_args(activation="gelu")), 2, PIPE_NAMING)
    assert specs["linear1.weight"]["parts"] is None


def test_output_layer_and_embedding_are_vocabulary_tensors(tp2):
    args = _neox_args(
        use_bias_in_output_layer=True, no_weight_tying=True, padded_vocab_size=64
    )
    specs = build_param_specs(ParallelLinear(args), 2, PIPE_NAMING)
    for name in ("final_linear.weight", "final_linear.bias"):
        assert specs[name]["vocab"] and specs[name]["partition_dim"] == 0
    assert specs["final_linear.weight"]["shape"] == [64, 32]
    embedding = mpu.VocabParallelEmbedding(args, 64, 32)
    assert build_param_specs(embedding, 2, PIPE_NAMING)["weight"]["vocab"]


@pytest.mark.parametrize(
    "overrides, partition_dim, reshardable",
    [
        (dict(qk_norm_type="per_head"), None, True),
        (dict(qk_norm_type="across_heads", qk_norm_across_tp=True), 0, True),
        # Statistics over this rank's heads only: bound to this TP size.
        (dict(qk_norm_type="across_heads"), 0, False),
    ],
)
def test_qk_norm_layouts(tp2, monkeypatch, overrides, partition_dim, reshardable):
    # Cross-TP norms register gradient hooks that need a process group.
    monkeypatch.setattr(
        torch.Tensor, "register_hook", lambda self, hook: None, raising=False
    )
    args = _neox_args(use_qk_norm=True, norm="rmsnorm", **overrides)
    spec = build_param_specs(_attention(args), 2, PIPE_NAMING)["q_layernorm.scale"]
    assert spec["partition_dim"] == partition_dim
    assert spec["reshardable"] == reshardable


def test_layouts_are_declared_at_tp_size_one(monkeypatch):
    """A checkpoint saved at TP 1 still says how to split for TP > 1."""
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    args = _neox_args(num_kv_heads=2)
    specs = build_param_specs(_attention(args), 1, PIPE_NAMING)
    assert specs["query_key_value.weight"]["parts"] == [32, 16, 16]
    assert specs["dense.weight"]["partition_dim"] == 1


def test_frozen_parameters_are_recorded(tp2):
    mlp = _mlp(_neox_args())
    mlp.linear2.weight.requires_grad_(False)
    specs = build_param_specs(mlp, 2, PIPE_NAMING)
    assert not specs["linear2.weight"]["trainable"]
    assert specs["linear1.weight"]["trainable"]


def test_inconsistent_parts_are_rejected(tp2):
    mlp = _mlp(_neox_args())
    mpu.set_tp_layout(mlp.linear1.weight, partition_dim=0, parts=(1, 2))
    with pytest.raises(ValueError, match="do not add up"):
        build_param_specs(mlp, 2, PIPE_NAMING)


def test_merge_param_specs_rejects_disagreement():
    spec = dict(shape=[4], partition_dim=None, parts=None, vocab=False)
    assert merge_param_specs([{"a": spec}, {"a": spec, "b": spec}]).keys() == {"a", "b"}
    with pytest.raises(ValueError, match="disagree"):
        merge_param_specs([{"a": spec}, {"a": {**spec, "shape": [8]}}])


# ---------------------------------------------------------------- DeepSpeed info


def _spec(shape, partition_dim=None, parts=None):
    return dict(
        shape=list(shape),
        partition_dim=partition_dim,
        parts=list(parts) if parts else None,
        vocab=False,
        reshardable=True,
        trainable=True,
    )


def test_universal_info_uses_one_pattern_per_parameter_kind():
    specs = {
        "tied_modules.embed.word_embeddings.weight": _spec([64, 8], 0),
        "2.input_layernorm.weight": _spec([8]),
        "3.input_layernorm.weight": _spec([8]),
        "2.attention.dense.weight": _spec([8, 8], 1),
        "3.attention.dense.weight": _spec([8, 8], 1),
        "2.attention.query_key_value.weight": _spec([16, 8], 0, (8, 4, 4)),
        "3.attention.query_key_value.weight": _spec([16, 8], 0, (8, 4, 4)),
    }
    info = universal_checkpoint_info(specs, PIPE_NAMING)
    assert info["tp_replicated_parameter_patterns"] == [
        r"^\d+\.input_layernorm\.weight$"
    ]
    assert info["parameter_with_row_parallelism_patterns"] == [
        r"^\d+\.attention\.dense\.weight$"
    ]
    assert info["parameter_with_sub_params"] == [
        {
            "patterns": [r"^\d+\.attention\.query_key_value\.weight$"],
            "shape": ((8, 4, 4), 8),
            "partition_dim": 0,
        }
    ]
    assert info["pipeline_replicated_parameter_patterns"] == [r"^tied_modules\."]


def test_universal_info_matches_layers_one_by_one_when_they_differ():
    specs = {
        "2.mlp.linear1.weight": _spec([8, 8], 0, (4, 4)),
        "3.mlp.linear1.weight": _spec([8, 8], 0),
    }
    info = universal_checkpoint_info(specs, PIPE_NAMING)
    assert info["parameter_with_sub_params"][0]["patterns"] == [
        r"^2\.mlp\.linear1\.weight$"
    ]


def test_universal_info_uses_the_run_naming():
    specs = {
        "tied_modules.embed.word_embeddings.weight": _spec([64, 8]),
        "2.norm.weight": _spec([8]),
    }
    info = universal_checkpoint_info(specs, SEQUENTIAL_NAMING, tied_embedding_index=0)
    assert sorted(info["tp_replicated_parameter_patterns"]) == [
        r"^sequential\.\d+\.norm\.weight$",
        r"^sequential\.\d+\.word_embeddings\.weight$",
    ]
    assert "pipeline_replicated_parameter_patterns" not in info


# ------------------------------------------- DeepSpeed's converter honors the layouts


class _HPMapping:
    """The parts of DeepSpeed's fragment mapping that universal loading uses."""

    def __init__(self, numel):
        self.hp = torch.zeros(numel)
        self.optim_fragment = {}
        self.lp_fragment_address = SimpleNamespace(start=0, numel=numel)

    def get_hp_fragment(self):
        return self.hp


def _ds_reshard(spec, full, src_tp, dst_tp, tmp_path, name="3.layer.weight"):
    """Save `full` as `src_tp` slices, convert with DeepSpeed's ds_to_universal,
    load it with DeepSpeed's universal loader at `dst_tp`, return the slices."""
    from deepspeed.checkpoint import ds_to_universal
    from deepspeed.checkpoint.universal_checkpoint import load_hp_checkpoint_state

    slice_dir, out_dir = str(tmp_path / "slices"), str(tmp_path / "zero")
    for rank in range(src_tp):
        local = tp_slice(full, spec, src_tp, rank).contiguous()
        for state in ("fp32", "exp_avg", "exp_avg_sq"):
            ds_to_universal.dump_param_fragment(
                slice_dir, rank, 0, state, local.flatten(), name, 0, local.numel()
            )
    info = universal_checkpoint_info({name: spec}, PIPE_NAMING)
    checkpoint = SimpleNamespace(get_checkpoint_info=lambda key: info)
    local_shape = tp_slice(full, spec, src_tp, 0).shape
    ds_to_universal.merge_tp_slices(
        checkpoint, out_dir, slice_dir, src_tp, (name, local_shape)
    )
    slices = []
    for rank in range(dst_tp):
        expected_shape = tp_slice(full, spec, dst_tp, rank).shape
        param = torch.nn.Parameter(torch.zeros(expected_shape))
        param._hp_mapping = _HPMapping(param.numel())
        load_hp_checkpoint_state(param, os.path.join(out_dir, name), rank, dst_tp)
        slices.append(param._hp_mapping.hp.view(expected_shape))
    return slices


@pytest.mark.parametrize("src_tp, dst_tp", [(1, 2), (2, 4), (4, 1), (4, 2)])
@pytest.mark.parametrize(
    "shape, partition_dim, parts",
    [
        ((16, 4), None, None),  # replicated
        ((16, 4), 0, None),  # column-parallel
        ((4, 16), 1, None),  # row-parallel
        ((16,), 0, (8, 4, 4)),  # GQA bias: [Q | K | V]
        ((16, 4), 0, (8, 4, 4)),  # GQA weight
        ((16, 4), 0, (8, 8)),  # gated MLP: [value | gate]
    ],
)
def test_deepspeed_universal_checkpoints_reshard_every_layout(
    tmp_path, src_tp, dst_tp, shape, partition_dim, parts
):
    spec = _spec(shape, partition_dim, parts)
    full = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).view(shape)
    slices = _ds_reshard(spec, full, src_tp, dst_tp, tmp_path)
    for rank, got in enumerate(slices):
        torch.testing.assert_close(got, tp_slice(full, spec, dst_tp, rank))


def test_tp_slice_rejects_uneven_splits():
    spec = _spec((12, 4), 0, (8, 2, 2))
    with pytest.raises(ValueError, match="does not split"):
        tp_slice(torch.zeros(12, 4), spec, 4, 0)
