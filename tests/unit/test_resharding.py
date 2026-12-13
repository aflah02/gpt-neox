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
from megatron.checkpointing import load_checkpoint, save_ds_checkpoint
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import (
    ParallelLinear,
    ParallelMLP,
    ParallelSelfAttention,
)
from megatron.neox_arguments import NeoXArgs
from megatron.resharding import (
    PIPE_NAMING,
    RESHARDING_KEY,
    SEQUENTIAL_NAMING,
    build_param_specs,
    canonical_param_name,
    check_loaded_layout,
    check_param_groups,
    check_param_shapes,
    check_target_layout,
    merge_param_specs,
    model_constraints,
    padded_vocab_size,
    run_param_name,
    same_saved_param_groups,
    tp_slice,
    universal_checkpoint_info,
    validate_target_layout,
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


# ---------------------------------------------------------------- validation


def _constraints(**overrides):
    return model_constraints(_neox_args(num_layers=4, **overrides))


def test_constraints_list_sizes_tp_must_divide():
    constraints = _constraints(num_kv_heads=2)
    assert constraints["tp_must_divide"] == {
        "num_attention_heads": 4,
        "num_kv_heads": 2,
    }
    assert constraints["tp_fixed"] == constraints["tp_must_be_one"] == []
    assert constraints["one_stage_or_fixed"] == []
    assert constraints["num_layers"] == 4


def test_constraints_include_experts_only_with_moe_layers():
    constraints = _constraints(moe_num_experts=6, moe_expert_interval=2)
    assert constraints["tp_must_divide"]["moe_num_experts"] == 6
    assert "moe_num_experts" not in _constraints()["tp_must_divide"]


@pytest.mark.parametrize(
    "overrides, reason",
    [
        (dict(attention_config=[[["gmlp"], "all"]]), "gMLP"),
        (dict(use_qk_norm=True, qk_norm_type="across_heads"), "Q/K norm"),
        (dict(use_v_norm=True, v_norm_type="across_heads"), "V norm"),
    ],
)
def test_constraints_flag_models_tied_to_their_tp_size(overrides, reason):
    (fixed,) = _constraints(**overrides)["tp_fixed"]
    assert reason in fixed


def test_cross_tp_norms_can_change_tp_size():
    constraints = _constraints(
        use_qk_norm=True, qk_norm_type="across_heads", qk_norm_across_tp=True
    )
    assert constraints["tp_fixed"] == []


def test_constraints_flag_rwkv_and_relative_position_bias():
    assert _constraints(attention_config=[[["rwkv"], "all"]])["tp_must_be_one"]
    assert _constraints(pos_emb="rpe")["one_stage_or_fixed"]


def _metadata(tp=2, pp=1, params=None, **constraints):
    base = dict(
        tp_must_divide={"num_attention_heads": 8},
        tp_fixed=[],
        tp_must_be_one=[],
        one_stage_or_fixed=[],
        num_layers=4,
    )
    base.update(constraints)
    if params is None:
        params = {
            "2.attention.query_key_value.weight": _spec([32, 8], 0, (16, 8, 8)),
            "2.attention.dense.weight": _spec([8, 16], 1),
            "2.input_layernorm.weight": _spec([8]),
        }
    return dict(layout=dict(tp=tp, pp=pp, dp=4), constraints=base, params=params)


@pytest.mark.parametrize("tp, pp", [(1, 0), (2, 1), (4, 4), (8, 2), (1, 2)])
def test_valid_layouts_pass(tp, pp):
    assert check_target_layout(_metadata(), tp, pp) == []


def test_tp_must_divide_heads():
    errors = check_target_layout(_metadata(), 3, 1)
    assert (
        "num_attention_heads (8) is not divisible by model_parallel_size 3" in errors[0]
    )


def test_every_part_must_split_evenly():
    params = {"2.attention.query_key_value.weight": _spec([12, 8], 0, (8, 2, 2))}
    errors = check_target_layout(_metadata(params=params), 4, 1)
    assert any("don't split evenly" in e for e in errors)


def test_vocabulary_tensors_are_not_checked_for_even_splits():
    spec = dict(_spec([50, 8], 0), vocab=True)
    assert (
        check_target_layout(_metadata(params={"0.word_embeddings.weight": spec}), 4, 1)
        == []
    )


def test_tp_fixed_models_keep_their_tp_size():
    metadata = _metadata(tp_fixed=["gMLP"])
    assert check_target_layout(metadata, 2, 1) == []
    (error,) = check_target_layout(metadata, 4, 1)
    assert "can't change from 2: gMLP" in error


def test_unreshardable_parameters_keep_their_tp_size():
    params = {"2.sgu.proj.weight": dict(_spec([16, 8], 0), reshardable=False)}
    assert check_target_layout(_metadata(params=params), 2, 1) == []
    (error,) = check_target_layout(_metadata(params=params), 1, 1)
    assert "only make sense at model_parallel_size 2" in error


def test_rwkv_needs_tp_one():
    metadata = _metadata(tp=1, tp_must_be_one=["RWKV"])
    assert check_target_layout(metadata, 1, 4) == []
    assert check_target_layout(metadata, 2, 1) == ["RWKV."]


@pytest.mark.parametrize("pp, ok", [(0, True), (1, True), (2, False)])
def test_relative_position_bias_keeps_the_number_of_stages(pp, ok):
    metadata = _metadata(pp=0, one_stage_or_fixed=["rpe"])
    assert (check_target_layout(metadata, 2, pp) == []) == ok


def test_more_stages_than_layers_is_rejected():
    (error,) = check_target_layout(_metadata(), 2, 5)
    assert "more than the 4 layers" in error


def test_frozen_parameters_are_rejected():
    params = {"2.input_layernorm.weight": dict(_spec([8]), trainable=False)}
    (error,) = check_target_layout(_metadata(params=params), 2, 1)
    assert "frozen: 2.input_layernorm.weight" in error


def test_validate_target_layout_lists_every_problem():
    with pytest.raises(ValueError) as info:
        validate_target_layout(_metadata(tp_fixed=["gMLP"]), 3, 5)
    message = str(info.value)
    assert "model_parallel_size 3, pipe_parallel_size 5" in message
    assert message.count("\n- ") == 4


@pytest.mark.parametrize(
    "vocab, divisible_by, tp, padded",
    [
        (50257, 128, 1, 50304),
        (50257, 128, 2, 50432),
        (512, 128, 4, 512),
        (500, 96, 4, 768),
    ],
)
def test_padded_vocab_size_matches_the_tokenizer(vocab, divisible_by, tp, padded):
    from megatron.tokenizer.tokenizer import _vocab_size_with_padding

    args = SimpleNamespace(
        make_vocab_size_divisible_by=divisible_by, model_parallel_size=tp, rank=1
    )
    assert _vocab_size_with_padding(vocab, args) == padded
    assert padded_vocab_size(vocab, divisible_by, tp) == padded


# ---------------------------------------------------------------- saved metadata


@pytest.fixture
def saving_model(monkeypatch):
    """A stand-in DeepSpeed engine that keeps the state it is asked to save."""
    saved = {}
    model = SimpleNamespace(
        save_zero_checkpoint=True,
        save_checkpoint=lambda path, tag, client_state: saved.update(client_state),
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_data_parallel_world_size", lambda: 4)
    return model, saved


def test_checkpoints_save_the_resharding_metadata(tp2, saving_model):
    model, saved = saving_model
    args = _neox_args(
        activation="swiglu",
        pipe_parallel_size=1,
        padded_vocab_size=64,
        no_save_rng=True,
    )
    model.module = _mlp(args)
    save_ds_checkpoint(7, model, args)
    metadata = saved[RESHARDING_KEY]
    assert metadata["naming"] == PIPE_NAMING
    assert metadata["layout"] == {"tp": 2, "pp": 1, "dp": 4}
    assert metadata["vocab"]["padded"] == 64
    assert metadata["constraints"]["tp_must_divide"]["num_attention_heads"] == 4
    assert metadata["params"]["linear1.weight"]["parts"] is not None
    assert metadata["params"] == build_param_specs(model.module, 2, PIPE_NAMING)


def test_sequential_models_save_canonical_names(tp2, saving_model):
    model, saved = saving_model
    args = _neox_args(pipe_parallel_size=0, no_save_rng=True)
    model.module = torch.nn.Module()
    embedding = mpu.VocabParallelEmbedding(args, 64, 32)
    model.module.sequential = torch.nn.Sequential(embedding, _mlp(args))
    save_ds_checkpoint(7, model, args)
    metadata = saved[RESHARDING_KEY]
    assert metadata["naming"] == SEQUENTIAL_NAMING
    assert metadata["tied_embedding_index"] == 0
    assert metadata["params"].keys() == {
        "tied_modules.embed.weight",
        "1.linear1.weight",
        "1.linear1.bias",
        "1.linear2.weight",
        "1.linear2.bias",
    }


def test_saving_never_fails_on_a_model_it_cant_describe(tp2, saving_model):
    model, saved = saving_model
    args = _neox_args(pipe_parallel_size=0, no_save_rng=True)
    model.module = _mlp(args)  # Not named like the sequential model.
    save_ds_checkpoint(7, model, args)
    assert "not a sequential model parameter name" in saved[RESHARDING_KEY]["error"]


# ---------------------------------------------------------------- loading checks


def test_loaded_layout_must_match_the_run():
    metadata = _metadata(tp=2, pp=2)
    metadata["naming"] = PIPE_NAMING
    assert check_loaded_layout(metadata, 2, 2) == []
    (error,) = check_loaded_layout(metadata, 1, 2)
    assert "resharded for model_parallel_size 2 and pipe_parallel_size 2" in error
    assert check_loaded_layout(metadata, 2, 0)  # sequential names


def test_one_stage_pipeline_layouts_differ_in_names_only():
    metadata = _metadata(tp=2, pp=1)
    metadata["naming"] = PIPE_NAMING
    assert check_loaded_layout(metadata, 2, 1) == []
    assert check_loaded_layout(metadata, 2, 0)


def test_param_shapes_are_checked_per_rank():
    metadata = _metadata()
    shapes = {
        "2.attention.query_key_value.weight": (16, 8),
        "2.attention.dense.weight": (8, 8),
        "2.input_layernorm.weight": (8,),
    }
    assert check_param_shapes(metadata, shapes, 2) == []
    # A split parameter declared as replicated shows up as the wrong shape.
    errors = check_param_shapes(
        metadata, {**shapes, "2.input_layernorm.weight": (4,)}, 2
    )
    assert errors == [
        "2.input_layernorm.weight has shape (4,), but the checkpoint holds (8,) per rank."
    ]
    assert check_param_shapes(metadata, {"9.new.weight": (1,)}, 2) == [
        "9.new.weight is not in the checkpoint."
    ]


def test_stages_share_optimizer_state_only_when_saved_settings_match():
    base = [dict(params=[0], lr=0.01, eps=1e-8, betas=torch.tensor([0.9, 0.95]))]
    other = dict(base[0], params=[7], betas=base[0]["betas"].clone())
    assert same_saved_param_groups(base, [other])
    for changes in ({"lr": 0.02}, {"eps": 1e-6}, {"step": 2}):
        assert not same_saved_param_groups(base, [{**other, **changes}])
    assert not same_saved_param_groups(base, [other, other])


def test_param_groups_must_line_up():
    saved = [
        {"params": [0], "lr": 1.0, "weight_decay": 0.1, "name": "decay", "step": 5},
        {"params": [1], "lr": 1.0, "weight_decay": 0.0, "name": "no_decay"},
    ]
    live = [
        {"params": [7], "lr": 0.5, "weight_decay": 0.1, "name": "decay"},
        {"params": [8], "lr": 0.5, "weight_decay": 0.0, "name": "no_decay"},
    ]
    assert check_param_groups(saved, live) == []
    (error,) = check_param_groups(saved, live[:1])
    assert "2 optimizer parameter groups, but this rank has 1" in error
    swapped = [live[1], live[0]]
    errors = check_param_groups(saved, swapped)
    assert len(errors) == 2 and "weight_decay (0.1 vs 0.0)" in errors[0]


def test_param_group_tensors_are_compared_by_value():
    saved = [{"params": [], "betas": torch.tensor([0.9, 0.95])}]
    assert (
        check_param_groups(saved, [{"params": [], "betas": torch.tensor([0.9, 0.95])}])
        == []
    )
    assert check_param_groups(saved, [{"params": [], "betas": (0.9, 0.95)}])


@pytest.fixture
def loading_model(monkeypatch):
    """A stand-in DeepSpeed engine whose load returns `model.state`."""
    model = SimpleNamespace(
        zero_optimization_stage=lambda: 1,
        bfloat16_enabled=lambda: True,
        state={"iteration": 3},
    )
    model.load_checkpoint = lambda *args, **kwargs: ("ckpt", model.state)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda: 0)
    return model


def test_a_universal_checkpoint_needs_the_load_universal_flag(tmp_path, loading_model):
    (tmp_path / "latest_universal").write_text("global_step3")
    args = _neox_args(load=str(tmp_path))
    with pytest.raises(ValueError, match="load_universal"):
        load_checkpoint(args, loading_model, None, None)


@pytest.mark.parametrize(
    "overrides, stage, bf16, message",
    [
        (dict(finetune=True), 1, True, "fine-tune from that checkpoint"),
        (dict(no_load_optim=True), 1, True, "no_load_optim don't apply"),
        ({}, 0, False, "ZeRO stage 0 without bf16"),
        ({}, 3, True, "ZeRO stage 3."),
    ],
)
def test_universal_loading_needs_an_optimizer_with_fp32_copies(
    tmp_path, loading_model, overrides, stage, bf16, message
):
    args = _neox_args(
        load=str(tmp_path), checkpoint={"load_universal": True}, **overrides
    )
    loading_model.zero_optimization_stage = lambda: stage
    loading_model.bfloat16_enabled = lambda: bf16
    with pytest.raises(ValueError, match=message):
        load_checkpoint(args, loading_model, None, None)


def test_resharded_checkpoints_start_fresh_rng_states(tmp_path, loading_model):
    loading_model.state[RESHARDING_KEY] = {"rng_dropped": True}
    args = _neox_args(load=str(tmp_path))
    assert load_checkpoint(args, loading_model, None, None, iteration=3) == 3
    del loading_model.state[RESHARDING_KEY]
    with pytest.raises(RuntimeError, match="no RNG state"):
        load_checkpoint(args, loading_model, None, None, iteration=3)
