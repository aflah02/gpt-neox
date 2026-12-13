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

"""The pieces of the checkpoint resharding converter that need no training run.
tests/unit/test_checkpoint_resharding.py runs the whole round trip."""

import pytest
import torch

from megatron.resharding import PIPE_NAMING, RESHARDING_KEY, SEQUENTIAL_NAMING
from megatron.resharding_converter import (
    ReshardingError,
    _repad_rows,
    _target_metadata,
    default_vocab_divisor,
    read_metadata,
    reshard_checkpoint,
)
from tools.ckpts.reshard_checkpoint import parse_args

pytestmark = pytest.mark.cpu


def _metadata(tp=1, pp=1, vocab_size=50257, divisible_by=128, padded=50304):
    spec = lambda shape, dim=None, vocab=False: dict(
        shape=list(shape),
        partition_dim=dim,
        parts=None,
        vocab=vocab,
        reshardable=True,
        trainable=True,
    )
    return dict(
        version=1,
        naming=PIPE_NAMING if pp >= 1 else SEQUENTIAL_NAMING,
        tied_embedding_index=0,
        layout=dict(tp=tp, pp=pp, dp=8),
        vocab=dict(size=vocab_size, padded=padded, divisible_by=divisible_by),
        train_batch_size=32,
        constraints=dict(
            tp_must_divide={"num_attention_heads": 8},
            tp_fixed=[],
            tp_must_be_one=[],
            one_stage_or_fixed=[],
            num_layers=4,
        ),
        params={
            "tied_modules.embed.word_embeddings.weight": spec([padded, 16], 0, True),
            "2.input_layernorm.weight": spec([16]),
        },
    )


def test_shrinking_the_padding_drops_padding_rows_only():
    rows = torch.arange(12.0).view(6, 2)
    torch.testing.assert_close(_repad_rows(rows, 4, 5), rows[:5])


def test_new_padding_rows_copy_the_last_padding_row():
    rows = torch.arange(10.0).view(5, 2)  # 4 real rows and 1 padding row
    grown = _repad_rows(rows, 4, 8)
    torch.testing.assert_close(grown[:5], rows)
    torch.testing.assert_close(grown[5:], rows[4:].expand(3, 2))


def test_new_padding_rows_are_zero_without_existing_padding():
    rows = torch.ones(4)  # an output-layer bias with no padding yet
    torch.testing.assert_close(
        _repad_rows(rows, 4, 6), torch.tensor([1.0] * 4 + [0.0] * 2)
    )


@pytest.mark.parametrize(
    "tp, padded, divisible_by, new_tp, expected",
    [
        (1, 50304, 128, 1, 128),  # same TP: keep the value
        (1, 50304, 128, 2, 64),  # halve it to keep divisor x TP
        (2, 50432, 128, 1, 256),  # double it
        (4, 50688, 128, 3, None),  # 50688 isn't a multiple of 3
    ],
)
def test_default_vocab_divisor_keeps_the_padded_size(
    tp, padded, divisible_by, new_tp, expected
):
    metadata = _metadata(tp=tp, divisible_by=divisible_by, padded=padded)
    assert default_vocab_divisor(metadata, new_tp) == expected


def test_target_metadata_updates_the_layout_dependent_fields():
    metadata = _metadata(tp=2, pp=2, padded=50432)
    target = _target_metadata(metadata, 1, 0, 4, 128)
    assert target["naming"] == SEQUENTIAL_NAMING
    assert target["layout"] == {"tp": 1, "pp": 0, "dp": 4}
    assert target["resharded_from"] == metadata["layout"]
    assert target["vocab"] == {"size": 50257, "padded": 50304, "divisible_by": 128}
    assert target["params"]["tied_modules.embed.word_embeddings.weight"]["shape"] == [
        50304,
        16,
    ]
    assert target["rng_dropped"]
    assert metadata["vocab"]["padded"] == 50432  # The source is left alone.


@pytest.mark.parametrize(
    "tp, pp, dropped",
    [(2, 2, False), (2, 1, True), (1, 2, True), (2, 0, True)],
)
def test_rng_state_carries_over_only_for_the_same_ranks(tp, pp, dropped):
    target = _target_metadata(_metadata(tp=2, pp=2), tp, pp, 8, 128)
    assert target["rng_dropped"] == dropped


def test_one_stage_layouts_keep_their_rng_state():
    # pipe_parallel_size 1 and 0 both run every layer on one rank per TP rank.
    target = _target_metadata(_metadata(tp=2, pp=1), 2, 0, 8, 128)
    assert not target["rng_dropped"]


def _save_model_states(directory, states):
    directory.mkdir(parents=True, exist_ok=True)
    for rank, state in enumerate(states):
        torch.save(state, directory / f"mp_rank_{rank:02d}_model_states.pt")


def test_read_metadata_merges_the_stages(tmp_path):
    first, second = _metadata(pp=2), _metadata(pp=2)
    second["params"] = {
        "5.final_linear.weight": first["params"]["2.input_layernorm.weight"]
    }
    _save_model_states(
        tmp_path,
        [
            {RESHARDING_KEY: first, "param_shapes": [{"a": torch.Size([1])}]},
            {RESHARDING_KEY: second, "param_shapes": [{"b": torch.Size([2])}]},
        ],
    )
    metadata, shapes = read_metadata(str(tmp_path))
    assert metadata["params"].keys() == first["params"].keys() | {
        "5.final_linear.weight"
    }
    assert shapes == {"a": torch.Size([1]), "b": torch.Size([2])}


@pytest.mark.parametrize(
    "saved, message",
    [
        (None, "saved before NeoX could reshard"),
        ({"version": 1, "error": "KeyError: 'x'"}, "couldn't describe the model"),
        ({**_metadata(), "version": 99}, "metadata version 99"),
    ],
)
def test_read_metadata_explains_what_is_missing(tmp_path, saved, message):
    _save_model_states(tmp_path, [{RESHARDING_KEY: saved} if saved else {}])
    with pytest.raises(ReshardingError, match=message):
        read_metadata(str(tmp_path))


def test_read_metadata_needs_model_states(tmp_path):
    with pytest.raises(ReshardingError, match="No mp_rank"):
        read_metadata(str(tmp_path))


def test_resharding_checks_the_layout_before_converting(tmp_path):
    _save_model_states(tmp_path / "in", [{RESHARDING_KEY: _metadata()}])
    with pytest.raises(ValueError, match="num_attention_heads"):
        reshard_checkpoint(str(tmp_path / "in"), str(tmp_path / "out"), 3, 1)
    assert not (tmp_path / "out").exists()


def test_resharding_refuses_a_used_output_folder(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "file").write_text("")
    with pytest.raises(ReshardingError, match="isn't empty"):
        reshard_checkpoint(str(tmp_path / "in"), str(tmp_path / "out"), 1, 1)


def test_resharding_needs_optimizer_state(tmp_path):
    _save_model_states(tmp_path / "in", [{RESHARDING_KEY: _metadata()}])
    with pytest.raises(ReshardingError, match="no optimizer state files"):
        reshard_checkpoint(
            str(tmp_path / "in"), str(tmp_path / "out"), 1, 1, log=lambda m: None
        )


def test_command_line():
    args = parse_args(
        "--input_dir a --output_dir b --model_parallel_size 2 --pipe_parallel_size 0".split()
    )
    assert (args.model_parallel_size, args.pipe_parallel_size) == (2, 0)
    assert args.data_parallel_size is None and args.make_vocab_size_divisible_by is None


def test_model_states_files_come_in_rank_order(tmp_path):
    from megatron.resharding_converter import _model_states_files

    for rank in (100, 2, 11, 0):
        (tmp_path / f"mp_rank_{rank:02d}_model_states.pt").write_text("")
    names = [p.rsplit("/", 1)[1] for p in _model_states_files(str(tmp_path))]
    assert names == [
        "mp_rank_00_model_states.pt",
        "mp_rank_02_model_states.pt",
        "mp_rank_11_model_states.pt",
        "mp_rank_100_model_states.pt",
    ]
