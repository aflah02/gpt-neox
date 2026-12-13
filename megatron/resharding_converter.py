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

"""Convert a NeoX checkpoint into a DeepSpeed universal checkpoint for a new
tensor-, pipeline- and data-parallel layout.

DeepSpeed's ds_to_universal does the heavy part: it gathers every parameter's
fp32 master copy and Adam state from the ZeRO / bf16 optimizer shards into one
full tensor per parameter. Around it, this module

- describes the parameters to DeepSpeed (from the metadata NeoX saves with
  every checkpoint, see megatron/resharding.py),
- re-pads vocabulary tensors for the new TP size,
- renames parameters when switching between the pipeline engine
  (pipe_parallel_size >= 1) and the sequential model (pipe_parallel_size 0),
- writes one model-states file per new model-parallel rank, with the config
  values that depend on the layout updated, so the resumed run's checks pass.

A run loads the result with `"checkpoint": {"load_universal": true}`, at the
layout given here; any data-parallel size works.
"""

import copy
import glob
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch

from megatron.resharding import (
    PIPE_NAMING,
    RESHARDING_KEY,
    RESHARDING_VERSION,
    SEQUENTIAL_NAMING,
    num_stages,
    merge_param_specs,
    padded_vocab_size,
    run_param_name,
    same_saved_param_groups,
    universal_checkpoint_info,
    validate_target_layout,
)

MODEL_STATES_GLOB = "mp_rank_*_model_states.pt"
OPTIMIZER_STATES = ("fp32", "exp_avg", "exp_avg_sq")
RNG_KEYS = (
    "random_rng_state",
    "np_rng_state",
    "torch_rng_state",
    "cuda_rng_state",
    "rng_tracker_states",
)


class ReshardingError(ValueError):
    pass


def _model_states_files(checkpoint_dir):
    """mp_rank_*_model_states.pt files in rank order (mp_rank_100 after
    mp_rank_99, which a string sort gets wrong)."""
    files = glob.glob(os.path.join(checkpoint_dir, MODEL_STATES_GLOB))
    if not files:
        raise ReshardingError(f"No {MODEL_STATES_GLOB} files in {checkpoint_dir}.")
    rank = lambda path: int(os.path.basename(path).split("_")[2])
    return sorted(files, key=rank)


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def read_metadata(checkpoint_dir):
    """The checkpoint's resharding metadata, with the parameter specs of every
    pipeline stage merged, and the shapes DeepSpeed recorded for each rank."""
    from deepspeed.checkpoint.constants import PARAM_SHAPES

    metadata, param_shapes, specs = None, [], []
    for path in _model_states_files(checkpoint_dir):
        state = _load(path)
        saved = state.get(RESHARDING_KEY)
        if saved is None:
            raise ReshardingError(
                f"{path} was saved before NeoX could reshard checkpoints. Resume it "
                "once at its own layout with this version of NeoX and save, then "
                "reshard that checkpoint."
            )
        if "error" in saved:
            raise ReshardingError(
                f"NeoX couldn't describe the model when it saved {path}: "
                f"{saved['error']}"
            )
        if saved["version"] > RESHARDING_VERSION:
            raise ReshardingError(
                f"{path} has resharding metadata version {saved['version']}; this "
                f"version of NeoX reads up to {RESHARDING_VERSION}."
            )
        param_shapes += state.get(PARAM_SHAPES) or []
        specs.append(saved["params"])
        if metadata is None:
            metadata = {k: v for k, v in saved.items() if k != "params"}
        elif any(metadata[k] != saved[k] for k in metadata):
            raise ReshardingError(f"{path} disagrees with the other ranks' metadata.")
        del state
    metadata["params"] = merge_param_specs(specs)
    shapes = {name: shape for group in param_shapes for name, shape in group.items()}
    return metadata, shapes


def default_vocab_divisor(metadata, tp):
    """make_vocab_size_divisible_by that keeps the padded vocabulary size at
    `tp` tensor-parallel ranks, or None if no value does. Prefers the original
    value, then the one that keeps divisor x TP the same."""
    vocab, layout = metadata["vocab"], metadata["layout"]
    if vocab["size"] is None:
        return None
    multiple = vocab["divisible_by"] * layout["tp"]
    candidates = [vocab["divisible_by"]]
    candidates += range(multiple // tp, 0, -1)
    for divisor in candidates:
        if padded_vocab_size(vocab["size"], divisor, tp) == vocab["padded"]:
            return divisor
    return None


def _repad_rows(tensor, vocab_size, padded):
    """Keep the vocabulary rows and resize the padding below them. New padding
    rows copy the last existing padding row, which training has pushed towards
    low logits, so the extra fake tokens take no probability mass."""
    rows = tensor.shape[0]
    if padded <= rows:
        return tensor[:padded].clone()
    if rows > vocab_size:
        fill = tensor[-1:].expand(padded - rows, *tensor.shape[1:])
    else:
        fill = tensor.new_zeros(padded - rows, *tensor.shape[1:])
    return torch.cat([tensor, fill])


def _repad_vocab_tensor(folder, vocab_size, padded):
    from deepspeed.checkpoint.constants import PARAM

    for state in OPTIMIZER_STATES:
        path = os.path.join(folder, f"{state}.pt")
        saved = _load(path)
        saved[PARAM] = _repad_rows(saved[PARAM], vocab_size, padded)
        torch.save(saved, path)


class _SourceCheckpoint:
    """What DeepSpeed's ds_to_universal helpers read from a checkpoint.

    DeepSpeed's own DeepSpeedCheckpoint also maps Megatron-DeepSpeed's layer
    files and expects a layer_01 file, which NeoX checkpoints don't have.
    """

    def __init__(self, checkpoint_dir, universal_info):
        from deepspeed.checkpoint.constants import UNIVERSAL_CHECKPOINT_INFO
        from deepspeed.checkpoint.zero_checkpoint import ZeROCheckpoint

        self.zero_checkpoint = ZeROCheckpoint(checkpoint_dir)
        self.tp_degree = self.zero_checkpoint.get_src_tp_degree()
        self.pp_degree = self.zero_checkpoint.get_src_pp_degree()
        self.dp_degree = self.zero_checkpoint.get_src_dp_degree()
        self.global_state = {UNIVERSAL_CHECKPOINT_INFO: universal_info}

    def get_zero_checkpoint_state(self, pp_index, tp_index, dp_index):
        from deepspeed.checkpoint.constants import PARAM_SHAPES

        return self.zero_checkpoint.get_state_for_rank(
            pp_index=pp_index,
            tp_index=tp_index,
            dp_index=dp_index,
            keys_to_ignore=[PARAM_SHAPES],
        )

    def get_checkpoint_info(self, info_key):
        return self.global_state.get(info_key)


def _zero_stage(checkpoint_dir):
    from deepspeed.checkpoint import ds_to_universal

    try:
        optim_files = ds_to_universal._get_optim_files(checkpoint_dir)
    except FileNotFoundError:
        raise ReshardingError(
            f"{checkpoint_dir} has no optimizer state files. Resharding rebuilds the "
            "weights from the optimizer's fp32 copies, so it needs a checkpoint saved "
            "with ZeRO stage 1 or 2, or with bf16 (and without no_save_optim)."
        )
    return ds_to_universal._get_zero_stage(optim_files)


def _optimizer_states_by_stage(source, target_stages):
    """Keep the optimizer settings for each source pipeline stage."""
    from deepspeed.checkpoint import constants as ds

    sharded = {
        ds.BASE_OPTIMIZER_STATE,
        ds.PARAM_SLICE_MAPPINGS,
        ds.SINGLE_PARTITION_OF_FP32_GROUPS,
    }
    states = {}
    for stage in range(source.pp_degree):
        shard = source.get_zero_checkpoint_state(stage, 0, 0)[ds.OPTIMIZER_STATE_DICT]
        state = {key: value for key, value in shard.items() if key not in sharded}
        state[ds.PARAM_GROUPS] = shard[ds.BASE_OPTIMIZER_STATE][ds.PARAM_GROUPS]
        del shard
        if stage:
            if same_saved_param_groups(
                states[0][ds.PARAM_GROUPS], state[ds.PARAM_GROUPS]
            ):
                continue
            if target_stages != source.pp_degree:
                raise ReshardingError(
                    "The optimizer groups differ between pipeline stages. Keep the "
                    f"original {source.pp_degree} pipeline stages when resharding."
                )
        states[stage] = state
    return states


def _convert_to_universal(
    checkpoint_dir, output_dir, metadata, shapes, num_workers, target_stages
):
    from deepspeed.checkpoint import ds_to_universal

    stage = _zero_stage(checkpoint_dir)
    if stage > 2:
        raise ReshardingError("Resharding ZeRO stage 3 checkpoints isn't supported.")
    info = universal_checkpoint_info(
        metadata["params"], metadata["naming"], metadata["tied_embedding_index"]
    )
    source = _SourceCheckpoint(checkpoint_dir, info)
    layout = metadata["layout"]
    found = (source.tp_degree, source.pp_degree, source.dp_degree)
    expected = (layout["tp"], num_stages(layout["pp"]), layout["dp"])
    if found != expected:
        raise ReshardingError(
            f"The files in {checkpoint_dir} are for (TP, PP stages, DP) = {found}, "
            f"but its metadata says {expected}."
        )

    args = SimpleNamespace(
        num_extract_workers=num_workers,
        num_merge_workers=max(1, num_workers // 2),
        strict=True,
        output_folder=output_dir,
    )
    temp_dir = os.path.join(output_dir, "tmp")
    try:
        states = _optimizer_states_by_stage(source, target_stages)
        ds_to_universal._extract_zero_shard_files(args, source, temp_dir)
        ds_to_universal._merge_tp_slice_files(args, source, shapes, temp_dir)
        stage_dirs = {stage: f"pp_stage_{stage}" for stage in states if stage}
        for stage, state in states.items():
            zero_dir = Path(output_dir) / stage_dirs.get(stage, "") / "zero"
            zero_dir.mkdir(parents=True, exist_ok=True)
            torch.save(state, zero_dir / "optimizer_state.pt")
    except KeyError as e:
        raise ReshardingError(
            f"Couldn't find {e} in the optimizer state. Universal checkpoints hold "
            "Adam-style state (exp_avg and exp_avg_sq)."
        ) from e
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    return stage_dirs


def _target_metadata(metadata, tp, pipe_parallel_size, dp, divisor):
    target = copy.deepcopy(metadata)
    target["naming"] = PIPE_NAMING if pipe_parallel_size >= 1 else SEQUENTIAL_NAMING
    target["layout"] = {"tp": tp, "pp": pipe_parallel_size, "dp": dp}
    target["resharded_from"] = metadata["layout"]
    vocab = target["vocab"]
    vocab["divisible_by"] = divisor
    if vocab["size"] is not None:
        vocab["padded"] = padded_vocab_size(vocab["size"], divisor, tp)
    for spec in target["params"].values():
        if spec["vocab"]:
            spec["shape"][0] = vocab["padded"]
    source, layout = metadata["layout"], target["layout"]
    # RNG states belong to one (TP, PP) rank: they only carry over unchanged.
    target["rng_dropped"] = (source["tp"], num_stages(source["pp"])) != (
        tp,
        num_stages(pipe_parallel_size),
    )
    return target


def _write_model_states(checkpoint_dir, output_dir, target):
    """One model-states file per new model-parallel rank (TP x PP for the
    pipeline engine, TP for the sequential model)."""
    from deepspeed.checkpoint.constants import PARAM_SHAPES

    layout = target["layout"]
    ranks = layout["tp"] * (num_stages(layout["pp"]) if layout["pp"] >= 1 else 1)
    sources = _model_states_files(checkpoint_dir)
    for rank in range(ranks):
        # Same layout: each rank keeps its own file (and RNG state).
        source = sources[rank] if not target["rng_dropped"] else sources[0]
        state = _load(source)
        state["module"] = None  # Weights come from the universal files.
        for key in (PARAM_SHAPES, "frozen_param_shapes", "frozen_param_fragments"):
            state.pop(key, None)
        state["mp_world_size"] = ranks
        state["dp_world_size"] = layout["dp"]
        state["args"] = dict(
            state.get("args") or {},
            model_parallel_size=layout["tp"],
            make_vocab_size_divisible_by=target["vocab"]["divisible_by"],
            padded_vocab_size=target["vocab"]["padded"],
        )
        if target["rng_dropped"]:
            for key in RNG_KEYS + ("checkpoint_validation_logits",):
                state.pop(key, None)
        state[RESHARDING_KEY] = target
        torch.save(
            state, os.path.join(output_dir, f"mp_rank_{rank:02d}_model_states.pt")
        )
        del state


def reshard_checkpoint(
    checkpoint_dir,
    output_dir,
    model_parallel_size,
    pipe_parallel_size,
    data_parallel_size=None,
    make_vocab_size_divisible_by=None,
    num_workers=4,
    log=print,
):
    """Convert the checkpoint in `checkpoint_dir` (a global_step* folder) into
    a universal checkpoint in `output_dir` for the given layout. Returns the
    new checkpoint's resharding metadata."""
    if os.path.exists(output_dir) and os.listdir(output_dir):
        raise ReshardingError(f"{output_dir} already exists and isn't empty.")
    metadata, shapes = read_metadata(checkpoint_dir)
    validate_target_layout(metadata, model_parallel_size, pipe_parallel_size)

    vocab = metadata["vocab"]
    # By default keep the padded size: the padding rows are part of the
    # softmax, so changing their number changes the model's outputs.
    divisor = (
        make_vocab_size_divisible_by
        or default_vocab_divisor(metadata, model_parallel_size)
        or vocab["divisible_by"]
    )
    if vocab["size"] is None:
        # Without the tokenizer's size the padding can't be told apart, so the
        # padded size has to stay.
        if vocab["padded"] % model_parallel_size or make_vocab_size_divisible_by:
            raise ReshardingError(
                "The checkpoint doesn't record the tokenizer's vocabulary size, so "
                f"the padded vocabulary ({vocab['padded']} rows) can't change."
            )
    target = _target_metadata(
        metadata,
        model_parallel_size,
        pipe_parallel_size,
        data_parallel_size or metadata["layout"]["dp"],
        divisor,
    )
    if target["vocab"]["padded"] != vocab["padded"]:
        log(
            f"WARNING: the padded vocabulary changes from {vocab['padded']} to "
            f"{target['vocab']['padded']} rows. The extra rows are part of the "
            "softmax, so the model's outputs change slightly."
        )
    if divisor != vocab["divisible_by"]:
        log(f"Set make_vocab_size_divisible_by: {divisor} in the new config.")

    os.makedirs(output_dir, exist_ok=True)
    log(f"Gathering every parameter from {checkpoint_dir} ...")
    stage_dirs = _convert_to_universal(
        checkpoint_dir,
        output_dir,
        metadata,
        shapes,
        num_workers,
        num_stages(pipe_parallel_size),
    )
    if stage_dirs:
        target["optimizer_stage_dirs"] = stage_dirs

    zero_dir = os.path.join(output_dir, "zero")
    for canonical, spec in metadata["params"].items():
        source_name = run_param_name(
            canonical, metadata["naming"], metadata["tied_embedding_index"]
        )
        if spec["vocab"] and vocab["size"] is not None:
            _repad_vocab_tensor(
                os.path.join(zero_dir, source_name),
                vocab["size"],
                target["vocab"]["padded"],
            )
        target_name = run_param_name(
            canonical, target["naming"], target["tied_embedding_index"]
        )
        if target_name != source_name:
            os.rename(
                os.path.join(zero_dir, source_name), os.path.join(zero_dir, target_name)
            )

    _write_model_states(checkpoint_dir, output_dir, target)
    # DeepSpeed reads <tag>/zero/optimizer_state.pt. Give stages with distinct
    # settings their own tag, sharing the tensors and rank files by relative
    # links so the checkpoint can be moved as a unit.
    root_dir = Path(output_dir)
    for directory in stage_dirs.values():
        stage_dir = root_dir / directory
        for path in root_dir.glob(MODEL_STATES_GLOB):
            (stage_dir / path.name).symlink_to(Path("..") / path.name)
        for path in (root_dir / "zero").iterdir():
            if path.is_dir():
                (stage_dir / "zero" / path.name).symlink_to(
                    Path("../..") / "zero" / path.name
                )
    # Configs saved with the checkpoint, for reference.
    configs = os.path.join(checkpoint_dir, "configs")
    if os.path.isdir(configs):
        shutil.copytree(configs, os.path.join(output_dir, "configs"))
    root, tag = os.path.split(os.path.normpath(output_dir))
    with open(os.path.join(root, "latest_universal"), "w") as f:
        f.write(tag)
    if target["rng_dropped"]:
        log(
            "The TP or PP size changed, so the resumed run starts from fresh RNG states."
        )
    log(f'Wrote {output_dir}. Load it with "checkpoint": {{"load_universal": true}}.')
    return target
