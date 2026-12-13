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

"""Layout-independent description of a model's parameters, for resharding
checkpoints to any tensor-, pipeline- and data-parallel layout.

Resharding goes through DeepSpeed's universal checkpoint format, which stores
every parameter as one full tensor (with its fp32 master copy and optimizer
state) and cuts it again for the layout of the run that loads it. That needs,
for every parameter:

- how it is split across tensor-parallel ranks (`megatron.mpu.TPLayout`), and
- a name that does not depend on the layout. The pipeline engine and the
  sequential model used for pipe_parallel_size 0 name parameters differently,
  so specs are keyed by the pipeline engine's names ("canonical" names).

This module builds those specs from a live model and turns them into the
`universal_checkpoint_info` that DeepSpeed's converter reads.
"""

import re
from collections import defaultdict
from typing import Dict, Optional

from megatron import mpu

# Key of the metadata in each checkpoint's mp_rank_*_model_states.pt.
RESHARDING_KEY = "neox_resharding"
RESHARDING_VERSION = 1

PIPE_NAMING = "pipe"
SEQUENTIAL_NAMING = "sequential"
NAMINGS = (PIPE_NAMING, SEQUENTIAL_NAMING)

# GPT2ModelPipe ties the input and output embeddings under this key, with the
# input embedding as layer 0.
TIED_EMBEDDING_KEY = "embed"
TIED_PREFIX = "tied_modules."
SEQUENTIAL_PREFIX = "sequential."


def _tied_prefix(tied_key: str) -> str:
    return f"{TIED_PREFIX}{tied_key}."


def canonical_param_name(
    name: str,
    naming: str,
    tied_embedding_index: Optional[int] = None,
    tied_key: str = TIED_EMBEDDING_KEY,
) -> str:
    """The pipeline engine's name for a parameter named `name` under `naming`.

    The pipeline engine names layer parameters by global layer index
    ("3.attention.dense.weight") and tied parameters by their key
    ("tied_modules.embed.word_embeddings.weight"). The sequential model puts
    both under "sequential.<index>.", with the tied owner at
    `tied_embedding_index`.
    """
    if naming == PIPE_NAMING:
        return name
    if naming != SEQUENTIAL_NAMING:
        raise ValueError(f"Unknown parameter naming {naming!r}.")
    if not name.startswith(SEQUENTIAL_PREFIX):
        raise ValueError(f"{name!r} is not a sequential model parameter name.")
    index, _, rest = name[len(SEQUENTIAL_PREFIX) :].partition(".")
    if not index.isdigit() or not rest:
        raise ValueError(f"{name!r} is not a sequential model parameter name.")
    if tied_embedding_index is not None and int(index) == tied_embedding_index:
        return _tied_prefix(tied_key) + rest
    return f"{index}.{rest}"


def run_param_name(
    canonical: str,
    naming: str,
    tied_embedding_index: Optional[int] = None,
    tied_key: str = TIED_EMBEDDING_KEY,
) -> str:
    """Inverse of `canonical_param_name`."""
    if naming == PIPE_NAMING:
        return canonical
    if naming != SEQUENTIAL_NAMING:
        raise ValueError(f"Unknown parameter naming {naming!r}.")
    prefix = _tied_prefix(tied_key)
    if canonical.startswith(prefix):
        if tied_embedding_index is None:
            raise ValueError(
                f"{canonical!r} is a tied parameter, but the model has no tied embedding."
            )
        return f"{SEQUENTIAL_PREFIX}{tied_embedding_index}.{canonical[len(prefix):]}"
    return SEQUENTIAL_PREFIX + canonical


def build_param_specs(
    module,
    tp_world_size: int,
    naming: str,
    tied_embedding_index: Optional[int] = None,
) -> Dict[str, dict]:
    """Describe every parameter of `module` independently of the layout.

    Returns {canonical name: spec}, where spec has the full (unsplit) `shape`
    and the fields of the parameter's TPLayout.
    """
    specs = {}
    for name, param in module.named_parameters():
        layout = mpu.get_tp_layout(param)
        shape = list(param.shape)
        if layout.partition_dim is not None:
            if layout.partition_dim >= len(shape):
                raise ValueError(
                    f"{name}: partition_dim {layout.partition_dim} is out of range "
                    f"for shape {tuple(shape)}."
                )
            shape[layout.partition_dim] *= tp_world_size
        if (
            layout.parts is not None
            and sum(layout.parts) != shape[layout.partition_dim]
        ):
            raise ValueError(
                f"{name}: parts {layout.parts} do not add up to the full size "
                f"{shape[layout.partition_dim]} along dim {layout.partition_dim}."
            )
        canonical = canonical_param_name(name, naming, tied_embedding_index)
        specs[canonical] = {
            "shape": shape,
            "partition_dim": layout.partition_dim,
            "parts": list(layout.parts) if layout.parts is not None else None,
            "vocab": layout.vocab,
            "reshardable": layout.reshardable,
            "trainable": bool(param.requires_grad),
        }
    return specs


def tp_slice(full, spec: dict, tp_size: int, tp_rank: int):
    """Rank `tp_rank`'s slice of the full tensor `full` under `spec`. This is
    what a layout means: each part is split into `tp_size` equal chunks, and a
    rank holds its chunk of every part, in order."""
    import torch

    dim = spec["partition_dim"]
    if dim is None:
        return full
    parts = full.split(spec["parts"], dim) if spec["parts"] is not None else (full,)
    for part in parts:
        if part.shape[dim] % tp_size:
            raise ValueError(
                f"Size {part.shape[dim]} along dim {dim} does not split into "
                f"{tp_size} tensor-parallel ranks."
            )
    return torch.cat([part.chunk(tp_size, dim)[tp_rank] for part in parts], dim)


def tp_unslice(slices, spec: dict):
    """The full tensor from every rank's slice, in rank order (inverse of
    `tp_slice`)."""
    import torch

    dim = spec["partition_dim"]
    if dim is None:
        return slices[0]
    tp_size = len(slices)
    if spec["parts"] is None:
        return torch.cat(list(slices), dim)
    local_parts = [part // tp_size for part in spec["parts"]]
    per_rank = [s.split(local_parts, dim) for s in slices]
    return torch.cat(
        [
            torch.cat([parts[i] for parts in per_rank], dim)
            for i in range(len(local_parts))
        ],
        dim,
    )


def merge_param_specs(spec_dicts) -> Dict[str, dict]:
    """Union of the specs saved by each pipeline stage / TP rank."""
    merged = {}
    for specs in spec_dicts:
        for name, spec in specs.items():
            if name in merged and merged[name] != spec:
                raise ValueError(
                    f"Ranks disagree on the layout of {name}: {merged[name]} vs {spec}."
                )
            merged[name] = spec
    return merged


def _generalize(run_name: str) -> str:
    """A regex matching `run_name` with any layer index, so one pattern covers
    the same parameter in every layer."""
    for prefix, regex in ((SEQUENTIAL_PREFIX, r"sequential\.\d+\."), ("", r"\d+\.")):
        if run_name.startswith(prefix):
            index, _, rest = run_name[len(prefix) :].partition(".")
            if index.isdigit() and rest:
                return f"^{regex}{re.escape(rest)}$"
    return f"^{re.escape(run_name)}$"


def _merge_kind(spec: dict):
    """How DeepSpeed's converter joins the TP slices of a parameter."""
    if spec["partition_dim"] is None:
        return ("replicated",)
    if spec["parts"] is not None:
        shape = list(spec["shape"])
        shape[spec["partition_dim"]] = tuple(spec["parts"])
        return ("parts", spec["partition_dim"], tuple(shape))
    if spec["partition_dim"] == 0:
        # DeepSpeed's default: concatenate along dim 0.
        return ("dim0",)
    if spec["partition_dim"] == 1:
        return ("dim1",)
    raise ValueError(
        f"Splits along dim {spec['partition_dim']} are not supported by DeepSpeed's "
        "universal checkpoints."
    )


def universal_checkpoint_info(
    specs: Dict[str, dict],
    naming: str,
    tied_embedding_index: Optional[int] = None,
) -> dict:
    """The `universal_checkpoint_info` DeepSpeed's ds_to_universal converter
    reads, with patterns for the parameter names of a run using `naming`.

    Vocabulary padding is not handed to DeepSpeed: the NeoX converter re-pads
    vocabulary tensors itself, so they are plain dim-0 splits here.
    """
    from deepspeed.checkpoint import constants as ds

    by_pattern = defaultdict(list)
    for canonical, spec in specs.items():
        run_name = run_param_name(canonical, naming, tied_embedding_index)
        by_pattern[_generalize(run_name)].append((run_name, _merge_kind(spec)))

    patterns = defaultdict(list)  # merge kind -> patterns
    for pattern, members in by_pattern.items():
        if len({kind for _, kind in members}) == 1:
            patterns[members[0][1]].append(pattern)
        else:
            # Layers disagree (e.g. different sizes), so match them one by one.
            for run_name, kind in members:
                patterns[kind].append(f"^{re.escape(run_name)}$")

    sub_params = []
    for kind, kind_patterns in patterns.items():
        if kind[0] == "parts":
            sub_params.append(
                {
                    "patterns": sorted(kind_patterns),
                    "shape": kind[2],
                    "partition_dim": kind[1],
                }
            )
    info = {
        ds.UNIVERSAL_CHECKPOINT_VERSION_KEY: ds.UNIVERSAL_CHECKPOINT_VERSION_VALUE,
        ds.TP_REPLICATED_PARAMETER_PATTERNS: sorted(patterns[("replicated",)]),
        ds.PARAMETER_WITH_ROW_PARALLELISM_PATTERNS: sorted(patterns[("dim1",)]),
        ds.PARAMETER_WITH_SUB_PARAMS: sub_params,
    }
    if naming == PIPE_NAMING and any(n.startswith(TIED_PREFIX) for n in specs):
        # The output stage holds a copy of the tied embedding; keep stage 0's.
        info[ds.PIPELINE_REPLICATED_PARAMETER_PATTERNS] = [f"^{re.escape(TIED_PREFIX)}"]
    return info


# ------------------------------------------------------------------ validation


def padded_vocab_size(vocab_size: int, divisible_by: int, tp_size: int) -> int:
    """The padded vocabulary size NeoX uses (see _vocab_size_with_padding)."""
    multiple = divisible_by * tp_size
    return -(-vocab_size // multiple) * multiple


def num_stages(pipe_parallel_size: int) -> int:
    # pipe_parallel_size 0 runs the sequential model: one stage.
    return max(int(pipe_parallel_size), 1)


def model_constraints(neox_args) -> dict:
    """What a new layout must satisfy that the parameter shapes don't show.

    tp_must_divide: sizes the tensor-parallel size has to divide.
    tp_fixed: reasons the model computes something different at another TP size.
    tp_must_be_one: reasons the model only runs without tensor parallelism.
    one_stage_or_fixed: reasons parameter names depend on the pipeline stages.
    """
    from megatron.model.transformer import is_moe_layer

    layer_types = set(neox_args.attention_config)
    tp_must_divide = {"num_attention_heads": neox_args.num_attention_heads}
    if neox_args.num_kv_heads:
        tp_must_divide["num_kv_heads"] = neox_args.num_kv_heads
    if any(is_moe_layer(neox_args, i) for i in range(neox_args.num_layers)):
        tp_must_divide["moe_num_experts"] = neox_args.moe_num_experts

    tp_fixed = []
    if layer_types & {"gmlp", "amlp"}:
        tp_fixed.append(
            "gMLP/aMLP spatial gating units work on each rank's own features"
        )
    for name, label in (("qk_norm", "Q/K"), ("v_norm", "V")):
        if (
            getattr(neox_args, f"use_{name}")
            and getattr(neox_args, f"{name}_type") == "across_heads"
            and not getattr(neox_args, f"{name}_across_tp")
        ):
            tp_fixed.append(
                f"the across-heads {label} norm computes its statistics over each "
                f"rank's heads ({name}_across_tp is off)"
            )

    tp_must_be_one = []
    if "rwkv" in layer_types:
        tp_must_be_one.append("RWKV layers only run with model_parallel_size 1")

    one_stage_or_fixed = []
    if neox_args.pos_emb == "rpe":
        one_stage_or_fixed.append(
            "the relative position bias (pos_emb: rpe) is shared by the layers of "
            "each pipeline stage and saved under that stage's first layer"
        )
    return {
        "tp_must_divide": tp_must_divide,
        "tp_fixed": tp_fixed,
        "tp_must_be_one": tp_must_be_one,
        "one_stage_or_fixed": one_stage_or_fixed,
        "num_layers": neox_args.num_layers,
    }


def _first(names, limit=3):
    names = sorted(names)
    shown = ", ".join(names[:limit])
    return shown + (f" and {len(names) - limit} more" if len(names) > limit else "")


def check_target_layout(metadata: dict, tp: int, pipe_parallel_size: int) -> list:
    """Every reason the checkpoint described by `metadata` cannot be resharded
    to `tp` tensor-parallel ranks and `pipe_parallel_size` (an empty list if it
    can). Data parallelism needs no checks: any size works."""
    errors = []
    source = metadata["layout"]
    constraints = metadata["constraints"]
    tp_changes = tp != source["tp"]
    if tp < 1:
        errors.append(f"model_parallel_size must be at least 1, got {tp}.")
        return errors

    for name, size in constraints["tp_must_divide"].items():
        if size % tp:
            errors.append(
                f"{name} ({size}) is not divisible by model_parallel_size {tp}."
            )
    if tp_changes:
        for reason in constraints["tp_fixed"]:
            errors.append(
                f"model_parallel_size can't change from {source['tp']}: {reason}."
            )
    if tp > 1:
        for reason in constraints["tp_must_be_one"]:
            errors.append(f"{reason}.")

    stages, source_stages = num_stages(pipe_parallel_size), num_stages(source["pp"])
    if stages != source_stages:
        for reason in constraints["one_stage_or_fixed"]:
            errors.append(
                f"The number of pipeline stages can't change from {source_stages}: "
                f"{reason}."
            )
    if stages > constraints["num_layers"]:
        errors.append(
            f"pipe_parallel_size {pipe_parallel_size} is more than the "
            f"{constraints['num_layers']} layers."
        )

    uneven, fixed, frozen = [], [], []
    for name, spec in metadata["params"].items():
        if not spec["trainable"]:
            frozen.append(name)
        dim = spec["partition_dim"]
        if dim is None or spec["vocab"]:
            # Vocabulary tensors are re-padded for the new TP size.
            continue
        sizes = spec["parts"] or [spec["shape"][dim]]
        if any(size % tp for size in sizes):
            uneven.append(name)
        if tp_changes and not spec["reshardable"]:
            fixed.append(name)
    if uneven:
        errors.append(
            f"These parameters don't split evenly into {tp} tensor-parallel ranks: "
            f"{_first(uneven)}."
        )
    if fixed:
        errors.append(
            f"These parameters only make sense at model_parallel_size "
            f"{source['tp']}: {_first(fixed)}."
        )
    if frozen:
        errors.append(
            "Universal checkpoints only carry trainable parameters, and these are "
            f"frozen: {_first(frozen)}."
        )
    return errors


def validate_target_layout(metadata: dict, tp: int, pipe_parallel_size: int) -> None:
    """Raise ValueError listing every reason `check_target_layout` finds."""
    errors = check_target_layout(metadata, tp, pipe_parallel_size)
    if errors:
        target = f"model_parallel_size {tp}, pipe_parallel_size {pipe_parallel_size}"
        raise ValueError(
            f"Can't reshard this checkpoint to {target}:\n- " + "\n- ".join(errors)
        )


# ------------------------------------------------------------------ metadata


def get_resharding_metadata(neox_args, module) -> dict:
    """What the resharding converter needs from a checkpoint: the layout it was
    saved with, the config rules a new layout must meet, and a spec of every
    parameter of `module` (this rank's pipeline stage).

    Never raises: a model it can't describe still saves, with the reason in
    place of the specs, and the converter reports it.
    """
    try:
        naming = PIPE_NAMING if neox_args.is_pipe_parallel else SEQUENTIAL_NAMING
        tied_embedding_index = None if neox_args.no_weight_tying else 0
        tp = mpu.get_model_parallel_world_size()
        tokenizer = getattr(neox_args, "tokenizer", None)
        return {
            "version": RESHARDING_VERSION,
            "naming": naming,
            "tied_embedding_index": tied_embedding_index,
            "layout": {
                "tp": tp,
                "pp": neox_args.pipe_parallel_size,
                "dp": mpu.get_data_parallel_world_size(),
            },
            "vocab": {
                "size": getattr(tokenizer, "vocab_size", None),
                "padded": neox_args.padded_vocab_size,
                "divisible_by": neox_args.make_vocab_size_divisible_by,
            },
            "train_batch_size": neox_args.train_batch_size,
            "constraints": model_constraints(neox_args),
            "params": build_param_specs(module, tp, naming, tied_embedding_index),
        }
    except Exception as e:
        from megatron import print_rank_0

        print_rank_0(
            "WARNING: this checkpoint can't be resharded to another parallel "
            f"layout: {type(e).__name__}: {e}"
        )
        return {"version": RESHARDING_VERSION, "error": f"{type(e).__name__}: {e}"}


# ------------------------------------------------------------- loading checks

# Optimizer group keys that may differ between the saving and loading runs:
# the LR scheduler sets the learning rate, and DeepSpeed restores the step.
_RUNTIME_GROUP_KEYS = {"params", "lr", "initial_lr", "step"}


def check_loaded_layout(metadata: dict, tp: int, pipe_parallel_size: int) -> list:
    """Reasons a resharded checkpoint doesn't fit this run's layout."""
    layout = metadata["layout"]
    naming = PIPE_NAMING if pipe_parallel_size >= 1 else SEQUENTIAL_NAMING
    expected = (layout["tp"], metadata["naming"], num_stages(layout["pp"]))
    found = (tp, naming, num_stages(pipe_parallel_size))
    if expected == found:
        return []
    return [
        f"The checkpoint was resharded for model_parallel_size {layout['tp']} and "
        f"pipe_parallel_size {layout['pp']}, but this run uses model_parallel_size "
        f"{tp} and pipe_parallel_size {pipe_parallel_size}. Reshard it again for "
        "this layout (any data-parallel size works)."
    ]


def check_param_shapes(metadata: dict, local_shapes: Dict[str, tuple], tp: int) -> list:
    """Reasons this rank's parameters (canonical name -> shape) don't match the
    checkpoint cut for `tp` ranks. Catches parameters whose layout was
    declared wrongly: they would otherwise load the wrong slice."""
    errors = []
    for name, shape in local_shapes.items():
        spec = metadata["params"].get(name)
        if spec is None:
            errors.append(f"{name} is not in the checkpoint.")
            continue
        expected = list(spec["shape"])
        if spec["partition_dim"] is not None:
            expected[spec["partition_dim"]] //= tp
        if list(shape) != expected:
            errors.append(
                f"{name} has shape {tuple(shape)}, but the checkpoint holds "
                f"{tuple(expected)} per rank."
            )
    return errors


def _differs(a, b) -> bool:
    import torch

    if torch.is_tensor(a) or torch.is_tensor(b):
        return not (torch.is_tensor(a) and torch.is_tensor(b) and torch.equal(a, b))
    return a != b


def same_saved_param_groups(first: list, second: list) -> bool:
    """Compare all saved group settings, including the scheduled LR and step.

    The flattened parameter IDs are local to each optimizer partition.
    """
    if len(first) != len(second):
        return False
    for a, b in zip(first, second):
        keys = a.keys() - {"params"}
        if keys != b.keys() - {"params"} or any(_differs(a[k], b[k]) for k in keys):
            return False
    return True


def check_param_groups(saved_groups: list, live_groups: list) -> list:
    """Reasons the optimizer's parameter groups don't match the saved ones.

    DeepSpeed's universal loader pairs groups by position and copies the saved
    group's settings (weight decay, ...) into the live one, so the two runs
    need the same groups in the same order on every rank. With mup or
    completep the groups depend on the layers a pipeline stage holds.
    """
    if len(saved_groups) != len(live_groups):
        return [
            f"The checkpoint has {len(saved_groups)} optimizer parameter groups, "
            f"but this rank has {len(live_groups)}. (With mup or completep the "
            "groups depend on the layers each pipeline stage holds.)"
        ]
    errors = []
    for index, (saved, live) in enumerate(zip(saved_groups, live_groups)):
        keys = (saved.keys() & live.keys()) - _RUNTIME_GROUP_KEYS
        differ = sorted(k for k in keys if _differs(saved[k], live[k]))
        if differ:
            errors.append(
                f"Optimizer parameter group {index} differs from the checkpoint's in "
                + ", ".join(f"{k} ({saved[k]!r} vs {live[k]!r})" for k in differ)
                + "."
            )
    return errors
