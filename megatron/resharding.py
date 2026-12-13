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
