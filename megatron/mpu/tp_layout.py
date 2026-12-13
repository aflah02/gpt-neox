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

"""How a parameter is cut across tensor-parallel ranks.

Checkpoint resharding (see megatron/resharding.py) rebuilds every parameter as
one full tensor and cuts it again for a new tensor-parallel size, so it needs to
know each parameter's layout. Most layouts come from the `model_parallel` and
`partition_dim` attributes that the parallel layers already set. Modules declare
the rest with `set_tp_layout`: fused tensors whose per-rank layout depends on
the tensor-parallel size, vocabulary-padded tensors, and split tensors that are
not built from the parallel layers.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

TP_LAYOUT_ATTR = "tp_layout"


@dataclass(frozen=True)
class TPLayout:
    """Layout of one parameter across tensor-parallel ranks.

    partition_dim: dimension the full tensor is split along, or None when every
        rank holds the same full tensor.
    parts: for fused tensors, the full sizes of the sub-tensors stacked along
        `partition_dim`. Each rank holds its slice of every part, in order (e.g.
        [Q | K | V] for a GQA projection), so the sub-tensors are split one by
        one rather than the fused tensor as a whole.
    vocab: rows along dim 0 are vocabulary entries, padded to a size that
        depends on the tensor-parallel size.
    reshardable: False for per-rank tensors that only make sense at the
        tensor-parallel size they were trained with.
    """

    partition_dim: Optional[int] = None
    parts: Optional[Tuple[int, ...]] = None
    vocab: bool = False
    reshardable: bool = True

    def __post_init__(self):
        if self.parts is not None:
            if self.partition_dim is None:
                raise ValueError("A fused layout needs a partition_dim.")
            object.__setattr__(self, "parts", tuple(int(p) for p in self.parts))
        if self.vocab and self.partition_dim != 0:
            raise ValueError("Vocabulary tensors are split along dim 0.")


def set_tp_layout(
    param, partition_dim=None, parts=None, vocab=False, reshardable=True
) -> None:
    """Declare how `param` is cut across tensor-parallel ranks. No-op for None."""
    if param is None:
        return
    setattr(
        param,
        TP_LAYOUT_ATTR,
        TPLayout(
            partition_dim=partition_dim,
            parts=parts,
            vocab=vocab,
            reshardable=reshardable,
        ),
    )


def get_tp_layout(param) -> TPLayout:
    """The declared layout, else the one implied by the parallel-layer
    attributes (NeoX's `model_parallel` or Transformer Engine's
    `tensor_model_parallel`), else replicated."""
    layout = getattr(param, TP_LAYOUT_ATTR, None)
    if layout is not None:
        return layout
    if getattr(param, "model_parallel", False) or getattr(
        param, "tensor_model_parallel", False
    ):
        return TPLayout(partition_dim=param.partition_dim)
    return TPLayout()


def split_in_halves(full_size: int) -> Tuple[int, int]:
    """Parts of a gated projection that stacks [value | gate] on every rank."""
    if full_size % 2:
        raise ValueError(f"A gated projection needs an even size, got {full_size}.")
    return (full_size // 2, full_size // 2)
