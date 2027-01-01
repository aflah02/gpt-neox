# Copyright (c) 2027, EleutherAI
# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Muon, ported from NVIDIA's implementation.

Newton-Schulz and the Muon update come from NVIDIA Emerging-Optimizers
(https://github.com/NVIDIA-NeMo/Emerging-Optimizers, commit 298c02b:
orthogonalized_optimizers/muon_utils.py, muon.py and orthogonalized_optimizer.py).
Tensor parallelism, QKV splitting and the defaults come from Megatron-LM's
TensorParallelMuon (https://github.com/NVIDIA/Megatron-LM, commit ff7fe98:
megatron/core/optimizer/emerging_optimizers.py and optimizer_config.py).

Left out for now: the Triton SYRK kernels, Megatron's GTP remat sharding, its "auto"
tp_mode cost model, per-head QKV splitting and the layer-wise distributed optimizer.
"""

import logging
from contextlib import contextmanager
from itertools import chain, cycle, islice, repeat
from typing import Callable, Iterator, Literal, Optional, Sequence, Tuple

import torch
from torch.optim import Optimizer

NSCoeffT = Literal[
    "simple", "quintic", "polar_express", "cans", "aol", "deepseekv4", "cubic5"
]
MuonScaleT = Literal["shape_scaling", "spectral", "unit_rms_norm"]
FP32MatmulPrecT = Literal["highest", "high", "medium"]
TPModeT = Literal["blockwise", "duplicated", "distributed"]
CoeffIterMode = Literal["cycle", "repeat_last", "repeat_penultimate"]

_COEFFICIENT_SETS = {
    # Values are rounded to closest representable in single precision.
    "simple": [
        (3.4445, -4.7750, 2.0315),
    ],
    "quintic": [
        # optimized for a quintic iteration.
        # Source: https://leloykun.github.io/ponder/muon-opt-coeffs/#how-do-we-optimize-the-coefficients
        # Numbers from: https://github.com/KellerJordan/modded-nanogpt/blob/0674386070ceb4dcd207e1aca747ffcea6c15250/train_gpt_medium.py#L45
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ],
    "polar_express": [
        # Polar Express iteration from: https://arxiv.org/abs/2505.16932
        # We include PolarExpress' division by 1.01^polynomial_degree (as stated in their
        # Algorithm 1) in the coefficient list. This is a safety factor for numerical stability.
        (8.2051, -22.9019, 16.4607),
        (4.0664, -2.8612, 0.5184),
        (3.9096, -2.8234, 0.5250),
        (3.2856, -2.4153, 0.4853),
        (2.2779, -1.6198, 0.3985),
        (1.8726, -1.2307, 0.3585),
        (1.8564, -1.2132, 0.3568),
        # Guarded copy of the final tuple: (a / 1.01, b / 1.01**3, c / 1.01**5), rounded to
        # 4 decimals. Used for extra iterations before the unguarded final step.
        (1.8564, -1.2132, 0.3568),
        (1.8750, -1.2500, 0.3750),
    ],
    "cans": [
        # CANS from: http://arxiv.org/abs/2506.10935
        # CANS iteration (Remez + adaptive interval) based coefficients.
        # Source (for generating CANS coefficients): https://github.com/GrishKate/accelerating_orthogonalization/blob/main/polynomials.py
        (8.4703, -25.1081, 18.6293),
        (4.1828, -3.1087, 0.5806),
        (3.9619, -2.9541, 0.5630),
        (3.2866, -2.4647, 0.5074),
        (2.2737, -1.6447, 0.4162),
    ],
    "aol": [
        # from https://github.com/thib-s/flash-newton-schulz/blob/main/newton_schulz_triton.py#L511
        (4.0098, -7.0585, 2.4635),
        (3.4585, -5.5479, 2.5959),
        (2.7573, -3.2939, 1.4254),
        (2.7215, -3.0494, 1.3169),
    ],
    # From DeepSeekV4: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/resolve/main/DeepSeek_V4.pdf
    "deepseekv4": [(3.4445, -4.7750, 2.0315)] * 8 + [(2.0, -1.5, 0.5)] * 2,
    "cubic5": [
        # Relaxed cubic Newton-Schulz schedule for Muon.
        # Source: https://arxiv.org/abs/2606.00371
        # The coefficients were optimized for the relaxed singular-value band with an
        # effective BF16 lower bound l0 = 7e-3. Setting c=0 selects the cubic path in the
        # Newton-Schulz step and avoids the Gram-square matmul.
        (3.3656576, -3.3420992, 0.0),
        (2.5744352, -1.4957376, 0.0),
        (2.5368962, -1.4312570, 0.0),
        (2.4418906, -1.2764040, 0.0),
        (2.2230472, -0.9630650, 0.0),
    ],
}

_COEFFICIENT_ITER_MODES = {
    "polar_express": "repeat_penultimate",
    "cans": "repeat_last",
    "deepseekv4": "repeat_last",
}


@contextmanager
def fp32_matmul_precision(precision: FP32MatmulPrecT = "highest"):
    """Context manager for setting the precision of matmuls."""
    prev_val = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(prev_val)


def _group_size(group) -> int:
    if group is None or not torch.distributed.is_initialized():
        return 1
    return torch.distributed.get_world_size(group=group)


def _group_rank(group) -> int:
    if group is None or not torch.distributed.is_initialized():
        return 0
    return torch.distributed.get_rank(group=group)


def _fnorm(x: torch.Tensor, batched: bool = False) -> torch.Tensor:
    """Frobenius norm of a float32 tensor, or of each matrix of a 3D batch, accumulated
    in float64."""
    dim = (-2, -1) if batched else None
    return torch.linalg.vector_norm(x, dim=dim, dtype=torch.float64).float()


def get_coefficient_iterator(
    steps: int,
    coefficient_sets: Sequence[Tuple[float, float, float]],
    mode: CoeffIterMode = "cycle",
) -> Iterator[Tuple[float, float, float]]:
    """Iterate through coefficient sets with configurable end behavior.

    - "cycle": after the last element, restart from the beginning.
    - "repeat_last": after the last element, keep yielding the last tuple.
    - "repeat_penultimate": consume the prefix, repeat the penultimate tuple for extra
      steps, and finish with the last tuple. Short schedules truncate the prefix.
    """
    if not coefficient_sets:
        raise ValueError("coefficient_sets must be non-empty.")
    if mode == "cycle":
        base = cycle(coefficient_sets)
    elif mode == "repeat_last":
        base = chain(coefficient_sets, repeat(coefficient_sets[-1]))
    elif mode == "repeat_penultimate":
        if len(coefficient_sets) < 2:
            raise ValueError(
                "repeat_penultimate requires at least two coefficient tuples."
            )
        base = chain(
            coefficient_sets[:-2],
            repeat(coefficient_sets[-2], max(0, steps - len(coefficient_sets) + 1)),
            coefficient_sets[-1:],
        )
    else:
        raise ValueError(
            f"Invalid mode: {mode}. Expected 'cycle', 'repeat_last', or 'repeat_penultimate'."
        )
    return islice(base, steps)


def distributed_normalize_p2(x: torch.Tensor, group) -> torch.Tensor:
    """Normalize a tensor by its distributed Frobenius norm.

    The squared sum is accumulated in float64 so that tiny entries do not underflow to
    zero when squared in float32.
    """
    x_sq = x.double()
    x_sq_sum = (x_sq * x_sq).sum()
    torch.distributed.all_reduce(
        x_sq_sum, op=torch.distributed.ReduceOp.SUM, group=group
    )
    norm = torch.sqrt(x_sq_sum).to(x.dtype)
    return x / norm


def newton_schulz_step(X, a, b, c, tp_group=None):
    """One Newton-Schulz step. Supports X sharded along its smaller (orthogonalized)
    dimension across tp_group."""
    A = X @ X.mT
    if tp_group is not None:
        A = A.to(torch.float32)
        torch.distributed.all_reduce(
            A, op=torch.distributed.ReduceOp.SUM, group=tp_group
        )
        A = A.to(X.dtype)
    if c != 0.0:
        B = torch.addmm(A, A, A, alpha=c, beta=b)
        X = torch.addmm(X, B, X, alpha=1.0, beta=a)
    else:
        X = torch.addmm(X, A, X, alpha=b, beta=a)
    return X


def batched_newton_schulz_step(X, a, b, c, tp_group=None):
    """newton_schulz_step on a batch of matrices of shape (B, M, N)."""
    A = X @ X.mT
    if tp_group is not None:
        A = A.to(torch.float32)
        torch.distributed.all_reduce(
            A, op=torch.distributed.ReduceOp.SUM, group=tp_group
        )
        A = A.to(X.dtype)
    if c != 0.0:
        B = torch.baddbmm(A, A, A, alpha=c, beta=b)
        X = torch.baddbmm(X, B, X, alpha=1.0, beta=a)
    else:
        X = torch.baddbmm(X, A, X, alpha=b, beta=a)
    return X


def newton_schulz(
    x: torch.Tensor,
    steps: int,
    coefficient_type: str = "quintic",
    custom_coefficient_sets: Optional[list] = None,
    transpose: Optional[bool] = None,
    tp_group=None,
) -> torch.Tensor:
    """Newton-Schulz iteration for the zeroth power / orthogonalization of x.

    Returns something like U S' V^T, with S' diagonal and noisy around 1, where
    U S V^T = x is the SVD. x must be float32, 2D (M, N) or 3D (B, M, N). With
    torch.get_float32_matmul_precision() == "medium" the iteration runs in bf16.
    """
    if x.ndim < 2 or x.ndim > 3:
        raise TypeError(f"Input tensor x must be 2d or 3d (batched 2d), got {x.ndim}d")
    if x.dtype != torch.float32:
        raise TypeError(f"Input tensor x must be in float32, got {x.dtype}")

    # Ensure spectral norm is at most 1 by normalizing with the Frobenius norm. A norm of
    # exactly 0 means the input is all zeros, which isn't guarded.
    if tp_group is not None:
        X = distributed_normalize_p2(x, tp_group)
    else:
        norm = _fnorm(x, batched=x.ndim == 3)
        X = x / (norm.view(-1, 1, 1) if x.ndim == 3 else norm)

    # transpose tensor to perform whitening on the smaller dimension
    if transpose is None:
        transpose = x.size(-2) > x.size(-1)
    if transpose:
        X = X.mT

    if coefficient_type in _COEFFICIENT_SETS:
        coefficient_sets = _COEFFICIENT_SETS[coefficient_type]
    elif coefficient_type == "custom":
        if custom_coefficient_sets is None:
            raise ValueError(
                "custom_coefficient_sets must be provided when coefficient_type is 'custom'."
            )
        coefficient_sets = custom_coefficient_sets
    else:
        raise ValueError(f"Invalid coefficient type: {coefficient_type}")

    if coefficient_type == "cubic5" and steps != len(coefficient_sets):
        raise ValueError(
            f"cubic5 is a fixed {len(coefficient_sets)}-step schedule; got steps={steps}. "
            "Use steps=5, or pass explicit custom coefficients."
        )

    iter_mode = _COEFFICIENT_ITER_MODES.get(coefficient_type, "cycle")
    coeff_iter = get_coefficient_iterator(steps, coefficient_sets, mode=iter_mode)

    ns_step_fn = newton_schulz_step if X.ndim == 2 else batched_newton_schulz_step
    if torch.get_float32_matmul_precision() == "medium":
        # PyTorch has no FP32 I/O BF16 compute kernels for precision "medium", so convert
        # to BF16 and back explicitly.
        X = X.to(torch.bfloat16)

    for a, b, c in coeff_iter:
        X = ns_step_fn(X, a, b, c, tp_group=tp_group)

    X = X.to(torch.float32)
    if transpose:
        X = X.mT
    return X


def newton_schulz_tp(
    x: torch.Tensor,
    steps: int,
    coefficient_type: str,
    tp_group,
    partition_dim: Optional[int] = None,
    tp_mode: Literal["duplicated", "distributed"] = "duplicated",
) -> torch.Tensor:
    """Tensor-parallel Newton-Schulz iteration of x, sharded along partition_dim.

    - "duplicated": all-gather the shards, orthogonalize the whole matrix on every rank
      and keep this rank's shard.
    - "distributed": run Newton-Schulz on the shards, all-reducing the Gram matrix of
      each step. Wastes compute when partition_dim is the smaller dimension.

    Falls back to plain Newton-Schulz when partition_dim is None or tp_group has one rank.
    """
    if partition_dim is not None:
        if tp_mode not in ("duplicated", "distributed"):
            raise ValueError(f"Invalid tp_mode: {tp_mode}")
        if tp_mode == "distributed" and partition_dim not in (0, 1):
            raise ValueError(f"Invalid partition_dim: {partition_dim}")

    tp_size = _group_size(tp_group)
    if partition_dim is None or tp_size == 1:
        return newton_schulz(x, steps, coefficient_type)

    if tp_mode == "duplicated":
        x_shards = [torch.empty_like(x) for _ in range(tp_size)]
        torch.distributed.all_gather(x_shards, x.contiguous(), tp_group)
        global_x = torch.cat(x_shards, dim=partition_dim)
        orthogonalized_x = newton_schulz(global_x, steps, coefficient_type)
        return orthogonalized_x.chunk(tp_size, dim=partition_dim)[_group_rank(tp_group)]
    return newton_schulz(
        x, steps, coefficient_type, transpose=partition_dim == 0, tp_group=tp_group
    )


def get_muon_scale_factor(
    size_out: int, size_in: int, mode: MuonScaleT = "spectral"
) -> float:
    """Scale of the orthogonalized update of a (size_out, size_in) matrix.

    "spectral" (max dim ** 0.5, from K. Jordan and Kimi, https://arxiv.org/abs/2502.16982)
    allows learning rate transfer from AdamW; extra_scale_factor can then match AdamW's
    update RMS. "shape_scaling" is Muon's max(1, out / in) ** 0.5, and "unit_rms_norm"
    is Scion's (out / in) ** 0.5.
    """
    if mode == "shape_scaling":
        return max(1, size_out / size_in) ** 0.5
    elif mode == "spectral":
        return max(size_out, size_in) ** 0.5
    elif mode == "unit_rms_norm":
        return (size_out / size_in) ** 0.5
    raise ValueError(f"Invalid mode for Muon update scale factor: {mode}")


class _PartitionLayout:
    """How the Muon matrices of one param group map onto this rank's flat partition,
    when DeepSpeed's BF16 or ZeRO 1/2 optimizer hands the optimizer flat data-parallel
    partitions instead of the parameters."""

    def __init__(self, partition, is_muon, buckets, dp_group):
        self.partition = partition
        self.is_muon = is_muon  # bool per element of the partition
        # (global start, length, [(param, global offset)]) of runs of Muon matrices,
        # each gathered across data-parallel ranks in one all-reduce
        self.buckets = buckets
        self.dp_group = dp_group
        self.numel = partition.numel()
        self.start = _group_rank(dp_group) * self.numel


class Muon(Optimizer):
    """Muon with AdamW for the parameters Muon doesn't handle, ported from NVIDIA's
    Emerging-Optimizers and Megatron-LM (TensorParallelMuon).

    Matrices marked with ``use_muon`` take the Muon step: decoupled weight decay,
    EMA momentum ``m = momentum * m + (1 - momentum) * g``, optional Nesterov
    ``g + momentum * (m - g)``, Newton-Schulz orthogonalization, a scale given by
    ``scale_mode`` times ``extra_scale_factor``, then ``p -= lr * update``. A matrix with
    ``qkv_split_shapes`` splits each group of ``sum(qkv_split_shapes)`` rows and
    orthogonalizes Q, K and V separately when ``split_qkv`` is set, as in Megatron.

    All other parameters (embeddings, the output layer, norms and biases) take an AdamW
    step with ``betas`` and ``eps``, at the same ``lr`` and group weight decay, as
    Megatron's default scalar optimizer does.

    Tensor-parallel matrices (``partition_dim``) are orthogonalized as whole matrices
    with ``tp_mode`` "duplicated" (all-gather) or "distributed" (Gram all-reduce), or
    shard by shard with "blockwise". Under DeepSpeed's BF16 and ZeRO 1/2 optimizers,
    each matrix is rebuilt across data-parallel ranks before orthogonalizing, and every
    rank orthogonalizes every matrix, as in Megatron without its layer-wise distributed
    optimizer.

    The momentum and Adam's first moment share the state key ``exp_avg``, so the
    optimizer keeps as much state as AdamW and DeepSpeed's checkpoint tools see the usual
    keys.
    """

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = False,
        weight_decay: float = 0.01,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        split_qkv: bool = True,
        fp32_matmul_prec: FP32MatmulPrecT = "medium",
        coefficient_type: NSCoeffT = "quintic",
        num_ns_steps: int = 5,
        scale_mode: MuonScaleT = "spectral",
        extra_scale_factor: float = 1.0,
        tp_mode: TPModeT = "duplicated",
        tensor_parallel_group=None,
        dp_bucket_size: int = 2**26,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if num_ns_steps < 1:
            raise ValueError(f"num_ns_steps must be at least 1, got {num_ns_steps}")
        if coefficient_type not in _COEFFICIENT_SETS:
            raise ValueError(f"Invalid coefficient type: {coefficient_type}")
        if coefficient_type == "cubic5" and num_ns_steps != 5:
            raise ValueError("cubic5 is a fixed 5-step schedule; use num_ns_steps=5")
        get_muon_scale_factor(1, 1, scale_mode)  # validates scale_mode
        if tp_mode not in ("blockwise", "duplicated", "distributed"):
            raise ValueError(f"Invalid tp_mode: {tp_mode}")
        if fp32_matmul_prec not in ("highest", "high", "medium"):
            raise ValueError(f"Invalid fp32_matmul_prec: {fp32_matmul_prec}")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            betas=tuple(betas),
            eps=eps,
        )
        super().__init__(params, defaults)
        self.nesterov = nesterov
        self.split_qkv = split_qkv
        self.fp32_matmul_prec = fp32_matmul_prec
        self.coefficient_type = coefficient_type
        self.num_ns_steps = num_ns_steps
        self.scale_mode = scale_mode
        self.extra_scale_factor = extra_scale_factor
        self.tp_mode = tp_mode
        self.tensor_parallel_group = tensor_parallel_group
        self.dp_bucket_size = dp_bucket_size

        # The model parameters of each group, kept because DeepSpeed replaces them in
        # the (same) param group dicts with flat partitions
        self._group_params = {
            id(group): list(group["params"]) for group in self.param_groups
        }
        self._model_param_ids = {
            id(p) for group in self.param_groups for p in group["params"]
        }
        for group in self.param_groups:
            for p in group["params"]:
                if getattr(p, "use_muon", False) and p.dim() != 2:
                    raise ValueError(
                        f"Muon needs 2D parameters, got shape {tuple(p.shape)}"
                    )
        if not any(
            getattr(p, "use_muon", False)
            for g in self.param_groups
            for p in g["params"]
        ):
            logging.warning(
                "Muon: no parameter has use_muon set, so every parameter takes an "
                "AdamW step"
            )
        self._layouts = {}

    # ----------------------------------------------------------------------------
    # Orthogonalization (Megatron's TensorParallelMuon, without GTP remat)
    # ----------------------------------------------------------------------------

    def scaled_orthogonalize(self, grad, partition_dim):
        """Orthogonalize and scale a momentum matrix, sharded along partition_dim."""
        size = [grad.size(-2), grad.size(-1)]
        if partition_dim is not None:
            size[partition_dim] *= _group_size(self.tensor_parallel_group)
        orth_grad = newton_schulz_tp(
            grad,
            steps=self.num_ns_steps,
            coefficient_type=self.coefficient_type,
            tp_group=self.tensor_parallel_group,
            partition_dim=partition_dim,
            tp_mode="duplicated" if self.tp_mode == "blockwise" else self.tp_mode,
        )
        scale_factor = get_muon_scale_factor(size[0], size[1], mode=self.scale_mode)
        return orth_grad * scale_factor * self.extra_scale_factor

    def orthogonalize(self, p, grad):
        """Orthogonalize the momentum grad of parameter p (this rank's shard)."""
        partition_dim = None
        if self.tp_mode != "blockwise" and getattr(p, "model_parallel", False):
            partition_dim = getattr(p, "partition_dim", None)
            if partition_dim == -1:
                partition_dim = None

        qkv_split_shapes = getattr(p, "qkv_split_shapes", None)
        if not (self.split_qkv and qkv_split_shapes):
            return self.scaled_orthogonalize(grad, partition_dim)
        qkv_rows = sum(qkv_split_shapes)
        if grad.size(0) % qkv_rows != 0:
            raise RuntimeError(
                f"Muon QKV split shape mismatch: grad_shape={tuple(grad.shape)}, "
                f"split_shapes={qkv_split_shapes}"
            )
        num_query_groups = grad.size(0) // qkv_rows
        cols = grad.size(-1)
        qkv_grads = torch.split(
            grad.view(num_query_groups, qkv_rows, cols), list(qkv_split_shapes), dim=1
        )
        qkv_grads = [
            self.scaled_orthogonalize(g.reshape(-1, cols), partition_dim).view(
                num_query_groups, -1, cols
            )
            for g in qkv_grads
        ]
        return torch.cat(qkv_grads, dim=1).view(grad.shape)

    def _muon_update(self, p, grad):
        with fp32_matmul_precision(self.fp32_matmul_prec):
            return self.orthogonalize(p, grad.float())

    # ----------------------------------------------------------------------------
    # DeepSpeed flat partitions
    # ----------------------------------------------------------------------------

    def _layout(self, group, tensor):
        """None when tensor is a model parameter; otherwise the layout of the flat
        partition, mapped back to the group's parameters through DeepSpeed's
        _hp_mapping."""
        if id(tensor) in self._model_param_ids:
            return None
        params = self._group_params[id(group)]
        key = (id(group), tensor)
        if key in self._layouts:
            return self._layouts[key][1]

        dp_group = next(
            (p._dp_group for p in params if getattr(p, "_dp_group", None) is not None),
            None,
        )
        if dp_group is None:
            raise RuntimeError(
                "Muon can't map an optimizer tensor back to model parameters. It "
                "supports fp32 training without ZeRO, and DeepSpeed's BF16 and ZeRO "
                "stage 1/2 optimizers."
            )
        rank_start = _group_rank(dp_group) * tensor.numel()
        is_muon = torch.zeros(tensor.numel(), dtype=torch.bool, device=tensor.device)
        muon_params = [p for p in params if getattr(p, "use_muon", False)]
        offsets = torch.full(
            (max(len(muon_params), 1),), -1, dtype=torch.int64, device=tensor.device
        )
        storage = tensor.untyped_storage().data_ptr()
        for i, p in enumerate(muon_params):
            mapping = getattr(p, "_hp_mapping", None)
            if mapping is None:
                continue
            hp = mapping.hp_fragment
            if hp.untyped_storage().data_ptr() != storage:
                continue
            start = mapping.hp_fragment_address.start
            assert hp.storage_offset() - tensor.storage_offset() == start
            is_muon[start : start + hp.numel()] = True
            offsets[i] = rank_start + start - mapping.lp_fragment_address.start
        # Each matrix's offset in the group's flat buffer, from a rank holding part of it
        if _group_size(dp_group) > 1:
            torch.distributed.all_reduce(
                offsets, op=torch.distributed.ReduceOp.MAX, group=dp_group
            )
        offsets = offsets.tolist()
        assert all(o >= 0 for o in offsets[: len(muon_params)])

        # Runs of nearby matrices, gathered together
        buckets = []
        for offset, p in sorted(zip(offsets, muon_params), key=lambda x: x[0]):
            if buckets:
                start, length, members = buckets[-1]
                gap = offset - (start + length)
                if gap < p.numel() and length + gap + p.numel() <= self.dp_bucket_size:
                    buckets[-1] = (start, offset + p.numel() - start, members)
                    members.append((p, offset))
                    continue
            buckets.append((offset, p.numel(), [(p, offset)]))

        layout = _PartitionLayout(tensor, is_muon, buckets, dp_group)
        self._layouts[key] = (tensor, layout)
        return layout

    def _partition_muon_update(self, layout, muon_input, update):
        """Write the Muon update of this rank's partition into update, gathering each
        matrix across data-parallel ranks."""
        part_start, part_end = layout.start, layout.start + layout.numel
        for bucket_start, bucket_length, members in layout.buckets:
            bucket_end = bucket_start + bucket_length
            buffer = torch.zeros(
                bucket_length, dtype=torch.float32, device=muon_input.device
            )
            lo, hi = max(bucket_start, part_start), min(bucket_end, part_end)
            if lo < hi:
                buffer[lo - bucket_start : hi - bucket_start] = muon_input[
                    lo - part_start : hi - part_start
                ]
            if _group_size(layout.dp_group) > 1:
                torch.distributed.all_reduce(buffer, group=layout.dp_group)
            for p, offset in members:
                matrix = buffer[
                    offset - bucket_start : offset - bucket_start + p.numel()
                ]
                orth = self._muon_update(p, matrix.view(p.shape)).reshape(-1)
                lo, hi = max(offset, part_start), min(offset + p.numel(), part_end)
                if lo < hi:
                    update[lo - part_start : hi - part_start] = orth[
                        lo - offset : hi - offset
                    ]

    # ----------------------------------------------------------------------------
    # Step
    # ----------------------------------------------------------------------------

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr, weight_decay = group["lr"], group["weight_decay"]
            momentum, (beta1, beta2), eps = (
                group["momentum"],
                group["betas"],
                group["eps"],
            )
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                layout = self._layout(group, p)
                uses_muon = layout is not None or getattr(p, "use_muon", False)
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    if not (layout is None and uses_muon):
                        state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1

                # Decoupled weight decay, the same for Muon and AdamW
                if weight_decay != 0.0:
                    p.mul_(1 - lr * weight_decay)

                exp_avg = state["exp_avg"]
                if layout is None and uses_muon:
                    exp_avg.lerp_(grad, 1 - momentum)
                    muon_input = (
                        grad.lerp(exp_avg, momentum) if self.nesterov else exp_avg
                    )
                    p.add_(self._muon_update(p, muon_input).to(p.dtype), alpha=-lr)
                    continue

                if layout is None:
                    exp_avg.lerp_(grad, 1 - beta1)
                else:
                    weight = torch.where(layout.is_muon, 1 - momentum, 1 - beta1)
                    exp_avg.lerp_(grad, weight.to(exp_avg.dtype))
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                bias_correction1 = 1 - beta1 ** state["step"]
                bias_correction2 = 1 - beta2 ** state["step"]
                update = (exp_avg / bias_correction1).div_(
                    (exp_avg_sq / bias_correction2).sqrt_().add_(eps)
                )
                if layout is not None:
                    muon_input = (
                        grad.lerp(exp_avg, momentum) if self.nesterov else exp_avg
                    )
                    self._partition_muon_update(layout, muon_input, update)
                p.add_(update, alpha=-lr)

        return loss
