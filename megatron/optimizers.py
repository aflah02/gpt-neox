# Copyright (c) 2025, EleutherAI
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


import logging

import torch
from torch.optim import Optimizer


class SM3(Optimizer):
    """Implements SM3 algorithm.
    It has been proposed in `Memory-Efficient Adaptive Optimization`_.
    Arguments:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        lr (float, optional): coefficient that scale delta before it is applied
            to the parameters (default: 0.1)
        momentum (float, optional): coefficient used to scale prior updates
            before adding. This drastically increases memory usage if
            `momentum > 0.0`. This is ignored if the parameter's gradient
            is sparse. (default: 0.0)
        beta (float, optional): coefficient used for exponential moving
            averages (default: 0.0)
        eps (float, optional): Term added to square-root in denominator to
            improve numerical stability (default: 1e-30)
    .. _Memory-Efficient Adaptive Optimization:
        https://arxiv.org/abs/1901.11150
    """

    def __init__(self, params, lr=0.1, momentum=0.0, beta=0.0, eps=1e-30):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {0}".format(lr))
        if not 0.0 <= momentum < 1.0:
            raise ValueError("Invalid momentum: {0}".format(momentum))
        if not 0.0 <= beta < 1.0:
            raise ValueError("Invalid beta: {0}".format(beta))
        if not 0.0 <= eps:
            raise ValueError("Invalid eps: {0}".format(eps))

        defaults = {"lr": lr, "momentum": momentum, "beta": beta, "eps": eps}
        super(SM3, self).__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step.
        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            momentum = group["momentum"]
            beta = group["beta"]
            eps = group["eps"]
            for p in group["params"]:
                if p is None:
                    continue
                grad = p.grad

                state = self.state[p]
                shape = grad.shape
                rank = len(shape)

                # State initialization
                if len(state) == 0:
                    state["step"] = 0
                    state["momentum_buffer"] = 0.0
                    _add_initial_accumulators(state, grad)

                if grad.is_sparse:
                    # the update is non-linear so indices must be unique
                    grad.coalesce()
                    grad_indices = grad._indices()
                    grad_values = grad._values()

                    # Transform update_values into sparse tensor
                    def make_sparse(values):
                        constructor = grad.new
                        if grad_indices.dim() == 0 or values.dim() == 0:
                            return constructor().resize_as_(grad)
                        return constructor(grad_indices, values, grad.size())

                    acc = state[_key(0)]
                    update_values = _compute_sparse_update(
                        beta, acc, grad_values, grad_indices
                    )

                    self._update_sparse_accumulator(
                        beta, acc, make_sparse(update_values)
                    )

                    # Add small amount for numerical stability
                    update_values.add_(eps).rsqrt_().mul_(grad_values)

                    update = make_sparse(update_values)
                else:
                    # Get previous accumulators mu_{t-1}
                    if rank > 1:
                        acc_list = [state[_key(i)] for i in range(rank)]
                    else:
                        acc_list = [state[_key(0)]]

                    # Get update from accumulators and gradients
                    update = _compute_update(beta, acc_list, grad)

                    # Update accumulators.
                    self._update_accumulator(beta, acc_list, update)

                    # Add small amount for numerical stability
                    update.add_(eps).rsqrt_().mul_(grad)

                    if momentum > 0.0:
                        m = state["momentum_buffer"]
                        update.mul_(1.0 - momentum).add_(m, alpha=momentum)
                        state["momentum_buffer"] = update.detach()

                p.sub_(update, alpha=group["lr"])
                state["step"] += 1
        return loss

    @staticmethod
    def _update_accumulator(beta, acc_list, update):
        for i, acc in enumerate(acc_list):
            nu_max = _max_reduce_except_dim(update, i)
            if beta > 0.0:
                torch.max(acc, nu_max, out=acc)
            else:
                # No need to compare - nu_max is bigger because of grad ** 2
                acc.copy_(nu_max)

    @staticmethod
    def _update_sparse_accumulator(beta, acc, update):
        nu_max = _max_reduce_except_dim(update.to_dense(), 0).squeeze()
        if beta > 0.0:
            torch.max(acc, nu_max, out=acc)
        else:
            # No need to compare - nu_max is bigger because of grad ** 2
            acc.copy_(nu_max)


def _compute_sparse_update(beta, acc, grad_values, grad_indices):
    # In the sparse case, a single accumulator is used.
    update_values = torch.gather(acc, 0, grad_indices[0])
    if beta > 0.0:
        update_values.mul_(beta)
    update_values.addcmul_(grad_values, grad_values, value=1.0 - beta)
    return update_values


def _compute_update(beta, acc_list, grad):
    rank = len(acc_list)
    update = acc_list[0].clone()
    for i in range(1, rank):
        # We rely on broadcasting to get the proper end shape.
        update = torch.min(update, acc_list[i])
    if beta > 0.0:
        update.mul_(beta)
    update.addcmul_(grad, grad, value=1.0 - beta)

    return update


def _key(i):
    # Returns key used for accessing accumulators
    return "accumulator_" + str(i)


def _add_initial_accumulators(state, grad):
    # Creates initial accumulators. For a dense tensor of shape (n1, n2, n3),
    # then our initial accumulators are of shape (n1, 1, 1), (1, n2, 1) and
    # (1, 1, n3). For a sparse tensor of shape (n, *), we use a single
    # accumulator of shape (n,).
    shape = grad.shape
    rank = len(shape)
    defaults = {"device": grad.device, "dtype": grad.dtype}
    acc = {}

    if grad.is_sparse:
        acc[_key(0)] = torch.zeros(shape[0], **defaults)
    elif rank == 0:
        # The scalar case is handled separately
        acc[_key(0)] = torch.zeros(shape, **defaults)
    else:
        for i in range(rank):
            acc_shape = [1] * i + [shape[i]] + [1] * (rank - 1 - i)
            acc[_key(i)] = torch.zeros(acc_shape, **defaults)

    state.update(acc)


def _max_reduce_except_dim(tensor, dim):
    # Computes max along all dimensions except the given dim.
    # If tensor is a scalar, it returns tensor.
    rank = len(tensor.shape)
    result = tensor
    if rank > 0:
        assert dim < rank
        for d in range(rank):
            if d != dim:
                result = result.max(dim=d, keepdim=True).values
    return result


# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# modifications  - 4/4/2021  @lessw2020  (decay issue spotted by @nestordemeure )
# weight decay has been implemented AdamW style instead of the original madgrad Adam style.
# in initial image classification testing, this outperformed 0 weight decay or original style weight decay.

# closure is checked if callable or not since some code passes loss directly, rather than in closure param

import math
from typing import Collection, TYPE_CHECKING, Any, Callable, Optional, Tuple

import torch
import torch.optim
import collections

if TYPE_CHECKING:
    from torch.optim.optimizer import _params_t
else:
    _params_t = Any


class madgrad_wd(torch.optim.Optimizer):
    """
    MADGRAD_: A Momentumized, Adaptive, Dual Averaged Gradient Method for Stochastic
    Optimization.

    .. _MADGRAD: https://arxiv.org/abs/2101.11075

    MADGRAD is a general purpose optimizer that can be used in place of SGD or
    Adam may converge faster and generalize better. Currently GPU-only.
    Typically, the same learning rate schedule that is used for SGD or Adam may
    be used. The overall learning rate is not comparable to either method and
    should be determined by a hyper-parameter sweep.

    MADGRAD requires less weight decay than other methods, often as little as
    zero. Momentum values used for SGD or Adam's beta1 should work here also.

    On sparse problems both weight_decay and momentum should be set to 0.

    Arguments:
        params (iterable):
            Iterable of parameters to optimize or dicts defining parameter groups.
        lr (float):
            Learning rate (default: 1e-2).
        momentum (float):
            Momentum value in  the range [0,1) (default: 0.9).
        weight_decay (float):
            Weight decay, i.e. a L2 penalty (default: 0).
        eps (float):
            Term added to the denominator outside of the root operation to improve numerical stability. (default: 1e-6).
    """

    def __init__(
        self,
        params: _params_t,
        lr: float = 1e-2,
        momentum: float = 0.9,
        weight_decay: float = 0,
        eps: float = 1e-6,
    ):
        if momentum < 0 or momentum >= 1:
            raise ValueError(f"Momentum {momentum} must be in the range [0,1]")
        if lr <= 0:
            raise ValueError(f"Learning rate {lr} must be positive")
        if weight_decay < 0:
            raise ValueError(f"Weight decay {weight_decay} must be non-negative")
        if eps < 0:
            raise ValueError(f"Eps must be non-negative")

        defaults = dict(lr=lr, eps=eps, momentum=momentum, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @property
    def supports_memory_efficient_fp16(self) -> bool:
        return False

    @property
    def supports_flat_params(self) -> bool:
        return True

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        """Performs a single optimization step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None and isinstance(closure, collections.Callable):
            loss = closure()

        # step counter must be stored in state to ensure correct behavior under
        # optimizer sharding
        if "k" not in self.state:
            self.state["k"] = torch.tensor([0], dtype=torch.long)
        k = self.state["k"].item()

        for group in self.param_groups:
            eps = group["eps"]
            lr = group["lr"] + eps
            decay = group["weight_decay"]
            momentum = group["momentum"]

            ck = 1 - momentum
            lamb = lr * math.pow(k + 1, 0.5)

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                state = self.state[p]

                if "grad_sum_sq" not in state:
                    state["grad_sum_sq"] = torch.zeros_like(p.data).detach()
                    state["s"] = torch.zeros_like(p.data).detach()
                    if momentum != 0:
                        state["x0"] = torch.clone(p.data).detach()

                if momentum != 0.0 and grad.is_sparse:
                    raise RuntimeError(
                        "momentum != 0 is not compatible with sparse gradients"
                    )

                grad_sum_sq = state["grad_sum_sq"]
                s = state["s"]

                # Apply weight decay - L2 / AdamW style
                if decay:
                    p.data.mul_(1 - lr * decay)

                """ original impl:
                if decay != 0:
                    if grad.is_sparse:
                        raise RuntimeError("weight_decay option is not compatible with sparse gradients")

                    grad.add_(p.data, alpha=decay)
                """

                if grad.is_sparse:
                    grad = grad.coalesce()
                    grad_val = grad._values()

                    p_masked = p.sparse_mask(grad)
                    grad_sum_sq_masked = grad_sum_sq.sparse_mask(grad)
                    s_masked = s.sparse_mask(grad)

                    # Compute x_0 from other known quantities
                    rms_masked_vals = grad_sum_sq_masked._values().pow(1 / 3).add_(eps)
                    x0_masked_vals = p_masked._values().addcdiv(
                        s_masked._values(), rms_masked_vals, value=1
                    )

                    # Dense + sparse op
                    grad_sq = grad * grad
                    grad_sum_sq.add_(grad_sq, alpha=lamb)
                    grad_sum_sq_masked.add_(grad_sq, alpha=lamb)

                    rms_masked_vals = grad_sum_sq_masked._values().pow_(1 / 3).add_(eps)

                    s.add_(grad, alpha=lamb)
                    s_masked._values().add_(grad_val, alpha=lamb)

                    # update masked copy of p
                    p_kp1_masked_vals = x0_masked_vals.addcdiv(
                        s_masked._values(), rms_masked_vals, value=-1
                    )
                    # Copy updated masked p to dense p using an add operation
                    p_masked._values().add_(p_kp1_masked_vals, alpha=-1)
                    p.data.add_(p_masked, alpha=-1)
                else:
                    if momentum == 0:
                        # Compute x_0 from other known quantities
                        rms = grad_sum_sq.pow(1 / 3).add_(eps)
                        x0 = p.data.addcdiv(s, rms, value=1)
                    else:
                        x0 = state["x0"]

                    # Accumulate second moments
                    grad_sum_sq.addcmul_(grad, grad, value=lamb)
                    rms = grad_sum_sq.pow(1 / 3).add_(eps)

                    # Update s
                    s.data.add_(grad, alpha=lamb)

                    # Step
                    if momentum == 0:
                        p.data.copy_(x0.addcdiv(s, rms, value=-1))
                    else:
                        z = x0.addcdiv(s, rms, value=-1)

                        # p is a moving average of z
                        p.data.mul_(1 - ck).add_(z, alpha=ck)

        self.state["k"] += 1
        return loss


class Lion(Optimizer):
    """
    Implements the Lion Algorithm

    .. / _Lion: https://arxiv.org/abs/2302.06675

    Compared to AdamW and various adaptive optimizers that need to save both first and second moments,
    Lion only needs the momentum, halving the additional memory footprint. This is beneficial when training large models
    and / or with a large batch size.

    Arguments:
        params (iterable):
            Iterable of parameters to optimize or dicts defining parameter groups.
        lr (float):
            Learning rate (default: 1e-2).
        beta (float):
            coefficients used for computing running averages of gradient and its square (default: (0.9, 0.99))
        weight_decay (float):
            Weight decay, i.e. a L2 penalty (default: 0).

    """

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
    ):
        if lr <= 0:
            raise ValueError(f"Learning rate {lr} must be positive")
        if weight_decay < 0:
            raise ValueError(f"Weight decay {weight_decay} must be non-negative")
        if not (0 <= betas[0] <= 1 and 0 <= betas[1] <= 1):
            raise ValueError(f"Betas {betas} must be in range [0, 1)")

        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def update(self, p, grad, exp_avg, lr, wd, beta1, beta2):
        """https://arxiv.org/pdf/2302.06675.pdf#appendix.A"""

        # update model parameters
        p.mul_(1 - lr * wd)
        sign = exp_avg.clone().mul_(beta1).add(grad, alpha=1 - beta1).sign_()
        p.add_(sign, alpha=-lr)

        # update EMA
        exp_avg.mul_(beta2).add_(grad, alpha=1 - beta2)

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]

                # init state - exponential moving average of gradient values
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p.data).detach()

                self.update(
                    p,
                    p.grad,
                    state["exp_avg"],
                    group["lr"],
                    group["weight_decay"],
                    group["betas"][0],
                    group["betas"][1],
                )

        return loss


# Levanter's floor on the update norm in its norm-preserving update
_ADAMH_NORM_FLOOR = 1e-10
# Elements summed per chunk when reducing over blocks (see _AdamHLayout.segment_sums)
_ADAMH_CHUNK = 256


def _all_reduce(tensor, group):
    if (
        group is not None
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size(group=group) > 1
    ):
        torch.distributed.all_reduce(tensor, group=group)


class _AdamHLayout:
    """Where AdamH blocks sit inside one tensor that the optimizer steps.

    The tensor is either a model parameter or a flat fp32 partition that DeepSpeed's
    BF16 or ZeRO 1/2 optimizer hands over in place of the parameters. It is split into
    contiguous segments, each lying in one block (AdamH) or in Adam elements (block -1),
    with a weight that is 0 where the segment must not count towards a sum across
    ranks because another rank holds the same values.
    """

    def __init__(self, tensor, segments, num_blocks, partitioned, dp_group):
        self.numel = tensor.numel()
        self.partitioned = partitioned
        self.dp_group = dp_group
        device = tensor.device
        starts = [s[0] for s in segments]
        self.lengths = torch.tensor([s[1] for s in segments], device=device)
        blocks = torch.tensor([s[2] for s in segments], device=device)
        self.is_adamh = blocks >= 0
        # Adam segments point at a spare slot past the last block
        self.block_index = torch.where(self.is_adamh, blocks, num_blocks)
        self.weight = torch.tensor(
            [s[3] for s in segments], dtype=torch.float64, device=device
        )

        # Sums over segments come from chunk prefix sums plus the part of the chunk
        # before each boundary, gathered here once (see segment_sums)
        boundaries = torch.tensor(starts + [self.numel], device=device)
        self.boundary_chunk = torch.div(boundaries, _ADAMH_CHUNK, rounding_mode="floor")
        chunk_start = self.boundary_chunk * _ADAMH_CHUNK
        offsets = torch.arange(_ADAMH_CHUNK, device=device)
        self.gather_mask = offsets[None, :] < (boundaries - chunk_start)[:, None]
        self.gather_index = torch.where(
            self.gather_mask, chunk_start[:, None] + offsets[None, :], 0
        )

    def segment_sums(self, x):
        """Sums of the flat tensor x over each segment, in fp64.

        torch.segment_reduce sums each segment in one thread, which is slow and loses
        precision on segments with hundreds of millions of elements. Instead, sum
        fixed-size chunks, take fp64 prefix sums over them, and add the partial chunk
        before each segment boundary.
        """
        full = self.numel // _ADAMH_CHUNK
        chunk_sums = (
            x[: full * _ADAMH_CHUNK]
            .view(full, _ADAMH_CHUNK)
            .sum(dim=1, dtype=torch.float64)
        )
        prefix = torch.zeros(full + 1, dtype=torch.float64, device=x.device)
        torch.cumsum(chunk_sums, dim=0, out=prefix[1:])
        partial = (x[self.gather_index] * self.gather_mask).sum(
            dim=1, dtype=torch.float64
        )
        sums_before = prefix[self.boundary_chunk] + partial
        return sums_before[1:] - sums_before[:-1]

    def expand(self, values):
        """Repeat a per-segment value over the elements of each segment."""
        return torch.repeat_interleave(values, self.lengths, output_size=self.numel)


class AdamH(Optimizer):
    """Adam with Hyperball (AdamH), from Levanter and Marin's Delphi scaling suite.

    Matrix weights stay on the sphere of their initial Frobenius norm. With u the
    Adam direction m_hat / (sqrt(v_hat) + eps) of a matrix p, each step is

        p' = p - lr * u * ||p|| / ||u||
        p  = p' * ||p|| / ||p'||

    Parameters without an ``adamh_row_blocks`` attribute (embeddings, norms, biases)
    take a plain Adam step with ``adam_lr``. Neither kind has weight decay.

    ``adamh_row_blocks`` is a sequence of ``(row_start, row_end, block)`` covering
    the rows of a matrix: rows with the same block form one matrix for the norms, so
    a fused projection such as QKV is treated as separate Q, K and V matrices as in
    Levanter. A block split across tensor-parallel ranks (``model_parallel``
    parameters) or across DeepSpeed's data-parallel partitions has its norms reduced
    across them. ``adam_lr`` follows the scheduler's ``lr`` at a fixed ratio.

    ``max_grad_norm`` clips the gradients of the AdamH matrices and of the Adam
    parameters separately, each by its own global norm, as Levanter does. Leave
    DeepSpeed's ``gradient_clipping`` at 0 when using it.

    Arguments:
        params: parameters or parameter groups; DeepSpeed may later swap them for
            flat partitions, which are mapped back to these parameters.
        lr: AdamH learning rate.
        adam_lr: learning rate of the Adam parameters (default: lr).
        betas: Adam coefficients (default: (0.9, 0.95)).
        eps: term added to the denominator (default: 1e-8).
        max_grad_norm: separate global-norm clipping, 0 to disable (default: 0).
        tensor_parallel_group: process group of tensor-parallel ranks.
        pipe_parallel_group: process group of pipeline stages, for clipping.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        adam_lr: Optional[float] = None,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        max_grad_norm: float = 0.0,
        tensor_parallel_group=None,
        pipe_parallel_group=None,
    ):
        if lr <= 0:
            raise ValueError(f"Learning rate {lr} must be positive")
        adam_lr = lr if adam_lr is None else adam_lr
        if adam_lr < 0:
            raise ValueError(f"Adam learning rate {adam_lr} must be non-negative")
        if not (0 <= betas[0] < 1 and 0 <= betas[1] < 1):
            raise ValueError(f"Betas {betas} must be in range [0, 1)")
        if eps < 0:
            raise ValueError(f"Epsilon {eps} must be non-negative")
        if max_grad_norm < 0:
            raise ValueError(f"max_grad_norm {max_grad_norm} must be non-negative")

        defaults = dict(lr=lr, adam_lr_ratio=adam_lr / lr, betas=tuple(betas), eps=eps)
        super().__init__(params, defaults)
        self.max_grad_norm = max_grad_norm
        if max_grad_norm > 0 and len(self.param_groups) > 1:
            # ZeRO steps one param group at a time, so a global norm over groups
            # can't be taken inside step()
            raise ValueError(
                "AdamH's max_grad_norm needs all parameters in one param group"
            )
        self.tensor_parallel_group = tensor_parallel_group
        self.pipe_parallel_group = pipe_parallel_group
        # Global norms of the AdamH and Adam gradients at the last step, before
        # clipping (only set when max_grad_norm > 0)
        self.grad_norms = None

        # The model parameters, kept because DeepSpeed replaces them in param_groups
        self._model_params = [p for g in self.param_groups for p in g["params"]]
        self._block_base = {}
        num_blocks = 0
        for p in self._model_params:
            row_blocks = getattr(p, "adamh_row_blocks", None)
            if not row_blocks:
                continue
            self._check_row_blocks(p, row_blocks)
            self._block_base[id(p)] = num_blocks
            num_blocks += 1 + max(b for _, _, b in row_blocks)
        if num_blocks == 0:
            logging.warning(
                "AdamH: no parameter has adamh_row_blocks, so every parameter "
                "takes a plain Adam step"
            )
        self.num_blocks = num_blocks
        self._layouts = {}
        self._checked_zero_norms = False

    @staticmethod
    def _check_row_blocks(p, row_blocks):
        if p.dim() < 2:
            raise ValueError(f"AdamH blocks need a matrix, got shape {tuple(p.shape)}")
        row = 0
        for start, end, block in row_blocks:
            if start != row or end <= start or block < 0:
                raise ValueError(
                    f"adamh_row_blocks {row_blocks} must cover the rows in order"
                )
            row = end
        if row != p.shape[0]:
            raise ValueError(
                f"adamh_row_blocks {row_blocks} must cover all {p.shape[0]} rows"
            )

    def _tensor_parallel_rank(self):
        group = self.tensor_parallel_group
        if group is None or not torch.distributed.is_initialized():
            return 0
        return torch.distributed.get_rank(group=group)

    def _fragments(self, tensor):
        """(offset in tensor, numel, model param, offset in param) for each part of a
        model parameter stored in tensor, with whether tensor is a DeepSpeed partition
        and its data-parallel group."""
        for p in self._model_params:
            if p is tensor:
                return [(0, p.numel(), p, 0)], False, None

        fragments, dp_group = [], None
        for p in self._model_params:
            dp_group = getattr(p, "_dp_group", dp_group)
            mapping = getattr(p, "_hp_mapping", None)
            if mapping is None:
                continue
            hp = mapping.hp_fragment
            if hp.untyped_storage().data_ptr() != tensor.untyped_storage().data_ptr():
                continue
            offset = hp.storage_offset() - tensor.storage_offset()
            assert offset == mapping.hp_fragment_address.start
            fragments.append((offset, hp.numel(), p, mapping.lp_fragment_address.start))
        if dp_group is None:
            raise RuntimeError(
                "AdamH can't map an optimizer tensor back to model parameters. It "
                "supports fp32 training without ZeRO, and DeepSpeed's BF16 and "
                "ZeRO stage 1/2 optimizers."
            )
        return sorted(fragments, key=lambda f: f[0]), True, dp_group

    def _layout(self, tensor):
        layout = self._layouts.get(tensor)
        if layout is not None:
            return layout

        fragments, partitioned, dp_group = self._fragments(tensor)
        tp_rank = self._tensor_parallel_rank()
        segments = []

        def add(start, length, block, weight):
            if length <= 0:
                return
            if segments and segments[-1][2:] == (block, weight):
                last = segments[-1]
                if last[0] + last[1] == start:
                    segments[-1] = (last[0], last[1] + length, block, weight)
                    return
            segments.append((start, length, block, weight))

        position = 0
        for offset, numel, p, p_offset in fragments:
            add(position, offset - position, -1, 0.0)  # alignment padding
            # Count values another rank also holds only once: tensor-parallel copies
            # on rank 0, and tied weights on the stage DeepSpeed's pipeline owns
            replicated = getattr(p, "ds_pipe_replicated", False) or (
                tp_rank > 0 and not getattr(p, "model_parallel", False)
            )
            weight = 0.0 if replicated else 1.0
            row_blocks = getattr(p, "adamh_row_blocks", None)
            if not row_blocks:
                add(offset, numel, -1, weight)
            else:
                base = self._block_base[id(p)]
                row_numel = p.numel() // p.shape[0]
                for row_start, row_end, block in row_blocks:
                    start = max(row_start * row_numel, p_offset)
                    end = min(row_end * row_numel, p_offset + numel)
                    add(offset + start - p_offset, end - start, base + block, weight)
            position = offset + numel
        add(position, tensor.numel() - position, -1, 0.0)

        layout = _AdamHLayout(tensor, segments, self.num_blocks, partitioned, dp_group)
        self._layouts[tensor] = layout
        return layout

    def _reduce(self, tensor, dp_group, pipe=False):
        """Sum over tensor-parallel ranks, over DeepSpeed's data-parallel partitions
        (dp_group, None when every rank holds whole parameters), and optionally over
        pipeline stages."""
        _all_reduce(tensor, self.tensor_parallel_group)
        if pipe:
            _all_reduce(tensor, self.pipe_parallel_group)
        _all_reduce(tensor, dp_group)

    @staticmethod
    def _direction(state, beta1, beta2, eps):
        step = state["step"]
        m_hat = state["exp_avg"].view(-1) / (1 - beta1**step)
        v_hat = state["exp_avg_sq"].view(-1) / (1 - beta2**step)
        return m_hat.div_(v_hat.sqrt_().add_(eps))

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        items = []
        for group in self.param_groups:
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    grad = torch.zeros_like(p)
                items.append((group, p, grad.view(-1), self._layout(p)))
        if not items:
            return loss
        dp_groups = {layout.dp_group for _, _, _, layout in items}
        assert len(dp_groups) == 1, "AdamH tensors span data-parallel groups"
        dp_group = dp_groups.pop()
        device = items[0][1].device

        # Separate global norms of the AdamH and Adam gradients
        clip = None
        if self.max_grad_norm > 0:
            sq = torch.zeros(2, dtype=torch.float64, device=device)
            for _, _, grad, layout in items:
                sums = layout.segment_sums(grad * grad) * layout.weight
                # Masking with where, as boolean indexing would sync with the host
                sq[0] += torch.where(layout.is_adamh, sums, 0).sum()
                sq[1] += torch.where(layout.is_adamh, 0, sums).sum()
            self._reduce(sq, dp_group, pipe=True)
            self.grad_norms = sq.sqrt()
            clip = torch.where(
                self.grad_norms < self.max_grad_norm,
                1.0,
                self.max_grad_norm / self.grad_norms,
            )

        # Adam moments, and per-block ||p||^2, ||u||^2 and <p, u>
        stats = torch.zeros(3, self.num_blocks + 1, dtype=torch.float64, device=device)
        for group, p, grad, layout in items:
            beta1, beta2 = group["betas"]
            state = self.state[p]
            if len(state) == 0:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            if clip is not None:
                scale = torch.where(layout.is_adamh, clip[0], clip[1])
                grad = grad * layout.expand(scale.to(grad.dtype))
            state["exp_avg"].view(-1).mul_(beta1).add_(grad, alpha=1 - beta1)
            state["exp_avg_sq"].view(-1).mul_(beta2).addcmul_(
                grad, grad, value=1 - beta2
            )
            if self.num_blocks == 0:
                continue
            u = self._direction(state, beta1, beta2, group["eps"])
            flat = p.view(-1)
            sums = torch.stack(
                [
                    layout.segment_sums(flat * flat),
                    layout.segment_sums(u * u),
                    layout.segment_sums(flat * u),
                ]
            )
            stats.index_add_(1, layout.block_index, sums * layout.weight)
        self._reduce(stats, dp_group)
        p_sq, u_sq, p_dot_u = stats
        p_norm = p_sq.sqrt()

        if not self._checked_zero_norms and self.num_blocks > 0:
            self._checked_zero_norms = True
            # Blocks this step moves (ZeRO steps one param group at a time)
            stepped = u_sq[:-1] > 0
            if bool((stepped & (p_sq[:-1] == 0)).any()):
                logging.warning(
                    "AdamH: some matrices have zero norm, so they stay at zero"
                )

        # p <- s * (p - c * u) in AdamH blocks, p <- p - adam_lr * u elsewhere
        for group, p, _, layout in items:
            beta1, beta2 = group["betas"]
            u = self._direction(self.state[p], beta1, beta2, group["eps"])
            c = group["lr"] * p_norm / u_sq.sqrt().clamp_min(_ADAMH_NORM_FLOOR)
            new_sq = (p_sq - 2 * c * p_dot_u + c * c * u_sq).clamp_min(0)
            s = p_norm / new_sq.sqrt().clamp_min(_ADAMH_NORM_FLOOR)
            adam_lr = group["lr"] * group["adam_lr_ratio"]
            s_seg, c_seg = s[layout.block_index], c[layout.block_index]
            scale = torch.where(layout.is_adamh, s_seg, 1.0).to(p.dtype)
            step_size = torch.where(layout.is_adamh, c_seg * s_seg, adam_lr)
            flat = p.view(-1)
            flat.mul_(layout.expand(scale))
            flat.addcmul_(u, layout.expand(step_size.to(p.dtype)), value=-1)

        return loss
