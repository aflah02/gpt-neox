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

"""Skip optimizer steps whose loss or gradient norm spikes far above recent history.

This ports the rule of OLMo-core's `SkipStepOptimizer`, used in OLMo 3 pretraining:

1. Keep rolling windows of the last `window` values of each checked metric. A step's
   values are added before its check, and stay in the window even if it is skipped.
2. Check nothing until a metric has `max(2, window // 2)` values on record, counting
   the current step's.
3. Skip the step if any checked value exceeds the mean of the earlier values in its
   window by more than `sigma` of their standard deviations. Only high values skip.

`SpikeDetector` holds the rule. `SpikeSkipper` hooks it into a DeepSpeed engine: it
holds back the base optimizer's step (so no parameter or optimizer-state update) while
the engine still advances its step counters and the learning-rate schedule.
"""

import math
from collections import deque, namedtuple

import torch

from megatron import print_rank_0

SKIP_STEP_METRICS = ("loss", "grad_norm")
DEFAULT_SKIP_STEP_METRICS = SKIP_STEP_METRICS

# Warn when a run of consecutive skipped steps reaches this length, and each time the
# run doubles after that. Spikes usually last a step or two.
CONSECUTIVE_SKIP_WARNING = 4

STATE_DICT_VERSION = 1


def min_history(window):
    """Values a metric needs on record, the current one included, to be checked."""
    return max(2, window // 2)


class Spike(namedtuple("Spike", ["metric", "value", "mean", "std"])):
    """A checked value that triggered a skip, with the mean and standard deviation of
    the earlier values in its window (both None if the value was non-finite)."""

    def describe(self, sigma):
        if self.mean is None:
            return f"{self.metric} is {self.value}"
        return (
            f"{self.metric} {self.value:.6g} > {self.mean + sigma * self.std:.6g} "
            f"(mean {self.mean:.6g} + {sigma:g} x std {self.std:.6g})"
        )


def _std_mean(values):
    """Sample standard deviation (Bessel-corrected, as `torch.std`) and mean."""
    n = len(values)
    mean = math.fsum(values) / n
    if n < 2:
        return math.nan, mean
    variance = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
    return math.sqrt(variance), mean


class SpikeDetector:
    """OLMo-core's skip-step rule over rolling windows of plain floats.

    One difference from OLMo-core: a non-finite value is never added to a window.
    It still counts as a spike once its metric is being checked, but a NaN or inf
    in the window would make the mean and standard deviation non-finite and skip
    every step until it left the window.
    """

    def __init__(self, window, sigma, metrics=DEFAULT_SKIP_STEP_METRICS):
        if window < 1:
            raise ValueError(f"window must be at least 1, got {window}")
        unknown = [m for m in metrics if m not in SKIP_STEP_METRICS]
        if unknown or not metrics:
            raise ValueError(
                f"metrics must be a non-empty subset of {SKIP_STEP_METRICS}, got {metrics}"
            )
        self.window = window
        self.sigma = float(sigma)
        self.metrics = tuple(metrics)
        # The current value plus up to `window` earlier ones.
        self.history = {m: deque(maxlen=window + 1) for m in self.metrics}

    def update(self, values):
        """Record one step's values and return a list of the `Spike`s among them.

        `values` maps each checked metric to this step's value. An empty list means
        the step goes ahead.
        """
        spikes = []
        for metric in self.metrics:
            value = float(values[metric])
            history = self.history[metric]
            checked = len(history) + 1 >= min_history(self.window)
            if not math.isfinite(value):
                if checked:
                    spikes.append(Spike(metric, value, None, None))
                continue
            history.append(value)
            if not checked:
                continue
            std, mean = _std_mean(list(history)[:-1])
            # The negation of OLMo-core's test to go ahead, `value - mean <= sigma * std`.
            # The standard deviation of a single earlier value is NaN and skips nothing.
            if value - mean > self.sigma * std:
                spikes.append(Spike(metric, value, mean, std))
        return spikes

    def state_dict(self):
        return {m: list(h) for m, h in self.history.items()}

    def load_state_dict(self, state_dict):
        for metric in self.metrics:
            self.history[metric] = deque(
                state_dict.get(metric, []), maxlen=self.window + 1
            )


class SpikeSkipper:
    """Skips a DeepSpeed engine's optimizer steps on loss or gradient-norm spikes.

    DeepSpeed's precision and ZeRO wrappers compute the global gradient norm inside
    their `step()`, before calling the base optimizer's `step()`. So the decision is
    made in a wrapper around the base optimizer's `step()`, which returns without
    updating anything on a skipped step. Everything around it still runs: the engine
    zeroes the gradients, copies the unchanged master weights back to the model,
    and advances its step counters and the learning-rate schedule. Adam's moments
    and its bias-correction step count are untouched, since they live in the base
    optimizer.

    The engine's `_take_model_step()`, which every rank calls once per optimizer
    step, is wrapped too: it sets up each step's check and, afterwards, makes sure
    that every rank reached the same decision.

    The loss must be the same on every rank. Without pipeline parallelism, call
    `set_loss()` with the data-parallel-averaged loss before the engine's `step()`
    at the gradient accumulation boundary. With it, the loss is aggregated from
    the last stage when the optimizer step starts.
    """

    def __init__(self, engine, window, sigma, metrics=None):
        self.engine = engine
        self.detector = SpikeDetector(
            window, sigma, DEFAULT_SKIP_STEP_METRICS if metrics is None else metrics
        )
        self.uses_loss = "loss" in self.detector.metrics
        self.uses_grad_norm = "grad_norm" in self.detector.metrics

        # Counters over the whole run, saved in checkpoints.
        self.total_skipped = 0
        self.consecutive_skipped = 0

        # The latest optimizer step's outcome.
        self.last_skipped = False
        self.last_spikes = []

        # State of the optimizer step being taken.
        self._loss = None
        self._grad_norm = None
        self._step_open = False
        self._decided = False
        self._skip = False
        self._spikes = []

        self._install()

    # ------------------------------------------------------------------ hooks

    def _install(self):
        optimizer = self.engine.optimizer
        if optimizer is None:
            raise ValueError("skip_step_on_spike needs an optimizer")

        # DeepSpeed's fp16, bf16 and ZeRO wrappers set `_global_grad_norm` before
        # calling the base optimizer. Without a wrapper (fp32 without ZeRO), the
        # engine steps the base optimizer itself and the norm is computed here.
        from deepspeed.runtime.base_optimizer import DeepSpeedOptimizer

        self._norm_from_wrapper = isinstance(optimizer, DeepSpeedOptimizer)
        if self._norm_from_wrapper:
            base_optimizers = [
                optimizer.optimizer,
                # ZeRO-3 with partial optimizer offload steps some subgroups on GPU.
                getattr(optimizer, "backup_optimizer", None),
            ]
        else:
            base_optimizers = [optimizer]

        wrapped = set()
        for base in base_optimizers:
            if base is None or id(base) in wrapped:
                continue
            self._wrap_base_step(base)
            wrapped.add(id(base))

        from deepspeed.runtime.pipe.engine import PipelineEngine

        self._pipe = isinstance(self.engine, PipelineEngine)
        self._take_model_step = self.engine._take_model_step
        self.engine._take_model_step = self._take_model_step_with_check

    def _wrap_base_step(self, base):
        step = base.step

        def step_unless_spike(*args, **kwargs):
            if self._step_open and self._decide():
                return None
            return step(*args, **kwargs)

        base.step = step_unless_spike

    def _take_model_step_with_check(self, *args, **kwargs):
        if self.uses_loss:
            if self._pipe:
                self._loss = self._pipe_loss()
            elif self._loss is None:
                raise RuntimeError(
                    "skip_step_on_spike: the optimizer step started without a loss. "
                    "Call set_loss() before the engine's step() at the gradient "
                    "accumulation boundary."
                )
        if self.uses_grad_norm and not self._norm_from_wrapper:
            self._grad_norm = self._unwrapped_grad_norm()

        self._step_open = True
        self._decided = False
        self._skip = False
        self._spikes = []
        try:
            result = self._take_model_step(*args, **kwargs)
        finally:
            self._step_open = False

        # fp16 overflow steps never reach the base optimizer and have no meaningful
        # gradient norm, so they are left out of the windows. On any other step, a
        # rank whose base optimizer had nothing to step still has to decide, to keep
        # its windows in line with the other ranks'.
        overflow = bool(getattr(self.engine.optimizer, "overflow", False))
        if not overflow:
            self._decide()
        self._check_ranks_agree()
        self._finish_step()
        return result

    # --------------------------------------------------------------- decision

    def set_loss(self, loss):
        """Give the data-parallel-averaged loss of the step about to be taken."""
        if self._loss is not None:
            raise RuntimeError(
                "skip_step_on_spike: a loss was given for a step that never reached "
                "the optimizer. Call set_loss() only at the gradient accumulation boundary."
            )
        self._loss = float(loss)

    def _decide(self):
        if not self._decided:
            values = {}
            if self.uses_loss:
                values["loss"] = self._loss
            if self.uses_grad_norm:
                values["grad_norm"] = self._read_grad_norm()
            self._spikes = self.detector.update(values)
            self._skip = bool(self._spikes)
            self._decided = True
        return self._skip

    def _read_grad_norm(self):
        if not self._norm_from_wrapper:
            return self._grad_norm
        norm = getattr(self.engine.optimizer, "_global_grad_norm", None)
        if norm is None:
            raise RuntimeError(
                "skip_step_on_spike: DeepSpeed's optimizer has no gradient norm for this step"
            )
        return float(norm)

    def _pipe_loss(self):
        # The same aggregation that train_batch() runs after the schedule: the last
        # stage's loss, averaged over data-parallel ranks and broadcast to the other
        # stages. All stages reach the optimizer step, so every rank takes part.
        with torch.no_grad():
            return float(self.engine._aggregate_total_loss())

    def _unwrapped_grad_norm(self):
        """Global gradient norm when no DeepSpeed wrapper computes one.

        Counted as DeepSpeed's bf16 optimizer counts it: parameters that are copied
        across tensor-parallel ranks once, tied parameters that pipeline stages
        replicate once, and the sum over all tensor- and pipeline-parallel ranks.
        """
        import deepspeed.comm as dist
        from deepspeed.accelerator import get_accelerator
        from deepspeed.runtime.utils import is_model_parallel_parameter
        from deepspeed.utils.bwc import bwc_tensor_model_parallel_rank

        mpu = self.engine.mpu
        tensor_parallel_rank = bwc_tensor_model_parallel_rank(mpu=mpu)
        sum_of_squares = torch.zeros(
            1, dtype=torch.float32, device=get_accelerator().current_device_name()
        )
        for param in self.engine.module.parameters():
            if param.grad is None or getattr(param, "ds_pipe_replicated", False):
                continue
            if tensor_parallel_rank == 0 or is_model_parallel_parameter(param):
                sum_of_squares += param.grad.detach().float().norm() ** 2
        if mpu is not None:
            dist.all_reduce(sum_of_squares, group=mpu.get_model_parallel_group())
        norm = sum_of_squares.sqrt()
        # The data-parallel ranks' norms are the same but for rounding (or MoE);
        # averaging leaves every rank with exactly the same value.
        dp_group = None if mpu is None else mpu.get_data_parallel_group()
        norm /= dist.get_world_size(group=dp_group)
        dist.all_reduce(norm, group=dp_group)
        return float(norm)

    def _check_ranks_agree(self):
        """Raise if ranks took different decisions, which would desync the model."""
        if (
            not torch.distributed.is_initialized()
            or torch.distributed.get_world_size() == 1
        ):
            return
        from deepspeed.accelerator import get_accelerator

        flags = torch.tensor(
            [float(self._decided), float(self._skip)],
            device=get_accelerator().current_device_name(),
        )
        # One all-reduce gives the max of each flag and minus its min.
        both = torch.cat([flags, -flags])
        torch.distributed.all_reduce(both, op=torch.distributed.ReduceOp.MAX)
        if not torch.equal(both[:2], -both[2:]):
            raise RuntimeError(
                "skip_step_on_spike: ranks disagreed on whether to skip the optimizer "
                f"step (this rank: checked={self._decided}, skipped={self._skip}). "
                "The loss and gradient norm used for the check differ between ranks."
            )

    def _finish_step(self):
        self.last_skipped = self._skip
        self.last_spikes = self._spikes
        if self._skip:
            self.total_skipped += 1
            self.consecutive_skipped += 1
        elif self._decided:
            self.consecutive_skipped = 0
        self._loss = None
        self._grad_norm = None

    # ---------------------------------------------------------- reporting

    def report(self, iteration):
        """Print the latest step's skip, if any, and return 1 if it was skipped, else 0."""
        if not self.last_skipped:
            return 0
        sigma = self.detector.sigma
        reasons = "; ".join(spike.describe(sigma) for spike in self.last_spikes)
        print_rank_0(f"Skipped the optimizer step of iteration {iteration}: {reasons}")
        run = self.consecutive_skipped
        if run >= CONSECUTIVE_SKIP_WARNING and run & (run - 1) == 0:
            print_rank_0(
                f"WARNING: the last {run} optimizer steps (up to iteration {iteration}) "
                "were all skipped for loss or gradient-norm spikes."
            )
        return 1

    # ---------------------------------------------------------- checkpoints

    def state_dict(self):
        return {
            "version": STATE_DICT_VERSION,
            "history": self.detector.state_dict(),
            "total_skipped": self.total_skipped,
            "consecutive_skipped": self.consecutive_skipped,
        }

    def load_state_dict(self, state_dict):
        version = state_dict.get("version")
        if version != STATE_DICT_VERSION:
            raise ValueError(
                f"Unsupported skip_step_on_spike state version {version!r}; "
                f"expected {STATE_DICT_VERSION}"
            )
        self.detector.load_state_dict(state_dict["history"])
        self.total_skipped = state_dict["total_skipped"]
        self.consecutive_skipped = state_dict["consecutive_skipped"]
