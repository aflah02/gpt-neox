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

"""Tests for skip_step_on_spike (megatron/skip_step.py)."""

import io
import math
import os
import random
import socket

import pytest
import torch
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.base_optimizer import DeepSpeedOptimizer

from megatron.neox_arguments.arguments import _validate_skip_step_args
from megatron.skip_step import SpikeDetector, SpikeSkipper, min_history

pytestmark = pytest.mark.cpu


# --------------------------------------------------------------------------
# The rule


class OlmoCoreRule:
    """OLMo-core's SkipStepOptimizer.get_step_factor, kept as close to it as possible."""

    def __init__(self, window, sigma):
        self.window = window
        self.sigma = sigma
        self.losses = []
        self.grad_norms = []

    def skip(self, loss, grad_norm):
        self.losses.append(torch.tensor(loss, dtype=torch.float64))
        while len(self.losses) > self.window + 1:
            self.losses.pop(0)
        self.grad_norms.append(torch.tensor(grad_norm, dtype=torch.float64))
        while len(self.grad_norms) > self.window + 1:
            self.grad_norms.pop(0)

        if len(self.losses) < max(2, self.window // 2):
            return False
        loss_std, loss_mean = torch.std_mean(torch.stack(self.losses[:-1]))
        grad_norm_std, grad_norm_mean = torch.std_mean(
            torch.stack(self.grad_norms[:-1])
        )
        step_factor = torch.logical_and(
            (self.losses[-1] - loss_mean) <= self.sigma * loss_std,
            (self.grad_norms[-1] - grad_norm_mean) <= self.sigma * grad_norm_std,
        )
        return not bool(step_factor)


def _noisy_run(steps, seed, spike_every=37):
    """Losses and grad norms that drift and wobble, with occasional spikes."""
    rng = random.Random(seed)
    values = []
    for step in range(steps):
        loss = 3.0 - step * 1e-3 + rng.gauss(0, 0.02)
        grad_norm = 0.8 + rng.gauss(0, 0.05)
        if step % spike_every == spike_every - 1:
            if rng.random() < 0.5:
                loss += rng.uniform(0.05, 2.0)
            else:
                grad_norm *= rng.uniform(1.2, 30.0)
        values.append((loss, grad_norm))
    return values


# Windows of 6 or more, so that the first check has two earlier values; with one,
# OLMo-core's standard deviation is NaN and it skips the step, while this one doesn't.
@pytest.mark.parametrize("window", [6, 17, 128])
@pytest.mark.parametrize("sigma", [2.0, 6.0])
def test_matches_olmo_core(window, sigma):
    reference = OlmoCoreRule(window, sigma)
    detector = SpikeDetector(window, sigma)
    expected, actual = [], []
    for loss, grad_norm in _noisy_run(600, seed=window):
        expected.append(reference.skip(loss, grad_norm))
        spikes = detector.update({"loss": loss, "grad_norm": grad_norm})
        actual.append(bool(spikes))
    assert actual == expected
    assert any(expected)  # the run has skips to compare


def test_checks_start_once_half_the_window_is_filled():
    window = 128
    assert min_history(window) == 64
    detector = SpikeDetector(window, 6.0, ["loss"])
    for step in range(62):
        assert not detector.update({"loss": 1.0 + 0.01 * (step % 3)})
    # The 63rd value isn't checked, however high.
    assert not detector.update({"loss": 1e6})
    # The 64th is, against the 63 before it.
    spikes = detector.update({"loss": 1e9})
    assert [spike.metric for spike in spikes] == ["loss"]
    assert spikes[0].mean == pytest.approx(
        math.fsum(list(detector.history["loss"])[:-1]) / 63
    )


def test_window_keeps_skipped_values():
    detector = SpikeDetector(8, 6.0, ["loss"])
    for step in range(8):
        assert not detector.update({"loss": 2.0 + 0.01 * (step % 2)})
    assert detector.update({"loss": 50.0})
    assert detector.history["loss"][-1] == 50.0
    # The spike now in the window widens it, so the same value goes ahead next time.
    assert not detector.update({"loss": 50.0})
    assert len(detector.history["loss"]) == 9  # the window plus the current value


def test_only_high_values_skip():
    detector = SpikeDetector(8, 6.0)
    for step in range(8):
        detector.update(
            {"loss": 2.0 + 0.01 * (step % 2), "grad_norm": 1.0 + 0.01 * (step % 3)}
        )
    assert not detector.update({"loss": -100.0, "grad_norm": 0.0})


@pytest.mark.parametrize(
    ("metrics", "skips"),
    [(["loss", "grad_norm"], True), (["grad_norm"], True), (["loss"], False)],
)
def test_metrics(metrics, skips):
    detector = SpikeDetector(8, 6.0, metrics)
    for step in range(8):
        detector.update(
            {"loss": 2.0 + 0.01 * (step % 2), "grad_norm": 1.0 + 0.01 * (step % 3)}
        )
    spikes = detector.update({"loss": 2.0, "grad_norm": 100.0})
    assert bool(spikes) == skips
    assert set(detector.history) == set(metrics)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_non_finite_values(value):
    detector = SpikeDetector(8, 6.0, ["loss"])
    # Before checks start, a non-finite value is neither checked nor recorded.
    assert not detector.update({"loss": value})
    assert len(detector.history["loss"]) == 0
    for step in range(5):
        detector.update({"loss": 2.0 + 0.01 * (step % 2)})
    # Once they have, it skips the step but stays out of the window...
    spikes = detector.update({"loss": value})
    assert len(spikes) == 1 and spikes[0].mean is None
    assert len(detector.history["loss"]) == 5
    # ...so the next steps are checked as before.
    assert not detector.update({"loss": 2.0})
    assert detector.update({"loss": 10.0})


def test_single_earlier_value_skips_nothing():
    # A window of 4 checks the second value, against a single earlier one.
    detector = SpikeDetector(4, 6.0, ["loss"])
    assert not detector.update({"loss": 1.0})
    assert not detector.update({"loss": 1e9})


def test_state_dict_round_trip():
    values = _noisy_run(300, seed=1)
    detector = SpikeDetector(32, 3.0)
    for loss, grad_norm in values[:150]:
        detector.update({"loss": loss, "grad_norm": grad_norm})

    buffer = io.BytesIO()
    torch.save(detector.state_dict(), buffer)
    buffer.seek(0)
    resumed = SpikeDetector(32, 3.0)
    resumed.load_state_dict(torch.load(buffer))

    for loss, grad_norm in values[150:]:
        step = {"loss": loss, "grad_norm": grad_norm}
        assert detector.update(step) == resumed.update(step)

    # A smaller window keeps the newest values.
    smaller = SpikeDetector(4, 3.0)
    smaller.load_state_dict(detector.state_dict())
    assert list(smaller.history["loss"]) == list(detector.history["loss"])[-5:]


@pytest.mark.parametrize(
    ("window", "sigma", "metrics", "message"),
    [
        (1, 6.0, None, "skip_step_window"),
        (True, 6.0, None, "skip_step_window"),
        (128, 0.0, None, "skip_step_sigma"),
        (128, math.inf, None, "skip_step_sigma"),
        (128, math.nan, None, "skip_step_sigma"),
        (128, 6.0, [], "at least one"),
        (128, 6.0, ["loss", "perplexity"], "perplexity"),
        (128, 6.0, ["loss", "loss"], "more than once"),
    ],
)
def test_validate_args(window, sigma, metrics, message):
    with pytest.raises(ValueError, match=message):
        _validate_skip_step_args(window, sigma, metrics)


def test_validate_args_defaults():
    _validate_skip_step_args(128, 6.0, None)
    _validate_skip_step_args(2, 6, ["grad_norm"])


def _config(**values):
    from megatron.neox_arguments import NeoXArgs
    from tests.common import get_configs_with_path

    return NeoXArgs.from_ymls(
        get_configs_with_path(["125M.yml", "local_setup.yml", "cpu_mock_config.yml"]),
        overwrite_values={"log_dir": None, **values},
    )


def test_config():
    args = _config(
        skip_step_on_spike=True,
        skip_step_window=64,
        skip_step_sigma=4,
        skip_step_metrics=["grad_norm"],
    )
    assert args.skip_step_on_spike and args.skip_step_metrics == ["grad_norm"]
    assert _config().skip_step_on_spike is False


def test_config_rejects_unknown_metric():
    with pytest.raises(ValueError, match="perplexity"):
        _config(skip_step_on_spike=True, skip_step_metrics=["perplexity"])


# --------------------------------------------------------------------------
# The hooks, on a stand-in for DeepSpeed's engine and optimizer wrappers


class _FakeWrapper(DeepSpeedOptimizer):
    """Steps the base optimizer one param group at a time, as ZeRO does, and skips
    the step on overflow, as DeepSpeed's fp16 optimizers do."""

    def __init__(self, base, params):
        self.optimizer = base
        self.params = params
        self.overflow = False
        self.force_overflow = False
        self.has_partition = True
        self._global_grad_norm = None

    def step(self):
        self.overflow = self.force_overflow
        if self.overflow:
            return
        self._global_grad_norm = torch.stack(
            [p.grad.norm() for p in self.params]
        ).norm()
        if not self.has_partition:
            return  # a rank with nothing to update
        groups = self.optimizer.param_groups
        for group in groups:
            self.optimizer.param_groups = [group]
            self.optimizer.step()
        self.optimizer.param_groups = groups

    def zero_grad(self):
        for p in self.params:
            p.grad = None


class _FakeEngine:
    """The parts of DeepSpeedEngine._take_model_step that the skipper relies on."""

    def __init__(self):
        torch.manual_seed(0)
        self.module = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 1))
        params = list(self.module.parameters())
        base = torch.optim.AdamW(
            [{"params": params[:2]}, {"params": params[2:], "weight_decay": 0.0}],
            lr=1e-2,
        )
        self.optimizer = _FakeWrapper(base, params)
        self.lr_scheduler_steps = 0
        self.global_steps = 0

    def _take_model_step(self, lr_kwargs, block_eigenvalue={}):
        self.optimizer.step()
        self.optimizer.zero_grad()
        if not self.optimizer.overflow:
            self.lr_scheduler_steps += 1
        self.global_steps += 1

    def step(self):
        self._take_model_step(None)

    def train_step(self, skipper, loss_value, grad_scale=1.0):
        x = torch.arange(8.0).reshape(2, 4) / 8
        loss = self.module(x).pow(2).mean() * grad_scale
        loss.backward()
        skipper.set_loss(loss_value)
        self.step()


def _optimizer_state(optimizer):
    return [
        {key: value.clone() for key, value in optimizer.state[p].items()}
        for group in optimizer.param_groups
        for p in group["params"]
    ]


def _assert_states_equal(a, b):
    assert len(a) == len(b)
    for state_a, state_b in zip(a, b):
        assert state_a.keys() == state_b.keys()
        for key in state_a:
            assert torch.equal(state_a[key], state_b[key]), key


def _warm_up(engine, skipper, steps=8):
    for step in range(steps):
        engine.train_step(skipper, 2.0 + 0.01 * (step % 2))
        assert not skipper.last_skipped


def test_skipped_step_changes_nothing_but_the_schedule():
    engine = _FakeEngine()
    skipper = SpikeSkipper(engine, window=8, sigma=6.0)
    base = engine.optimizer.optimizer
    _warm_up(engine, skipper)

    params = [p.detach().clone() for p in engine.module.parameters()]
    state = _optimizer_state(base)
    engine.train_step(skipper, 100.0)

    assert skipper.last_skipped
    assert [spike.metric for spike in skipper.last_spikes] == ["loss"]
    assert skipper.total_skipped == skipper.consecutive_skipped == 1
    for before, after in zip(params, engine.module.parameters()):
        assert torch.equal(before, after)
    _assert_states_equal(state, _optimizer_state(base))
    assert engine.lr_scheduler_steps == engine.global_steps == 9
    # Two param groups stepped, one decision recorded.
    assert len(skipper.detector.history["loss"]) == 9
    assert skipper.detector.history["loss"][-1] == 100.0

    # The next step counts as Adam's ninth, not its tenth.
    engine.train_step(skipper, 2.0)
    assert not skipper.last_skipped
    assert skipper.consecutive_skipped == 0 and skipper.total_skipped == 1
    for before, after in zip(state, _optimizer_state(base)):
        assert after["step"] == before["step"] + 1 == 9
        assert not torch.equal(before["exp_avg"], after["exp_avg"])


def test_grad_norm_spike():
    engine = _FakeEngine()
    skipper = SpikeSkipper(engine, window=8, sigma=6.0, metrics=["grad_norm"])
    _warm_up(engine, skipper)
    engine.train_step(skipper, 2.0, grad_scale=1000.0)
    assert skipper.last_skipped
    assert [spike.metric for spike in skipper.last_spikes] == ["grad_norm"]
    assert skipper.detector.history["grad_norm"][-1] == pytest.approx(
        float(engine.optimizer._global_grad_norm)
    )


def test_overflow_steps_stay_out_of_the_window():
    engine = _FakeEngine()
    skipper = SpikeSkipper(engine, window=8, sigma=6.0)
    _warm_up(engine, skipper)
    lengths = {m: len(h) for m, h in skipper.detector.history.items()}

    engine.optimizer.force_overflow = True
    engine.train_step(skipper, 1e9)
    assert not skipper.last_skipped
    assert {m: len(h) for m, h in skipper.detector.history.items()} == lengths
    assert engine.lr_scheduler_steps == 8 and engine.global_steps == 9

    engine.optimizer.force_overflow = False
    engine.train_step(skipper, 2.0)
    assert not skipper.last_skipped


def test_rank_without_a_partition_still_decides():
    engine = _FakeEngine()
    engine.optimizer.has_partition = False
    skipper = SpikeSkipper(engine, window=8, sigma=6.0)
    _warm_up(engine, skipper)
    engine.train_step(skipper, 100.0)
    assert skipper.last_skipped
    assert len(skipper.detector.history["loss"]) == 9


def test_loss_must_be_given_once_per_optimizer_step():
    engine = _FakeEngine()
    skipper = SpikeSkipper(engine, window=8, sigma=6.0)
    with pytest.raises(RuntimeError, match="without a loss"):
        engine.step()
    skipper.set_loss(1.0)
    with pytest.raises(RuntimeError, match="never reached the optimizer"):
        skipper.set_loss(1.0)


def test_skipper_state_dict_round_trip():
    engine = _FakeEngine()
    skipper = SpikeSkipper(engine, window=8, sigma=6.0)
    _warm_up(engine, skipper)
    engine.train_step(skipper, 100.0)

    resumed = SpikeSkipper(_FakeEngine(), window=8, sigma=6.0)
    buffer = io.BytesIO()
    torch.save(skipper.state_dict(), buffer)
    buffer.seek(0)
    resumed.load_state_dict(torch.load(buffer))
    assert resumed.total_skipped == resumed.consecutive_skipped == 1
    assert resumed.detector.state_dict() == skipper.detector.state_dict()


def test_report_warns_on_runs_of_skips(capsys):
    engine = _FakeEngine()
    skipper = SpikeSkipper(engine, window=8, sigma=6.0)
    _warm_up(engine, skipper)
    assert skipper.report(8) == 0

    reported = []
    for iteration, loss in enumerate([1e2, 1e4, 1e6, 1e8], start=9):
        engine.train_step(skipper, loss)
        reported.append(skipper.report(iteration))
    assert reported == [1, 1, 1, 1]
    output = capsys.readouterr().out
    assert "Skipped the optimizer step of iteration 9: loss 100 >" in output
    assert output.count("WARNING") == 1
    assert "the last 4 optimizer steps (up to iteration 12)" in output


# --------------------------------------------------------------------------
# Real DeepSpeed engines, run on one or two ranks

PRECISIONS = {
    "fp32": {},
    "fp32_zero1": {"zero_optimization": {"stage": 1}},
    "fp32_zero2": {"zero_optimization": {"stage": 2}},
    "bf16": {"bf16": {"enabled": True}},
    "bf16_zero1": {"bf16": {"enabled": True}, "zero_optimization": {"stage": 1}},
    "fp16": {"fp16": {"enabled": True, "initial_scale_power": 8}},
}


def _skip_unsupported(precision, world_size=1):
    accelerator = get_accelerator()
    if accelerator.device_name() != "cpu" and accelerator.device_count() < world_size:
        pytest.skip(f"needs {world_size} devices")
    if "bf16" in precision and not accelerator.is_bf16_supported():
        pytest.skip("bf16 is not supported on this accelerator")
    if "fp16" in precision and not accelerator.is_fp16_supported():
        pytest.skip("fp16 is not supported on this accelerator")


def _run_on_ranks(world_size, fn, *args):
    """Run fn(*args) on world_size new processes, with deepspeed.comm initialized."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch.multiprocessing.spawn(
        _rank_main, args=(world_size, port, fn, args), nprocs=world_size, join=True
    )


def _rank_main(rank, world_size, port, fn, args):
    import deepspeed

    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
        # DeepSpeed's CPU accelerator otherwise counts one device per NUMA node.
        LOCAL_SIZE=str(world_size),
    )
    accelerator = get_accelerator()
    if accelerator.device_name() != "cpu":
        accelerator.set_device(rank)
    deepspeed.init_distributed(dist_backend=accelerator.communication_backend_name())
    fn(*args)
    # Not destroy_process_group(): with gloo it sometimes hangs, and the process ends here.


class _CountingScheduler:
    def __init__(self):
        self.steps = 0

    def step(self, *args, **kwargs):
        self.steps += 1

    def state_dict(self):
        return {"steps": self.steps}

    def load_state_dict(self, state_dict):
        self.steps = state_dict["steps"]


def _base_optimizer(engine):
    return getattr(engine.optimizer, "optimizer", engine.optimizer)


def _master_params(engine):
    return [
        p.detach().clone()
        for group in _base_optimizer(engine).param_groups
        for p in group["params"]
    ]


@pytest.mark.parametrize("precision", list(PRECISIONS))
def test_engine(precision):
    _skip_unsupported(precision)
    _run_on_ranks(1, _engine_test, precision)


def _engine_test(precision):
    import deepspeed

    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1)
    )
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": params[::2]}, {"params": params[1::2], "weight_decay": 0.0}],
        lr=1e-3,
    )
    scheduler = _CountingScheduler()
    config = {
        "train_micro_batch_size_per_gpu": 4,
        "gradient_accumulation_steps": 1,
        # Clip hard, to check that the window gets the norm from before clipping.
        "gradient_clipping": 1e-3,
        "zero_allow_untested_optimizer": True,
        "steps_per_print": 10**9,
        **PRECISIONS[precision],
    }
    engine, _, _, _ = deepspeed.initialize(
        model=model, optimizer=optimizer, lr_scheduler=scheduler, config=config
    )
    skipper = SpikeSkipper(engine, window=8, sigma=6.0)
    dtype = next(engine.module.parameters()).dtype
    # The same batch every step, so the loss and gradient norm change smoothly.
    generator = torch.Generator().manual_seed(1)
    batch = torch.randn(4, 8, generator=generator), torch.randn(
        4, 1, generator=generator
    )

    def step(target_shift=0.0, poison=False):
        x, y = batch[0].clone(), batch[1] + target_shift
        if poison:
            x[0, 0] = math.inf
        x, y = x.to(engine.device, dtype), y.to(engine.device)
        loss = (engine(x).float() - y).pow(2).mean()
        engine.backward(loss)
        if precision == "fp32":
            # No wrapper computes the norm here; check the skipper's own.
            expected_norm = math.sqrt(
                sum(
                    p.grad.float().norm().item() ** 2
                    for p in engine.module.parameters()
                )
            )
        skipper.set_loss(loss.item())
        engine.step()
        if precision == "fp32":
            norm = skipper.detector.history["grad_norm"][-1]
            assert norm == pytest.approx(expected_norm, rel=1e-5)

    for _ in range(8):
        step()
        assert not skipper.last_skipped
        norm = skipper.detector.history["grad_norm"][-1]
        assert norm > 1e-2  # from before clipping
        if precision != "fp32":
            assert norm == float(engine.get_global_grad_norm())

    base = _base_optimizer(engine)
    model_params = [p.detach().clone() for p in engine.module.parameters()]
    masters = _master_params(engine)
    state = _optimizer_state(base)
    global_steps = engine.global_steps

    step(target_shift=1e3)
    assert skipper.last_skipped
    assert {spike.metric for spike in skipper.last_spikes} == {"loss", "grad_norm"}
    for before, after in zip(model_params, engine.module.parameters()):
        assert torch.equal(before, after)
    for before, after in zip(masters, _master_params(engine)):
        assert torch.equal(before, after)
    _assert_states_equal(state, _optimizer_state(base))
    # The schedule and DeepSpeed's step count still advance.
    assert scheduler.steps == engine.global_steps == global_steps + 1

    step()
    assert not skipper.last_skipped
    for before, after in zip(state, _optimizer_state(base)):
        assert after["step"] == before["step"] + 1
    assert any(
        not torch.equal(before, after)
        for before, after in zip(model_params, engine.module.parameters())
    )

    if precision == "fp16":
        lengths = {m: len(h) for m, h in skipper.detector.history.items()}
        step(poison=True)
        assert engine.optimizer.overflow and not skipper.last_skipped
        assert {m: len(h) for m, h in skipper.detector.history.items()} == lengths


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_pipeline(precision):
    """Two stages: the loss comes from the last one, and both skip together."""
    _skip_unsupported(precision, world_size=2)
    _run_on_ranks(2, _pipeline_test, precision)


def _pipeline_test(precision):
    import deepspeed
    from deepspeed.pipe import LayerSpec, PipelineModule

    torch.manual_seed(0)
    module = PipelineModule(
        layers=[
            LayerSpec(torch.nn.Linear, 8, 8),
            LayerSpec(torch.nn.ReLU),
            LayerSpec(torch.nn.Linear, 8, 8),
            LayerSpec(torch.nn.Linear, 8, 1),
        ],
        num_stages=2,
        loss_fn=_mse,
        partition_method="uniform",
    )
    config = {
        "train_micro_batch_size_per_gpu": 2,
        "gradient_accumulation_steps": 2,
        "gradient_clipping": 1.0,
        "steps_per_print": 10**9,
        "optimizer": {"type": "AdamW", "params": {"lr": 1e-3, "torch_adam": True}},
        **PRECISIONS[precision],
    }
    engine, _, _, _ = deepspeed.initialize(
        model=module, model_parameters=module.parameters(), config=config
    )
    skipper = SpikeSkipper(engine, window=8, sigma=6.0)
    dtype = next(engine.module.parameters()).dtype
    # The same micro-batches every step, so the loss and gradient norm change smoothly.
    generator = torch.Generator().manual_seed(1)
    micro_batches = [
        (torch.randn(2, 8, generator=generator), torch.randn(2, 1, generator=generator))
        for _ in range(2)
    ]

    def batches(target_shift=0.0):
        for x, y in micro_batches:
            yield x.to(engine.device, dtype), (y + target_shift).to(engine.device)

    for _ in range(8):
        loss = engine.train_batch(data_iter=batches())
        assert not skipper.last_skipped
        assert skipper.detector.history["loss"][-1] == float(loss)

    params = [p.detach().clone() for p in engine.module.parameters()]
    state = _optimizer_state(_base_optimizer(engine))
    engine.train_batch(data_iter=batches(target_shift=1e3))
    assert skipper.last_skipped
    for before, after in zip(params, engine.module.parameters()):
        assert torch.equal(before, after)
    _assert_states_equal(state, _optimizer_state(_base_optimizer(engine)))

    histories = [None, None]
    torch.distributed.all_gather_object(histories, skipper.detector.state_dict())
    assert histories[0] == histories[1]


def _mse(output, target):
    return (output.float() - target).pow(2).mean()


def test_ranks_that_disagree_stop():
    _skip_unsupported("fp32", world_size=2)
    _run_on_ranks(2, _disagreement_test)


def _disagreement_test():
    import deepspeed

    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    config = {
        "train_micro_batch_size_per_gpu": 2,
        "gradient_accumulation_steps": 1,
        "zero_allow_untested_optimizer": True,
        "zero_optimization": {"stage": 1},
        "steps_per_print": 10**9,
    }
    engine, _, _, _ = deepspeed.initialize(
        model=model, optimizer=optimizer, config=config
    )
    skipper = SpikeSkipper(engine, window=8, sigma=6.0, metrics=["loss"])

    def step(loss_value):
        x = torch.ones(2, 4, device=engine.device)
        engine.backward(engine(x).pow(2).mean())
        skipper.set_loss(loss_value)
        engine.step()

    for i in range(8):
        step(2.0 + 0.01 * (i % 2))
    # Only rank 1 sees a spike.
    with pytest.raises(RuntimeError, match="ranks disagreed"):
        step(100.0 if torch.distributed.get_rank() == 1 else 2.0)
