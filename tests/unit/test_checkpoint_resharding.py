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

"""Reshard real checkpoints between parallel layouts, end to end, on the CPU.

Each case trains a tiny model with a real DeepSpeed engine (bf16, ZeRO 1, on
gloo) at one (TP, PP, DP) layout and saves it, reshards the checkpoint with
tools/ckpts/reshard_checkpoint.py, and resumes at another layout (several sizes
change at once). Every rank must hold its slice of every fp32 weight and Adam
moment exactly, read back through DeepSpeed's own API, and so must a checkpoint
the resumed run saves. One more training step at each layout must then agree
up to rounding.
"""

import multiprocessing
import os
import socket
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.cpu

GLOBAL_BATCH = 4
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _loaded_state_mismatches(model, load, tp_rank):
    """(parameter, state) pairs where what DeepSpeed holds on this rank differs
    from this rank's slice of the universal checkpoint in `load`."""
    from deepspeed.checkpoint.constants import PARAM
    from deepspeed.utils import safe_get_full_fp32_param, safe_get_full_optimizer_state

    from megatron.resharding import RESHARDING_KEY, canonical_param_name, tp_slice

    with open(os.path.join(load, "latest_universal")) as f:
        checkpoint_dir = os.path.join(load, f.read().strip())
    metadata = torch.load(
        os.path.join(checkpoint_dir, "mp_rank_00_model_states.pt"), weights_only=False
    )[RESHARDING_KEY]
    tp = metadata["layout"]["tp"]
    mismatches = []
    for name, param in model.module.named_parameters():
        canonical = canonical_param_name(
            name, metadata["naming"], metadata["tied_embedding_index"]
        )
        held = {
            "fp32": safe_get_full_fp32_param(param),
            "exp_avg": safe_get_full_optimizer_state(param, "exp_avg"),
            "exp_avg_sq": safe_get_full_optimizer_state(param, "exp_avg_sq"),
        }
        for key, value in held.items():
            path = os.path.join(checkpoint_dir, "zero", name, f"{key}.pt")
            full = torch.load(path, weights_only=False)[PARAM]
            if not torch.equal(
                value, tp_slice(full, metadata["params"][canonical], tp, tp_rank)
            ):
                mismatches.append((name, key))
    return mismatches


def _train_and_save(rank, world, port, layout, overrides, save, load, steps):
    """One rank of a run at `layout` = (TP, pipe_parallel_size, DP): set up
    (loading `load` if given), save straight away when resuming, then train
    `steps` steps, saving after each. Returns the iteration it started at and,
    when resuming, the loaded state that doesn't match the checkpoint."""
    os.chdir(REPO)
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
    )
    import deepspeed
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology

    from megatron import mpu
    from megatron.checkpointing import save_checkpoint
    from megatron.model.gpt2_model import cross_entropy
    from megatron.neox_arguments import NeoXArgs
    from megatron.training import setup_model_and_optimizer
    from megatron.utils import get_ltor_masks_and_position_ids
    from tests.common import BASE_CONFIG

    deepspeed.init_distributed(dist_backend="gloo", auto_mpi_discovery=False)
    # CPU stand-ins for the direct CUDA calls on the training path.
    torch.Tensor.cuda = lambda self, *args, **kwargs: self
    torch.cuda.current_device = lambda: "cpu"
    torch.cuda.LongTensor = torch.LongTensor
    torch.cuda.get_rng_state = torch.get_rng_state
    torch.cuda.set_rng_state = torch.set_rng_state

    tp, pp, dp = layout
    topology = PipeModelDataParallelTopology(num_pp=max(pp, 1), num_mp=tp, num_dp=dp)
    mpu.initialize_model_parallel(tp, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(1234)

    config = deepcopy(BASE_CONFIG)
    config.update(
        global_num_gpus=world,
        pipe_parallel_size=pp,
        model_parallel_size=tp,
        num_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        num_kv_heads=2,
        activation="swiglu",
        mlp_multiple_of=16,
        seq_length=8,
        max_position_embeddings=8,
        pos_emb="rotary",
        no_weight_tying=False,
        tokenizer_type="CharLevelTokenizer",
        make_vocab_size_divisible_by=96,
        attention_config=[[["global"], "all"]],
        use_cpu_initialization=True,
        checkpoint_activations=False,
        partition_activations=False,
        synchronize_each_layer=False,
        train_batch_size=GLOBAL_BATCH,
        train_micro_batch_size_per_gpu=GLOBAL_BATCH // dp,
        gradient_accumulation_steps=1,
        optimizer={"type": "cpu_torch_adam", "params": {"lr": 1e-2}},
        lr_decay_style="constant",
        warmup=0.0,
        precision="bfloat16",
        zero_optimization={"stage": 1},
        deepspeed_extra_args={},
        save=save,
        load=load,
        checkpoint_factor=1,
    )
    config.update(overrides)
    args = NeoXArgs.from_dict(config)
    args.build_tokenizer()
    # CompleteP builds its own Adam parameter groups. Use the CPU Adam kernel
    # in place of fused Adam, retaining the production group builder and loader.
    if args.optimizer_type.lower() == "adam":
        sys.modules["apex.optimizers"] = SimpleNamespace(FusedAdam=torch.optim.Adam)
    model, optimizer, lr_scheduler, _ = setup_model_and_optimizer(
        neox_args=args, use_cache=False
    )
    mismatches = None
    if load is not None:
        mismatches = _loaded_state_mismatches(
            model, load, mpu.get_model_parallel_rank()
        )
        save_checkpoint(args, args.iteration, model, optimizer, lr_scheduler)

    dp_rank = mpu.get_data_parallel_rank()
    for step in range(steps):
        # The same global batch at every layout, split across the DP ranks.
        generator = torch.Generator().manual_seed(args.iteration + step)
        batch = torch.randint(
            0, 200, (GLOBAL_BATCH, args.seq_length + 1), generator=generator
        )
        tokens = batch.chunk(dp)[dp_rank]
        if args.is_pipe_parallel:
            model.train_batch(data_iter=iter([{"text": tokens}]))
        else:
            inputs, labels = tokens[:, :-1], tokens[:, 1:]
            mask, loss_mask, positions = get_ltor_masks_and_position_ids(
                inputs, args.tokenizer.eod, False, False
            )
            loss = cross_entropy(
                model((inputs, positions, mask)), (labels, loss_mask.float())
            )
            model.backward(loss)
            model.step()
        save_checkpoint(args, args.iteration + step + 1, model, optimizer, lr_scheduler)
    return args.iteration, mismatches


def _run(layout, overrides, save, load=None, steps=0):
    tp, pp, dp = layout
    world = tp * max(pp, 1) * dp
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(world, mp_context=context) as pool:
        futures = [
            pool.submit(
                _train_and_save, rank, world, port, layout, overrides, save, load, steps
            )
            for rank in range(world)
        ]
        return [f.result(timeout=900) for f in futures]


def _reshard(source, output, layout, overrides=None):
    from megatron.resharding_converter import reshard_checkpoint

    tp, pp, dp = layout
    return reshard_checkpoint(
        str(source), str(output), tp, pp, dp, num_workers=1, log=lambda m: None
    )


def _universal_state(checkpoint_dir):
    """{canonical name: {fp32, exp_avg, exp_avg_sq, step}} of a universal checkpoint."""
    from deepspeed.checkpoint.constants import PARAM

    from megatron.resharding import RESHARDING_KEY, canonical_param_name

    metadata = torch.load(
        os.path.join(checkpoint_dir, "mp_rank_00_model_states.pt"), weights_only=False
    )[RESHARDING_KEY]
    zero = os.path.join(checkpoint_dir, "zero")
    state = {}
    for name in os.listdir(zero):
        if name.endswith(".pt"):
            continue
        canonical = canonical_param_name(
            name, metadata["naming"], metadata["tied_embedding_index"]
        )
        state[canonical] = {
            key: torch.load(os.path.join(zero, name, f"{key}.pt"), weights_only=False)
            for key in ("fp32", "exp_avg", "exp_avg_sq", "step")
        }
        for key in ("fp32", "exp_avg", "exp_avg_sq"):
            state[canonical][key] = state[canonical][key][PARAM]
    return state


CASES = {
    # Tied embeddings, GQA, SwiGLU; pipeline engine -> sequential model.
    "tp2_pp1_dp1->tp1_pp0_dp2": ((2, 1, 1), (1, 0, 2), {}),
    # The output stage holds a copy of the tied embedding, on either side.
    "tp2_pp2_dp1->tp1_pp0_dp4": ((2, 2, 1), (1, 0, 4), {}),
    "tp1_pp0_dp2->tp2_pp2_dp1": ((1, 0, 2), (2, 2, 1), {}),
    # Untied embeddings with an output bias, learned positions, GELU.
    "tp1_pp2_dp2->tp2_pp1_dp1": (
        (1, 2, 2),
        (2, 1, 1),
        dict(
            no_weight_tying=True,
            use_bias_in_output_layer=True,
            pos_emb="learned",
            activation="gelu",
        ),
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_resharded_checkpoints_resume_exactly(tmp_path, case):
    source_layout, target_layout, overrides = CASES[case]
    # Train 3 steps at the source layout, saving after each.
    _run(source_layout, overrides, save=str(tmp_path / "a"), steps=3)
    target = _reshard(
        tmp_path / "a" / "global_step2",
        tmp_path / "resharded" / "global_step2",
        target_layout,
    )
    assert target["rng_dropped"]

    # Resume at the target layout (RNG states start fresh), save, train 1 step.
    target_overrides = dict(
        overrides,
        checkpoint={"load_universal": True},
        make_vocab_size_divisible_by=target["vocab"]["divisible_by"],
    )
    results = _run(
        target_layout,
        target_overrides,
        save=str(tmp_path / "b"),
        load=str(tmp_path / "resharded"),
        steps=1,
    )
    # Every rank holds exactly its slice of what was resharded...
    assert results == [(2, [])] * len(results)

    # ...and saves it back unchanged.
    _reshard(tmp_path / "b" / "global_step2", tmp_path / "b2", target_layout)
    resharded = _universal_state(tmp_path / "resharded" / "global_step2")
    reloaded = _universal_state(tmp_path / "b2")
    assert resharded.keys() == reloaded.keys()
    for name in resharded:
        for key in ("fp32", "exp_avg", "exp_avg_sq"):
            assert torch.equal(resharded[name][key], reloaded[name][key]), (name, key)
        assert resharded[name]["step"] == reloaded[name]["step"] == 2

    # One more step at either layout lands in the same place, up to rounding
    # (Adam can move a coordinate with a tiny gradient by up to 2 x lr).
    _reshard(tmp_path / "a" / "global_step3", tmp_path / "a3", target_layout)
    _reshard(tmp_path / "b" / "global_step3", tmp_path / "b3", target_layout)
    at_source, at_target = _universal_state(tmp_path / "a3"), _universal_state(
        tmp_path / "b3"
    )
    for name in at_source:
        torch.testing.assert_close(
            at_target[name]["fp32"], at_source[name]["fp32"], rtol=1e-2, atol=2.5e-2
        )
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                at_target[name][key], at_source[name][key], rtol=1e-2, atol=2e-3
            )


def test_completep_resumes_with_each_pipeline_stages_optimizer_groups(tmp_path):
    layout = (1, 2, 1)
    options = dict(
        parameterization="completep",
        mup_base_hidden_size=16,
        mup_base_num_layers=1,
        data_types={"grad_accum_dtype": "fp32"},
        optimizer={"type": "adam", "params": {"lr": 0.01}},
        deepspeed_extra_args={"zero_allow_untested_optimizer": True},
    )
    tag = "global_step1"
    native = tmp_path / "native"
    _run(layout, options, save=str(native), steps=1)
    target = tmp_path / "converted" / tag
    _reshard(native / tag, target, layout)
    # Relative links must survive moving the checkpoint to the training host.
    root = tmp_path / "moved"
    target.parent.rename(root)
    resumed = tmp_path / "resumed"
    result = _run(
        layout,
        dict(options, checkpoint={"load_universal": True}),
        save=str(resumed),
        load=str(root),
        steps=1,
    )
    assert result == [(1, []), (1, [])]

    def groups(path):
        state = torch.load(path, weights_only=False)["optimizer_state_dict"]
        return state["base_optimizer_state"]["param_groups"]

    counts = []
    for shard in sorted((native / tag).glob("*optim_states.pt")):
        original = groups(shard)
        assert groups(resumed / tag / shard.name) == original
        counts.append(len(original))
    assert counts == [3, 4]
    with pytest.raises(
        ValueError, match="optimizer groups differ between pipeline stages"
    ):
        _reshard(native / tag, tmp_path / "different" / tag, (1, 0, 1))
    assert not (tmp_path / "different" / "latest_universal").exists()


def test_data_parallel_only_changes_keep_the_rng_states(tmp_path):
    # Same (TP, PP) ranks: each keeps its RNG state, which the run restores.
    _run((2, 0, 1), {}, save=str(tmp_path / "a"), steps=1)
    target = _reshard(
        tmp_path / "a" / "global_step1",
        tmp_path / "resharded" / "global_step1",
        (2, 0, 2),
    )
    assert not target["rng_dropped"]
    results = _run(
        (2, 0, 2),
        {"checkpoint": {"load_universal": True}},
        save=str(tmp_path / "b"),
        load=str(tmp_path / "resharded"),
    )
    assert results == [(1, [])] * 4
    _reshard(tmp_path / "b" / "global_step1", tmp_path / "b2", (2, 0, 2))
    resharded = _universal_state(tmp_path / "resharded" / "global_step1")
    reloaded = _universal_state(tmp_path / "b2")
    for name in resharded:
        for key in ("fp32", "exp_avg", "exp_avg_sq"):
            assert torch.equal(resharded[name][key], reloaded[name][key]), (name, key)
