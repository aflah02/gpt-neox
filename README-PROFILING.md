# Profiling GPT-NeoX

GPT-NeoX has three built-in ways to profile a training run. Each one answers a different question:

| Tool | Answers | Turn on with | Output |
|---|---|---|---|
| [PyTorch memory snapshots](#memory-profiling) | What is using GPU memory, and where was it allocated? Why did I run out of memory? | `memory_profiling`, `memory_profiling_path` ([configs/memory_prof.yml](configs/memory_prof.yml)) | `mem_snapshot_iter_<N>.pickle` files, from rank 0 |
| [PyTorch profiler](#pytorch-profiler) | Which operators take the time, with their shapes and memory? | `profile` ([configs/prof.yml](configs/prof.yml)) | `*.pt.trace.json` files in `tensorboard_dir`, from every rank |
| [Nsight Systems](#nsight-systems) | What do the GPUs and CPUs do over time: kernels, gaps, communication? | `profile`, and launch under `nsys` | an `.nsys-rep` report |

Run memory profiling and timing profiles separately: recording memory history adds work to every allocation, which shows up in timings.

All the arguments are documented in [configs/neox_arguments.md](configs/neox_arguments.md).

## Contents

- [Before you start](#before-you-start)
  - [Which iterations are profiled](#which-iterations-are-profiled)
  - [A first look: the memory line in the training log](#a-first-look-the-memory-line-in-the-training-log)
- [Memory profiling](#memory-profiling)
  - [1. Configure](#1-configure)
  - [2. Run](#2-run)
  - [3. View the snapshots](#3-view-the-snapshots)
  - [4. Read a snapshot of a NeoX run](#4-read-a-snapshot-of-a-neox-run)
  - [Limitations](#limitations)
- [PyTorch profiler](#pytorch-profiler)
- [Nsight Systems](#nsight-systems)
- [Troubleshooting](#troubleshooting)

## Before you start

Profile a short run. Profiling does not stop training, so either stop the run yourself once the profiling window has passed (the files are written by then), or use a copy of your model config with a small `train_iters`.

Start from a fresh run, not a checkpoint. If `load` points to a directory with checkpoints, as in `configs/local_setup.yml`, training resumes from the latest one, and the profiling window can be missed (see [below](#which-iterations-are-profiled)).

You can't pass `configs/prof.yml` and `configs/memory_prof.yml` together: both set the profiling window, and NeoX refuses a key set in two config files.

### Which iterations are profiled

`profile_step_start` and `profile_step_stop` set the profiling window for all three tools, in training iterations, counted from 0. With the defaults (10 and 12):

| | Iterations |
|---|---|
| Memory snapshots | one at the end of 10, 11 and 12 |
| Nsight Systems capture | 10 to 12 |
| NeoX's NVTX ranges in the Nsight Systems timeline | 10 to 12, only with `pipe_parallel_size: 0` |
| PyTorch profiler | records 10 and 11, after a warmup step at 9; the trace is written when 12 starts |

`profile` needs `profile_step_stop` greater than `profile_step_start`, and `memory_profiling` needs it at least as large. NeoX checks this at startup.

These windows hold for a fresh run. If training resumes from a checkpoint at iteration R:

- Memory snapshots use the absolute iteration numbers above. If R is past `profile_step_stop`, no snapshot is saved, and NeoX prints a warning at the start of training.
- Nsight Systems capture starts only at iteration `profile_step_start` itself, so it captures nothing if R is past it.
- The PyTorch profiler counts its steps from R, not from 0, so it doesn't record the iterations above.

### A first look: the memory line in the training log

Before reaching for a profiler, check the memory line that rank 0 prints once, at the first `log_interval`:

```
after <log_interval> iterations memory (MB) | allocated: <MB> | max allocated: <MB> | reserved: <MB> | max reserved: <MB>
```

- **allocated** is the memory held by live tensors on rank 0's GPU, and **max allocated** is its peak so far. The peak is what has to fit.
- **reserved** is what PyTorch's caching allocator holds from CUDA: allocated memory plus cached free blocks. A large gap between max reserved and max allocated can point to fragmentation.
- `nvidia-smi` shows more than reserved: the CUDA context and memory allocated outside PyTorch's allocator, such as NCCL's buffers, are not counted here, nor in memory snapshots.

With pipeline parallelism, rank 0 is on the first pipeline stage, so this line and the memory snapshots describe the first stage only.

## Memory profiling

Memory profiling uses PyTorch's [CUDA memory snapshots](https://pytorch.org/docs/stable/torch_cuda_memory.html). When `memory_profiling` is on, NeoX:

1. starts recording CUDA allocations and frees, with a Python stack trace for each allocation, before the model is built,
2. at the end of each training step in the profiling window, saves a snapshot of rank 0's GPU to `memory_profiling_path/mem_snapshot_iter_<iteration>.pickle`,
3. stops recording after `profile_step_stop`.

Each snapshot holds the allocator state at that moment (every cached segment and live allocation, with the stack that allocated it) and the history of the last 100,000 allocation events before it.

### 1. Configure

[configs/memory_prof.yml](configs/memory_prof.yml):

```yaml
{
  "memory_profiling": true,
  "memory_profiling_path": "memory_snapshots",
  "profile_step_start": 1,
  "profile_step_stop": 2,
}
```

The first training step can allocate more than later ones (for example, optimizer states may be created then), so this config takes its snapshots at steps 1 and 2. A snapshot taken at step 1 also holds the history of everything before it, up to the 100,000-event limit. To profile a later stretch of training, move the window.

`memory_profiling_path` is a directory, relative to where you launch training. It is created if it doesn't exist.

### 2. Run

Add the config to your usual ones:

```bash
python ./deepy.py train.py -d configs 125M.yml local_setup.yml memory_prof.yml
```

Rank 0 prints one line for each snapshot:

```
Saved CUDA memory snapshot for iteration 1 to memory_snapshots/mem_snapshot_iter_1.pickle
Saved CUDA memory snapshot for iteration 2 to memory_snapshots/mem_snapshot_iter_2.pickle
```

You can stop the run after the last one.

### 3. View the snapshots

**In the browser.** Open [pytorch.org/memory_viz](https://pytorch.org/memory_viz) and drag a snapshot file onto it. The viewer runs locally in your browser and doesn't upload the snapshot. It has three views:

- **Active Memory Timeline**: every live tensor over time, as a stacked plot. Hover over an allocation to see the stack that allocated it.
- **Allocator State History**: the allocator's events. Select one to see how each cached segment is split into allocations and free blocks at that moment.
- **Active Cached Segment Timeline**: the segments that the allocator got from CUDA, over time.

This is what the Active Memory Timeline looks like. The flat bands at the bottom stay allocated for the whole recording, and the ramps above them rise and fall with each forward and backward pass (see [Read a snapshot of a NeoX run](#4-read-a-snapshot-of-a-neox-run)):

![mem-prof](images/memory_profiling.png)

**On a machine without a browser**, such as a cluster login node, PyTorch's `_memory_viz` module works on the pickle files and needs no GPU:

```bash
# Allocation statistics and a text summary of how full each segment is
python -m torch.cuda._memory_viz stats memory_snapshots/mem_snapshot_iter_2.pickle

# The last allocation events, one per line
python -m torch.cuda._memory_viz trace memory_snapshots/mem_snapshot_iter_2.pickle

# A standalone HTML page with the Active Memory Timeline, to copy to your laptop
python -m torch.cuda._memory_viz trace_plot memory_snapshots/mem_snapshot_iter_2.pickle -o trace.html

# The same for how allocations are packed into segments
python -m torch.cuda._memory_viz segment_plot memory_snapshots/mem_snapshot_iter_2.pickle -o segments.html
```

`_memory_viz` also has `memory`, `segments` and `compare` (what changed between two snapshots, for example `mem_snapshot_iter_1.pickle` and `mem_snapshot_iter_2.pickle`). These make flame graphs with `flamegraph.pl`, which they download from GitHub the first time.

**In Python**, to get numbers, for example to compare runs:

```python
import pickle
from collections import Counter

with open("memory_snapshots/mem_snapshot_iter_2.pickle", "rb") as f:
    snapshot = pickle.load(f)

GiB = 2**30
segments = snapshot["segments"]
print(f"reserved:  {sum(s['total_size'] for s in segments) / GiB:.2f} GiB")
print(f"allocated: {sum(s['allocated_size'] for s in segments) / GiB:.2f} GiB")

# Live tensors, grouped by the innermost GPT-NeoX line that allocated them
by_line = Counter()
for segment in segments:
    for block in segment["blocks"]:
        if block["state"] != "active_allocated":
            continue
        frames = [fr for fr in block.get("frames", []) if "megatron" in fr["filename"]]
        line = f"{frames[0]['filename']}:{frames[0]['line']} ({frames[0]['name']})" if frames else "<outside megatron/>"
        by_line[line] += block["size"]

for line, size in by_line.most_common(10):
    print(f"{size / GiB:8.2f} GiB  {line}")
```

### 4. Read a snapshot of a NeoX run

In the Active Memory Timeline of a training step, look for these shapes, and for the stack traces that go with them:

| What you see | What it usually is | Settings that change it |
|---|---|---|
| Wide bands that stay for the whole step | Parameters, gradients and optimizer states | `zero_optimization` (stage, optimizer offload), `precision`, `model_parallel_size`, `pipe_parallel_size` |
| A ramp that rises during the forward pass and falls during the backward pass, once per micro-batch | Activations saved for the backward pass | `checkpoint_activations` (and `checkpoint_num_layers`), `partition_activations`, `train_micro_batch_size_per_gpu` (with a larger `gradient_accumulation_steps` to keep the batch size), `seq_length` |
| A tall spike at the end of the forward pass | The output layer's logits and the loss, which scale with micro-batch size × sequence length × padded vocabulary size / model parallel size | `train_micro_batch_size_per_gpu`, `seq_length`, `model_parallel_size` |
| Reserved memory well above allocated memory, in `stats` or the Allocator State History | Fragmentation of the caching allocator | Try `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the environment of the training processes |

Hover over an allocation to see which line of `megatron/` made it, for example a layer's forward pass or the optimizer step.

To compare two settings, for example with and without `checkpoint_activations`, take a snapshot at the same iteration in each run, and compare their peaks in the Active Memory Timeline, or with the Python snippet above.

### Limitations

- **Only global rank 0 is profiled.** With pipeline parallelism, rank 0 is on the first stage. Other stages can use more or less memory: the last stage holds the output layer and the loss. To snapshot another rank, change the `torch.distributed.get_rank() == 0` check where `train_step` in [megatron/training.py](megatron/training.py) calls `save_snapshot`.
- **The history holds the last 100,000 allocation events.** In a large model, a step can have more, so the timeline may start partway through the history you want. Snapshots still hold every live allocation.
- **Snapshots are saved at the end of a step.** If the run runs out of memory before then, no snapshot is saved. Lower `train_micro_batch_size_per_gpu` or `seq_length` until the step fits, take snapshots, and see which allocations grow with the setting.
- **Memory outside PyTorch's allocator isn't shown**, such as NCCL's buffers and the CUDA context.
- **Snapshot files can be large**, since they hold a stack trace for every live allocation and every recorded allocation event.

## PyTorch profiler

The PyTorch profiler records the time of every operator and CUDA kernel, with input shapes, stack traces and memory allocated per operator.

1. Configure, with [configs/prof.yml](configs/prof.yml):

   ```yaml
   {
     "profile": true,
     "profile_step_start": 10,
     "profile_step_stop": 12,
   }
   ```

   Traces are saved to `tensorboard_dir`, which `configs/local_setup.yml` sets to `tensorboard`. `profile` needs `tensorboard_dir` to be set.

2. Run:

   ```bash
   python ./deepy.py train.py -d configs 125M.yml local_setup.yml prof.yml
   ```

3. Each rank writes one trace when iteration `profile_step_stop` starts, named `<hostname>_<pid>.<timestamp>.pt.trace.json`:

   ```bash
   ls tensorboard/*.pt.trace.json
   ```

4. View a trace by dragging it onto [Perfetto UI](https://ui.perfetto.dev) or `chrome://tracing`. Traces can be large: copy one rank's trace rather than all of them. The [TensorBoard profiler plugin](https://pytorch.org/tutorials/intermediate/tensorboard_profiler_tutorial.html) (`pip install torch-tb-profiler`, then `tensorboard --logdir tensorboard`) also reads these files, but PyTorch has deprecated it.

   ![torch-prof](images/pytorch_profiling.png)

## Nsight Systems

[Nsight Systems](https://developer.nvidia.com/nsight-systems) records a timeline of CUDA kernels (NCCL's included), memory copies and CUDA API calls, for every GPU and process.

1. Configure with `profile: true` and the profiling window, for example with [configs/prof.yml](configs/prof.yml). At iteration `profile_step_start`, NeoX calls `cudaProfilerStart`, and after iteration `profile_step_stop`, `cudaProfilerStop`.

2. Launch training under `nsys`, so that it records only between these two calls:

   ```bash
   nsys profile -s none -t nvtx,cuda -o <path/to/profiling/output> --force-overwrite true \
     --capture-range=cudaProfilerApi --capture-range-end=stop \
     python ./deepy.py train.py -d configs 125M.yml local_setup.yml prof.yml
   ```

   With `--capture-range-end=stop`, recording stops after `profile_step_stop`, but training continues. Use `--capture-range-end=stop-shutdown` to end the profiling session there instead.

3. Open `<path/to/profiling/output>.nsys-rep` in the Nsight Systems GUI, or print summary tables with:

   ```bash
   nsys stats <path/to/profiling/output>.nsys-rep
   ```

   ![nsight-prof](images/nsight_profiling.png)

With `pipe_parallel_size: 0`, NeoX marks the phases of each micro-batch with NVTX ranges named `Get batch`, `Forward pass`, `Backward pass` and `Optimizer step`, which appear above the CUDA kernels in the timeline. With pipeline parallelism (`pipe_parallel_size` of 1 or more), DeepSpeed's pipeline engine runs the step, and NeoX adds no ranges of its own.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| Error at startup: memory_profiling needs memory_profiling_path | Set `memory_profiling_path` to a directory. |
| Error at startup: profile needs tensorboard_dir | Set `tensorboard_dir`, as `configs/local_setup.yml` does. |
| Error at startup: profile (or memory_profiling) needs profile_step_stop to be greater than (or at least) profile_step_start | Make `profile_step_stop` greater than `profile_step_start` (or equal, with `memory_profiling` alone). |
| `Conf file ... has the following duplicate keys with previously loaded file` | Two config files set the same key, for example `prof.yml` and `memory_prof.yml` both set the profiling window. Keep the key in one file. |
| No `Saved CUDA memory snapshot` lines | The run ended, or crashed, before `profile_step_start`; or it resumed from a checkpoint past the window, which NeoX warns about at the start of training. |
| No PyTorch profiler trace | The trace is written when iteration `profile_step_stop` starts, so the run must get that far. On a run resumed from a checkpoint, see [Which iterations are profiled](#which-iterations-are-profiled). |
| Empty or missing Nsight Systems report | The run resumed from a checkpoint past `profile_step_start`, so `cudaProfilerStart` was never called. Start a fresh run. |
| The memory snapshot shows less memory than `nvidia-smi` | The CUDA context and NCCL's buffers are outside PyTorch's allocator. |
