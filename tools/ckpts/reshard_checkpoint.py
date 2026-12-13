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

"""Reshard a NeoX checkpoint to another tensor-, pipeline- and data-parallel
layout, optimizer state included. Runs on the CPU.

    python tools/ckpts/reshard_checkpoint.py \\
        --input_dir checkpoints/global_step10000 \\
        --output_dir checkpoints_tp1_pp2/global_step10000 \\
        --model_parallel_size 1 --pipe_parallel_size 2

Then resume with the new layout in the config, `load` pointing at the output
folder's parent, and `"checkpoint": {"load_universal": true}`. Any data-parallel
size works. See tools/ckpts/README.md.
"""

import argparse
import os
import sys

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), os.path.pardir, os.path.pardir)
    )
)
from megatron.resharding_converter import reshard_checkpoint


def parse_args(args=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--input_dir",
        required=True,
        help="Checkpoint to reshard: a global_step* folder saved by NeoX.",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Empty folder for the resharded checkpoint, e.g. new_root/global_step10000. "
        "A latest_universal file pointing at it is written next to it.",
    )
    parser.add_argument("--model_parallel_size", type=int, required=True)
    parser.add_argument(
        "--pipe_parallel_size",
        type=int,
        required=True,
        help="0 for the sequential model, 1 or more for the pipeline engine.",
    )
    parser.add_argument(
        "--data_parallel_size",
        type=int,
        default=None,
        help="Only recorded in the checkpoint; any size can load it. "
        "Defaults to the original size.",
    )
    parser.add_argument(
        "--make_vocab_size_divisible_by",
        type=int,
        default=None,
        help="Value the new config uses. Defaults to one that keeps the padded "
        "vocabulary size (padding rows are part of the softmax); the script says "
        "which value to put in the new config.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Processes that gather the optimizer shards.",
    )
    return parser.parse_args(args)


def main(args=None):
    args = parse_args(args)
    try:
        reshard_checkpoint(
            checkpoint_dir=args.input_dir,
            output_dir=args.output_dir,
            model_parallel_size=args.model_parallel_size,
            pipe_parallel_size=args.pipe_parallel_size,
            data_parallel_size=args.data_parallel_size,
            make_vocab_size_divisible_by=args.make_vocab_size_divisible_by,
            num_workers=args.num_workers,
        )
    except ValueError as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
