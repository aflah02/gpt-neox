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

"""Few-shot and custom-task options of the lm_eval adapter, run through lm_eval itself."""

import dataclasses
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from eval_tasks.eval_adapter import EvalHarnessAdapter, TemplateLM

pytestmark = pytest.mark.cpu

TASK_DEFAULTS = {
    "neox_test_two_shot": 2,  # task default is 2-shot
    "neox_test_zero_shot": 0,  # task is fixed at 0-shot
    "neox_test_no_default": None,  # task sets no default
}


@pytest.fixture(scope="module")
def task_dir(tmp_path_factory):
    """Local multiple-choice tasks, so no download is needed."""
    root = tmp_path_factory.mktemp("lm_eval_tasks")
    splits = {"train": 12, "test": 3}
    for split, size in splits.items():
        with open(root / f"{split}.jsonl", "w") as f:
            for i in range(size):
                f.write(
                    json.dumps({"question": f"{split} question {i}", "answer": i % 2})
                )
                f.write("\n")
    for name, num_fewshot in TASK_DEFAULTS.items():
        lines = [
            f"task: {name}",
            "dataset_path: json",
            "dataset_kwargs:",
            "  data_files:",
            *[f"    {split}: {root / f'{split}.jsonl'}" for split in splits],
            "output_type: multiple_choice",
            "training_split: train",
            "fewshot_split: train",
            "test_split: test",
            'doc_to_text: "Q: {{question}}\\nA:"',
            "doc_to_target: answer",
            "doc_to_choice: ['yes', 'no']",
            "metric_list:",
            "  - metric: acc",
        ]
        if num_fewshot is not None:
            lines.append(f"num_fewshot: {num_fewshot}")
        (root / f"{name}.yaml").write_text("\n".join(lines) + "\n")
    return root


@dataclasses.dataclass
class Args:
    rank: int = 0


def run(task_dir, monkeypatch, **kwargs):
    """Runs the tasks and returns, per task, the number of few-shot examples in each prompt and the prompts."""
    monkeypatch.setattr(torch.distributed, "barrier", lambda *args, **kwargs: None)
    adapter = EvalHarnessAdapter.__new__(EvalHarnessAdapter)
    TemplateLM.__init__(adapter)
    adapter.model, adapter.neox_args = Mock(), Args()
    adapter.tokenizer = SimpleNamespace(
        eod_id=0, tokenize=lambda text: [ord(c) for c in text]
    )
    adapter.batch_size, adapter._device = 1, torch.device("cpu")
    adapter.is_local_main = adapter.is_main = True

    prompts = []

    def score(requests, disable_tqdm=False):
        prompts.extend(context for (context, _), *_ in requests)
        return [(0.0, False)] * len(requests)

    adapter._loglikelihood_tokens = score
    results = adapter.run_eval(eval_tasks=list(TASK_DEFAULTS), **kwargs)
    return results, prompts


@pytest.mark.parametrize("include_path", ["dir", "list"])
def test_task_defaults_and_custom_tasks(task_dir, monkeypatch, include_path):
    path = str(task_dir) if include_path == "dir" else [str(task_dir)]
    results, _ = run(task_dir, monkeypatch, include_path=path)
    assert set(results["results"]) == set(TASK_DEFAULTS)
    assert results["n-shot"] == {
        "neox_test_two_shot": 2,
        "neox_test_zero_shot": 0,
        "neox_test_no_default": 0,
    }


def test_num_fewshot_overrides_task_defaults(task_dir, monkeypatch):
    results, prompts = run(
        task_dir, monkeypatch, include_path=str(task_dir), num_fewshot=3
    )
    # The task fixed at 0-shot ignores the override
    assert results["n-shot"] == {
        "neox_test_two_shot": 3,
        "neox_test_zero_shot": 0,
        "neox_test_no_default": 3,
    }
    # 3 tasks x 3 test docs x 2 choices; the prompts really hold the examples
    assert len(prompts) == 18
    assert sorted(p.count("train question") for p in prompts) == [0] * 6 + [3] * 12


def test_fewshot_examples_are_reproducible(task_dir, monkeypatch):
    kwargs = dict(include_path=str(task_dir), num_fewshot=3)
    results, first = run(task_dir, monkeypatch, **kwargs)
    _, second = run(task_dir, monkeypatch, **kwargs)
    assert first == second
    assert results["config"]["fewshot_seed"] == 1234
