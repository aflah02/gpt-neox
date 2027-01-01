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


import math

import pytest
import torch
from transformers import LlamaConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from megatron.model.positional_embeddings import RotaryEmbedding


@pytest.mark.cpu
@pytest.mark.parametrize(
    "rope_scaling",
    [
        {"rope_type": "linear", "factor": 4.0},
        {
            "rope_type": "llama3",
            "factor": 32.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        },
    ],
)
def test_rope_scaling_matches_hf(rope_scaling):
    config = LlamaConfig(
        hidden_size=2048,
        num_attention_heads=32,
        rope_theta=500000.0,
        max_position_embeddings=131072,
        rope_scaling=rope_scaling,
    )
    hf_inv_freq, attention_factor = ROPE_INIT_FUNCTIONS[rope_scaling["rope_type"]](
        config, "cpu"
    )
    rotary = RotaryEmbedding(
        64, 16, base=500000, precision=torch.float32, rope_scaling=rope_scaling
    )
    assert attention_factor == 1.0
    torch.testing.assert_close(rotary.inv_freq, hf_inv_freq)


YARN_CASES = [
    # Qwen 2.5-style YaRN
    (
        {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768},
        128,
        1_000_000,
    ),
    # Explicit attention factor and betas
    (
        {
            "rope_type": "yarn",
            "factor": 16.0,
            "original_max_position_embeddings": 4096,
            "attention_factor": 0.8,
            "beta_fast": 16,
            "beta_slow": 2,
        },
        64,
        10_000,
    ),
    # DeepSeek-style mscale / mscale_all_dim
    (
        {
            "rope_type": "yarn",
            "factor": 40.0,
            "original_max_position_embeddings": 4096,
            "mscale": 0.707,
            "mscale_all_dim": 1.0,
            "beta_fast": 32,
            "beta_slow": 1,
        },
        64,
        10_000,
    ),
]


def _yarn_hf_config(rope_scaling, head_dim, base):
    # HF 4.51 takes YaRN's factor from max_position_embeddings /
    # original_max_position_embeddings, so keep the two consistent
    return LlamaConfig(
        hidden_size=head_dim * 8,
        num_attention_heads=8,
        rope_theta=float(base),
        max_position_embeddings=int(
            rope_scaling["factor"] * rope_scaling["original_max_position_embeddings"]
        ),
        rope_scaling=rope_scaling,
    )


@pytest.mark.cpu
@pytest.mark.parametrize("rope_scaling,head_dim,base", YARN_CASES)
def test_yarn_inv_freq_matches_hf(rope_scaling, head_dim, base):
    config = _yarn_hf_config(rope_scaling, head_dim, base)
    hf_inv_freq, hf_attention_factor = ROPE_INIT_FUNCTIONS["yarn"](config, "cpu")
    rotary = RotaryEmbedding(
        head_dim, 16, base=base, precision=torch.float32, rope_scaling=rope_scaling
    )
    torch.testing.assert_close(rotary.inv_freq, hf_inv_freq)
    assert rotary.attention_factor == pytest.approx(hf_attention_factor)
    assert rotary.attention_factor != 1.0


@pytest.mark.cpu
@pytest.mark.parametrize("rope_scaling,head_dim,base", YARN_CASES)
def test_yarn_cos_sin_match_hf(rope_scaling, head_dim, base):
    # HF multiplies cos and sin by the attention factor, and so must NeoX
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    seq_len = 64
    config = _yarn_hf_config(rope_scaling, head_dim, base)
    hf_rotary = LlamaRotaryEmbedding(config)
    x = torch.zeros(1, seq_len, head_dim)
    hf_cos, hf_sin = hf_rotary(x, torch.arange(seq_len)[None])
    rotary = RotaryEmbedding(
        head_dim,
        seq_len,
        base=base,
        precision=torch.float32,
        rope_scaling=rope_scaling,
    )
    cos, sin = rotary(x, seq_dim=1)
    torch.testing.assert_close(cos[:, 0, 0, :], hf_cos[0])
    torch.testing.assert_close(sin[:, 0, 0, :], hf_sin[0])


@pytest.mark.cpu
def test_yarn_without_truncation_uses_exact_ramp_ends():
    # gpt-oss sets "truncate": false, so the ramp's ends are not rounded to integers
    rope_scaling = {
        "rope_type": "yarn",
        "factor": 32.0,
        "original_max_position_embeddings": 4096,
        "truncate": False,
    }
    dim, base = 64, 150_000
    rotary = RotaryEmbedding(
        dim, 16, base=base, precision=torch.float32, rope_scaling=rope_scaling
    )

    def correction_dim(num_rotations):
        return (
            dim * math.log(4096 / (num_rotations * 2 * math.pi)) / (2 * math.log(base))
        )

    low, high = correction_dim(32), correction_dim(1)
    ramp = ((torch.arange(dim // 2) - low) / (high - low)).clamp(0, 1)
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    expected = inv_freq / 32.0 * ramp + inv_freq * (1 - ramp)
    torch.testing.assert_close(rotary.inv_freq, expected)

    truncated = RotaryEmbedding(
        dim,
        16,
        base=base,
        precision=torch.float32,
        rope_scaling={**rope_scaling, "truncate": True},
    )
    assert not torch.allclose(truncated.inv_freq, rotary.inv_freq)


@pytest.mark.cpu
def test_yarn_needs_original_max_position_embeddings():
    with pytest.raises(ValueError, match="original_max_position_embeddings"):
        RotaryEmbedding(
            64,
            16,
            precision=torch.float32,
            rope_scaling={"rope_type": "yarn", "factor": 4.0},
        )


@pytest.mark.cpu
def test_yarn_attention_factor_rejected_for_transformer_engine_angles():
    rotary = RotaryEmbedding(
        64,
        16,
        precision=torch.float32,
        rope_scaling={
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 4096,
        },
    )
    with pytest.raises(ValueError, match="Transformer Engine"):
        rotary.get_emb()
