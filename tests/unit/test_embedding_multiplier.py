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

"""embedding_multiplier and embedding_multiplier_dtype_rounding: the token embeddings are
multiplied by a constant, optionally rounded to their dtype first as HF Gemma does."""

import math

import pytest
import torch

from megatron import mpu
from megatron.model.word_embeddings import Embedding
from megatron.neox_arguments import NeoXArgs

pytestmark = pytest.mark.cpu

SEQ = 6
VOCAB = 64
HIDDEN = 48
HEADS = 4


def _args(**overrides):
    kwargs = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        seq_length=SEQ,
        max_position_embeddings=SEQ,
        pos_emb="rotary",
    )
    kwargs.update(overrides)
    return NeoXArgs(**kwargs)


def _embedding(monkeypatch, args, seed=0):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    torch.manual_seed(seed)
    embedding = Embedding(
        args,
        args.hidden_size,
        VOCAB,
        SEQ,
        embedding_dropout_prob=0.0,
        init_method=torch.nn.init.normal_,
    )
    return embedding.eval()


def _inputs(batch=2):
    torch.manual_seed(1)
    input_ids = torch.randint(VOCAB, (batch, SEQ))
    position_ids = torch.arange(SEQ).expand(batch, SEQ)
    return input_ids, position_ids


@pytest.mark.parametrize("multiplier", [1.0, 12.0], ids=["default", "scaled"])
@torch.no_grad()
def test_scales_token_embeddings_only(monkeypatch, multiplier):
    # Learned position embeddings, so scaling them too would show up
    embedding = _embedding(
        monkeypatch, _args(pos_emb="learned", embedding_multiplier=multiplier)
    )
    weight = embedding.word_embeddings.weight.clone()
    input_ids, position_ids = _inputs()
    expected = embedding.word_embeddings(
        input_ids
    ) * multiplier + embedding.position_embeddings(position_ids)
    torch.testing.assert_close(
        embedding(input_ids, position_ids), expected, rtol=0, atol=0
    )
    # The embedding weights, which a tied output layer reuses, are not scaled
    torch.testing.assert_close(embedding.word_embeddings.weight, weight, rtol=0, atol=0)


@torch.no_grad()
def test_composes_with_mup_embedding_mult(monkeypatch):
    embedding = _embedding(
        monkeypatch,
        _args(
            parameterization="mup",
            mup_base_hidden_size=16,
            mup_embedding_mult=4.0,
            embedding_multiplier=0.5,
        ),
    )
    input_ids, position_ids = _inputs()
    expected = embedding.word_embeddings(input_ids) * 0.5 * 4.0
    torch.testing.assert_close(
        embedding(input_ids, position_ids), expected, rtol=0, atol=0
    )


def _first_layer_input(model, input_ids):
    """The hidden states an HF decoder model passes to its first layer."""
    captured = {}

    def hook(module, args, kwargs):
        captured["hidden"] = args[0] if args else kwargs["hidden_states"]

    handle = model.layers[0].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        model(input_ids=input_ids)
    finally:
        handle.remove()
    return captured["hidden"]


def _hf_model(model_cls, config, embedding, dtype):
    config._attn_implementation = "eager"
    model = model_cls(config).eval().to(dtype)
    model.embed_tokens.weight.copy_(embedding.word_embeddings.weight)
    return model


@pytest.mark.parametrize(
    "precision,dtype",
    [("fp32", torch.float32), ("bfloat16", torch.bfloat16)],
    ids=["fp32", "bf16"],
)
@torch.no_grad()
def test_matches_hf_granite(monkeypatch, precision, dtype):
    granite = pytest.importorskip(
        "transformers.models.granite.modeling_granite",
        reason="Granite needs transformers>=4.45",
    )
    from transformers import GraniteConfig

    embedding = _embedding(
        monkeypatch, _args(precision=precision, embedding_multiplier=12.0)
    )
    config = GraniteConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=2 * HIDDEN,
        num_hidden_layers=1,
        num_attention_heads=HEADS,
        max_position_embeddings=SEQ,
        embedding_multiplier=12.0,
    )
    model = _hf_model(granite.GraniteModel, config, embedding, dtype)
    input_ids, position_ids = _inputs()
    torch.testing.assert_close(
        embedding(input_ids, position_ids),
        _first_layer_input(model, input_ids),
        rtol=0,
        atol=0,
    )


@torch.no_grad()
def test_rounding_matches_hf_gemma_in_bf16(monkeypatch):
    gemma = pytest.importorskip("transformers.models.gemma.modeling_gemma")
    from transformers import GemmaConfig

    # sqrt(48) = 6.9282 rounds to 6.9375 in bf16
    multiplier = math.sqrt(HIDDEN)
    assert torch.tensor(multiplier, dtype=torch.bfloat16).item() != multiplier
    config = GemmaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=2 * HIDDEN,
        num_hidden_layers=1,
        num_attention_heads=HEADS,
        num_key_value_heads=1,
        head_dim=HIDDEN // HEADS,
        max_position_embeddings=SEQ,
    )
    input_ids, position_ids = _inputs()
    rounded, exact = (
        _embedding(
            monkeypatch,
            _args(
                precision="bfloat16",
                embedding_multiplier=multiplier,
                embedding_multiplier_dtype_rounding=rounding,
            ),
        )
        for rounding in (True, False)
    )
    model = _hf_model(gemma.GemmaModel, config, rounded, torch.bfloat16)
    expected = _first_layer_input(model, input_ids)

    torch.testing.assert_close(
        rounded(input_ids, position_ids), expected, rtol=0, atol=0
    )
    # Without the rounding, the exact multiplier gives different bf16 embeddings
    assert not torch.equal(exact(input_ids, position_ids), expected)


@torch.no_grad()
def test_rounding_has_no_effect_in_fp32(monkeypatch):
    input_ids, position_ids = _inputs()
    rounded, exact = (
        _embedding(
            monkeypatch,
            _args(
                embedding_multiplier=math.sqrt(HIDDEN),
                embedding_multiplier_dtype_rounding=rounding,
            ),
        )
        for rounding in (True, False)
    )
    torch.testing.assert_close(
        rounded(input_ids, position_ids),
        exact(input_ids, position_ids),
        rtol=0,
        atol=0,
    )
