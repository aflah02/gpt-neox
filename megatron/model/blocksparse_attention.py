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

"""Local plus vertical-stride block-sparse causal attention.

This is the pattern of Phi-3-small's sparse layers (``_get_sparse_attn_mask`` in
its ``triton_flash_blocksparse_attn.py``). The sequence is cut into blocks of
``block_size`` tokens, and a query attends causally to a key when either

* the key's block is one of the query's ``num_local_blocks`` most recent blocks,
  its own block included, or
* the key's block lies on a vertical stripe:
  ``(kv_block + head_offset + 1) % vert_stride == 0``.

With ``homo_head_pattern`` every head uses offset 0. Otherwise head ``h`` uses
offset ``h * max(1, vert_stride // num_heads)``, where ``h`` and ``num_heads``
count every query head of the model, not only the heads of one tensor-parallel
rank.

Blocks are taken from absolute token positions, so a sequence whose length isn't
a multiple of ``block_size`` gets the mask that HF uses after it pads training
inputs on the right to a multiple of 64 (``pad_sequence_to_multiple_of_64``).
"""

import functools
import inspect
import warnings

import torch
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
except ImportError:  # torch < 2.5
    create_block_mask = flex_attention = None

FLEX_ATTENTION_AVAILABLE = flex_attention is not None
IMPLEMENTATIONS = ("auto", "flex", "sdpa")


def head_sliding_step(num_heads, vert_stride, homo_head_pattern):
    """How far each head's stripes are shifted, in blocks, from the previous head's."""
    if homo_head_pattern:
        return 0
    return max(1, vert_stride // num_heads)


def blocksparse_mask(
    q_pos, kv_pos, head_offset, block_size, num_local_blocks, vert_stride
):
    """Whether a query at ``q_pos`` attends to the key at ``kv_pos``.

    Works elementwise on broadcastable integer tensors (or ints), so the same
    function builds the dense mask and serves as FlexAttention's ``mask_mod``.
    """
    q_block = q_pos // block_size
    kv_block = kv_pos // block_size
    local = q_block - kv_block < num_local_blocks
    vertical = (kv_block + head_offset + 1) % vert_stride == 0
    return (q_pos >= kv_pos) & (local | vertical)


def blocksparse_attention_mask(
    q_len,
    kv_len,
    num_heads,
    block_size,
    num_local_blocks,
    vert_stride,
    head_step,
    head_start=0,
    device=None,
):
    """Dense boolean mask of shape ``[heads, q_len, kv_len]``, True where a query attends.

    The queries are the last ``q_len`` of the ``kv_len`` positions, as when decoding
    with a KV cache. ``heads`` is ``num_heads`` heads starting at global head
    ``head_start``, or 1 when ``head_step`` is 0 because every head shares the mask.
    """
    assert q_len <= kv_len, "queries must not outnumber keys"
    q_pos = torch.arange(kv_len - q_len, kv_len, device=device).view(1, -1, 1)
    kv_pos = torch.arange(kv_len, device=device).view(1, 1, -1)
    heads = 1 if head_step == 0 else num_heads
    head_offset = ((torch.arange(heads, device=device) + head_start) * head_step).view(
        -1, 1, 1
    )
    return blocksparse_mask(
        q_pos, kv_pos, head_offset, block_size, num_local_blocks, vert_stride
    )


@functools.lru_cache(maxsize=8)
def _cached_dense_mask(*args, device):
    return blocksparse_attention_mask(*args, device=device)


@functools.lru_cache(maxsize=8)
def _cached_block_mask(
    q_len,
    kv_len,
    num_heads,
    block_size,
    num_local_blocks,
    vert_stride,
    head_step,
    head_start,
    device,
):
    q_offset = kv_len - q_len

    def mask_mod(b, h, q_idx, kv_idx):
        return blocksparse_mask(
            q_idx + q_offset,
            kv_idx,
            (h + head_start) * head_step,
            block_size,
            num_local_blocks,
            vert_stride,
        )

    kwargs = {}
    if (
        device.type == "cuda"
        and "_compile" in inspect.signature(create_block_mask).parameters
    ):
        # Builds the block mask without materializing the full [H, Q, KV] mask.
        kwargs["_compile"] = True
    return create_block_mask(
        mask_mod,
        B=None,
        H=None if head_step == 0 else num_heads,
        Q_LEN=q_len,
        KV_LEN=kv_len,
        device=device,
        **kwargs,
    )


_compiled_flex_attention = None


def _flex_attention_for(device):
    # Uncompiled FlexAttention materializes the full score matrix, so compile it on
    # GPUs. On CPU it stays eager, which is only meant for tests and small inputs.
    global _compiled_flex_attention
    if device.type != "cuda":
        return flex_attention
    if _compiled_flex_attention is None:
        _compiled_flex_attention = torch.compile(flex_attention, dynamic=False)
    return _compiled_flex_attention


class BlockSparseAttention:
    """Block-sparse attention for the query heads of one tensor-parallel rank.

    Args:
        num_heads: query heads in the whole model, which set the stripe shift.
        head_start: global index of this rank's first query head.
        block_size, num_local_blocks, vert_stride, homo_head_pattern: the pattern.
        softmax_scale: factor applied to the query-key scores before the softmax.
    """

    def __init__(
        self,
        *,
        num_heads,
        head_start,
        block_size,
        num_local_blocks,
        vert_stride,
        homo_head_pattern,
        softmax_scale,
    ):
        if block_size < 1 or num_local_blocks < 1 or vert_stride < 1:
            raise ValueError(
                "blocksparse block_size, num_local_blocks and vert_stride must all be "
                f"at least 1, got {block_size}, {num_local_blocks}, {vert_stride}"
            )
        self.head_start = head_start
        self.block_size = block_size
        self.num_local_blocks = num_local_blocks
        self.vert_stride = vert_stride
        self.head_step = head_sliding_step(num_heads, vert_stride, homo_head_pattern)
        self.softmax_scale = softmax_scale
        if not FLEX_ATTENTION_AVAILABLE:
            warnings.warn(
                "FlexAttention needs torch>=2.5; blocksparse attention will fall back "
                "to dense SDPA with an explicit mask, whose memory grows with the "
                "square of the sequence length."
            )

    def _pattern(self, q_len, kv_len, num_heads):
        return (
            q_len,
            kv_len,
            num_heads,
            self.block_size,
            self.num_local_blocks,
            self.vert_stride,
            self.head_step,
            self.head_start,
        )

    def dense_mask(self, q_len, kv_len, num_heads, device):
        """The mask that :meth:`__call__` applies, as ``[heads or 1, q_len, kv_len]``."""
        return _cached_dense_mask(
            *self._pattern(q_len, kv_len, num_heads), device=torch.device(device)
        )

    def __call__(self, query, key, value, impl="auto"):
        """Attention over ``query`` ``[b, hq, sq, d]`` and ``key``/``value`` ``[b, hkv, sk, d]``.

        ``hq`` must be a multiple of ``hkv`` (GQA). Returns ``[b, hq, sq, d]``. With
        ``impl="auto"``, CUDA inputs with as many queries as keys use FlexAttention
        and everything else, such as CPU inputs or decoding with a KV cache, uses
        SDPA with the dense mask.
        """
        assert impl in IMPLEMENTATIONS, f"unknown blocksparse implementation {impl!r}"
        num_heads, q_len = query.size(1), query.size(2)
        num_kv_heads, kv_len = key.size(1), key.size(2)
        assert (
            num_heads % num_kv_heads == 0
        ), "query heads must be a multiple of KV heads"
        if impl == "auto":
            use_flex = FLEX_ATTENTION_AVAILABLE and query.is_cuda and q_len == kv_len
            impl = "flex" if use_flex else "sdpa"

        if impl == "flex":
            assert FLEX_ATTENTION_AVAILABLE, "FlexAttention needs torch>=2.5"
            block_mask = _cached_block_mask(
                *self._pattern(q_len, kv_len, num_heads), query.device
            )
            return _flex_attention_for(query.device)(
                query,
                key,
                value,
                block_mask=block_mask,
                scale=self.softmax_scale,
                enable_gqa=num_heads != num_kv_heads,
            )

        if num_heads != num_kv_heads:
            repeats = num_heads // num_kv_heads
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=self.dense_mask(q_len, kv_len, num_heads, query.device),
            scale=self.softmax_scale,
        )
