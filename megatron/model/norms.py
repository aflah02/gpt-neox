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

from functools import partial
import torch
import torch.nn.functional as F
from torch.nn import LayerNorm as LayerNorm


def get_norm(neox_args, norm_type=None, zero_centered_gamma=None):
    """Return the norm class (possibly a partial of it) and its epsilon.

    norm_type: the norm to build; defaults to the `norm` NeoXArg.
    zero_centered_gamma: store the learned scale as an offset from 1, initialized
        to 0, so the norm multiplies by (1 + weight). Defaults to the
        `zero_centered_gamma` NeoXArg; pass False for norms the flag does not
        cover (the Q/K norms).
    """
    norm_type = norm_type or neox_args.norm
    if zero_centered_gamma is None:
        zero_centered_gamma = neox_args.zero_centered_gamma
    if zero_centered_gamma and norm_type in ("non_parametric_layernorm", "scalenorm"):
        raise ValueError(
            f"zero_centered_gamma is not supported with norm {norm_type!r}, which "
            "has no per-channel scale"
        )
    kwargs = {}
    if norm_type == "rmsnorm":
        eps = neox_args.rms_norm_epsilon
        if neox_args.rmsnorm_fusion:
            from .fused_layer_norm import MixedFusedRMSNorm

            norm = MixedFusedRMSNorm
            if zero_centered_gamma:
                kwargs["apply_rmsnorm_1p"] = True
        else:
            norm = RMSNorm
            if zero_centered_gamma:
                kwargs["zero_centered_gamma"] = True
    elif norm_type == "layernorm":
        eps = neox_args.layernorm_epsilon
        if neox_args.layernorm_fusion:
            from .fused_layer_norm import MixedFusedLayerNorm

            norm = MixedFusedLayerNorm
            if zero_centered_gamma:
                kwargs["apply_layernorm_1p"] = True
        else:
            norm = LayerNorm1P if zero_centered_gamma else LayerNorm
            if not neox_args.use_bias_in_norms:
                kwargs["bias"] = False
    elif norm_type == "non_parametric_layernorm":
        eps = neox_args.layernorm_epsilon
        if neox_args.layernorm_fusion and norm_type == neox_args.norm:
            raise ValueError(
                f"neox_args.layernorm_fusion not supported for non_parametric_layernorm"
            )
        else:
            norm = NonParametricLayernorm
    elif norm_type == "scalenorm":
        eps = neox_args.scalenorm_epsilon
        norm = ScaleNorm
    elif norm_type == "te_rmsnorm":
        from .transformer_engine import TERMSNorm

        norm = TERMSNorm
        eps = neox_args.rms_norm_epsilon
        if zero_centered_gamma:
            kwargs["zero_centered_gamma"] = True
    elif norm_type == "te_layernorm":
        from .transformer_engine import TELayerNorm

        norm = TELayerNorm
        eps = neox_args.layernorm_epsilon
        if zero_centered_gamma:
            kwargs["zero_centered_gamma"] = True
    else:
        raise ValueError(f"norm {norm_type} not recognized")
    if kwargs:
        norm = partial(norm, **kwargs)
    return norm, eps


class RMSNorm(torch.nn.Module):
    def __init__(self, dim, p=-1.0, eps=1e-8, bias=False, zero_centered_gamma=False):
        """
            Root Mean Square Layer Normalization
        :param dim: model size
        :param p: partial RMSNorm, valid value [0, 1], default -1.0 (disabled)
        :param eps:  epsilon value, default 1e-8
        :param bias: whether use bias term for RMSNorm, disabled by
            default because RMSNorm doesn't enforce re-centering invariance.
        :param zero_centered_gamma: store the scale as an offset from 1,
            initialized to 0, and multiply by (1 + scale), as Gemma's RMSNorm does.
        """
        super(RMSNorm, self).__init__()

        self.eps = eps
        self.d = dim
        self.p = p
        self.bias = bias
        self.zero_centered_gamma = zero_centered_gamma

        init_scale = torch.zeros if zero_centered_gamma else torch.ones
        self.scale = torch.nn.Parameter(init_scale(dim))
        self.register_parameter("scale", self.scale)

        if self.bias:
            self.offset = torch.nn.Parameter(torch.zeros(dim))
            self.register_parameter("offset", self.offset)

    def forward(self, x):
        dtype = x.dtype
        if self.p >= 0.0 and self.p <= 1.0:
            partial_size = int(self.d * self.p)
            x, _ = torch.split(x, [partial_size, self.d - partial_size], dim=-1)

        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x_normed = x * torch.rsqrt(variance + self.eps)

        scale = self.scale + 1 if self.zero_centered_gamma else self.scale
        if self.bias:
            return scale * x_normed + self.offset

        return (scale * x_normed).to(dtype)


class LayerNorm1P(LayerNorm):
    """LayerNorm whose weight is stored as an offset from 1 and initialized to 0:
    y = (x - mean) / sqrt(var + eps) * (1 + weight) + bias.

    This is Nemotron's LayerNorm1P. Parameter names match `torch.nn.LayerNorm`.
    """

    def reset_parameters(self):
        super().reset_parameters()
        if self.elementwise_affine:
            torch.nn.init.zeros_(self.weight)

    def forward(self, x):
        weight = self.weight + 1 if self.weight is not None else None
        return F.layer_norm(x, self.normalized_shape, weight, self.bias, self.eps)


class ScaleNorm(torch.nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.g = torch.nn.Parameter(torch.ones(1))
        self.eps = eps

    def forward(self, x):
        n = torch.norm(x, dim=-1, keepdim=True).clamp(min=self.eps)
        return x / n * self.g


class NonParametricLayernorm(torch.nn.LayerNorm):
    def __init__(self, dim, eps=1e-5):
        # elementwise_affine=False already drops the bias; `bias=` needs torch>=2.1.
        super().__init__(normalized_shape=dim, eps=eps, elementwise_affine=False)
