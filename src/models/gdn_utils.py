"""Pure-torch reimplementation of the small flash-linear-attention utilities that the
vendored Gated-DeltaNet (NVlabs) Triton kernels and module import. Keeping them local keeps the
recurrent mixer self-contained and XPU-runnable without depending on the (incomplete-on-PyPI) fla package.
"""
import math
import functools
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["contiguous", "l2_norm", "RMSNorm", "FusedRMSNormSwishGate", "ShortConvolution", "ACT2FN"]


def contiguous(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        def _c(x):
            return x.contiguous() if (x is not None and torch.is_tensor(x)) else x
        return func(*[_c(a) for a in args], **{k: _c(v) for k, v in kwargs.items()})
    return wrapper


def l2_norm(x, eps: float = 1e-6, dim: int = -1):
    # matches fla.modules.l2norm.l2_norm: normalize along dim, eps-guarded
    return x * torch.rsqrt(x.pow(2).sum(dim, keepdim=True) + eps)


def _rms_norm_ref(x, weight, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-5, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size)) if elementwise_affine else None
    def forward(self, x):
        if self.weight is None:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class FusedRMSNormSwishGate(nn.Module):
    # norm(x) * silu(g)  (used as the output gate of the GDN block)
    def __init__(self, hidden_size, elementwise_affine: bool = True, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size)) if elementwise_affine else None
    def forward(self, x, g):
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        n = x * rms * (self.weight if self.weight is not None else 1.0)
        return n * F.silu(g)


ACT2FN = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "swish": nn.SiLU,
    "silu": nn.SiLU,
    "mish": nn.Mish,
    "tanh": nn.Tanh,
}


class ShortConvolution(nn.Module):
    # causal depthwise 1D conv along the sequence axis (Mamba-style local mixing)
    def __init__(self, dim: int, kernel_size: int = 4, bias: bool = False, activation=None):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.activation = activation
        self.activation_fn = ACT2FN[activation]() if (activation is not None and activation in ACT2FN) else None
        self.weight = nn.Parameter(torch.randn(dim, 1, kernel_size) * (1.0 / math.sqrt(kernel_size)))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None
        self.state_size = dim * (kernel_size - 1)
    def forward(self, x, mask=None, conv_state=None):
        # x: [B, L, D]; treat as [B, D, L]
        B, L, D = x.shape
        xs = x.transpose(1, 2)  # [B, D, L]
        if conv_state is not None:
            expected = self.kernel_size - 1
            if conv_state.shape != (B, D, expected):
                raise ValueError(
                    "invalid convolution state shape %s; expected %s"
                    % (tuple(conv_state.shape), (B, D, expected))
                )
            xs = torch.cat([conv_state.to(xs.dtype), xs], dim=2)
            with torch.no_grad():
                conv_state.copy_(xs[:, :, -expected:].to(conv_state.dtype))
        else:
            xs = F.pad(xs, (self.kernel_size - 1, 0, 0, 0))
        out = F.conv1d(xs, self.weight, self.bias, groups=D)  # [B, D, L]
        out = out.transpose(1, 2)  # [B, L, D]
        if mask is not None:
            out = out.masked_fill(mask.eq(0).unsqueeze(-1), 0.0)
        if self.activation_fn is not None:
            out = self.activation_fn(out)
        return out

    def forward_cached(self, x, state=None):
        # Functional incremental causal depthwise 1D conv: works for prefill (L>=1) and decode (L=1).
        B, L, D = x.shape
        xs = x.transpose(1, 2)  # [B, D, L]
        k_prev = self.kernel_size - 1
        if k_prev > 0:
            if state is None:
                pad = xs.new_zeros(B, D, k_prev)
            else:
                if state.shape != (B, D, k_prev):
                    raise ValueError(f"invalid convolution state shape {tuple(state.shape)}; expected {(B, D, k_prev)}")
                pad = state.to(device=xs.device, dtype=xs.dtype)
            xs = torch.cat([pad, xs], dim=2)
            new_state = xs[:, :, -k_prev:].detach()
        else:
            new_state = None
        out = F.conv1d(xs, self.weight, self.bias, groups=D).transpose(1, 2)
        if self.activation_fn is not None:
            out = self.activation_fn(out)
        return out, new_state
