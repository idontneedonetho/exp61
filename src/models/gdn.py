# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from .gdn_utils import FusedRMSNormSwishGate, RMSNorm, ShortConvolution
from .gdn_utils import ACT2FN
# simple_gla kernel not needed: the GDN recurrence output is used directly
from .gdn_ops import chunk_gated_delta_rule_ref, recurrent_gated_delta_rule_ref
try:
    from .gdn_ops.chunk import chunk_gated_delta_rule
    _HAVE_TRITON = True
except Exception:
    chunk_gated_delta_rule = None
    _HAVE_TRITON = False
import math 

if TYPE_CHECKING:
    from fla.models.utils import Cache

from .gdn_utils import l2_norm as l2_norm_fn

class GatedDeltaNet(nn.Module):
    def __init__(
        self,
        mode: str = 'chunk',
        hidden_size: int = 1024,
        expand_k: float = 0.75,
        expand_v: float = 1.5,
        num_heads: int = 9,
        num_kv_heads: Optional[int] = None,
        qk_norm: str = 'l2',
        conv_size: int = 4,
        conv_bias: bool = False,
        gate_fn: str = 'swish',
        elementwise_affine: Optional[bool] = True,
        norm_eps: float = 1e-5,
        gate_logit_normalizer: int = 16,
        fuse_norm: bool = True,
        layer_idx: int = None,
        use_mamba_gate: bool = True,
        use_mva: bool = False,
        use_residual: bool = False, # residual as in Mamba2,
        use_input_gate: bool = False,
        synesthesia_gate: bool = False,
    ) -> GatedDeltaNet:
        super().__init__()
        self.qk_norm = qk_norm
        assert self.qk_norm in ['l2', 'longhorn', 'softmax']

        self.use_mva = use_mva

        self.mode = mode
        self.hidden_size = hidden_size
        self.expand_k = expand_k
        self.expand_v = expand_v
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.conv_size = conv_size
        self.conv_bias = conv_bias
        self.use_short_conv = conv_size > 1

        self.key_dim = int(hidden_size * expand_k)
        self.value_dim = int(hidden_size * expand_v)
        self.key_dim_per_group = self.key_dim // self.num_kv_groups
        self.value_dim_per_group = self.value_dim // self.num_kv_groups
        self.layer_idx = layer_idx

        assert mode in ['chunk'], f"Not suppoerted mode `{mode}`."

        self.head_qk_dim = self.key_dim // num_heads
        self.head_v_dim = self.value_dim // num_heads

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)

        self.v_proj = nn.Linear(hidden_size, self.value_dim_per_group, bias=False)
        self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)

        self.q_conv1d = ShortConvolution(self.key_dim, conv_size, activation='silu' if self.qk_norm != 'softmax' else None)
        self.k_conv1d = ShortConvolution(self.key_dim_per_group, conv_size, activation='silu' if self.qk_norm != 'softmax' else None)
        self.v_conv1d = ShortConvolution(self.value_dim_per_group, conv_size, activation='silu')
        self.gk_proj = nn.Linear(hidden_size, self.num_heads, bias= not use_mamba_gate)
        self.b_proj = nn.Linear(hidden_size, self.num_heads, bias=True)

        if gate_fn == 'swish' and fuse_norm:
            self.g_norm_swish_gate = FusedRMSNormSwishGate(self.head_v_dim, elementwise_affine, norm_eps)
            self.fuse_norm_and_gate = True
        else:
            self.fuse_norm_and_gate = False
            self.g_norm = RMSNorm(hidden_size=self.head_v_dim, elementwise_affine=elementwise_affine, eps=norm_eps)
            self.gate_fn = ACT2FN[gate_fn]
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)
        self.gate_logit_normalizer = gate_logit_normalizer

        self.use_mamba_gate = use_mamba_gate
        if use_mamba_gate:
            A = torch.empty(self.num_heads, dtype=torch.float32).uniform_(0, 16)
            A_log = torch.log(A)
            self.A_log = nn.Parameter(A_log)
            self.A_log._no_weight_decay = True
            self.D = nn.Parameter(torch.ones(self.num_heads))
            self.D._no_weight_decay = True
            dt_min=0.001
            dt_max=0.1
            dt_init_floor=1e-4
            dt = torch.exp(
                torch.rand(self.num_heads) * (math.log(dt_max) - math.log(dt_min))
                + math.log(dt_min)
            )
            dt = torch.clamp(dt, min=dt_init_floor)
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            self.dt_bias = nn.Parameter(inv_dt)
            self.dt_bias._no_weight_decay = True

        self.use_residual = use_residual            
        if self.use_residual:
            self.D = nn.Parameter(torch.ones(self.num_heads))
            self.D._no_weight_decay = True
        self.use_input_gate = use_input_gate
        self.synesthesia_gate = synesthesia_gate
        if self.synesthesia_gate:
            # Causal domain/modality shift detector steering the GDN forget gate gk.
            self.syn_proj = nn.Linear(hidden_size, self.num_heads, bias=True)
            nn.init.zeros_(self.syn_proj.weight)
            nn.init.zeros_(self.syn_proj.bias)


    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        output_attentions: Optional[bool] = False,
        reset_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Cache]]:
        mode = 'fused_recurrent' if hidden_states.shape[1] == 1 else self.mode

        last_state = past_key_values[self.layer_idx] if use_cache else None
        conv_state_q = last_state[0] if use_cache else None
        conv_state_k = last_state[1] if use_cache else None
        conv_state_v = last_state[2] if use_cache else None
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        q = self.q_conv1d(q, attention_mask, conv_state_q)
        k = self.k_conv1d(k, attention_mask, conv_state_k)
        v = self.v_conv1d(v, attention_mask, conv_state_v)
        # dealing with left-padding
        if attention_mask is not None:
            v = v.mul_(attention_mask.unsqueeze(-1))

        gk = self.gk_proj(hidden_states).float()
        if self.synesthesia_gate and hidden_states.shape[1] > 1:
            h_delta = F.pad(hidden_states[:, 1:] - hidden_states[:, :-1], (0, 0, 1, 0), value=0.0)
            shift = F.softplus(self.syn_proj(h_delta).float())
            # Mamba gate applies -A*softplus(gk+dt_bias), so +shift increases forgetting on domain transitions.
            gk = gk + shift if self.use_mamba_gate else gk - shift
        if self.use_mamba_gate:
            gk = -self.A_log.float().exp() * F.softplus(gk + self.dt_bias)
        else:
            gk = F.logsigmoid(gk) / self.gate_logit_normalizer
        gk = gk.transpose(1, 2)

        beta = self.b_proj(hidden_states).float().sigmoid()
        beta = beta.transpose(1, 2)
        if reset_mask is None:
            reset_mask = getattr(self, "_reset_mask", None)
        if reset_mask is not None and reset_mask.shape[1] == hidden_states.shape[1]:
            rm = reset_mask.to(gk).unsqueeze(1)  # [B,1,L], 1 at doc starts
            gk = torch.where(rm > 0, torch.full_like(gk, -30.0), gk)  # wipe prior doc state; keep beta so new doc writes!
        q = rearrange(q, 'b l (h d) -> b h l d', h=self.num_heads)
        if self.num_kv_groups > 1:
            k, v = (repeat(x, 'b l (h d) -> b (h g) l d', h=self.num_kv_heads, g=self.num_kv_groups) for x in (k, v))
        else:
            k, v = (rearrange(x, 'b l (h d) -> b h l d', h=self.num_kv_heads) for x in (k, v))

        assert self.qk_norm is not None
        if self.qk_norm == 'l2':
            q = l2_norm_fn(q).to(v)
            k = l2_norm_fn(k).to(v)
        elif self.qk_norm == 'softmax':
            k = k.softmax(dim=-1).to(v)
            q = q.softmax(dim=-1).to(v)
        elif self.qk_norm == 'longhorn':            
            beta = beta / (1 + beta * (k * k).sum(-1))
        else:
            raise KeyError
        if self.use_input_gate:
            original_v_dtype = v.dtype
            v = (v * (1 - gk.float().exp())[..., None]).to(original_v_dtype)

        recurrent_state = last_state[-1] if use_cache else None

        if mode == 'chunk':
            if _HAVE_TRITON and q.is_cuda and os.environ.get("GDN_FORCE_REF", "0") != "1":
                o, recurrent_state = chunk_gated_delta_rule(q, k, v, beta, gk, initial_state=recurrent_state, output_final_state=use_cache)
            elif use_cache or recurrent_state is not None:
                o, recurrent_state = recurrent_gated_delta_rule_ref(
                    q, k, v, beta, gk,
                    initial_state=recurrent_state,
                    output_final_state=True,
                )
            else:
                BT = 64
                L0 = q.shape[-2]
                if L0 % BT != 0:
                    pad = BT - (L0 % BT)
                    q = F.pad(q, (0, 0, 0, pad))
                    k = F.pad(k, (0, 0, 0, pad))
                    v = F.pad(v, (0, 0, 0, pad))
                    beta = F.pad(beta, (0, pad))
                    gk = F.pad(gk, (0, pad))
                o, _w, _u = chunk_gated_delta_rule_ref(q, k, v, beta, gk, BT)
                o = o[..., :L0, :]
                recurrent_state = None
        elif mode == 'fused_recurrent':
            recurrent = recurrent_gated_delta_rule_ref(
                q, k, v, beta, gk,
                initial_state=recurrent_state,
                output_final_state=bool(use_cache),
            )
            if use_cache:
                o, recurrent_state = recurrent
            else:
                o = recurrent
        else:
            raise NotImplementedError(f"Not supported mode `{mode}`.")

        if past_key_values is not None:
            if self.use_short_conv:
                last_state = (conv_state_q, conv_state_k, conv_state_v, recurrent_state)
            else:
                last_state = (recurrent_state,)
            past_key_values.update(last_state, self.layer_idx, q.shape[2])

        if self.use_residual:
            o = o + self.D[None, :, None, None] * v
        o = rearrange(o, 'b h l d -> b l h d')

        g = self.g_proj(hidden_states)
        if self.fuse_norm_and_gate:
            g = rearrange(g, 'b l (h d) -> b l h d', h=self.num_heads)
            o = self.g_norm_swish_gate(o, g)
            o = rearrange(o, 'b l h d -> b l (h d)')
        else:
            o = rearrange(self.g_norm(o), 'b l h d -> b l (h d)')
            o = o * self.gate_fn(g)
        o = self.o_proj(o)

        return o, None, past_key_values

    def forward_cached(
        self,
        hidden_states: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        v0: Optional[torch.Tensor] = None,
        shared_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        state: Optional[dict] = None,
        reset_mask: Optional[torch.Tensor] = None,
    ):
        """Incremental GatedDeltaNet step (prefill L>=1, chunked stream L>1, or single-step L==1).
        Caches ShortConvolution states, recurrent delta-rule matrix state, and prev_hidden_state
        so synesthesia_gate produces exact domain-shift deltas even when L==1.
        """
        conv_q = None if state is None else state["conv_q"]
        conv_k = None if state is None else state["conv_k"]
        conv_v = None if state is None else state["conv_v"]
        recurrent_state = None if state is None else state["recurrent"]
        prev_h = None if state is None else state.get("prev_h")

        q, new_conv_q = self.q_conv1d.forward_cached(self.q_proj(hidden_states), conv_q)
        k, new_conv_k = self.k_conv1d.forward_cached(self.k_proj(hidden_states), conv_k)
        v, new_conv_v = self.v_conv1d.forward_cached(self.v_proj(hidden_states), conv_v)

        gk = self.gk_proj(hidden_states).float()
        if self.synesthesia_gate:
            # At stream start (prev_h is None), anchoring to hidden_states[:, :1] sets h_delta[:, 0] = 0,
            # matching F.pad(h[:, 1:] - h[:, :-1], (0, 0, 1, 0), value=0.0) in full-sequence forward().
            anchor = hidden_states[:, :1, :] if prev_h is None else prev_h.to(device=hidden_states.device, dtype=hidden_states.dtype)
            h_cat = torch.cat([anchor, hidden_states], dim=1)
            h_delta = h_cat[:, 1:] - h_cat[:, :-1]
            shift = F.softplus(self.syn_proj(h_delta).float())
            gk = gk + shift if self.use_mamba_gate else gk - shift
        new_prev_h = hidden_states[:, -1:, :].detach()

        if self.use_mamba_gate:
            gk = -self.A_log.float().exp() * F.softplus(gk + self.dt_bias)
        else:
            gk = F.logsigmoid(gk) / self.gate_logit_normalizer
        gk = gk.transpose(1, 2)

        beta = self.b_proj(hidden_states).float().sigmoid().transpose(1, 2)
        if reset_mask is None:
            reset_mask = getattr(self, "_reset_mask", None)
        if reset_mask is not None and reset_mask.shape[1] == hidden_states.shape[1]:
            rm = reset_mask.to(gk).unsqueeze(1)
            gk = torch.where(rm > 0, torch.full_like(gk, -30.0), gk)

        q = rearrange(q, 'b l (h d) -> b h l d', h=self.num_heads)
        if self.num_kv_groups > 1:
            k, v = (repeat(x, 'b l (h d) -> b (h g) l d', h=self.num_kv_heads, g=self.num_kv_groups) for x in (k, v))
        else:
            k, v = (rearrange(x, 'b l (h d) -> b h l d', h=self.num_kv_heads) for x in (k, v))

        if self.qk_norm == 'l2':
            q = l2_norm_fn(q).to(v)
            k = l2_norm_fn(k).to(v)
        elif self.qk_norm == 'softmax':
            k = k.softmax(dim=-1).to(v)
            q = q.softmax(dim=-1).to(v)
        elif self.qk_norm == 'longhorn':
            beta = beta / (1 + beta * (k * k).sum(-1))
        else:
            raise KeyError(self.qk_norm)

        if self.use_input_gate:
            orig_dtype = v.dtype
            v = (v * (1 - gk.float().exp())[..., None]).to(orig_dtype)

        if _HAVE_TRITON and q.is_cuda and q.shape[-2] >= 64 and os.environ.get("GDN_FORCE_REF", "0") != "1":
            o, new_recurrent = chunk_gated_delta_rule(
                q, k, v, beta, gk, initial_state=recurrent_state, output_final_state=True
            )
        else:
            o, new_recurrent = recurrent_gated_delta_rule_ref(
                q, k, v, beta, gk, initial_state=recurrent_state, output_final_state=True
            )
            o = o.to(v.dtype)

        if self.use_residual:
            o = o + self.D[None, :, None, None] * v
        o = rearrange(o, 'b h l d -> b l h d')

        g = self.g_proj(hidden_states)
        if self.fuse_norm_and_gate:
            g = rearrange(g, 'b l (h d) -> b l h d', h=self.num_heads)
            o = self.g_norm_swish_gate(o, g)
            o = rearrange(o, 'b l h d -> b l (h d)')
        else:
            o = rearrange(self.g_norm(o), 'b l h d -> b l (h d)')
            o = o * self.gate_fn(g)
        o = self.o_proj(o)

        new_state = {
            "conv_q": new_conv_q,
            "conv_k": new_conv_k,
            "conv_v": new_conv_v,
            "recurrent": new_recurrent.detach(),
            "prev_h": new_prev_h,
        }
        return o, v0, (None, None), new_state

    def init_state(self, batch_size: int) -> Tuple[torch.Tensor]:
        param = next(self.parameters())
        state = tuple()

        conv_history = max(0, self.conv_size - 1)
        state += (param.new_zeros(batch_size, self.key_dim, conv_history),
                        param.new_zeros(batch_size, self.key_dim_per_group, conv_history),
                        param.new_zeros(batch_size, self.value_dim_per_group, conv_history))
        state += (param.new_zeros(batch_size, self.num_heads, self.head_qk_dim, self.head_v_dim),)
        return state


    def state_size(self, **kwargs) -> int:
        state_size = self.key_dim * self.head_v_dim
        for module in self.children():
            if isinstance(module, ShortConvolution):
                state_size += module.state_size
        return state_size
