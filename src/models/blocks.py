import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_sliding_mask(L, window, device):
    idx = torch.arange(L, device=device)
    diff = idx[:, None] - idx[None, :]
    return (diff >= 0) & (diff < window)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class CausalCanonConv(nn.Module):
    """Strictly causal depthwise 1D short-range mixing conv (Allen-Zhu Canon / DeepSeek Engram)."""

    def __init__(self, dim, kernel_size=4):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv1d(dim, dim, kernel_size=self.kernel_size, groups=dim, padding=0, bias=False)
        nn.init.normal_(self.conv.weight, std=0.01)

    def forward(self, x):
        y = x.transpose(1, 2)
        if self.kernel_size > 1:
            y = F.pad(y, (self.kernel_size - 1, 0))
        return self.conv(y).transpose(1, 2)

    def forward_cached(self, x, state=None):
        y = x.transpose(1, 2)
        if self.kernel_size <= 1:
            return self.conv(y).transpose(1, 2), None
        k_prev = self.kernel_size - 1
        if state is None:
            pad = torch.zeros(y.size(0), y.size(1), k_prev, device=y.device, dtype=y.dtype)
        else:
            pad = state.to(device=y.device, dtype=y.dtype)
        cat = torch.cat([pad, y], dim=-1)
        new_state = cat[..., -k_prev:].detach()
        return self.conv(cat).transpose(1, 2), new_state


class GatedCanonMixer(nn.Module):
    """O(L) strictly causal gated short-convolution sequence mixer ('C' block in Alloy C/R/A)."""

    def __init__(self, dim, kernel_size=4):
        super().__init__()
        self.in_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.canon = CausalCanonConv(dim, kernel_size=kernel_size)
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.normal_(self.in_proj.weight, std=0.02)
        nn.init.normal_(self.proj.weight, std=0.01)

    def forward(self, x):
        u, g = self.in_proj(x).chunk(2, dim=-1)
        return self.proj(F.silu(g) * self.canon(u))

    def forward_cached(self, x, cos=None, sin=None, v0=None, shared_kv=None, state=None):
        u, g = self.in_proj(x).chunk(2, dim=-1)
        c_out, new_state = self.canon.forward_cached(u, state)
        return self.proj(F.silu(g) * c_out), v0, (None, None), new_state


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def build_rope(L, head_dim, base, device, dtype, offset=0):
    inv = base ** (-torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    t = torch.arange(offset, offset + L, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    cos, sin = freqs.cos(), freqs.sin()
    cos = torch.cat([cos, cos], dim=-1).to(dtype)
    sin = torch.cat([sin, sin], dim=-1).to(dtype)
    return cos, sin


def apply_rope(x, cos, sin):
    return x * cos[None, None] + rotate_half(x) * sin[None, None]


def feature_map(x, name):
    if name == "elu":
        return F.elu(x) + 1.0
    if name == "retention":
        return (1.0 + x) * torch.exp(-x)
    if name == "soft":
        return x
    raise ValueError("unknown feature " + str(name))


class SwiGLU(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        f = int(dim * mult)
        f = (f + 7) // 8 * 8
        self.w1 = nn.Linear(dim, f, bias=False)
        self.w2 = nn.Linear(f, dim, bias=False)
        self.w3 = nn.Linear(dim, f, bias=False)
        nn.init.normal_(self.w1.weight, std=0.02)
        nn.init.normal_(self.w3.weight, std=0.02)
        nn.init.normal_(self.w2.weight, std=0.01)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class FullAttention(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads=None, window=None, rope_base=10000,
                 qk_norm=False, nope=False, attn_gate=False, value_residual=False, layer_idx=0):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv_heads or n_heads
        assert dim % n_heads == 0
        self.head_dim = dim // self.n_heads
        self.window = window
        self.rope_base = rope_base
        D = self.n_heads * self.head_dim
        self.qkv = nn.Linear(dim, D + 2 * self.n_kv * self.head_dim, bias=False)
        self.proj = nn.Linear(D, dim, bias=False)
        self.qk_norm = qk_norm
        self.nope = nope
        self.attn_gate = attn_gate
        self.value_residual = value_residual and (layer_idx or 0) > 0
        self.accepts_v0 = value_residual
        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        if attn_gate:
            self.w_gate = nn.Linear(dim, D, bias=False)
            nn.init.normal_(self.w_gate.weight, std=0.02)
        if self.value_residual:
            self.v_lamb = nn.Parameter(torch.zeros(1, self.n_kv, 1, 1))
        nn.init.normal_(self.qkv.weight, std=0.02)
        nn.init.normal_(self.proj.weight, std=0.01)

    def forward(self, x, cos, sin, v0=None):
        B, L, _ = x.shape
        qkv = self.qkv(x)
        ho = self.n_heads * self.head_dim
        q = qkv[..., :ho].view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = qkv[..., ho:ho + self.n_kv * self.head_dim].view(B, L, self.n_kv, self.head_dim).transpose(1, 2)
        v = qkv[..., ho + self.n_kv * self.head_dim:].view(B, L, self.n_kv, self.head_dim).transpose(1, 2)
        v_first = v if v0 is None else v0
        if self.value_residual and v0 is not None:
            alpha = torch.sigmoid(self.v_lamb).to(v.dtype)
            v = alpha * v + (1.0 - alpha) * v0.to(v.dtype)
        if self.qk_norm:
            q = self.q_norm(q); k = self.k_norm(k)
        if not self.nope:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        if self.n_kv != self.n_heads:
            r = self.n_heads // self.n_kv
            k = k.repeat_interleave(r, dim=1)
            v = v.repeat_interleave(r, dim=1)
        doc_mask = getattr(self, "_doc_mask", None)
        if doc_mask is not None and doc_mask.shape[-1] == L:
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=doc_mask.to(q.device), is_causal=False)
        elif torch.onnx.is_in_onnx_export() and self.window is not None:
            idx_p = torch.arange(L, device=q.device)
            diff_p = idx_p[:, None] - idx_p[None, :]
            wmask = (diff_p >= 0) & (diff_p < self.window)
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=wmask, is_causal=False)
        elif self.window is not None and L > self.window:
            mask = getattr(self, "_win_mask", None)
            if mask is None or mask.size(0) < L or mask.device != q.device:
                mask = causal_sliding_mask(L, self.window, q.device)
                self._win_mask = mask
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:L, :L], is_causal=False)
        else:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_flat = attn.transpose(1, 2).reshape(B, L, -1)
        if self.attn_gate:
            attn_flat = attn_flat * torch.sigmoid(self.w_gate(x))
        out = self.proj(attn_flat)
        if self.accepts_v0:
            return out, v_first
        return out

    def forward_cached(self, x, cos, sin, v0=None, shared_kv=None, kv_cache=None, doc_ids=None):
        """Incremental KV-cached FullAttention (prefill L>=1, chunked stream L>1, or decode L=1)."""
        B, L, _ = x.shape
        qkv = self.qkv(x)
        ho = self.n_heads * self.head_dim
        q = qkv[..., :ho].view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = qkv[..., ho:ho + self.n_kv * self.head_dim].view(B, L, self.n_kv, self.head_dim).transpose(1, 2)
        v = qkv[..., ho + self.n_kv * self.head_dim:].view(B, L, self.n_kv, self.head_dim).transpose(1, 2)
        v_first = v if v0 is None else v0
        if self.value_residual and v0 is not None:
            alpha = torch.sigmoid(self.v_lamb).to(v.dtype)
            v = alpha * v + (1.0 - alpha) * v0.to(v.dtype)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if not self.nope:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        past_len = 0 if kv_cache is None else kv_cache[0].size(2)
        if kv_cache is not None:
            k_all = torch.cat([kv_cache[0], k], dim=2)
            v_all = torch.cat([kv_cache[1], v], dim=2)
            prev_docs = kv_cache[2] if len(kv_cache) > 2 else None
            doc_all = torch.cat([prev_docs, doc_ids], dim=1) if (doc_ids is not None and prev_docs is not None) else None
        else:
            k_all, v_all, doc_all = k, v, doc_ids

        if L == 1:
            if self.window is not None and k_all.size(2) > self.window:
                k_all = k_all[:, :, -self.window:, :]
                v_all = v_all[:, :, -self.window:, :]
                if doc_all is not None:
                    doc_all = doc_all[:, -self.window:]
            if self.n_kv != self.n_heads:
                r = self.n_heads // self.n_kv
                k_att = k_all.repeat_interleave(r, dim=1)
                v_att = v_all.repeat_interleave(r, dim=1)
            else:
                k_att, v_att = k_all, v_all
            if doc_all is not None and bool((doc_all != doc_all[:, -1:]).any()):
                dmask = (doc_all[:, None, None, :] == doc_all[:, -1:, None, None])
                attn = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=dmask, is_causal=False)
            else:
                attn = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False)
        else:
            if self.n_kv != self.n_heads:
                r = self.n_heads // self.n_kv
                k_att = k_all.repeat_interleave(r, dim=1)
                v_att = v_all.repeat_interleave(r, dim=1)
            else:
                k_att, v_att = k_all, v_all
            K_len = k_all.size(2)
            if past_len == 0 and self.window is None and doc_all is None:
                attn = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=True)
            else:
                q_pos = torch.arange(past_len, K_len, device=q.device)[:, None]
                k_pos = torch.arange(K_len, device=q.device)[None, :]
                diff = q_pos - k_pos
                cmask = (diff >= 0) if self.window is None else ((diff >= 0) & (diff < self.window))
                if doc_all is not None:
                    q_doc = doc_all[:, past_len:]
                    cmask = (cmask.unsqueeze(0).unsqueeze(0) & (q_doc[:, None, :, None] == doc_all[:, None, None, :])) | (diff == 0).unsqueeze(0).unsqueeze(0)
                attn = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=cmask, is_causal=False)
            if self.window is not None and k_all.size(2) > self.window:
                k_all = k_all[:, :, -self.window:, :]
                v_all = v_all[:, :, -self.window:, :]
                if doc_all is not None:
                    doc_all = doc_all[:, -self.window:]

        if doc_all is not None and B == 1 and self.window is None and bool((doc_all[0] < doc_all[0, -1]).any()):
            keep = doc_all[0] == doc_all[0, -1]
            k_all = k_all[:, :, keep, :]
            v_all = v_all[:, :, keep, :]
            doc_all = doc_all[:, keep]

        new_cache = (k_all.detach(), v_all.detach(), doc_all.detach()) if doc_all is not None else (k_all.detach(), v_all.detach())
        attn_flat = attn.transpose(1, 2).reshape(B, L, -1)
        if self.attn_gate:
            attn_flat = attn_flat * torch.sigmoid(self.w_gate(x))
        return self.proj(attn_flat), (v_first if self.accepts_v0 else v0), (None, None), new_cache


class MLAAttention(nn.Module):
    """Multi-Head Latent Attention (DeepSeek/Kimi low-rank KV) + CLA KV Sharing + Sigmoid Gate + Value-Residual."""

    def __init__(
        self,
        dim,
        n_heads,
        kv_lora_rank=256,
        qk_nope_dim=64,
        qk_rope_dim=32,
        v_head_dim=96,
        window=None,
        rope_base=500000,
        qk_norm=True,
        nope=False,
        attn_gate=True,
        value_residual=True,
        share_kv_from_prev=False,
        layer_idx=0,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_dim = qk_nope_dim
        self.qk_rope_dim = qk_rope_dim
        self.qk_dim = qk_nope_dim + qk_rope_dim
        self.v_head_dim = v_head_dim
        self.rope_dim = qk_rope_dim
        self.window = window
        self.rope_base = rope_base
        self.qk_norm = qk_norm
        self.nope = nope
        self.attn_gate = attn_gate
        self.value_residual = value_residual and (layer_idx or 0) > 0
        self.share_kv_from_prev = bool(share_kv_from_prev) and (layer_idx or 0) > 0
        self.accepts_v0 = True
        self.accepts_shared_kv = True

        self.wq = nn.Linear(dim, n_heads * self.qk_dim, bias=False)
        if not self.share_kv_from_prev:
            self.wdkv = nn.Linear(dim, kv_lora_rank + qk_rope_dim, bias=False)
            self.kv_norm = RMSNorm(kv_lora_rank)
            nn.init.normal_(self.wdkv.weight, std=0.02)
        self.wukv = nn.Linear(kv_lora_rank, n_heads * (qk_nope_dim + v_head_dim), bias=False)
        self.proj = nn.Linear(n_heads * v_head_dim, dim, bias=False)

        if qk_norm:
            self.q_norm = RMSNorm(self.qk_dim)
            self.k_norm = RMSNorm(self.qk_dim)
        if attn_gate:
            self.w_gate = nn.Linear(dim, n_heads * v_head_dim, bias=False)
            nn.init.normal_(self.w_gate.weight, std=0.02)
        if self.value_residual:
            self.v_lamb = nn.Parameter(torch.zeros(1, n_heads, 1, 1))

        nn.init.normal_(self.wq.weight, std=0.02)
        nn.init.normal_(self.wukv.weight, std=0.02)
        nn.init.normal_(self.proj.weight, std=0.01)

    def forward(self, x, cos, sin, v0=None, shared_kv=None):
        B, L, _ = x.shape
        nh = self.n_heads
        q = self.wq(x).view(B, L, nh, self.qk_dim).transpose(1, 2)
        if self.share_kv_from_prev:
            assert shared_kv is not None, "CLA shared_kv missing on KV-sharing layer"
            c_kv, k_pe_raw = shared_kv
            c_kv = c_kv.to(x.dtype)
            k_pe = k_pe_raw.to(x.dtype)
        else:
            dkv = self.wdkv(x)
            c_kv = self.kv_norm(dkv[..., :self.kv_lora_rank])
            k_pe = dkv[..., self.kv_lora_rank:].view(B, L, 1, self.qk_rope_dim).transpose(1, 2)
        kv_out = (c_kv, k_pe)

        ukv = self.wukv(c_kv)
        split_k = nh * self.qk_nope_dim
        k_nope = ukv[..., :split_k].view(B, L, nh, self.qk_nope_dim).transpose(1, 2)
        v = ukv[..., split_k:].view(B, L, nh, self.v_head_dim).transpose(1, 2)

        v_first = v if v0 is None else v0
        if self.value_residual and v0 is not None:
            alpha = torch.sigmoid(self.v_lamb).to(v.dtype)
            v = alpha * v + (1.0 - alpha) * v0.to(v.dtype)

        if not self.nope and self.qk_rope_dim > 0:
            q_nope, q_pe = q[..., :self.qk_nope_dim], q[..., self.qk_nope_dim:]
            q_pe = apply_rope(q_pe, cos, sin)
            k_pe_rot = apply_rope(k_pe, cos, sin)
            q = torch.cat([q_nope, q_pe], dim=-1)
        else:
            k_pe_rot = k_pe
        k = torch.cat([k_nope, k_pe_rot.expand(B, nh, L, self.qk_rope_dim)], dim=-1)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        doc_mask = getattr(self, "_doc_mask", None)
        if doc_mask is not None and doc_mask.size(-1) == L:
            if self.window is not None and L > self.window:
                mask = getattr(self, "_win_mask", None)
                if mask is None or mask.size(0) < L or mask.device != q.device:
                    mask = causal_sliding_mask(L, self.window, q.device)
                    self._win_mask = mask
                eff_mask = mask[:L, :L].unsqueeze(0).unsqueeze(0) & doc_mask
            else:
                eff_mask = doc_mask
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=eff_mask, is_causal=False)
        elif torch.onnx.is_in_onnx_export() and self.window is not None:
            idx_p = torch.arange(L, device=q.device)
            diff_p = idx_p[:, None] - idx_p[None, :]
            wmask = (diff_p >= 0) & (diff_p < self.window)
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=wmask, is_causal=False)
        elif self.window is not None and L > self.window:
            mask = getattr(self, "_win_mask", None)
            if mask is None or mask.size(0) < L or mask.device != q.device:
                mask = causal_sliding_mask(L, self.window, q.device)
                self._win_mask = mask
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:L, :L], is_causal=False)
        else:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        attn_flat = attn.transpose(1, 2).reshape(B, L, nh * self.v_head_dim)
        if self.attn_gate:
            attn_flat = attn_flat * torch.sigmoid(self.w_gate(x))
        return self.proj(attn_flat), v_first, kv_out

    def forward_cached(self, x, cos, sin, v0=None, shared_kv=None, kv_cache=None):
        """Incremental KV-cached MLA+CLA step (prefill T>1 or decode T=1); matches forward() bit-for-bit."""
        B, L, _ = x.shape
        nh = self.n_heads
        q = self.wq(x).view(B, L, nh, self.qk_dim).transpose(1, 2)
        if self.share_kv_from_prev:
            assert shared_kv is not None, "CLA shared_kv missing on KV-sharing layer"
            c_kv, k_pe_raw = shared_kv
            c_kv = c_kv.to(x.dtype)
            k_pe = k_pe_raw.to(x.dtype)
        else:
            dkv = self.wdkv(x)
            c_kv = self.kv_norm(dkv[..., :self.kv_lora_rank])
            k_pe = dkv[..., self.kv_lora_rank:].view(B, L, 1, self.qk_rope_dim).transpose(1, 2)
        kv_out = (c_kv, k_pe)

        ukv = self.wukv(c_kv)
        split_k = nh * self.qk_nope_dim
        k_nope = ukv[..., :split_k].view(B, L, nh, self.qk_nope_dim).transpose(1, 2)
        v_new = ukv[..., split_k:].view(B, L, nh, self.v_head_dim).transpose(1, 2)

        v_first = v_new if v0 is None else v0
        if self.value_residual and v0 is not None:
            alpha = torch.sigmoid(self.v_lamb).to(v_new.dtype)
            v_new = alpha * v_new + (1.0 - alpha) * v0.to(v_new.dtype)

        if not self.nope and self.qk_rope_dim > 0:
            q_nope, q_pe = q[..., :self.qk_nope_dim], q[..., self.qk_nope_dim:]
            q_pe = apply_rope(q_pe, cos, sin)
            k_pe_rot = apply_rope(k_pe, cos, sin)
            q = torch.cat([q_nope, q_pe], dim=-1)
        else:
            k_pe_rot = k_pe
        k_new = torch.cat([k_nope, k_pe_rot.expand(B, nh, L, self.qk_rope_dim)], dim=-1)

        if self.qk_norm:
            q = self.q_norm(q)
            k_new = self.k_norm(k_new)

        past_len = 0 if kv_cache is None else kv_cache[0].size(2)
        if kv_cache is not None:
            k_all = torch.cat([kv_cache[0], k_new], dim=2)
            v_all = torch.cat([kv_cache[1], v_new], dim=2)
        else:
            k_all, v_all = k_new, v_new

        if L == 1:
            if self.window is not None and k_all.size(2) > self.window:
                k_all = k_all[:, :, -self.window:, :]
                v_all = v_all[:, :, -self.window:, :]
            attn = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
        else:
            K_len = k_all.size(2)
            if past_len == 0 and (self.window is None or L <= self.window):
                attn = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
            elif past_len == 0 and self.window is not None:
                mask = getattr(self, "_win_mask", None)
                if mask is None or mask.size(0) < L or mask.device != q.device:
                    mask = causal_sliding_mask(L, self.window, q.device)
                    self._win_mask = mask
                attn = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask[:L, :L], is_causal=False)
            else:
                q_pos = torch.arange(past_len, K_len, device=q.device)[:, None]
                k_pos = torch.arange(K_len, device=q.device)[None, :]
                diff = q_pos - k_pos
                cmask = (diff >= 0) if self.window is None else ((diff >= 0) & (diff < self.window))
                attn = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=cmask, is_causal=False)
            if self.window is not None and k_all.size(2) > self.window:
                k_all = k_all[:, :, -self.window:, :]
                v_all = v_all[:, :, -self.window:, :]

        new_cache = (k_all.detach(), v_all.detach())
        attn_flat = attn.transpose(1, 2).reshape(B, L, nh * self.v_head_dim)
        if self.attn_gate:
            attn_flat = attn_flat * torch.sigmoid(self.w_gate(x))
        return self.proj(attn_flat), v_first, kv_out, new_cache


class KernelLinearAttention(nn.Module):
    # O(n) kernel (no-softmax) linear attention, vectorized via cumsum.
    # out_t = phi(q_t) S_t / (phi(q_t) z_t),  S_t = sum_{i<=t} phi(k_i) v_i, z_t = sum_{i<=t} phi(k_i)
    def __init__(self, dim, n_heads, feature="elu", rope_base=10000, qscale=None):
        super().__init__()
        self.n_heads = n_heads
        assert dim % n_heads == 0
        self.head_dim = dim // self.n_heads
        self.feature = feature
        self.rope_base = rope_base
        self.qscale = 1.0 / math.sqrt(self.head_dim) if qscale is None else qscale
        D = self.n_heads * self.head_dim
        self.qkv = nn.Linear(dim, 3 * D, bias=False)
        self.proj = nn.Linear(D, dim, bias=False)
        nn.init.normal_(self.qkv.weight, std=0.02)
        nn.init.normal_(self.proj.weight, std=0.01)

    def forward(self, x, cos, sin):
        B, L, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        qf = feature_map(q, self.feature) * self.qscale
        kf = feature_map(k, self.feature)
        kf = kf / (kf.norm(dim=-1, keepdim=True) + 1e-6)
        S = (kf.unsqueeze(-1) * v.unsqueeze(-2)).cumsum(dim=2)      # (B,H,L,dh,dh)
        num = torch.einsum("bhliq,bhli->bhlq", S, qf)                # (B,H,L,dh)
        z = kf.cumsum(dim=2)                                         # (B,H,L,dh)
        den = (qf * z).sum(dim=-1, keepdim=True) + 1e-6
        out = (num / den).transpose(1, 2).reshape(B, L, -1)
        return self.proj(out)
