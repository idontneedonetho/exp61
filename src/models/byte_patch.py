"""Tokenizer-free hierarchical byte interface for exp6 (End-to-End Byte-VAE + Local Byte Transformer).

Fixes the two bottlenecks measured on exp5:
  1. Block-overlapping causal sliding-window Local Byte Encoder & Decoder (O(L * W), window=32 bytes)
     eliminate the +0.30 BPB intra-chunk blind-readout cliff and bridge patch boundaries seamlessly.
  2. Causal Byte N-Gram Hash Embeddings (n=2, 3, 4; BLT-style) give raw bytes instant multi-byte
     subword/morpheme features with zero fixed tokenizer vocabulary.
  3. End-to-End Unfrozen Continuous Byte-VAE (patch_size=4 -> continuous Gaussian latent z_m) lets
     next-byte LM gradients shape smooth semantic chunk latents instead of frozen lookup hashes.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import CausalCanonConv, RMSNorm, SwiGLU, apply_rope, build_rope


class ByteEngramTable(nn.Module):
    """DeepSeek/ZynqGPT-style multi-granularity O(1) causal byte Engram memory (100% tokenizer-free).

    6 collision-isolated hash heads (16k x 64 each = 98k x 64 total, same params as 16k x 384):
      0: exact 2-byte bigram        (preserves punctuation/code/case syntax)
      1: exact 3-byte trigram       (short words & code tokens)
      2: case-folded 4-byte 4-gram  (stems/morphemes, 'France' == 'france')
      3: case-folded 6-byte 6-gram  (medium words: 'oxygen', 'apollo', 'france')
      4: case-folded 8-byte 8-gram  (long words & 2-word stems: 'hydrogen')
      5: case-folded stride-2 skip-gram (lb[t-6], lb[t-4], lb[t-2], lb[t])
    """

    def __init__(self, buckets_per_head=16384, head_dim=64):
        super().__init__()
        self.n_heads = 6
        self.buckets_per_head = int(buckets_per_head)
        self.head_dim = int(head_dim)
        self.out_dim = self.n_heads * self.head_dim
        self.table = nn.Embedding(self.n_heads * self.buckets_per_head, self.head_dim)
        nn.init.normal_(self.table.weight, std=0.02)

    @staticmethod
    def _lag(t, k):
        if k == 0:
            return t
        L = t.size(1)
        if L > k:
            return F.pad(t[:, :-k], (k, 0), value=0)
        return torch.zeros_like(t)

    def _hash_lags(self, seq, lags, salt):
        primes = (1000003, 1000033, 1000037, 1000039, 1000081, 1000099, 1000117, 1000121)
        h = torch.full_like(seq, salt)
        for i, lag in enumerate(lags):
            h = h * primes[i % len(primes)] + (self._lag(seq, lag) + 1)
        return torch.remainder(h, self.buckets_per_head)

    def forward(self, idx):
        B, L = idx.shape
        x = idx.to(torch.int64)
        # ASCII lowercase fold: 'A'..'Z' (65..90) -> 'a'..'z' (97..122)
        lx = torch.where((x >= 65) & (x <= 90), x + 32, x)
        pos = torch.arange(L, device=idx.device)

        specs = (
            (x, (0, 1), 1),
            (x, (0, 1, 2), 2),
            (lx, (0, 1, 2, 3), 3),
            (lx, (0, 1, 2, 3, 4, 5), 5),
            (lx, (0, 1, 2, 3, 4, 5, 6, 7), 7),
            (lx, (0, 2, 4, 6), 6),
        )
        parts = []
        for hi, (seq, lags, min_pos) in enumerate(specs):
            bkt = self._hash_lags(seq, lags, (hi + 1) * 2654435761) + hi * self.buckets_per_head
            emb = self.table(bkt)
            valid = (pos >= min_pos).to(emb.dtype)[None, :, None]
            parts.append(emb * valid)
        return torch.cat(parts, dim=-1)


class EngramGate(nn.Module):
    """DeepSeek Engram contextual dot-product gate + causal depthwise Canon conv + knockout switch."""

    def __init__(self, engram_dim, hidden_dim, canon_k=4, dropout=0.0):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.enabled = True
        self.w_ek = nn.Linear(engram_dim, hidden_dim, bias=False)
        self.w_ev = nn.Linear(engram_dim, hidden_dim, bias=False)
        self.q_norm = RMSNorm(hidden_dim)
        self.k_norm = RMSNorm(hidden_dim)
        self.canon = CausalCanonConv(hidden_dim, kernel_size=canon_k)
        nn.init.normal_(self.w_ek.weight, std=0.02)
        nn.init.normal_(self.w_ev.weight, std=0.01)

    def forward(self, h, engram):
        if not self.enabled:
            return h
        q = self.q_norm(h)
        k = self.k_norm(self.w_ek(engram).to(h.dtype))
        v = self.w_ev(engram).to(h.dtype)
        # Context-aware scalar gate suppresses hash collisions when memory disagrees with context h.
        gate_logit = (q.float() * k.float()).sum(dim=-1, keepdim=True) * (self.hidden_dim ** -0.5)
        alpha = torch.sigmoid(gate_logit).to(h.dtype)
        gated = alpha * v
        if self.training and self.dropout > 0.0:
            keep = (torch.rand((h.size(0), 1, 1), device=h.device) >= self.dropout).to(h.dtype)
            gated = gated * keep
        return h + gated + self.canon(F.silu(gated))

    def forward_cached(self, h, engram, state=None):
        if not self.enabled:
            return h, state
        q = self.q_norm(h)
        k = self.k_norm(self.w_ek(engram).to(h.dtype))
        v = self.w_ev(engram).to(h.dtype)
        gate_logit = (q.float() * k.float()).sum(dim=-1, keepdim=True) * (self.hidden_dim ** -0.5)
        alpha = torch.sigmoid(gate_logit).to(h.dtype)
        gated = alpha * v
        c_out, new_state = self.canon.forward_cached(F.silu(gated), state)
        return h + gated + c_out, new_state


class CausalByteNgramEmbedding(nn.Module):
    """Strictly causal rolling byte n-gram hash embeddings (n=2, 3, 4) — 100% tokenizer-free."""

    def __init__(self, dim, hash_buckets=16384, orders=(2, 3, 4)):
        super().__init__()
        self.dim = dim
        self.hash_buckets = int(hash_buckets)
        self.orders = tuple(int(o) for o in orders)
        self.table = nn.Embedding(self.hash_buckets, dim)
        nn.init.normal_(self.table.weight, std=0.015)
        self.scale = 1.0 / math.sqrt(max(1, len(self.orders)))

    def forward(self, idx):
        # idx: (B, L) integer byte IDs in [0, 255]; native int32 modular hash for fast TPU VPU + CUDA.
        B, L = idx.shape
        x = idx.to(torch.int32)
        pos = torch.arange(L, device=idx.device)
        out = None
        primes = (10007, 10009, 10037, 10039)
        for oi, n in enumerate(self.orders):
            h = torch.full((B, L), ((oi + 1) * 31337) % self.hash_buckets, dtype=torch.int32, device=idx.device)
            for k in range(n):
                if k == 0:
                    xk = x
                elif L > k:
                    xk = F.pad(x[:, :-k], (k, 0), value=0)
                else:
                    xk = torch.zeros_like(x)
                h = torch.remainder(h * primes[k % len(primes)] + (xk + 1), self.hash_buckets)
            emb = self.table(h.to(torch.int64))
            valid = (pos >= (n - 1)).to(emb.dtype)[None, :, None]
            term = emb * valid
            out = term if out is None else (out + term)
        return out * self.scale

    def forward_cached(self, idx_new, state=None):
        """O(T_new) bit-exact causal rolling byte n-gram hash step."""
        B, T = idx_new.shape
        max_lag = max(self.orders) - 1
        x_new = idx_new.to(torch.int32)
        if state is None:
            pos_offset = 0
            x_cat = x_new
            cat_pad = 0
        else:
            prev_tail, pos_offset = state
            cat_pad = prev_tail.size(1)
            x_cat = torch.cat([prev_tail.to(device=idx_new.device, dtype=torch.int32), x_new], dim=1)
        L_cat = x_cat.size(1)
        pos = torch.arange(pos_offset, pos_offset + T, device=idx_new.device)
        out = None
        primes = (10007, 10009, 10037, 10039)
        for oi, n in enumerate(self.orders):
            h = torch.full((B, L_cat), ((oi + 1) * 31337) % self.hash_buckets, dtype=torch.int32, device=idx_new.device)
            for k in range(n):
                if k == 0:
                    xk = x_cat
                elif L_cat > k:
                    xk = F.pad(x_cat[:, :-k], (k, 0), value=0)
                else:
                    xk = torch.zeros_like(x_cat)
                h = torch.remainder(h * primes[k % len(primes)] + (xk + 1), self.hash_buckets)
            emb = self.table(h[:, cat_pad:].to(torch.int64))
            valid = (pos >= (n - 1)).to(emb.dtype)[None, :, None]
            term = emb * valid
            out = term if out is None else (out + term)
        new_tail = x_cat[:, -max_lag:].detach() if max_lag > 0 else x_cat[:, :0].detach()
        return out * self.scale, (new_tail, pos_offset + T)


class MultiScaleByteStem(nn.Module):
    """100% lookup-free pure neural byte morphology stem (replaces n-gram hash tables).

    Runs parallel strictly causal depthwise convs (k=2, 4, 8) directly on raw 256-byte embeddings,
    capturing multi-byte UTF-8, morphemes, digits, and indentation with ~40x fewer params than hash tables.
    """

    def __init__(self, dim, kernels=(2, 4, 8)):
        super().__init__()
        self.convs = nn.ModuleList([CausalCanonConv(dim, kernel_size=int(k)) for k in kernels])
        self.norm = RMSNorm(dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        nn.init.normal_(self.proj.weight, std=0.01)

    def forward(self, x):
        h = sum(c(x) for c in self.convs) * (1.0 / len(self.convs))
        return x + self.proj(F.silu(self.norm(h)))


class LocalWindowAttention(nn.Module):
    """Exact O(L * W) block-overlapping causal sliding-window attention (matches dense causal_sliding_mask bit-for-bit)."""

    def __init__(self, dim, n_heads=6, window=32, rope_base=10000, qk_norm=True, attn_gate=True):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.window = int(window)
        self.rope_base = rope_base
        self.qk_norm = qk_norm
        self.attn_gate = attn_gate

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        if attn_gate:
            self.w_gate = nn.Linear(dim, dim, bias=False)
            nn.init.normal_(self.w_gate.weight, std=0.02)
        nn.init.normal_(self.qkv.weight, std=0.02)
        nn.init.normal_(self.proj.weight, std=0.01)

    def _get_masks(self, W, device):
        cached = getattr(self, "_blk_masks", None)
        if cached is not None and cached[0].size(0) == W and cached[0].device == device:
            return cached
        r = torch.arange(W, device=device)[:, None]      # (W, 1) query slot in [0..W-1], global col = W + r
        c = torch.arange(2 * W, device=device)[None, :]  # (1, 2W) key slot in [prev_W, cur_W]
        # Valid causal sliding window of width W: 0 <= (W + r) - c < W  <=>  r < c <= W + r
        allow_mid = (c > r) & (c <= (W + r))
        allow_first = allow_mid & (c >= W)
        self._blk_masks = (allow_first, allow_mid)
        return self._blk_masks

    def forward(self, x, cos, sin):
        B, L, D = x.shape
        nh = self.n_heads
        hd = self.head_dim
        W = self.window

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, L, nh, hd).transpose(1, 2)
        k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if torch.onnx.is_in_onnx_export():
            pad_r = (W - (L % W)) % W
            q = F.pad(q, (0, 0, 0, pad_r))
            k = F.pad(k, (0, 0, 0, pad_r))
            v = F.pad(v, (0, 0, 0, pad_r))
            L_pad = q.size(2)
            nb = L_pad // W
            q_blk = q.view(B, nh, nb, W, hd)
            k_blk = k.view(B, nh, nb, W, hd)
            v_blk = v.view(B, nh, nb, W, hd)
            k_prev = torch.cat([torch.zeros_like(k_blk[:, :, :1]), k_blk[:, :, :-1]], dim=2)
            v_prev = torch.cat([torch.zeros_like(v_blk[:, :, :1]), v_blk[:, :, :-1]], dim=2)
            k_win = torch.cat([k_prev, k_blk], dim=3)
            v_win = torch.cat([v_prev, v_blk], dim=3)
            allow_first, allow_mid = self._get_masks(W, q.device)
            scale = hd ** -0.5
            scores = torch.matmul(q_blk.float(), k_win.float().transpose(-2, -1)) * scale
            # WebGPU-safe dynamic mask for all nb >= 1 (avoids 0-sized expand when nb == 1).
            mask_cat = torch.cat([
                allow_first[None, :, :],
                allow_mid[None, :, :].expand(nb, W, 2 * W),
            ], dim=0)[:nb][None, None, :, :, :]
            scores = scores.masked_fill(~mask_cat, -1e9)
            probs = F.softmax(scores, dim=-1).to(v_win.dtype)
            attn = torch.matmul(probs, v_win).reshape(B, nh, L_pad, hd)[:, :, :L, :]
        elif L <= W:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            pad_r = (-L) % W
            if pad_r:
                q = F.pad(q, (0, 0, 0, pad_r))
                k = F.pad(k, (0, 0, 0, pad_r))
                v = F.pad(v, (0, 0, 0, pad_r))
            L_pad = q.size(2)
            nb = L_pad // W

            q_blk = q.view(B, nh, nb, W, hd)
            k_blk = k.view(B, nh, nb, W, hd)
            v_blk = v.view(B, nh, nb, W, hd)

            k_prev = torch.cat([torch.zeros_like(k_blk[:, :, :1]), k_blk[:, :, :-1]], dim=2)
            v_prev = torch.cat([torch.zeros_like(v_blk[:, :, :1]), v_blk[:, :, :-1]], dim=2)
            k_win = torch.cat([k_prev, k_blk], dim=3)  # (B, nh, nb, 2W, hd)
            v_win = torch.cat([v_prev, v_blk], dim=3)  # (B, nh, nb, 2W, hd)

            allow_first, allow_mid = self._get_masks(W, q.device)
            # Use native BF16 XMX/Tensor-Core matmul when in bf16 (safe exponent range), FP32 for fp16.
            scale = hd ** -0.5
            if q_blk.dtype == torch.bfloat16:
                scores = torch.matmul(q_blk, k_win.transpose(-2, -1)).float() * scale
            else:
                scores = torch.matmul(q_blk.float(), k_win.float().transpose(-2, -1)) * scale
            if nb == 1:
                mask = allow_first[None, None, None, :, :]
            else:
                mask = torch.cat([
                    allow_first[None, :, :],
                    allow_mid[None, :, :].expand(nb - 1, W, 2 * W),
                ], dim=0)[None, None, :, :, :]
            scores = scores.masked_fill(~mask, -1e9)
            probs = F.softmax(scores, dim=-1).to(v_win.dtype)
            attn = torch.matmul(probs, v_win).reshape(B, nh, L_pad, hd)[:, :, :L, :]

        out_flat = attn.transpose(1, 2).reshape(B, L, D)
        if self.attn_gate:
            out_flat = out_flat * torch.sigmoid(self.w_gate(x))
        return self.proj(out_flat)

    def forward_cached(self, x, cos, sin, kv_cache=None):
        """O(W) bit-exact incremental sliding-window local byte attention."""
        B, L, D = x.shape
        nh = self.n_heads
        hd = self.head_dim
        W = self.window

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, L, nh, hd).transpose(1, 2)
        k = k.view(B, L, nh, hd).transpose(1, 2)
        v = v.view(B, L, nh, hd).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            if L == 1:
                k_all = torch.cat([kv_cache[0], k], dim=2)[:, :, -W:, :]
                v_all = torch.cat([kv_cache[1], v], dim=2)[:, :, -W:, :]
                attn = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
                new_cache = (k_all.detach(), v_all.detach())
            else:
                past_len = min(W, kv_cache[0].size(2))
                k_past = kv_cache[0][:, :, -past_len:, :]
                v_past = kv_cache[1][:, :, -past_len:, :]
                pad_l = W - past_len
                k_init = F.pad(k_past, (0, 0, pad_l, 0)) if pad_l else k_past
                v_init = F.pad(v_past, (0, 0, pad_l, 0)) if pad_l else v_past
                pad_r = (-L) % W
                q_p = F.pad(q, (0, 0, 0, pad_r)) if pad_r else q
                k_p = F.pad(k, (0, 0, 0, pad_r)) if pad_r else k
                v_p = F.pad(v, (0, 0, 0, pad_r)) if pad_r else v
                L_pad = q_p.size(2)
                nb = L_pad // W
                q_blk = q_p.view(B, nh, nb, W, hd)
                k_blk = k_p.view(B, nh, nb, W, hd)
                v_blk = v_p.view(B, nh, nb, W, hd)
                k_prev = torch.cat([k_init.unsqueeze(2), k_blk[:, :, :-1]], dim=2)
                v_prev = torch.cat([v_init.unsqueeze(2), v_blk[:, :, :-1]], dim=2)
                k_win = torch.cat([k_prev, k_blk], dim=3)
                v_win = torch.cat([v_prev, v_blk], dim=3)
                _, allow_mid = self._get_masks(W, q.device)
                r_idx = torch.arange(W, device=q.device)[:, None]
                c_idx = torch.arange(2 * W, device=q.device)[None, :]
                allow_0 = (c_idx >= pad_l) & (c_idx > r_idx) & (c_idx <= (W + r_idx))
                if nb == 1:
                    mask = allow_0[None, None, None, :, :]
                else:
                    mask = torch.cat([
                        allow_0[None, :, :],
                        allow_mid[None, :, :].expand(nb - 1, W, 2 * W),
                    ], dim=0)[None, None, :, :, :]
                scale = hd ** -0.5
                if q_blk.dtype == torch.bfloat16:
                    scores = torch.matmul(q_blk, k_win.transpose(-2, -1)).float() * scale
                else:
                    scores = torch.matmul(q_blk.float(), k_win.float().transpose(-2, -1)) * scale
                scores = scores.masked_fill(~mask, -1e9)
                probs = F.softmax(scores, dim=-1).to(v_win.dtype)
                attn = torch.matmul(probs, v_win).reshape(B, nh, L_pad, hd)[:, :, :L, :]
                k_tail = torch.cat([k_past, k], dim=2)[:, :, -W:, :]
                v_tail = torch.cat([v_past, v], dim=2)[:, :, -W:, :]
                new_cache = (k_tail.detach(), v_tail.detach())
        else:
            new_cache = (k[:, :, -W:, :].detach(), v[:, :, -W:, :].detach())
            if L <= W:
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                pad_r = (-L) % W
                q_p = F.pad(q, (0, 0, 0, pad_r)) if pad_r else q
                k_p = F.pad(k, (0, 0, 0, pad_r)) if pad_r else k
                v_p = F.pad(v, (0, 0, 0, pad_r)) if pad_r else v
                L_pad = q_p.size(2)
                nb = L_pad // W
                q_blk = q_p.view(B, nh, nb, W, hd)
                k_blk = k_p.view(B, nh, nb, W, hd)
                v_blk = v_p.view(B, nh, nb, W, hd)
                k_prev = torch.cat([torch.zeros_like(k_blk[:, :, :1]), k_blk[:, :, :-1]], dim=2)
                v_prev = torch.cat([torch.zeros_like(v_blk[:, :, :1]), v_blk[:, :, :-1]], dim=2)
                k_win = torch.cat([k_prev, k_blk], dim=3)
                v_win = torch.cat([v_prev, v_blk], dim=3)
                allow_first, allow_mid = self._get_masks(W, q.device)
                scale = hd ** -0.5
                if q_blk.dtype == torch.bfloat16:
                    scores = torch.matmul(q_blk, k_win.transpose(-2, -1)).float() * scale
                else:
                    scores = torch.matmul(q_blk.float(), k_win.float().transpose(-2, -1)) * scale
                if nb == 1:
                    mask = allow_first[None, None, None, :, :]
                else:
                    mask = torch.cat([
                        allow_first[None, :, :],
                        allow_mid[None, :, :].expand(nb - 1, W, 2 * W),
                    ], dim=0)[None, None, :, :, :]
                scores = scores.masked_fill(~mask, -1e9)
                probs = F.softmax(scores, dim=-1).to(v_win.dtype)
                attn = torch.matmul(probs, v_win).reshape(B, nh, L_pad, hd)[:, :, :L, :]

        out_flat = attn.transpose(1, 2).reshape(B, L, D)
        if self.attn_gate:
            out_flat = out_flat * torch.sigmoid(self.w_gate(x))
        return self.proj(out_flat), new_cache


class LocalByteBlock(nn.Module):
    def __init__(self, dim, n_heads=6, window=32, ffn_mult=2.67, rope_base=10000, qk_norm=True, attn_gate=True,
                 canon_conv=False):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.canon = CausalCanonConv(dim, kernel_size=4) if canon_conv else None
        self.attn = LocalWindowAttention(dim, n_heads=n_heads, window=window, rope_base=rope_base,
                                         qk_norm=qk_norm, attn_gate=attn_gate)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_mult)

    def forward(self, x, cos, sin):
        xn = self.norm1(x)
        if self.canon is not None:
            xn = xn + self.canon(xn)
        x = x + self.attn(xn, cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x

    def forward_cached(self, x, cos, sin, state=None):
        c_st = None if state is None else state["canon"]
        kv_st = None if state is None else state["kv"]
        xn = self.norm1(x)
        if self.canon is not None:
            c_out, c_st = self.canon.forward_cached(xn, c_st)
            xn = xn + c_out
        a_out, kv_st = self.attn.forward_cached(xn, cos, sin, kv_st)
        x = x + a_out
        x = x + self.ffn(self.norm2(x))
        return x, {"canon": c_st, "kv": kv_st}


class LocalByteTransformer(nn.Module):
    def __init__(self, dim, n_layers=2, n_heads=6, window=32, ffn_mult=2.67, rope_base=10000,
                 qk_norm=True, attn_gate=True, grad_checkpoint=False, canon_conv=False):
        super().__init__()
        self.dim = dim
        self.head_dim = dim // n_heads
        self.rope_base = rope_base
        self.grad_checkpoint = grad_checkpoint
        self.blocks = nn.ModuleList([
            LocalByteBlock(dim, n_heads=n_heads, window=window, ffn_mult=ffn_mult,
                           rope_base=rope_base, qk_norm=qk_norm, attn_gate=attn_gate,
                           canon_conv=canon_conv)
            for _ in range(n_layers)
        ])

    def forward(self, x):
        cos, sin = build_rope(x.size(1), self.head_dim, self.rope_base, x.device, x.dtype)
        ckpt = self.grad_checkpoint and self.training
        for blk in self.blocks:
            if ckpt:
                x = torch.utils.checkpoint.checkpoint(blk, x, cos, sin, use_reentrant=False)
            else:
                x = blk(x, cos, sin)
        return x

    def forward_cached(self, x, state=None):
        pos_offset = 0 if state is None else state["pos"]
        blk_states = [None] * len(self.blocks) if state is None else state["blocks"]
        cos, sin = build_rope(x.size(1), self.head_dim, self.rope_base, x.device, x.dtype, offset=pos_offset)
        new_states = []
        for blk, bst in zip(self.blocks, blk_states):
            x, nst = blk.forward_cached(x, cos, sin, bst)
            new_states.append(nst)
        return x, {"pos": pos_offset + x.size(1), "blocks": new_states}


class EndToEndByteVAE(nn.Module):
    """End-to-end differentiable causal patch compressor: S local byte states -> continuous Gaussian latent z_m."""

    def __init__(self, d_local, patch_size=4, latent_dim=192, free_bits=0.0, fsq_levels=0, matryoshka=False, vicreg_weight=0.0):
        super().__init__()
        self.d_local = d_local
        self.patch_size = int(patch_size)
        self.latent_dim = int(latent_dim)
        self.free_bits = float(free_bits)
        self.fsq_levels = int(fsq_levels)
        self.matryoshka = bool(matryoshka)
        self.vicreg_weight = float(vicreg_weight)
        self.norm = RMSNorm(self.patch_size * d_local)
        self.to_stats = nn.Linear(self.patch_size * d_local, 2 * self.latent_dim, bias=False)
        nn.init.normal_(self.to_stats.weight, std=0.02)
        # Initialize log-variance near -4.0 (sigma ~= 0.135) so step-0 latent signal isn't drowned in unit noise.
        self.lv_bias = nn.Parameter(torch.full((self.latent_dim,), -4.0))
        if self.fsq_levels >= 2:
            # Zero-codebook Finite Scalar Quantization residual (discrete concept snapping + continuous nuance).
            self.fsq_gate = nn.Parameter(torch.tensor(0.1))
        else:
            self.fsq_gate = None

    def _fsq_ste(self, z):
        half = (self.fsq_levels - 1) * 0.5
        s = torch.tanh(z * 0.5) * half
        q = (s.round() - s).detach() + s
        return (q / half) * 2.0

    def forward(self, h_enc, sample=True):
        # h_enc: (B, L, d_local). Uses only complete chunks C = L // S -> strictly causal!
        B, L, D = h_enc.shape
        S = self.patch_size
        C = L // S
        if C == 0:
            return None, None, None, h_enc.new_zeros(())
        chunks = h_enc[:, :C * S, :].reshape(B, C, S * D)
        stats = self.to_stats(self.norm(chunks))
        raw_mu, raw_lv = stats.chunk(2, dim=-1)
        mu = 6.0 * torch.tanh(raw_mu / 6.0)
        lv = torch.clamp(raw_lv + self.lv_bias.to(raw_lv.dtype), -8.0, 2.0)
        if sample and self.training:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        else:
            z = mu
        if self.fsq_gate is not None:
            z = z + self.fsq_gate.to(z.dtype) * (self._fsq_ste(mu).to(z.dtype) - mu.to(z.dtype))
        if self.matryoshka and self.training and self.latent_dim >= 64:
            # Nested latent hierarchy: randomly keep 1/4, 1/2, 3/4, or full dims -> coarse-to-fine z-space.
            frac = (0.25, 0.5, 0.75, 1.0)[int(torch.randint(0, 4, ()).item())]
            keep = max(16, int(self.latent_dim * frac))
            if keep < self.latent_dim:
                mask = torch.zeros(self.latent_dim, device=z.device, dtype=z.dtype)
                mask[:keep] = 1.0
                z = z * mask
        # Per-dim KL with optional free-bits floor so latent dimensions never collapse.
        kld_dim = 0.5 * (mu.float().square() + torch.exp(lv.float()) - 1.0 - lv.float())
        if self.free_bits > 0.0:
            kld_dim = torch.clamp(kld_dim.mean(dim=(0, 1)), min=self.free_bits).sum()
            kld_per_byte = kld_dim / S
        else:
            kld_per_byte = kld_dim.sum(dim=-1).mean() / S
        if self.vicreg_weight > 0.0 and B * C >= 4:
            zf = mu.float().reshape(-1, self.latent_dim)
            std = torch.sqrt(zf.var(dim=0) + 1e-4)
            var_loss = F.relu(1.0 - std).mean()
            zc = zf - zf.mean(dim=0, keepdim=True)
            cov = (zc.T @ zc) / max(1, zf.size(0) - 1)
            off_diag = cov - torch.diag(torch.diag(cov))
            cov_loss = off_diag.square().sum() / self.latent_dim
            kld_per_byte = kld_per_byte + self.vicreg_weight * (var_loss + 0.04 * cov_loss)
        return z, mu, lv, kld_per_byte


class DynamicBytePatchVAE(nn.Module):
    """H-Net-inspired strictly causal content-adaptive boundary router + continuous Gaussian Byte-VAE.

    Uses fixed static trunk capacity `C_max = ceil(L / target_stride)` (100% torch.compile / XPU / XLA friendly)
    while dynamically compressing easy boilerplate into long spans (up to 16+ bytes) and spending 1-2 byte
    resolution on high-entropy math digits, code symbols, and rare words.
    """

    def __init__(self, d_local, latent_dim=256, target_stride=4, max_offset=16, router_dim=None, use_entropy_patch=False):
        super().__init__()
        self.d_local = int(d_local)
        self.latent_dim = int(latent_dim)
        self.target_stride = int(target_stride)
        self.max_offset = int(max_offset)
        self.use_entropy_patch = bool(use_entropy_patch)
        if self.use_entropy_patch:
            self.entropy_patcher = EntropyBytePatcher(d_local, vocab=256, global_thresh=1.5, delta_thresh=0.45, max_patch=max_offset)
        else:
            self.entropy_patcher = None
        rdim = int(router_dim or min(128, d_local))
        self.router_norm = RMSNorm(d_local)
        self.router_q = nn.Linear(d_local, rdim, bias=False)
        self.router_k = nn.Linear(d_local, rdim, bias=False)
        # Learnable threshold logit initialized so ~20-25% of bytes fire boundaries evenly across full sequence at step 0.
        self.router_bias = nn.Parameter(torch.tensor(-1.3))
        self.vae_norm = RMSNorm(d_local)
        self.to_stats = nn.Linear(d_local, 2 * self.latent_dim, bias=False)
        self.lv_bias = nn.Parameter(torch.full((self.latent_dim,), -4.0))
        self.offset_emb = nn.Embedding(self.max_offset, d_local)
        nn.init.normal_(self.router_q.weight, std=0.02)
        nn.init.normal_(self.router_k.weight, std=0.02)
        nn.init.normal_(self.to_stats.weight, std=0.02)
        nn.init.normal_(self.offset_emb.weight, std=0.01)

    def route_and_encode(self, h_enc, sample=True):
        """Strictly causal dynamic chunk selection & VAE encoding with static shape (B, C_max, latent_dim)."""
        B, L, D = h_enc.shape
        device = h_enc.device
        C_max = max(1, (L + self.target_stride - 1) // self.target_stride)

        # 1. Strictly causal cosine dissimilarity boundary probability p_t in (0, 1).
        hn = self.router_norm(h_enc)
        q = F.normalize(self.router_q(hn).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.router_k(hn).float(), dim=-1, eps=1e-6)
        k_prev = torch.cat([torch.zeros_like(k[:, :1, :]), k[:, :-1, :]], dim=1)
        cos_sim = (q * k_prev).sum(dim=-1)  # (B, L)
        p = torch.sigmoid(3.0 * (0.5 * (1.0 - cos_sim) - 0.5) + self.router_bias.float())
        # Position 0 always opens chunk 0 so every subsequent byte has a valid causal chunk.
        p = torch.cat([torch.ones((B, 1), device=device, dtype=p.dtype), p[:, 1:]], dim=1)

        b_raw = (p >= 0.5)
        if self.entropy_patcher is not None:
            b_ent, _, _ = self.entropy_patcher(h_enc)
            b_raw = b_raw | b_ent
        b_raw = torch.cat([torch.ones((B, 1), device=device, dtype=torch.bool), b_raw[:, 1:]], dim=1)
        csum_raw = b_raw.to(torch.int64).cumsum(dim=1)
        b_eff = b_raw & (csum_raw <= C_max)
        chunk_idx = (b_eff.to(torch.int64).cumsum(dim=1) - 1).clamp(0, C_max - 1)  # (B, L)

        # 2. Static-shape scatter of selected boundary states h_enc[t] into (B, C_max, D).
        # Each slot m receives at most one emitting byte t (guaranteed by b_eff), zero future leakage!
        w_sel = b_eff.to(h_enc.dtype).unsqueeze(-1)
        h_chunks = torch.zeros((B, C_max, D), device=device, dtype=h_enc.dtype)
        h_chunks.scatter_add_(1, chunk_idx.unsqueeze(-1).expand(B, L, D), h_enc * w_sel)

        # Track emission position & validity mask of each chunk slot (for causal offset_emb & masked KLD).
        pos = torch.arange(L, device=device, dtype=torch.int64).unsqueeze(0).expand(B, L)
        chunk_pos = torch.zeros((B, C_max), device=device, dtype=torch.int64)
        chunk_pos.scatter_add_(1, chunk_idx, pos * b_eff.to(torch.int64))
        chunk_valid = torch.zeros((B, C_max), device=device, dtype=torch.float32)
        chunk_valid.scatter_add_(1, chunk_idx, b_eff.to(torch.float32))  # 1.0 if populated else 0.0

        # 3. Continuous Gaussian Byte-VAE bottleneck over populated dynamic chunks.
        stats = self.to_stats(self.vae_norm(h_chunks))
        raw_mu, raw_lv = stats.chunk(2, dim=-1)
        mu = 6.0 * torch.tanh(raw_mu / 6.0)
        lv = torch.clamp(raw_lv + self.lv_bias.to(raw_lv.dtype), -8.0, 2.0)
        if sample and self.training:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        else:
            z = mu
        # Mask empty tail slots cleanly so unused tail stays zero.
        cv = chunk_valid.to(z.dtype).unsqueeze(-1)
        z = z * cv

        # Masked per-byte KL divergence.
        kld_slot = 0.5 * (mu.float().square() + torch.exp(lv.float()) - 1.0 - lv.float()).sum(dim=-1)
        kld_per_byte = (kld_slot * chunk_valid).sum() / max(1, B * L)

        # 4. H-Net Eq. (10) load-balancing ratio loss steering mean boundary rate toward 1 / target_stride.
        R = float(self.target_stride)
        F_frac = b_raw[:, 1:].float().mean() if L > 1 else p.new_tensor(1.0 / R)
        G_prob = p[:, 1:].float().mean() if L > 1 else p.new_tensor(1.0 / R)
        ratio_loss = (R / max(R - 1.0, 1e-6)) * ((R - 1.0) * F_frac.detach() * G_prob + (1.0 - F_frac.detach()) * (1.0 - G_prob))

        # 5. Straight-through confidence multiplier & causal within-chunk byte offset (0 .. max_offset-1).
        conf = torch.where(b_eff, p, 1.0 - p)
        ste_conf = (1.0 + (conf - conf.detach())).to(h_enc.dtype).unsqueeze(-1)
        byte_chunk_start = chunk_pos.gather(1, chunk_idx)
        byte_offset = (pos - byte_chunk_start).clamp(0, self.max_offset - 1)

        aux = {
            "chunk_idx": chunk_idx,
            "byte_offset": byte_offset,
            "ste_conf": ste_conf,
            "ratio_loss": ratio_loss,
            "boundary_rate": b_eff.float().mean().detach(),
        }
        return z, mu, lv, kld_per_byte, aux

    def upsample(self, trunk_local, aux):
        """Gather causal trunk guidance back to byte resolution + within-chunk offset embedding."""
        B, L = aux["chunk_idx"].shape
        D = trunk_local.size(-1)
        gathered = trunk_local.gather(1, aux["chunk_idx"].unsqueeze(-1).expand(B, L, D))
        return gathered * aux["ste_conf"] + self.offset_emb(aux["byte_offset"]).to(gathered.dtype)


class EntropyBytePatcher(nn.Module):
    """Meta BLT-inspired strictly causal entropy-spike boundary detector (zero external pretrained model).

    Uses a lightweight auxiliary next-byte head on `h_enc` to compute causal Shannon entropy H_t,
    placing patch boundaries where `H_t > global_thresh` OR `H_t - H_{t-1} > delta_thresh`
    (with `min_patch` / `max_patch` clamps). Pure CPU/GPU/XPU friendly.
    """

    def __init__(self, d_local, vocab=256, global_thresh=1.5, delta_thresh=0.5, min_patch=1, max_patch=16):
        super().__init__()
        self.norm = RMSNorm(d_local)
        self.byte_head = nn.Linear(d_local, vocab, bias=False)
        nn.init.normal_(self.byte_head.weight, std=0.02)
        self.global_thresh = float(global_thresh)
        self.delta_thresh = float(delta_thresh)
        self.min_patch = int(min_patch)
        self.max_patch = int(max_patch)

    def forward(self, h_enc, targets=None):
        # h_enc: (B, L, D). Strictly causal: entropy at t uses only h_enc[:, t].
        logits = self.byte_head(self.norm(h_enc))
        probs = F.softmax(logits.float(), dim=-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)  # (B, L) in nats
        prev_h = F.pad(entropy[:, :-1], (1, 0), value=0.0)
        delta_h = entropy - prev_h
        raw_b = (entropy > self.global_thresh) | (delta_h > self.delta_thresh)
        raw_b[:, 0] = True
        # Enforce max_patch stride deterministically (fast vectorized fallback: mark every max_patch bytes).
        if self.max_patch > 0 and h_enc.size(1) > 1:
            pos = torch.arange(h_enc.size(1), device=h_enc.device).unsqueeze(0)
            raw_b = raw_b | ((pos % self.max_patch) == 0)
        aux_loss = None
        if targets is not None and h_enc.size(1) >= 2:
            aux_loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), targets[:, 1:].long().reshape(-1))
        return raw_b, entropy.detach(), aux_loss


class LatentModalityAdapter(nn.Module):
    """Plug-in projector mapping any non-text patch stream (image, audio, sensor) into the trunk's 256D z-space."""

    def __init__(self, in_dim, latent_dim=256):
        super().__init__()
        self.norm = RMSNorm(in_dim)
        self.proj = nn.Linear(in_dim, latent_dim, bias=False)
        nn.init.normal_(self.proj.weight, std=0.02)

    def forward(self, modality_patches):
        # modality_patches: (B, M, in_dim) -> (B, M, latent_dim) aligned to Byte-Patch-VAE z-space.
        return self.proj(self.norm(modality_patches))


class EpisodicZMemory(nn.Module):
    """Zero-forgetting external episodic memory bank in the trunk's unified 256D z-space.

    Supports instant `write(keys, vals)` (no gradient step required) and differentiable
    top-k cosine read fused back into `z` via a learnable gate initialized at 0.0 (safe plug-in).
    """

    def __init__(self, latent_dim=256, max_slots=4096, top_k=4):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.max_slots = int(max_slots)
        self.top_k = int(top_k)
        self.register_buffer("keys", torch.zeros(max_slots, latent_dim), persistent=True)
        self.register_buffer("vals", torch.zeros(max_slots, latent_dim), persistent=True)
        self.register_buffer("boredom", torch.zeros(max_slots), persistent=True)
        self.register_buffer("count", torch.zeros((), dtype=torch.long), persistent=True)
        self.register_buffer("ptr", torch.zeros((), dtype=torch.long), persistent=True)
        self.gate = nn.Parameter(torch.tensor(0.0))

    @torch.no_grad()
    def write(self, keys, vals):
        # keys, vals: (N, latent_dim). Circular buffer write, zero forgetting until full.
        k = F.normalize(keys.detach().float(), dim=-1)
        v = vals.detach().float()
        n = k.size(0)
        for i in range(n):
            idx = int(self.ptr.item()) % self.max_slots
            self.keys[idx].copy_(k[i])
            self.vals[idx].copy_(v[i])
            self.boredom[idx] = 0.0
            self.ptr.add_(1)
            if self.count.item() < self.max_slots:
                self.count.add_(1)

    @torch.no_grad()
    def update_boredom(self, indices, helped: bool, decay: float = 0.05):
        """#4 Forgetting Curriculum: boost slots that cut byte loss, decay/penalize dead hits."""
        delta = -decay if helped else decay
        flat = indices.reshape(-1)
        for i in flat.tolist():
            if 0 <= i < self.max_slots:
                self.boredom[i] = float(torch.clamp(self.boredom[i] + delta, 0.0, 2.0))

    def forward(self, z, return_idx: bool = False):
        # z: (B, C, latent_dim). Returns z + gate * retrieved_val (no-op when empty or gate=0).
        c = int(self.count.item())
        if c == 0:
            return (z, None) if return_idx else z
        k_use = min(self.top_k, c)
        qn = F.normalize(z.float(), dim=-1)
        bank_k = self.keys[:c]
        sim = torch.matmul(qn, bank_k.T) - 0.15 * self.boredom[:c].view(1, 1, -1)  # (B, C, c)
        top_sim, top_idx = torch.topk(sim, k_use, dim=-1)
        w = F.softmax(top_sim * 10.0, dim=-1)
        retrieved = (self.vals[top_idx] * w.unsqueeze(-1)).sum(dim=-2)
        out = z + self.gate.to(z.dtype) * retrieved.to(z.dtype)
        return (out, top_idx) if return_idx else out


class LatentJevController(nn.Module):
    """Calibrated 4-way Jev-style decision head operating directly in 256D z-space.

    Outputs calibrated probabilities `[p_emit, p_think, p_remember, p_query]` for each patch:
      - 0: emit (confident -> decode bytes now)
      - 1: think (uncertain -> take another latent thinking step)
      - 2: remember (novel -> write z to EpisodicZMemory)
      - 3: query (missing info -> read EpisodicZMemory / call tool)
    """

    def __init__(self, latent_dim=256, n_actions=4):
        super().__init__()
        self.norm = RMSNorm(latent_dim)
        self.head = nn.Linear(latent_dim, n_actions, bias=True)
        nn.init.normal_(self.head.weight, std=0.02)
        # Mildly favor `emit` at initialization so untrained controller behaves cleanly.
        with torch.no_grad():
            self.head.bias.zero_()
            self.head.bias[0] = 1.0
        self.log_temp = nn.Parameter(torch.zeros(()))

    def forward(self, z):
        # z: (B, C, latent_dim) -> dict of logits and calibrated probabilities (B, C, 4).
        logits = self.head(self.norm(z))
        temp = torch.exp(self.log_temp).clamp(0.1, 10.0).to(logits.dtype)
        probs = F.softmax(logits.float() / temp.float(), dim=-1)
        return logits, probs


class LatentFlowHead(nn.Module):
    """exp8 Rectified Flow-Matching head in unified latent z-space (Transfusion / Flow-JEPA).

    Given causal trunk conditioning state `h` (B, C, d_trunk):
      - `loss(h, z_target)`: straight-line flow MSE on v = z_target - eps at random t ~ U(0, 1).
      - `sample(h, steps=4)`: integrates dx/dt = v_theta(h, x, t) over `steps` silent Euler steps
        purely inside z-space (no discrete vocab logits during latent reasoning/denoising).
    """

    def __init__(self, cond_dim, latent_dim=256, hidden_mult=2):
        super().__init__()
        self.latent_dim = int(latent_dim)
        hid = int(latent_dim * hidden_mult)
        self.cond_norm = RMSNorm(cond_dim)
        self.cond_proj = nn.Linear(cond_dim, hid, bias=False)
        self.z_proj = nn.Linear(latent_dim, hid, bias=False)
        # Sinusoidal-ish 2-layer MLP time embedding -> FiLM-free additive conditioning.
        self.t_mlp = nn.Sequential(
            nn.Linear(16, hid, bias=True),
            nn.SiLU(),
            nn.Linear(hid, hid, bias=True),
        )
        self.net = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hid, hid, bias=False),
            nn.SiLU(),
            nn.Linear(hid, latent_dim, bias=True),
        )
        nn.init.normal_(self.cond_proj.weight, std=0.02)
        nn.init.normal_(self.z_proj.weight, std=0.02)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _time_emb(self, t):
        # t: (B, C, 1) in [0, 1] -> (B, C, 16)
        freqs = torch.exp(torch.linspace(0.0, 3.0, 8, device=t.device, dtype=t.dtype))
        ang = t * freqs * 3.141592653589793
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def velocity(self, h_cond, z_t, t):
        # h_cond: (B, C, hid) pre-projected; z_t: (B, C, latent_dim); t: (B, C, 1)
        te = self.t_mlp(self._time_emb(t))
        return self.net(h_cond + self.z_proj(z_t) + te)

    def loss(self, h, z_target):
        # Compute flow-matching MSE in fp32 for clean gradients.
        zt = z_target.detach().float()
        h_cond = self.cond_proj(self.cond_norm(h)).float()
        eps = torch.randn_like(zt)
        t = torch.rand(zt.shape[0], zt.shape[1], 1, device=zt.device, dtype=zt.dtype)
        z_noisy = (1.0 - t) * eps + t * zt
        v_target = zt - eps
        v_pred = self.velocity(h_cond, z_noisy, t)
        return F.mse_loss(v_pred, v_target)

    @torch.no_grad()
    def sample(self, h, steps=4, init_z=None, generator=None):
        h_cond = self.cond_proj(self.cond_norm(h)).float()
        B, C, _ = h_cond.shape
        if init_z is None:
            z = torch.randn(B, C, self.latent_dim, device=h_cond.device, dtype=torch.float32, generator=generator)
        else:
            z = init_z.float().clone()
        dt = 1.0 / max(1, int(steps))
        for s in range(int(steps)):
            t = torch.full((B, C, 1), s * dt, device=h_cond.device, dtype=torch.float32)
            z = z + dt * self.velocity(h_cond, z, t)
        return z.to(h.dtype)

    @torch.no_grad()
    def sample_dynamic(self, h, max_steps=4, tol=0.05, init_z=None, generator=None):
        """Adaptive rectified-flow denoising: runs up to max_steps Euler steps and
        stops early as soon as the max latent delta norm falls below tol."""
        h_cond = self.cond_proj(self.cond_norm(h)).float()
        B, C, _ = h_cond.shape
        if init_z is None:
            z = torch.zeros(B, C, self.latent_dim, device=h_cond.device, dtype=torch.float32)
        else:
            z = init_z.float().clone()
        dt = 1.0 / max(1, int(max_steps))
        for s in range(int(max_steps)):
            t = torch.full((B, C, 1), s * dt, device=h_cond.device, dtype=torch.float32)
            dz = dt * self.velocity(h_cond, z, t)
            z = z + dz
            if s >= 0 and dz.norm(dim=-1).max().item() < tol:
                break
        return z.to(h.dtype)
