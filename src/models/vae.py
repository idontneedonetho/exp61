"""Strictly chunk-causal Token-VAE for compressing token sequences into semantic Gaussian latents.

Aligns with Reddit r/LocalLLM/1yrr0n8 ("Tokenizers are a mess, LLMs should use VAE"):
  tokens (B, C * S) -> CausalChunkVAE.encode -> continuous (mu, logvar) of shape (B, C, latent_dim)
  latent z (B, C, latent_dim) -> CausalChunkVAE.decode_features -> (B, C, S, emb_dim) -> vocab logits

Causality invariant:
  Latent vector m (0 <= m < C) depends ONLY on tokens [0 .. (m + 1) * S - 1].
  It NEVER reads token (m + 1) * S or any future token.
"""
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    """1D convolution with left-only causal padding along the chunk axis."""

    def __init__(self, in_ch, out_ch, kernel_size=3):
        super().__init__()
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=0)

    def forward(self, x):
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class CausalChunkVAE(nn.Module):
    def __init__(self, vocab=32768, emb_dim=128, hidden_dim=256, latent_dim=96, patch_size=4):
        super().__init__()
        self.vocab = vocab
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.patch_size = patch_size

        self.emb = nn.Embedding(vocab, emb_dim)
        nn.init.normal_(self.emb.weight, std=0.02)

        # Non-overlapping patch downsampler: chunk m reads ONLY tokens/bytes [S*m : S*(m+1)].
        if patch_size == 8:
            self.patch_down = nn.Sequential(
                nn.Conv1d(emb_dim, hidden_dim, kernel_size=2, stride=2, padding=0),
                nn.SiLU(),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4, stride=4, padding=0),
            )
        else:
            self.patch_down = nn.Conv1d(emb_dim, hidden_dim, kernel_size=patch_size, stride=patch_size, padding=0)
        # Left-padded causal convs integrate prior chunks (m-2, m-1, m) with zero future lookahead.
        self.enc_c1 = CausalConv1d(hidden_dim, hidden_dim, kernel_size=3)
        self.enc_c2 = CausalConv1d(hidden_dim, hidden_dim, kernel_size=3)
        self.to_mu = nn.Linear(hidden_dim, latent_dim)
        self.to_lv = nn.Linear(hidden_dim, latent_dim)

        # Strictly chunk-causal decoder: latent m decodes to patch_size token slots.
        self.from_latent = nn.Linear(latent_dim, hidden_dim)
        self.dec_c1 = CausalConv1d(hidden_dim, hidden_dim, kernel_size=3)
        self.dec_c2 = CausalConv1d(hidden_dim, hidden_dim, kernel_size=3)
        self.patch_up = nn.Linear(hidden_dim, patch_size * emb_dim)

    def encode(self, ids):
        """Encode token IDs (B, C * patch_size) -> (mu, logvar) each of shape (B, C, latent_dim)."""
        B, N = ids.shape
        if N % self.patch_size != 0:
            raise ValueError(f"CausalChunkVAE.encode requires length divisible by {self.patch_size}, got {N}")
        x = self.emb(ids.long())  # (B, N, emb_dim)
        h = F.silu(self.patch_down(x.transpose(1, 2)))  # (B, hidden_dim, C)
        h = h + self.enc_c2(F.silu(self.enc_c1(h)))
        h = h.transpose(1, 2)  # (B, C, hidden_dim)
        raw_mu = self.to_mu(h)
        # Smoothly bound mu in [-6, 6] so latent norms stay well-conditioned under FP16 AMP.
        mu = 6.0 * torch.tanh(raw_mu / 6.0)
        lv = torch.clamp(self.to_lv(h), -8.0, 8.0)
        return mu, lv

    def decode_features(self, z):
        """Decode latents (B, M, latent_dim) -> token-space features (B, M, patch_size, emb_dim)."""
        B, M, _ = z.shape
        h = F.silu(self.from_latent(z)).transpose(1, 2)  # (B, hidden_dim, M)
        h = h + self.dec_c2(F.silu(self.dec_c1(h)))
        slots = self.patch_up(h.transpose(1, 2))  # (B, M, patch_size * emb_dim)
        return slots.view(B, M, self.patch_size, self.emb_dim)

    def forward(self, ids, sample=True):
        mu, lv = self.encode(ids)
        if sample:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        else:
            z = mu
        feats = self.decode_features(z).reshape(ids.size(0), ids.size(1), self.emb_dim)
        return feats, mu, lv


@torch.no_grad()
def evaluate_vae(vae, val_ids, device="cpu", seq_slice=256, max_seqs=600, sample=False, batch_size=32):
    """Evaluate CausalChunkVAE reconstruction on true mu (sample=False) or sampled z (sample=True)."""
    vae.eval()
    S = vae.patch_size
    L = (min(seq_slice, val_ids.shape[1]) // S) * S
    n = min(max_seqs, val_ids.shape[0])
    tot_loss = 0.0
    tot_tok = 0
    corr_tok = 0
    exact_chunks = 0
    tot_chunks = 0
    exact_win32 = 0
    tot_win32 = 0

    for start in range(0, n, batch_size):
        b = torch.from_numpy(np.array(val_ids[start:start + batch_size, :L], copy=True)).long().to(device)
        feats, _, _ = vae(b, sample=sample)
        flat_f = feats.reshape(-1, vae.emb_dim)
        flat_t = b.reshape(-1)
        preds = []
        loss_sum = 0.0
        for i in range(0, flat_f.size(0), 2048):
            logits = flat_f[i:i + 2048] @ vae.emb.weight.T
            loss_sum += F.cross_entropy(logits.float(), flat_t[i:i + 2048], reduction="sum").item()
            preds.append(logits.argmax(dim=-1))
        pred = torch.cat(preds, dim=0).view_as(b)
        tot_loss += loss_sum
        corr_tok += (pred == b).sum().item()
        tot_tok += b.numel()
        pred_c = pred.view(-1, S)
        targ_c = b.view(-1, S)
        exact_chunks += (pred_c == targ_c).all(dim=1).sum().item()
        tot_chunks += targ_c.size(0)
        if L >= 32:
            w = (L // 32) * 32
            pw = pred[:, :w].reshape(-1, 32)
            tw = b[:, :w].reshape(-1, 32)
            exact_win32 += (pw == tw).all(dim=1).sum().item()
            tot_win32 += tw.size(0)

    return {
        "loss": round(tot_loss / max(tot_tok, 1), 5),
        "token_acc": round(corr_tok / max(tot_tok, 1), 5),
        "chunk4_exact_frac": round(exact_chunks / max(tot_chunks, 1), 5),
        "window32_exact_frac": round(exact_win32 / max(tot_win32, 1), 5),
        "n_tokens": tot_tok,
    }


def pretrain_causal_vae(
    vae,
    train_ids,
    val_ids,
    device="cpu",
    epochs=6,
    max_seqs_per_epoch=50000,
    batch_size=64,
    seq_slice=256,
    lr=2e-3,
    beta0=5e-4,
    beta1=2e-3,
    seed=1337,
    save_path=None,
):
    """Pretrain CausalChunkVAE with proper zero_grad, shuffling, AMP, and chunked CE."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    vae = vae.to(device)
    use_cuda = str(device).startswith("cuda")
    use_amp = use_cuda
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    S = vae.patch_size
    full_L = train_ids.shape[1]
    L = (min(seq_slice, full_L) // S) * S
    n_slices = max(1, full_L // L)

    n_use = min(max_seqs_per_epoch, train_ids.shape[0])
    steps_per_epoch = (n_use + batch_size - 1) // batch_size
    opt = torch.optim.AdamW(vae.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=max(1, steps_per_epoch * epochs), pct_start=0.08
    )

    history = []
    for ep in range(epochs):
        vae.train()
        t0 = time.time()
        beta = beta0 + (beta1 - beta0) * (ep / max(1, epochs - 1))
        perm = rng.choice(train_ids.shape[0], size=n_use, replace=False)
        tot_loss = 0.0
        tot_kld = 0.0
        nb = 0
        for start in range(0, n_use, batch_size):
            idx = perm[start:start + batch_size]
            sl_idx = int(rng.integers(0, n_slices))
            col0 = sl_idx * L
            batch_np = np.array(train_ids[idx, col0:col0 + L], copy=True)
            b = torch.from_numpy(batch_np).long().to(device, non_blocking=use_cuda)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                feats, mu, lv = vae(b, sample=True)
                flat_f = feats.reshape(-1, vae.emb_dim)
                flat_t = b.reshape(-1)
                ce_chunks = [
                    F.cross_entropy((flat_f[i:i + 2048] @ vae.emb.weight.T), flat_t[i:i + 2048])
                    for i in range(0, flat_f.size(0), 2048)
                ]
                ce_loss = torch.stack(ce_chunks).mean()
                kld = -0.5 * (1.0 + lv.float() - mu.float().pow(2) - lv.float().exp()).sum(dim=-1).mean()
                loss = ce_loss + beta * kld

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
                opt.step()
            sched.step()
            tot_loss += float(ce_loss.detach())
            tot_kld += float(kld.detach())
            nb += 1

        val_mu = evaluate_vae(vae, val_ids, device=device, seq_slice=L, sample=False)
        val_samp = evaluate_vae(vae, val_ids, device=device, seq_slice=L, sample=True)
        rec = {
            "epoch": ep,
            "beta": round(beta, 6),
            "train_ce": round(tot_loss / max(nb, 1), 4),
            "train_kld": round(tot_kld / max(nb, 1), 2),
            "val_mu": val_mu,
            "val_sampled": val_samp,
            "sec": round(time.time() - t0, 1),
        }
        history.append(rec)
        print(
            f"  [vae] ep{ep}/{epochs-1} ce={rec['train_ce']:.4f} kld={rec['train_kld']:.1f} "
            f"mu_acc={val_mu['token_acc']:.4f} (chunk4={val_mu['chunk4_exact_frac']:.3f}) "
            f"samp_acc={val_samp['token_acc']:.4f} {rec['sec']}s",
            flush=True,
        )

    if save_path:
        torch.save(
            {
                "vae": vae.state_dict(),
                "config": {
                    "vocab": vae.vocab,
                    "emb_dim": vae.emb_dim,
                    "hidden_dim": vae.hidden_dim,
                    "latent_dim": vae.latent_dim,
                    "patch_size": vae.patch_size,
                },
                "history": history,
            },
            save_path,
        )
    return history
