import torch
import torch.nn as nn
import torch.nn.functional as F
from .blocks import CausalCanonConv, GatedCanonMixer, RMSNorm, SwiGLU, FullAttention, MLAAttention, KernelLinearAttention, build_rope
from .byte_patch import ByteEngramTable, CausalByteNgramEmbedding, DynamicBytePatchVAE, EndToEndByteVAE, EngramGate, LatentFlowHead, LocalByteTransformer, MultiScaleByteStem
from .vae import CausalChunkVAE


def make_mixer(name, cfg, idx=None):
    dim = cfg["dim"]; nh = cfg["n_heads"]; kv = cfg.get("n_kv_heads") or nh
    rb = cfg.get("rope_base", 10000)
    ag = cfg.get("attn_gate", False)
    vr = cfg.get("value_residual", False)
    if name == "full":
        m = FullAttention(dim, nh, kv, cfg.get("window"), rb, qk_norm=cfg.get("qk_norm", False),
                          attn_gate=ag, value_residual=vr, layer_idx=idx)
        m.rope = True
        return m
    if name == "sliding_full":
        # Glimmer-style: 3 sliding-window + 1 full NoPE, repeating.
        if idx is not None and idx % 4 == 3:
            m = FullAttention(dim, nh, kv, None, rb, qk_norm=cfg.get("qk_norm", False), nope=True,
                              attn_gate=ag, value_residual=vr, layer_idx=idx)
        else:
            m = FullAttention(dim, nh, kv, cfg.get("sliding_window", 2048), rb, qk_norm=cfg.get("qk_norm", False),
                              attn_gate=ag, value_residual=vr, layer_idx=idx)
        m.rope = True
        return m
    if name in ("mla", "mla_sliding_full", "mla_nope"):
        is_nope = (name == "mla_nope") or ((name == "mla_sliding_full") and (idx is not None and idx % 4 == 3))
        win = None if (name in ("mla", "mla_nope") or is_nope) else cfg.get("sliding_window", 256)
        kv_stride = 1 if name == "mla_nope" else int(cfg.get("kv_share_stride", 1))
        share_prev = (kv_stride > 1) and (idx is not None) and ((idx % kv_stride) != 0)
        m = MLAAttention(
            dim=dim,
            n_heads=nh,
            kv_lora_rank=cfg.get("kv_lora_rank", 256),
            qk_nope_dim=cfg.get("qk_nope_dim", 64),
            qk_rope_dim=cfg.get("qk_rope_dim", 32),
            v_head_dim=cfg.get("v_head_dim", dim // nh),
            window=win,
            rope_base=rb,
            qk_norm=cfg.get("qk_norm", True),
            nope=is_nope,
            attn_gate=cfg.get("attn_gate", True),
            value_residual=cfg.get("value_residual", True),
            share_kv_from_prev=share_prev,
            layer_idx=idx,
        )
        m.rope = True
        return m
    if name == "canon":
        m = GatedCanonMixer(dim, kernel_size=int(cfg.get("canon_kernel", 4)))
        m.rope = False
        return m
    if name == "kernel":
        m = KernelLinearAttention(dim, nh, cfg.get("kernel_feature", "elu"), rb, cfg.get("kernel_qscale"))
        m.rope = True
        return m
    if name == "gdn":
        from .gdn import GatedDeltaNet

        m = GatedDeltaNet(hidden_size=dim, num_heads=nh, num_kv_heads=kv, mode="chunk",
                          conv_size=cfg.get("gdn_conv", 4), expand_k=cfg.get("gdn_expand_k", 0.75),
                          expand_v=cfg.get("gdn_expand_v", 1.5), use_mamba_gate=cfg.get("gdn_mamba_gate", True),
                          use_residual=False, synesthesia_gate=bool(cfg.get("synesthesia_gate", False)),
                          layer_idx=idx)
        m.rope = False
        return m
    raise ValueError(name)


def mixer_pattern(cfg):
    m = cfg.get("mixer", "full"); n = cfg["n_layers"]
    fe = cfg.get("full_every", 3)
    last_full = cfg.get("last_full", False)
    if m == "full":
        return ["full"] * n
    if m == "sliding_full":
        return ["sliding_full"] * n
    if m == "mla":
        return ["mla"] * n
    if m == "mla_sliding_full":
        return ["mla_sliding_full"] * n
    if m == "kernel":
        return ["kernel"] * n
    if m in ("hybrid", "hybrid_kernel"):
        types = ["full" if (i % fe == 0) else "kernel" for i in range(n)]
        if last_full:
            types[-1] = "full"
        return types
    if m == "gdn":
        return ["gdn"] * n
    if m == "hybrid_gdn":
        types = ["full" if (i % fe == 0) else "gdn" for i in range(n)]
        if last_full:
            types[-1] = "full"
        return types
    if m == "alloy_cra":
        # Alloy-161M heterogeneous 16L pattern: C R C R A C R R A C R R C R R A (terminates on R -> A).
        base = ["canon", "gdn", "canon", "gdn", "mla_nope",
                "canon", "gdn", "gdn", "mla_nope",
                "canon", "gdn", "gdn", "canon", "gdn", "gdn", "mla_nope"]
        if n == len(base):
            return base
        types = [base[i % len(base)] for i in range(n)]
        if n >= 2:
            types[-2] = "gdn"
            types[-1] = "mla_nope"
        return types
    raise ValueError("unknown mixer " + str(m))


class Block(nn.Module):
    def __init__(self, mixer, cfg):
        super().__init__()
        self.norm1 = RMSNorm(cfg["dim"])
        self.canon = CausalCanonConv(cfg["dim"], kernel_size=cfg.get("canon_kernel", 4)) if cfg.get("canon_conv", False) else None
        self.mixer = mixer
        self.norm2 = RMSNorm(cfg["dim"])
        self.ffn = SwiGLU(cfg["dim"], cfg.get("ffn_mult", 4))
        if cfg.get("residual_gates", False):
            # mHC-lite learnable per-layer residual skip scalars (initialized at 1.0 -> exact identity at step 0).
            self.res_alpha_attn = nn.Parameter(torch.ones(1))
            self.res_alpha_ffn = nn.Parameter(torch.ones(1))
        else:
            self.res_alpha_attn = None
            self.res_alpha_ffn = None

    def forward(self, x, cos, sin, v0=None, shared_c_kv=None, shared_k_pe=None):
        xn = self.norm1(x)
        if self.canon is not None:
            xn = xn + self.canon(xn)
        c_kv_out, k_pe_out = shared_c_kv, shared_k_pe
        if getattr(self.mixer, "accepts_shared_kv", False):
            skv = (shared_c_kv, shared_k_pe) if shared_c_kv is not None else None
            out, v0_out, (c_kv_out, k_pe_out) = self.mixer(xn, cos, sin, v0, skv)
        elif getattr(self.mixer, "accepts_v0", False):
            out, v0_out = self.mixer(xn, cos, sin, v0)
        elif getattr(self.mixer, "rope", True):
            raw = self.mixer(xn, cos, sin)
            out = raw[0] if isinstance(raw, tuple) else raw
            v0_out = v0
        else:
            raw = self.mixer(xn)
            out = raw[0] if isinstance(raw, tuple) else raw
            v0_out = v0
        if self.res_alpha_attn is not None:
            x = x + self.res_alpha_attn.to(out.dtype) * out
            ffn_out = self.ffn(self.norm2(x))
            x = x + self.res_alpha_ffn.to(ffn_out.dtype) * ffn_out
        else:
            x = x + out
            x = x + self.ffn(self.norm2(x))
        return x, v0_out, c_kv_out, k_pe_out

    def forward_cached(self, x, cos, sin, v0=None, shared_c_kv=None, shared_k_pe=None, state=None, reset_mask=None, doc_ids=None):
        c_st = None if state is None else state["canon"]
        kv_st = None if state is None else state["kv"]
        xn = self.norm1(x)
        if self.canon is not None:
            c_out, c_st = self.canon.forward_cached(xn, c_st)
            xn = xn + c_out
        skv = (shared_c_kv, shared_k_pe) if shared_c_kv is not None else None
        if reset_mask is not None and hasattr(self.mixer, "synesthesia_gate"):
            out, v0_out, (c_kv_out, k_pe_out), kv_st = self.mixer.forward_cached(xn, cos, sin, v0, skv, kv_st, reset_mask=reset_mask)
        elif doc_ids is not None and isinstance(self.mixer, FullAttention):
            out, v0_out, (c_kv_out, k_pe_out), kv_st = self.mixer.forward_cached(xn, cos, sin, v0, skv, kv_st, doc_ids=doc_ids)
        else:
            out, v0_out, (c_kv_out, k_pe_out), kv_st = self.mixer.forward_cached(xn, cos, sin, v0, skv, kv_st)
        if self.res_alpha_attn is not None:
            x = x + self.res_alpha_attn.to(out.dtype) * out
            ffn_out = self.ffn(self.norm2(x))
            x = x + self.res_alpha_ffn.to(ffn_out.dtype) * ffn_out
        else:
            x = x + out
            x = x + self.ffn(self.norm2(x))
        return x, v0_out, c_kv_out, k_pe_out, {"canon": c_st, "kv": kv_st}


class LM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg["dim"]; V = cfg["vocab"]; nh = cfg["n_heads"]
        self.head_dim = d // nh
        self.rope_dim = cfg.get("qk_rope_dim", 32) if cfg.get("mixer") in ("mla", "mla_sliding_full", "alloy_cra") else self.head_dim
        is_bpv = bool(cfg.get("byte_patch_vae", False))
        emb_dim = int(cfg.get("local_dim", 384)) if is_bpv else d
        self.tok = nn.Embedding(V, emb_dim)
        nn.init.normal_(self.tok.weight, std=0.02)
        self.types = mixer_pattern(cfg)
        self.blocks = nn.ModuleList([Block(make_mixer(t, cfg, i), cfg) for i, t in enumerate(self.types)])
        self.loop_repeats = int(cfg.get("loop_repeats", 1))
        self.latent_think_steps = int(cfg.get("latent_think_steps", 1))
        if self.loop_repeats > 1:
            lrng = cfg.get("loop_range", [len(self.blocks) // 4, 3 * len(self.blocks) // 4])
            self.loop_start, self.loop_end = int(lrng[0]), int(lrng[1])
            self.loop_step_emb = nn.Parameter(torch.zeros(self.loop_repeats, 1, 1, d))
            nn.init.normal_(self.loop_step_emb, std=0.01)
            self.loop_stem_gate = nn.Parameter(torch.zeros(self.loop_repeats - 1))
        elif self.latent_think_steps > 1:
            # Coconut-style continuous z-space thinking loop: projects trunk state back through the
            # continuous latent_dim bottleneck between recurrent passes over middle trunk blocks.
            lrng = cfg.get("loop_range", [len(self.blocks) // 4, 3 * len(self.blocks) // 4])
            self.think_start, self.think_end = int(lrng[0]), int(lrng[1])
            zdim = int(cfg.get("latent_dim", 256))
            self.think_down = nn.Linear(d, zdim, bias=False)
            self.think_norm = RMSNorm(zdim)
            self.think_up = nn.Linear(zdim, d, bias=False)
            self.think_step_emb = nn.Parameter(torch.zeros(self.latent_think_steps, 1, 1, d))
            # Gate initialized at -2.0 (sigmoid ~= 0.12) so step-0 starts smooth & stable.
            self.think_gate = nn.Parameter(torch.full((self.latent_think_steps - 1,), -2.0))
            if cfg.get("surprise_gated_think", False):
                # Learnable surprise sensitivity & threshold for dynamic per-patch latent thinking.
                self.surprise_scale = nn.Parameter(torch.tensor(2.0))
                self.surprise_thresh = nn.Parameter(torch.tensor(0.5))
            if cfg.get("harmonic_error_proj", False):
                # Harmonic (arXiv:2606.24650)-style causal prediction-error boost: amplifies patch-to-patch surprises.
                self.harmonic_gate = nn.Parameter(torch.tensor(0.1))
            nn.init.normal_(self.think_down.weight, std=0.02)
            nn.init.normal_(self.think_up.weight, std=0.01)
            nn.init.normal_(self.think_step_emb, std=0.01)
        self.norm = RMSNorm(d)
        self.head = nn.Linear(emb_dim, V, bias=False)
        if cfg.get("tie", True):
            self.head.weight = self.tok.weight

        if is_bpv:
            self.patch_size = int(cfg.get("patch_size", 4))
            self.latent_dim = int(cfg.get("latent_dim", 192))
            self.local_dim = emb_dim
            l_heads = int(cfg.get("local_n_heads", 6))
            l_win = int(cfg.get("local_window", 32))
            l_ffn = float(cfg.get("local_ffn_mult", 2.67))
            l_ckpt = bool(cfg.get("local_grad_checkpoint", cfg.get("grad_checkpoint", False)))
            use_canon = bool(cfg.get("canon_conv", False))
            if cfg.get("engram_buckets_per_head", 0) > 0:
                self.engram_table = ByteEngramTable(
                    buckets_per_head=cfg.get("engram_buckets_per_head", 16384),
                    head_dim=cfg.get("engram_head_dim", 64),
                )
                edim = self.engram_table.out_dim
                edrop = float(cfg.get("engram_dropout", 0.0))
                self.engram_gate_enc = EngramGate(edim, emb_dim, canon_k=4, dropout=edrop)
                self.engram_gate_dec = EngramGate(edim, emb_dim, canon_k=4, dropout=edrop)
            elif cfg.get("multiscale_byte_stem", False):
                self.byte_stem = MultiScaleByteStem(emb_dim, kernels=cfg.get("byte_stem_kernels", [2, 4, 8]))
            elif cfg.get("ngram_hash_buckets", 16384) > 0:
                self.ngram_emb = CausalByteNgramEmbedding(
                    emb_dim,
                    hash_buckets=cfg.get("ngram_hash_buckets", 16384),
                    orders=cfg.get("ngram_orders", [2, 3, 4]),
                )
                self.register_buffer("ngram_scale", torch.tensor(1.0))
            if float(cfg.get("jepa_weight", 0.0)) > 0.0 or cfg.get("surprise_gated_think", False):
                # JEPA continuous latent world-model heads: predict 1-patch and 2-patch ahead VAE latents.
                self.jepa_norm = RMSNorm(d)
                self.jepa_pred_1 = nn.Linear(d, self.latent_dim, bias=False)
                self.jepa_pred_2 = nn.Linear(d, self.latent_dim, bias=False)
                nn.init.normal_(self.jepa_pred_1.weight, std=0.02)
                nn.init.normal_(self.jepa_pred_2.weight, std=0.02)
            if float(cfg.get("latent_flow_weight", 0.0)) > 0.0:
                # exp8 Transfusion / Flow-JEPA continuous next-patch flow-matching head in z-space.
                self.latent_flow = LatentFlowHead(
                    cond_dim=d,
                    latent_dim=self.latent_dim,
                    hidden_mult=int(cfg.get("latent_flow_hidden_mult", 2)),
                )
            if float(cfg.get("mtp_bytes_weight", 0.0)) > 0.0:
                # Training-only Multi-Byte Future Prediction heads (t+2, t+3) — dropped at inference (0% runtime cost!).
                self.mtp_byte_h2 = nn.Linear(emb_dim, V, bias=False)
                self.mtp_byte_h3 = nn.Linear(emb_dim, V, bias=False)
                nn.init.normal_(self.mtp_byte_h2.weight, std=0.02)
                nn.init.normal_(self.mtp_byte_h3.weight, std=0.02)
            self.local_enc = LocalByteTransformer(
                emb_dim,
                n_layers=int(cfg.get("local_enc_layers", 2)),
                n_heads=l_heads,
                window=l_win,
                ffn_mult=l_ffn,
                rope_base=cfg.get("local_rope_base", 10000),
                qk_norm=cfg.get("qk_norm", True),
                attn_gate=cfg.get("attn_gate", True),
                grad_checkpoint=l_ckpt,
                canon_conv=use_canon,
            )
            self.dynamic_patch = bool(cfg.get("dynamic_patch", False))
            if self.dynamic_patch:
                self.dynamic_vae = DynamicBytePatchVAE(
                    emb_dim,
                    latent_dim=self.latent_dim,
                    target_stride=self.patch_size,
                    max_offset=int(cfg.get("dynamic_max_offset", 16)),
                    use_entropy_patch=bool(cfg.get("use_entropy_patch", False)),
                )
                self.latent_proj = nn.Linear(self.latent_dim, d, bias=False)
                nn.init.normal_(self.latent_proj.weight, std=0.02)
                self.trunk_to_local = nn.Linear(d, emb_dim, bias=False)
                nn.init.normal_(self.trunk_to_local.weight, std=0.02)
            else:
                self.byte_vae = EndToEndByteVAE(
                    emb_dim,
                    patch_size=self.patch_size,
                    latent_dim=self.latent_dim,
                    free_bits=float(cfg.get("vae_free_bits", 0.0)),
                    fsq_levels=int(cfg.get("vae_fsq_levels", 0)),
                    matryoshka=bool(cfg.get("vae_matryoshka", False)),
                    vicreg_weight=float(cfg.get("vae_vicreg_weight", 0.0)),
                )
                self.bos_latent = nn.Parameter(torch.zeros(1, 1, self.latent_dim))
                nn.init.normal_(self.bos_latent, std=0.02)
                self.latent_proj = nn.Linear(self.latent_dim, d, bias=False)
                nn.init.normal_(self.latent_proj.weight, std=0.02)
                self.trunk_to_slots = nn.Linear(d, self.patch_size * emb_dim, bias=False)
                nn.init.normal_(self.trunk_to_slots.weight, std=0.02)
            # Reuse DeepSeek Engram's context-aware dot-product gate + Canon conv (NO lookup table!)
            # to fuse global trunk slot guidance cleanly into the local byte state before local_dec.
            if cfg.get("context_fusion_gate", True):
                self.trunk_fusion_gate = EngramGate(emb_dim, emb_dim, canon_k=4, dropout=0.0)
            self.local_dec = LocalByteTransformer(
                emb_dim,
                n_layers=int(cfg.get("local_dec_layers", 2)),
                n_heads=l_heads,
                window=l_win,
                ffn_mult=l_ffn,
                rope_base=cfg.get("local_rope_base", 10000),
                qk_norm=cfg.get("qk_norm", True),
                attn_gate=cfg.get("attn_gate", True),
                grad_checkpoint=l_ckpt,
                canon_conv=use_canon,
            )
            self.out_norm = RMSNorm(emb_dim)

        elif cfg.get("latent"):
            self.patch_size = cfg.get("patch_size", 4)
            self.latent_dim = cfg.get("latent_dim", 96)
            vae_emb_dim = cfg.get("vae_emb_dim", 128)
            vae_hidden_dim = cfg.get("vae_hidden_dim", 256)
            self.vae = CausalChunkVAE(
                vocab=V,
                emb_dim=vae_emb_dim,
                hidden_dim=vae_hidden_dim,
                latent_dim=self.latent_dim,
                patch_size=self.patch_size,
            )
            if cfg.get("freeze_vae", True):
                for p in self.vae.parameters():
                    p.requires_grad_(False)
            self.bos_latent = nn.Parameter(torch.zeros(1, 1, self.latent_dim))
            nn.init.normal_(self.bos_latent, std=0.02)
            self.latent_proj = nn.Linear(self.latent_dim, d)
            nn.init.normal_(self.latent_proj.weight, std=0.02)
            nn.init.zeros_(self.latent_proj.bias)
            self.to_latent = nn.Linear(d, self.latent_dim)
            nn.init.normal_(self.to_latent.weight, std=0.02)
            nn.init.zeros_(self.to_latent.bias)
            self.vae_slot_proj = nn.Linear(vae_emb_dim, d, bias=False)
            nn.init.normal_(self.vae_slot_proj.weight, std=0.02)
            self.trunk_slot_proj = nn.Linear(d, self.patch_size * d, bias=False)
            nn.init.normal_(self.trunk_slot_proj.weight, std=0.02)
            self.lag_projs = nn.ModuleList([
                nn.Linear(d, d, bias=False) for _ in range(self.patch_size - 1)
            ])
            for lp in self.lag_projs:
                nn.init.normal_(lp.weight, std=0.02)
            self.readout_norm = RMSNorm(d)
            self.readout_ffn = SwiGLU(d, cfg.get("readout_ffn_mult", 2))
            self.out_norm = RMSNorm(d)
            if cfg.get("mtp_latent_weight", 0.0) > 0.0:
                self.mtp_fuse = nn.Linear(d + self.latent_dim, d, bias=False)
                nn.init.normal_(self.mtp_fuse.weight, std=0.02)
                self.mtp_norm = RMSNorm(d)
                self.to_latent_mtp = nn.Linear(d, self.latent_dim)
                nn.init.normal_(self.to_latent_mtp.weight, std=0.02)
                nn.init.zeros_(self.to_latent_mtp.bias)

    def _apply_logits_cap(self, logits):
        c = self.cfg.get("final_logit_softcapping")
        if c:
            return c * torch.tanh(logits / c)
        return logits

    def _run_block(self, block, h, cos, sin, v0, c_kv, k_pe, ckpt):
        if ckpt:
            return torch.utils.checkpoint.checkpoint(block, h, cos, sin, v0, c_kv, k_pe, use_reentrant=False)
        return block(h, cos, sin, v0, c_kv, k_pe)

    def _run_trunk(self, h, device, z_targets=None):
        cos, sin = build_rope(h.size(1), self.rope_dim, self.cfg.get("rope_base", 10000), device, h.dtype)
        ckpt = self.cfg.get("grad_checkpoint", False) and self.training
        v0 = c_kv = k_pe = None
        if self.loop_repeats <= 1 and self.latent_think_steps <= 1:
            for b in self.blocks:
                h, v0, c_kv, k_pe = self._run_block(b, h, cos, sin, v0, c_kv, k_pe, ckpt)
            return self.norm(h)

        if self.latent_think_steps > 1:
            s, e = self.think_start, self.think_end
            for i in range(s):
                h, v0, c_kv, k_pe = self._run_block(self.blocks[i], h, cos, sin, v0, c_kv, k_pe, ckpt)
            h_stem = h
            surprise_w = None
            if hasattr(self, "surprise_scale") and hasattr(self, "jepa_pred_1") and z_targets is not None and h.size(1) > 1:
                # Strictly causal surprise at trunk pos m: cosine error between pred(h_stem[m-1]) and actual z[m-1].
                pred_prev = self.jepa_pred_1(self.jepa_norm(h_stem[:, :-1])).float()
                actual_prev = z_targets[:, :h.size(1) - 1].detach().float()
                cos_err = 1.0 - F.cosine_similarity(pred_prev, actual_prev, dim=-1, eps=1e-6)  # (B, C)
                surprise_w = F.pad(cos_err, (1, 0), value=0.0).unsqueeze(-1)  # (B, C+1, 1), pos 0 = 0
            for step in range(self.latent_think_steps):
                if step > 0:
                    z_thought = F.silu(self.think_norm(self.think_down(h)))
                    delta = self.think_up(z_thought)
                    if surprise_w is not None:
                        g_logit = self.surprise_scale.float() * (surprise_w - self.surprise_thresh.float()) + self.think_gate[step - 1].float()
                        g = torch.sigmoid(g_logit).to(h.dtype)
                    else:
                        g = torch.sigmoid(self.think_gate[step - 1]).to(h.dtype)
                    h = h_stem + g * delta
                h = h + self.think_step_emb[step].to(h.dtype)
                c_kv_loop, k_pe_loop = c_kv, k_pe
                for i in range(s, e):
                    h, v0, c_kv_loop, k_pe_loop = self._run_block(
                        self.blocks[i], h, cos, sin, v0, c_kv_loop, k_pe_loop, ckpt
                    )
                c_kv, k_pe = c_kv_loop, k_pe_loop
            for i in range(e, len(self.blocks)):
                h, v0, c_kv, k_pe = self._run_block(self.blocks[i], h, cos, sin, v0, c_kv, k_pe, ckpt)
            return self.norm(h)

        s, e = self.loop_start, self.loop_end
        for i in range(s):
            h, v0, c_kv, k_pe = self._run_block(self.blocks[i], h, cos, sin, v0, c_kv, k_pe, ckpt)
        h_stem = h
        for r in range(self.loop_repeats):
            if r > 0:
                h = h + torch.tanh(self.loop_stem_gate[r - 1]).to(h.dtype) * h_stem
            h = h + self.loop_step_emb[r].to(h.dtype)
            for i in range(s, e):
                h, v0, c_kv, k_pe = self._run_block(self.blocks[i], h, cos, sin, v0, c_kv, k_pe, ckpt)
        for i in range(e, len(self.blocks)):
            h, v0, c_kv, k_pe = self._run_block(self.blocks[i], h, cos, sin, v0, c_kv, k_pe, ckpt)
        return self.norm(h)

    def can_patch_cache(self, batch_size=None):
        return (
            bool(self.cfg.get("byte_patch_vae", False))
            and self.loop_repeats <= 1
            and self.latent_think_steps <= 1
            and not hasattr(self, "engram_table")
            and not hasattr(self, "byte_stem")
            and all(hasattr(b.mixer, "forward_cached") for b in self.blocks)
        )

    def _run_trunk_cached(self, h, device, trunk_state=None, reset_mask=None, doc_ids=None):
        pos_offset = 0 if trunk_state is None else trunk_state["pos"]
        blk_states = [None] * len(self.blocks) if trunk_state is None else trunk_state["blocks"]
        cos, sin = build_rope(h.size(1), self.rope_dim, self.cfg.get("rope_base", 10000), device, h.dtype, offset=pos_offset)
        v0 = c_kv = k_pe = None
        new_states = []
        for blk, bst in zip(self.blocks, blk_states):
            h, v0, c_kv, k_pe, nst = blk.forward_cached(
                h, cos, sin, v0, c_kv, k_pe, bst, reset_mask=reset_mask, doc_ids=doc_ids
            )
            new_states.append(nst)
        return self.norm(h), {"pos": pos_offset + h.size(1), "blocks": new_states}

    def _stream_dynamic_single(self, idx_1b, cache=None, max_total_chunks=None, return_all=False, episodic_mem=None):
        """Incremental H-Net DynamicBytePatchVAE + trunk (GDN/Full/MLA) streaming for a single sequence (1, L_c)."""
        idx_1b = idx_1b.long()
        assert idx_1b.size(0) == 1
        L_c = idx_1b.size(1)
        device = idx_1b.device
        dv = self.dynamic_vae

        if cache is None:
            pos = 0
            emitted_chunks = 0
            cur_doc_id = 0
            cur_chunk_has_sep = False
            ngram_state = enc_state = trunk_state = fusion_state = dec_state = None
            router_prev_k = ent_prev_h = cur_trunk_local = None
            cur_offset = 0
        else:
            pos = cache["pos"]
            emitted_chunks = cache["emitted_chunks"]
            cur_doc_id = cache["cur_doc_id"]
            cur_chunk_has_sep = cache["cur_chunk_has_sep"]
            ngram_state = cache["ngram_state"]
            enc_state = cache["enc_state"]
            trunk_state = cache["trunk_state"]
            fusion_state = cache["fusion_state"]
            dec_state = cache["dec_state"]
            router_prev_k = cache["router_prev_k"]
            ent_prev_h = cache["ent_prev_h"]
            cur_trunk_local = cache["cur_trunk_local"]
            cur_offset = cache["cur_offset"]

        x = self.tok(idx_1b)
        if hasattr(self, "ngram_emb"):
            ng, ngram_state = self.ngram_emb.forward_cached(idx_1b, ngram_state)
            ns = getattr(self, "ngram_scale", None)
            if ns is not None:
                ng = ng * ns.to(ng.dtype)
            x = x + ng
        h_enc, enc_state = self.local_enc.forward_cached(x, enc_state)

        hn = dv.router_norm(h_enc)
        q = F.normalize(dv.router_q(hn).float(), dim=-1, eps=1e-6)
        k = F.normalize(dv.router_k(hn).float(), dim=-1, eps=1e-6)
        prev_k = torch.zeros_like(k[:, :1, :]) if router_prev_k is None else router_prev_k.to(device=device, dtype=k.dtype)
        k_prev = torch.cat([prev_k, k[:, :-1, :]], dim=1)
        router_prev_k = k[:, -1:, :].detach()
        cos_sim = (q * k_prev).sum(dim=-1)
        p = torch.sigmoid(3.0 * (0.5 * (1.0 - cos_sim) - 0.5) + dv.router_bias.float())
        b_raw = (p >= 0.5)
        if dv.entropy_patcher is not None:
            ep = dv.entropy_patcher
            elogits = ep.byte_head(ep.norm(h_enc))
            eprobs = F.softmax(elogits.float(), dim=-1)
            ent = -(eprobs * torch.log(eprobs.clamp_min(1e-8))).sum(dim=-1)
            p_ent = torch.zeros_like(ent[:, :1]) if ent_prev_h is None else ent_prev_h.to(device=device, dtype=ent.dtype)
            delta_h = ent - torch.cat([p_ent, ent[:, :-1]], dim=1)
            ent_prev_h = ent[:, -1:].detach()
            b_ent = (ent > ep.global_thresh) | (delta_h > ep.delta_thresh)
            if ep.max_patch > 0:
                gpos = torch.arange(pos, pos + L_c, device=device).unsqueeze(0)
                b_ent = b_ent | ((gpos % ep.max_patch) == 0)
            b_raw = b_raw | b_ent
        if pos == 0:
            b_raw = b_raw.clone()
            b_raw[:, 0] = True
        if max_total_chunks is not None:
            csum = emitted_chunks + b_raw.to(torch.int64).cumsum(dim=1)
            b_eff = b_raw & (csum <= max_total_chunks)
        else:
            b_eff = b_raw

        b_idx = b_eff[0].nonzero(as_tuple=False).flatten()
        M = int(b_idx.numel())
        use_doc_mask = bool(self.cfg.get("cross_doc_mask", False))
        reset_mask = None
        doc_ids = None
        if use_doc_mask:
            has_zero = bool((idx_1b == 0).any())
            if not cur_chunk_has_sep and not has_zero:
                if M > 0:
                    doc_ids = torch.full((1, M), cur_doc_id, device=device, dtype=torch.long)
            else:
                rm_list = []
                doc_list = []
                for t_i, (is_b, is_z) in enumerate(zip(b_eff[0].tolist(), (idx_1b[0] == 0).tolist())):
                    if is_b:
                        rm = bool(cur_chunk_has_sep) if (pos + t_i > 0) else False
                        if rm:
                            cur_doc_id += 1
                        cur_chunk_has_sep = bool(is_z)
                        rm_list.append(rm)
                        doc_list.append(cur_doc_id)
                    elif is_z:
                        cur_chunk_has_sep = True
                if M > 0:
                    if any(rm_list):
                        reset_mask = torch.tensor([rm_list], device=device, dtype=torch.bool)
                    doc_ids = torch.tensor([doc_list], device=device, dtype=torch.long)

        if M > 0:
            h_b = h_enc[:, b_idx, :]
            stats = dv.to_stats(dv.vae_norm(h_b))
            raw_mu, _ = stats.chunk(2, dim=-1)
            z_new = 6.0 * torch.tanh(raw_mu / 6.0)
            if episodic_mem is not None:
                z_new = episodic_mem(z_new)
            h_lat_new, trunk_state = self._run_trunk_cached(
                self.latent_proj(z_new), device, trunk_state, reset_mask=reset_mask, doc_ids=doc_ids
            )
            flow_steps = int(self.cfg.get("flow_infer_steps", 0))
            if flow_steps > 0 and hasattr(self, "latent_flow"):
                flow_tol = float(self.cfg.get("flow_infer_tol", 0.05))
                flow_alpha = float(self.cfg.get("flow_infer_alpha", 0.10))
                z_ref = self.latent_flow.sample_dynamic(h_lat_new, max_steps=flow_steps, tol=flow_tol)
                h_lat_new = h_lat_new + flow_alpha * self.latent_proj(z_ref)
            new_tl = self.trunk_to_local(h_lat_new)
            emitted_chunks += M

            if cur_trunk_local is None:
                pool = new_tl
                local_cidx = b_eff.to(torch.long).cumsum(dim=1) - 1
            else:
                pool = torch.cat([cur_trunk_local, new_tl], dim=1)
                local_cidx = b_eff.to(torch.long).cumsum(dim=1)
            gathered = pool.gather(1, local_cidx.unsqueeze(-1).expand(1, L_c, pool.size(-1)))
            starts = torch.cat([
                torch.tensor([-(cur_offset + 1)], device=device, dtype=torch.long),
                b_idx.to(torch.long),
            ], dim=0)
            byte_starts = starts[b_eff[0].to(torch.long).cumsum(dim=0)]
            offsets = torch.arange(L_c, device=device, dtype=torch.long) - byte_starts
            cur_offset = int(offsets[-1].item())
            offsets_clamped = offsets.clamp(0, dv.max_offset - 1).unsqueeze(0)
            cur_trunk_local = new_tl[:, -1:, :].detach()
            aligned = gathered + dv.offset_emb(offsets_clamped).to(gathered.dtype)
        else:
            offsets = cur_offset + torch.arange(1, L_c + 1, device=device, dtype=torch.long)
            cur_offset = int(offsets[-1].item())
            offsets_clamped = offsets.clamp(0, dv.max_offset - 1).unsqueeze(0)
            aligned = cur_trunk_local.expand(1, L_c, -1) + dv.offset_emb(offsets_clamped).to(cur_trunk_local.dtype)

        if hasattr(self, "trunk_fusion_gate"):
            dec_in, fusion_state = self.trunk_fusion_gate.forward_cached(h_enc, aligned, fusion_state)
        else:
            dec_in = h_enc + aligned
        h_dec, dec_state = self.local_dec.forward_cached(dec_in, dec_state)
        if return_all:
            logits = self._apply_logits_cap(self.head(self.out_norm(h_dec)))
        else:
            logits = self._apply_logits_cap(self.head(self.out_norm(h_dec[:, -1:, :]))).squeeze(1)

        new_cache = {
            "dynamic": True,
            "pos": pos + L_c,
            "emitted_chunks": emitted_chunks,
            "cur_doc_id": cur_doc_id,
            "cur_chunk_has_sep": cur_chunk_has_sep,
            "ngram_state": ngram_state,
            "enc_state": enc_state,
            "trunk_state": trunk_state,
            "fusion_state": fusion_state,
            "dec_state": dec_state,
            "router_prev_k": router_prev_k,
            "ent_prev_h": ent_prev_h,
            "cur_trunk_local": cur_trunk_local,
            "cur_offset": cur_offset,
            "last_z": z_new.detach() if M > 0 else None,
        }
        return logits, new_cache

    @torch.no_grad()
    def stream_byte_patch_vae(self, idx_chunk, cache=None, max_total_chunks=None, return_all=False, episodic_mem=None):
        """Stream an arbitrary-length byte chunk (e.g. 2KB slices over 100K+ bytes) in bounded local memory."""
        idx_chunk = idx_chunk.long()
        if getattr(self, "dynamic_patch", False):
            if idx_chunk.size(0) == 1:
                return self._stream_dynamic_single(
                    idx_chunk, cache=cache, max_total_chunks=max_total_chunks,
                    return_all=return_all, episodic_mem=episodic_mem
                )
            sub_caches = [None] * idx_chunk.size(0) if cache is None else cache["multi_dynamic"]
            outs, next_caches = [], []
            for b in range(idx_chunk.size(0)):
                lo, nc = self._stream_dynamic_single(
                    idx_chunk[b:b + 1], cache=sub_caches[b], max_total_chunks=max_total_chunks,
                    return_all=return_all, episodic_mem=episodic_mem
                )
                outs.append(lo)
                next_caches.append(nc)
            return torch.cat(outs, dim=0), {"multi_dynamic": next_caches}

        if cache is None and not return_all and episodic_mem is None:
            return self.prefill_byte_patch_vae(idx_chunk)
        outs = []
        if cache is None:
            lo, cache = self.prefill_byte_patch_vae(idx_chunk[:, :1])
            outs.append(lo.unsqueeze(1))
            start = 1
        else:
            start = 0
        for t in range(start, idx_chunk.size(1)):
            lo, cache = self.step_byte_patch_vae(idx_chunk[:, t:t + 1], cache)
            outs.append(lo.unsqueeze(1))
        all_lo = torch.cat(outs, dim=1)
        return (all_lo if return_all else all_lo[:, -1, :]), cache

    @torch.no_grad()
    def prefill_byte_patch_vae(self, idx):
        """Prefill full prompt once; returns (last_logits (B, 256), cache). Subsequent bytes run trunk 1x per patch."""
        if getattr(self, "dynamic_patch", False):
            return self.stream_byte_patch_vae(idx, cache=None, return_all=False)
        idx = idx.long()
        B, L = idx.shape
        S = self.patch_size
        C = L // S

        x = self.tok(idx)
        ngram_state = None
        if hasattr(self, "ngram_emb"):
            ng, ngram_state = self.ngram_emb.forward_cached(idx, None)
            ns = getattr(self, "ngram_scale", None)
            if ns is not None:
                ng = ng * ns.to(ng.dtype)
            x = x + ng
        h_enc, enc_state = self.local_enc.forward_cached(x, None)

        z_chunks, _, _, _ = self.byte_vae(h_enc, sample=False)
        if z_chunks is not None:
            bos = self.bos_latent.expand(B, 1, -1).to(dtype=z_chunks.dtype)
            z_in = torch.cat([bos, z_chunks], dim=1)
        else:
            z_in = self.bos_latent.expand(B, 1, -1).to(dtype=h_enc.dtype)

        h_lat, trunk_state = self._run_trunk_cached(self.latent_proj(z_in), idx.device, None)
        slots = self.trunk_to_slots(h_lat).view(B, C + 1, S, self.local_dim)
        aligned = slots.reshape(B, (C + 1) * S, self.local_dim)[:, 1:L + 1, :]

        fusion_state = None
        if hasattr(self, "trunk_fusion_gate"):
            dec_in, fusion_state = self.trunk_fusion_gate.forward_cached(h_enc, aligned, None)
        else:
            dec_in = h_enc + aligned
        h_dec, dec_state = self.local_dec.forward_cached(dec_in, None)
        logits = self._apply_logits_cap(self.head(self.out_norm(h_dec[:, -1:, :]))).squeeze(1)

        cache = {
            "pos": L,
            "ngram_state": ngram_state,
            "enc_state": enc_state,
            "trunk_state": trunk_state,
            "fusion_state": fusion_state,
            "dec_state": dec_state,
            "pending_h_enc": h_enc[:, C * S:, :].detach(),
            "cur_slots": slots[:, -1, :, :].detach(),
        }
        return logits, cache

    @torch.no_grad()
    def step_byte_patch_vae(self, next_byte, cache):
        """O(1) local byte decode step; invokes the deep trunk ONLY on patch/dynamic boundaries."""
        if next_byte.ndim == 1:
            next_byte = next_byte.unsqueeze(1)
        next_byte = next_byte.long()
        if getattr(self, "dynamic_patch", False):
            return self.stream_byte_patch_vae(next_byte, cache=cache, return_all=False)
        B = next_byte.size(0)
        S = self.patch_size
        t = cache["pos"]

        x = self.tok(next_byte)
        if hasattr(self, "ngram_emb"):
            ng, cache["ngram_state"] = self.ngram_emb.forward_cached(next_byte, cache["ngram_state"])
            ns = getattr(self, "ngram_scale", None)
            if ns is not None:
                ng = ng * ns.to(ng.dtype)
            x = x + ng
        h_enc_t, cache["enc_state"] = self.local_enc.forward_cached(x, cache["enc_state"])

        pending = torch.cat([cache["pending_h_enc"], h_enc_t], dim=1)
        if pending.size(1) == S:
            z_new, _, _, _ = self.byte_vae(pending, sample=False)
            h_lat_new, cache["trunk_state"] = self._run_trunk_cached(
                self.latent_proj(z_new), next_byte.device, cache["trunk_state"]
            )
            cache["cur_slots"] = self.trunk_to_slots(h_lat_new).view(B, S, self.local_dim).detach()
            pending = pending[:, :0, :]
        cache["pending_h_enc"] = pending.detach()

        slot_idx = (t + 1) % S
        aligned_t = cache["cur_slots"][:, slot_idx:slot_idx + 1, :]
        if hasattr(self, "trunk_fusion_gate"):
            dec_in, cache["fusion_state"] = self.trunk_fusion_gate.forward_cached(
                h_enc_t, aligned_t, cache["fusion_state"]
            )
        else:
            dec_in = h_enc_t + aligned_t
        h_dec_t, cache["dec_state"] = self.local_dec.forward_cached(dec_in, cache["dec_state"])
        cache["pos"] = t + 1
        return self._apply_logits_cap(self.head(self.out_norm(h_dec_t))).squeeze(1), cache

    def _forward_latent(self, idx):
        B, L = idx.shape
        S = self.patch_size
        C = L // S
        if C > 0:
            if self.cfg.get("freeze_vae", True):
                with torch.no_grad():
                    self.vae.eval()
                    mu, lv = self.vae.encode(idx[:, :C * S])
            else:
                mu, lv = self.vae.encode(idx[:, :C * S])
            noise = self.cfg.get("latent_noise", 0.0)
            if self.training and noise > 0.0:
                z_chunks = mu + noise * torch.randn_like(mu) * torch.exp(0.5 * lv)
            else:
                z_chunks = mu
            bos = self.bos_latent.expand(B, 1, -1).to(dtype=z_chunks.dtype)
            z_in = torch.cat([bos, z_chunks], dim=1)
        else:
            mu = None
            z_in = self.bos_latent.expand(B, 1, -1)

        h_lat = self._run_trunk(self.latent_proj(z_in), idx.device)

        z_pred = self.to_latent(h_lat)
        vae_slots = self.vae.decode_features(z_pred)
        slots = self.vae_slot_proj(vae_slots) + self.trunk_slot_proj(h_lat).view(B, C + 1, S, -1)
        aligned = slots.reshape(B, (C + 1) * S, -1)[:, 1:L + 1, :]

        e = self.tok(idx)
        pos_r = (torch.arange(L, device=idx.device) + 1) % S
        u = aligned
        for k, proj in enumerate(self.lag_projs):
            if k == 0:
                e_lag = e
            elif L > k:
                e_lag = F.pad(e[:, :-k, :], (0, 0, k, 0))
            else:
                e_lag = torch.zeros_like(e)
            valid = (pos_r > k).to(u.dtype)[None, :, None]
            u = u + valid * proj(e_lag)
        u = u + self.readout_ffn(self.readout_norm(u))
        h = self.out_norm(u)
        return h, h_lat, z_pred, mu

    def set_engram_enabled(self, enabled: bool):
        for name in ("engram_gate_enc", "engram_gate_dec"):
            if hasattr(self, name):
                getattr(self, name).enabled = bool(enabled)

    def _forward_byte_patch_vae(self, idx):
        B, L = idx.shape
        x = self.tok(idx)
        engram = None
        if hasattr(self, "engram_table"):
            engram = self.engram_table(idx)
        elif hasattr(self, "byte_stem"):
            x = self.byte_stem(x)
        elif hasattr(self, "ngram_emb"):
            ns = getattr(self, "ngram_scale", None)
            if ns is None:
                x = x + self.ngram_emb(idx)
            else:
                x = x + self.ngram_emb(idx) * ns.to(x.dtype)
        h_enc = self.local_enc(x)
        if engram is not None:
            h_enc = self.engram_gate_enc(h_enc, engram)

        jepa_loss = None
        self._last_flow_loss = None
        if getattr(self, "dynamic_patch", False):
            z, mu_lat, _, kld_per_byte, aux = self.dynamic_vae.route_and_encode(
                h_enc, sample=self.cfg.get("vae_sample", True)
            )
            echo_p = float(self.cfg.get("echo_noise_prob", 0.0))
            if self.training and echo_p > 0.0:
                echo_std = float(self.cfg.get("echo_noise_std", 0.25))
                emask = (torch.rand(z.shape[:2], device=z.device) < echo_p).unsqueeze(-1)
                z = z + emask.to(z.dtype) * (echo_std * torch.randn_like(z))
            if self.cfg.get("cross_doc_mask", False) and z.size(1) >= 2:
                Lp = z.size(1)
                chunk_sep = torch.zeros((B, Lp), device=idx.device, dtype=torch.long)
                chunk_sep.scatter_add_(1, aux["chunk_idx"], (idx == 0).long())
                chunk_has_sep = chunk_sep > 0
                doc_ids = F.pad(chunk_has_sep.long().cumsum(dim=1)[:, :-1], (1, 0), value=0)
                caus = torch.tril(torch.ones((Lp, Lp), device=idx.device, dtype=torch.bool))
                dmask = (caus.unsqueeze(0).unsqueeze(0) & (doc_ids[:, None, :, None] == doc_ids[:, None, None, :])) | torch.eye(Lp, device=idx.device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
                rmask = F.pad(chunk_has_sep[:, :-1], (1, 0), value=False)
                for b in self.blocks:
                    b.mixer._doc_mask = dmask
                    b.mixer._reset_mask = rmask
                try:
                    h_lat = self._run_trunk(self.latent_proj(z), idx.device, z_targets=mu_lat)
                finally:
                    for b in self.blocks:
                        b.mixer._doc_mask = None
                        b.mixer._reset_mask = None
            else:
                h_lat = self._run_trunk(self.latent_proj(z), idx.device, z_targets=mu_lat)
            flow_steps = int(self.cfg.get("flow_infer_steps", 0))
            if (not self.training) and flow_steps > 0 and hasattr(self, "latent_flow"):
                flow_tol = float(self.cfg.get("flow_infer_tol", 0.05))
                flow_alpha = float(self.cfg.get("flow_infer_alpha", 0.10))
                z_ref = self.latent_flow.sample_dynamic(h_lat, max_steps=flow_steps, tol=flow_tol)
                h_lat = h_lat + flow_alpha * self.latent_proj(z_ref)
            aligned = self.dynamic_vae.upsample(self.trunk_to_local(h_lat), aux)
            ratio_loss = aux["ratio_loss"]
            if hasattr(self, "jepa_pred_1") and mu_lat is not None and mu_lat.size(1) >= 2:
                jn = self.jepa_norm(h_lat)
                p1 = self.jepa_pred_1(jn[:, :-1]).float()
                t1 = mu_lat[:, 1:].detach().float()
                jepa_loss = (1.0 - F.cosine_similarity(p1, t1, dim=-1, eps=1e-6)).mean()
            if self.training and hasattr(self, "latent_flow") and mu_lat is not None and mu_lat.size(1) >= 2:
                self._last_flow_loss = self.latent_flow.loss(h_lat[:, :-1], mu_lat[:, 1:])
        else:
            S = self.patch_size
            C = L // S
            z_chunks, mu, lv, kld_per_byte = self.byte_vae(h_enc, sample=self.cfg.get("vae_sample", True))
            if z_chunks is not None:
                echo_p = float(self.cfg.get("echo_noise_prob", 0.0))
                if self.training and echo_p > 0.0:
                    echo_std = float(self.cfg.get("echo_noise_std", 0.25))
                    emask = (torch.rand(z_chunks.shape[:2], device=z_chunks.device) < echo_p).unsqueeze(-1)
                    z_chunks = z_chunks + emask.to(z_chunks.dtype) * (echo_std * torch.randn_like(z_chunks))
                bos = self.bos_latent.expand(B, 1, -1).to(dtype=z_chunks.dtype)
                z_in = torch.cat([bos, z_chunks], dim=1)
            else:
                z_in = self.bos_latent.expand(B, 1, -1).to(dtype=h_enc.dtype)

            if hasattr(self, "harmonic_gate") and z_in.size(1) > 1:
                z_delta = F.pad(z_in[:, 1:] - z_in[:, :-1], (0, 0, 1, 0), value=0.0)
                z_in = z_in + torch.tanh(self.harmonic_gate).to(z_in.dtype) * z_delta
            if self.cfg.get("cross_doc_mask", False) and C >= 1:
                # Supra2.6-style strict cross-document masking across 0x00 separators (0 extra params).
                patch_has_sep = (idx[:, :C * S].view(B, C, S) == 0).any(dim=-1).long()
                doc_ids = F.pad(patch_has_sep.cumsum(dim=1), (1, 0), value=0)  # (B, C+1), strictly causal
                Lp = C + 1
                caus = torch.tril(torch.ones((Lp, Lp), device=idx.device, dtype=torch.bool))
                dmask = caus.unsqueeze(0).unsqueeze(0) & (doc_ids[:, None, :, None] == doc_ids[:, None, None, :])
                # Ensure every query attends at least to itself to avoid NaN softmax.
                eye = torch.eye(Lp, device=idx.device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
                dmask = dmask | eye
                rmask = F.pad(patch_has_sep, (1, 0), value=0).to(torch.bool)  # (B, C+1), 1 at doc transitions
                for b in self.blocks:
                    b.mixer._doc_mask = dmask
                    b.mixer._reset_mask = rmask
                try:
                    h_lat = self._run_trunk(self.latent_proj(z_in), idx.device, z_targets=mu)
                finally:
                    for b in self.blocks:
                        b.mixer._doc_mask = None
                        b.mixer._reset_mask = None
            else:
                h_lat = self._run_trunk(self.latent_proj(z_in), idx.device, z_targets=mu)
            flow_steps = int(self.cfg.get("flow_infer_steps", 0))
            if (not self.training) and flow_steps > 0 and hasattr(self, "latent_flow"):
                flow_tol = float(self.cfg.get("flow_infer_tol", 0.05))
                flow_alpha = float(self.cfg.get("flow_infer_alpha", 0.10))
                z_ref = self.latent_flow.sample_dynamic(h_lat, max_steps=flow_steps, tol=flow_tol)
                h_lat = h_lat + flow_alpha * self.latent_proj(z_ref)
            slots = self.trunk_to_slots(h_lat).view(B, C + 1, S, self.local_dim)
            # Position t predicts byte t+1 (in chunk (t+1)//S, slot (t+1)%S); h_lat[:, m] saw only bytes < S*m <= t.
            aligned = slots.reshape(B, (C + 1) * S, self.local_dim)[:, 1:L + 1, :]
            ratio_loss = None
            if hasattr(self, "jepa_pred_1") and mu is not None and C >= 1:
                # h_lat[:, m] saw patches < m -> predicts mu[:, m] (1-patch ahead) and mu[:, m+1] (2-patches ahead).
                jn = self.jepa_norm(h_lat)
                p1 = self.jepa_pred_1(jn[:, :C]).float()
                l1 = (1.0 - F.cosine_similarity(p1, mu.detach().float(), dim=-1, eps=1e-6)).mean()
                if C >= 2:
                    p2 = self.jepa_pred_2(jn[:, :C - 1]).float()
                    l2 = (1.0 - F.cosine_similarity(p2, mu[:, 1:].detach().float(), dim=-1, eps=1e-6)).mean()
                    jepa_loss = 0.6 * l1 + 0.4 * l2
                else:
                    jepa_loss = l1
            if self.training and hasattr(self, "latent_flow") and mu is not None and C >= 1:
                # Strictly causal: h_lat[:, m] saw patches < m -> denoises continuous target mu[:, m].
                self._last_flow_loss = self.latent_flow.loss(h_lat[:, :C], mu)

        if hasattr(self, "trunk_fusion_gate"):
            dec_in = self.trunk_fusion_gate(h_enc, aligned)
        else:
            dec_in = h_enc + aligned
        if engram is not None:
            # Global trunk state + local context queries the Engram memory right before local byte decoding.
            dec_in = self.engram_gate_dec(dec_in, engram)
        h_dec = self.local_dec(dec_in)
        return self.out_norm(h_dec), kld_per_byte, ratio_loss, jepa_loss

    def forward(self, idx, targets=None, mask=None):
        idx = idx.long()
        kld_per_byte = None
        ratio_loss = None
        jepa_loss = None
        if self.cfg.get("byte_patch_vae"):
            h_lat = z_pred = mu = None
            h, kld_per_byte, ratio_loss, jepa_loss = self._forward_byte_patch_vae(idx)
        elif self.cfg.get("latent"):
            h, h_lat, z_pred, mu = self._forward_latent(idx)
        else:
            h_lat = z_pred = mu = None
            h = self._run_trunk(self.tok(idx), idx.device)

        if targets is None:
            return self._apply_logits_cap(self.head(h))

        fh = h[..., :-1, :].reshape(-1, h.size(-1))
        ft = targets[..., 1:].reshape(-1).long()
        fm = None if mask is None else mask[..., 1:].reshape(-1)
        n_tok = fh.size(0)
        z_coeff = self.cfg.get("z_loss", 0.0)
        denom = (fm.sum() + 1e-6) if fm is not None else max(1, n_tok)
        if self.cfg.get("vocab", 32768) <= 1024:
            # Small vocab (e.g. 256 raw bytes): single fused projection (~16 MB) avoids 16x chunk loop overhead.
            lg = self._apply_logits_cap(self.head(fh))
            ce = F.cross_entropy(lg, ft, reduction="none")
            if fm is not None:
                ce = ce * fm
            loss = ce.sum() / denom
            if z_coeff:
                loss = loss + z_coeff * (lg.float().logsumexp(-1).square().sum() / max(1, n_tok))
            mh_w = float(self.cfg.get("multihot_lookahead_weight", 0.0))
            if mh_w > 0.0 and self.training and targets.size(-1) > 2:
                # Supra2.6-style multi-byte horizon target: soft bag over next k bytes (zero extra inference params).
                mh_k = int(self.cfg.get("multihot_k", 4))
                B_sz, Lm1 = targets.size(0), targets.size(1) - 1
                lg_3d = lg.view(B_sz, Lm1, -1).float()
                log_p = F.log_softmax(lg_3d, dim=-1)
                bag = torch.zeros_like(log_p)
                cnt = torch.zeros((B_sz, Lm1, 1), device=lg.device, dtype=torch.float32)
                for off in range(1, mh_k + 1):
                    if off >= targets.size(1):
                        break
                    end_i = targets.size(1) - off
                    use_len = min(Lm1, end_i)
                    tg_off = targets[:, off:off + use_len].long().unsqueeze(-1)
                    bag[:, :use_len].scatter_add_(2, tg_off, torch.ones_like(tg_off, dtype=torch.float32))
                    cnt[:, :use_len] += 1.0
                bag = (bag > 0).float()
                bag = bag / bag.sum(dim=-1, keepdim=True).clamp_min(1.0)
                mh_loss = -(bag * log_p).sum(dim=-1)
                if fm is not None:
                    mh_m = fm.view(B_sz, Lm1)
                    mh_loss = (mh_loss * mh_m).sum() / (mh_m.sum() + 1e-6)
                else:
                    mh_loss = mh_loss.mean()
                loss = loss + mh_w * mh_loss
        else:
            chunk = 2048
            ce_parts = []
            z_parts = []
            for s in range(0, n_tok, chunk):
                lg = self._apply_logits_cap(self.head(fh[s:s + chunk]))
                ce = F.cross_entropy(lg, ft[s:s + chunk], reduction="none")
                if fm is not None:
                    ce = ce * fm[s:s + chunk]
                ce_parts.append(ce.sum())
                if z_coeff:
                    z_parts.append(lg.logsumexp(-1).square().sum())
            loss = torch.stack(ce_parts).sum() / denom
            if z_coeff:
                loss = loss + z_coeff * (torch.stack(z_parts).sum() / max(1, n_tok))
        kl_beta = self.cfg.get("vae_kl_beta", 0.0)
        if kl_beta and kld_per_byte is not None:
            loss = loss + kl_beta * kld_per_byte
        ratio_alpha = self.cfg.get("dynamic_ratio_weight", 0.03)
        if ratio_alpha and ratio_loss is not None:
            loss = loss + ratio_alpha * ratio_loss
        jepa_w = float(self.cfg.get("jepa_weight", 0.0))
        if jepa_w and jepa_loss is not None:
            loss = loss + jepa_w * jepa_loss
        flow_w = float(self.cfg.get("latent_flow_weight", 0.0))
        if flow_w and getattr(self, "_last_flow_loss", None) is not None:
            loss = loss + flow_w * self._last_flow_loss
            self._last_flow_loss = None
        mtp_bw = float(self.cfg.get("mtp_bytes_weight", 0.0))
        if mtp_bw and hasattr(self, "mtp_byte_h2") and targets is not None and targets.size(1) >= 4:
            # Position t predicts byte t+2 and t+3 using training-only auxiliary heads (0% inference cost).
            l_b2 = F.cross_entropy(self._apply_logits_cap(self.mtp_byte_h2(h[:, :-2])).reshape(-1, self.cfg["vocab"]), targets[:, 2:].long().reshape(-1))
            l_b3 = F.cross_entropy(self._apply_logits_cap(self.mtp_byte_h3(h[:, :-3])).reshape(-1, self.cfg["vocab"]), targets[:, 3:].long().reshape(-1))
            loss = loss + mtp_bw * (0.6 * l_b2 + 0.4 * l_b3)
        lat_w = self.cfg.get("latent_mse_weight", 0.0)
        if lat_w and z_pred is not None and mu is not None:
            loss = loss + lat_w * F.mse_loss(z_pred[:, :mu.size(1)].float(), mu.detach().float())
        mtp_w = self.cfg.get("mtp_latent_weight", 0.0)
        if mtp_w and hasattr(self, "to_latent_mtp") and h_lat is not None and mu is not None and mu.size(1) >= 2:
            cm1 = mu.size(1) - 1
            fused = F.silu(self.mtp_fuse(torch.cat([h_lat[:, :cm1], mu[:, :cm1].detach().to(h_lat.dtype)], dim=-1)))
            z_mtp = self.to_latent_mtp(self.mtp_norm(fused))
            loss = loss + mtp_w * F.mse_loss(z_mtp.float(), mu[:, 1:].detach().float())
        return loss
