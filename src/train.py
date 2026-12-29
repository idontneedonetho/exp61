import json, math, os, random, time
import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from .common import count_params, count_trainable_params
from .models.gpt import LM
from .eval import evaluate, normalize_state_dict
from .muon import Muon


def unwrap_model(model):
    while hasattr(model, "_orig_mod") or hasattr(model, "module"):
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
        if hasattr(model, "module"):
            model = model.module
    return model


def is_muon_matrix(name, param):
    """Only hidden block/FFN 2D matrices belong on Muon; embeddings, heads, projections, and norms stay on AdamW."""
    if param.ndim != 2 or not param.requires_grad:
        return False
    return (
        name.startswith("blocks.")
        or name.startswith("readout_ffn.")
        or name.startswith("local_enc.blocks.")
        or name.startswith("local_dec.blocks.")
    )


def precision_settings(dtype, device):
    if device not in ("cuda", "xpu"):
        return False, None, False
    if dtype == "bf16":
        return True, torch.bfloat16, False
    if dtype == "fp16":
        return True, torch.float16, True
    if dtype in ("fp32", "float32"):
        return False, None, False
    raise ValueError("unsupported training dtype " + str(dtype))


def cosine_lr(step, warmup, total, lr, min_lr):
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, (total - warmup))
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * min(1.0, p)))


def wsd_lr(step, warmup, total, lr, min_lr, decay_frac=0.25):
    """Warmup-Stable-Decay LR schedule (Supra2.7 / MiniCPM / TinyNX): ideal for multi-session pretraining + quality cooldown."""
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    decay_steps = max(1, int(total * float(decay_frac)))
    decay_start = max(warmup, total - decay_steps)
    if step < decay_start:
        return lr
    p = min(1.0, (step - decay_start) / max(1, total - decay_start))
    return lr + p * (min_lr - lr)


def scheduled_lr(step, warmup, total, lr, min_lr, schedule="cosine", decay_frac=0.25):
    if schedule == "wsd":
        return wsd_lr(step, warmup, total, lr, min_lr, decay_frac=decay_frac)
    if schedule == "cooldown":
        # Linear decay from lr -> min_lr across the dedicated cooldown session.
        p = min(1.0, step / max(1, total - 1))
        return lr + p * (min_lr - lr)
    return cosine_lr(step, warmup, total, lr, min_lr)


def train_variant(cfg, device, tr_ids, tr_mask, va_ids, va_mask, seed=13, pretrained_vae_state=None):
    ddp = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if ddp else 0
    world_size = torch.distributed.get_world_size() if ddp else 1
    is_master = rank == 0

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = LM(cfg["model"])
    if pretrained_vae_state is not None and hasattr(model, "vae"):
        vae_sd = pretrained_vae_state["vae"] if isinstance(pretrained_vae_state, dict) and "vae" in pretrained_vae_state else pretrained_vae_state
        model.vae.load_state_dict(vae_sd, strict=True)
    initial_checkpoint = cfg.get("initial_checkpoint")
    if initial_checkpoint:
        state = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(normalize_state_dict(state), strict=True)
    model = model.to(device)
    n_total = count_params(model)
    n = count_trainable_params(model)

    tr = cfg["train"]
    if tr.get("compile") and str(device) != "cpu":
        try:
            model = torch.compile(model, fullgraph=False, dynamic=False)
            if is_master:
                print("[train] torch.compile enabled", flush=True)
        except Exception as exc:
            if is_master:
                print(f"[train] torch.compile failed, continuing eager: {exc}", flush=True)
    if ddp:
        if str(device).startswith("cuda"):
            dev_idx = int(str(device).split(":")[-1]) if ":" in str(device) else rank
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev_idx])
        else:
            model = torch.nn.parallel.DistributedDataParallel(model)
        # Distinct batch streams per DDP rank after identical weight init.
        random.seed(seed + rank * 9973)
        np.random.seed(seed + rank * 9973)

    out = tr.get("out", "runs")
    if is_master:
        os.makedirs(out, exist_ok=True)
    dev_type = str(device).split(":")[0]
    use_amp, amp_dtype, use_scaler = precision_settings(tr.get("dtype", "bf16"), dev_type)
    scaler = torch.amp.GradScaler(dev_type, enabled=use_scaler)
    dt = dev_type if dev_type != "cpu" else "cpu"

    raw_model = unwrap_model(model)
    trainable_named = [(name, p) for name, p in raw_model.named_parameters() if p.requires_grad]
    trainable_params = [p for _, p in trainable_named]

    if tr.get("optimizer") == "muon":
        muon_params = [p for name, p in trainable_named if is_muon_matrix(name, p)]
        adam_params = [p for name, p in trainable_named if not is_muon_matrix(name, p)]
        opts, opt_bases = [], []
        if muon_params:
            opts.append(Muon(muon_params, lr=tr.get("muon_lr", 0.03), wd=tr.get("weight_decay", 0.1),
                             momentum=tr.get("muon_momentum", 0.95), spectral_clip=tr.get("muon_spectral_clip")))
            opt_bases.append((tr.get("muon_lr", 0.03), tr.get("muon_min_lr", tr.get("muon_lr", 0.03) * 0.1)))
        if adam_params:
            opts.append(torch.optim.AdamW(adam_params, lr=tr["lr"], betas=(0.9, 0.95),
                                          weight_decay=tr.get("weight_decay", 0.1)))
            opt_bases.append((tr["lr"], tr.get("min_lr", tr["lr"] * 0.1)))
    else:
        opts = [torch.optim.AdamW(trainable_params, lr=tr["lr"], betas=(0.9, 0.95),
                                  weight_decay=tr.get("weight_decay", 0.1))]
        opt_bases = [(tr["lr"], tr.get("min_lr", tr["lr"] * 0.1))]

    B, L, ga = tr["batch"], cfg["data"]["seq_len"], tr.get("grad_acc", 1)
    tokens_per_step = B * L * ga * world_size
    tokens = tr.get("tokens")
    steps = tokens // tokens_per_step if tokens is not None else tr["steps"]
    warmup = int(tr.get("warmup_frac", 0.02) * steps) if "warmup_frac" in tr else tr.get("warmup", 20)
    eval_every = tr.get("eval_every", 100); clip = tr.get("grad_clip", 1.0)
    N = tr_ids.shape[0]
    t0 = time.time(); seen_tok = 0; best = float("inf"); last_val = float("inf")
    lr_sched = tr.get("lr_schedule", "cosine")
    decay_frac = tr.get("decay_frac", 0.25)
    logf = open(os.path.join(out, "train.log.jsonl"), "w") if is_master else None
    for step in range(steps):
        for oi, (base, min_lr) in enumerate(opt_bases):
            for pg in opts[oi].param_groups:
                pg["lr"] = scheduled_lr(step, warmup, steps, base, min_lr, schedule=lr_sched, decay_frac=decay_frac)
        for o in opts:
            o.zero_grad(set_to_none=True)
        acc_loss = 0.0
        for micro in range(ga):
            idx = np.random.randint(0, N, size=B)
            x = torch.from_numpy(np.array(tr_ids[idx], copy=True)).to(device, non_blocking=True)
            m = torch.from_numpy(np.array(tr_mask[idx], copy=True)).to(device, non_blocking=True)
            sync_ctx = model.no_sync() if (ddp and micro + 1 < ga) else torch.enable_grad()
            with sync_ctx:
                if use_amp:
                    with torch.autocast(device_type=dt, dtype=amp_dtype):
                        loss = model(x, x, m)
                else:
                    loss = model(x, x, m)
                scaled_loss = loss / ga
                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
            acc_loss += float(loss.detach())
        if use_scaler:
            for o in opts:
                scaler.unscale_(o)
        clip_grad_norm_(trainable_params, clip)
        if use_scaler:
            for o in opts:
                scaler.step(o)
            scaler.update()
        else:
            for o in opts:
                o.step()
        seen_tok += tokens_per_step
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            if ddp:
                torch.distributed.barrier()
            if is_master:
                eval_mod = unwrap_model(model)
                eval_mod.eval()
                if use_amp:
                    with torch.autocast(device_type=dt, dtype=amp_dtype):
                        val = evaluate(eval_mod, va_ids, va_mask, tr.get("eval_batch", B), device,
                                       tr.get("eval_max_batches"))
                else:
                    val = evaluate(eval_mod, va_ids, va_mask, tr.get("eval_batch", B), device,
                                   tr.get("eval_max_batches"))
                t = time.time() - t0
                tps = seen_tok / max(t, 1e-6)
                rec = dict(step=step + 1, tokens=seen_tok, train_loss=round(acc_loss / ga, 5),
                           val_loss=round(val, 5), lr=round(opts[0].param_groups[0]["lr"], 7), tps=round(tps, 1))
                logf.write(json.dumps(rec) + "\n"); logf.flush()
                last_val = val
                if val < best:
                    best = val
                    torch.save(eval_mod.state_dict(), os.path.join(out, "best.pt"))
                print(f"  [{cfg['name']}] {step+1}/{steps} tr {acc_loss / ga:.4f} val {val:.4f} ppl {math.exp(min(val, 20.0)):.2f} {tps:,.0f} tok/s", flush=True)
            model.train()
            if ddp:
                torch.distributed.barrier()
    if is_master:
        torch.save(unwrap_model(model).state_dict(), os.path.join(out, "last.pt"))
        logf.close()
        t = time.time() - t0
        res = dict(name=cfg["name"], params=n, total_params=n_total, tokens=int(seen_tok),
                   final_val_loss=round(last_val, 5), best_val_loss=round(best, 5),
                   tps=round(seen_tok / max(t, 1e-6), 1), device=str(device), world_size=world_size,
                   model=cfg["model"])
        json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=2)
    else:
        res = None
    if ddp:
        torch.distributed.barrier()
    return res
