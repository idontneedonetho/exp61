"""Kaggle 8-core TPU v5e-8 (PyTorch/XLA PJRT) worker with FP32 master weights, BF16 autocast, and resumable multi-session checkpoints."""
import json
import math
import os
import random
import time
import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from .common import count_params, count_trainable_params
from .ddp_worker import load_big_shards
from .eval import evaluate
from .models.gpt import LM
from .muon import Muon
from .train import is_muon_matrix, scheduled_lr


def _to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


def _save_resume(path, model, opts, step, seen, best, total_steps):
    payload = {
        "step": int(step),
        "seen_bytes": int(seen),
        "best_val_loss": float(best),
        "total_steps": int(total_steps),
        "model": {k: v.detach().cpu().float() for k, v in model.state_dict().items()},
        "optimizers": [_to_cpu(o.state_dict()) for o in opts],
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _xla_worker(rank, cfg_path, input_dir, out_dir, resume_path, tokens_override, max_wall_sec):
    import torch_xla
    import torch_xla.core.xla_model as xm
    try:
        import torch_xla.runtime as xr
        world_size = xr.world_size()
    except Exception:
        world_size = xm.xrt_world_size()

    device = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
    is_master = rank == 0

    sweep = json.load(open(cfg_path, encoding="utf-8"))
    seed = sweep.get("seed", 1337)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    cfg = sweep["common"]
    cfg["name"] = sweep["name"]
    mcfg = dict(cfg["model"])
    # TPU v5e-8 has 16 GB HBM/core (128 GB total); run without grad checkpointing for peak XLA speed.
    mcfg["grad_checkpoint"] = False
    mcfg["local_grad_checkpoint"] = False
    # FP32 master weights + torch.autocast('xla', bfloat16) prevents BF16 optimizer underflow.
    model = LM(mcfg).to(device=device, dtype=torch.float32)

    n_total = count_params(model)
    n_train = count_trainable_params(model)
    trainable_named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    trainable_params = [p for _, p in trainable_named]

    tr = cfg["train"]
    muon_params = [p for name, p in trainable_named if is_muon_matrix(name, p)]
    adam_params = [p for name, p in trainable_named if not is_muon_matrix(name, p)]
    opts, opt_bases = [], []
    if muon_params:
        opts.append(Muon(muon_params, lr=tr.get("muon_lr", 0.025), wd=tr.get("weight_decay", 0.1),
                         momentum=tr.get("muon_momentum", 0.95), spectral_clip=tr.get("muon_spectral_clip")))
        opt_bases.append((tr.get("muon_lr", 0.025), tr.get("muon_min_lr", tr.get("muon_lr", 0.025) * 0.1)))
    if adam_params:
        opts.append(torch.optim.AdamW(adam_params, lr=tr["lr"], betas=(0.9, 0.95),
                                      weight_decay=tr.get("weight_decay", 0.1)))
        opt_bases.append((tr["lr"], tr.get("min_lr", tr["lr"] * 0.1)))

    start_step = 0
    seen = 0
    best = float("inf")
    last_val = float("inf")
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"], strict=True)
        if "optimizers" in ckpt and len(ckpt["optimizers"]) == len(opts):
            for o, osd in zip(opts, ckpt["optimizers"]):
                o.load_state_dict(osd)
        start_step = int(ckpt.get("step", 0))
        seen = int(ckpt.get("seen_bytes", 0))
        best = float(ckpt.get("best_val_loss", float("inf")))
        if is_master:
            print(f"[xla] resumed from {resume_path} at step={start_step} seen={seen:,} best={best:.4f}", flush=True)
        xm.mark_step()

    cooldown_only = os.environ.get("EXP6_COOLDOWN", "0") == "1"
    train_ids, _, val_ids, _ = load_big_shards(input_dir, vocab=mcfg["vocab"], return_mask=False, cooldown_only=cooldown_only)
    val_mask = np.ones(val_ids.shape, dtype=bool)
    random.seed(seed + rank * 9973 + start_step)
    np.random.seed(seed + rank * 9973 + start_step)

    B = int(tr["batch"])
    L = int(cfg["data"]["seq_len"])
    tokens_per_step = B * L * world_size
    total_tokens = int(tokens_override) if tokens_override else int(tr["tokens"])
    steps = total_tokens // tokens_per_step
    warmup = int(tr.get("warmup_frac", 0.02) * steps)
    eval_every = int(tr.get("eval_every", 250))
    save_every = int(tr.get("save_every", 1000))
    clip = float(tr.get("grad_clip", 1.0))
    lr_sched = "cooldown" if cooldown_only else tr.get("lr_schedule", "wsd")
    decay_frac = float(tr.get("decay_frac", 0.25))

    if is_master:
        os.makedirs(out_dir, exist_ok=True)
        print(
            f"[xla] world_size={world_size} batch/core={B} bytes/step={tokens_per_step:,} "
            f"step={start_step}->{steps} total_bytes={total_tokens:,} sched={lr_sched} params={n_train:,} max_wall={max_wall_sec}s",
            flush=True,
        )
    log_mode = "a" if start_step > 0 else "w"
    logf = open(os.path.join(out_dir, "train.log.jsonl"), log_mode, encoding="utf-8") if is_master else None
    t0 = time.time()
    session_bytes = 0
    stop_early = False
    cur_step = start_step

    for step in range(start_step, steps):
        for oi, (base, min_lr) in enumerate(opt_bases):
            for pg in opts[oi].param_groups:
                pg["lr"] = scheduled_lr(step, warmup, steps, base, min_lr, schedule=lr_sched, decay_frac=decay_frac)
        for o in opts:
            o.zero_grad(set_to_none=True)
        idx = np.random.randint(0, train_ids.shape[0], size=B)
        x = torch.from_numpy(np.array(train_ids[idx], copy=True)).to(device)
        with torch.autocast("xla", dtype=torch.bfloat16):
            loss = model(x, x)
        loss.backward()
        for o in opts:
            xm.reduce_gradients(o)
        clip_grad_norm_(trainable_params, clip)
        for o in opts:
            o.step()
        xm.mark_step()
        seen += tokens_per_step
        session_bytes += tokens_per_step
        cur_step = step + 1

        if cur_step % eval_every == 0 or cur_step == steps:
            tr_val = float(loss.detach().cpu())
            xm.rendezvous("pre_eval")
            if is_master:
                model.eval()
                with torch.autocast("xla", dtype=torch.bfloat16):
                    val = evaluate(model, val_ids, val_mask, batch=B, device=device, max_batches=16)
                model.train()
                xm.mark_step()
                dt = time.time() - t0
                tps = session_bytes / max(dt, 1e-6)
                bpb = val / math.log(2.0) if mcfg["vocab"] == 256 else val / (4.447 * math.log(2.0))
                rec = {
                    "step": cur_step, "tokens": seen, "train_loss": round(tr_val, 5),
                    "val_loss": round(val, 5), "bpb": round(bpb, 5), "tps": round(tps, 1),
                    "elapsed_s": round(dt, 1),
                }
                logf.write(json.dumps(rec) + "\n"); logf.flush()
                print(
                    f"  [xla:{cfg['name']}] {cur_step}/{steps} ({seen/1e9:.2f}B B) "
                    f"tr {tr_val:.4f} val {val:.4f} bpb {bpb:.4f} {tps:,.0f} B/s ({dt/60:.1f}m)",
                    flush=True,
                )
                last_val = val
                if val < best:
                    best = val
                    cpu_sd = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
                    torch.save(cpu_sd, os.path.join(out_dir, "best.pt"))
                if cur_step % save_every == 0:
                    _save_resume(os.path.join(out_dir, "resume.pt"), model, opts, cur_step, seen, best, steps)
            elapsed_flag = torch.tensor(
                [1.0 if (is_master and max_wall_sec and (time.time() - t0) >= max_wall_sec) else 0.0],
                device=device,
            )
            xm.all_reduce(xm.REDUCE_SUM, [elapsed_flag])
            xm.mark_step()
            if float(elapsed_flag.cpu().item()) > 0.5:
                stop_early = True
                if is_master:
                    print(f"[xla] graceful wall-clock stop at step {cur_step}/{steps} ({(time.time()-t0)/3600:.2f}h)", flush=True)
                break
            xm.rendezvous("post_eval")

    if is_master:
        cpu_sd = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
        torch.save(cpu_sd, os.path.join(out_dir, "last.pt"))
        _save_resume(os.path.join(out_dir, "resume.pt"), model, opts, cur_step, seen, best, steps)
        logf.close()
        dt = time.time() - t0
        json.dump(
            {
                "name": cfg["name"], "params": n_train, "total_params": n_total, "tokens": seen,
                "step": cur_step, "total_steps": steps, "stopped_early_for_wall_cap": stop_early,
                "final_val_loss": round(last_val, 5), "best_val_loss": round(best, 5),
                "tps": round(session_bytes / max(dt, 1e-6), 1), "device": "tpu_xla",
                "world_size": world_size, "model": cfg["model"],
            },
            open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8"),
            indent=2,
        )
    xm.rendezvous("final_sync")


def launch_xla(cfg_path, input_dir, out_dir, resume_path="", tokens_override=None, max_wall_sec=29400):
    import torch_xla
    if hasattr(torch_xla, "launch"):
        torch_xla.launch(
            _xla_worker,
            args=(cfg_path, input_dir, out_dir, resume_path, tokens_override, max_wall_sec),
        )
    else:
        import torch_xla.distributed.xla_multiprocessing as xmp
        xmp.spawn(
            _xla_worker,
            args=(cfg_path, input_dir, out_dir, resume_path, tokens_override, max_wall_sec),
            nprocs=None,
        )
