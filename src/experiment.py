import json, math, os, sys
import numpy as np
from . import common
from .data import prepare, validate
from .train import train_variant


def load(path):
    return json.load(open(path))


def build_variants(sweep):
    com = sweep.get("common", {})
    out = []
    for v in sweep["variants"]:
        cfg = {k: (dict(val) if isinstance(val, dict) else val) for k, val in com.items()}
        for k, val in v.items():
            if isinstance(val, dict) and k in cfg and isinstance(cfg[k], dict):
                cfg[k] = {**cfg[k], **val}
            else:
                cfg[k] = val
        if not isinstance(cfg.get("train"), dict):
            cfg["train"] = {}
        if "out" not in v.get("train", {}):
            cfg["train"]["out"] = os.path.join(
                str(sweep.get("results_dir", "runs")), str(cfg["name"])
            )
        out.append(cfg)
    return out


def main(path):
    sweep = load(path)
    device = common.pick_device(
        sweep.get("device", "auto"),
        require=sweep.get("require_device", False),
    )
    common.seed_all(sweep.get("seed", 13), device=device)
    com = sweep.get("common", {})
    d = com["data"]; proc = d["proc_dir"]
    meta_p = os.path.join(proc, "meta.json")
    if not validate(proc, d):
        prepare(d)
    meta = json.load(open(meta_p))
    tr_ids = np.load(os.path.join(proc, "train_ids.npy"))
    tr_mask = np.load(os.path.join(proc, "train_mask.npy"))
    va_ids = np.load(os.path.join(proc, "val_ids.npy"))
    va_mask = np.load(os.path.join(proc, "val_mask.npy"))
    variants = build_variants(sweep)
    results = []
    os.makedirs(sweep.get("results_dir", "runs"), exist_ok=True)
    for cfg in variants:
        common.seed_all(cfg.get("seed", sweep.get("seed", 13)), device=device)
        cfg["model"]["vocab"] = meta["vocab_size"]
        print(f"=== variant {cfg['name']} | mixer={cfg['model'].get('mixer')} ===", flush=True)
        r = train_variant(cfg, device, tr_ids, tr_mask, va_ids, va_mask, seed=cfg.get("seed", sweep.get("seed", 13)))
        results.append(r)
    results.sort(key=lambda r: r["best_val_loss"])
    json.dump(results, open(os.path.join(sweep.get("results_dir", "runs"), "sweep_results.json"), "w"), indent=2)
    print("\n===== SWEEP RESULTS (sorted by val loss) =====")
    print(f"{'name':24s} {'mixer':16s} {'params':>10s} {'tokens':>10s} {'val':>8s} {'ppl':>7s} {'tps':>8s}")
    for r in results:
        print(f"{r['name']:24s} {str(r['model'].get('mixer')):16s} {r['params']:>10,d} {r['tokens']:>10,d} {r['best_val_loss']:8.4f} {math.exp(r['best_val_loss']):7.3f} {r['tps']:8.0f}")


if __name__ == "__main__":
    main(sys.argv[1])
