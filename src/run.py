import json, sys, os
import math
import numpy as np
from . import common
from .data import prepare, validate
from .train import train_variant


def load_cfg(path):
    return json.load(open(path))


def _ensure_data(cfg):
    d = cfg["data"]; proc = d["proc_dir"]
    if not validate(proc, d):
        prepare(d)
    return json.load(open(os.path.join(proc, "meta.json")))


def main(path):
    cfg = load_cfg(path)
    common.seed_all(cfg.get("seed", 13))
    device = common.pick_device(cfg.get("device", "auto"))
    print(f"[run] device={device} cfg={cfg.get('name', path)}", flush=True)
    meta = _ensure_data(cfg)
    cfg["model"]["vocab"] = meta["vocab_size"]
    proc = cfg["data"]["proc_dir"]
    tr_ids = np.load(os.path.join(proc, "train_ids.npy"))
    tr_mask = np.load(os.path.join(proc, "train_mask.npy"))
    va_ids = np.load(os.path.join(proc, "val_ids.npy"))
    va_mask = np.load(os.path.join(proc, "val_mask.npy"))
    res = train_variant(cfg, device, tr_ids, tr_mask, va_ids, va_mask, seed=cfg.get("seed", 13))
    print(f"[run] DONE {res['name']} best_val={res['best_val_loss']:.4f} ppl={round(math.exp(res['best_val_loss']), 3)} params={res['params']:,} tps={res['tps']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
