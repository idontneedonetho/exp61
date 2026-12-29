import random
import numpy as np
import torch

def seed_all(seed, device="cpu"):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    elif device == "xpu":
        if not hasattr(torch, "xpu"):
            raise RuntimeError("XPU support is unavailable")
        torch.xpu.manual_seed_all(seed)

def resolve_device(pref="auto", *, xpu_available=False, cuda_available=False, require=False):
    pref = pref or "auto"
    if pref == "auto":
        return "xpu" if xpu_available else ("cuda" if cuda_available else "cpu")
    if pref not in ("cpu", "cuda", "xpu"):
        raise ValueError("unknown device " + str(pref))
    available = pref == "cpu" or (pref == "cuda" and cuda_available) or (pref == "xpu" and xpu_available)
    if require and not available:
        raise RuntimeError("required device %s is unavailable; refusing to fall back" % pref)
    return pref


def pick_device(pref="auto", require=False):
    pref = pref or "auto"
    if pref == "cpu":
        return resolve_device(pref, require=require)
    if pref == "cuda":
        return resolve_device(
            pref,
            cuda_available=torch.cuda.is_available(),
            require=require,
        )
    if pref == "xpu":
        xpu_available = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
        return resolve_device(pref, xpu_available=xpu_available, require=require)
    if pref == "auto":
        # Auto-selection deliberately excludes XPU: the local B70 is reserved
        # for production inference and must never be probed by this project.
        return resolve_device(
            pref,
            cuda_available=torch.cuda.is_available(),
            require=require,
        )
    raise ValueError(f"unknown device {pref!r}")

def count_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def count_trainable_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))
