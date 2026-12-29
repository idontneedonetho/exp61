import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from src.models.gpt import LM, mixer_pattern
from src import common

def run_case(name, cfg):
    common.seed_all(0)
    m = LM(cfg).eval()
    B, L = 2, 32
    idx = torch.randint(0, cfg["vocab"], (B, L))
    tgt = torch.randint(0, cfg["vocab"], (B, L))
    with torch.no_grad():
        loss = m(idx, tgt)
    # backward pass (fresh params) to check gradients
    m.zero_grad()
    loss = m(idx, tgt)
    loss.backward()
    n = common.count_params(m)
    bad = [nm for nm, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    print(f"[{name}] params={n/1e6:.2f}M loss={loss.item():.4f} grad_finite={not bad} pattern={mixer_pattern(cfg)}")
    assert torch.isfinite(loss).all(), name
    assert not bad, (name, bad[:4])

if __name__ == "__main__":
    base = dict(vocab=512, dim=64, n_layers=4, n_heads=4, ffn_mult=4, rope_base=10000, tie=True)
    run_case("baseline(full)", {**base, "mixer": "full"})
    run_case("hybrid_kernel(fe=3)", {**base, "mixer": "hybrid_kernel", "full_every": 3, "kernel_feature": "elu"})
    run_case("all_kernel", {**base, "mixer": "kernel"})
    run_case("retention_feature", {**base, "mixer": "hybrid_kernel", "full_every": 3, "kernel_feature": "retention"})
    print("SMOKE OK")
