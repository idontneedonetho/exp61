"""Muon optimizer (Moonshot) with Newton-Schulz orthogonalization.
For 2D hidden matrices; embeddings/norms stay on AdamW (Modded NanoGPT split).
"""
import torch


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-8):
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.to(torch.bfloat16)
    if X.shape[0] > X.shape[1]:
        X = X.T
    X = X / (X.norm(dim=(0, 1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.shape[0] > G.shape[1]:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.03, wd=0.1, momentum=0.95, nesterov=True, ns_steps=5, spectral_clip=None):
        super().__init__(params, dict(lr=lr, wd=wd, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, spectral_clip=spectral_clip))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, wd, momentum, nesterov, ns_steps, spectral_clip = group["lr"], group["wd"], group["momentum"], group["nesterov"], group["ns_steps"], group.get("spectral_clip")
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(p)
                buf = state["buf"]
                buf.mul_(momentum).add_(grad, alpha=1 - momentum)
                g = grad.add(buf, alpha=momentum) if nesterov else buf
                g = zeropower_via_newtonschulz5(g, steps=ns_steps)
                g = g.float() * (max(1.0, p.shape[0] / p.shape[1]) ** 0.5)
                if wd:
                    p.mul_(1 - lr * wd)
                p.add_(g, alpha=-lr)
                if spectral_clip:
                    # MuonClip: branchless power-iteration spectral norm clip (zero host-sync for XLA & torch.compile).
                    if "spec_vec" not in state:
                        state["spec_vec"] = torch.randn(p.shape[1], device=p.device, dtype=torch.float32)
                    v = state["spec_vec"]
                    p32 = p.float()
                    u = p32 @ v
                    u = u / (u.norm() + 1e-12)
                    spec = (u @ p32).norm()
                    v_next = p32.T @ u
                    state["spec_vec"] = v_next / (v_next.norm() + 1e-12)
                    scale = torch.clamp(spectral_clip / (spec + 1e-12), max=1.0).to(p.dtype)
                    p.mul_(scale)
        return None
