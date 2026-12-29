"""Interactive CLI chat for exp61 (149M tokenizer-free byte-patch VAE LM).

Usage:
    python chat.py                  # auto-picks cuda / mps / cpu
    python chat.py --ckpt exp61.pt  # custom checkpoint path
    python chat.py --prompt "User: What is the capital of France?\nAssistant:"
"""
import argparse
import json
import torch
from src.models.gpt import LM


def pick_device(req: str) -> str:
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def generate(model, prompt: str, device: str, max_new_bytes: int = 200, temperature: float = 0.0) -> str:
    idx = torch.tensor([list(prompt.encode("utf-8"))], dtype=torch.long, device=device)
    prompt_len = idx.shape[1]
    amp_ok = device in ("cuda", "xpu")
    with torch.no_grad():
        for _ in range(max_new_bytes):
            if amp_ok:
                with torch.amp.autocast(device, dtype=torch.bfloat16):
                    out = model(idx)
            else:
                out = model(idx)
            logits = out[0] if isinstance(out, tuple) else out
            last = logits[0, -1].float()
            if temperature > 0.0:
                probs = torch.softmax(last / temperature, dim=-1)
                nxt = torch.multinomial(probs, 1).view(1, 1)
            else:
                nxt = last.argmax().view(1, 1)
            idx = torch.cat([idx, nxt], dim=1)
            if nxt.item() == 10 and idx.shape[1] > prompt_len + 12:
                break
    return bytes(idx[0, prompt_len:].tolist()).decode("utf-8", errors="replace").strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="exp61.pt")
    p.add_argument("--config", default="configs/exp6_b70_149m.json")
    p.add_argument("--device", default="auto")
    p.add_argument("--prompt", default="")
    p.add_argument("--max-bytes", type=int, default=200)
    p.add_argument("--temp", type=float, default=0.0)
    args = p.parse_args()

    device = pick_device(args.device)
    cfg = json.load(open(args.config, encoding="utf-8"))["common"]["model"]
    model = LM(cfg).to(device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"] if "model" in ck else ck
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    print(f"[exp61] loaded {args.ckpt} on {device} ({sum(x.numel() for x in model.parameters()):,} params)")

    if args.prompt:
        print(generate(model, args.prompt, device, args.max_bytes, args.temp))
        return

    print("Type a message (Ctrl+C or 'exit' to quit).")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        ans = generate(model, f"User: {q}\nAssistant:", device, args.max_bytes, args.temp)
        print(f"exp61: {ans}")


if __name__ == "__main__":
    main()
