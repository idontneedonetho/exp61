"""Interactive CLI chat for Exp8-135M (tokenizer-free Byte-Patch VAE + LatentFlow LM).

Usage:
    python chat.py --ckpt exp8_v5.pt
    python chat.py --ckpt exp8_v5.pt --prompt $'<|user|>\\nWhat is 237 + 86?\\n<|end|><|assistant|>\\n'
"""
import argparse
import json
import torch
from src.models.gpt import LM

END = b"<|end|>"


def pick_device(req: str) -> str:
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def generate(model, prompt: str, device: str, max_new_bytes: int = 256, temperature: float = 0.0) -> str:
    idx = torch.tensor([list(prompt.encode("utf-8"))], dtype=torch.long, device=device)
    out_bytes = bytearray()
    amp_ok = device in ("cuda", "xpu")
    use_cache = model.can_patch_cache() and not model.cfg.get("flow_infer_steps", 0)
    with torch.no_grad():
        if use_cache:
            logits, cache = model.prefill_byte_patch_vae(idx)
        for step in range(max_new_bytes):
            if not use_cache:
                if amp_ok:
                    with torch.amp.autocast(device, dtype=torch.bfloat16):
                        out = model(idx)
                else:
                    out = model(idx)
                logits = (out[0] if isinstance(out, tuple) else out)[:, -1, :]
            last = logits[0].float()
            if temperature > 0.0:
                probs = torch.softmax(last / temperature, dim=-1)
                nxt = torch.multinomial(probs, 1).view(1, 1)
            else:
                nxt = last.argmax().view(1, 1)
            b = int(nxt.item())
            if b == 0:
                break
            out_bytes.append(b)
            if out_bytes.endswith(END):
                out_bytes = out_bytes[: -len(END)]
                break
            if step + 1 == max_new_bytes:
                break
            if use_cache:
                logits, cache = model.step_byte_patch_vae(nxt, cache)
            else:
                idx = torch.cat([idx, nxt], dim=1)
    return bytes(out_bytes).decode("utf-8", errors="replace").strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="exp8_v5.pt")
    p.add_argument("--config", default="configs/exp8_latent_flow_s2_wide_149m.json")
    p.add_argument("--device", default="auto")
    p.add_argument("--prompt", default="")
    p.add_argument("--max-bytes", type=int, default=256)
    p.add_argument("--temp", type=float, default=0.0)
    args = p.parse_args()

    device = pick_device(args.device)
    cfg = json.load(open(args.config, encoding="utf-8"))["common"]["model"]
    model = LM(cfg)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
    if hasattr(model, "ngram_scale") and "ngram_scale" not in sd:
        sd["ngram_scale"] = torch.tensor(1.0)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    print(f"[Exp8-135M] loaded {args.ckpt} on {device} ({sum(x.numel() for x in model.parameters()):,} params)")

    if args.prompt:
        print(generate(model, args.prompt, device, args.max_bytes, args.temp))
        return

    history = []
    print("Type a message (Ctrl+C or 'exit' to quit).")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        history.append(f"<|user|>\n{q}\n<|end|>")
        prompt = "".join(history[-8:]) + "<|assistant|>\n"
        ans = generate(model, prompt, device, args.max_bytes, args.temp)
        history.append(f"<|assistant|>\n{ans}\n<|end|>")
        print(f"Exp8-135M: {ans}")


if __name__ == "__main__":
    main()
