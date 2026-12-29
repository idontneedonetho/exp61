import argparse
import hashlib
import json
import math
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F


def evaluate(model, ids, mask, batch, device, max_batches=None):
    """Compute token-weighted masked validation loss."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0.0
    batches = 0
    with torch.no_grad():
        for start in range(0, ids.shape[0], batch):
            x = torch.from_numpy(np.array(ids[start:start + batch], copy=True)).to(device)
            m = torch.from_numpy(np.array(mask[start:start + batch], copy=True)).to(device)
            logits = model(x)
            per_token = F.cross_entropy(
                logits[..., :-1, :].reshape(-1, logits.size(-1)),
                x[..., 1:].reshape(-1).long(),
                reduction="none",
            )
            weights = m[..., 1:].reshape(-1)
            total_loss += float((per_token * weights).sum())
            total_tokens += float(weights.sum())
            batches += 1
            if max_batches is not None and batches >= max_batches:
                break
    return total_loss / max(total_tokens, 1.0)


_rng = random.Random(20260915)
_RECALL_SPAN = " ".join(str(_rng.randint(1, 999)) for _ in range(24))
_FILLER = (
    "The river ran slow over the stones and the air smelled of pine. "
    "A farmer mended the fence while his dog slept in the shade of the old oak. "
    "Somewhere up the hill a bell rang once, then twice, and the light turned the "
    "colour of ripe fruit as the afternoon wore on."
)

PROBES = [
    ("recall_short", "Repeat this list exactly:\n" + _RECALL_SPAN + "\n> ", _RECALL_SPAN),
    ("recall_far", "Memorize this list: " + _RECALL_SPAN + "\n\n" + _FILLER +
     "\n\nWrite the memorized list exactly:\n> ", _RECALL_SPAN),
    ("seq_count1", "Count by ones: 7 8 9 10 11 12 13 ", "14 15 16"),
    ("seq_count2", "Count by twos: 0 2 4 6 8 10 12 ", "14 16 18"),
    ("seq_fib", "Fibonacci sequence: 0 1 1 2 3 5 8 13 21 ", "34 55"),
    ("seq_alpha", "The alphabet: A B C D E F G H ", "I J K L"),
    ("cloze_water", "Plants take in water from soil through their ", "roots"),
    ("cloze_knife", "A knife is a sharp tool used to ", "cut"),
    ("cloze_night", "In the evening the sun goes down and the sky turns ", "dark"),
    ("cloze_dog", "A dog is a common example of a domesticated ", "animal"),
]


class _EncodedBytes:
    def __init__(self, text):
        raw = text.encode("utf-8")
        self.ids = list(raw)
        # Map each UTF-8 byte to a monotonic pseudo-offset in UTF-8 byte units;
        # span_loss uses byte length when scoring ByteTokenizer.
        self.offsets = [(i, i + 1) for i in range(len(raw))]


class ByteTokenizer:
    """Tokenizer-free raw UTF-8 byte adapter (vocab=256) matching tokenizers.Tokenizer interface."""
    is_byte_level_raw = True

    def get_vocab_size(self):
        return 256

    def encode(self, text, add_special_tokens=False):
        return _EncodedBytes(text)

    def decode(self, ids):
        return bytes(int(x) & 0xFF for x in ids if int(x) != 0).decode("utf-8", errors="replace")


def load_tokenizer_or_bytes(tokenizer_path, vocab=None):
    if vocab == 256 or tokenizer_path in (None, "", "byte", "bytes", "utf8"):
        return ByteTokenizer()
    from tokenizers import Tokenizer
    return Tokenizer.from_file(tokenizer_path)


def span_loss(model, tokenizer, prompt, target, device, max_len=None):
    """Mean next-unit cross entropy (nats per token, or nats per byte for ByteTokenizer) over target span."""
    if max_len is None:
        max_len = 4096 if getattr(tokenizer, "is_byte_level_raw", False) else 1024
    encoded = tokenizer.encode(prompt + target, add_special_tokens=False)
    target_start = len(prompt.encode("utf-8")) if getattr(tokenizer, "is_byte_level_raw", False) else len(prompt)
    positions = [
        index for index, (_, end) in enumerate(encoded.offsets)
        if index > 0 and end > target_start
    ]
    if not positions:
        raise ValueError("target produced no independently scoreable tokens")
    first = max(0, len(encoded.ids) - max_len)
    ids = encoded.ids[first:]
    positions = [index - first for index in positions if index >= first and index - first > 0]
    if not positions:
        raise ValueError("target was truncated from the evaluation context")
    x = torch.tensor([ids], device=device)
    with torch.no_grad():
        logits = model(x)[0, :-1].float()
        targets = x[0, 1:].long()
        per_token = F.cross_entropy(logits, targets, reduction="none")
    score_positions = torch.tensor([index - 1 for index in positions], device=device)
    return float(per_token.index_select(0, score_positions).mean())


def span_bpb(model, tokenizer, prompt, target, device, max_len=None):
    """Universal tokenizer-independent Bits-Per-Byte (BPB) over the target string."""
    if max_len is None:
        max_len = 4096 if getattr(tokenizer, "is_byte_level_raw", False) else 1024
    encoded = tokenizer.encode(prompt + target, add_special_tokens=False)
    target_start = len(prompt.encode("utf-8")) if getattr(tokenizer, "is_byte_level_raw", False) else len(prompt)
    positions = [
        index for index, (_, end) in enumerate(encoded.offsets)
        if index > 0 and end > target_start
    ]
    first = max(0, len(encoded.ids) - max_len)
    ids = encoded.ids[first:]
    positions = [index - first for index in positions if index >= first and index - first > 0]
    x = torch.tensor([ids], device=device)
    with torch.no_grad():
        logits = model(x)[0, :-1].float()
        targets = x[0, 1:].long()
        per_unit = F.cross_entropy(logits, targets, reduction="none")
    score_positions = torch.tensor([index - 1 for index in positions], device=device)
    total_nats = float(per_unit.index_select(0, score_positions).sum())
    target_bytes = max(1, len(target.encode("utf-8")))
    return total_nats / (target_bytes * math.log(2.0))


def run_probes(model, tokenizer, device, probes=None):
    model.eval()
    results = {}
    for name, prompt, target in PROBES if probes is None else probes:
        try:
            results[name] = round(span_loss(model, tokenizer, prompt, target, device), 4)
        except Exception as exc:
            results[name] = "ERR:" + str(exc)[:80]
    return results


def normalize_state_dict(state):
    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError("checkpoint must contain a model state dictionary")
    cleaned = {}
    for k, v in state.items():
        while k.startswith("_orig_mod.") or k.startswith("module."):
            if k.startswith("_orig_mod."):
                k = k[len("_orig_mod."):]
            if k.startswith("module."):
                k = k[len("module."):]
        cleaned[k] = v
    return cleaned


def build_model(model_cfg, checkpoint=None, device="cpu"):
    from .models.gpt import LM

    model = LM(model_cfg)
    if checkpoint and checkpoint != "random":
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(normalize_state_dict(state), strict=True)
    return model.to(device).eval()


def _hash_file16(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _tokenizer_matches_metadata(tokenizer_path, proc_dir, expected_hash):
    from tokenizers import Tokenizer

    if _hash_file16(tokenizer_path) == expected_hash:
        return True
    original_path = os.path.join(proc_dir, "tokenizer.original.json")
    if not os.path.exists(original_path) or _hash_file16(original_path) != expected_hash:
        return False
    supplied = json.loads(Tokenizer.from_file(tokenizer_path).to_str())
    original = json.loads(Tokenizer.from_file(original_path).to_str())
    supplied.pop("decoder", None)
    original.pop("decoder", None)
    return supplied == original


def validate_evaluation_artifact(proc_dir, tokenizer_path, expected_vocab):
    from tokenizers import Tokenizer
    from .data import SCHEMA

    try:
        with open(os.path.join(proc_dir, "meta.json"), encoding="utf-8") as handle:
            meta = json.load(handle)
        tokenizer = Tokenizer.from_file(tokenizer_path)
        ids = np.load(os.path.join(proc_dir, "val_ids.npy"), mmap_mode="r")
        mask = np.load(os.path.join(proc_dir, "val_mask.npy"), mmap_mode="r")
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError("invalid evaluation artifact: " + str(exc)) from exc
    if meta.get("schema") not in (1, SCHEMA):
        raise ValueError("unsupported evaluation data schema")
    if meta.get("vocab_size") != expected_vocab or tokenizer.get_vocab_size() != expected_vocab:
        raise ValueError("model, tokenizer, and data vocabulary sizes differ")
    if tokenizer.decoder is None:
        raise ValueError("evaluation tokenizer has no decoder")
    if not _tokenizer_matches_metadata(tokenizer_path, proc_dir, meta.get("tokenizer")):
        raise ValueError("evaluation tokenizer does not match data provenance")
    expected_shape = (meta.get("n_val"), meta.get("seq_len"))
    if ids.shape != expected_shape or mask.shape != expected_shape:
        raise ValueError("validation arrays do not match metadata")
    if ids.dtype.kind not in "iu" or mask.dtype.kind != "f":
        raise ValueError("validation arrays have unsupported dtypes")
    if not isinstance(meta.get("fingerprint"), str) or not meta["fingerprint"]:
        raise ValueError("evaluation metadata has no fingerprint")
    return meta, tokenizer, ids, mask


def run_probes_bpb(model, tokenizer, device, probes=None):
    model.eval()
    results = {}
    for name, prompt, target in PROBES if probes is None else probes:
        try:
            results[name] = round(span_bpb(model, tokenizer, prompt, target, device), 4)
        except Exception as exc:
            results[name] = "ERR:" + str(exc)[:80]
    return results


def evaluate_arrays(model_cfg, tokenizer_path, val_ids, val_mask, checkpoint="random",
                    device="cpu", batch=4, max_batches=None, bytes_per_unit=None):
    """Evaluate a checkpoint directly on pre-loaded validation arrays + standard probes."""
    from .common import count_params

    tokenizer = load_tokenizer_or_bytes(tokenizer_path, vocab=model_cfg.get("vocab"))
    expected_vocab = tokenizer.get_vocab_size()
    cfg = dict(model_cfg)
    if "vocab" in cfg and int(cfg["vocab"]) != expected_vocab:
        raise ValueError("model/tokenizer vocabulary mismatch: %s != %s" % (cfg["vocab"], expected_vocab))
    cfg["vocab"] = expected_vocab
    model = build_model(cfg, checkpoint, device)
    val_loss = evaluate(model, val_ids, val_mask, batch, device, max_batches)
    bpu = 1.0 if expected_vocab == 256 else (bytes_per_unit or 4.4470)
    bpb = val_loss / (bpu * math.log(2.0))
    probes = run_probes(model, tokenizer, device)
    probes_bpb = run_probes_bpb(model, tokenizer, device)
    return {
        "params": count_params(model),
        "checkpoint": checkpoint,
        "val_loss": round(val_loss, 5),
        "bpb": round(bpb, 5),
        "ppl": round(math.exp(min(val_loss, 20.0)), 4),
        "probes": probes,
        "probes_bpb": probes_bpb,
    }


def evaluate_model(model_cfg, tokenizer_path, proc_dir, checkpoint="random", device="cpu",
                   batch=4, max_batches=None):
    from .common import count_params

    with open(os.path.join(proc_dir, "meta.json"), encoding="utf-8") as handle:
        expected_vocab = int(json.load(handle).get("vocab_size", 32768))
    cfg = dict(model_cfg)
    if "vocab" in cfg and int(cfg["vocab"]) != expected_vocab:
        raise ValueError("model/data vocabulary mismatch: %s != %s" % (cfg["vocab"], expected_vocab))
    cfg["vocab"] = expected_vocab

    _, tokenizer, val_ids, val_mask = validate_evaluation_artifact(
        proc_dir, tokenizer_path, expected_vocab
    )
    model = build_model(cfg, checkpoint, device)
    val_loss = evaluate(model, val_ids, val_mask, batch, device, max_batches)
    probes = run_probes(model, tokenizer, device)
    return {
        "params": count_params(model),
        "checkpoint": checkpoint,
        "val_loss": round(val_loss, 5),
        "ppl": round(math.exp(min(val_loss, 20.0)), 4),
        "probes": probes,
    }


def adjust_logits_for_repetition(logits, ids, penalty):
    """Return logits with a standard repetition penalty applied to seen IDs."""
    if penalty <= 0:
        raise ValueError("repetition penalty must be positive")
    adjusted = logits.clone()
    if penalty == 1.0:
        return adjusted
    for token_id in set(ids):
        if token_id < 0 or token_id >= adjusted.numel():
            raise ValueError("token ID is outside the logits vocabulary")
        value = adjusted[token_id]
        adjusted[token_id] = value / penalty if value >= 0 else value * penalty
    return adjusted


def generate(model, tokenizer, prompt, device="cpu", max_new_tokens=64, temperature=0.0,
             top_k=0, repetition_penalty=1.0, stop_id=None):
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not ids:
        raise ValueError("prompt produced no tokens")
    max_ctx = 4096 if getattr(tokenizer, "is_byte_level_raw", False) else 1024
    model.eval()
    use_cache = hasattr(model, "can_patch_cache") and model.can_patch_cache()
    with torch.no_grad():
        if use_cache:
            context = ids[-max_ctx:]
            logits, cache = model.prefill_byte_patch_vae(torch.tensor([context], device=device))
            logits = logits[0].float()
            for _ in range(max_new_tokens):
                adj = adjust_logits_for_repetition(logits, ids, repetition_penalty)
                if temperature <= 0:
                    next_id = int(adj.argmax())
                else:
                    adj = adj / temperature
                    if top_k > 0:
                        values, indices = torch.topk(adj, min(top_k, adj.numel()))
                        next_id = int(indices[torch.multinomial(values.softmax(-1), 1)])
                    else:
                        next_id = int(torch.multinomial(adj.softmax(-1), 1))
                if stop_id is not None and next_id == stop_id:
                    break
                ids.append(next_id)
                logits_b, cache = model.step_byte_patch_vae(torch.tensor([[next_id]], device=device), cache)
                logits = logits_b[0].float()
        else:
            for _ in range(max_new_tokens):
                context = ids[-max_ctx:]
                logits = model(torch.tensor([context], device=device))[0, -1].float()
                logits = adjust_logits_for_repetition(logits, ids, repetition_penalty)
                if temperature <= 0:
                    next_id = int(logits.argmax())
                else:
                    logits = logits / temperature
                    if top_k > 0:
                        values, indices = torch.topk(logits, min(top_k, logits.numel()))
                        next_id = int(indices[torch.multinomial(values.softmax(-1), 1)])
                    else:
                        next_id = int(torch.multinomial(logits.softmax(-1), 1))
                if stop_id is not None and next_id == stop_id:
                    break
                ids.append(next_id)
    return tokenizer.decode(ids)


def load_model_config(path):
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload.get("model"), dict):
        return payload["model"]
    if isinstance(payload.get("common"), dict) and isinstance(payload["common"].get("model"), dict):
        return payload["common"]["model"]
    return payload


def _print_results(results, label):
    print("=== EVAL %s | params=%d | val %.4f | ppl %.3f ===" % (
        label, results["params"], results["val_loss"], results["ppl"]
    ))
    for name, value in results["probes"].items():
        print("%-16s %s" % (name, value))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a native llm-from-scratch checkpoint")
    parser.add_argument("--config", required=True, help="model config, sweep config, or results.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--output")
    parser.add_argument("--label", default="model")
    parser.add_argument("--prompt", action="append", default=[])
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--stop-at-sep", action="store_true")
    args = parser.parse_args(argv)

    from tokenizers import Tokenizer
    from .common import pick_device
    from .tokenizer import sep_id

    device = pick_device(args.device, require=args.device != "cpu")
    model_cfg = load_model_config(args.config)
    results = evaluate_model(model_cfg, args.tokenizer, args.data_dir, args.checkpoint,
                             device, args.batch, args.max_batches)
    _print_results(results, args.label)
    if args.prompt:
        model = build_model({**model_cfg, "vocab": Tokenizer.from_file(args.tokenizer).get_vocab_size()},
                            args.checkpoint, device)
        tokenizer = Tokenizer.from_file(args.tokenizer)
        stop_id = sep_id(tokenizer) if args.stop_at_sep else None
        results["generations"] = [
            {"prompt": prompt, "text": generate(
                model, tokenizer, prompt, device,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                repetition_penalty=args.repetition_penalty,
                stop_id=stop_id,
            )}
            for prompt in args.prompt
        ]
        for item in results["generations"]:
            print("PROMPT:", repr(item["prompt"]))
            print("OUTPUT:", repr(item["text"]))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
    return results


if __name__ == "__main__":
    main(sys.argv[1:])
