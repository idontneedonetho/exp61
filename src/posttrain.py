"""Post-training for Byte-VAE / BPE LMs: Masked-Prompt SFT + Group-Relative Policy Optimization (GRPO).

Designed for <1B SLMs trained from scratch (supports both ByteTokenizer vocab=256 and BPE vocab=32768):
  1. `sft_step` / `run_sft`: supervises ONLY response bytes/tokens (`prompt` masked to 0), stopping base-model rambling.
  2. `grpo_step`: samples G completions per prompt, scores each with a deterministic `reward_fn(prompt, completion) -> float`
     (exact-match math, format check, length/repetition penalty), normalizes group advantages `(r - mean) / (std + 1e-6)`,
     and applies clipped policy-gradient + KL anchor against a frozen reference copy.
"""
import copy
import math
import re
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_


def extract_final_number(text):
    """Extract final numeric answer from `#### <num>` or last numeric token in completion."""
    if not text:
        return None
    m = re.search(r"####\s*(-?\d+(?:\.\d+)?)", text.replace(",", ""))
    if m:
        return m.group(1)
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else None


def verifiable_math_reward(prompt, completion, expected_answer):
    """Deterministic GRPO reward: +1.0 exact match, +0.15 clean format, -0.4 repetition loop penalty."""
    pred = extract_final_number(completion)
    exp = str(expected_answer).strip().replace(",", "")
    reward = 0.0
    if pred is not None and pred == exp:
        reward += 1.0
    if "####" in completion:
        reward += 0.10
    if "<think>" in completion and "</think>" in completion:
        reward += 0.05
    # Penalize degenerate byte/word repetition loops
    words = completion.split()
    if len(words) >= 12 and (len(set(words)) / len(words)) < 0.35:
        reward -= 0.4
    return reward


def pack_sft_example(tokenizer, prompt, response, seq_len=1024, sep_id=0):
    p_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    r_ids = tokenizer.encode(response, add_special_tokens=False).ids + [sep_id]
    full = (p_ids + r_ids)[:seq_len]
    mask = ([0.0] * len(p_ids) + [1.0] * len(r_ids))[:len(full)]
    if len(full) < seq_len:
        pad_n = seq_len - len(full)
        full = full + [sep_id] * pad_n
        mask = mask + [0.0] * pad_n
    return full, mask


def sft_step(model, optimizer, batch_ids, batch_mask, grad_clip=1.0):
    """Single masked-response SFT update; returns scalar loss."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = model(batch_ids, batch_ids, batch_mask)
    loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    clip_grad_norm_(trainable, grad_clip)
    optimizer.step()
    return float(loss.detach())


@torch.no_grad()
def _sample_group(model, tokenizer, prompt, group_size=4, max_new_tokens=64, temperature=0.8, device="cpu"):
    model.eval()
    p_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    max_ctx = 4096 if getattr(tokenizer, "is_byte_level_raw", False) else 1024
    seqs = [list(p_ids) for _ in range(group_size)]
    done = [False] * group_size
    use_cache = hasattr(model, "can_patch_cache") and model.can_patch_cache()
    if use_cache:
        ctx = torch.tensor([p_ids[-max_ctx:]] * group_size, dtype=torch.long, device=device)
        logits, cache = model.prefill_byte_patch_vae(ctx)
        for _ in range(max_new_tokens):
            if all(done):
                break
            probs = F.softmax(logits.float() / max(temperature, 1e-4), dim=-1)
            nxt = torch.multinomial(probs, num_samples=1).squeeze(-1).tolist()
            step_ids = []
            for g in range(group_size):
                tok = 0 if done[g] else int(nxt[g])
                if tok == 0:
                    done[g] = True
                seqs[g].append(tok)
                step_ids.append(tok)
            logits, cache = model.step_byte_patch_vae(
                torch.tensor(step_ids, dtype=torch.long, device=device).unsqueeze(1), cache
            )
    else:
        for _ in range(max_new_tokens):
            if all(done):
                break
            ctx = torch.tensor([s[-max_ctx:] for s in seqs], dtype=torch.long, device=device)
            logits = model(ctx)[:, -1, :].float() / max(temperature, 1e-4)
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1).squeeze(-1).tolist()
            for g in range(group_size):
                tok = 0 if done[g] else int(nxt[g])
                if tok == 0:
                    done[g] = True
                seqs[g].append(tok)
    completions = [tokenizer.decode(s[len(p_ids):]) for s in seqs]
    return p_ids, seqs, completions


def _sequence_logprobs(model, seqs_tensor, prompt_len):
    """Per-token log-probabilities over the generated suffix `seqs_tensor[:, prompt_len:]`."""
    logits = model(seqs_tensor)[:, prompt_len - 1:-1, :].float()
    logp = F.log_softmax(logits, dim=-1)
    targets = seqs_tensor[:, prompt_len:].unsqueeze(-1)
    return logp.gather(-1, targets).squeeze(-1)


def grpo_step(
    model,
    ref_model,
    optimizer,
    tokenizer,
    prompt,
    reward_fn,
    group_size=4,
    max_new_tokens=48,
    temperature=0.8,
    kl_beta=0.02,
    grad_clip=1.0,
    device="cpu",
):
    """One verifiable-reward GRPO step for a prompt; returns dict(loss, mean_reward)."""
    p_ids, seqs, completions = _sample_group(
        model, tokenizer, prompt, group_size=group_size,
        max_new_tokens=max_new_tokens, temperature=temperature, device=device,
    )
    rewards = torch.tensor([float(reward_fn(prompt, c)) for c in completions], dtype=torch.float32, device=device)
    mean_r = rewards.mean()
    std_r = rewards.std(unbiased=False)
    if float(std_r) < 1e-6:
        return {"loss": 0.0, "mean_reward": float(mean_r), "completions": completions}
    advantages = ((rewards - mean_r) / (std_r + 1e-6)).unsqueeze(-1)  # (G, 1)

    seqs_t = torch.tensor(seqs, dtype=torch.long, device=device)
    plen = len(p_ids)
    # Mask out trailing NUL/SEP padding tokens after first 0 in completion
    comp_ids = seqs_t[:, plen:]
    not_sep = (comp_ids != 0).float()
    valid_mask = torch.cumprod(not_sep, dim=1)
    # Include the stopping token itself if present
    valid_mask = torch.clamp(valid_mask + (comp_ids == 0).float() * F.pad(valid_mask[:, :-1], (1, 0), value=1.0), 0.0, 1.0)

    with torch.no_grad():
        ref_model.eval()
        ref_logp = _sequence_logprobs(ref_model, seqs_t, plen)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    cur_logp = _sequence_logprobs(model, seqs_t, plen)
    # Unbiased Schulman KL estimator: exp(ref - cur) - (ref - cur) - 1
    log_ratio = ref_logp - cur_logp
    kl = torch.exp(torch.clamp(log_ratio, -10.0, 10.0)) - log_ratio - 1.0
    # On-policy single-step GRPO surrogate: -A * log_pi + beta * KL
    token_obj = (-advantages * cur_logp + kl_beta * kl) * valid_mask
    loss = token_obj.sum() / (valid_mask.sum() + 1e-6)
    loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    clip_grad_norm_(trainable, grad_clip)
    optimizer.step()
    return {"loss": float(loss.detach()), "mean_reward": float(mean_r), "completions": completions}


def make_frozen_reference(model):
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref
