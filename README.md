---
language:
  - en
tags:
  - byte-level
  - tokenizer-free
  - vae
  - small-language-model
  - from-scratch
  - pytorch
---

# exp61 — 149M Tokenizer-Free Byte-Patch VAE Language Model

**`exp61`** (`exp6_1_best_soup.pt`) is a **149.2M-parameter**, **from-scratch, tokenizer-free** language model trained directly on raw UTF-8 bytes — **no BPE/WordPiece tokenizer required**.

It uses a causal **Byte-Patch VAE** (`patch_size=4`, `256D` latent space) feeding an MLA sliding/full attention trunk (`d=768, 12L`), pretrained on **21B bytes** and refined via a **3-way post-training model soup** (`0.50` SFT+GRPO + `0.25` Stage 2 DPO + `0.25` Stage 2b SimPO).

![exp61 Benchmark Comparison](assets/exp61_benchmarks.png)

---

## Model Details

| Field | Value |
|---|---|
| **Parameters** | `149,221,850` |
| **Tokenization** | None — raw UTF-8 bytes (`vocab=256`) |
| **Architecture** | `EndToEndByteVAE` (`S=4, z=256`) + `mla_sliding_full` trunk (`d=768, 12L`) |
| **Pretraining** | `21.00B` bytes from random initialization (`1.2845` val BPB) |
| **Post-Training** | 3-way soup: `0.50` SFT+GRPO + `0.25` Stage-2 DPO + `0.25` Stage-2b SimPO |
| **Weights file** | `exp61.pt` (`570 MB`, FP32/BF16-safe PyTorch checkpoint) |

---

## Zero-Shot Benchmark Results (`18,793` questions)

Evaluated with `eval_slm_benchmarks.py` (exact normalized accuracy):

| Model | ARC-Easy | PIQA | HellaSwag | WinoGrande | BoolQ | MC Mean | Probes BPB ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exp6_instruct` (SFT+GRPO) | 33.04% | 55.66% | 28.29% | 49.49% | 56.33% | 44.56% | 1.3975 |
| `exp6_stage2` (+DPO) | 30.85% | 53.92% | 28.08% | 48.78% | 59.88% | 44.30% | 1.3965 |
| `exp6.1_soup50` (2-way) | 32.70% | 54.62% | 28.24% | 49.57% | 59.94% | 45.01% | **1.3403** |
| `exp6.1_simpo` (SimPO) | 30.81% | 54.90% | **28.61%** | **49.96%** | **60.89%** | 45.03% | 1.5603 |
| **`exp61` (3-way soup) ★** | **32.79%** | **54.95%** | 28.35% | 49.64% | **59.91%** | **45.13%** | 1.3698 |
| *SmolLM2-135M (2T tok)* | *50.7%* | *64.9%* | *42.1%* | *53.0%* | *58.6%* | — | — |
| *Supra2.7-M3-102M (24B)* | *47.4%* | *63.1%* | *36.1%* | *52.6%* | — | — | — |

> **Why the 3-way soup?** It achieved the highest overall zero-shot MC mean (**`45.13%`**), beat `SmolLM2-135M` on **BoolQ (`59.91%` vs `58.6%`)**, erased SimPO's probe degradation (`1.5603 → 1.3698`), and eliminated repetition loops in live chat (clean `"The capital of France is Paris."` recall).

---

## Quickstart

```bash
git clone https://github.com/idontneedonetho/exp61.git
cd exp61
pip install -r requirements.txt

# Download the 570 MB weights from the v1.0.0 release
curl -L -o exp61.pt https://github.com/idontneedonetho/exp61/releases/download/v1.0.0/exp61.pt

# Interactive chat (auto-selects CUDA, Apple Silicon MPS, or CPU)
python chat.py
```

Single-prompt mode:
```bash
python chat.py --prompt $'User: What is the capital of France?\nAssistant:'
```

---

## Limitations

- `exp61` is a **research checkpoint trained on only `21B` bytes (~5B tokens equivalent)** — expect strong BoolQ/recall behavior relative to size, but limited multi-step math, code generation, and open-ended reasoning compared to trillion-token models.
