# exp61

A small (149M) language model I trained from scratch on raw UTF-8 bytes. There is no BPE or WordPiece tokenizer — it reads and writes bytes directly.

It only saw **21B bytes (~5.2B tokens equivalent)**, which is **4.6x less text** than Supra2.6/2.7 (24B tokens), **11x less** than TinyNX (59B tokens), and **380x less** than SmolLM2 (2T tokens).

Under the hood it groups bytes into patches of 4 with a small causal VAE (`z=256`) and runs them through a 12-layer attention trunk (`d=768`). After pretraining on 21B bytes, I blended three post-training runs into one checkpoint (`0.50` SFT+GRPO, `0.25` DPO, `0.25` SimPO).

![Benchmark chart](assets/exp61_benchmarks_v3.png)

## Numbers

Tested zero-shot on 18,793 questions with `eval_slm_benchmarks.py`:

| Model | Training Data | ARC-Easy | PIQA | HellaSwag | WinoGrande | BoolQ | Avg |
|---|---|---:|---:|---:|---:|---:|---:|
| **exp61 (149M)** | **21B bytes (~5.2B tok eq.)** | 32.8% | 55.0% | 28.4% | 49.6% | **59.9%** | 45.1% |
| Supra2.7-M3-102M | 24B tok (~96B bytes) | 47.4% | 63.1% | 36.1% | 52.6% | — | — |
| Supra2.6-Pro-85M | 24B tok (~96B bytes) | 54.0% | 65.5% | 41.2% | 53.1% | — | — |
| TinyNX-145M | 59B tok (~236B bytes) | 56.3% | 66.1% | 42.3% | — | — | — |
| SmolLM2-135M | 2,000B tok (~8,000B bytes) | 50.7% | 64.9% | 42.1% | 53.0% | 58.6% | — |

Because 1 token is roughly 4 UTF-8 bytes, the other models in this chart saw far more text than `exp61` (and use whole-word BPE tokens instead of raw bytes). Even with 380x less data, `exp61` still cleared SmolLM2-135M on BoolQ (`59.9%` vs `58.6%`), and the 3-way blend beat every single run I trained on its own (`44.6%` SFT+GRPO, `44.3%` DPO, `45.0%` 2-way soup, `45.0%` SimPO).

## Run it

The easiest way is right in your browser (no download, runs locally via WebGPU/WASM): **[Chat with exp61](https://idontneedonetho.github.io/exp61/)** *(fp16 browser preview — run `python chat.py` locally in bf16/fp32 for sharpest answers)*

To run it locally instead, all you need is PyTorch.

```bash
git clone https://github.com/idontneedonetho/exp61.git
cd exp61
pip install -r requirements.txt

# Grab the 570 MB checkpoint
curl -L -o exp61.pt https://github.com/idontneedonetho/exp61/releases/download/v1.0.0/exp61.pt

# Chat (picks CUDA, Apple MPS, or CPU automatically)
python chat.py
```

One-shot prompt:

```bash
python chat.py --prompt $'User: What is the capital of France?\nAssistant:'
```

## Caveats

It only saw 21B bytes (~5.2B tokens equivalent). It is fun to poke at and does surprisingly well on BoolQ and basic recall, but do not expect solid multi-step math or code out of it.
