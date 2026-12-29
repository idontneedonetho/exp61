# exp61

A small (149M) language model I trained from scratch on raw UTF-8 bytes. There is no BPE or WordPiece tokenizer — it reads and writes bytes directly.

Under the hood it groups bytes into patches of 4 with a small causal VAE (`z=256`) and runs them through a 12-layer attention trunk (`d=768`). I pretrained it on 21B bytes, then blended three post-training runs into one checkpoint (`0.50` SFT+GRPO, `0.25` DPO, `0.25` SimPO).

![Benchmark chart](assets/exp61_benchmarks_v2.png)

## Numbers

Tested zero-shot on 18,793 questions with `eval_slm_benchmarks.py`:

| Model | ARC-Easy | PIQA | HellaSwag | WinoGrande | BoolQ | Avg |
|---|---:|---:|---:|---:|---:|---:|
| exp61 (149M, 21B bytes) | 32.8% | 55.0% | 28.4% | 49.6% | 59.9% | 45.1% |
| Supra2.7-M3-102M (24B) | 47.4% | 63.1% | 36.1% | 52.6% | — | — |
| Supra2.6-Pro-85M (24B) | 54.0% | 65.5% | 41.2% | 53.1% | — | — |
| TinyNX-145M (59B tok) | 56.3% | 66.1% | 42.3% | — | — | — |
| SmolLM2-135M (2T tok) | 50.7% | 64.9% | 42.1% | 53.0% | 58.6% | — |

The blend beat every single run I trained on its own (`44.6%` SFT+GRPO, `44.3%` DPO, `45.0%` 2-way soup, `45.0%` SimPO), cleared SmolLM2-135M on BoolQ (`59.9%` vs `58.6%`), and cleaned up the looping/formatting glitches from SimPO alone.

## Run it

All you need is PyTorch.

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

It only saw 21B bytes (roughly 5B tokens equivalent). It is fun to poke at and does surprisingly well on BoolQ and basic recall, but do not expect solid multi-step math or code out of it.
