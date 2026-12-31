# vae-guely-bytes

Small language models I train from scratch on raw UTF-8 bytes (`vocab=256`). There is no BPE or WordPiece tokenizer — they read and write bytes directly. Each experiment lives on its own branch (`exp6.1`, `exp8`, ...).

## Current release: `Exp8-135M` (v5 distilled + tool-calling, branch `exp8`)

**Try it right in your browser (no download, WebGPU/WASM + live Wikipedia search & calculator tools):** **[Chat with Exp8-135M (v5)](https://idontneedonetho.github.io/vae-guely-bytes/)** *(~285 MB fp16 ONNX — multi-length `fp16`↔`ONNX` parity verified; zero server cost).*

`Exp8-135M` (`134,983,352` params) uses an `S=2` causal Byte-Patch VAE (`z=256`), an 8-layer wide MLA+CLA trunk (`d=1024`), and a **Rectified Flow-Matching head (`LatentFlowHead`)**. Pretraining stopped at `33.3B` processed bytes over an initial `4.45B`-byte slice (`~1.1B` tokens equivalent, repeated `7.5×` — **`Exp9-134M`** is now pretraining on the full `170.45B`-byte pool with H-Net dynamic patching and 3:1 Gated DeltaNet).

Post-training (`v5`) ran end-to-end without training on benchmark distributions:
1. **Single sequence-distillation pass** (`50,000` screened [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) + [GroundInstruct](https://huggingface.co/datasets/TinyNX/GroundInstruct) trajectories + `6,000` deterministic tool/state exercises, 13-gram decontaminated against all 5 benchmark splits, mixed with `25%` natural-text replay by supervised bytes).
2. **Anchored preference alignment** (APO-zero & SimPO from frozen Stage 1 on [UltraFeedback](https://huggingface.co/datasets/argilla/ultrafeedback-binarized-preferences-cleaned), plus anti-loop DPO and 600-group verifiable GRPO with full 256-byte KL anchoring). Held-out non-benchmark selection picked the **APO** checkpoint (`selected.pt`).

![Exp8-135M v5 Official lm-eval Benchmarks](assets/exp8_v5_benchmarks_okabe_ito.png)

### Official `lm-eval-harness` (`0.4.12`, 0-shot, full 18,793-question splits) & Blind Tool Eval

| Benchmark / Suite | Split Size | Metric | Exp8-135M (v5) | Notes |
|---|---:|---|---:|---|
| **ARC-Easy** | 2,376 | `acc_norm` / `acc` | `33.88%` / `37.75%` | Official `lm-eval` |
| **PIQA** | 1,838 | `acc_norm` / `acc` | `56.47%` / `56.80%` | Official `lm-eval` |
| **HellaSwag** | 10,042 | `acc_norm` / `acc` | `29.65%` / `27.81%` | Official `lm-eval` |
| **WinoGrande** | 1,267 | `acc` | **`52.41%`** | Ties GPT-2 124M (`52.4%`), beats Pythia-160M (`51.0%`) |
| **BoolQ** | 3,270 | `acc` | `47.77%` | Official `lm-eval` |
| **Blind Tool Calls** | 40 | exact JSON + answer | **`39 / 40` (`97.5%`)** | Unforced `<|tool|>` tag + schema + grounded reply |
| **Blind Multi-Turn & Math** | 120 | exact match | **`91 / 120` (`75.8%`)** | Includes 20/20 state corrections & 20/20 calc |

Because `Exp8-135M` only saw a `4.45B`-byte unique pretraining slice (`~53×` smaller than TinyNX's `59B` tokens and `~1,800×` smaller than SmolLM2's `2T` tokens), the browser UI pairs the byte model with client-side **`search(query)`** (Wikipedia REST API) and **`calculator(expression)`** tools using the exact Harmony `<|tool|>` / `<|tool_result|>` loop it was distilled on.

---

## Previous release: `exp6.1` (branch `exp6.1`)

A 149M byte-level model trained from scratch on **21B bytes (~5.2B tokens equivalent)** using fixed 4-byte causal VAE patches (`z=256`) and a 12-layer attention trunk (`d=768`), blended across three post-training runs (`0.50` SFT+GRPO, `0.25` DPO, `0.25` SimPO).

![exp6.1 Benchmark chart](assets/exp61_benchmarks_v3.png)

## Run locally with PyTorch

```bash
git clone https://github.com/idontneedonetho/vae-guely-bytes.git
cd vae-guely-bytes
pip install -r requirements.txt

# Interactive Harmony CLI chat (auto-picks CUDA, Apple MPS, or CPU)
python chat.py --ckpt path/to/selected.pt
```

### Dataset Attribution

`Exp8-135M (v5)` post-training includes trajectories adapted from [HuggingFaceTB/smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) (Apache-2.0), [TinyNX/GroundInstruct](https://huggingface.co/datasets/TinyNX/GroundInstruct) (CC BY-SA 4.0, Wikipedia-grounded search/calculator trajectories), and [argilla/ultrafeedback-binarized-preferences-cleaned](https://huggingface.co/datasets/argilla/ultrafeedback-binarized-preferences-cleaned) (MIT).
