# ToxSB v1.0 — Modular Coding, Vision UI & Repository-Agent Models (`Gen 1`–`Gen 4`)

**ToxSB** is an open-weights family of modular coding and multimodal repository-agent models (`5.34B` to `9.08B` total parameters, `~5.3B–6.5B` active per token) built sequentially atop a **bit-exact frozen `Qwen/Qwen3.5-4B` trunk** (`1,251/1,251` base and prior-generation tensors preserved SHA-256 bit-exact, `0%` forgetting).

Designed for local development and coding agent harnesses (**Hermes, OpenCode, Cline, Roo Code, Continue, Aider**) with **zero C++ compilation** — physically verified on **NVIDIA CUDA** (**Native Windows without WSL** and **Linux**), with **experimental** support for **AMD ROCm** and **macOS Apple Silicon MPS**.

* **Model Weights (`Gen 1` – `Gen 4`):** [huggingface.co/ToxGl](https://huggingface.co/ToxGl)
* **Source, Inference Engine & Evaluation Logs:** [github.com/GL1NoMe5/toxsb](https://github.com/GL1NoMe5/toxsb)

---

## Evaluation & Local Throughput

![ToxSB Evaluation & Local 4-Bit Runtime Summary](https://raw.githubusercontent.com/GL1NoMe5/toxsb/main/assets/toxsb_benchmarks_table.png)

![ToxSB Benchmark Progression & Speed vs Accuracy](https://raw.githubusercontent.com/GL1NoMe5/toxsb/main/assets/toxsb_capability_charts.png)

Sanitized per-task evaluation logs (`Pure BF16` and local 4-bit verification) are included in [`benchmarks/`](./benchmarks/README.md).

---

## 30-Second Quickstart

### Option 1 — Universal Python (`pip` / `uv`)

```bash
pip install toxsb
toxsb check              # inspect GPU/VRAM & recommended generation
toxsb serve gen4         # auto-downloads ToxGl/ToxSB-Gen4-v1.0 -> http://127.0.0.1:8000/v1
```

### Option 2 — One-Command Native Installers (Auto-Detects GPU & PyTorch)

**Windows (PowerShell — Native CUDA, no WSL, no Visual Studio Build Tools):**
```powershell
.\install.ps1
.\run_toxsb.ps1 -Model gen4
```

**Linux (NVIDIA CUDA · AMD ROCm *experimental*) & macOS (Apple Silicon MPS *experimental*):**
```bash
bash ./install.sh
./.venv/bin/toxsb serve gen4
```

---

## Connect Your Agent Harness in 1 Command

`toxsb serve` exposes a standard OpenAI-compatible API (`/v1/models`, `/v1/models/{id}`, `/v1/chat/completions`) with clean streaming `tool_calls`, `role: developer` & multi-turn `tool` history, Vision (`image_url`), `max_tokens <= 32768`, `reasoning_effort` (`none | low | medium | high | max`), optional `--api-key`, and a 3-slot CPU Prefix Cache (`0 MB` extra VRAM) for sub-second multi-turn cached TTFT:

```bash
toxsb config hermes --write       # updates Hermes Agent config.yaml (model: block only)
toxsb config opencode --write     # writes opencode.json in current directory
toxsb config cline                # Cline settings
toxsb config roo                  # Roo Code settings
toxsb config continue             # Continue.dev JSON config
toxsb config aider                # Aider CLI one-liner
toxsb config all                  # print every harness snippet
```

Add `--no-ui` to run headless API-only mode (`toxsb serve gen4 --no-ui`).

---

## Auto-Quantization by GPU VRAM (`--quant auto`)

`toxsb serve` automatically inspects available GPU memory and selects the optimal native quantization tier (zero C++ build required on NVIDIA `sm >= 8.0`). All measured speeds below are from **`ToxSB Gen 4 v1.0`** on **RTX 3080 10GB (Native Windows, live HTTP SSE)**:

| GPU VRAM Class | Auto Mode (`--quant auto`) | `Gen 4` Footprint (Weights / Idle) | Measured / Expected Speed | Tier |
|---|---|---:|---|---|
| **`6 GB`** (`< 7.5 GB`, e.g. 3060 / 4050 Laptop) | **`int4`** *(INT4 g64 + INT8 lm_head)* | `~6.1 / 6.27 GB` *(add `--quant-vision` for extra KV headroom)* | **`86.5–97.8 tok/s`** *(97.8 general · 86.5 @ 4K cached · 78.2 @ 10K)* | **Best for 6 GB GPUs & max speed** |
| **`8 GB`** (`7.5–9.5 GB`, e.g. RTX 3070 / 4060 8G) | **`int4_g32`** *(INT4 g32 + INT8 lm_head)* | `~6.6 / 6.8 GB` | **`~80–90 tok/s`** *(`62.0%` McEval-C fine-grained 4-bit)* | **Best for 8 GB GPUs** |
| **`10–12 GB`** (`9.5–14.5 GB`, e.g. RTX 3080 10G / 3060 12G / 4070 12G) | **`int4_mixed`** *(Trunk INT8 + Routed INT4 g64 + INT8 lm_head)* | **`7.32 / 7.61 GB`** *(`8.92 GB` peak w/ Windows desktop @ 16K ctx)* | **`70.3–75.2 tok/s`** *(`+25%` vs Qwen3.5-9B Q4_K_M @ 4K cached · `87.8%` HumanEval+)* | **Best for 10–12 GB GPUs (BF16-grade quality)** |
| **`16 GB`** (`14.5–22 GB`, e.g. RTX 4060 Ti 16G / 4080 / 5080) | **`int8`** *(Native W8A16 INT8 + Pure BF16 lm_head & Vision)* | `~10.4 / 10.6 GB` | **`~55–75 tok/s`** *(native Triton W8A16, CUDA-Graph safe, zero extra deps)* | **Best for 16 GB GPUs (near-lossless)** |
| **`24+ GB`** (`>= 22 GB`, e.g. RTX 3090 / 4090 / 5090, A100) | **`bf16`** *(Pure lossless BF16)* | `~18.2 / 18.5 GB` | **Full native BF16 CUDA-Graph throughput** *(reference precision)* | **Best for 24+ GB GPUs (100% lossless)** |

* **Override anytime:** pass `--quant int4`, `--quant int4_g32`, `--quant int4_mixed`, `--quant int8`, or `--quant bf16` explicitly.
* **Legacy GPUs (`sm < 8.0`, e.g. RTX 20xx):** install `pip install 'toxsb[legacy-gpu]'` to enable `--quant nf4`.
* **Platform support:** Physically verified on **NVIDIA CUDA** (Native Windows & Linux). **AMD ROCm** and **macOS Apple Silicon MPS** are supported as **experimental** (`--device auto`).

---

## Choose Your Generation (`Gen 1` → `Gen 4`)

Every generation preserves 100% of prior frozen weights (`SHA-256` bit-exact) and adds one specialized domain module:

| Alias | Model (`HuggingFace`) | Params (Active) | Vision | `int4` / `int4_mixed` / `bf16` | Verified Highlights (`Pure BF16`) |
|---|---|---:|:---:|---:|---|
| `gen1` | [`ToxGl/ToxSB-Gen1-v1.3`](https://huggingface.co/ToxGl/ToxSB-Gen1-v1.3) | `5.34B` (`~5.34B`) | No | `3.9` / `5.1` / `10.7 GB` | **ISO C17/C23:** `McEval-C 29/50` (`2304t`), `xCodeEval-C 45/120`, `MMLU-Pro -0.15 pp` |
| `gen2` | [`ToxGl/ToxSB-Gen2-v1.0`](https://huggingface.co/ToxGl/ToxSB-Gen2-v1.0) | `6.48B` (`~5.34B`) | No | `4.6` / `5.7` / `13.0 GB` | **+ Python/TS/SQL Backend:** `HumanEval+ 139/164`, `BigCodeBench-Hard 32/148`, `BIRD 26/150`, `MultiPL-E TS 131/159` |
| `gen3` | [`ToxGl/ToxSB-Gen3-v1.0`](https://huggingface.co/ToxGl/ToxSB-Gen3-v1.0) | `7.95B` (`~5.34–6.5B`) | Yes | `5.7` / `6.7` / `15.9 GB` | **+ Frontend & Vision UI:** `Screenshot-to-UI 23/24 (95.8%)`, `Anti-Slop 62.5%`, `WCAG 51.0%`, `General Vision 40/40` |
| `gen4` | [`ToxGl/ToxSB-Gen4-v1.0`](https://huggingface.co/ToxGl/ToxSB-Gen4-v1.0) | `9.08B` (`~5.34–6.5B`) | Yes | `6.3` / `7.3` / `18.2 GB` | **+ Multi-Turn Repo/SWE Agent:** **`SWE-Verified-Real-48 14/48 (29.2%, 2.8× base)`**, `RepoCLI-48 26/48`, `HE+ 142/164` (`87.8%` `int4_mixed`), `McEval-C 32/50` (`62.0%` `int4_g32`) |

---

## Weight Checksum Verification

Every release ships with a standalone verification script [`verify/verify_integrity.py`](./verify/verify_integrity.py) that checks directly on the downloaded safetensors:
1. Bit-exact **SHA-256** preservation of all frozen base `Qwen/Qwen3.5-4B` trunk tensors (`426/426` text + `297/297` Vision on `Gen 3/4`) and all prior-generation tensors (`1,251/1,251` in `Gen 4`).
2. Parameter accounting and numerical rank diagnostics of the added domain modules.
3. Optional domain-routing activation checks (`--check-routers`).

```bash
python verify/verify_integrity.py --model ToxGl/ToxSB-Gen4-v1.0 --base Qwen/Qwen3.5-4B
```

---

## Direct HuggingFace `transformers` Usage

All four releases are self-contained (`trust_remote_code=True`, no `toxsb` package required):

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer  # AutoModelForCausalLM for Gen 1/2

model_id = "ToxGl/ToxSB-Gen4-v1.0"
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto"
)
```

---

## Limitations

* **General knowledge ceiling:** Because the base trunk is cryptographically frozen, general non-coding world knowledge matches `Qwen/Qwen3.5-4B`.
* **Runtime format:** Custom routing modules are not supported by stock GGUF / `llama.cpp` / Ollama runtimes yet; use `toxsb serve` or `transformers` (`trust_remote_code=True`).
* **Platform coverage:** Physically verified on NVIDIA CUDA (Native Windows & Linux); AMD ROCm and Apple Silicon MPS are currently **experimental**.

---

## License, Name Policy & Responsible Use

* **License & Attribution:** Released under the **Apache 2.0 License** ([LICENSE](./LICENSE), [NOTICE](./NOTICE)). Built atop the frozen base weights of **[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)** (Apache 2.0).
* **Name Policy:** The name **`ToxSB`** is reserved exclusively for official releases by **`GL1NoMe5` / `ToxGl`**. Derivative models, merges, or fine-tunes must use a different name and may state **"based on ToxSB"**.
* **Responsible Use:** As an ethical request (without modifying or restricting the Apache 2.0 license), please do not use ToxSB to build malware, exploits, or unauthorized intrusion tooling, and please do not distribute safety-stripped versions under the `ToxSB` name.
