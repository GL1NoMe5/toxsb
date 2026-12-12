# ToxSB — Modular Zero-Forgetting Coding & Agent Models (`Gen 1..Gen 4`)

**ToxSB** (*SB = **SnowBall***) is an open family of modular **SnowballMoE** coding and multimodal agent models (`5.34B` to `9.08B` total, `~5.34–6.47B` active) built atop a **cryptographically frozen `Qwen/Qwen3.5-4B` trunk** (`426/426` text tensors + `297/297` M-RoPE Vision tensors verified SHA-256 bit-exact, `0%` forgetting).

Designed for **everyday local coding and custom agent harnesses** (**OpenCode, Hermes, Cline, Roo Code, Continue, Aider**) with **zero C++ compilation** — physically verified on **NVIDIA CUDA** (**Native Windows without WSL** and **Linux**), with **experimental** support for **AMD ROCm** and **macOS Apple Silicon MPS**.

* **HuggingFace Models:** [huggingface.co/ToxGl](https://huggingface.co/ToxGl) (`ToxGl/ToxSB-Gen1-v1.3` .. `ToxGl/ToxSB-Gen4-v1.0`)
* **Source & Benchmarks:** [github.com/GL1NoMe5/toxsb](https://github.com/GL1NoMe5/toxsb)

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

`toxsb serve` exposes a standard OpenAI-compatible API (`/v1/models`, `/v1/models/{id}`, `/v1/chat/completions`) with **clean streaming `tool_calls`** (zero raw `<tool_call>` XML leaked into `content`), `role: developer` & multi-turn `tool` history, Vision (`image_url`), `max_tokens <= 32768`, `reasoning_effort` (`none | low | medium | high | max`), optional `--api-key`, and a **3-slot CPU Prefix Cache** (`0 MB` extra VRAM -> **`0.19–0.33s` multi-turn TTFT** at `4.5K` context on RTX 3080):

```bash
toxsb config opencode --write     # writes opencode.json in current directory
toxsb config hermes --write       # safely updates Hermes Agent config.yaml (model: block only)
toxsb config cline                # Cline settings
toxsb config roo                  # Roo Code settings
toxsb config continue             # Continue.dev JSON config
toxsb config aider                # Aider CLI one-liner
toxsb config all                  # print every harness snippet
```

Add `--no-ui` to run headless API-only mode (`toxsb serve gen4 --no-ui`).

---

## Choose Your Generation (`Gen 1` -> `Gen 4`)

Every generation preserves 100% of prior frozen weights (`SHA-256` bit-exact) and adds one full-rank `+1.13B` additive `sigmoid`-gated MLP expert in layers `16..31`, controlled by a causal FP32 **`BottleneckStateRouter`** (`0.0%` leakage on general prompts):

| Alias | Model (`HuggingFace`) | Params (Active) | Vision | VRAM (`INT4` / `BF16`) | Verified Highlights (`Pure BF16`) |
|---|---|---:|:---:|---:|---|
| `gen1` | [`ToxGl/ToxSB-Gen1-v1.3`](https://huggingface.co/ToxGl/ToxSB-Gen1-v1.3) | `5.34B` (`~5.34B`) | No | `~3.9 GB` / `~10.7 GB` | **ISO C17/C23:** `McEval-C 29/50` (`2304t`), `xCodeEval-C 45/120` (`22.5×` Stock Think), `MMLU-Pro -0.15 pp` |
| `gen2` | [`ToxGl/ToxSB-Gen2-v1.0`](https://huggingface.co/ToxGl/ToxSB-Gen2-v1.0) | `6.48B` (`~5.34B`) | No | `~4.6 GB` / `~13.0 GB` | **+ Python/TS/SQL Backend:** `HumanEval+ 139/164` (`2304t`), `BigCodeBench-Hard 32/148`, `BIRD 26/150`, `MultiPL-E TS 131/159` |
| `gen3` | [`ToxGl/ToxSB-Gen3-v1.0`](https://huggingface.co/ToxGl/ToxSB-Gen3-v1.0) | `7.95B` (`~5.34–6.5B`) | Yes | `~5.7 GB` / `~15.9 GB` | **+ Frontend & Vision UI:** `Screenshot-to-UI 23/24 (+9/-0)`, `Anti-Slop 62.5%`, `WCAG 51.0%`, `GV40 40/40` |
| `gen4` | [`ToxGl/ToxSB-Gen4-v1.0`](https://huggingface.co/ToxGl/ToxSB-Gen4-v1.0) | `9.08B` (`~5.34–6.5B`) | Yes | `~6.6 GB` / `~18.5 GB` | **+ Multi-Turn Repo/SWE Agent:** **`SWE-Verified-Real-48 14/48 (29.17%, 2.8× Stock, +9/-0, 0 ac)`**, `RepoCLI-48 26/48`, `HE+ 142/164`, `McEval-C 32/50` (`4096t`) |

Sanitized per-task evaluation logs for all 4 generations are included in [`benchmarks/`](./benchmarks/README.md).

---

## Measured Local Speed & Precision Tradeoffs (`RTX 3080`)

No `causal_conv1d` compilation and no `bitsandbytes` build needed on NVIDIA `sm >= 8.0` GPUs:

* **Measured on RTX 3080 (`10 GB` VRAM, `ToxSB Gen 4 v1.0`, `TinyGEMM INT4 g64`, `6.6–7.0 GB` VRAM):**
  * **Linux CUDA (direct engine):** **`65.8–72.5 tok/s`** decode (`E0` active vs `0` experts), **`4.07s`** cold `5.4K` prefill, **`0.19–0.33s`** multi-turn cached TTFT (`4.5K` context).
  * **Native Windows (no WSL, live HTTP SSE):** **`54.3–57.4 tok/s`** decode, **`16.5s`** cold SSD startup + warmup, **`0.25s`** multi-turn cached TTFT.
* **`Pure BF16` vs `INT4` precision:** Headline benchmark tables were measured in **`Pure BF16`**. On `< 22 GB` GPUs, `--quant auto` defaults to PyTorch's built-in `TinyGEMM INT4` (`group_size=64`), which runs `Gen 4 v1.0` + Vision in `~7.0–7.3 GB` VRAM (`cap=8192` default, auto-growing seamlessly to `16K / 24K / 32K` + dynamic overflow for long Hermes prompts). Full RTX 3080 4-bit verification (`enable_thinking=True`, greedy, `4096t`): **`INT4 g64` = `143/164` (`87.20%`) HumanEval+, `29/50` (`58.0%`) McEval-C**; **`INT4 g32` (`--quant int4_g32`) = `31/50` (`62.0%`) McEval-C, `138/164` (`84.15%`) HumanEval+**. On `>= 22 GB` GPUs, `--quant auto` automatically runs lossless **`Pure BF16`**.
* **Platform support:** Physically verified on **NVIDIA CUDA** (Native Windows & Linux). **AMD ROCm** and **macOS Apple Silicon MPS** are supported as **experimental** (`--device auto`).
* **Optional extras:** `pip install 'toxsb[fast]'` (Linux CUDA `flash-linear-attention` prefill acceleration) · `pip install 'toxsb[legacy-gpu]'` (`bitsandbytes` NF4/INT8 for RTX 20xx `sm < 8.0` or `--quant int8`).

---

## Not a LoRA — Verify Integrity in 30 Seconds

Every release ships with a standalone verification script [`verify/verify_integrity.py`](./verify/verify_integrity.py) that proves directly on the model weights:
1. **Cryptographic zero-forgetting:** bit-exact **SHA-256** match of all `426/426` text trunk tensors (and `297/297` Vision tensors on `Gen 3/4`) against `Qwen/Qwen3.5-4B`.
2. **Full-rank experts (not low-rank LoRA):** counts all added `+1.13B` expert parameters (`+4.53B` in `Gen 4`) and computes numerical **SVD effective rank & 99%-energy rank** on expert weight matrices (full rank `~2,000+`, vs LoRA `r = 8..64`).
3. **Causal router gating (`--check-routers`):** verifies `0.0%` leakage on general prose and active firing on domain prompts.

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

* **General knowledge ceiling:** Because the base trunk is cryptographically frozen, general non-coding knowledge equals `Qwen/Qwen3.5-4B`.
* **No native GGUF / Ollama / `llama.cpp` out of the box:** Stateful FP32 `BottleneckStateRouter` layers are not supported by stock GGUF runtimes yet; use the 1-command `toxsb serve` OpenAI server instead.
* **Quantization & platform coverage:** Headline benchmarks are `Pure BF16`; `INT4 g64` trades minor 4-bit accuracy for low VRAM (`--quant int4_g32`, `int8`, and `bf16` are supported). Physically verified on NVIDIA CUDA (Linux and native Windows); AMD ROCm and Apple Silicon MPS are currently **experimental**.

---

## License, Name Policy & Responsible Use

* **License & Attribution:** Released under the **Apache 2.0 License** ([LICENSE](./LICENSE), [NOTICE](./NOTICE)). Built atop the frozen base weights of **[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)** (Apache 2.0).
* **Name Policy:** The name **`ToxSB`** is reserved exclusively for official releases by **`GL1NoMe5` / `ToxGl`**. Derivative models, merges, or fine-tunes must use a different name and may state **"based on ToxSB"**.
* **Responsible Use:** As an ethical request (without modifying or restricting the Apache 2.0 license), please do not use ToxSB to build malware, exploits, or unauthorized intrusion tooling, and please do not distribute safety-stripped versions under the `ToxSB` name.
