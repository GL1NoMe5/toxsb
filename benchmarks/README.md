# ToxSB (`Gen 1 .. Gen 4`) — Verified Per-Task Evaluation Logs

This directory contains sanitized per-task evaluation verdicts (`Pure BF16`, identical prompts, harnesses, and token budgets against the cryptographically frozen base `Qwen/Qwen3.5-4B`) backing all benchmark numbers reported in the README and HuggingFace Model Cards.

## Consolidated Summary (`Pure BF16`, Exact File Counts)

| Generation | Budget | Key Domain Results | Anti-Forgetting Guards |
|---|---|---|---|
| **`Gen 1 v1.3`** (`gen1_v13/`) | `2304t` (`C++: 1024t`) | `McEval-C`: **`29/50`** (`+7` vs Stock Think `22/50`), `xCodeEval-C`: **`45/120`** (`22.5×` Stock Think), `MultiPL-E C++`: **`122/161`** | `MMLU-Pro -0.15 pp`, `IFEval +0.0..+0.6 pp` |
| **`Gen 2 v1.0`** (`gen2_v10/`) | `2304t` (`BCB: 3072t`) | `HumanEval+`: **`139/164`**, `BigCodeBench-Hard`: **`32/148`**, `BIRD-SQLite`: **`26/150`**, `MultiPL-E TS`: **`131/159`** | `McEval-C`: **`31/50`** |
| **`Gen 3 v1.0`** (`gen3_v10/`) | `4096t` | `Screenshot-to-UI`: **`23/24`** (`95.83%`), `Anti-Slop`: **`62.5%`**, `WCAG`: **`51.04%`** (`frontend_playwright_96.json`) | `General Vision 40`: **`40/40`**, `HumanEval+`: **`141/164`**, `MultiPL-E TS`: **`131/159`**, `McEval-C`: **`31/50`** |
| **`Gen 4 v1.0`** (`gen4_v10/`) | `10t` agentic / `4096t` guards | `SWE-Verified-Real-48`: **`14/48`** (`29.2%`) vs `Qwen3.5-9B` `10/48` (`20.8%`) & `Qwen3.5-4B` `5/48` (`10.4%`); `RepoCLI-48`: **`26/48`** (`54.2%`) | `HumanEval+`: **`142/164`** (`86.6%`), `MultiPL-E TS`: **`133/159`** (`83.6%`), `McEval-C`: **`32/50`** (`64.0%`), `General Vision 40`: **`40/40`** |
| *Peer Baseline:* **`Qwen/Qwen3.5-9B`** (`qwen35_9b_bf16/`) | Identical `Pure BF16` budgets | `SWE-Verified-Real-48`: `10/48` (`20.8%`), `RepoCLI-48`: `29/48` (`60.4%`), `Screenshot-to-UI`: `7/24` (`29.2%`), `Anti-Slop`: `36/96` (`37.5%`), `WCAG`: `35/96` (`36.5%`), `xCodeEval-C`: `12/120` (`10.0%`) | `HumanEval+`: `144/164` (`87.8%`), `MultiPL-E TS`: `142/159` (`89.3%`), `BigCodeBench-Hard`: `35/148` (`23.6%`), `McEval-C`: `31/50` (`62.0%`), `General Vision 40`: `40/40` |

See [`summary_gen1_to_gen4.json`](./summary_gen1_to_gen4.json) and [`qwen35_9b_bf16/summary.json`](./qwen35_9b_bf16/summary.json) for machine-readable totals, and each directory for per-task JSON/JSONL records (including head-to-head patch diffs on `SWE-Verified-Real-48` and `RepoCLI-48`).
