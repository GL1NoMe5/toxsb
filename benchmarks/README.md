# ToxSB (`Gen 1 .. Gen 4`) — Verified Per-Task Evaluation Logs

This directory contains sanitized per-task evaluation verdicts (`Pure BF16`, identical prompts, harnesses, and token budgets against the cryptographically frozen base `Qwen/Qwen3.5-4B`) backing all benchmark numbers reported in the README and HuggingFace Model Cards.

## Consolidated Summary (`Pure BF16`, Exact File Counts)

| Generation | Budget | Key Domain Results | Anti-Forgetting Guards |
|---|---|---|---|
| **`Gen 1 v1.3`** (`gen1_v13/`) | `2304t` (`C++: 1024t`) | `McEval-C`: **`29/50`** (`+7` vs Stock Think `22/50`), `xCodeEval-C`: **`45/120`** (`22.5×` Stock Think), `MultiPL-E C++`: **`122/161`** | `MMLU-Pro -0.15 pp`, `IFEval +0.0..+0.6 pp` |
| **`Gen 2 v1.0`** (`gen2_v10/`) | `2304t` (`BCB: 3072t`) | `HumanEval+`: **`139/164`**, `BigCodeBench-Hard`: **`32/148`**, `BIRD-SQLite`: **`26/150`**, `MultiPL-E TS`: **`131/159`** | `McEval-C`: **`31/50`** |
| **`Gen 3 v1.0`** (`gen3_v10/`) | `4096t` | `Screenshot-to-UI`: **`23/24`** (`95.83%`), `Anti-Slop`: **`62.5%`**, `WCAG`: **`51.04%`** (`frontend_playwright_96.json`) | `General Vision 40`: **`40/40`**, `HumanEval+`: **`141/164`**, `MultiPL-E TS`: **`131/159`**, `McEval-C`: **`31/50`** |
| **`Gen 4 v1.0`** (`gen4_v10/`) | `10t` agentic / `4096t` guards | `SWE-Verified-Real-48`: **`14/48`** vs Stock `5/48` (`+9/-0`, `p=0.0039`, `0` anticheat); `RepoCLI-48`: **`26/48`** vs Stock `25/48` (`0` anticheat) | `HumanEval+`: **`142/164`** (`86.59%`), `MultiPL-E TS`: **`133/159`** (`83.65%`), `McEval-C`: **`32/50`** (`64.00%`), `General Vision 40`: **`40/40`** |

See [`summary_gen1_to_gen4.json`](./summary_gen1_to_gen4.json) for machine-readable totals, and each `gen*/` folder for per-task JSON/JSONL records (including head-to-head `ToxSB Gen 4 v1.0` vs frozen `Qwen/Qwen3.5-4B` patch diffs on `SWE-Verified-Real-48` and `RepoCLI-48`).
