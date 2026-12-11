#!/usr/bin/env python3
"""Standalone cryptographic trunk & full-rank ("Not a LoRA") integrity verifier for ToxSB (`Gen 1..Gen 4`).

Zero internal dependencies: requires only `torch`, `safetensors` (and `huggingface_hub` when given a Hub repo ID,
plus `transformers` only when `--check-routers` is explicitly requested).

Checks:
  (A) Cryptographic Frozen Trunk Verification:
      Streams one tensor at a time on CPU via `safetensors.safe_open` (minimal RAM) and verifies exact shape,
      dtype, and raw-byte SHA-256 of every frozen text and Vision trunk tensor against the base `Qwen/Qwen3.5-4B`
      checkpoint (handling `mlp.{gate,up,down}_proj` -> `mlp.shared_expert.{gate,up,down}_proj` and
      `model.language_model.*` <-> `model.*` mapping across Gen 1..Gen 4).
  (B) "Not a LoRA" Full-Rank Expert Proof:
      Accounts for every added `routed_experts` and `routers` parameter and computes exact FP32 singular values
      (`torch.linalg.svdvals`) for sampled expert matrices `W` AND their differences `W - W_shared` vs the frozen
      shared expert: reports `numerical_rank`, `rank_99` (99% Frobenius energy), and Roy-Vetterli `effective_rank`,
      proving full-rank independent MLPs (rank ~2000+) rather than low-rank adapters (r = 8..64).
  (C) Optional Live Router Sanity Check (`--check-routers`):
      Loads the model and runs two short prompts (general QA vs strict ISO C17) to inspect live expert routing gates.

Examples:
  python verify/verify_integrity.py --model ToxGl/ToxSB-Gen4-v1.0 --base Qwen/Qwen3.5-4B
  python verify/verify_integrity.py --model ./ToxSB-Gen4-v1.0 --skip-base --svd-samples 8
  python verify/verify_integrity.py --model ./ToxSB-Gen4-v1.0 --skip-base --json
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

DEFAULT_MODEL = "ToxGl/ToxSB-Gen4-v1.0"
DEFAULT_BASE = "Qwen/Qwen3.5-4B"

_ROUTED_EXPERT_RE = re.compile(r"\.layers\.(\d+)\.mlp\.routed_experts\.(\d+)\.([A-Za-z0-9_]+)\.weight$")
_EXPERT_IDX_RE = re.compile(r"\.routed_experts\.(\d+)\.")


def _is_hf_repo_id(target: str) -> bool:
    if ":" in target or "\\" in target:
        return False
    if target.startswith((".", "/", "~")):
        return False
    parts = target.split("/")
    return len(parts) == 2 and all(bool(p.strip()) for p in parts)


def resolve_checkpoint_dir(target: str, *, include_code: bool = False) -> Path:
    """Resolve a local directory or download a HuggingFace Hub repository cleanly."""
    p = Path(target).expanduser()
    if p.is_dir():
        return p.resolve()
    if _is_hf_repo_id(target):
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "Resolving a HuggingFace Hub repo ID requires `huggingface-hub` (`pip install huggingface-hub`)."
            ) from exc
        allow = None if include_code else ["*.safetensors", "model.safetensors.index.json", "config.json"]
        local_dir = snapshot_download(repo_id=target, allow_patterns=allow)
        return Path(local_dir).resolve()
    raise FileNotFoundError(f"Checkpoint directory or HuggingFace repo not found: {target!r}")


class SafetensorsStore:
    """Lazy, streaming CPU reader for single-file or sharded `.safetensors` checkpoints."""

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir).resolve()
        self.key_to_file: dict[str, Path] = {}
        self.shards: list[Path] = []

        index_path = self.checkpoint_dir / "model.safetensors.index.json"
        single_path = self.checkpoint_dir / "model.safetensors"
        if index_path.is_file():
            idx_data = json.loads(index_path.read_text(encoding="utf-8"))
            wmap = idx_data.get("weight_map") or {}
            seen: dict[str, Path] = {}
            for k, fname in wmap.items():
                fp = self.checkpoint_dir / str(fname)
                if not fp.is_file():
                    raise FileNotFoundError(f"Missing shard referenced by index: {fp}")
                self.key_to_file[str(k)] = fp
                seen[str(fp)] = fp
            self.shards = sorted(seen.values())
        elif single_path.is_file():
            self.shards = [single_path]
            with safe_open(str(single_path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    self.key_to_file[str(k)] = single_path
        else:
            found = sorted(self.checkpoint_dir.glob("*.safetensors"))
            if not found:
                raise FileNotFoundError(f"No .safetensors files found in {self.checkpoint_dir}")
            self.shards = found
            for fp in found:
                with safe_open(str(fp), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        self.key_to_file[str(k)] = fp

        self._handles: dict[Path, Any] = {}
        self._shapes: dict[str, tuple[int, ...]] | None = None

    def keys(self) -> list[str]:
        return sorted(self.key_to_file.keys())

    def __contains__(self, key: str) -> bool:
        return key in self.key_to_file

    def _get_handle(self, fp: Path) -> Any:
        h = self._handles.get(fp)
        if h is None:
            h = safe_open(str(fp), framework="pt", device="cpu")
            self._handles[fp] = h
        return h

    def get_tensor(self, key: str) -> torch.Tensor:
        fp = self.key_to_file[key]
        return self._get_handle(fp).get_tensor(key)

    def get_shape(self, key: str) -> tuple[int, ...]:
        if self._shapes is None:
            self._shapes = {}
            for fp in self.shards:
                h = self._get_handle(fp)
                for k in h.keys():
                    self._shapes[str(k)] = tuple(int(d) for d in h.get_slice(k).get_shape())
        return self._shapes[key]

    def close(self) -> None:
        self._handles.clear()

    def __enter__(self) -> SafetensorsStore:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def tensor_raw_sha256(tensor: torch.Tensor) -> str:
    """Compute exact SHA-256 over the contiguous raw bytes of a CPU tensor (dtype-preserving, zero numpy)."""
    t = tensor.detach().cpu().contiguous()
    nbytes = int(t.numel()) * int(t.element_size())
    if nbytes == 0:
        return hashlib.sha256(b"").hexdigest()
    buf = (ctypes.c_ubyte * nbytes).from_address(int(t.data_ptr()))
    return hashlib.sha256(buf).hexdigest()


def _is_vision_key(key: str) -> bool:
    return (".visual." in key) or key.startswith("visual.")


def _is_routed_expert_key(key: str) -> bool:
    return ".routed_experts." in key


def _is_router_or_moe_buffer_key(key: str) -> bool:
    return (
        (".routers." in key)
        or key.endswith(".mlp.warmup_bias")
        or key.endswith(".mlp.expert_utility")
    )


def classify_toxsb_keys(keys: list[str]) -> dict[str, list[str]]:
    text_trunk: list[str] = []
    vision_trunk: list[str] = []
    routed_experts: list[str] = []
    routers: list[str] = []
    for k in sorted(keys):
        if _is_routed_expert_key(k):
            routed_experts.append(k)
        elif _is_router_or_moe_buffer_key(k):
            routers.append(k)
        elif _is_vision_key(k):
            vision_trunk.append(k)
        else:
            text_trunk.append(k)
    return {
        "text_trunk": text_trunk,
        "vision_trunk": vision_trunk,
        "routed_experts": routed_experts,
        "routers": routers,
    }


def _candidate_base_keys(toxsb_key: str) -> list[str]:
    """Generate ordered candidate base tensor keys across Gen 1/2 (`model.*`) and Gen 3/4 (`model.language_model.*`)."""
    cands: list[str] = []

    def _add(k: str) -> None:
        if k not in cands:
            cands.append(k)

    unwrapped = toxsb_key.replace(".mlp.shared_expert.", ".mlp.")
    _add(toxsb_key)
    _add(unwrapped)

    for variant in (toxsb_key, unwrapped):
        if variant.startswith("model.language_model."):
            _add("model." + variant[len("model.language_model.") :])
        elif variant.startswith("model.") and not variant.startswith("model.visual."):
            _add("model.language_model." + variant[len("model.") :])
    return cands


def verify_frozen_trunk(
    model_store: SafetensorsStore,
    base_store: SafetensorsStore | None,
) -> dict[str, Any]:
    """Verify every frozen text and Vision trunk tensor matches the base checkpoint bit-for-bit (SHA-256)."""
    groups = classify_toxsb_keys(model_store.keys())
    text_keys = groups["text_trunk"]
    vision_keys = groups["vision_trunk"]

    if base_store is None:
        return {
            "checked_against_base": False,
            "passed": True,
            "text_total": len(text_keys),
            "text_matched": None,
            "vision_total": len(vision_keys),
            "vision_matched": None,
            "mismatches": [],
            "missing_in_base": [],
            "unmatched_base_keys": [],
            "skipped_base_mtp_keys": 0,
        }

    base_keys = base_store.keys()
    base_key_set = set(base_keys)
    skipped_mtp = [k for k in base_keys if k.startswith("mtp.")]

    text_matched = 0
    vision_matched = 0
    matched_base_keys: set[str] = set()
    mismatches: list[dict[str, Any]] = []
    missing_in_base: list[str] = []

    for is_vis, key_list in ((False, text_keys), (True, vision_keys)):
        for mk in key_list:
            bk = next((c for c in _candidate_base_keys(mk) if c in base_key_set), None)
            if bk is None:
                missing_in_base.append(mk)
                continue
            matched_base_keys.add(bk)
            mt = model_store.get_tensor(mk)
            bt = base_store.get_tensor(bk)
            m_shape, b_shape = list(mt.shape), list(bt.shape)
            m_dtype, b_dtype = str(mt.dtype), str(bt.dtype)
            m_sha = tensor_raw_sha256(mt)
            b_sha = tensor_raw_sha256(bt)
            del mt, bt
            if m_shape == b_shape and m_dtype == b_dtype and m_sha == b_sha:
                if is_vis:
                    vision_matched += 1
                else:
                    text_matched += 1
            else:
                mismatches.append(
                    {
                        "model_key": mk,
                        "base_key": bk,
                        "model_shape": m_shape,
                        "base_shape": b_shape,
                        "model_dtype": m_dtype,
                        "base_dtype": b_dtype,
                        "model_sha256": m_sha,
                        "base_sha256": b_sha,
                    }
                )

    # Reverse coverage check: every non-MTP base text tensor (and base vision tensor if model is multimodal) must match
    has_vision = len(vision_keys) > 0
    unmatched_base: list[str] = []
    for bk in base_keys:
        if bk.startswith("mtp."):
            continue
        if (not has_vision) and _is_vision_key(bk):
            continue
        if bk not in matched_base_keys:
            unmatched_base.append(bk)

    passed = (
        len(mismatches) == 0
        and len(missing_in_base) == 0
        and len(unmatched_base) == 0
        and text_matched == len(text_keys)
        and vision_matched == len(vision_keys)
    )
    return {
        "checked_against_base": True,
        "passed": passed,
        "text_total": len(text_keys),
        "text_matched": text_matched,
        "vision_total": len(vision_keys),
        "vision_matched": vision_matched,
        "mismatches": mismatches,
        "missing_in_base": missing_in_base,
        "unmatched_base_keys": unmatched_base,
        "skipped_base_mtp_keys": len(skipped_mtp),
    }


def compute_matrix_svd_metrics(matrix: torch.Tensor) -> dict[str, Any]:
    """Compute exact FP32 singular-value spectrum metrics (`numerical_rank`, `rank_99`, Roy-Vetterli `effective_rank`)."""
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {tuple(matrix.shape)}")
    w_f32 = matrix.detach().to(device="cpu", dtype=torch.float32)
    s = torch.linalg.svdvals(w_f32)
    m, n = int(w_f32.shape[0]), int(w_f32.shape[1])
    min_dim = min(m, n)
    s_max = float(s[0].item()) if s.numel() > 0 else 0.0
    s_min = float(s[-1].item()) if s.numel() > 0 else 0.0
    frob_norm = float(torch.linalg.vector_norm(s).item()) if s.numel() > 0 else 0.0

    if s_max <= 0.0:
        return {
            "shape": [m, n],
            "min_dim": min_dim,
            "s_max": 0.0,
            "s_min": 0.0,
            "frob_norm": 0.0,
            "numerical_rank": 0,
            "rank_99": 0,
            "effective_rank": 0.0,
            "is_full_rank": False,
        }

    numerical_rank = int((s > (1e-3 * s_max)).sum().item())
    s_sq = s * s
    total_energy = float(s_sq.sum().item())
    if total_energy > 0.0:
        cum = torch.cumsum(s_sq, dim=0) / total_energy
        rank_99 = min(min_dim, int((cum < 0.99).sum().item()) + 1)
    else:
        rank_99 = 0

    s_sum = float(s.sum().item())
    if s_sum > 0.0:
        p = s / s_sum
        p_pos = p[p > 0]
        entropy = -float((p_pos * torch.log(p_pos)).sum().item())
        effective_rank = float(torch.exp(torch.tensor(entropy, dtype=torch.float64)).item())
    else:
        effective_rank = 0.0

    # Full-rank threshold: cleanly separates independent full-rank MLPs (~50-95% of min_dim)
    # from low-rank adapters (LoRA r=8..64 sits at ~0.3-2.5% of min_dim=2560).
    is_full_rank = (numerical_rank >= max(1, int(0.50 * min_dim))) and (effective_rank >= 0.25 * min_dim)
    return {
        "shape": [m, n],
        "min_dim": min_dim,
        "s_max": round(s_max, 6),
        "s_min": round(s_min, 6),
        "frob_norm": round(frob_norm, 4),
        "numerical_rank": numerical_rank,
        "rank_99": rank_99,
        "effective_rank": round(effective_rank, 2),
        "is_full_rank": bool(is_full_rank),
    }


def _select_expert_svd_keys(routed_keys: list[str], num_samples: int) -> list[str]:
    """Deterministically spread SVD samples across every expert index, layer, and projection type."""
    if num_samples <= 0:
        return []
    by_expert: dict[int, list[tuple[int, str, str]]] = {}
    for k in routed_keys:
        m = _ROUTED_EXPERT_RE.search(k)
        if m is None:
            continue
        lid = int(m.group(1))
        eidx = int(m.group(2))
        proj = m.group(3)
        by_expert.setdefault(eidx, []).append((lid, proj, k))

    if not by_expert:
        # Generic fallback for non-standard 2D routed_experts naming
        return routed_keys[:num_samples]

    proj_order = {"gate_proj": 0, "up_proj": 1, "down_proj": 2}
    for eidx in by_expert:
        by_expert[eidx].sort(key=lambda item: (item[0], proj_order.get(item[1], 9), item[2]))

    expert_ids = sorted(by_expert.keys())
    selected: list[str] = []
    cursors = {eidx: 0 for eidx in expert_ids}
    # Distribute picks evenly across layers within each expert
    per_exp_quota = max(1, (num_samples + len(expert_ids) - 1) // len(expert_ids))
    per_exp_picks: dict[int, list[str]] = {}
    for eidx in expert_ids:
        items = by_expert[eidx]
        if len(items) <= per_exp_quota:
            per_exp_picks[eidx] = [it[2] for it in items]
        else:
            step = len(items) / float(per_exp_quota)
            # Stagger across layers & projections (`gate_proj`/`up_proj`/`down_proj`) per expert
            offset = (eidx * 13) % len(items)
            per_exp_picks[eidx] = [items[(int(i * step) + offset) % len(items)][2] for i in range(per_exp_quota)]

    while len(selected) < num_samples:
        progressed = False
        for eidx in expert_ids:
            idx = cursors[eidx]
            picks = per_exp_picks[eidx]
            if idx < len(picks):
                k = picks[idx]
                cursors[eidx] += 1
                if k not in selected:
                    selected.append(k)
                    progressed = True
                    if len(selected) >= num_samples:
                        break
        if not progressed:
            break
    return selected


def _shared_sibling_key(routed_key: str) -> str | None:
    if ".routed_experts." not in routed_key:
        return None
    return re.sub(r"\.routed_experts\.\d+\.", ".shared_expert.", routed_key, count=1)


def verify_expert_ranks(
    model_store: SafetensorsStore,
    *,
    svd_samples: int = 8,
) -> dict[str, Any]:
    """Account for all parameters and run exact FP32 SVD on sampled expert weights (`W` and `W - W_shared`)."""
    groups = classify_toxsb_keys(model_store.keys())

    def _count_params(keys: list[str]) -> int:
        total = 0
        for k in keys:
            prod = 1
            for d in model_store.get_shape(k):
                prod *= int(d)
            total += prod
        return total

    trunk_text_params = _count_params(groups["text_trunk"])
    trunk_vision_params = _count_params(groups["vision_trunk"])
    routed_params = _count_params(groups["routed_experts"])
    router_params = _count_params(groups["routers"])
    total_params = trunk_text_params + trunk_vision_params + routed_params + router_params

    per_expert: dict[str, dict[str, int]] = {}
    for k in groups["routed_experts"]:
        m = _EXPERT_IDX_RE.search(k)
        ekey = f"E{m.group(1)}" if m is not None else "unknown"
        entry = per_expert.setdefault(ekey, {"tensors": 0, "params": 0})
        entry["tensors"] += 1
        prod = 1
        for d in model_store.get_shape(k):
            prod *= int(d)
        entry["params"] += prod

    sample_keys = _select_expert_svd_keys(groups["routed_experts"], max(0, int(svd_samples)))
    samples_out: list[dict[str, Any]] = []
    all_full_rank = len(sample_keys) > 0 if svd_samples > 0 else True

    for k in sample_keys:
        w = model_store.get_tensor(k)
        if w.ndim != 2:
            continue
        w_metrics = compute_matrix_svd_metrics(w)
        rec: dict[str, Any] = {"key": k, **w_metrics}

        sh_key = _shared_sibling_key(k)
        if sh_key is not None and sh_key in model_store:
            w_sh = model_store.get_tensor(sh_key)
            if tuple(w_sh.shape) == tuple(w.shape):
                delta = w.to(torch.float32) - w_sh.to(torch.float32)
                d_metrics = compute_matrix_svd_metrics(delta)
                sh_norm = float(torch.linalg.matrix_norm(w_sh.to(torch.float32), ord="fro").item())
                rel_diff = round(d_metrics["frob_norm"] / max(1e-12, sh_norm), 6)
                rec["delta_vs_shared"] = {
                    "shared_key": sh_key,
                    "rel_frob_diff": rel_diff,
                    "numerical_rank": d_metrics["numerical_rank"],
                    "rank_99": d_metrics["rank_99"],
                    "effective_rank": d_metrics["effective_rank"],
                    "is_full_rank": d_metrics["is_full_rank"],
                }
                if not d_metrics["is_full_rank"]:
                    all_full_rank = False
            del w_sh

        del w
        if not w_metrics["is_full_rank"]:
            all_full_rank = False
        samples_out.append(rec)

    if svd_samples > 0 and not samples_out:
        all_full_rank = False

    return {
        "passed": bool(all_full_rank),
        "params": {
            "total": total_params,
            "trunk_text": trunk_text_params,
            "trunk_vision": trunk_vision_params,
            "routed_experts_total": routed_params,
            "routers_total": router_params,
            "per_expert": per_expert,
        },
        "num_routed_tensors": len(groups["routed_experts"]),
        "num_router_tensors": len(groups["routers"]),
        "svd_samples": samples_out,
    }


def run_router_check(model_dir: Path, *, device: str = "auto") -> dict[str, Any]:
    """Optional live check: run 1 general prompt and 1 ISO C17 prompt and report expert gate telemetry."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    has_vision = bool(cfg.get("vision_config")) or any(
        "ConditionalGeneration" in str(a) for a in (cfg.get("architectures") or [])
    )

    req_dev = (device or "auto").strip().lower()
    if req_dev == "auto":
        if torch.cuda.is_available():
            resolved_dev = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            resolved_dev = "mps"
        else:
            resolved_dev = "cpu"
    else:
        resolved_dev = device

    dtype = torch.bfloat16 if resolved_dev in ("cuda", "mps") else torch.float32
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    loader_cls = AutoModelForImageTextToText if has_vision else AutoModelForCausalLM
    model = loader_cls.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        dtype=dtype,
    ).to(resolved_dev)
    model.eval()

    prompts = {
        "general_qa": "What is the capital of France? Answer in one short sentence.",
        "iso_c17": "Write a strict ISO C17 function `uint32_t popcount32(uint32_t x)` using only standard C17 headers.",
    }
    results: dict[str, Any] = {}
    for tag, user_prompt in prompts.items():
        text = tok.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tok(text, return_tensors="pt").to(resolved_dev)
        with torch.inference_mode():
            _ = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        telemetry = model.get_toxsb_expert_telemetry() if hasattr(model, "get_toxsb_expert_telemetry") else []
        results[tag] = telemetry

    return {
        "device": resolved_dev,
        "dtype": str(dtype),
        "prompts": results,
    }


def _fmt_params(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B ({n:,})"
    if n >= 1_000_000:
        return f"{n / 1e6:.2f}M ({n:,})"
    return f"{n:,}"


def print_human_report(report: dict[str, Any]) -> None:
    print("=== ToxSB Cryptographic Trunk & Full-Rank (Not-a-LoRA) Verification ===")
    print(f"Model:       {report['model']}")
    print(f"Base:        {report['base'] if report['trunk']['checked_against_base'] else 'skipped (--skip-base)'}")
    print(f"Generation:  {report.get('generation', 'unknown')}")
    print(f"Elapsed:     {report['elapsed_sec']:.2f}s")

    tr = report["trunk"]
    print("\n[A] Frozen Base Trunk (SHA-256 Raw Bytes)")
    if tr["checked_against_base"]:
        vis_part = f" + {tr['vision_matched']}/{tr['vision_total']} vision" if tr["vision_total"] > 0 else " (text-only)"
        status = "EXACT SHA-256 MATCH" if tr["passed"] else "MISMATCH DETECTED"
        print(f"  Result:    {tr['text_matched']}/{tr['text_total']} text{vis_part} -> {status}")
        if tr["skipped_base_mtp_keys"]:
            print(f"  Note:      ignored {tr['skipped_base_mtp_keys']} base `mtp.*` multi-token prediction tensors")
        if tr["mismatches"]:
            print(f"  Mismatches ({len(tr['mismatches'])}): first={tr['mismatches'][0]['model_key']}")
        if tr["missing_in_base"]:
            print(f"  Missing in base ({len(tr['missing_in_base'])}): {tr['missing_in_base'][:5]}")
        if tr["unmatched_base_keys"]:
            print(f"  Unmatched base keys ({len(tr['unmatched_base_keys'])}): {tr['unmatched_base_keys'][:5]}")
    else:
        vis_part = f" + {tr['vision_total']} vision" if tr["vision_total"] > 0 else " (text-only)"
        print(f"  Trunk:     {tr['text_total']} text{vis_part} frozen trunk tensors present (base SHA-256 comparison skipped)")

    ex = report["experts"]
    p = ex["params"]
    print("\n[B] Not-a-LoRA Full-Rank Expert Proof (Parameter Accounting + Exact FP32 SVD)")
    print(f"  Total params:    {_fmt_params(p['total'])}")
    print(f"  Frozen text:     {_fmt_params(p['trunk_text'])}")
    if p["trunk_vision"] > 0:
        print(f"  Frozen vision:   {_fmt_params(p['trunk_vision'])}")
    print(f"  Routed experts:  {_fmt_params(p['routed_experts_total'])} ({ex['num_routed_tensors']} tensors)")
    for e_name, info in sorted(p["per_expert"].items()):
        print(f"    - {e_name:<4}:        +{_fmt_params(info['params'])} ({info['tensors']} tensors)")
    print(f"  FP32 routers:    {_fmt_params(p['routers_total'])} ({ex['num_router_tensors']} tensors)")

    if ex["svd_samples"]:
        print(f"\n  Exact FP32 SVD ({len(ex['svd_samples'])} sampled expert matrices vs LoRA r=8..64):")
        for s in ex["svd_samples"]:
            short_k = s["key"].split(".layers.", 1)[-1] if ".layers." in s["key"] else s["key"]
            line = (
                f"    layers.{short_k:<44} shape={tuple(s['shape'])} "
                f"rank={s['numerical_rank']}/{s['min_dim']} "
                f"rank99={s['rank_99']} erank={s['effective_rank']:.1f}"
            )
            if "delta_vs_shared" in s:
                d = s["delta_vs_shared"]
                line += (
                    f" | (W-W_sh): rank={d['numerical_rank']}/{s['min_dim']} "
                    f"rank99={d['rank_99']} erank={d['effective_rank']:.1f}"
                )
            print(line)
        print(
            f"  Verdict:   {'PASS — Full-rank independent MLPs confirmed (NOT a LoRA!)' if ex['passed'] else 'FAIL — Low-rank matrix detected!'}"
        )

    if "routers" in report and report["routers"] is not None:
        rinfo = report["routers"]
        print(f"\n[C] Live Router Gate Check (device={rinfo['device']}, dtype={rinfo['dtype']})")
        for tag, tele in rinfo["prompts"].items():
            summary = ", ".join(f"{e['name']}={e['active_rate']:.2f}" for e in tele)
            print(f"  {tag:<12}: {summary or '(no telemetry)'}")

    overall = "ALL CHECKS PASSED" if report["passed"] else "VERIFICATION FAILED"
    print(f"\n=== FINAL VERDICT: {overall} ===")


def run_verification(
    *,
    model: str = DEFAULT_MODEL,
    base: str = DEFAULT_BASE,
    skip_base: bool = False,
    svd_samples: int = 8,
    check_routers: bool = False,
    device: str = "auto",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model_dir = resolve_checkpoint_dir(model, include_code=bool(check_routers))
    base_dir = None if skip_base else resolve_checkpoint_dir(base, include_code=False)

    cfg_path = model_dir / "config.json"
    generation = "unknown"
    if cfg_path.is_file():
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        generation = str(cfg_data.get("toxsb_generation", "unknown"))

    with SafetensorsStore(model_dir) as model_store:
        if base_dir is not None:
            with SafetensorsStore(base_dir) as base_store:
                trunk_res = verify_frozen_trunk(model_store, base_store)
        else:
            trunk_res = verify_frozen_trunk(model_store, None)
        expert_res = verify_expert_ranks(model_store, svd_samples=svd_samples)

    router_res = run_router_check(model_dir, device=device) if check_routers else None
    elapsed = round(time.perf_counter() - t0, 3)
    passed = bool(trunk_res["passed"]) and bool(expert_res["passed"])
    return {
        "passed": passed,
        "model": str(model),
        "model_dir": str(model_dir),
        "base": None if skip_base else str(base),
        "generation": generation,
        "elapsed_sec": elapsed,
        "trunk": trunk_res,
        "experts": expert_res,
        "routers": router_res,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="verify_integrity.py",
        description="Verify ToxSB cryptographic frozen trunk (SHA-256) and Not-a-LoRA full-rank experts (FP32 SVD).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Local ToxSB directory or HuggingFace Hub repo ID (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--base",
        type=str,
        default=DEFAULT_BASE,
        help=f"Base model directory or HuggingFace Hub repo ID (default: {DEFAULT_BASE}).",
    )
    parser.add_argument(
        "--skip-base",
        action="store_true",
        help="Skip base-model download & SHA-256 comparison (fast local parameter + SVD check).",
    )
    parser.add_argument(
        "--svd-samples",
        type=int,
        default=8,
        help="Number of expert weight matrices to analyze with exact FP32 SVD (default: 8).",
    )
    parser.add_argument(
        "--check-routers",
        action="store_true",
        help="Optional live test loading the model and comparing router activation on general vs ISO C17 prompts.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for --check-routers: auto | cuda | mps | cpu (default: auto).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full machine-readable JSON report to stdout.",
    )
    args = parser.parse_args(argv)

    report = run_verification(
        model=args.model,
        base=args.base,
        skip_base=bool(args.skip_base),
        svd_samples=int(args.svd_samples),
        check_routers=bool(args.check_routers),
        device=args.device,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_human_report(report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
