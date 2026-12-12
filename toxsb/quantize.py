"""Cross-platform consumer GPU/MPS/CPU quantization & fast-inference loader for ToxSB (`Gen 1..Gen 4`).

Supported platforms (`device="auto"`):
- **NVIDIA CUDA (Native Windows & Linux)** — `TinyGEMM INT4` (`sm >= 8.0`, 0 external deps, CUDA-Graph safe) or lossless `BF16` (`>= 22 GB` VRAM) — *verified on RTX 3080*
- **AMD ROCm (Linux, experimental)** — PyTorch HIP `BF16` / `FP16`
- **Apple Silicon (macOS M1/M2/M3/M4, experimental)** — Metal `MPS` (`BF16` / `FP16`, routers FP32)
- **CPU (Windows / Linux / macOS)** — `BF16` fallback

Supported modes (`QuantMode`):
- `auto`:
  - CUDA `>= 22 GB` VRAM (RTX 3090/4090/5090, A100) -> `bf16` (100% lossless!)
  - CUDA `14.5 – 22 GB` VRAM (RTX 4060 Ti 16G / 4080 / 5080) -> `int8` (zero-dep native W8A16 `GroupInt8Linear g128` + pure `BF16 lm_head`!)
  - CUDA `9.5 – 14.5 GB` VRAM, `sm >= 8.0` (RTX 3080 10G / 3060 12G / 4070 12G) -> `int4_mixed` (100% of 4B trunk + tied `lm_head` in `INT8 g128`, sparse routed experts in `INT4 g64 MSE-clip`; `56x` lower KL vs BF16!)
  - CUDA `7.5 – 9.5 GB` VRAM, `sm >= 8.0` (RTX 3070 8G / 4060 8G) -> `int4_g32` (high-precision `INT4 g32 MSE-clip` + `INT8 g128 lm_head`)
  - CUDA `< 7.5 GB` VRAM, `sm >= 8.0` (6 GB laptops) -> `int4` (compact `INT4 g64 MSE-clip` + `INT8 g128 lm_head`)
  - CUDA `< 14.5 GB` VRAM, `sm < 8.0` (Turing RTX 20xx) -> `nf4` (`bitsandbytes` fallback if installed, else `bf16`/`fp16`)
  - Apple Silicon `mps` / `cpu` -> `bf16` (or `fp16` on older macOS)
- `int4_mixed`: SnowballMoE Full-Trunk-INT8 (`GroupInt8Linear g128` on 100% trunk + `lm_head`, `TinyGemmInt4Linear g64 MSE-clip` on routed experts)
- `int4_g32`  : PyTorch built-in `TinyGemmInt4Linear` (`group_size=32`, MSE-clip) + `INT8 g128 lm_head`
- `int4`      : PyTorch built-in `TinyGemmInt4Linear` (`group_size=64`, MSE-clip) + `INT8 g128 lm_head`
- `int8`      : Zero-dep native Triton/PyTorch `W8A16 GroupInt8Linear g128` on all layers + pure `BF16 lm_head` (CUDA-Graph safe!)
- `nf4`       : `bitsandbytes` `Linear4bit` NF4 double-quant fallback (`pip install toxsb[legacy-gpu]`)
- `bf16`      : Pure lossless BF16 (or FP16 on GPUs without BF16 support)

Strict ToxSB safety invariants:
1. NEVER quantizes `.routers.` / `.router.` (keeps all `BottleneckStateRouter`s strictly FP32!).
2. NEVER quantizes `in_proj_ab` / `in_proj_a` / `in_proj_b` (tiny `7.7 MB` GatedDeltaNet decay/beta gates stay unquantized!).
3. Preserves exact `embed_tokens.weight <-> lm_head.weight` weight tying.
4. Keeps Vision tower in full compute precision by default (~0.66 GB), with optional `--quant-vision`.
5. Automatically supports BOTH text-only (`Gen 1`, `Gen 2`: `ToxSBForCausalLM`) and Vision (`Gen 3`, `Gen 4`: `ToxSBForConditionalGeneration`).
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn

from toxsb.fast_kernels import (
    FastQwen35Attention,
    FastQwen35GatedDeltaNet,
    FusedSwiGLUMLP,
    GroupInt8Linear,
    TiedGroupInt8Embedding,
    TiedTinyGemmInt4Embedding,
    TinyGemmInt4Linear,
    fuse_full_attention_qkv,
    fuse_gated_delta_net,
    fuse_mlp_gate_up,
    fuse_rms_norms,
    install_fast_conv1d_kernel,
    is_triton_usable,
    supports_tinygemm_int4,
)

QuantMode = Literal["auto", "int4_mixed", "int4_g32", "int4", "int8", "nf4", "bf16"]

_FP32_BUFFERS = frozenset({"warmup_bias", "expert_utility", "inv_freq", "_neg_A_exp", "_dt_bias_f32", "_w_eff"})
_SKIP_LINEAR_SUFFIXES = (".in_proj_ab", ".in_proj_a", ".in_proj_b", ".lm_head")


def _has_mps() -> bool:
    mps_backend = getattr(torch.backends, "mps", None)
    return bool(mps_backend is not None and mps_backend.is_available())


def _has_bitsandbytes() -> bool:
    try:
        import bitsandbytes  # noqa: F401

        return True
    except Exception:
        return False


def resolve_device(device: str = "auto") -> str:
    """Resolve `auto` (or requested device) across Windows/Linux CUDA/ROCm, Apple Silicon MPS, and CPU."""
    req = (device or "auto").strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if _has_mps():
            return "mps"
        return "cpu"
    if req.startswith("cuda"):
        if torch.cuda.is_available():
            return req
        fallback = "mps" if _has_mps() else "cpu"
        print(f"[ToxSB] Requested device='{device}' but CUDA is unavailable — falling back to '{fallback}'.", flush=True)
        return fallback
    if req == "mps":
        if _has_mps():
            return "mps"
        print("[ToxSB] Requested device='mps' but Apple MPS is unavailable — falling back to 'cpu'.", flush=True)
        return "cpu"
    return req


def choose_compute_dtype(device: str) -> torch.dtype:
    """Select the highest-quality native compute dtype supported by `device` (routers always stay FP32)."""
    dev = resolve_device(device)
    if dev.startswith("cuda") and torch.cuda.is_available():
        try:
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        except Exception:
            pass
        return torch.float16
    if dev == "mps":
        try:
            _ = torch.zeros((1,), device="mps", dtype=torch.bfloat16)
            return torch.bfloat16
        except Exception:
            return torch.float16
    return torch.bfloat16


def choose_quant_mode(
    requested: QuantMode = "auto",
    *,
    device: str = "auto",
) -> Literal["int4_mixed", "int4_g32", "int4", "int8", "nf4", "bf16"]:
    dev = resolve_device(device)
    if not (dev.startswith("cuda") and torch.cuda.is_available()):
        return "bf16"
    if requested != "auto":
        if requested in ("int4", "int4_g32", "int4_mixed") and not supports_tinygemm_int4(dev):
            if _has_bitsandbytes():
                return "nf4"
            raise RuntimeError(
                f"Requested --quant {requested} requires an NVIDIA sm>=8.0 GPU (RTX 30xx/40xx/50xx) with PyTorch TinyGEMM. "
                "Use --quant int8, --quant bf16, or install legacy 4-bit support: `pip install 'toxsb[legacy-gpu]'`."
            )
        return requested
    dev_idx = torch.device(dev).index or 0
    total_gb = torch.cuda.get_device_properties(dev_idx).total_memory / 1e9
    if total_gb >= 22.0:
        return "bf16"
    if total_gb >= 14.5:
        return "int8"
    if supports_tinygemm_int4(dev):
        if total_gb >= 9.5:
            return "int4_mixed"
        if total_gb >= 7.5:
            return "int4_g32"
        return "int4"
    if _has_bitsandbytes():
        return "nf4"
    return "bf16"


def _should_quantize_linear(fqn: str, mod: nn.Module, *, quant_vision: bool = False) -> bool:
    if not isinstance(mod, nn.Linear):
        return False
    if (".routers." in fqn) or fqn.endswith(".router") or (".router." in fqn):
        return False
    if fqn == "lm_head" or any(fqn.endswith(sfx) for sfx in _SKIP_LINEAR_SUFFIXES):
        return False
    if (not quant_vision) and (".visual." in fqn or fqn.startswith("visual.")):
        return False
    if (".layers." in fqn) or (quant_vision and (".visual." in fqn or fqn.startswith("visual."))):
        return True
    return False


def _set_submodule(root: nn.Module, fqn: str, new_mod: nn.Module) -> None:
    parts = fqn.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _move_remaining_params_and_buffers(
    model: nn.Module,
    *,
    skip_types: tuple[type[nn.Module], ...],
    device: str,
    compute_dtype: torch.dtype,
) -> None:
    target_dev_type = torch.device(device).type
    for fqn, mod in model.named_modules():
        if isinstance(mod, skip_types):
            continue
        is_router = (".routers." in fqn) or fqn.endswith(".router") or (".router." in fqn)
        for _pname, p in list(mod.named_parameters(recurse=False)):
            target_dt = torch.float32 if is_router else (compute_dtype if p.is_floating_point() else p.dtype)
            if p.device.type != target_dev_type or p.dtype != target_dt:
                p.data = p.data.to(device=device, dtype=target_dt)
        for bname, b in list(mod.named_buffers(recurse=False)):
            if b is None:
                continue
            target_dt = torch.float32 if (is_router or bname in _FP32_BUFFERS) else b.dtype
            if b.device.type != target_dev_type or b.dtype != target_dt:
                mod._buffers[bname] = b.to(device=device, dtype=target_dt)

    # Re-tie embed_tokens <-> lm_head cleanly on GPU when both use standard nn.Parameter weights
    inner = getattr(model, "model", model)
    core = getattr(inner, "language_model", inner)
    if (
        hasattr(model, "lm_head")
        and hasattr(core, "embed_tokens")
        and isinstance(getattr(model.lm_head, "weight", None), torch.Tensor)
        and isinstance(getattr(core.embed_tokens, "weight", None), torch.Tensor)
    ):
        model.lm_head.weight = core.embed_tokens.weight
    if hasattr(model, "ensure_fp32_routers"):
        model.ensure_fp32_routers()


def _quantize_linear_native(
    lin: nn.Linear,
    *,
    qtype: Literal["int4_g64", "int4_g32", "int8"],
    device: str = "cuda",
) -> nn.Module:
    if qtype == "int8":
        return GroupInt8Linear.from_linear(lin, group_size=128, device=device)
    gs = 32 if qtype == "int4_g32" else 64
    return TinyGemmInt4Linear.from_linear(lin, group_size=gs, device=device)


def _quantize_concat_native(
    linears: list[nn.Linear],
    *,
    qtype: Literal["int4_g64", "int4_g32", "int8"],
    device: str = "cuda",
) -> nn.Module:
    if qtype == "int8":
        return GroupInt8Linear.from_concat_linears(linears, group_size=128, device=device)
    gs = 32 if qtype == "int4_g32" else 64
    return TinyGemmInt4Linear.from_concat_linears(linears, group_size=gs, device=device)


def _fuse_and_quantize_on_gpu(
    model: nn.Module,
    *,
    trunk_qtype: Literal["int4_g64", "int4_g32", "int8"] = "int4_g64",
    routed_qtype: Literal["int4_g64", "int4_g32", "int8"] = "int4_g64",
    device: str = "cuda",
) -> tuple[int, int, int, int]:
    """Fuse MLPs (`gate_up_proj`), GDN (`in_proj_qkvz`), and FullAttn (`qkv_proj`) directly on GPU into native INT8/INT4."""
    inner = getattr(model, "model", model)
    core = getattr(inner, "language_model", inner)
    layers = getattr(core, "layers", [])
    fused_mlps = 0
    fused_gdn = 0
    fused_attn = 0
    replaced = 0

    def _quant_swiglu_on_gpu(
        mlp_mod: nn.Module,
        qtype: Literal["int4_g64", "int4_g32", "int8"],
    ) -> FusedSwiGLUMLP:
        nonlocal replaced
        gp: nn.Linear = mlp_mod.gate_proj  # type: ignore[assignment]
        up: nn.Linear = mlp_mod.up_proj  # type: ignore[assignment]
        dp: nn.Linear = mlp_mod.down_proj  # type: ignore[assignment]
        q_gu = _quantize_concat_native([gp, up], qtype=qtype, device=device)
        q_dp = _quantize_linear_native(dp, qtype=qtype, device=device)
        mlp_mod.gate_proj = None  # type: ignore[assignment]
        mlp_mod.up_proj = None  # type: ignore[assignment]
        mlp_mod.down_proj = None  # type: ignore[assignment]
        replaced += 2
        act = "gelu" if isinstance(getattr(mlp_mod, "act_fn", None), nn.GELU) else "silu"
        return FusedSwiGLUMLP(q_gu, q_dp, hidden_act=act)

    for layer in layers:
        # 1. Fuse & quantize GatedDeltaNet directly on GPU (in_proj_qkvz + out_proj -> trunk_qtype; in_proj_ab -> BF16)
        la = getattr(layer, "linear_attn", None)
        if la is not None and not isinstance(la, FastQwen35GatedDeltaNet) and hasattr(la, "in_proj_qkv"):
            q_qkvz = _quantize_concat_native([la.in_proj_qkv, la.in_proj_z], qtype=trunk_qtype, device=device)
            q_out = _quantize_linear_native(la.out_proj, qtype=trunk_qtype, device=device)
            # Build FastQwen35GatedDeltaNet shell with BF16 in_proj_ab on GPU and swap quantized qkvz/out_proj
            w_b = la.in_proj_b.weight.detach()
            w_a = la.in_proj_a.weight.detach()
            fast_la = FastQwen35GatedDeltaNet.__new__(FastQwen35GatedDeltaNet)
            nn.Module.__init__(fast_la)
            fast_la.hidden_size = int(la.hidden_size)
            fast_la.num_v_heads = int(la.num_v_heads)
            fast_la.num_k_heads = int(la.num_k_heads)
            fast_la.head_k_dim = int(la.head_k_dim)
            fast_la.head_v_dim = int(la.head_v_dim)
            fast_la.key_dim = int(la.key_dim)
            fast_la.value_dim = int(la.value_dim)
            fast_la.conv_dim = int(la.conv_dim)
            fast_la.conv_kernel_size = int(la.conv_kernel_size)
            fast_la.layer_idx = int(la.layer_idx)
            fast_la.activation = str(la.activation)
            fast_la.layer_type = str(la.layer_type)
            fast_la.norm_eps = float(la.norm.variance_epsilon)
            fast_la.conv1d = la.conv1d
            fast_la.norm = la.norm
            fast_la.dt_bias = la.dt_bias
            fast_la.A_log = la.A_log
            with torch.no_grad():
                fast_la.register_buffer("_neg_A_exp", -la.A_log.detach().to(torch.float32).exp(), persistent=False)
                fast_la.register_buffer("_dt_bias_f32", la.dt_bias.detach().to(torch.float32), persistent=False)
            fast_la.in_proj_qkvz = q_qkvz
            fast_la.out_proj = q_out
            ab = nn.Linear(fast_la.hidden_size, fast_la.num_v_heads * 2, bias=False, device=device, dtype=torch.bfloat16)
            with torch.no_grad():
                ab.weight[: fast_la.num_v_heads].copy_(w_b, non_blocking=True)
                ab.weight[fast_la.num_v_heads :].copy_(w_a, non_blocking=True)
            fast_la.in_proj_ab = ab
            fast_la._fla_recurrent = None
            fast_la._fla_rms_norm_gated = None
            try:
                from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule

                fast_la._fla_recurrent = fused_recurrent_gated_delta_rule
            except Exception:
                pass
            try:
                from fla.modules.fused_norm_gate import rms_norm_gated

                fast_la._fla_rms_norm_gated = rms_norm_gated
            except Exception:
                pass
            layer.linear_attn = fast_la
            del la
            fused_gdn += 1
            replaced += 2

        # 1b. Fuse & quantize FullAttention (q_proj + k_proj + v_proj -> qkv_proj, o_proj -> trunk_qtype) directly on GPU
        sa = getattr(layer, "self_attn", None)
        if sa is not None and not isinstance(sa, FastQwen35Attention) and hasattr(sa, "q_proj"):
            q_qkv = _quantize_concat_native([sa.q_proj, sa.k_proj, sa.v_proj], qtype=trunk_qtype, device=device)
            q_o = _quantize_linear_native(sa.o_proj, qtype=trunk_qtype, device=device)
            fast_sa = FastQwen35Attention(sa, qkv_proj=q_qkv, o_proj=q_o)
            sa.q_proj = None  # type: ignore[assignment]
            sa.k_proj = None  # type: ignore[assignment]
            sa.v_proj = None  # type: ignore[assignment]
            sa.o_proj = None  # type: ignore[assignment]
            layer.self_attn = fast_sa
            del sa
            fused_attn += 1
            replaced += 2

        # 2. Fuse & quantize MLPs directly on GPU (trunk dense/shared -> trunk_qtype; sparse routed -> routed_qtype)
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        if hasattr(mlp, "shared_expert") and hasattr(mlp, "routed_experts"):
            se = mlp.shared_expert
            if hasattr(se, "gate_proj") and isinstance(se.gate_proj, nn.Linear):
                mlp.shared_expert = _quant_swiglu_on_gpu(se, trunk_qtype)
                fused_mlps += 1
            for idx in range(len(mlp.routed_experts)):
                re_mod = mlp.routed_experts[idx]
                if hasattr(re_mod, "gate_proj") and isinstance(re_mod.gate_proj, nn.Linear):
                    mlp.routed_experts[idx] = _quant_swiglu_on_gpu(re_mod, routed_qtype)
                    fused_mlps += 1
        elif hasattr(mlp, "gate_proj") and isinstance(mlp.gate_proj, nn.Linear):
            layer.mlp = _quant_swiglu_on_gpu(mlp, trunk_qtype)
            fused_mlps += 1

    return fused_mlps, fused_gdn, fused_attn, replaced


def _replace_with_native_quant_stream_to_cuda(
    model: nn.Module,
    *,
    mode_name: str,
    trunk_qtype: Literal["int4_g64", "int4_g32", "int8"],
    routed_qtype: Literal["int4_g64", "int4_g32", "int8"],
    backend_name: str,
    device: str = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    quant_vision: bool = False,
    vision_qtype: Literal["int4_g64", "int4_g32", "int8"] | None = None,
    quant_lm_head: bool = True,
    enable_fusions: bool = True,
) -> dict[str, Any]:
    """Stream CPU `nn.Linear` layers directly into zero-dep GPU `GroupInt8Linear` / `TinyGemmInt4Linear` (CUDA-Graph safe)."""
    t0 = time.perf_counter()
    fused_mlps = 0
    fused_gdn = 0
    fused_attn = 0
    replaced = 0
    if enable_fusions:
        fused_mlps, fused_gdn, fused_attn, replaced = _fuse_and_quantize_on_gpu(
            model,
            trunk_qtype=trunk_qtype,
            routed_qtype=routed_qtype,
            device=device,
        )

    eff_quant_vision = bool(quant_vision or (vision_qtype is not None))
    eff_vision_qtype = vision_qtype if vision_qtype is not None else routed_qtype
    targets = [
        (fqn, mod)
        for fqn, mod in list(model.named_modules())
        if _should_quantize_linear(fqn, mod, quant_vision=eff_quant_vision)
    ]
    skipped_shape = 0
    vision_replaced = 0
    for fqn, lin in targets:
        out_f, in_f = lin.weight.shape
        is_vis = (".visual." in fqn) or fqn.startswith("visual.")
        if is_vis:
            qt = eff_vision_qtype
        elif ".routed_experts." in fqn:
            qt = routed_qtype
        else:
            qt = trunk_qtype
        if qt != "int8":
            if out_f % 8 != 0 or in_f % 32 != 0:
                skipped_shape += 1
                continue
        elif in_f % 16 != 0:
            skipped_shape += 1
            continue
        q_lin = _quantize_linear_native(lin, qtype=qt, device=device)
        _set_submodule(model, fqn, q_lin)
        del lin
        replaced += 1
        if is_vis:
            vision_replaced += 1

    # Optionally quantize `lm_head` + tied `embed_tokens` to lossless-grade INT8 g128 BEFORE moving remaining params
    # so the 1.27 GB BF16 matrix NEVER spikes GPU VRAM on 8-10 GB cards (kept pure BF16 on `int8` 16 GB mode!).
    lm_head_quantized = False
    lm_head_dtype = "bf16"
    lm_head_group_size: int | None = None
    if quant_lm_head and hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Linear):
        _lm_out_f, lm_in_f = model.lm_head.weight.shape
        if lm_in_f % 32 == 0:
            inner = getattr(model, "model", model)
            core = getattr(inner, "language_model", inner)
            old_lm = model.lm_head
            old_emb = getattr(core, "embed_tokens", None)
            is_tied = (
                bool(getattr(getattr(model, "config", None), "tie_word_embeddings", True))
                and isinstance(old_emb, nn.Embedding)
                and old_emb.weight.data_ptr() == old_lm.weight.data_ptr()
            )
            q_lm = GroupInt8Linear.from_linear(old_lm, group_size=128, device=device)
            model.lm_head = q_lm
            if is_tied:
                core.embed_tokens = TiedGroupInt8Embedding(q_lm, dtype=compute_dtype)
            del old_lm, old_emb
            gc.collect()
            torch.cuda.empty_cache()
            replaced += 1
            lm_head_quantized = True
            lm_head_dtype = "int8"
            lm_head_group_size = int(q_lm.group_size)

    _move_remaining_params_and_buffers(
        model,
        skip_types=(TinyGemmInt4Linear, TiedTinyGemmInt4Embedding, GroupInt8Linear, TiedGroupInt8Embedding),
        device=device,
        compute_dtype=compute_dtype,
    )
    gc.collect()
    torch.cuda.empty_cache()
    vram_gb = torch.cuda.memory_allocated() / 1e9
    return {
        "mode": mode_name,
        "backend": backend_name,
        "trunk_qtype": trunk_qtype,
        "routed_qtype": routed_qtype,
        "quantized_linears": replaced,
        "skipped_shape_linears": skipped_shape,
        "quant_vision": bool(vision_replaced > 0),
        "vision_dtype": (eff_vision_qtype if vision_replaced > 0 else "bf16"),
        "lm_head_quantized": bool(lm_head_quantized),
        "lm_head_dtype": lm_head_dtype,
        "lm_head_group_size": lm_head_group_size,
        "fused_mlps": fused_mlps,
        "fused_gdn": fused_gdn,
        "fused_attn": fused_attn,
        "vram_allocated_gb": round(vram_gb, 3),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _replace_with_tinygemm_int4_stream_to_cuda(
    model: nn.Module,
    *,
    group_size: int = 64,
    device: str = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    quant_vision: bool = False,
    quant_lm_head: bool = True,
    enable_fusions: bool = True,
) -> dict[str, Any]:
    """Backwards-compatible entry point for uniform TinyGEMM INT4 (`g64` or `g32`)."""
    qt: Literal["int4_g64", "int4_g32"] = "int4_g32" if int(group_size) == 32 else "int4_g64"
    info = _replace_with_native_quant_stream_to_cuda(
        model,
        mode_name=f"int4_g{group_size}" if int(group_size) != 64 else "int4",
        trunk_qtype=qt,
        routed_qtype=qt,
        backend_name="torch_tinygemm_int4",
        device=device,
        compute_dtype=compute_dtype,
        quant_vision=quant_vision,
        quant_lm_head=quant_lm_head,
        enable_fusions=enable_fusions,
    )
    info["group_size"] = int(group_size)
    return info


def _replace_with_bnb_nf4_stream_to_cuda(
    model: nn.Module,
    *,
    device: str = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    quant_vision: bool = False,
) -> dict[str, Any]:
    """Replace eligible CPU `nn.Linear` layers with `bnb.nn.Linear4bit` (NF4 double-quant) streaming directly to GPU."""
    try:
        import bitsandbytes as bnb
    except ImportError as exc:
        raise RuntimeError(
            "Quantization mode 'nf4' requires optional package `bitsandbytes`. "
            "Install it with `pip install 'toxsb[legacy-gpu]'`, or use `--quant int4` / `--quant bf16` (zero external deps)."
        ) from exc

    t0 = time.perf_counter()
    targets = [
        (fqn, mod)
        for fqn, mod in list(model.named_modules())
        if _should_quantize_linear(fqn, mod, quant_vision=quant_vision)
    ]
    replaced = 0
    for fqn, lin in targets:
        has_bias = lin.bias is not None
        q_lin = bnb.nn.Linear4bit(
            lin.in_features,
            lin.out_features,
            bias=has_bias,
            compute_dtype=compute_dtype,
            compress_statistics=True,
            quant_type="nf4",
        )
        w_cpu = lin.weight.detach().to(device="cpu", dtype=compute_dtype).contiguous()
        q_lin.weight = bnb.nn.Params4bit(
            w_cpu,
            requires_grad=False,
            compress_statistics=True,
            quant_type="nf4",
        )
        if has_bias:
            q_lin.bias = nn.Parameter(lin.bias.detach().to(device="cpu", dtype=compute_dtype).contiguous(), requires_grad=False)
        q_lin = q_lin.to(device)
        _set_submodule(model, fqn, q_lin)
        del lin, w_cpu
        replaced += 1
        if replaced % 64 == 0:
            gc.collect()

    _move_remaining_params_and_buffers(
        model,
        skip_types=(bnb.nn.Linear4bit,),
        device=device,
        compute_dtype=compute_dtype,
    )
    gc.collect()
    torch.cuda.empty_cache()
    vram_gb = torch.cuda.memory_allocated() / 1e9
    return {
        "mode": "nf4",
        "backend": "bitsandbytes_nf4",
        "quantized_linears": replaced,
        "quant_vision": bool(quant_vision),
        "vram_allocated_gb": round(vram_gb, 3),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _replace_with_bnb_int8_stream_to_cuda(
    model: nn.Module,
    *,
    device: str = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    quant_vision: bool = False,
) -> dict[str, Any]:
    """Stream CPU `nn.Linear` layers to `bnb.nn.Linear8bitLt` (INT8) on GPU."""
    try:
        import bitsandbytes as bnb
    except ImportError as exc:
        raise RuntimeError(
            "Quantization mode 'int8' requires optional package `bitsandbytes`. "
            "Install it with `pip install 'toxsb[legacy-gpu]'`, or use `--quant int4` / `--quant bf16` (zero external deps)."
        ) from exc

    t0 = time.perf_counter()
    targets = [
        (fqn, mod)
        for fqn, mod in list(model.named_modules())
        if _should_quantize_linear(fqn, mod, quant_vision=quant_vision)
    ]
    replaced = 0
    for fqn, lin in targets:
        has_bias = lin.bias is not None
        q_lin = bnb.nn.Linear8bitLt(
            lin.in_features,
            lin.out_features,
            bias=has_bias,
            has_fp16_weights=False,
            threshold=6.0,
        )
        w_cpu = lin.weight.detach().to(device="cpu", dtype=torch.float16).contiguous()
        q_lin.weight = bnb.nn.Int8Params(w_cpu, requires_grad=False, has_fp16_weights=False)
        if has_bias:
            q_lin.bias = nn.Parameter(lin.bias.detach().to(device="cpu", dtype=torch.float16).contiguous(), requires_grad=False)
        q_lin = q_lin.to(device)
        _set_submodule(model, fqn, q_lin)
        del lin, w_cpu
        replaced += 1
        if replaced % 64 == 0:
            gc.collect()

    _move_remaining_params_and_buffers(
        model,
        skip_types=(bnb.nn.Linear8bitLt,),
        device=device,
        compute_dtype=compute_dtype,
    )
    gc.collect()
    torch.cuda.empty_cache()
    vram_gb = torch.cuda.memory_allocated() / 1e9
    return {
        "mode": "int8",
        "backend": "bitsandbytes_int8",
        "quantized_linears": replaced,
        "quant_vision": bool(quant_vision),
        "vram_allocated_gb": round(vram_gb, 3),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _detect_is_vision_release(model_dir: str) -> bool:
    cfg_path = Path(model_dir) / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if cfg.get("model_type") == "toxsb_text":
                return False
            if "vision_config" in cfg and cfg["vision_config"]:
                return True
            archs = cfg.get("architectures") or []
            if any("ConditionalGeneration" in str(a) for a in archs):
                return True
            if any("CausalLM" in str(a) for a in archs):
                return False
        except Exception:
            pass
    return True


def load_toxsb_for_inference(
    model_dir: str,
    *,
    quant: QuantMode = "auto",
    device: str = "auto",
    quant_vision: bool = False,
    quant_lm_head: bool | None = None,
    enable_fusions: bool = True,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load standalone HuggingFace `ToxSB` release (`Gen 1..Gen 4`, `trust_remote_code=True`) with fast kernels & quantization."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    resolved_dev = resolve_device(device)
    is_cuda = resolved_dev.startswith("cuda") and torch.cuda.is_available()
    is_mps = resolved_dev == "mps" and _has_mps()
    compute_dtype = choose_compute_dtype(resolved_dev)
    resolved_mode = choose_quant_mode(quant, device=resolved_dev) if is_cuda else "bf16"
    # Default lm_head policy: pure BF16 on `int8` (16 GB+ tier) & `bf16`; lossless-grade INT8 g128 on `int4*` (6-12 GB tier).
    effective_quant_lm_head = (resolved_mode != "int8") if quant_lm_head is None else bool(quant_lm_head)
    is_vision = _detect_is_vision_release(model_dir)
    t_load0 = time.perf_counter()

    # Probe Triton JIT once upfront (outside any CUDA Graph capture) so all kernels share cached status!
    triton_usable = is_triton_usable(resolved_dev) if is_cuda else False
    conv1d_patched = install_fast_conv1d_kernel()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    loader_cls = AutoModelForImageTextToText if is_vision else AutoModelForCausalLM

    model = loader_cls.from_pretrained(
        model_dir,
        trust_remote_code=True,
        dtype=compute_dtype,
        low_cpu_mem_usage=True,
    )
    model.eval()
    if hasattr(model, "ensure_fp32_routers"):
        model.ensure_fp32_routers()

    # For native GPU-streaming modes (`int4`, `int4_g32`, `int4_mixed`, `int8`) we fuse directly on GPU (0 CPU copy spike!).
    # For BF16 / NF4 / MPS / CPU we apply zero-loss linear fusions before device transfer.
    fused_mlps = 0
    fused_gdn = 0
    fused_attn = 0
    fused_norms = 0
    use_native_gpu_quant = is_cuda and resolved_mode in ("int4", "int4_g32", "int4_mixed", "int8")
    if enable_fusions and not use_native_gpu_quant:
        fused_mlps = fuse_mlp_gate_up(model)
        fused_gdn = fuse_gated_delta_net(model)
        fused_attn = fuse_full_attention_qkv(model)

    if is_cuda:
        if resolved_mode == "int4":
            qinfo = _replace_with_tinygemm_int4_stream_to_cuda(
                model,
                group_size=64,
                device=resolved_dev,
                compute_dtype=torch.bfloat16,
                quant_vision=quant_vision,
                quant_lm_head=effective_quant_lm_head,
                enable_fusions=enable_fusions,
            )
            fused_mlps = int(qinfo.get("fused_mlps", 0))
            fused_gdn = int(qinfo.get("fused_gdn", 0))
            fused_attn = int(qinfo.get("fused_attn", 0))
        elif resolved_mode == "int4_g32":
            qinfo = _replace_with_tinygemm_int4_stream_to_cuda(
                model,
                group_size=32,
                device=resolved_dev,
                compute_dtype=torch.bfloat16,
                quant_vision=quant_vision,
                quant_lm_head=effective_quant_lm_head,
                enable_fusions=enable_fusions,
            )
            fused_mlps = int(qinfo.get("fused_mlps", 0))
            fused_gdn = int(qinfo.get("fused_gdn", 0))
            fused_attn = int(qinfo.get("fused_attn", 0))
        elif resolved_mode == "int4_mixed":
            # On 10 GB GPUs (< 11.5 GB total VRAM), quantize Vision tower to lossless-grade INT8 g128 (~0.30 GB saved,
            # cos=0.99998) so 16K context stays safely below the Windows WDDM spillover ceiling; keep BF16 on >= 12 GB!
            dev_idx = torch.device(resolved_dev).index or 0
            total_gb = torch.cuda.get_device_properties(dev_idx).total_memory / 1e9
            auto_vis_qtype: Literal["int4_g64", "int4_g32", "int8"] | None = (
                "int4_g64" if quant_vision else ("int8" if total_gb < 11.5 else None)
            )
            qinfo = _replace_with_native_quant_stream_to_cuda(
                model,
                mode_name="int4_mixed",
                trunk_qtype="int8",
                routed_qtype="int4_g64",
                backend_name="toxsb_trunk_int8_routed_int4",
                device=resolved_dev,
                compute_dtype=torch.bfloat16,
                quant_vision=quant_vision,
                vision_qtype=auto_vis_qtype,
                quant_lm_head=effective_quant_lm_head,
                enable_fusions=enable_fusions,
            )
            fused_mlps = int(qinfo.get("fused_mlps", 0))
            fused_gdn = int(qinfo.get("fused_gdn", 0))
            fused_attn = int(qinfo.get("fused_attn", 0))
        elif resolved_mode == "int8":
            qinfo = _replace_with_native_quant_stream_to_cuda(
                model,
                mode_name="int8",
                trunk_qtype="int8",
                routed_qtype="int8",
                backend_name="toxsb_triton_w8a16_int8",
                device=resolved_dev,
                compute_dtype=compute_dtype,
                quant_vision=quant_vision,
                quant_lm_head=effective_quant_lm_head,
                enable_fusions=enable_fusions,
            )
            fused_mlps = int(qinfo.get("fused_mlps", 0))
            fused_gdn = int(qinfo.get("fused_gdn", 0))
            fused_attn = int(qinfo.get("fused_attn", 0))
        elif resolved_mode == "nf4":
            qinfo = _replace_with_bnb_nf4_stream_to_cuda(
                model, device=resolved_dev, compute_dtype=compute_dtype, quant_vision=quant_vision
            )
        else:
            model = model.to(device=resolved_dev)
            _move_remaining_params_and_buffers(
                model, skip_types=(), device=resolved_dev, compute_dtype=compute_dtype
            )
            dt_tag = "bf16" if compute_dtype == torch.bfloat16 else "fp16"
            qinfo = {
                "mode": dt_tag,
                "backend": f"pytorch_{dt_tag}",
                "quantized_linears": 0,
                "quant_vision": False,
                "vram_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
                "elapsed_sec": 0.0,
            }
    elif is_mps:
        t_m0 = time.perf_counter()
        model = model.to(device=resolved_dev)
        _move_remaining_params_and_buffers(
            model, skip_types=(), device=resolved_dev, compute_dtype=compute_dtype
        )
        dt_tag = "bf16" if compute_dtype == torch.bfloat16 else "fp16"
        mps_alloc = 0.0
        if hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
            try:
                mps_alloc = round(torch.mps.current_allocated_memory() / 1e9, 3)
            except Exception:
                mps_alloc = 0.0
        qinfo = {
            "mode": f"mps_{dt_tag}",
            "backend": f"apple_mps_{dt_tag}",
            "quantized_linears": 0,
            "quant_vision": False,
            "vram_allocated_gb": mps_alloc,
            "elapsed_sec": round(time.perf_counter() - t_m0, 2),
        }
    else:
        qinfo = {
            "mode": "cpu_bf16",
            "backend": "cpu_bf16",
            "quantized_linears": 0,
            "quant_vision": False,
            "vram_allocated_gb": 0.0,
            "elapsed_sec": 0.0,
        }

    # Replace all 81 zero-centered Qwen3_5RMSNorm modules with single-kernel Triton / ATen FastQwen35RMSNorm
    if enable_fusions:
        fused_norms = fuse_rms_norms(model)
        for mod in model.modules():
            if hasattr(mod, "_w_eff") and isinstance(mod._w_eff, torch.Tensor):
                mod._w_eff = mod._w_eff.to(device=resolved_dev, dtype=torch.float32)
            if hasattr(mod, "_w_eff_native") and isinstance(mod._w_eff_native, torch.Tensor):
                mod._w_eff_native = mod._w_eff_native.to(device=resolved_dev, dtype=compute_dtype)

    # Build L1 zero-sync packed FP32 routers + static GPU telemetry/bitmask buffers AFTER moving to target device
    packed_layers = model.enable_fast_inference() if hasattr(model, "enable_fast_inference") else 0

    qinfo["device"] = resolved_dev
    qinfo["compute_dtype"] = str(compute_dtype).replace("torch.", "")
    qinfo["has_vision"] = bool(getattr(model, "has_vision", is_vision))
    qinfo["fused_mlps"] = int(fused_mlps)
    qinfo["fused_gdn"] = int(fused_gdn)
    qinfo["fused_attn"] = int(fused_attn)
    qinfo["fused_norms"] = int(fused_norms)
    qinfo["packed_moe_layers"] = int(packed_layers)
    qinfo["fast_conv1d_triton"] = bool(conv1d_patched)
    qinfo["triton_usable"] = bool(triton_usable)
    qinfo["total_load_sec"] = round(time.perf_counter() - t_load0, 2)
    return model, tokenizer, qinfo
