"""Standalone unit & integrity tests for the public `toxsb` package and `verify/verify_integrity.py`.

Zero external lab dependencies: constructs mini multimodal (`Gen 3/4`) and text-only (`Gen 1/2`) ToxSB models
directly from `ToxSBConfig` / `ToxSBTextConfig`, validates fast kernels, `ToxSBFastDecoder` + 3-slot Prefix Cache,
cross-platform device resolution, and cryptographic SHA-256 + full-rank SVD verification.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig, Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5RMSNorm,
    torch_recurrent_gated_delta_rule,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from toxsb.configuration_toxsb import ToxSBConfig, ToxSBTextConfig
from toxsb.fast_decode import ToxSBFastDecoder
from toxsb.fast_kernels import (
    FastQwen35Attention,
    FastQwen35GatedDeltaNet,
    FastQwen35RMSNorm,
    FusedSwiGLUMLP,
    _unwrap_pure_torch_fn,
    fuse_full_attention_qkv,
    fuse_gated_delta_net,
    fuse_mlp_gate_up,
    fuse_rms_norms,
    torch_fast_recurrent_gated_delta_step,
)
from toxsb.modeling_toxsb import ToxSBForCausalLM, ToxSBForConditionalGeneration
from toxsb.quantize import choose_compute_dtype, choose_quant_mode, resolve_device


def _load_verify_module() -> Any:
    script = _REPO_ROOT / "verify" / "verify_integrity.py"
    spec = importlib.util.spec_from_file_location("toxsb_verify_integrity", str(script))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _MiniTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def __init__(self) -> None:
        self._map = {i: chr(65 + (i % 26)) for i in range(1, 256)}
        self._map[0] = "<|im_end|>"

    def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        parts: list[str] = []
        for x in ids:
            ix = int(x)
            if skip_special_tokens and ix == 0:
                continue
            parts.append(self._map.get(ix, f"<{ix}>"))
        return "".join(parts)


def _tiny_surgery_spec(
    *,
    layer_ids: list[int],
    n_experts: int = 2,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    is_multimodal: bool = True,
) -> dict[str, Any]:
    moe_layers = []
    for lid in layer_ids:
        moe_layers.append(
            {
                "layer_idx": int(lid),
                "hidden_size": int(hidden_size),
                "intermediate_size": int(intermediate_size),
                "num_routed_experts": int(n_experts),
                "top_k": 1,
                "routing_mode": "sigmoid",
                "gate_thresholds": [0.50] * n_experts,
                "router_bottleneck_dims": [8] * n_experts,
                "router_types": ["state"] * n_experts,
                "router_state_inits": [-4.5] * n_experts,
                "router_write_gate_taus": [0.02] * n_experts,
                "router_amp_taus": [0.02] * n_experts,
                "router_has_frozen_amp": [False] * n_experts,
                "router_ema_betas": [0.0] * n_experts,
                "router_ema_mode": "ema_mask",
            }
        )
    return {
        "format_version": 3,
        "is_multimodal": bool(is_multimodal),
        "tie_word_embeddings": True,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "moe_layers": moe_layers,
    }


def _make_tiny_toxsb(*, multimodal: bool, n_experts: int = 2, seed: int = 42, fire_expert_0: bool = True) -> Any:
    torch.manual_seed(seed)
    text_kwargs: dict[str, Any] = {
        "vocab_size": 256,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "tie_word_embeddings": True,
    }
    surgery = _tiny_surgery_spec(layer_ids=[2, 3], n_experts=n_experts, is_multimodal=multimodal)
    if multimodal:
        text_cfg = Qwen3_5TextConfig(**text_kwargs)
        vis_cfg = Qwen3_5VisionConfig(
            depth=1,
            hidden_size=16,
            out_hidden_size=32,
            intermediate_size=32,
            num_heads=2,
            patch_size=4,
            spatial_merge_size=2,
            temporal_patch_size=2,
        )
        cfg = ToxSBConfig(
            text_config=text_cfg,
            vision_config=vis_cfg,
            tie_word_embeddings=True,
            toxsb_surgery=surgery,
            toxsb_generation="Gen 4 v1.0",
        )
        model: Any = ToxSBForConditionalGeneration(cfg)
    else:
        cfg_txt = ToxSBTextConfig(
            **text_kwargs,
            toxsb_surgery=surgery,
            toxsb_generation="Gen 2 v1.0",
        )
        model = ToxSBForCausalLM(cfg_txt)

    # Give experts non-zero down_proj weights and optionally make expert 0 fire deterministically
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".routed_experts." in name and ".down_proj." in name:
                p.normal_(mean=0.0, std=0.05)
            if fire_expert_0 and ".routers.0.fc2.bias" in name:
                p[0] = 3.0
                p[1] = 3.0
            if fire_expert_0 and ".routers.0.amp_linear.bias" in name:
                p.fill_(1.0)
    model.ensure_fp32_routers()
    model.eval()
    return model


@pytest.mark.parametrize("multimodal", [True, False])
def test_standalone_toxsb_configs_fp32_routers_and_fast_packed_parity(multimodal: bool) -> None:
    model = _make_tiny_toxsb(multimodal=multimodal, n_experts=2, seed=101 if multimodal else 202)
    assert model.has_vision is multimodal

    # Cast model to bfloat16 and verify ensure_fp32_routers keeps ALL routers strictly FP32
    model = model.to(dtype=torch.bfloat16)
    model.ensure_fp32_routers()
    for fqn, p in model.named_parameters():
        if ".routers." in fqn:
            assert p.dtype == torch.float32, f"Router param {fqn} was not FP32: {p.dtype}"
    model = model.to(dtype=torch.float32)
    model.ensure_fp32_routers()
    # Use CPU-safe fused GatedDeltaNet so tests pass on CPU even when CUDA-only `fla` is installed
    fuse_gated_delta_net(model)

    # Compare unpacked vs packed fast inference on prefill + single-token decode
    prompt = torch.tensor([[11, 22, 33, 44, 55]], dtype=torch.long)
    step_tok = torch.tensor([[66]], dtype=torch.long)
    with torch.inference_mode():
        model.reset_toxsb_router_states(active=True)
        out_p = model(input_ids=prompt, use_cache=True)
        out_d_ref = model(input_ids=step_tok, past_key_values=out_p.past_key_values, use_cache=True).logits

    n_fast = model.enable_fast_inference()
    assert n_fast == 2
    with torch.inference_mode():
        model.reset_toxsb_router_states(active=True)
        out_p2 = model(input_ids=prompt, use_cache=True)
        model.sync_toxsb_fast_states(reset_telemetry=True)
        out_d_fast = model(input_ids=step_tok, past_key_values=out_p2.past_key_values, use_cache=True).logits

    max_diff = float((out_d_ref - out_d_fast).abs().max().item())
    assert max_diff < 1e-4, f"Packed router decode mismatch (multimodal={multimodal}): {max_diff}"

    tele = model.get_toxsb_expert_telemetry()
    assert len(tele) == 2
    assert tele[0]["active_rate"] > 0.5
    assert tele[0]["fired"] is True


def test_standalone_fast_kernels_bit_exact_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q35

    torch.manual_seed(7)

    # 1. FastQwen35RMSNorm vs Qwen3_5RMSNorm
    orig_norm = Qwen3_5RMSNorm(32, eps=1e-6)
    with torch.no_grad():
        orig_norm.weight.normal_(0.0, 0.2)
    fast_norm = FastQwen35RMSNorm(orig_norm)
    x = torch.randn(2, 5, 32, dtype=torch.float32)
    y_ref = orig_norm(x)
    y_fast = fast_norm(x)
    assert float((y_ref - y_fast).abs().max().item()) < 1e-5

    # 2. torch_fast_recurrent_gated_delta_step vs pure-PyTorch torch_recurrent_gated_delta_rule (grouped heads hk != hv)
    bsz, hk, hv, dk, dv = 1, 2, 4, 8, 8
    q = torch.randn(bsz, 1, hk, dk)
    k = torch.randn(bsz, 1, hk, dk)
    v = torch.randn(bsz, 1, hv, dv)
    g = -torch.rand(bsz, 1, hv) * 0.5
    beta = torch.sigmoid(torch.randn(bsz, 1, hv))
    st0 = torch.randn(bsz, hv, dk, dv)
    pure_recurrent_ref = _unwrap_pure_torch_fn(torch_recurrent_gated_delta_rule)
    ref_out, ref_st = pure_recurrent_ref(
        q.repeat_interleave(hv // hk, dim=2),
        k.repeat_interleave(hv // hk, dim=2),
        v,
        g=g,
        beta=beta,
        initial_state=st0.clone(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    fast_out, fast_st = torch_fast_recurrent_gated_delta_step(q, k, v, g=g, beta=beta, state=st0.clone())
    assert float((ref_out - fast_out).abs().max().item()) < 1e-5
    assert float((ref_st - fast_st).abs().max().item()) < 1e-5

    # 3. Full model fusions: FusedSwiGLUMLP + FastQwen35GatedDeltaNet + FastQwen35Attention + FastQwen35RMSNorm
    # Unwrap HF hub-kernel wrappers on CPU so unfused Qwen3_5GatedDeltaNet runs its pure-PyTorch reference cleanly
    monkeypatch.setattr(q35, "torch_chunk_gated_delta_rule", _unwrap_pure_torch_fn(q35.torch_chunk_gated_delta_rule))
    monkeypatch.setattr(
        q35, "torch_recurrent_gated_delta_rule", _unwrap_pure_torch_fn(q35.torch_recurrent_gated_delta_rule)
    )
    model = _make_tiny_toxsb(multimodal=False, n_experts=2, seed=303)
    inp = torch.tensor([[3, 7, 15, 23, 31, 47]], dtype=torch.long)
    with torch.inference_mode():
        model.reset_toxsb_router_states(active=False)
        logits_before = model(input_ids=inp, use_cache=False).logits

    assert fuse_mlp_gate_up(model) > 0
    assert fuse_gated_delta_net(model) == 3
    assert fuse_full_attention_qkv(model) == 1
    assert fuse_rms_norms(model) > 0
    assert any(isinstance(m, FusedSwiGLUMLP) for m in model.modules())
    assert any(isinstance(m, FastQwen35GatedDeltaNet) for m in model.modules())
    assert any(isinstance(m, FastQwen35Attention) for m in model.modules())
    assert any(isinstance(m, FastQwen35RMSNorm) for m in model.modules())

    with torch.inference_mode():
        model.reset_toxsb_router_states(active=False)
        logits_after = model(input_ids=inp, use_cache=False).logits
    assert float((logits_before - logits_after).abs().max().item()) < 1e-4


def test_standalone_fast_decoder_and_three_slot_prefix_cache_bit_exact() -> None:
    model = _make_tiny_toxsb(multimodal=True, n_experts=2, seed=404)
    fuse_mlp_gate_up(model)
    fuse_gated_delta_net(model)
    fuse_full_attention_qkv(model)
    fuse_rms_norms(model)

    tok = _MiniTokenizer()
    dec = ToxSBFastDecoder(model, tok, use_cuda_graph=False, default_cache_len=64)

    # Turn 1: prompt of 10 tokens with system_prefix_len=5 and prompt_prefix_len=8
    p1 = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    inp1 = {"input_ids": torch.tensor([p1], dtype=torch.long), "attention_mask": torch.ones((1, len(p1)), dtype=torch.long)}
    res1 = dec.generate(
        inp1,
        max_new_tokens=6,
        eos_token_ids=[0],
        do_sample=False,
        system_prefix_len=5,
        prompt_prefix_len=8,
        use_prefix_cache=True,
    )
    assert res1.cached_prompt_tokens == 0
    assert res1.completion_tokens == 6

    # Turn 2A: continue from Turn 1 (hits `turn_end` snapshot) vs cold uncached baseline
    p2 = p1 + res1.generated_ids + [40, 41, 42]
    inp2 = {"input_ids": torch.tensor([p2], dtype=torch.long), "attention_mask": torch.ones((1, len(p2)), dtype=torch.long)}
    res2_cached = dec.generate(inp2, max_new_tokens=5, eos_token_ids=[0], do_sample=False, use_prefix_cache=True)
    assert res2_cached.cached_prompt_tokens > 0

    dec.reset_prefix_cache()
    res2_cold = dec.generate(inp2, max_new_tokens=5, eos_token_ids=[0], do_sample=False, use_prefix_cache=False)
    assert res2_cold.cached_prompt_tokens == 0
    assert res2_cached.generated_ids == res2_cold.generated_ids

    # Turn 2B: D == 1 single-token delta-prefill hit matches cold uncached bit-exact
    dec.reset_prefix_cache()
    _ = dec.generate(inp1, max_new_tokens=3, eos_token_ids=[0], do_sample=False, prompt_prefix_len=8, use_prefix_cache=True)
    p_d1 = p1[:8] + [77]
    inp_d1 = {"input_ids": torch.tensor([p_d1], dtype=torch.long), "attention_mask": torch.ones((1, len(p_d1)), dtype=torch.long)}
    res_d1_cached = dec.generate(inp_d1, max_new_tokens=4, eos_token_ids=[0], do_sample=False, use_prefix_cache=True)
    assert res_d1_cached.cached_prompt_tokens == 8

    dec.reset_prefix_cache()
    res_d1_cold = dec.generate(inp_d1, max_new_tokens=4, eos_token_ids=[0], do_sample=False, use_prefix_cache=False)
    assert res_d1_cached.generated_ids == res_d1_cold.generated_ids


def test_quantize_crossplatform_device_and_dtype_helpers() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in ("cuda", "mps", "cpu")
    assert choose_quant_mode("auto", device="cpu") == "bf16"
    dt = choose_compute_dtype("cpu")
    assert dt in (torch.bfloat16, torch.float32)


def _build_synthetic_base_and_toxsb(
    tmp_path: Path,
    *,
    multimodal: bool = True,
    expert_mode: str = "full_rank",
    tamper_base_byte: bool = False,
) -> tuple[Path, Path]:
    torch.manual_seed(1234)
    base_dir = tmp_path / "base_qwen"
    toxsb_dir = tmp_path / "toxsb_model"
    base_dir.mkdir(parents=True, exist_ok=True)
    toxsb_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic base checkpoint (Qwen3.5 multimodal layout + ignored mtp head)
    w_embed = torch.randn(64, 32, dtype=torch.bfloat16)
    w_norm = torch.randn(32, dtype=torch.bfloat16)
    w_gate = torch.randn(128, 64, dtype=torch.bfloat16)
    w_up = torch.randn(128, 64, dtype=torch.bfloat16)
    w_down = torch.randn(64, 128, dtype=torch.bfloat16)
    w_vis = torch.randn(32, 32, dtype=torch.bfloat16)
    w_mtp = torch.randn(16, 16, dtype=torch.bfloat16)

    base_tensors: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": w_embed,
        "model.language_model.norm.weight": w_norm,
        "model.language_model.layers.16.mlp.gate_proj.weight": w_gate,
        "model.language_model.layers.16.mlp.up_proj.weight": w_up,
        "model.language_model.layers.16.mlp.down_proj.weight": w_down,
        "model.visual.blocks.0.attn.proj.weight": w_vis,
        "mtp.0.proj.weight": w_mtp,
    }
    save_file(base_tensors, str(base_dir / "model.safetensors"))
    (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8", newline="\n")

    prefix = "model.language_model" if multimodal else "model"
    toxsb_gate = w_gate.clone()
    if tamper_base_byte:
        # Flip exactly ONE bit in raw bfloat16 storage!
        raw = toxsb_gate.view(torch.uint8).clone()
        raw[0, 0] = raw[0, 0] ^ 0x01
        toxsb_gate = raw.view(torch.bfloat16)

    toxsb_tensors: dict[str, torch.Tensor] = {
        f"{prefix}.embed_tokens.weight": w_embed.clone(),
        f"{prefix}.norm.weight": w_norm.clone(),
        f"{prefix}.layers.16.mlp.shared_expert.gate_proj.weight": toxsb_gate,
        f"{prefix}.layers.16.mlp.shared_expert.up_proj.weight": w_up.clone(),
        f"{prefix}.layers.16.mlp.shared_expert.down_proj.weight": w_down.clone(),
        f"{prefix}.layers.16.mlp.warmup_bias": torch.zeros(1, dtype=torch.float32),
        f"{prefix}.layers.16.mlp.expert_utility": torch.zeros(1, dtype=torch.float32),
        f"{prefix}.layers.16.mlp.routers.0.fc1.weight": torch.randn(16, 64, dtype=torch.float32),
    }
    if multimodal:
        toxsb_tensors["model.visual.blocks.0.attn.proj.weight"] = w_vis.clone()

    if expert_mode == "full_rank":
        e_gate = torch.randn(128, 64, dtype=torch.bfloat16)
        e_up = torch.randn(128, 64, dtype=torch.bfloat16)
        e_down = torch.randn(64, 128, dtype=torch.bfloat16)
    elif expert_mode == "low_rank_standalone":
        # Pure rank-4 LoRA-like factorized matrix
        a = torch.randn(128, 4, dtype=torch.float32)
        b = torch.randn(4, 64, dtype=torch.float32)
        e_gate = (a @ b).to(torch.bfloat16)
        e_up = (a @ b).to(torch.bfloat16)
        e_down = (b.T @ a.T).to(torch.bfloat16)
    elif expert_mode == "low_rank_merged_lora":
        # Adversarial fake: cloned full-rank W_shared + rank-4 LoRA perturbation!
        a = torch.randn(128, 4, dtype=torch.float32) * 0.25
        b = torch.randn(4, 64, dtype=torch.float32) * 0.25
        e_gate = (w_gate.float() + a @ b).to(torch.bfloat16)
        e_up = (w_up.float() + a @ b).to(torch.bfloat16)
        e_down = (w_down.float() + b.T @ a.T).to(torch.bfloat16)
    else:
        raise ValueError(expert_mode)

    toxsb_tensors[f"{prefix}.layers.16.mlp.routed_experts.0.gate_proj.weight"] = e_gate
    toxsb_tensors[f"{prefix}.layers.16.mlp.routed_experts.0.up_proj.weight"] = e_up
    toxsb_tensors[f"{prefix}.layers.16.mlp.routed_experts.0.down_proj.weight"] = e_down

    save_file(toxsb_tensors, str(toxsb_dir / "model.safetensors"))
    (toxsb_dir / "config.json").write_text(
        json.dumps({"toxsb_generation": "Gen 4 v1.0" if multimodal else "Gen 2 v1.0"}),
        encoding="utf-8",
        newline="\n",
    )
    return base_dir, toxsb_dir


def test_verify_integrity_exact_sha256_and_full_rank_multimodal_and_text_only(tmp_path: Path) -> None:
    vmod = _load_verify_module()

    # 1. Multimodal Gen 3/4 exact match + full-rank pass
    base_dir, toxsb_dir = _build_synthetic_base_and_toxsb(tmp_path / "mm", multimodal=True, expert_mode="full_rank")
    rep = vmod.run_verification(model=str(toxsb_dir), base=str(base_dir), skip_base=False, svd_samples=3)
    assert rep["passed"] is True
    assert rep["trunk"]["passed"] is True
    assert rep["trunk"]["text_matched"] == rep["trunk"]["text_total"] == 5
    assert rep["trunk"]["vision_matched"] == rep["trunk"]["vision_total"] == 1
    assert rep["trunk"]["skipped_base_mtp_keys"] == 1
    assert rep["experts"]["passed"] is True
    assert len(rep["experts"]["svd_samples"]) == 3
    for s in rep["experts"]["svd_samples"]:
        assert s["is_full_rank"] is True
        assert s["delta_vs_shared"]["is_full_rank"] is True

    # 2. Text-only Gen 1/2 (`model.*`) matched against multimodal base (`model.language_model.*`)
    base_txt, toxsb_txt = _build_synthetic_base_and_toxsb(tmp_path / "txt", multimodal=False, expert_mode="full_rank")
    rep_txt = vmod.run_verification(model=str(toxsb_txt), base=str(base_txt), skip_base=False, svd_samples=3)
    assert rep_txt["passed"] is True
    assert rep_txt["trunk"]["text_matched"] == rep_txt["trunk"]["text_total"] == 5
    assert rep_txt["trunk"]["vision_total"] == 0


def test_verify_integrity_catches_single_bit_tamper_and_fake_lora(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    vmod = _load_verify_module()

    # 1. Flipping 1 single bit in a base trunk tensor MUST fail SHA-256 verification and return exit code 1!
    base_t, toxsb_t = _build_synthetic_base_and_toxsb(
        tmp_path / "tamper", multimodal=True, expert_mode="full_rank", tamper_base_byte=True
    )
    rc = vmod.main(["--model", str(toxsb_t), "--base", str(base_t), "--svd-samples", "2", "--json"])
    assert rc == 1
    rep_t = json.loads(capsys.readouterr().out)
    assert rep_t["passed"] is False
    assert rep_t["trunk"]["passed"] is False
    assert len(rep_t["trunk"]["mismatches"]) == 1
    assert "shared_expert.gate_proj.weight" in rep_t["trunk"]["mismatches"][0]["model_key"]

    # 2. Standalone low-rank LoRA matrix (r=4) MUST fail full-rank SVD check!
    _, toxsb_lora = _build_synthetic_base_and_toxsb(
        tmp_path / "lora_raw", multimodal=True, expert_mode="low_rank_standalone"
    )
    rep_lora = vmod.run_verification(model=str(toxsb_lora), skip_base=True, svd_samples=3)
    assert rep_lora["passed"] is False
    assert rep_lora["experts"]["passed"] is False
    assert all(s["numerical_rank"] <= 4 for s in rep_lora["experts"]["svd_samples"])

    # 3. Disguised merged-LoRA (`W = W_shared + A @ B`, r=4) MUST ALSO be caught via `delta_vs_shared`!
    _, toxsb_merged = _build_synthetic_base_and_toxsb(
        tmp_path / "lora_merged", multimodal=True, expert_mode="low_rank_merged_lora"
    )
    rep_merged = vmod.run_verification(model=str(toxsb_merged), skip_base=True, svd_samples=3)
    assert rep_merged["passed"] is False
    assert rep_merged["experts"]["passed"] is False
    for s in rep_merged["experts"]["svd_samples"]:
        assert s["delta_vs_shared"]["is_full_rank"] is False
        assert s["delta_vs_shared"]["rank_99"] <= 6
        assert s["delta_vs_shared"]["effective_rank"] <= 10.0


def test_group_int8_linear_and_tied_embedding() -> None:
    """Verify GroupInt8Linear + TiedGroupInt8Embedding parity, edge shapes, zero-row safety & no state_dict dup."""
    import torch.nn as nn
    import torch.nn.functional as F

    from toxsb.fast_kernels import GroupInt8Linear, TiedGroupInt8Embedding

    torch.manual_seed(7)
    vocab, hidden = 137, 256  # non-multiple-of-32 vocab tests mask boundaries cleanly
    lin = nn.Linear(hidden, vocab, bias=False)
    with torch.no_grad():
        lin.weight.mul_(0.05)
        lin.weight[0].zero_()  # all-zero row must never produce NaN!
        lin.weight[-1].fill_(1e-7)  # tiny row must never underflow!

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        q_lm = GroupInt8Linear.from_linear(lin, group_size=128, device=dev)
        emb = TiedGroupInt8Embedding(q_lm, dtype=torch.bfloat16)

        # No circular nn.Module ref & zero duplicate state_dict tensors
        holder = nn.Module()
        holder.lm_head = q_lm
        holder.embed_tokens = emb
        sd_keys = set(holder.state_dict().keys())
        assert "lm_head.w_int8" in sd_keys and "lm_head.scales" in sd_keys
        assert not any(k.startswith("embed_tokens.") for k in sd_keys)

        # M=0, M=1, M=8 linear parity (cos > 0.9999 vs BF16, zero NaN)
        w_ref = lin.weight.detach().to(device=dev, dtype=torch.bfloat16)
        x0 = torch.empty((0, hidden), device=dev, dtype=torch.bfloat16)
        assert q_lm(x0).shape == (0, vocab)

        for m in (1, 3, 8):
            x = torch.randn((m, hidden), device=dev, dtype=torch.bfloat16)
            y_q = q_lm(x)
            y_ref = F.linear(x, w_ref)
            assert y_q.shape == (m, vocab) and y_q.dtype == torch.bfloat16
            assert torch.isfinite(y_q).all()
            assert torch.allclose(y_q[:, 0], torch.zeros_like(y_q[:, 0]), atol=1e-6)
            cos = F.cosine_similarity(y_q.float(), y_ref.float(), dim=-1).min().item()
            assert cos > 0.9998, f"dev={dev} m={m} cos={cos}"

        # 0-D scalar (Vision placeholder), M=0, and 2-D embedding lookup
        s0 = emb(torch.tensor(5, device=dev, dtype=torch.long))
        assert s0.shape == (hidden,) and s0.dtype == torch.bfloat16
        assert torch.allclose(s0.float(), w_ref[5].float(), atol=2e-3)

        e_empty = emb(torch.empty((1, 0), device=dev, dtype=torch.long))
        assert e_empty.shape == (1, 0, hidden)

        ids = torch.tensor([[0, 5, vocab - 1, vocab + 10]], device=dev, dtype=torch.long)
        e_out = emb(ids)
        assert e_out.shape == (1, 4, hidden) and torch.isfinite(e_out).all()
        assert torch.allclose(e_out[0, 0].float(), torch.zeros(hidden, device=dev), atol=1e-6)
        assert torch.allclose(e_out[0, 1].float(), w_ref[5].float(), atol=2e-3)
        assert torch.allclose(e_out[0, 2].float(), e_out[0, 3].float(), atol=0.0)

        # Verify GroupInt8Linear.from_concat_linears (fused gate_up/qkvz + optional bias + BK=512 & fp16)
        l1 = nn.Linear(1024, 64, bias=True)
        l2 = nn.Linear(1024, 73, bias=False)
        q_cat = GroupInt8Linear.from_concat_linears([l1, l2], group_size=128, device=dev)
        w_cat = torch.cat([l1.weight.detach(), l2.weight.detach()], dim=0).to(device=dev)
        b_cat = torch.cat([l1.bias.detach(), torch.zeros(73)], dim=0).to(device=dev)
        for dt in (torch.bfloat16, torch.float16):
            for m in (1, 8):
                xc = torch.randn((m, 1024), device=dev, dtype=dt)
                yc = q_cat(xc)
                yr = F.linear(xc, w_cat.to(dt), b_cat.to(dt))
                assert yc.dtype == dt and torch.isfinite(yc).all()
                assert F.cosine_similarity(yc.float(), yr.float(), dim=-1).min().item() > 0.9997

        # Verify Vision `linear_fc2`-like shape (`in_f=4304 = 16*269`, not divisible by 32) falls back to `gs=16` cleanly
        l_vis = nn.Linear(4304, 128, bias=True)
        q_vis = GroupInt8Linear.from_linear(l_vis, group_size=128, device=dev)
        assert q_vis.group_size == 16
        for m in (1, 6):
            xv = torch.randn((m, 4304), device=dev, dtype=torch.bfloat16)
            yv = q_vis(xv)
            yv_ref = F.linear(xv, l_vis.weight.to(dev, torch.bfloat16), l_vis.bias.to(dev, torch.bfloat16))
            assert torch.isfinite(yv).all()
            assert F.cosine_similarity(yv.float(), yv_ref.float(), dim=-1).min().item() > 0.9998


def test_auto_quant_ladder_and_int4_mixed_and_w8a16(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify VRAM-aware `--quant auto` ladder and `int4_mixed` / `int8` W8A16 routing invariants."""
    from types import SimpleNamespace
    import torch.nn as nn
    from toxsb import quantize as qm
    from toxsb.fast_kernels import GroupInt8Linear, TiedGroupInt8Embedding, TinyGemmInt4Linear

    # 1. Verify `--quant auto` VRAM tier selection across all consumer GPUs
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(qm, "supports_tinygemm_int4", lambda _dev="cuda": True)

    def _mock_vram(gb: float) -> None:
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _idx=0: SimpleNamespace(total_memory=int(gb * 1e9)),
        )

    for vram_gb, expected in [
        (6.0, "int4"),
        (8.5, "int4_g32"),
        (10.7, "int4_mixed"),
        (12.8, "int4_mixed"),
        (16.0, "int8"),
        (24.0, "bf16"),
    ]:
        _mock_vram(vram_gb)
        assert choose_quant_mode("auto", device="cuda") == expected, f"vram={vram_gb}"

    # 2. Verify `int4_mixed` vs `int8` W8A16 layer placement + router FP32 + lm_head policy on CUDA (if available)
    if not torch.cuda.is_available():
        return
    monkeypatch.undo()

    class _MiniMLP(nn.Module):
        def __init__(self, hid: int, inter: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(hid, inter, bias=False, dtype=torch.bfloat16)
            self.up_proj = nn.Linear(hid, inter, bias=False, dtype=torch.bfloat16)
            self.down_proj = nn.Linear(inter, hid, bias=False, dtype=torch.bfloat16)
            self.act_fn = nn.SiLU()

    class _MiniMoE(nn.Module):
        def __init__(self, hid: int, inter: int) -> None:
            super().__init__()
            self.shared_expert = _MiniMLP(hid, inter)
            self.routed_experts = nn.ModuleList([_MiniMLP(hid, inter)])
            self.routers = nn.ModuleList([nn.Linear(hid, 1, bias=True, dtype=torch.float32)])

    class _MiniModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(tie_word_embeddings=True)
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(64, 256, dtype=torch.bfloat16)
            layer = nn.Module()
            layer.mlp = _MiniMoE(256, 256)
            self.model.layers = nn.ModuleList([layer])
            self.model.visual = nn.Module()
            self.model.visual.fc1 = nn.Linear(256, 4304, bias=True, dtype=torch.bfloat16)
            self.model.visual.fc2 = nn.Linear(4304, 256, bias=True, dtype=torch.bfloat16)
            self.lm_head = nn.Linear(256, 64, bias=False, dtype=torch.bfloat16)
            self.lm_head.weight = self.model.embed_tokens.weight

    # Test int4_mixed with auto INT8 Vision (10 GB tier): trunk=INT8, routed=INT4, visual=INT8, lm_head=INT8 tied, router=FP32
    m_mix = _MiniModel()
    info_mix = qm._replace_with_native_quant_stream_to_cuda(
        m_mix,
        mode_name="int4_mixed",
        trunk_qtype="int8",
        routed_qtype="int4_g64",
        backend_name="toxsb_trunk_int8_routed_int4",
        device="cuda",
        vision_qtype="int8",
        quant_lm_head=True,
    )
    assert info_mix["mode"] == "int4_mixed"
    assert info_mix["lm_head_dtype"] == "int8"
    assert info_mix["vision_dtype"] == "int8"
    assert isinstance(m_mix.model.layers[0].mlp.shared_expert.gate_up_proj, GroupInt8Linear)
    assert isinstance(m_mix.model.layers[0].mlp.shared_expert.down_proj, GroupInt8Linear)
    assert isinstance(m_mix.model.layers[0].mlp.routed_experts[0].gate_up_proj, TinyGemmInt4Linear)
    assert isinstance(m_mix.model.layers[0].mlp.routed_experts[0].down_proj, TinyGemmInt4Linear)
    assert isinstance(m_mix.model.visual.fc1, GroupInt8Linear) and m_mix.model.visual.fc1.group_size == 128
    assert isinstance(m_mix.model.visual.fc2, GroupInt8Linear) and m_mix.model.visual.fc2.group_size == 16
    assert isinstance(m_mix.lm_head, GroupInt8Linear)
    assert isinstance(m_mix.model.embed_tokens, TiedGroupInt8Embedding)
    assert m_mix.model.layers[0].mlp.routers[0].weight.dtype == torch.float32

    # Test int8 (W8A16 16 GB mode): ALL body=GroupInt8Linear, Vision & lm_head & embed_tokens stay pure BF16!
    m_i8 = _MiniModel()
    info_i8 = qm._replace_with_native_quant_stream_to_cuda(
        m_i8,
        mode_name="int8",
        trunk_qtype="int8",
        routed_qtype="int8",
        backend_name="toxsb_triton_w8a16_int8",
        device="cuda",
        quant_lm_head=False,
    )
    assert info_i8["mode"] == "int8"
    assert info_i8["lm_head_dtype"] == "bf16"
    assert info_i8["vision_dtype"] == "bf16"
    assert isinstance(m_i8.model.visual.fc1, nn.Linear) and m_i8.model.visual.fc1.weight.dtype == torch.bfloat16
    assert isinstance(m_i8.model.layers[0].mlp.shared_expert.gate_up_proj, GroupInt8Linear)
    assert isinstance(m_i8.model.layers[0].mlp.routed_experts[0].down_proj, GroupInt8Linear)
    assert isinstance(m_i8.lm_head, nn.Linear) and m_i8.lm_head.weight.dtype == torch.bfloat16
    assert m_i8.lm_head.weight.data_ptr() == m_i8.model.embed_tokens.weight.data_ptr()
    assert m_i8.model.layers[0].mlp.routers[0].weight.dtype == torch.float32


