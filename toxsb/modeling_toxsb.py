"""Standalone HuggingFace modeling for ToxSB (SnowBall MoE, Gen 1..Gen 4).

Self-contained for:
- `AutoModelForImageTextToText.from_pretrained(..., trust_remote_code=True)` (`Gen 3`, `Gen 4` with Vision)
- `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` (`Gen 1`, `Gen 2` text-only)

Key architectural invariants:
- Additive sigmoid `SnowballMoELayer` (`shared_expert + sum_i g_i * E_i(x)`) in upper layers (`16..31`).
- FP32 `BottleneckStateRouter` with dead-zone `write_gate_tau = 0.02`, Hillis-Steele causal scan,
  and decoupled `amp_linear` amplitude head.
- L1 Zero-Sync Fast Inference Path (`enable_fast_inference()`):
  - Packed FP32 router projections (1 `layer_norm` + 1 `fc1` + 1 batched `fc2` + 1 `amp_linear` per layer).
  - Overlap-Async pinned host bitmask overlapped with `shared_expert(x)` (eliminates 128 CUDA-CPU syncs/token!).
  - GPU-only telemetry accumulators (read `.cpu()` once at end of generation).
  - CUDA-Graph capturable primitives (`forward_packed_router_step`, `forward_expert_step`) for Piecewise CUDA Graphs.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5TextRotaryEmbedding,
    Qwen3_5VisionRotaryEmbedding,
)

from .configuration_toxsb import DEFAULT_TOXSB_EXPERT_NAMES, ToxSBConfig, ToxSBTextConfig


class SwiGLUExpert(nn.Module):
    """SwiGLU FFN expert matching Qwen3_5MLP dimensions."""

    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str = "silu") -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = nn.SiLU() if hidden_act == "silu" else nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class BottleneckRouter(nn.Module):
    """2-layer FP32 bottleneck MLP router (`Linear(H, r) -> SiLU -> Linear(r, 1)`)."""

    def __init__(
        self,
        hidden_size: int,
        bottleneck_dim: int,
        *,
        router_init_bias: float = -2.5,
        hidden_dropout: float = 0.0,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.bottleneck_dim = int(bottleneck_dim)
        self.hidden_dropout = float(hidden_dropout)
        self.fc1 = nn.Linear(self.hidden_size, self.bottleneck_dim, bias=True, device=device, dtype=torch.float32)
        self.fc2 = nn.Linear(self.bottleneck_dim, 1, bias=True, device=device, dtype=torch.float32)
        if not self.fc1.weight.is_meta:
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
                self.fc1.bias.zero_()
                nn.init.normal_(self.fc2.weight, mean=0.0, std=0.5 / math.sqrt(max(1, self.bottleneck_dim)))
                self.fc2.bias.fill_(float(router_init_bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.to(torch.float32)
        x_norm = F.layer_norm(x_f, (self.hidden_size,))
        h = F.silu(F.linear(x_norm, self.fc1.weight.float(), self.fc1.bias.float() if self.fc1.bias is not None else None))
        if self.training and self.hidden_dropout > 0.0:
            h = F.dropout(h, p=self.hidden_dropout, training=True)
        return F.linear(h, self.fc2.weight.float(), self.fc2.bias.float() if self.fc2.bias is not None else None)


class BottleneckStateRouter(nn.Module):
    """Content-gated causal 1D state router with decoupled amplitude head (`format_version = 3`)."""

    def __init__(
        self,
        hidden_size: int,
        bottleneck_dim: int,
        *,
        state_init: float = -4.5,
        gate_init_bias: float = -6.8,
        write_gate_tau: float = 0.02,
        amp_tau: float = 0.02,
        amp_init_bias: float = -2.5,
        amp_frozen: bool = False,
        hidden_dropout: float = 0.0,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.bottleneck_dim = int(bottleneck_dim)
        self.state_init = float(state_init)
        self.gate_init_bias = float(gate_init_bias)
        self.write_gate_tau = float(write_gate_tau)
        self.amp_tau = float(amp_tau)
        self.amp_frozen = bool(amp_frozen)
        self.hidden_dropout = float(hidden_dropout)

        self.fc1 = nn.Linear(self.hidden_size, self.bottleneck_dim, bias=True, device=device, dtype=torch.float32)
        self.fc2 = nn.Linear(self.bottleneck_dim, 2, bias=True, device=device, dtype=torch.float32)
        self.amp_linear = nn.Linear(self.hidden_size, 1, bias=True, device=device, dtype=torch.float32)
        if not self.fc1.weight.is_meta:
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
                self.fc1.bias.zero_()
                nn.init.normal_(self.fc2.weight, mean=0.0, std=0.10 / math.sqrt(max(1, self.bottleneck_dim)))
                self.fc2.bias[0] = 0.0
                self.fc2.bias[1] = float(self.gate_init_bias)
                nn.init.normal_(self.amp_linear.weight, mean=0.0, std=0.01)
                self.amp_linear.bias.fill_(float(amp_init_bias))
        if self.amp_frozen:
            for p in self.amp_linear.parameters():
                p.requires_grad_(False)

    def forward_state_inputs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(evidence_logit v_t, write_gate a_t)` in FP32 regardless of outer cast dtype."""
        state_frozen = (not self.fc1.weight.requires_grad) and (not self.fc2.weight.requires_grad)
        x_f = x.to(torch.float32)
        x_norm = F.layer_norm(x_f, (self.hidden_size,))
        h = F.silu(F.linear(x_norm, self.fc1.weight.float(), self.fc1.bias.float() if self.fc1.bias is not None else None))
        if self.training and (not state_frozen) and self.hidden_dropout > 0.0:
            h = F.dropout(h, p=self.hidden_dropout, training=True)
        out = F.linear(h, self.fc2.weight.float(), self.fc2.bias.float() if self.fc2.bias is not None else None)
        v = out[..., 0]
        a_raw = torch.sigmoid(out[..., 1])
        if ((not self.training) or state_frozen) and self.write_gate_tau > 0.0:
            a = torch.where(a_raw >= self.write_gate_tau, a_raw, torch.zeros_like(a_raw))
        else:
            a = a_raw
        return v, a

    def forward_amp_logit(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.to(torch.float32)
        return F.linear(
            x_f,
            self.amp_linear.weight.float(),
            self.amp_linear.bias.float() if self.amp_linear.bias is not None else None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_amp_logit(x)


def causal_gated_state_scan(
    v: torch.Tensor,
    a: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    prev_state: torch.Tensor | None = None,
    state_init: float = -4.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 Hillis-Steele parallel associative scan for causal 1D state recurrence."""
    bsz, seqlen = int(v.shape[0]), int(v.shape[1])
    v_f = v.to(torch.float32)
    a_f = a.to(torch.float32)
    dev = v_f.device

    if prev_state is None:
        cur_s = torch.full((bsz,), float(state_init), dtype=torch.float32, device=dev)
    else:
        cur_s = prev_state.to(device=dev, dtype=torch.float32)

    if seqlen == 0:
        return v_f.new_empty((bsz, 0)), cur_s

    if valid_mask is not None and tuple(valid_mask.shape) == (bsz, seqlen):
        mask_b = valid_mask.to(device=dev, dtype=torch.bool)
        a_eff = torch.where(mask_b, a_f, torch.zeros_like(a_f))
    else:
        a_eff = a_f

    if seqlen == 1:
        a0 = a_eff[:, 0]
        next_s = (1.0 - a0) * cur_s + a0 * v_f[:, 0]
        return next_s.unsqueeze(1), next_s

    d = 1.0 - a_eff
    u = a_eff * v_f
    offset = 1
    while offset < seqlen:
        d_hi = d[:, offset:] * d[:, :-offset]
        u_hi = d[:, offset:] * u[:, :-offset] + u[:, offset:]
        d = torch.cat([d[:, :offset], d_hi], dim=1)
        u = torch.cat([u[:, :offset], u_hi], dim=1)
        offset <<= 1

    s_all = d * cur_s.unsqueeze(1) + u
    return s_all, s_all[:, -1]


class SnowballMoELayer(nn.Module):
    """Drop-in replacement for Qwen3_5MLP: frozen Shared Expert + independent additive sigmoid Routed Experts."""

    def __init__(
        self,
        shared_expert: nn.Module,
        hidden_size: int,
        intermediate_size: int,
        *,
        num_routed_experts: int = 1,
        top_k: int = 1,
        router_init_bias: float = -2.5,
        routing_mode: Literal["sigmoid", "softmax"] = "sigmoid",
        gate_thresholds: Sequence[float] | None = None,
        router_bottleneck_dims: Sequence[int] | None = None,
        router_types: Sequence[str] | None = None,
        router_state_inits: Sequence[float] | None = None,
        router_write_gate_taus: Sequence[float] | None = None,
        router_amp_taus: Sequence[float] | None = None,
        router_has_frozen_amp: Sequence[bool] | None = None,
        router_ema_betas: Sequence[float] | None = None,
        router_ema_mode: Literal["ema_gate", "ema_mask"] = "ema_mask",
    ) -> None:
        super().__init__()
        self.shared_expert = shared_expert
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.top_k = min(int(top_k), max(1, int(num_routed_experts)))
        self.routing_mode: Literal["sigmoid", "softmax"] = routing_mode

        first_p = next(shared_expert.parameters())
        dev, dt = first_p.device, first_p.dtype

        self.router_bottleneck_dims = (
            [int(d) for d in router_bottleneck_dims]
            if router_bottleneck_dims is not None and len(router_bottleneck_dims) == num_routed_experts
            else [0] * num_routed_experts
        )
        resolved_types = (
            [str(rt) for rt in router_types]
            if router_types is not None and len(router_types) == num_routed_experts
            else ["bottleneck" if d > 0 else "linear" for d in self.router_bottleneck_dims]
        )
        state_inits = (
            [float(x) for x in router_state_inits]
            if router_state_inits is not None and len(router_state_inits) == num_routed_experts
            else [-4.5] * num_routed_experts
        )
        write_gate_taus = (
            [float(x) for x in router_write_gate_taus]
            if router_write_gate_taus is not None and len(router_write_gate_taus) == num_routed_experts
            else [0.02] * num_routed_experts
        )
        amp_taus = (
            [float(x) for x in router_amp_taus]
            if router_amp_taus is not None and len(router_amp_taus) == num_routed_experts
            else [0.02] * num_routed_experts
        )
        frozen_amps = (
            [bool(x) for x in router_has_frozen_amp]
            if router_has_frozen_amp is not None and len(router_has_frozen_amp) == num_routed_experts
            else [False] * num_routed_experts
        )

        self.routed_experts = nn.ModuleList(
            [SwiGLUExpert(self.hidden_size, self.intermediate_size).to(device=dev, dtype=dt) for _ in range(num_routed_experts)]
        )
        routers_list: list[nn.Module] = []
        for i in range(num_routed_experts):
            rt = resolved_types[i]
            bdim = self.router_bottleneck_dims[i]
            if rt == "state":
                routers_list.append(
                    BottleneckStateRouter(
                        self.hidden_size,
                        bdim,
                        state_init=state_inits[i],
                        write_gate_tau=write_gate_taus[i],
                        amp_tau=amp_taus[i],
                        amp_init_bias=router_init_bias,
                        amp_frozen=frozen_amps[i],
                        device=dev,
                    )
                )
            elif rt == "bottleneck" or bdim > 0:
                routers_list.append(BottleneckRouter(self.hidden_size, bdim, router_init_bias=router_init_bias, device=dev))
            else:
                routers_list.append(nn.Linear(self.hidden_size, 1, bias=True, device=dev, dtype=torch.float32))
        self.routers = nn.ModuleList(routers_list)

        self.register_buffer("warmup_bias", torch.zeros(num_routed_experts, device=dev, dtype=torch.float32), persistent=True)
        self.register_buffer("expert_utility", torch.zeros(num_routed_experts, device=dev, dtype=torch.float32), persistent=True)
        self.gate_thresholds: list[float] = (
            [float(t) for t in gate_thresholds]
            if gate_thresholds is not None and len(gate_thresholds) == num_routed_experts
            else [0.5] * num_routed_experts
        )
        self.router_ema_betas: list[float] = (
            [float(b) for b in router_ema_betas]
            if router_ema_betas is not None and len(router_ema_betas) == num_routed_experts
            else [0.0] * num_routed_experts
        )
        self.router_ema_mode: Literal["ema_gate", "ema_mask"] = router_ema_mode
        self.disabled_expert_indices: set[int] = set()
        self.shared_only: bool = False

        # Stateful generation buffers + telemetry
        self._ema_session_active: bool = False
        self._ema_step_valid_mask: torch.Tensor | None = None
        self._ema_step_reset: bool = False
        self._ema_state: dict[int, torch.Tensor] = {}
        self.last_expert_active_frac: list[float] = [0.0] * num_routed_experts
        self.last_expert_decision_mean: list[float] = [0.0] * num_routed_experts

        # L1 Packed Zero-Sync Fast Inference state (built lazily by `prepare_fast_inference()`)
        self._fast_packed_ready: bool = False
        self._packed_fc1_w: torch.Tensor | None = None  # [N * max_r, H] FP32 (zero-padded per expert to max_r)
        self._packed_fc1_b: torch.Tensor | None = None  # [N * max_r] FP32
        self._packed_fc2_w: torch.Tensor | None = None  # [N, max_r, 2] FP32 (zero-padded -> exact dot!)
        self._packed_fc2_b: torch.Tensor | None = None  # [N, 2] FP32
        self._packed_amp_w: torch.Tensor | None = None  # [N, H] FP32
        self._packed_amp_b: torch.Tensor | None = None  # [N] FP32 (includes warmup_bias)
        self._packed_state_init: torch.Tensor | None = None  # [N] FP32
        self._packed_write_tau: torch.Tensor | None = None  # [N] FP32
        self._packed_amp_tau: torch.Tensor | None = None  # [N] FP32
        self._packed_gate_tau: torch.Tensor | None = None  # [N] FP32
        self._packed_enabled_mask: torch.Tensor | None = None  # [N] bool
        self._packed_bit_weights: torch.Tensor | None = None  # [N] int32 (powers of 2: 1, 2, 4, 8...)
        self._packed_max_r: int = 0
        self._fast_state: torch.Tensor | None = None  # [1, N] FP32
        self._app_vals_gpu: torch.Tensor | None = None  # [N] compute dtype
        self._bitmask_gpu: torch.Tensor | None = None  # [1] int32
        self._pinned_mask: torch.Tensor | None = None  # [1] int32 pinned CPU
        self._router_event: Any = None
        self._gpu_active_sum: torch.Tensor | None = None  # [N] FP32
        self._gpu_dec_sum: torch.Tensor | None = None  # [N] FP32
        self._gpu_steps: torch.Tensor | None = None  # [1] FP32

    def reset_ema_state(self) -> None:
        self._ema_state.clear()
        self._ema_step_valid_mask = None
        self._ema_step_reset = False
        if self._fast_packed_ready and self._fast_state is not None and self._packed_state_init is not None:
            self._fast_state.copy_(self._packed_state_init.unsqueeze(0))
            self._reset_gpu_telemetry()

    def _reset_gpu_telemetry(self) -> None:
        if self._gpu_active_sum is not None:
            self._gpu_active_sum.zero_()
        if self._gpu_dec_sum is not None:
            self._gpu_dec_sum.zero_()
        if self._gpu_steps is not None:
            self._gpu_steps.zero_()

    def prepare_fast_inference(self) -> bool:
        """Pack all `N` FP32 `BottleneckStateRouter`s into single fused tensors + static GPU buffers (0-sync decode)."""
        n_exp = len(self.routers)
        if n_exp == 0 or not all(isinstance(r, BottleneckStateRouter) for r in self.routers):
            self._fast_packed_ready = False
            return False

        dev = self.routers[0].fc1.weight.device
        # Infer compute dtype from shared_expert or first routed expert
        compute_dt = torch.bfloat16
        for p in self.shared_expert.parameters():
            if p.is_floating_point():
                compute_dt = p.dtype
                break
        if compute_dt not in (torch.bfloat16, torch.float16, torch.float32):
            compute_dt = torch.bfloat16

        max_r = max(int(r.bottleneck_dim) for r in self.routers)  # type: ignore[union-attr]
        fc1_w = torch.zeros((n_exp, max_r, self.hidden_size), device=dev, dtype=torch.float32)
        fc1_b = torch.zeros((n_exp, max_r), device=dev, dtype=torch.float32)
        fc2_w = torch.zeros((n_exp, max_r, 2), device=dev, dtype=torch.float32)
        fc2_b = torch.zeros((n_exp, 2), device=dev, dtype=torch.float32)
        amp_w = torch.zeros((n_exp, self.hidden_size), device=dev, dtype=torch.float32)
        amp_b = torch.zeros((n_exp,), device=dev, dtype=torch.float32)

        state_inits: list[float] = []
        write_taus: list[float] = []
        amp_taus: list[float] = []
        gate_taus: list[float] = []
        enabled: list[bool] = []

        with torch.no_grad():
            for i, r in enumerate(self.routers):
                assert isinstance(r, BottleneckStateRouter)
                d_i = int(r.bottleneck_dim)
                fc1_w[i, :d_i, :].copy_(r.fc1.weight.float())
                if r.fc1.bias is not None:
                    fc1_b[i, :d_i].copy_(r.fc1.bias.float())
                # r.fc2.weight has shape [2, d_i] -> transpose to [d_i, 2]
                fc2_w[i, :d_i, :].copy_(r.fc2.weight.float().transpose(0, 1))
                if r.fc2.bias is not None:
                    fc2_b[i, :].copy_(r.fc2.bias.float())
                amp_w[i, :].copy_(r.amp_linear.weight.float().squeeze(0))
                ab = float(r.amp_linear.bias.float().item()) if r.amp_linear.bias is not None else 0.0
                wb = float(self.warmup_bias[i].float().item())
                amp_b[i] = ab + wb
                state_inits.append(float(r.state_init))
                write_taus.append(float(r.write_gate_tau))
                amp_taus.append(float(r.amp_tau))
                gate_taus.append(float(self.gate_thresholds[i]) if i < len(self.gate_thresholds) else 0.5)
                enabled.append(i not in self.disabled_expert_indices)

        self._packed_max_r = max_r
        self._packed_fc1_w = fc1_w.reshape(n_exp * max_r, self.hidden_size).contiguous()
        self._packed_fc1_b = fc1_b.reshape(n_exp * max_r).contiguous()
        self._packed_fc2_w = fc2_w.contiguous()
        self._packed_fc2_b = fc2_b.contiguous()
        self._packed_amp_w = amp_w.contiguous()
        self._packed_amp_b = amp_b.contiguous()
        self._packed_state_init = torch.tensor(state_inits, device=dev, dtype=torch.float32)
        self._packed_write_tau = torch.tensor(write_taus, device=dev, dtype=torch.float32)
        self._packed_amp_tau = torch.tensor(amp_taus, device=dev, dtype=torch.float32)
        self._packed_gate_tau = torch.tensor(gate_taus, device=dev, dtype=torch.float32)
        self._packed_enabled_mask = torch.tensor(enabled, device=dev, dtype=torch.bool)
        self._packed_bit_weights = torch.tensor([1 << i for i in range(n_exp)], device=dev, dtype=torch.int32)

        self._fast_state = self._packed_state_init.unsqueeze(0).clone()  # [1, N]
        self._app_vals_gpu = torch.zeros((n_exp,), device=dev, dtype=compute_dt)
        self._bitmask_gpu = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._gpu_active_sum = torch.zeros((n_exp,), device=dev, dtype=torch.float32)
        self._gpu_dec_sum = torch.zeros((n_exp,), device=dev, dtype=torch.float32)
        self._gpu_steps = torch.zeros((1,), device=dev, dtype=torch.float32)
        if dev.type == "cuda":
            self._pinned_mask = torch.zeros((1,), dtype=torch.int32, pin_memory=True)
            self._router_event = torch.cuda.Event(enable_timing=False)
        else:
            self._pinned_mask = torch.zeros((1,), dtype=torch.int32)
            self._router_event = None
        self._fast_packed_ready = True
        return True

    def sync_fast_state_from_ema(self, *, reset_telemetry: bool = True) -> None:
        """Copy per-expert prefill states from `self._ema_state` into contiguous static `self._fast_state [1, N]`."""
        if not self._fast_packed_ready or self._fast_state is None or self._packed_state_init is None:
            return
        n_exp = len(self.routers)
        for i in range(n_exp):
            st = self._ema_state.get(i)
            if st is not None and st.numel() >= 1:
                self._fast_state[0, i].copy_(st.reshape(-1)[0].to(torch.float32))
            else:
                self._fast_state[0, i].copy_(self._packed_state_init[i])
        if reset_telemetry:
            self._reset_gpu_telemetry()

    def forward_packed_router_step(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """CUDA-Graph-safe, zero-sync single-token (`[1, H]`) packed FP32 router step across all `N` experts.

        Updates in-place:
        - `self._fast_state [1, N]`
        - `self._app_vals_gpu [N]` (cast to `x_flat.dtype`)
        - `self._bitmask_gpu [1]` (int32 bitmask: bit `i` == 1 iff expert `i` is active)
        - GPU telemetry accumulators (`_gpu_active_sum`, `_gpu_dec_sum`, `_gpu_steps`)
        Returns `(self._app_vals_gpu, self._bitmask_gpu)`.
        """
        assert self._fast_packed_ready
        assert self._packed_fc1_w is not None and self._packed_fc1_b is not None
        assert self._packed_fc2_w is not None and self._packed_fc2_b is not None
        assert self._packed_amp_w is not None and self._packed_amp_b is not None
        assert self._packed_write_tau is not None and self._packed_amp_tau is not None
        assert self._packed_gate_tau is not None and self._packed_enabled_mask is not None
        assert self._packed_bit_weights is not None and self._fast_state is not None
        assert self._app_vals_gpu is not None and self._bitmask_gpu is not None
        assert self._gpu_active_sum is not None and self._gpu_dec_sum is not None and self._gpu_steps is not None

        n_exp = len(self.routers)
        x_f = x_flat.to(torch.float32)  # [1, H]
        x_norm = F.layer_norm(x_f, (self.hidden_size,))  # ONCE per layer!

        # Single FP32 matmul for all N experts' fc1 -> [N, max_r]
        h = F.silu(F.linear(x_norm, self._packed_fc1_w, self._packed_fc1_b)).view(n_exp, 1, self._packed_max_r)
        # Single batched bmm for all N experts' fc2 -> [N, 2]
        out = torch.bmm(h, self._packed_fc2_w).squeeze(1) + self._packed_fc2_b
        v = out[:, 0]
        a_raw = torch.sigmoid(out[:, 1])
        a = torch.where((self._packed_write_tau > 0.0) & (a_raw < self._packed_write_tau), torch.zeros_like(a_raw), a_raw)

        # Causal 1-step state recurrence in-place
        prev_s = self._fast_state[0]
        next_s = (1.0 - a) * prev_s + a * v
        self._fast_state[0].copy_(next_s)
        dec = torch.sigmoid(next_s)  # [N]

        # Single FP32 matmul for all N experts' amplitude heads -> [N]
        amp_logits = F.linear(x_f, self._packed_amp_w, self._packed_amp_b).squeeze(0)
        amp_raw = torch.sigmoid(amp_logits)
        app = torch.where((self._packed_amp_tau > 0.0) & (amp_raw <= self._packed_amp_tau), torch.zeros_like(amp_raw), amp_raw)

        # Effective multiplier & active bitmask
        has_tau = self._packed_gate_tau > 0.0
        eff_app = torch.where(has_tau, app, app * dec)
        active = self._packed_enabled_mask & torch.where(has_tau, (dec > self._packed_gate_tau) & (app > 0.0), torch.ones_like(has_tau))

        self._app_vals_gpu.copy_(eff_app.to(self._app_vals_gpu.dtype))
        bits = (active.to(torch.int32) * self._packed_bit_weights).sum(dim=0, keepdim=True, dtype=torch.int32)
        self._bitmask_gpu.copy_(bits)

        # Zero-sync GPU telemetry accumulation
        self._gpu_active_sum.add_(active.to(torch.float32))
        self._gpu_dec_sum.add_(dec)
        self._gpu_steps.add_(1.0)
        return self._app_vals_gpu, self._bitmask_gpu

    def forward_expert_step(self, x_flat: torch.Tensor, exp_idx: int) -> torch.Tensor:
        """CUDA-Graph-safe single expert execution `[1, H] -> [1, H]` weighted by `self._app_vals_gpu[exp_idx]`."""
        assert self._app_vals_gpu is not None
        out = self.routed_experts[exp_idx](x_flat)
        return out * self._app_vals_gpu[exp_idx]

    def _compute_state_router_gates(
        self,
        exp_idx: int,
        router: BottleneckStateRouter,
        r_in: torch.Tensor,
        *,
        bsz: int,
        seqlen: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v_flat, a_flat = router.forward_state_inputs(r_in)
        v_bt = v_flat.reshape(bsz, seqlen)
        a_bt = a_flat.reshape(bsz, seqlen)
        use_stateful = bool(self._ema_session_active) and (not self.training) and (not torch.is_grad_enabled())
        if use_stateful:
            prev_s = None if self._ema_step_reset else self._ema_state.get(exp_idx)
            s_bt, next_s = causal_gated_state_scan(
                v_bt,
                a_bt,
                valid_mask=self._ema_step_valid_mask,
                prev_state=prev_s,
                state_init=router.state_init,
            )
            self._ema_state[exp_idx] = next_s.detach()
        else:
            s_bt, _ = causal_gated_state_scan(
                v_bt,
                a_bt,
                valid_mask=self._ema_step_valid_mask if self._ema_session_active else None,
                prev_state=None,
                state_init=router.state_init,
            )
        dec_flat = torch.sigmoid(s_bt.reshape(-1, 1))
        amp_raw = torch.sigmoid(router.forward_amp_logit(r_in) + self.warmup_bias[exp_idx].float())
        if router.amp_tau > 0.0:
            app_flat = torch.where(amp_raw > router.amp_tau, amp_raw, torch.zeros_like(amp_raw))
        else:
            app_flat = amp_raw
        return dec_flat, app_flat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.shared_only:
            return self.shared_expert(x)

        bsz, seqlen, hid = x.shape

        # ---- L1 Overlap-Async Packed Fast Path (`bsz=1, seqlen=1`, inference) ----
        if (
            self._fast_packed_ready
            and self._ema_session_active
            and (not self._ema_step_reset)
            and (not self.training)
            and (not torch.is_grad_enabled())
            and bsz == 1
            and seqlen == 1
            and (not self.disabled_expert_indices)
        ):
            x_flat = x.reshape(1, hid)
            app_vals, bitmask_gpu = self.forward_packed_router_step(x_flat)
            # Async D2H copy of 4-byte bitmask BEFORE shared_expert so router overlaps with shared_expert compute!
            assert self._pinned_mask is not None
            self._pinned_mask.copy_(bitmask_gpu, non_blocking=True)
            if self._router_event is not None:
                self._router_event.record()
            shared_out = self.shared_expert(x)
            if self._router_event is not None:
                self._router_event.synchronize()
            mask_int = int(self._pinned_mask[0])
            if mask_int == 0:
                return shared_out
            acc = shared_out
            n_exp = len(self.routed_experts)
            for exp_idx in range(n_exp):
                if mask_int & (1 << exp_idx):
                    acc = acc + (self.routed_experts[exp_idx](x_flat) * app_vals[exp_idx]).reshape(1, 1, hid)
            return acc

        # ---- General / Prefill / Training Path (general prefill and reference path) ----
        shared_out = self.shared_expert(x)
        x_flat = x.reshape(-1, hid)
        r_in = x_flat.to(torch.float32)
        total_tokens = int(x_flat.size(0))

        routed_flat_acc: torch.Tensor | None = None
        for exp_idx, (expert, router) in enumerate(zip(self.routed_experts, self.routers)):
            if exp_idx in self.disabled_expert_indices:
                self.last_expert_active_frac[exp_idx] = 0.0
                self.last_expert_decision_mean[exp_idx] = 0.0
                continue
            if isinstance(router, BottleneckStateRouter):
                dec_i, app_i = self._compute_state_router_gates(exp_idx, router, r_in, bsz=bsz, seqlen=seqlen)
                is_state = True
            else:
                lg_i = router(r_in) + self.warmup_bias[exp_idx].float()
                dec_i = torch.sigmoid(lg_i)
                app_i = dec_i
                is_state = False

            tau_i = float(self.gate_thresholds[exp_idx]) if exp_idx < len(self.gate_thresholds) else 0.0
            if tau_i > 0.0:
                active_mask = dec_i.squeeze(-1) > tau_i
                if is_state:
                    active_mask = active_mask & (app_i.squeeze(-1) > 0.0)
                active_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
                n_act = int(active_indices.numel())
                self.last_expert_active_frac[exp_idx] = float(n_act) / max(1.0, float(total_tokens))
                self.last_expert_decision_mean[exp_idx] = float(dec_i.detach().mean().item())
                if n_act == 0:
                    continue
                if n_act == total_tokens:
                    exp_out = expert(x_flat)
                    weighted = exp_out * app_i.to(exp_out.dtype)
                    routed_flat_acc = weighted if routed_flat_acc is None else (routed_flat_acc + weighted)
                else:
                    exp_in = x_flat.index_select(0, active_indices)
                    exp_out = expert(exp_in)
                    weights = app_i.index_select(0, active_indices).to(exp_out.dtype)
                    weighted = exp_out * weights
                    if routed_flat_acc is None:
                        routed_flat_acc = torch.zeros_like(x_flat)
                    routed_flat_acc = routed_flat_acc.index_add(0, active_indices, weighted)
            else:
                eff_w = (app_i * dec_i) if is_state else app_i
                self.last_expert_active_frac[exp_idx] = 1.0
                self.last_expert_decision_mean[exp_idx] = float(dec_i.detach().mean().item())
                weighted = expert(x_flat) * eff_w.to(x_flat.dtype)
                routed_flat_acc = weighted if routed_flat_acc is None else (routed_flat_acc + weighted)

        # Keep fast static state in sync right after stateful prefill so subsequent decode tokens use fast path!
        if self._fast_packed_ready and self._ema_session_active and self._ema_step_reset and bsz == 1:
            self.sync_fast_state_from_ema(reset_telemetry=True)

        if routed_flat_acc is None:
            return shared_out
        return shared_out + routed_flat_acc.reshape(bsz, seqlen, hid)


class _ToxSBSurgeryMixin:
    """Shared SnowballMoE surgery, stateful router session, fast inference, and telemetry mixin for Gen 1..Gen 4."""

    config: Any
    training: bool

    def _init_toxsb_state(self, config: Any) -> None:
        self._apply_toxsb_surgery(config)
        self._in_generate_session: bool = False
        self._state_session_prefilled: bool = False
        self._telemetry_accum: dict[int, list[float]] = {}
        self._cached_snowball_layers: list[SnowballMoELayer] | None = None

    @property
    def has_vision(self) -> bool:
        inner = getattr(self, "model", self)
        return hasattr(inner, "visual") and getattr(inner, "visual", None) is not None

    def _get_text_backbone(self) -> nn.Module:
        inner = getattr(self, "model", self)
        if hasattr(inner, "language_model"):
            return inner.language_model
        return inner

    def _iter_snowball_layers(self) -> list[SnowballMoELayer]:
        if self._cached_snowball_layers is not None:
            return self._cached_snowball_layers
        core = self._get_text_backbone()
        out: list[SnowballMoELayer] = []
        for layer in getattr(core, "layers", []):
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, SnowballMoELayer):
                out.append(mlp)
        self._cached_snowball_layers = out
        return out

    def _apply_toxsb_surgery(self, config: Any) -> None:
        surgery = getattr(config, "toxsb_surgery", None) or {}
        moe_layers = surgery.get("moe_layers") or []
        if not moe_layers:
            return
        core = self._get_text_backbone()
        for item in moe_layers:
            lid = int(item["layer_idx"])
            n_routed = int(item["num_routed_experts"])
            layer = core.layers[lid]
            layer.mlp = SnowballMoELayer(
                shared_expert=layer.mlp,
                hidden_size=int(item["hidden_size"]),
                intermediate_size=int(item["intermediate_size"]),
                num_routed_experts=n_routed,
                top_k=int(item.get("top_k", 1)),
                routing_mode=item.get("routing_mode", "sigmoid"),
                gate_thresholds=item.get("gate_thresholds"),
                router_bottleneck_dims=item.get("router_bottleneck_dims"),
                router_types=item.get("router_types"),
                router_state_inits=item.get("router_state_inits"),
                router_write_gate_taus=item.get("router_write_gate_taus"),
                router_amp_taus=item.get("router_amp_taus"),
                router_has_frozen_amp=item.get("router_has_frozen_amp"),
                router_ema_betas=item.get("router_ema_betas"),
                router_ema_mode=item.get("router_ema_mode", "ema_mask"),
            )
        self._cached_snowball_layers = None

    def ensure_fp32_routers(self) -> None:
        """Keep all BottleneckStateRouter weights and buffers strictly FP32."""
        for mlp in self._iter_snowball_layers():
            for i in range(len(mlp.routers)):
                mlp.routers[i] = mlp.routers[i].to(dtype=torch.float32)
            mlp.warmup_bias = mlp.warmup_bias.to(dtype=torch.float32)
            mlp.expert_utility = mlp.expert_utility.to(dtype=torch.float32)

    def enable_fast_inference(self) -> int:
        """Build packed FP32 router tensors & static GPU buffers across all SnowballMoELayers."""
        self.ensure_fp32_routers()
        n_ready = 0
        for mlp in self._iter_snowball_layers():
            if mlp.prepare_fast_inference():
                n_ready += 1
        return n_ready

    def reset_toxsb_router_states(self, *, active: bool = False) -> None:
        self._state_session_prefilled = False
        for mlp in self._iter_snowball_layers():
            mlp.reset_ema_state()
            mlp._ema_session_active = bool(active)

    def sync_toxsb_fast_states(self, *, reset_telemetry: bool = True) -> None:
        for mlp in self._iter_snowball_layers():
            mlp.sync_fast_state_from_ema(reset_telemetry=reset_telemetry)

    def get_toxsb_expert_telemetry(self) -> list[dict[str, Any]]:
        """Return per-expert activation stats across all SnowballMoELayers (reads GPU accumulators ONCE)."""
        layers = self._iter_snowball_layers()
        if not layers:
            return []
        n_exp = len(layers[0].routed_experts)
        names = list(getattr(self.config, "toxsb_expert_names", DEFAULT_TOXSB_EXPERT_NAMES))
        while len(names) < n_exp:
            names.append(f"E{len(names)}")

        # Prefer GPU-only telemetry accumulators when fast packed decode ran!
        gpu_steps_0 = float(layers[0]._gpu_steps.item()) if (layers[0]._fast_packed_ready and layers[0]._gpu_steps is not None) else 0.0
        if gpu_steps_0 > 0.0:
            act_sum = torch.zeros((n_exp,), dtype=torch.float32)
            dec_sum = torch.zeros((n_exp,), dtype=torch.float32)
            peak_vals = [0.0] * n_exp
            for mlp in layers:
                if mlp._gpu_active_sum is not None and mlp._gpu_dec_sum is not None and mlp._gpu_steps is not None:
                    st = max(1.0, float(mlp._gpu_steps.item()))
                    a_vec = (mlp._gpu_active_sum / st).detach().cpu()
                    d_vec = (mlp._gpu_dec_sum / st).detach().cpu()
                    act_sum += a_vec
                    dec_sum += d_vec
                    for idx in range(n_exp):
                        if float(a_vec[idx].item()) > peak_vals[idx]:
                            peak_vals[idx] = float(a_vec[idx].item())
            n_l = float(len(layers))
            out: list[dict[str, Any]] = []
            for idx in range(n_exp):
                mean_act = float(act_sum[idx].item()) / n_l
                mean_dec = float(dec_sum[idx].item()) / n_l
                out.append(
                    {
                        "index": idx,
                        "name": names[idx],
                        "active_rate": round(mean_act, 4),
                        "peak_rate": round(peak_vals[idx], 4),
                        "decision_gate": round(mean_dec, 4),
                        "fired": bool(mean_act >= 0.05 or mean_dec >= 0.5),
                    }
                )
            return out

        out = []
        for idx in range(n_exp):
            hist = self._telemetry_accum.get(idx)
            if hist:
                mean_act = sum(hist) / len(hist)
                max_act = max(hist)
            else:
                cur_vals = [float(m.last_expert_active_frac[idx]) for m in layers]
                mean_act = sum(cur_vals) / max(1, len(cur_vals))
                max_act = max(cur_vals) if cur_vals else 0.0
            cur_dec = [float(m.last_expert_decision_mean[idx]) for m in layers]
            mean_dec = sum(cur_dec) / max(1, len(cur_dec))
            out.append(
                {
                    "index": idx,
                    "name": names[idx],
                    "active_rate": round(float(mean_act), 4),
                    "peak_rate": round(float(max_act), 4),
                    "decision_gate": round(float(mean_dec), 4),
                    "fired": bool(mean_act >= 0.05 or mean_dec >= 0.5),
                }
            )
        return out

    def _record_step_telemetry(self) -> None:
        layers = self._iter_snowball_layers()
        if not layers or layers[0]._fast_packed_ready:
            return
        n_exp = len(layers[0].routed_experts)
        for idx in range(n_exp):
            step_mean = sum(float(m.last_expert_active_frac[idx]) for m in layers) / len(layers)
            self._telemetry_accum.setdefault(idx, []).append(step_mean)

    @staticmethod
    def _is_decode_continuation(
        past_key_values: Any,
        cache_position: Any,
        *,
        already_prefilled: bool,
        seqlen: int,
    ) -> bool:
        """Robustly detect KV-cached decode step on hybrid linear+full attention Qwen3.5 caches (zero sync fast path)."""
        if already_prefilled and past_key_values is not None and seqlen == 1:
            return True
        if cache_position is not None and isinstance(cache_position, torch.Tensor) and cache_position.numel() > 0:
            if int(cache_position.reshape(-1)[0].item()) > 0:
                return True
        if past_key_values is not None and hasattr(past_key_values, "get_seq_length"):
            for probe_idx in (0, 3):
                try:
                    if int(past_key_values.get_seq_length(probe_idx)) > 0:
                        return True
                except Exception:
                    continue
        return False

    def _toxsb_forward_impl(self, super_forward: Any, *args: Any, **kwargs: Any) -> Any:
        input_ids = kwargs.get("input_ids", args[0] if len(args) > 0 else None)
        attention_mask = kwargs.get("attention_mask", args[1] if len(args) > 1 else None)
        cache_obj = kwargs.get("cache")
        if cache_obj is None:
            cache_obj = kwargs.get("past_key_values")
        if cache_obj is None and len(args) > 3:
            cache_obj = args[3]
        cache_position = kwargs.get("cache_position")
        use_cache = bool(kwargs.get("use_cache", cache_obj is not None))

        layers = self._iter_snowball_layers()
        stateful_step = bool(layers) and (not self.training) and (not torch.is_grad_enabled()) and (use_cache or self._in_generate_session)

        if stateful_step:
            seqlen = int(input_ids.shape[1]) if (input_ids is not None and input_ids.ndim == 2) else 0
            if self._in_generate_session and self._state_session_prefilled and seqlen == 1:
                is_decode = True
            else:
                is_decode = self._is_decode_continuation(
                    cache_obj,
                    cache_position,
                    already_prefilled=self._state_session_prefilled,
                    seqlen=seqlen,
                )
            is_prefill = not is_decode
            valid_mask = None
            if is_prefill and attention_mask is not None and seqlen > 0 and attention_mask.ndim == 2:
                if int(attention_mask.shape[1]) >= seqlen:
                    valid_mask = attention_mask[:, -seqlen:]
            for mlp in layers:
                mlp._ema_session_active = True
                mlp._ema_step_reset = is_prefill
                mlp._ema_step_valid_mask = valid_mask
            try:
                out = super_forward(*args, **kwargs)
            finally:
                for mlp in layers:
                    mlp._ema_step_reset = False
                    mlp._ema_step_valid_mask = None
            self._state_session_prefilled = True
            if self._in_generate_session:
                self._record_step_telemetry()
            return out

        return super_forward(*args, **kwargs)

    def _toxsb_generate_impl(self, super_generate: Any, *args: Any, **kwargs: Any) -> Any:
        was_training = self.training
        self.eval()  # type: ignore[attr-defined]
        self._in_generate_session = True
        self._telemetry_accum = {}
        self.reset_toxsb_router_states(active=True)
        try:
            return super_generate(*args, **kwargs)
        finally:
            self._in_generate_session = False
            # Keep GPU telemetry readable after generate() returns; only deactivate session flag!
            for mlp in self._iter_snowball_layers():
                mlp._ema_session_active = False
            if was_training:
                self.train()  # type: ignore[attr-defined]

    def _finalize_from_pretrained(self) -> None:
        self.ensure_fp32_routers()
        core = self._get_text_backbone()
        if bool(getattr(self.config, "tie_word_embeddings", True)) and hasattr(self, "lm_head") and hasattr(core, "embed_tokens"):
            if self.lm_head.weight.data_ptr() != core.embed_tokens.weight.data_ptr():  # type: ignore[attr-defined]
                self.lm_head.weight = core.embed_tokens.weight  # type: ignore[attr-defined]
        text_cfg = getattr(self.config, "text_config", self.config)
        if hasattr(core, "rotary_emb") and any(b.is_meta for b in core.rotary_emb.buffers()):
            core.rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_cfg)
        inner = getattr(self, "model", self)
        if hasattr(inner, "visual") and hasattr(inner.visual, "rotary_pos_emb"):
            if any(b.is_meta for b in inner.visual.rotary_pos_emb.buffers()):
                inner.visual.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(config=self.config.vision_config)
        self.eval()  # type: ignore[attr-defined]


class ToxSBForConditionalGeneration(_ToxSBSurgeryMixin, Qwen3_5ForConditionalGeneration):
    """Standalone HuggingFace model class for multimodal Vision ToxSB (`Gen 3`, `Gen 4`, `trust_remote_code=True`)."""

    config_class = ToxSBConfig

    def __init__(self, config: ToxSBConfig) -> None:
        super().__init__(config)
        self._init_toxsb_state(config)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self._toxsb_forward_impl(super().forward, *args, **kwargs)

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        return self._toxsb_generate_impl(super().generate, *args, **kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Any, *model_args: Any, **kwargs: Any) -> ToxSBForConditionalGeneration:
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        model._finalize_from_pretrained()
        return model


class ToxSBForCausalLM(_ToxSBSurgeryMixin, Qwen3_5ForCausalLM):
    """Standalone HuggingFace model class for text-only ToxSB (`Gen 1`, `Gen 2`, `trust_remote_code=True`)."""

    config_class = ToxSBTextConfig

    def __init__(self, config: ToxSBTextConfig) -> None:
        super().__init__(config)
        self._init_toxsb_state(config)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self._toxsb_forward_impl(super().forward, *args, **kwargs)

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        return self._toxsb_generate_impl(super().generate, *args, **kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Any, *model_args: Any, **kwargs: Any) -> ToxSBForCausalLM:
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        model._finalize_from_pretrained()
        return model
