"""High-throughput zero-quality-loss fast decode engine for ToxSB (`Gen 1..Gen 4`).

Implements:
- `StaticHybridCache`: fixed-address GPU cache combining static KV buffers for the 8 full-attention
  layers (`[1, n_kv, max_cache_len, head_dim]`) with in-place `conv_state` / `recurrent_state`
  buffers for the 24 `GatedDeltaNet` linear-attention layers (`~32 KB/tok` -> `~256 MB` at `8192t`).
- `ToxSBFastDecoder`: Piecewise CUDA Graph decode engine:
    * `Graph 0`: `embed_tokens + M-RoPE + layers 0..first_moe-1` (all 16 lower dense layers in 1 replay!)
    * `Graph A1[l]`: upper layer `l` token mixer (`linear_attn` / `self_attn`) + `post_attention_layernorm`
      + `mlp.forward_packed_router_step()` (in-place FP32 state update + GPU telemetry + bitmask)
    * Async non-blocking D2H copy of `mlp._bitmask_gpu` -> `mlp._pinned_mask` + event record,
      overlapped with `Graph A2[l]` (`mlp.shared_expert` + residual add) -> ZERO GPU idle bubble!
    * Conditional `Graph E[l][i]`: replayed ONLY for active experts `i` (`mask & (1 << i)`),
      preserving 100% bit-exact mid-generation domain switching with ZERO wasted inactive FLOPs!
    * `Graph Head`: `core.norm + lm_head` -> static logits buffer.
  Gracefully falls back to an identical eager fast decode loop whenever CUDA Graphs are disabled,
  on CPU, or when non-graph-capturable quantized linears (e.g., `bitsandbytes`) are present.
- Zero-sync GPU sampler (`temperature`, `top_k`, `top_p`, `repetition_penalty`, `presence_penalty`,
  `frequency_penalty`), zero-sync CPU `ThinkingBudgetController`, and OpenAI `stop` sequences.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
from transformers.cache_utils import Cache, DynamicCache


_CACHE_BUCKETS: tuple[int, ...] = (2048, 4096, 8192, 16384, 24576, 32768, 49152, 65536)


def choose_default_cache_limits(device: torch.device | str = "auto") -> tuple[int, int]:
    """Select VRAM-aware `(default_cache_len, max_cache_cap)` for `StaticHybridCache` + CUDA Graphs.

    Qwen3.5 / ToxSB uses linear `O(1)` GatedDeltaNet on 24/32 layers (~49.5 MB fixed) and full GQA KV
    on only 8/32 layers (~32 KB/tok -> 256 MB @ 8K, 512 MB @ 16K, 768 MB @ 24K, 1.0 GB @ 32K).
    """
    dev_str = str(device or "auto").strip().lower()
    if dev_str == "auto":
        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    if dev_str.startswith("cuda") and torch.cuda.is_available():
        try:
            dev_idx = torch.device(dev_str).index or 0
            vram_gb = float(torch.cuda.get_device_properties(dev_idx).total_memory) / 1e9
            if vram_gb >= 22.0:
                return 16384, 65536
            if vram_gb >= 10.0:
                return 4096, 32768
            if vram_gb >= 8.0:
                return 4096, 24576
            return 4096, 16384
        except Exception:
            return 4096, 16384
    return 8192, 16384


def _get_text_config(model: nn.Module) -> Any:
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "text_config") and cfg.text_config is not None:
        return cfg.text_config
    return cfg


def _get_text_backbone(model: nn.Module) -> nn.Module:
    if hasattr(model, "_get_text_backbone"):
        return model._get_text_backbone()
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model"):
        return inner.language_model
    return inner


def _has_non_graph_modules(model: nn.Module) -> bool:
    """Return True if the model contains modules unsafe for CUDA Graph capture (e.g., bitsandbytes)."""
    for mod in model.modules():
        cls_name = type(mod).__name__
        mod_path = type(mod).__module__ or ""
        if "bitsandbytes" in mod_path or cls_name in ("Linear4bit", "Linear8bitLt"):
            return True
    return False


def _select_cache_bucket(required_len: int, *, max_cap: int = 32768) -> int:
    """Return the smallest cache bucket `>= required_len` (never clamping below `required_len`)."""
    req = max(256, int(required_len))
    cap = max(256, int(max_cap))
    if req > cap:
        return req
    for b in _CACHE_BUCKETS:
        if b >= req:
            return min(b, cap)
    return cap


class StaticHybridCache(Cache):
    """Fixed-address GPU hybrid cache for Qwen3.5 / ToxSB single-stream (`bsz=1`) fast decode.

    Compatible with both `Qwen3_5Attention` (`cache.update`) and `Qwen3_5GatedDeltaNet`
    (`get_conv_state`, `get_recurrent_state`, `update_conv_state`, `update_recurrent_state`,
    `is_recording_past`), and 100% safe for CUDA Graph capture.
    """

    def __init__(
        self,
        text_config: Any,
        *,
        max_cache_len: int = 8192,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__(layers=[])
        self.text_config = text_config
        self.max_cache_len = int(max_cache_len)
        self.device = torch.device(device)
        self.dtype = dtype

        self.num_layers = int(text_config.num_hidden_layers)
        self.layer_types: list[str] = list(
            getattr(text_config, "layer_types", ["full_attention"] * self.num_layers)
        )
        self.num_kv_heads = int(text_config.num_key_value_heads)
        self.head_dim = int(
            getattr(text_config, "head_dim", text_config.hidden_size // text_config.num_attention_heads)
        )

        # GatedDeltaNet linear-attention state geometry
        self.conv_kernel_size = int(getattr(text_config, "linear_conv_kernel_dim", 4))
        self.num_k_heads = int(getattr(text_config, "linear_num_key_heads", 16))
        self.head_k_dim = int(getattr(text_config, "linear_key_head_dim", 128))
        self.num_v_heads = int(getattr(text_config, "linear_num_value_heads", 32))
        self.head_v_dim = int(getattr(text_config, "linear_value_head_dim", 128))
        self.conv_dim = self.num_k_heads * self.head_k_dim * 2 + self.num_v_heads * self.head_v_dim

        self.key_cache: list[torch.Tensor | None] = [None] * self.num_layers
        self.value_cache: list[torch.Tensor | None] = [None] * self.num_layers
        self.conv_states: list[torch.Tensor | None] = [None] * self.num_layers
        self.recurrent_states: list[torch.Tensor | None] = [None] * self.num_layers

        for idx, ltype in enumerate(self.layer_types):
            if ltype == "linear_attention":
                self.conv_states[idx] = torch.zeros(
                    (1, self.conv_dim, self.conv_kernel_size),
                    device=self.device,
                    dtype=self.dtype,
                )
                self.recurrent_states[idx] = torch.zeros(
                    (1, self.num_v_heads, self.head_k_dim, self.head_v_dim),
                    device=self.device,
                    dtype=torch.float32,
                )
            else:
                self.key_cache[idx] = torch.zeros(
                    (1, self.num_kv_heads, self.max_cache_len, self.head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
                self.value_cache[idx] = torch.zeros(
                    (1, self.num_kv_heads, self.max_cache_len, self.head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )

        # Static GPU control tensors (mutated in-place before each decode step -> fixed CUDA Graph addresses)
        self.cache_pos_gpu = torch.zeros((1,), device=self.device, dtype=torch.long)
        self.attn_mask_gpu = torch.full(
            (1, 1, 1, self.max_cache_len),
            float("-inf"),
            device=self.device,
            dtype=self.dtype,
        )
        self._cur_seq_len: int = 0

    def reset(self) -> None:
        for idx, ltype in enumerate(self.layer_types):
            if ltype == "linear_attention":
                if self.conv_states[idx] is not None:
                    self.conv_states[idx].zero_()
                if self.recurrent_states[idx] is not None:
                    self.recurrent_states[idx].zero_()
        self.cache_pos_gpu.zero_()
        self.attn_mask_gpu.fill_(float("-inf"))
        self._cur_seq_len = 0

    def load_from_prefill_cache(self, prefill_cache: Any, prompt_len: int) -> None:
        """Copy prefill `DynamicCache` states in-place into fixed GPU buffers (preserves CUDA Graph ptrs!)."""
        plen = int(prompt_len)
        if plen > self.max_cache_len:
            raise ValueError(f"Prompt length {plen} exceeds StaticHybridCache max_cache_len={self.max_cache_len}")

        self.attn_mask_gpu.fill_(float("-inf"))
        if plen > 0:
            self.attn_mask_gpu[:, :, :, :plen].zero_()
        self._cur_seq_len = plen

        layers = getattr(prefill_cache, "layers", None)
        for idx, ltype in enumerate(self.layer_types):
            if ltype == "linear_attention":
                cs = prefill_cache.get_conv_state(idx, state_idx=0)
                rs = prefill_cache.get_recurrent_state(idx, state_idx=0)
                if cs is not None and self.conv_states[idx] is not None:
                    self.conv_states[idx].copy_(cs.to(device=self.device, dtype=self.dtype))
                elif self.conv_states[idx] is not None:
                    self.conv_states[idx].zero_()
                if rs is not None and self.recurrent_states[idx] is not None:
                    self.recurrent_states[idx].copy_(rs.to(device=self.device, dtype=torch.float32))
                elif self.recurrent_states[idx] is not None:
                    self.recurrent_states[idx].zero_()
            else:
                k_src = None
                v_src = None
                if layers is not None and idx < len(layers):
                    k_src = getattr(layers[idx], "keys", None)
                    v_src = getattr(layers[idx], "values", None)
                elif hasattr(prefill_cache, "key_cache") and idx < len(prefill_cache.key_cache):
                    k_src = prefill_cache.key_cache[idx]
                    v_src = prefill_cache.value_cache[idx]
                if k_src is not None and v_src is not None and k_src.numel() > 0:
                    k_len = int(k_src.shape[2])
                    self.key_cache[idx][:, :, :k_len, :].copy_(k_src.to(device=self.device, dtype=self.dtype))
                    self.value_cache[idx][:, :, :k_len, :].copy_(v_src.to(device=self.device, dtype=self.dtype))

    def set_step_position(self, pos: int) -> None:
        """Advance write position and unmask slot `pos` on GPU before a decode step (0 CPU-GPU sync)."""
        p = int(pos)
        self.cache_pos_gpu.fill_(p)
        self.attn_mask_gpu[:, :, :, p : p + 1].zero_()
        self._cur_seq_len = p + 1

    # ---- Transformers `Cache` interface ----
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k_buf = self.key_cache[layer_idx]
        v_buf = self.value_cache[layer_idx]
        assert k_buf is not None and v_buf is not None, f"Layer {layer_idx} is not a full-attention cache layer."
        k_buf.index_copy_(2, self.cache_pos_gpu, key_states)
        v_buf.index_copy_(2, self.cache_pos_gpu, value_states)
        return k_buf, v_buf

    def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:
        return self.conv_states[layer_idx]

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:
        return self.recurrent_states[layer_idx]

    def update_conv_state(
        self,
        conv_states: torch.Tensor,
        layer_idx: int,
        state_idx: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        buf = self.conv_states[layer_idx]
        if buf is not None and conv_states.data_ptr() != buf.data_ptr():
            buf.copy_(conv_states)
        return buf if buf is not None else conv_states

    def update_recurrent_state(
        self,
        recurrent_states: torch.Tensor,
        layer_idx: int,
        state_idx: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        buf = self.recurrent_states[layer_idx]
        if buf is not None and recurrent_states.data_ptr() != buf.data_ptr():
            buf.copy_(recurrent_states)
        return buf if buf is not None else recurrent_states

    def is_recording_past(self, layer_idx: int) -> bool:
        return False

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._cur_seq_len

    def get_max_cache_shape(self, layer_idx: int = 0) -> int | None:
        return self.max_cache_len

    def __bool__(self) -> bool:
        return True

    def __len__(self) -> int:
        return self.num_layers

    def copy_live_state_from(self, src: StaticHybridCache, valid_len: int) -> None:
        """Copy live KV/conv/recurrent state from a smaller `StaticHybridCache` when expanding buckets mid-decode."""
        vlen = int(valid_len)
        if vlen > self.max_cache_len:
            raise ValueError(f"Cannot copy valid_len={vlen} into max_cache_len={self.max_cache_len}")
        self.attn_mask_gpu.fill_(float("-inf"))
        if vlen > 0:
            self.attn_mask_gpu[:, :, :, :vlen].zero_()
        self._cur_seq_len = vlen
        for idx, ltype in enumerate(self.layer_types):
            if ltype == "linear_attention":
                if src.conv_states[idx] is not None and self.conv_states[idx] is not None:
                    self.conv_states[idx].copy_(src.conv_states[idx])
                if src.recurrent_states[idx] is not None and self.recurrent_states[idx] is not None:
                    self.recurrent_states[idx].copy_(src.recurrent_states[idx])
            else:
                if vlen > 0 and src.key_cache[idx] is not None and self.key_cache[idx] is not None:
                    self.key_cache[idx][:, :, :vlen, :].copy_(src.key_cache[idx][:, :, :vlen, :])
                    self.value_cache[idx][:, :, :vlen, :].copy_(src.value_cache[idx][:, :, :vlen, :])


class _IncrementalTokenDecoder:
    """O(1) exact incremental byte-level BPE decoder (caches anchor text + uses Rust fast path when available)."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        raw = getattr(tokenizer, "_tokenizer", None)
        self._raw_decode = raw.decode if (raw is not None and callable(getattr(raw, "decode", None))) else None
        self._anchor: list[int] = []
        self._anchor_text: str = ""
        self._pending: list[int] = []
        self._chunks: list[str] = []
        self._total_len: int = 0

    def _decode_ids(self, ids: list[int]) -> str:
        if self._raw_decode is not None:
            return str(self._raw_decode(ids, skip_special_tokens=False))
        return str(self.tokenizer.decode(ids, skip_special_tokens=False))

    def push(self, token_id: int) -> str:
        tid = int(token_id)
        self._pending.append(tid)
        if self._anchor:
            base = self._anchor_text
            comb = self._decode_ids(self._anchor + self._pending)
            piece = comb[len(base) :] if comb.startswith(base) else self._decode_ids(self._pending)
        else:
            piece = self._decode_ids(self._pending)
        if "\ufffd" in piece:
            return ""
        if len(self._pending) == 1:
            self._anchor = [tid]
            self._anchor_text = piece
        else:
            # Multi-token UTF-8 sequence (e.g. Cyrillic/emoji): single trailing token isn't valid standalone UTF-8
            self._anchor = []
            self._anchor_text = ""
        self._pending = []
        if piece:
            self._chunks.append(piece)
            self._total_len += len(piece)
        return piece

    def flush(self) -> str:
        if not self._pending:
            return ""
        piece = self._decode_ids(self._pending)
        self._pending = []
        self._anchor = []
        self._anchor_text = ""
        if piece:
            self._chunks.append(piece)
            self._total_len += len(piece)
        return piece

    def full_text(self) -> str:
        return "".join(self._chunks)


class ZeroSyncThinkingBudgetController:
    """Zero-sync CPU controller for `<think>...</think>` token budgets.

    Operates directly on the already-fetched Python `int` token ID per decode step (ZERO extra `.item()`!).
    """

    def __init__(
        self,
        *,
        thinking_budget: int,
        end_think_id: int,
        nl_id: int | None = None,
        dbl_nl_id: int | None = None,
    ) -> None:
        self.thinking_budget = max(1, int(thinking_budget))
        self.end_think_id = int(end_think_id)
        self.nl_id = int(nl_id) if nl_id is not None else None
        self.dbl_nl_id = int(dbl_nl_id) if dbl_nl_id is not None else None
        self.closed: bool = False
        self.forcing: bool = False
        self.forced_close: bool = False
        self._pending: list[int] = []

    def next_forced_token(self, n_generated_so_far: int, last_token_id: int | None) -> int | None:
        """Return forced token ID if budget exhausted, or `None` for normal sampling."""
        if self.closed:
            return None
        if last_token_id is not None and (not self.forcing) and int(last_token_id) == self.end_think_id:
            self.closed = True
            return None
        if (not self.forcing) and int(n_generated_so_far) >= self.thinking_budget:
            self.forcing = True
            self.forced_close = True
            seq: list[int] = []
            if self.nl_id is not None and last_token_id not in (self.nl_id, self.dbl_nl_id):
                seq.append(self.nl_id)
            seq.append(self.end_think_id)
            if self.dbl_nl_id is not None:
                seq.append(self.dbl_nl_id)
            elif self.nl_id is not None:
                seq.append(self.nl_id)
            self._pending = seq
        if self.forcing and self._pending:
            tid = self._pending.pop(0)
            if not self._pending:
                self.closed = True
                self.forcing = False
            return tid
        return None


def sample_next_token_gpu(
    logits: torch.Tensor,
    *,
    do_sample: bool,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    seen_mask: torch.Tensor | None = None,
    gen_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast GPU next-token sampler with exact HF/OpenAI repetition, presence, frequency, top-k, top-p.

    `logits`: `[vocab_size]` or `[1, vocab_size]` tensor on GPU/CPU.
    Returns scalar `int64` tensor `[1]` on the same device.
    """
    rp = float(repetition_penalty)
    pp = float(presence_penalty)
    fp = float(frequency_penalty)
    # Zero-cast greedy fast path: BF16 -> FP32 is strictly order-preserving so argmax is 100% bit-exact!
    if (
        ((not do_sample) or float(temperature) <= 1e-4)
        and (rp == 1.0 or rp <= 0.0 or seen_mask is None)
        and (pp == 0.0 or gen_counts is None)
        and (fp == 0.0 or gen_counts is None)
    ):
        return torch.argmax(logits.reshape(-1), dim=-1, keepdim=True)

    scores = logits.reshape(-1).to(torch.float32)

    # Exact HF RepetitionPenaltyLogitsProcessor on all seen tokens (prompt + generated)
    if rp != 1.0 and rp > 0.0 and seen_mask is not None:
        scores = torch.where(
            seen_mask,
            torch.where(scores < 0.0, scores * rp, scores / rp),
            scores,
        )

    # OpenAI presence_penalty and frequency_penalty on generated tokens
    if gen_counts is not None:
        if pp != 0.0:
            scores = scores - torch.where(gen_counts > 0, pp, 0.0)
        if fp != 0.0:
            scores = scores - gen_counts.to(torch.float32) * fp

    if (not do_sample) or float(temperature) <= 1e-4:
        return torch.argmax(scores, dim=-1, keepdim=True)

    temp = float(temperature)
    if temp != 1.0:
        scores = scores / temp

    vocab_size = int(scores.shape[0])
    k = int(top_k)
    p = float(top_p)

    # Fast path when top_k is active (k=20..100): sort ONLY top-k elements instead of 248,320 vocab!
    if 0 < k < vocab_size:
        top_vals, top_idx = torch.topk(scores, k, dim=-1, sorted=True)
        if 0.0 < p < 1.0:
            probs_k = torch.softmax(top_vals, dim=-1)
            cum_probs = torch.cumsum(probs_k, dim=-1)
            remove = cum_probs > p
            remove[1:] = remove[:-1].clone()
            remove[0] = False
            top_vals = top_vals.masked_fill(remove, float("-inf"))
        probs = torch.softmax(top_vals, dim=-1)
        picked = torch.multinomial(probs, num_samples=1)
        return top_idx.gather(0, picked)

    if 0.0 < p < 1.0:
        sorted_vals, sorted_idx = torch.sort(scores, descending=True, dim=-1)
        cum_probs = torch.softmax(sorted_vals, dim=-1).cumsum(dim=-1)
        remove = cum_probs > p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_vals = sorted_vals.masked_fill(remove, float("-inf"))
        probs = torch.softmax(sorted_vals, dim=-1)
        picked = torch.multinomial(probs, num_samples=1)
        return sorted_idx.gather(0, picked)

    probs = torch.softmax(scores, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@dataclass
class _PrefixSnapshot:
    """CPU-backed bit-exact hybrid state snapshot (0 MB extra GPU VRAM!).

    Captures ALL stateful components at exact token boundary `L = len(token_ids)`:
    - Full-attention KV caches (`[1, n_kv, L, head_dim]`)
    - Linear-attention GatedDeltaNet `conv_states` (`[1, conv_dim, k]`) and `recurrent_states` (`[1, n_v, dk, dv]` FP32)
    - All `SnowballMoELayer` FP32 `BottleneckStateRouter` states (`[n_moe, n_exp]` FP32)
    """

    token_ids: tuple[int, ...]
    keys: dict[int, torch.Tensor]
    values: dict[int, torch.Tensor]
    conv_states: dict[int, torch.Tensor]
    recurrent_states: dict[int, torch.Tensor]
    router_states: dict[int, torch.Tensor]  # lid -> [N] FP32 on CPU
    has_vision: bool = False


@dataclass
class FastDecodeResult:
    generated_ids: list[int]
    text: str
    prompt_tokens: int
    cached_prompt_tokens: int
    completion_tokens: int
    hit_max_tokens: bool
    stopped_by_sequence: str | None
    thinking_forced_close: bool
    prefill_sec: float
    decode_sec: float
    total_sec: float
    used_cuda_graph: bool


class _PiecewiseGraphBundle:
    """Captured Piecewise CUDA Graphs for a fixed `max_cache_len` bucket."""

    def __init__(
        self,
        model: nn.Module,
        cache: StaticHybridCache,
        *,
        first_moe_idx: int,
        moe_indices: list[int],
    ) -> None:
        self.model = model
        self.core = _get_text_backbone(model)
        self.cache = cache
        self.first_moe_idx = int(first_moe_idx)
        self.moe_indices = list(moe_indices)
        self.device = cache.device
        self.dtype = cache.dtype

        tcfg = _get_text_config(model)
        hid = int(tcfg.hidden_size)
        vocab = int(
            getattr(tcfg, "vocab_size", 0)
            or getattr(model.lm_head, "out_features", 0)
            or model.lm_head.weight.shape[0]
        )
        self.layer_types = cache.layer_types

        # Static fixed-address decode I/O buffers
        self.token_id_gpu = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self.pos_3d_gpu = torch.zeros((3, 1, 1), device=self.device, dtype=torch.long)
        self.hidden_gpu = torch.zeros((1, 1, hid), device=self.device, dtype=self.dtype)
        self.logits_gpu = torch.zeros((1, vocab), device=self.device, dtype=self.dtype)

        # Probe RoPE output shape once cleanly
        with torch.inference_mode():
            c0, s0 = self.core.rotary_emb(self.hidden_gpu, self.pos_3d_gpu)
        self.cos_gpu = torch.zeros_like(c0)
        self.sin_gpu = torch.zeros_like(s0)

        self.residual_gpu: dict[int, torch.Tensor] = {}
        self.post_ln_gpu: dict[int, torch.Tensor] = {}
        self.router_events: dict[int, torch.cuda.Event] = {}
        for lid in self.moe_indices:
            self.residual_gpu[lid] = torch.zeros((1, 1, hid), device=self.device, dtype=self.dtype)
            self.post_ln_gpu[lid] = torch.zeros((1, hid), device=self.device, dtype=self.dtype)
            self.router_events[lid] = torch.cuda.Event(enable_timing=False)

        self.graph_lower: torch.cuda.CUDAGraph | None = None
        self.graphs_a1: dict[int, torch.cuda.CUDAGraph] = {}
        self.graphs_a2: dict[int, torch.cuda.CUDAGraph] = {}
        self.graphs_exp: dict[int, list[torch.cuda.CUDAGraph]] = {}
        self.graph_head: torch.cuda.CUDAGraph | None = None

        self._capture_all()

    def _run_lower_layers(self) -> None:
        h = self.core.embed_tokens(self.token_id_gpu)
        cos, sin = self.core.rotary_emb(h, self.pos_3d_gpu)
        self.cos_gpu.copy_(cos)
        self.sin_gpu.copy_(sin)
        pos_emb = (self.cos_gpu, self.sin_gpu)
        for i in range(0, self.first_moe_idx):
            layer = self.core.layers[i]
            ltype = self.layer_types[i]
            amask = None if ltype == "linear_attention" else self.cache.attn_mask_gpu
            h = layer(
                h,
                position_embeddings=pos_emb,
                attention_mask=amask,
                cache=self.cache,
                use_cache=True,
            )
        self.hidden_gpu.copy_(h)

    def _run_upper_a1(self, lid: int) -> None:
        """Token mixer + residual + post_attention_layernorm + packed FP32 router step."""
        layer = self.core.layers[lid]
        h_in = self.hidden_gpu
        normed = layer.input_layernorm(h_in)
        if self.layer_types[lid] == "linear_attention":
            mixed = layer.linear_attn(hidden_states=normed, cache=self.cache, attention_mask=None)
        else:
            mixed, _ = layer.self_attn(
                hidden_states=normed,
                position_embeddings=(self.cos_gpu, self.sin_gpu),
                attention_mask=self.cache.attn_mask_gpu,
                cache=self.cache,
            )
        res = h_in + mixed
        self.residual_gpu[lid].copy_(res)
        post_ln = layer.post_attention_layernorm(res).reshape(1, -1)
        self.post_ln_gpu[lid].copy_(post_ln)
        layer.mlp.forward_packed_router_step(self.post_ln_gpu[lid])

    def _run_upper_a2(self, lid: int) -> None:
        """Shared expert + residual add (runs overlapped with pinned router bitmask D2H!)."""
        layer = self.core.layers[lid]
        shared_out = layer.mlp.shared_expert(self.post_ln_gpu[lid].unsqueeze(0))
        self.hidden_gpu.copy_(self.residual_gpu[lid] + shared_out)

    def _run_upper_expert(self, lid: int, exp_idx: int) -> None:
        layer = self.core.layers[lid]
        delta = layer.mlp.forward_expert_step(self.post_ln_gpu[lid], exp_idx)
        self.hidden_gpu.add_(delta.unsqueeze(0))

    def _run_head(self) -> None:
        h_norm = self.core.norm(self.hidden_gpu)
        self.logits_gpu.copy_(self.model.lm_head(h_norm)[:, 0, :])

    def _capture_all(self) -> None:
        # Save/restore cache & router states around warmup + capture
        self.cache.reset()
        self.cache.set_step_position(0)
        self.token_id_gpu.fill_(1)
        self.pos_3d_gpu.zero_()

        pool = torch.cuda.graph_pool_handle()
        side_stream = torch.cuda.Stream(device=self.device)
        side_stream.wait_stream(torch.cuda.current_stream(self.device))

        with torch.inference_mode(), torch.cuda.stream(side_stream):
            # 1. Warmup every piecewise segment 2x on side stream so Triton/cuBLAS workspaces allocate cleanly
            for _ in range(2):
                self._run_lower_layers()
                for lid in self.moe_indices:
                    self._run_upper_a1(lid)
                    self._run_upper_a2(lid)
                    n_exp = len(self.core.layers[lid].mlp.routed_experts)
                    for e_idx in range(n_exp):
                        self._run_upper_expert(lid, e_idx)
                self._run_head()
            side_stream.synchronize()

            # 2. Capture Graph 0 (layers 0..first_moe-1)
            g_lo = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_lo, pool=pool, stream=side_stream):
                self._run_lower_layers()
            self.graph_lower = g_lo

            # 3. Capture per-layer Graph A1, Graph A2, and conditional Graph E[l][i]
            for lid in self.moe_indices:
                g_a1 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_a1, pool=pool, stream=side_stream):
                    self._run_upper_a1(lid)
                self.graphs_a1[lid] = g_a1

                g_a2 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_a2, pool=pool, stream=side_stream):
                    self._run_upper_a2(lid)
                self.graphs_a2[lid] = g_a2

                n_exp = len(self.core.layers[lid].mlp.routed_experts)
                e_graphs: list[torch.cuda.CUDAGraph] = []
                for e_idx in range(n_exp):
                    g_e = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_e, pool=pool, stream=side_stream):
                        self._run_upper_expert(lid, e_idx)
                    e_graphs.append(g_e)
                self.graphs_exp[lid] = e_graphs

            # 4. Capture Graph Head (norm + lm_head)
            g_hd = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_hd, pool=pool, stream=side_stream):
                self._run_head()
            self.graph_head = g_hd

        torch.cuda.current_stream(self.device).wait_stream(side_stream)
        self.cache.reset()

    def step(self, token_id: int, cache_pos: int, rope_pos: int) -> torch.Tensor:
        """Execute ONE 100% bit-exact decode step using Piecewise CUDA Graphs + overlapped router bitmask."""
        self.token_id_gpu.fill_(int(token_id))
        self.pos_3d_gpu.fill_(int(rope_pos))
        self.cache.set_step_position(int(cache_pos))

        # Replay all 16 lower dense layers in 1 single GPU launch
        self.graph_lower.replay()

        # Replay upper MoE layers 16..31 with overlapped pinned bitmask D2H and active-only expert dispatch
        for lid in self.moe_indices:
            mlp = self.core.layers[lid].mlp
            self.graphs_a1[lid].replay()
            # Copy 4-byte router bitmask asynchronously while Graph A2 (shared_expert) executes on GPU!
            mlp._pinned_mask.copy_(mlp._bitmask_gpu, non_blocking=True)
            ev = self.router_events[lid]
            ev.record()
            self.graphs_a2[lid].replay()
            ev.synchronize()
            mask_bits = int(mlp._pinned_mask[0])
            if mask_bits != 0:
                e_graphs = self.graphs_exp[lid]
                for e_idx in range(len(e_graphs)):
                    if mask_bits & (1 << e_idx):
                        e_graphs[e_idx].replay()

        self.graph_head.replay()
        return self.logits_gpu


class ToxSBFastDecoder:
    """Zero-quality-loss fast decode engine for ToxSB (`Gen 1..Gen 4`, text-only and Vision).

    Replaces HF `model.generate()` + `TextIteratorStreamer` overhead with:
    1. Native model prefill (handling Vision M-RoPE `rope_deltas` + router prefill states bit-exact).
    2. `StaticHybridCache` + Piecewise CUDA Graphs (or automatic eager fast decode fallback).
    3. Zero-sync GPU sampler (`temperature`, `top_k`, `top_p`, `repetition_penalty`, `presence_penalty`,
       `frequency_penalty`), zero-sync `ThinkingBudgetController`, `stop` sequences, and callback streaming.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        use_cuda_graph: bool = True,
        default_cache_len: int | str = "auto",
        max_cache_cap: int | str = "auto",
        prefill_chunk_size: int | str = "auto",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.core = _get_text_backbone(model)
        self.text_config = _get_text_config(model)
        self.device = next(model.parameters()).device
        embed = getattr(self.core, "embed_tokens", None)
        if embed is not None and isinstance(getattr(embed, "weight", None), torch.Tensor):
            self.dtype = embed.weight.dtype
        elif embed is not None and isinstance(getattr(embed, "dtype", None), torch.dtype):
            self.dtype = embed.dtype
        else:
            self.dtype = torch.bfloat16

        # Ensure packed FP32 router fast path is initialized ONCE (before any CUDA Graph capture so ptrs never change!)
        if hasattr(model, "enable_fast_inference"):
            snowball_layers = model._iter_snowball_layers() if hasattr(model, "_iter_snowball_layers") else []
            if not snowball_layers or not all(getattr(m, "_fast_packed_ready", False) for m in snowball_layers):
                model.enable_fast_inference()

        self.moe_indices: list[int] = []
        for idx, layer in enumerate(getattr(self.core, "layers", [])):
            mlp = getattr(layer, "mlp", None)
            if hasattr(mlp, "forward_packed_router_step") and hasattr(mlp, "routed_experts"):
                self.moe_indices.append(idx)
        self.first_moe_idx = self.moe_indices[0] if self.moe_indices else len(getattr(self.core, "layers", []))

        self._can_use_cuda_graph = (
            bool(use_cuda_graph)
            and self.device.type == "cuda"
            and torch.cuda.is_available()
            and bool(self.moe_indices)
            and (not _has_non_graph_modules(model))
        )
        auto_default, auto_max = choose_default_cache_limits(self.device)
        if isinstance(default_cache_len, str) and default_cache_len.strip().lower() == "auto":
            eff_default = auto_default
        else:
            eff_default = max(512, int(default_cache_len))
        if isinstance(max_cache_cap, str) and max_cache_cap.strip().lower() == "auto":
            eff_max = max(auto_max, eff_default)
        else:
            eff_max = max(eff_default, int(max_cache_cap))

        self.default_cache_len = int(eff_default)
        self.max_cache_cap = int(eff_max)
        if isinstance(prefill_chunk_size, str) and prefill_chunk_size.strip().lower() == "auto":
            # Keep prefill activation peak low (~0.5 GB) on 8-16 GB consumer GPUs (prevents Windows WDDM spillover!)
            # while still exceeding TinyGEMM's M>=768 cuBLAS Tensor Core unpack threshold.
            eff_chunk = 1024
            if self.device.type == "cuda" and torch.cuda.is_available():
                try:
                    vram_gb = float(torch.cuda.get_device_properties(self.device.index or 0).total_memory) / 1e9
                    if vram_gb >= 20.0:
                        eff_chunk = 2048
                except Exception:
                    pass
            self.prefill_chunk_size = eff_chunk
        else:
            self.prefill_chunk_size = max(256, int(prefill_chunk_size))
        self._cache: StaticHybridCache | None = None
        self._graph_bundle: _PiecewiseGraphBundle | None = None
        self._graph_disabled_reason: str | None = None
        if not self._can_use_cuda_graph:
            if not use_cuda_graph:
                self._graph_disabled_reason = "disabled_by_flag"
            elif self.device.type != "cuda":
                self._graph_disabled_reason = "non_cuda_device"
            elif _has_non_graph_modules(model):
                self._graph_disabled_reason = "non_graph_quant_modules"
            else:
                self._graph_disabled_reason = "no_packed_moe_layers"

        # Pre-allocate default static cache bucket (lazy CUDA Graph capture on warmup/first decode)
        self._ensure_cache(self.default_cache_len)
        # 3-slot CPU-backed bit-exact prefix cache: `system`, `prompt`, `turn_end` (0 MB extra VRAM!)
        self._prefix_snapshots: dict[str, _PrefixSnapshot] = {}

    def reset_prefix_cache(self) -> None:
        self._prefix_snapshots.clear()

    def _capture_router_states_cpu(self, *, prefer_fast: bool = False) -> dict[int, torch.Tensor]:
        out: dict[int, torch.Tensor] = {}
        for lid in self.moe_indices:
            mlp = self.core.layers[lid].mlp
            n_exp = len(mlp.routers)
            vec = torch.empty((n_exp,), dtype=torch.float32)
            if prefer_fast and getattr(mlp, "_fast_packed_ready", False) and getattr(mlp, "_fast_state", None) is not None:
                vec.copy_(mlp._fast_state[0].detach().to(device="cpu", dtype=torch.float32))
            else:
                for i in range(n_exp):
                    st = mlp._ema_state.get(i)
                    if st is not None and st.numel() >= 1:
                        vec[i] = float(st.reshape(-1)[0].detach().to(dtype=torch.float32).item())
                    else:
                        vec[i] = float(getattr(mlp.routers[i], "state_init", -4.5))
            out[lid] = vec
        return out

    def _snapshot_from_dynamic_cache(
        self,
        dyn_cache: Any,
        token_ids: Sequence[int],
        *,
        prefer_fast_router: bool = False,
        has_vision: bool = False,
    ) -> _PrefixSnapshot:
        keys: dict[int, torch.Tensor] = {}
        values: dict[int, torch.Tensor] = {}
        conv_states: dict[int, torch.Tensor] = {}
        recurrent_states: dict[int, torch.Tensor] = {}
        layers = getattr(dyn_cache, "layers", [])
        ltypes = list(getattr(self.text_config, "layer_types", ["full_attention"] * int(self.text_config.num_hidden_layers)))
        for idx, ltype in enumerate(ltypes):
            if ltype == "linear_attention":
                cs = dyn_cache.get_conv_state(idx, state_idx=0)
                rs = dyn_cache.get_recurrent_state(idx, state_idx=0)
                if cs is not None:
                    conv_states[idx] = cs.detach().to(device="cpu", copy=True)
                if rs is not None:
                    recurrent_states[idx] = rs.detach().to(device="cpu", dtype=torch.float32, copy=True)
            else:
                if idx < len(layers):
                    k_src = getattr(layers[idx], "keys", None)
                    v_src = getattr(layers[idx], "values", None)
                    if k_src is not None and v_src is not None and k_src.numel() > 0:
                        keys[idx] = k_src.detach().to(device="cpu", copy=True)
                        values[idx] = v_src.detach().to(device="cpu", copy=True)
        return _PrefixSnapshot(
            token_ids=tuple(int(t) for t in token_ids),
            keys=keys,
            values=values,
            conv_states=conv_states,
            recurrent_states=recurrent_states,
            router_states=self._capture_router_states_cpu(prefer_fast=prefer_fast_router),
            has_vision=bool(has_vision),
        )

    def _snapshot_from_static_cache(
        self,
        static_cache: StaticHybridCache,
        token_ids: Sequence[int],
        *,
        has_vision: bool = False,
    ) -> _PrefixSnapshot:
        n_tok = len(token_ids)
        keys: dict[int, torch.Tensor] = {}
        values: dict[int, torch.Tensor] = {}
        conv_states: dict[int, torch.Tensor] = {}
        recurrent_states: dict[int, torch.Tensor] = {}
        for idx, ltype in enumerate(static_cache.layer_types):
            if ltype == "linear_attention":
                if static_cache.conv_states[idx] is not None:
                    conv_states[idx] = static_cache.conv_states[idx].detach().to(device="cpu", copy=True)
                if static_cache.recurrent_states[idx] is not None:
                    recurrent_states[idx] = static_cache.recurrent_states[idx].detach().to(device="cpu", dtype=torch.float32, copy=True)
            else:
                if n_tok > 0 and static_cache.key_cache[idx] is not None and static_cache.value_cache[idx] is not None:
                    keys[idx] = static_cache.key_cache[idx][:, :, :n_tok, :].detach().to(device="cpu", copy=True)
                    values[idx] = static_cache.value_cache[idx][:, :, :n_tok, :].detach().to(device="cpu", copy=True)
        return _PrefixSnapshot(
            token_ids=tuple(int(t) for t in token_ids),
            keys=keys,
            values=values,
            conv_states=conv_states,
            recurrent_states=recurrent_states,
            router_states=self._capture_router_states_cpu(prefer_fast=True),
            has_vision=bool(has_vision),
        )

    def _build_dynamic_cache_from_snapshot(self, snap: _PrefixSnapshot) -> DynamicCache:
        """Rehydrate a `transformers` `DynamicCache` + all FP32 router states cleanly on GPU for bit-exact delta-prefill."""
        dyn = DynamicCache(config=self.text_config)
        ltypes = list(getattr(self.text_config, "layer_types", ["full_attention"] * int(self.text_config.num_hidden_layers)))
        k_size = int(getattr(self.text_config, "linear_conv_kernel_dim", 4))
        for idx, ltype in enumerate(ltypes):
            layer_cache = dyn.layers[idx]
            if ltype == "linear_attention":
                if idx in snap.conv_states:
                    cs = snap.conv_states[idx].to(device=self.device, dtype=self.dtype).contiguous()
                    layer_cache.device = self.device
                    layer_cache.dtype = self.dtype
                    layer_cache.conv_kernel_size[0] = k_size
                    layer_cache.conv_states[0] = cs
                    layer_cache.is_conv_states_initialized[0] = True
                    layer_cache.has_previous_state[0] = True
                if idx in snap.recurrent_states:
                    rs = snap.recurrent_states[idx].to(device=self.device, dtype=torch.float32).contiguous()
                    layer_cache.recurrent_states[0] = rs
                    layer_cache.is_recurrent_states_initialized[0] = True
            else:
                if idx in snap.keys and idx in snap.values:
                    k_t = snap.keys[idx].to(device=self.device, dtype=self.dtype).contiguous()
                    v_t = snap.values[idx].to(device=self.device, dtype=self.dtype).contiguous()
                    layer_cache.device = self.device
                    layer_cache.dtype = self.dtype
                    layer_cache.keys = k_t
                    layer_cache.values = v_t
                    layer_cache.is_initialized = True

        # Restore BOTH `_ema_state` (for D > 1 delta-prefill) AND `_fast_state` (for D == 1 delta-prefill!)
        for lid in self.moe_indices:
            mlp = self.core.layers[lid].mlp
            r_vec = snap.router_states.get(lid)
            if r_vec is None:
                continue
            mlp._ema_state.clear()
            for i in range(len(mlp.routers)):
                s_val = r_vec[i : i + 1].to(device=self.device, dtype=torch.float32)
                mlp._ema_state[i] = s_val.clone()
                if getattr(mlp, "_fast_packed_ready", False) and getattr(mlp, "_fast_state", None) is not None:
                    mlp._fast_state[0, i].copy_(s_val[0])
            if hasattr(mlp, "_reset_gpu_telemetry"):
                mlp._reset_gpu_telemetry()
        return dyn

    def _find_best_prefix_snapshot(self, prompt_ids_list: list[int], *, has_vision: bool) -> _PrefixSnapshot | None:
        """Pick the longest exact-prefix CPU snapshot strictly shorter than `prompt_ids_list` (text-only safe)."""
        if has_vision or not self._prefix_snapshots:
            return None
        plen = len(prompt_ids_list)
        best: _PrefixSnapshot | None = None
        best_len = 0
        for snap in self._prefix_snapshots.values():
            if snap.has_vision:
                continue
            slen = len(snap.token_ids)
            if slen < 4 or slen >= plen or slen <= best_len:
                continue
            if tuple(prompt_ids_list[:slen]) == snap.token_ids:
                best = snap
                best_len = slen
        return best

    def _run_model_prefill_chunk(
        self,
        chunk_kwargs: dict[str, Any],
        prefill_cache: DynamicCache,
    ) -> torch.Tensor:
        kw = {**chunk_kwargs, "cache": prefill_cache, "use_cache": True, "logits_to_keep": 1}
        try:
            out = self.model(**kw)
        except (TypeError, ValueError):
            kw["past_key_values"] = kw.pop("cache")
            out = self.model(**kw)
        logits_last = out.logits[:, -1, :]
        del out
        return logits_last

    @property
    def cuda_graph_active(self) -> bool:
        return self._graph_bundle is not None

    @property
    def backend_label(self) -> str:
        if self._graph_bundle is not None:
            cap = self._cache.max_cache_len if self._cache is not None else 0
            return f"piecewise_cuda_graph(cap={cap}, max={self.max_cache_cap})"
        reason = self._graph_disabled_reason or "eager_fast"
        return f"eager_fast_decode({reason})"

    @property
    def active_cache_cap(self) -> int:
        return int(self._cache.max_cache_len) if self._cache is not None else 0

    def _release_static_cache(self) -> None:
        self._graph_bundle = None
        self._cache = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _ensure_cache(self, required_len: int) -> StaticHybridCache | None:
        if int(required_len) > self.max_cache_cap:
            self._release_static_cache()
            return None
        bucket = _select_cache_bucket(required_len, max_cap=self.max_cache_cap)
        if self._cache is not None and self._cache.max_cache_len >= bucket:
            return self._cache
        # Release prior graph bundle cleanly before reallocating larger bucket
        self._release_static_cache()
        try:
            self._cache = StaticHybridCache(
                self.text_config,
                max_cache_len=bucket,
                device=self.device,
                dtype=self.dtype,
            )
            return self._cache
        except torch.OutOfMemoryError:
            self._release_static_cache()
            return None

    def _ensure_graph_bundle(self, cache: StaticHybridCache | None) -> _PiecewiseGraphBundle | None:
        if cache is None or not self._can_use_cuda_graph:
            return None
        if self._graph_bundle is not None and self._graph_bundle.cache is cache:
            return self._graph_bundle
        try:
            self._graph_bundle = _PiecewiseGraphBundle(
                self.model,
                cache,
                first_moe_idx=self.first_moe_idx,
                moe_indices=self.moe_indices,
            )
            return self._graph_bundle
        except torch.OutOfMemoryError as exc:
            # Keep `_can_use_cuda_graph = True` so normal shorter requests recover CUDA Graphs cleanly!
            self._graph_bundle = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            print(
                f"[ToxSB-FastDecode] CUDA Graph capture OOM at cap={cache.max_cache_len}; using eager decode for this turn: {exc}",
                flush=True,
            )
            return None
        except Exception as exc:
            self._can_use_cuda_graph = False
            self._graph_bundle = None
            self._graph_disabled_reason = f"capture_fallback:{type(exc).__name__}"
            print(f"[ToxSB-FastDecode] CUDA Graph capture fell back to eager fast decode: {exc}", flush=True)
            return None

    def warmup(self, *, warm_delta_prefill: bool = True) -> None:
        """Warm prefill + delta-prefill kernels FIRST (initializes cuBLAS/Triton handles), then capture CUDA Graphs."""
        if warm_delta_prefill and self.device.type == "cuda":
            saved_can_graph = self._can_use_cuda_graph
            self._can_use_cuda_graph = False
            try:
                # Step 1: tiny cold prefill (8 tokens) -> warms initial prefill kernels & captures `prompt` snapshot
                ids1 = torch.full((1, 8), 1, device=self.device, dtype=torch.long)
                mask1 = torch.ones_like(ids1)
                self.generate(
                    {"input_ids": ids1, "attention_mask": mask1},
                    max_new_tokens=2,
                    do_sample=False,
                    use_prefix_cache=True,
                )
                # Step 2: tiny delta prefill (8 cached + 4 new tokens) -> warms incremental `initial_state!=None` kernels!
                ids2 = torch.full((1, 12), 1, device=self.device, dtype=torch.long)
                mask2 = torch.ones_like(ids2)
                self.generate(
                    {"input_ids": ids2, "attention_mask": mask2},
                    max_new_tokens=2,
                    do_sample=False,
                    use_prefix_cache=True,
                )
            finally:
                self._can_use_cuda_graph = saved_can_graph
                # Never pollute user's live prefix cache or router state with dummy warmup tokens
                self.reset_prefix_cache()
                if self._cache is not None:
                    self._cache.reset()
                if hasattr(self.model, "reset_toxsb_router_states"):
                    self.model.reset_toxsb_router_states(active=False)
                torch.cuda.empty_cache()

        if self._cache is not None and self._can_use_cuda_graph:
            self._ensure_graph_bundle(self._cache)
            if hasattr(self.model, "reset_toxsb_router_states"):
                self.model.reset_toxsb_router_states(active=False)

    def _build_dynamic_cache_from_cpu_state(
        self,
        *,
        backup_k: list[torch.Tensor | None],
        backup_v: list[torch.Tensor | None],
        backup_c: list[torch.Tensor | None],
        backup_r: list[torch.Tensor | None],
        layer_types: list[str],
    ) -> DynamicCache:
        """Rehydrate a GPU `DynamicCache` from CPU-staged live states for OOM/overflow-safe eager continuation."""
        dyn = DynamicCache(config=self.text_config)
        k_size = int(getattr(self.text_config, "linear_conv_kernel_dim", 4))
        for idx, ltype in enumerate(layer_types):
            layer_cache = dyn.layers[idx]
            if ltype == "linear_attention":
                if backup_c[idx] is not None:
                    layer_cache.device = self.device
                    layer_cache.dtype = self.dtype
                    layer_cache.conv_kernel_size[0] = k_size
                    layer_cache.conv_states[0] = backup_c[idx].to(device=self.device, dtype=self.dtype).contiguous()
                    layer_cache.is_conv_states_initialized[0] = True
                    layer_cache.has_previous_state[0] = True
                if backup_r[idx] is not None:
                    layer_cache.recurrent_states[0] = backup_r[idx].to(device=self.device, dtype=torch.float32).contiguous()
                    layer_cache.is_recurrent_states_initialized[0] = True
            else:
                if backup_k[idx] is not None and backup_v[idx] is not None:
                    layer_cache.device = self.device
                    layer_cache.dtype = self.dtype
                    layer_cache.keys = backup_k[idx].to(device=self.device, dtype=self.dtype).contiguous()
                    layer_cache.values = backup_v[idx].to(device=self.device, dtype=self.dtype).contiguous()
                    layer_cache.is_initialized = True
        return dyn

    def _grow_cache_mid_decode(
        self,
        old_cache: StaticHybridCache,
        valid_len: int,
        required_len: int,
    ) -> tuple[StaticHybridCache | None, _PiecewiseGraphBundle | None, DynamicCache | None]:
        """Seamlessly expand `StaticHybridCache` mid-decode via CPU staging (0 MB duplicate GPU spike!).

        If `required_len` exceeds `max_cache_cap` or GPU allocation hits OOM, falls back cleanly to a
        live `DynamicCache` without dropping the generation or resetting router states.
        """
        vlen = int(valid_len)
        ltypes = list(old_cache.layer_types)

        # Stage live KV + linear states on CPU first so we NEVER hold two static caches on GPU at once!
        backup_k = [t[:, :, :vlen, :].detach().to(device="cpu", copy=True) if (t is not None and vlen > 0) else None for t in old_cache.key_cache]
        backup_v = [t[:, :, :vlen, :].detach().to(device="cpu", copy=True) if (t is not None and vlen > 0) else None for t in old_cache.value_cache]
        backup_c = [t.detach().to(device="cpu", copy=True) if t is not None else None for t in old_cache.conv_states]
        backup_r = [t.detach().to(device="cpu", dtype=torch.float32, copy=True) if t is not None else None for t in old_cache.recurrent_states]

        saved_fast_states: dict[int, torch.Tensor] = {}
        saved_telemetry: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for lid in self.moe_indices:
            mlp = self.core.layers[lid].mlp
            if hasattr(mlp, "_fast_state") and mlp._fast_state is not None:
                saved_fast_states[lid] = mlp._fast_state.detach().to(device="cpu", copy=True)
            if hasattr(mlp, "_gpu_active_sum") and mlp._gpu_active_sum is not None:
                saved_telemetry[lid] = (
                    mlp._gpu_active_sum.detach().to(device="cpu", copy=True),
                    mlp._gpu_dec_sum.detach().to(device="cpu", copy=True),
                    mlp._gpu_steps.detach().to(device="cpu", copy=True),
                )

        # Free old static cache + graph bundle BEFORE allocating larger bucket
        self._graph_bundle = None
        self._cache = None
        del old_cache
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        def _restore_router_states() -> None:
            for lid, st in saved_fast_states.items():
                mlp = self.core.layers[lid].mlp
                if getattr(mlp, "_fast_state", None) is not None:
                    mlp._fast_state.copy_(st.to(device=self.device, dtype=torch.float32))
                for ei in range(len(mlp.routers)):
                    mlp._ema_state[ei] = st[0, ei : ei + 1].to(device=self.device, dtype=torch.float32).clone()
            for lid, (a_s, d_s, steps_t) in saved_telemetry.items():
                mlp = self.core.layers[lid].mlp
                mlp._gpu_active_sum.copy_(a_s.to(device=self.device))
                mlp._gpu_dec_sum.copy_(d_s.to(device=self.device))
                mlp._gpu_steps.copy_(steps_t.to(device=self.device))

        if int(required_len) > self.max_cache_cap:
            dyn = self._build_dynamic_cache_from_cpu_state(
                backup_k=backup_k, backup_v=backup_v, backup_c=backup_c, backup_r=backup_r, layer_types=ltypes
            )
            _restore_router_states()
            return None, None, dyn

        bucket = _select_cache_bucket(required_len, max_cap=self.max_cache_cap)
        try:
            new_cache = StaticHybridCache(
                self.text_config,
                max_cache_len=bucket,
                device=self.device,
                dtype=self.dtype,
            )
        except torch.OutOfMemoryError:
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            dyn = self._build_dynamic_cache_from_cpu_state(
                backup_k=backup_k, backup_v=backup_v, backup_c=backup_c, backup_r=backup_r, layer_types=ltypes
            )
            _restore_router_states()
            return None, None, dyn

        self._cache = new_cache
        gb = self._ensure_graph_bundle(new_cache) if self._can_use_cuda_graph else None

        # Restore live KV + linear + router states cleanly after optional graph capture warmup
        new_cache.attn_mask_gpu.fill_(float("-inf"))
        if vlen > 0:
            new_cache.attn_mask_gpu[:, :, :, :vlen].zero_()
        new_cache._cur_seq_len = vlen
        for idx, ltype in enumerate(new_cache.layer_types):
            if ltype == "linear_attention":
                if backup_c[idx] is not None and new_cache.conv_states[idx] is not None:
                    new_cache.conv_states[idx].copy_(backup_c[idx].to(device=self.device, dtype=self.dtype))
                if backup_r[idx] is not None and new_cache.recurrent_states[idx] is not None:
                    new_cache.recurrent_states[idx].copy_(backup_r[idx].to(device=self.device, dtype=torch.float32))
            else:
                if vlen > 0 and backup_k[idx] is not None and new_cache.key_cache[idx] is not None:
                    new_cache.key_cache[idx][:, :, :vlen, :].copy_(backup_k[idx].to(device=self.device, dtype=self.dtype))
                    new_cache.value_cache[idx][:, :, :vlen, :].copy_(backup_v[idx].to(device=self.device, dtype=self.dtype))
        _restore_router_states()
        return new_cache, gb, None

    def _eager_dynamic_decode_step(
        self,
        token_id: int,
        cache_pos: int,
        rope_pos: int,
        dyn_cache: DynamicCache,
    ) -> torch.Tensor:
        """Exact single-token eager fast decode step on `DynamicCache` (overflow / >cap fallback, 0 crash!)."""
        tok_t = torch.tensor([[int(token_id)]], device=self.device, dtype=torch.long)
        pos_3d = torch.full((3, 1, 1), int(rope_pos), device=self.device, dtype=torch.long)
        cache_pos_t = torch.tensor([int(cache_pos)], device=self.device, dtype=torch.long)

        h = self.core.embed_tokens(tok_t)
        pos_emb = self.core.rotary_emb(h, pos_3d)
        for layer in self.core.layers:
            h = layer(
                h,
                position_embeddings=pos_emb,
                attention_mask=None,
                cache=dyn_cache,
                cache_position=cache_pos_t,
                use_cache=True,
            )
        h = self.core.norm(h)
        return self.model.lm_head(h)[:, 0, :]

    def _run_prefill_span_chunked(
        self,
        input_ids: torch.Tensor,
        full_attn_mask: torch.Tensor | None,
        start_pos: int,
        end_pos: int,
        prefill_cache: DynamicCache,
    ) -> tuple[torch.Tensor, int, bool]:
        """Run text prefill over `[start_pos : end_pos)` in `self.prefill_chunk_size` chunks (caps peak activation VRAM!)."""
        cur = int(start_pos)
        stop = int(end_pos)
        step = int(self.prefill_chunk_size)
        last_logits: torch.Tensor | None = None
        last_len = 0
        used_fast_last = False

        while cur < stop:
            rem = stop - cur
            # Avoid creating a degenerate 1-token trailing sub-chunk when splitting a large span
            if rem > step and (rem - step) == 1 and step >= 4:
                nxt = cur + step - 1
            else:
                nxt = min(stop, cur + step)
            sub_len = nxt - cur
            chunk_kw: dict[str, Any] = {"input_ids": input_ids[:, cur:nxt]}
            if full_attn_mask is not None:
                chunk_kw["attention_mask"] = full_attn_mask[:, :nxt]
            if cur > 0:
                chunk_kw["cache_position"] = torch.arange(cur, nxt, device=self.device, dtype=torch.long)
            last_logits = self._run_model_prefill_chunk(chunk_kw, prefill_cache)
            used_fast_last = (cur > 0) and (sub_len == 1)
            if used_fast_last:
                for lid in self.moe_indices:
                    mlp = self.core.layers[lid].mlp
                    if getattr(mlp, "_fast_packed_ready", False) and mlp._fast_state is not None:
                        for ei in range(len(mlp.routers)):
                            mlp._ema_state[ei] = mlp._fast_state[0, ei : ei + 1].detach().clone()
            last_len = sub_len
            cur = nxt

        assert last_logits is not None
        return last_logits, last_len, used_fast_last

    def _eager_decode_step(
        self,
        token_id: int,
        cache_pos: int,
        rope_pos: int,
        cache: StaticHybridCache,
    ) -> torch.Tensor:
        """Exact single-token eager fast decode step on `StaticHybridCache` (zero HF `generate()` overhead!)."""
        tok_t = torch.tensor([[int(token_id)]], device=self.device, dtype=torch.long)
        pos_3d = torch.full((3, 1, 1), int(rope_pos), device=self.device, dtype=torch.long)
        cache.set_step_position(int(cache_pos))

        h = self.core.embed_tokens(tok_t)
        pos_emb = self.core.rotary_emb(h, pos_3d)
        for i, layer in enumerate(self.core.layers):
            amask = None if cache.layer_types[i] == "linear_attention" else cache.attn_mask_gpu
            h = layer(
                h,
                position_embeddings=pos_emb,
                attention_mask=amask,
                cache=cache,
                use_cache=True,
            )
        h = self.core.norm(h)
        return self.model.lm_head(h)[:, 0, :]

    def generate(
        self,
        model_inputs: dict[str, torch.Tensor],
        *,
        max_new_tokens: int = 2048,
        eos_token_ids: Sequence[int] = (),
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        do_sample: bool | None = None,
        stop_sequences: Sequence[str] | None = None,
        thinking_budget_ctrl: ZeroSyncThinkingBudgetController | None = None,
        stop_event: threading.Event | None = None,
        on_text_chunk: Callable[[str], None] | None = None,
        system_prefix_len: int | None = None,
        prompt_prefix_len: int | None = None,
        use_prefix_cache: bool = True,
    ) -> FastDecodeResult:
        """Run prefill (with bit-exact prefix cache) + fast autoregressive decode for `bsz=1`."""
        t0 = time.perf_counter()
        input_ids = model_inputs["input_ids"]
        if input_ids.ndim != 2 or int(input_ids.shape[0]) != 1:
            raise ValueError(f"ToxSBFastDecoder supports bsz=1, got shape {tuple(input_ids.shape)}")

        prompt_len = int(input_ids.shape[1])
        max_new = max(1, int(max_new_tokens))
        # Use existing static bucket unless prompt + headroom exceeds it; if prompt exceeds `max_cache_cap`
        # (or static allocation OOMs), gracefully serve via chunked DynamicCache eager decode (ZERO crash!).
        if prompt_len > self.max_cache_cap:
            self._release_static_cache()
            cache: StaticHybridCache | None = None
            graph_bundle: _PiecewiseGraphBundle | None = None
        else:
            headroom = min(max_new, 512) + 2
            cur_cap = self._cache.max_cache_len if self._cache is not None else self.default_cache_len
            initial_needed = min(self.max_cache_cap, max(prompt_len + headroom, cur_cap))
            if prompt_len > initial_needed:
                initial_needed = prompt_len
            cache = self._ensure_cache(initial_needed)
            graph_bundle = self._ensure_graph_bundle(cache)

        eos_set = {int(x) for x in eos_token_ids}
        if not eos_set and getattr(self.tokenizer, "eos_token_id", None) is not None:
            eos_set.add(int(self.tokenizer.eos_token_id))
        stops = [str(s) for s in (stop_sequences or []) if s]
        max_stop_len = max((len(s) for s in stops), default=0)

        eff_do_sample = (float(temperature) > 1e-4) if do_sample is None else bool(do_sample)
        has_vision_input = bool(model_inputs.get("pixel_values") is not None or model_inputs.get("image_grid_thw") is not None)
        prompt_ids_list = [int(x) for x in input_ids[0].detach().cpu().tolist()] if (use_prefix_cache and not has_vision_input) else []

        # Reset M-RoPE cached deltas & router states cleanly before prefill (in-place: preserves captured graph ptrs!)
        inner_model = getattr(self.model, "model", None)
        if inner_model is not None and hasattr(inner_model, "rope_deltas"):
            inner_model.rope_deltas = None
        if hasattr(self.model, "reset_toxsb_router_states"):
            self.model.reset_toxsb_router_states(active=True)

        self.model.eval()
        cached_prompt_tokens = 0
        matched_snap = self._find_best_prefix_snapshot(prompt_ids_list, has_vision=has_vision_input) if use_prefix_cache else None

        # ---- 1. Exact Prefill / Delta-Prefill (with Bit-Exact Prefix Snapshots!) ----
        with torch.inference_mode():
            if matched_snap is not None:
                cached_prompt_tokens = len(matched_snap.token_ids)
                prefill_cache = self._build_dynamic_cache_from_snapshot(matched_snap)
                if hasattr(self.model, "_state_session_prefilled"):
                    self.model._state_session_prefilled = True
                cur_pos = cached_prompt_tokens
            else:
                prefill_cache = DynamicCache(config=self.text_config)
                cur_pos = 0

            used_fast_tail = False
            if has_vision_input:
                # Multimodal prefill runs as one pass so M-RoPE `rope_deltas` are exact
                first_logits = self._run_model_prefill_chunk(model_inputs, prefill_cache)
                last_chunk_len = prompt_len
            else:
                # Build ordered split checkpoints strictly within `(cur_pos, prompt_len)` so we capture
                # reusable `system` and `prompt` snapshots in-stride with ZERO extra compute!
                split_points: list[tuple[int, str]] = []
                if use_prefix_cache and system_prefix_len is not None:
                    sp = int(system_prefix_len)
                    if max(cur_pos, 4) <= sp < prompt_len and sp > cur_pos:
                        # Only split if system snapshot doesn't already match this exact prefix
                        cur_sys = self._prefix_snapshots.get("system")
                        if cur_sys is None or cur_sys.token_ids != tuple(prompt_ids_list[:sp]):
                            split_points.append((sp, "system"))
                if use_prefix_cache and prompt_prefix_len is not None:
                    pp = int(prompt_prefix_len)
                    if max(cur_pos, 4) <= pp < prompt_len and pp > cur_pos:
                        if not any(pt == pp for pt, _ in split_points):
                            split_points.append((pp, "prompt"))
                split_points.sort(key=lambda x: x[0])

                first_logits = None
                last_chunk_len = 0
                used_fast_tail = False
                full_attn_mask = model_inputs.get("attention_mask")
                for end_pos, snap_name in split_points:
                    first_logits, last_chunk_len, used_fast = self._run_prefill_span_chunked(
                        input_ids,
                        full_attn_mask,
                        cur_pos,
                        end_pos,
                        prefill_cache,
                    )
                    self._prefix_snapshots[snap_name] = self._snapshot_from_dynamic_cache(
                        prefill_cache,
                        prompt_ids_list[:end_pos],
                        prefer_fast_router=used_fast,
                        has_vision=False,
                    )
                    cur_pos = end_pos

                # Final tail chunk `[cur_pos : prompt_len]` (chunked cleanly for 10K-32K+ prompts!)
                first_logits, last_chunk_len, used_fast_tail = self._run_prefill_span_chunked(
                    input_ids,
                    full_attn_mask,
                    cur_pos,
                    prompt_len,
                    prefill_cache,
                )
                if use_prefix_cache and prompt_prefix_len is None and prompt_len >= 4:
                    self._prefix_snapshots["prompt"] = self._snapshot_from_dynamic_cache(
                        prefill_cache,
                        prompt_ids_list,
                        prefer_fast_router=used_fast_tail,
                        has_vision=False,
                    )
                if used_fast_tail:
                    for lid in self.moe_indices:
                        mlp = self.core.layers[lid].mlp
                        if hasattr(mlp, "_reset_gpu_telemetry"):
                            mlp._reset_gpu_telemetry()

            assert first_logits is not None

            # Extract M-RoPE delta (0 for text-only, computed scalar offset for Vision prefill!)
            rope_delta_val = 0
            if inner_model is not None and getattr(inner_model, "rope_deltas", None) is not None:
                rd = inner_model.rope_deltas
                if isinstance(rd, torch.Tensor) and rd.numel() > 0:
                    rope_delta_val = int(rd.reshape(-1)[0].item())

            # Copy prefill state into fixed-address StaticHybridCache when within cap, else keep DynamicCache live!
            dyn_decode_cache: DynamicCache | None = None
            if cache is not None and prompt_len <= cache.max_cache_len:
                cache.load_from_prefill_cache(prefill_cache, prompt_len)
                del prefill_cache
                # Reclaim large-prefill allocator fragmentation before decode to prevent Windows WDDM spillover on 8-10 GB GPUs
                if (
                    self.device.type == "cuda"
                    and prompt_len >= 2048
                    and (torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)) > 400_000_000
                ):
                    torch.cuda.empty_cache()
            else:
                dyn_decode_cache = prefill_cache
                cache = None
                graph_bundle = None

            # Copy prefill FP32 router states into `_fast_state [1, N]` and initialize GPU telemetry
            if hasattr(self.model, "sync_toxsb_fast_states") and not (not has_vision_input and used_fast_tail):
                self.model.sync_toxsb_fast_states()

            # Enable stateful mode on all SnowballMoELayers for eager fallback parity
            if hasattr(self.model, "_iter_snowball_layers"):
                for mlp in self.model._iter_snowball_layers():
                    mlp._ema_session_active = True
                    mlp._ema_step_reset = False
                    mlp._ema_step_valid_mask = None

            t_prefill_end = time.perf_counter()

            # ---- 2. Penalty tracking tensors on GPU (zero allocation per step!) ----
            vocab_size = int(first_logits.shape[-1])
            need_seen = float(repetition_penalty) != 1.0
            need_counts = (float(presence_penalty) != 0.0) or (float(frequency_penalty) != 0.0)
            seen_mask = torch.zeros((vocab_size,), device=self.device, dtype=torch.bool) if need_seen else None
            if seen_mask is not None:
                seen_mask.scatter_(0, input_ids.reshape(-1).clamp(0, vocab_size - 1), True)
            gen_counts = torch.zeros((vocab_size,), device=self.device, dtype=torch.int32) if need_counts else None

            generated_ids: list[int] = []
            inc_dec = _IncrementalTokenDecoder(self.tokenizer)
            pending_stop_buf = ""
            stopped_seq: str | None = None
            hit_max = False
            logits_cur = first_logits

            # ---- 3. Autoregressive Fast Decode Loop ----
            for step_idx in range(max_new):
                if stop_event is not None and stop_event.is_set():
                    break

                # Zero-sync thinking budget override on CPU
                forced_tid: int | None = None
                if thinking_budget_ctrl is not None:
                    last_tid = generated_ids[-1] if generated_ids else None
                    forced_tid = thinking_budget_ctrl.next_forced_token(len(generated_ids), last_tid)

                if forced_tid is not None:
                    next_tid = int(forced_tid)
                    next_t = torch.tensor([next_tid], device=self.device, dtype=torch.long) if (need_seen or need_counts) else None
                else:
                    next_t = sample_next_token_gpu(
                        logits_cur,
                        do_sample=eff_do_sample,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        repetition_penalty=repetition_penalty,
                        presence_penalty=presence_penalty,
                        frequency_penalty=frequency_penalty,
                        seen_mask=seen_mask,
                        gen_counts=gen_counts,
                    )
                    next_tid = int(next_t.item())

                if next_t is not None:
                    clamped_t = next_t.clamp(0, vocab_size - 1)
                    if seen_mask is not None:
                        seen_mask.scatter_(0, clamped_t, True)
                    if gen_counts is not None:
                        gen_counts.scatter_add_(0, clamped_t, torch.ones_like(clamped_t, dtype=torch.int32))

                generated_ids.append(next_tid)

                # Check EOS
                if next_tid in eos_set:
                    break

                # O(1) incremental streaming decode + stop sequence handling
                if on_text_chunk is not None or stops:
                    piece = inc_dec.push(next_tid)
                    if piece:
                        if stops:
                            pending_stop_buf += piece
                            earliest_idx = -1
                            earliest_stop = None
                            for sq in stops:
                                pos = pending_stop_buf.find(sq)
                                if pos != -1 and (earliest_idx == -1 or pos < earliest_idx):
                                    earliest_idx = pos
                                    earliest_stop = sq
                            if earliest_stop is not None:
                                stopped_seq = earliest_stop
                                emit_part = pending_stop_buf[:earliest_idx]
                                pending_stop_buf = ""
                                if on_text_chunk is not None and emit_part:
                                    on_text_chunk(emit_part)
                                break
                            keep_tail = max(0, max_stop_len - 1)
                            if len(pending_stop_buf) > keep_tail:
                                emit_part = pending_stop_buf[: len(pending_stop_buf) - keep_tail]
                                pending_stop_buf = pending_stop_buf[len(pending_stop_buf) - keep_tail :]
                                if on_text_chunk is not None and emit_part:
                                    on_text_chunk(emit_part)
                        elif on_text_chunk is not None:
                            on_text_chunk(piece)

                # Stop before running extra forward on the very last allowed token
                if step_idx + 1 >= max_new:
                    hit_max = True
                    break

                cur_cache_pos = prompt_len + step_idx
                cur_rope_pos = cur_cache_pos + rope_delta_val
                if dyn_decode_cache is not None:
                    logits_cur = self._eager_dynamic_decode_step(next_tid, cur_cache_pos, cur_rope_pos, dyn_decode_cache)
                else:
                    assert cache is not None
                    if cur_cache_pos >= cache.max_cache_len:
                        cache, graph_bundle, dyn_decode_cache = self._grow_cache_mid_decode(
                            cache, cur_cache_pos, cur_cache_pos + 1024
                        )
                    if dyn_decode_cache is not None:
                        logits_cur = self._eager_dynamic_decode_step(next_tid, cur_cache_pos, cur_rope_pos, dyn_decode_cache)
                    elif graph_bundle is not None:
                        logits_cur = graph_bundle.step(next_tid, cur_cache_pos, cur_rope_pos)
                    else:
                        assert cache is not None
                        logits_cur = self._eager_decode_step(next_tid, cur_cache_pos, cur_rope_pos, cache)

            # Flush any trailing multi-byte UTF-8 or stop-sequence holdback buffer
            if stopped_seq is None:
                rem = inc_dec.flush()
                if stops:
                    pending_stop_buf += rem
                    if on_text_chunk is not None and pending_stop_buf:
                        on_text_chunk(pending_stop_buf)
                    pending_stop_buf = ""
                elif on_text_chunk is not None and rem:
                    on_text_chunk(rem)

            # Build exact final string (strip matched stop sequence if triggered)
            if stopped_seq is not None:
                raw_full = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
                s_idx = raw_full.find(stopped_seq)
                full_text = raw_full[:s_idx] if s_idx != -1 else raw_full
            else:
                full_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)

            # Save exact `turn_end` snapshot for multi-turn agent loops (`prompt_ids + generated_ids[:-1]`,
            # matching the EXACT tokens fed into cache + FP32 router `_fast_state`!)
            if use_prefix_cache and (not has_vision_input) and len(generated_ids) >= 2:
                fed_ids = prompt_ids_list + [int(x) for x in generated_ids[:-1]]
                if cache is not None and len(fed_ids) == cache.get_seq_length():
                    self._prefix_snapshots["turn_end"] = self._snapshot_from_static_cache(
                        cache,
                        fed_ids,
                        has_vision=False,
                    )
                elif dyn_decode_cache is not None:
                    self._prefix_snapshots["turn_end"] = self._snapshot_from_dynamic_cache(
                        dyn_decode_cache,
                        fed_ids,
                        prefer_fast_router=True,
                        has_vision=False,
                    )

        t_end = time.perf_counter()
        if hasattr(self.model, "_iter_snowball_layers"):
            for mlp in self.model._iter_snowball_layers():
                mlp._ema_session_active = False
        if inner_model is not None and hasattr(inner_model, "rope_deltas"):
            inner_model.rope_deltas = None

        return FastDecodeResult(
            generated_ids=generated_ids,
            text=full_text,
            prompt_tokens=prompt_len,
            cached_prompt_tokens=cached_prompt_tokens,
            completion_tokens=len(generated_ids),
            hit_max_tokens=hit_max,
            stopped_by_sequence=stopped_seq,
            thinking_forced_close=bool(thinking_budget_ctrl.forced_close) if thinking_budget_ctrl is not None else False,
            prefill_sec=round(t_prefill_end - t0, 4),
            decode_sec=round(t_end - t_prefill_end, 4),
            total_sec=round(t_end - t0, 4),
            used_cuda_graph=graph_bundle is not None,
        )
