"""Zero-dependency OpenAI-compatible local API server + Web Chat UI for ToxSB Gen 4 v1.0.

Exposes:
  GET  /                       -> Built-in modern Web Chat UI (Vision, streaming <think>, live E0..E3 telemetry)
  GET  /health                 -> Model / GPU / VRAM status
  GET  /v1/models              -> OpenAI models list (`toxsb-gen4`)
  POST /v1/chat/completions    -> OpenAI Chat Completions (SSE streaming, Vision image_url, native XML tool_calls)

Connect directly from Cline, Continue, Roo Code, OpenCode, Open WebUI, or the `openai` Python/JS SDK:
  Base URL: http://127.0.0.1:8000/v1
  API Key:  toxsb-local (any non-empty string)
  Model:    toxsb-gen4
"""

from __future__ import annotations

import argparse
import base64
import hmac
import io
import json
import queue
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import torch
from PIL import Image
from transformers import (
    LogitsProcessor,
    LogitsProcessorList,
    Qwen2VLImageProcessorPil,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from toxsb import quantize as _toxsb_quantize
from toxsb.fast_decode import (
    FastDecodeResult,
    ToxSBFastDecoder,
    ZeroSyncThinkingBudgetController,
)
from toxsb.quantize import QuantMode, load_toxsb_for_inference


def _resolve_device(device: str = "auto") -> str:
    """Resolve `auto` -> `cuda` (NVIDIA/ROCm) -> `mps` (Apple Silicon) -> `cpu`."""
    fn = getattr(_toxsb_quantize, "resolve_device", None)
    if callable(fn):
        return str(fn(device))
    req = str(device or "auto").strip().lower()
    if req != "auto":
        return str(device)
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

WEB_DIR = Path(__file__).resolve().parent / "web"

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_XML_FUNC_RE = re.compile(r"<function\s*=\s*([A-Za-z0-9_.-]+)\s*>(.*?)</function>", re.DOTALL | re.IGNORECASE)
_XML_PARAM_RE = re.compile(r"<parameter\s*=\s*([A-Za-z0-9_.-]+)\s*>(.*?)</parameter>", re.DOTALL | re.IGNORECASE)


MAX_TOKENS_HARD_CAP = 32768

EFFORT_THINKING_BUDGETS: dict[str, int | None] = {
    "none": 0,
    "off": 0,
    "low": 512,
    "medium": 2048,
    "high": 6144,
    "max": None,
}


def resolve_effort_and_thinking(req: dict[str, Any]) -> tuple[str, bool, int | None]:
    """Resolve OpenAI `reasoning_effort`, optional `thinking_budget`, and legacy `enable_thinking`.

    Returns `(effort_label, enable_thinking, thinking_budget_tokens)`.
    `thinking_budget_tokens == None` means unlimited thinking (up to `max_tokens`).
    """
    extra_body = req.get("extra_body") if isinstance(req.get("extra_body"), dict) else {}
    reasoning_obj = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}

    raw_effort = req.get("reasoning_effort")
    if raw_effort is None:
        raw_effort = reasoning_obj.get("effort")
    if raw_effort is None:
        raw_effort = extra_body.get("reasoning_effort")

    raw_budget = req.get("thinking_budget")
    if raw_budget is None:
        raw_budget = extra_body.get("thinking_budget")
    explicit_budget: int | None = None
    if raw_budget is not None:
        try:
            explicit_budget = max(0, int(raw_budget))
        except (TypeError, ValueError):
            explicit_budget = None

    has_enable_thinking = ("enable_thinking" in req) or ("enable_thinking" in extra_body)
    enable_thinking_flag = bool(req.get("enable_thinking", extra_body.get("enable_thinking", True)))

    if raw_effort is not None:
        key = str(raw_effort).strip().lower()
        if key in ("none", "off", "disabled", "false", "0"):
            return "none", False, 0
        if key in EFFORT_THINKING_BUDGETS:
            budget = explicit_budget if explicit_budget is not None else EFFORT_THINKING_BUDGETS[key]
            if budget == 0:
                return "none", False, 0
            return key, True, budget

    if has_enable_thinking and not enable_thinking_flag:
        return "none", False, 0

    if explicit_budget is not None:
        if explicit_budget == 0:
            return "none", False, 0
        return "custom", True, explicit_budget

    # Default when caller does not pass `reasoning_effort` or `enable_thinking=False`: full thinking
    return "max", True, None


class ThinkingBudgetLogitsProcessor(LogitsProcessor):
    """Exact token-budget forcing for `<think>...</think>` without modifying prompts or MoE routers.

    When generation starts inside `<think>` and reaches `thinking_budget` tokens without emitting
    `</think>`, smoothly forces `\\n</think>\\n\\n` (or `</think>\\n\\n` if already on a newline)
    so the remaining `max_tokens` budget is guaranteed for the final answer.
    """

    def __init__(
        self,
        *,
        prompt_len: int,
        thinking_budget: int,
        end_think_id: int,
        nl_id: int | None = None,
        dbl_nl_id: int | None = None,
    ) -> None:
        self.prompt_len = int(prompt_len)
        self.thinking_budget = max(1, int(thinking_budget))
        self.end_think_id = int(end_think_id)
        self.nl_id = int(nl_id) if nl_id is not None else None
        self.dbl_nl_id = int(dbl_nl_id) if dbl_nl_id is not None else None
        self._closed: dict[int, bool] = {}
        self._forcing: dict[int, bool] = {}
        self._pending: dict[int, list[int]] = {}
        self.forced_close: bool = False

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        bsz = int(input_ids.shape[0])
        n_gen = int(input_ids.shape[1]) - self.prompt_len
        if n_gen < 0:
            return scores

        for row in range(bsz):
            if self._closed.get(row, False):
                continue

            # Detect natural `</think>` emitted on the previous step
            if n_gen > 0 and not self._forcing.get(row, False):
                last_id = int(input_ids[row, -1].item())
                if last_id == self.end_think_id:
                    self._closed[row] = True
                    continue

            # Trigger forced closing sequence once `thinking_budget` tokens have been spent inside `<think>`
            if not self._forcing.get(row, False) and n_gen >= self.thinking_budget:
                self._forcing[row] = True
                self.forced_close = True
                seq: list[int] = []
                last_id = int(input_ids[row, -1].item()) if n_gen > 0 else -1
                if self.nl_id is not None and last_id not in (self.nl_id, self.dbl_nl_id):
                    seq.append(self.nl_id)
                seq.append(self.end_think_id)
                if self.dbl_nl_id is not None:
                    seq.append(self.dbl_nl_id)
                elif self.nl_id is not None:
                    seq.append(self.nl_id)
                self._pending[row] = seq

            if self._forcing.get(row, False):
                queue = self._pending.get(row)
                if queue:
                    target_id = queue.pop(0)
                    scores[row].fill_(float("-inf"))
                    scores[row, target_id] = 0.0
                    if not queue:
                        self._closed[row] = True
                        self._forcing[row] = False
        return scores


class _EventStoppingCriteria(StoppingCriteria):
    def __init__(self, stop_event: threading.Event) -> None:
        self.stop_event = stop_event

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        return self.stop_event.is_set()


def _strip_single_edge_nl(val: str) -> str:
    if val.startswith("\n"):
        val = val[1:]
    if val.endswith("\n"):
        val = val[:-1]
    return val


def parse_xml_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract Qwen 3.5 native XML `<tool_call>` blocks into OpenAI `tool_calls` JSON format."""
    tool_calls: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    for m in _TOOL_CALL_RE.finditer(text):
        body = m.group(1).strip()
        fm = _XML_FUNC_RE.search(body)
        if fm is not None:
            fname = fm.group(1).strip()
            inner = fm.group(2)
            args: dict[str, Any] = {}
            for pm in _XML_PARAM_RE.finditer(inner):
                pkey = pm.group(1).strip()
                pval = _strip_single_edge_nl(pm.group(2))
                try:
                    if pval.strip() in ("true", "false", "null") or (pval.strip().startswith(("{", "[")) and pval.strip().endswith(("}", "]"))):
                        args[pkey] = json.loads(pval.strip())
                    else:
                        args[pkey] = pval
                except Exception:
                    args[pkey] = pval
            tool_calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": fname, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            )
            spans.append(m.span())
        else:
            # JSON fallback inside <tool_call>
            try:
                obj = json.loads(body)
                if isinstance(obj, dict) and "name" in obj:
                    a = obj.get("arguments", {})
                    tool_calls.append(
                        {
                            "id": f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {
                                "name": str(obj["name"]),
                                "arguments": json.dumps(a, ensure_ascii=False) if not isinstance(a, str) else a,
                            },
                        }
                    )
                    spans.append(m.span())
            except Exception:
                pass
    if not spans:
        return text, []
    # Remove matched tool_call blocks from visible content
    out_parts: list[str] = []
    cur = 0
    for s, e in spans:
        out_parts.append(text[cur:s])
        cur = e
    out_parts.append(text[cur:])
    return "".join(out_parts).strip(), tool_calls


def _decode_image_url(url_or_data: str) -> Image.Image:
    s = str(url_or_data or "").strip()
    if s.startswith("data:"):
        _, b64_part = s.split(",", 1)
        raw = base64.b64decode(b64_part)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    p = Path(s)
    if p.is_file():
        return Image.open(p).convert("RGB")
    raise ValueError("Unsupported image_url (expected data:image/...;base64,... or local file path).")


def _load_image_processor(model_dir: str) -> Qwen2VLImageProcessorPil:
    try:
        proc = Qwen2VLImageProcessorPil.from_pretrained(model_dir)
    except Exception:
        proc = Qwen2VLImageProcessorPil(
            patch_size=16,
            merge_size=2,
            temporal_patch_size=2,
            do_resize=True,
            do_rescale=True,
            do_normalize=True,
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
        )
    proc.size = {"shortest_edge": 65536, "longest_edge": 524288}
    return proc


def _flatten_text_content(content: Any) -> str:
    """Flatten string or OpenAI list-of-text-blocks content into a single string."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(content)


def _normalize_tool_call_entry(tc: Any) -> dict[str, Any] | None:
    """Normalize an OpenAI `tool_calls` item so `function.arguments` is ALWAYS a `dict` for `chat_template.jinja`."""
    if not isinstance(tc, dict):
        return None
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    fname = str(fn.get("name") or "").strip()
    if not fname:
        return None
    raw_args = fn.get("arguments", {})
    parsed_args: dict[str, Any]
    if isinstance(raw_args, dict):
        parsed_args = raw_args
    elif isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            parsed_args = {}
        else:
            try:
                loaded = json.loads(s)
                parsed_args = loaded if isinstance(loaded, dict) else {"value": loaded}
            except Exception:
                parsed_args = {"raw": raw_args}
    elif raw_args is None:
        parsed_args = {}
    else:
        parsed_args = {"value": raw_args}
    return {
        "type": "function",
        "function": {
            "name": fname,
            "arguments": parsed_args,
        },
    }


def normalize_openai_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    """Normalize OpenAI/OpenCode/Hermes/Cline `messages` for Qwen3.5 `chat_template.jinja`.

    Handles:
    - `role == "developer"` mapped to `"system"`, merging multiple system/developer messages into index 0.
    - `assistant` messages preserving `tool_calls` (decoding JSON-string `arguments` -> `dict`) and `reasoning_content`.
    - `tool` messages supporting both plain `str` and list-of-text-parts content.
    - Multimodal `image_url` content blocks extracted cleanly into `pil_images`.
    """
    system_parts: list[str] = []
    body_msgs: list[dict[str, Any]] = []
    pil_images: list[Image.Image] = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).strip().lower()
        content = msg.get("content", "")

        if role in ("system", "developer"):
            txt = _flatten_text_content(content).strip()
            if txt:
                system_parts.append(txt)
            continue

        if role == "tool":
            body_msgs.append({"role": "tool", "content": _flatten_text_content(content)})
            continue

        if role == "assistant":
            out_msg: dict[str, Any] = {"role": "assistant", "content": _flatten_text_content(content)}
            if isinstance(msg.get("reasoning_content"), str):
                out_msg["reasoning_content"] = msg["reasoning_content"]
            raw_tcs = msg.get("tool_calls")
            if isinstance(raw_tcs, list) and raw_tcs:
                norm_tcs = [ntc for item in raw_tcs if (ntc := _normalize_tool_call_entry(item)) is not None]
                if norm_tcs:
                    out_msg["tool_calls"] = norm_tcs
            body_msgs.append(out_msg)
            continue

        # Default user (or other chat role) with optional multimodal image_url items
        if isinstance(content, list):
            parts_out: list[dict[str, Any]] = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                itype = item.get("type")
                if itype == "text":
                    parts_out.append({"type": "text", "text": str(item.get("text", ""))})
                elif itype == "image_url":
                    url_obj = item.get("image_url") or {}
                    url_str = url_obj.get("url", "") if isinstance(url_obj, dict) else str(url_obj)
                    pil_images.append(_decode_image_url(url_str))
                    parts_out.append({"type": "image", "image": f"image_{len(pil_images)}.png"})
            body_msgs.append({"role": role, "content": parts_out})
        else:
            body_msgs.append({"role": role, "content": _flatten_text_content(content)})

    norm_msgs: list[dict[str, Any]] = []
    if system_parts:
        norm_msgs.append({"role": "system", "content": "\n\n".join(system_parts)})
    norm_msgs.extend(body_msgs)
    return norm_msgs, pil_images


def compute_prefix_split_lengths(
    tokenizer: Any,
    prompt_text: str,
    full_ids: list[int],
    *,
    starts_inside_think: bool,
) -> tuple[int | None, int | None]:
    """Compute exact BPE-verified `(system_prefix_len, prompt_prefix_len)` split offsets for prefix caching."""
    system_prefix_len: int | None = None
    sys_end_marker = "<|im_end|>\n"
    if prompt_text.startswith("<|im_start|>system\n"):
        idx = prompt_text.find(sys_end_marker)
        if idx != -1:
            sys_text = prompt_text[: idx + len(sys_end_marker)]
            sys_ids = tokenizer.encode(sys_text, add_special_tokens=False)
            if 4 <= len(sys_ids) < len(full_ids) and full_ids[: len(sys_ids)] == sys_ids:
                system_prefix_len = len(sys_ids)

    prompt_prefix_len: int | None = None
    think_suffix = "<think>\n"
    if starts_inside_think and prompt_text.endswith(think_suffix):
        pre_think = prompt_text[: -len(think_suffix)]
        pre_ids = tokenizer.encode(pre_think, add_special_tokens=False)
        if 4 <= len(pre_ids) < len(full_ids) and full_ids[: len(pre_ids)] == pre_ids:
            prompt_prefix_len = len(pre_ids)

    return system_prefix_len, prompt_prefix_len


class ToxSBEngine:
    """Thread-safe high-throughput inference engine wrapping `ToxSB` (`Gen 1..Gen 4`, text-only & Vision)."""

    def __init__(
        self,
        model_dir: str,
        *,
        model_id: str = "toxsb-gen4",
        quant: QuantMode = "auto",
        device: str = "auto",
        quant_vision: bool = False,
        quant_lm_head: bool | None = None,
        use_cuda_graph: bool = True,
        default_cache_len: int | str = "auto",
        max_cache_cap: int | str = "auto",
    ) -> None:
        self.model_dir = str(model_dir)
        self.model_id = str(model_id)
        self.created_at = int(time.time())
        self.lock = threading.Lock()
        resolved_dev = _resolve_device(device)
        self.model, self.tokenizer, self.load_info = load_toxsb_for_inference(
            self.model_dir,
            quant=quant,
            device=resolved_dev,
            quant_vision=quant_vision,
            quant_lm_head=quant_lm_head,
        )
        self.has_vision = bool(getattr(self.model, "has_vision", False))
        self.image_processor = _load_image_processor(self.model_dir) if self.has_vision else None
        self.device = next(self.model.parameters()).device
        self.image_token_id = int(getattr(self.model.config, "image_token_id", 248056))
        self.eos_token_ids = self._collect_stop_ids()
        self.end_think_token_id = self._resolve_single_token_id("</think>")
        self.nl_token_id = self._resolve_single_token_id("\n")
        self.dbl_nl_token_id = self._resolve_single_token_id("\n\n")
        if self.device.type == "cuda" and torch.cuda.is_available():
            dev_idx = self.device.index or 0
            self.gpu_name = torch.cuda.get_device_name(dev_idx)
            self.vram_total_gb = round(torch.cuda.get_device_properties(dev_idx).total_memory / 1e9, 2)
        elif self.device.type == "mps":
            self.gpu_name = "Apple Silicon (MPS)"
            mps_mod = getattr(torch, "mps", None)
            if mps_mod is not None and hasattr(mps_mod, "recommended_max_memory"):
                try:
                    self.vram_total_gb = round(float(mps_mod.recommended_max_memory()) / 1e9, 2)
                except Exception:
                    self.vram_total_gb = 0.0
            else:
                self.vram_total_gb = 0.0
        else:
            self.gpu_name = "CPU"
            self.vram_total_gb = 0.0
        self.fast_decoder = ToxSBFastDecoder(
            self.model,
            self.tokenizer,
            use_cuda_graph=bool(use_cuda_graph),
            default_cache_len=default_cache_len,
            max_cache_cap=max_cache_cap,
        )
        self._warmup()

    def _resolve_single_token_id(self, text: str) -> int | None:
        tid = self.tokenizer.convert_tokens_to_ids(text)
        if isinstance(tid, int) and tid >= 0:
            return int(tid)
        enc = self.tokenizer.encode(text, add_special_tokens=False)
        if isinstance(enc, list) and len(enc) == 1:
            return int(enc[0])
        return None

    def _collect_stop_ids(self) -> list[int]:
        ids: set[int] = set()
        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            ids.add(int(self.tokenizer.eos_token_id))
        for tok_str in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                ids.add(int(tid))
        return sorted(ids)

    def _warmup(self) -> None:
        """Pre-warm kernels, capture Piecewise CUDA Graphs, and warm 2-turn delta-prefill cleanly."""
        t0 = time.perf_counter()
        self.fast_decoder.warmup()
        inp1 = self.tokenizer("Warmup turn one prompt.", return_tensors="pt").to(self.device)
        self.fast_decoder.generate(
            dict(inp1),
            max_new_tokens=2,
            eos_token_ids=self.eos_token_ids,
            do_sample=False,
        )
        # Short 2-turn incremental delta-prefill warmup removes any one-time Turn-2 JIT stall
        inp2_ids = torch.cat(
            [inp1["input_ids"], inp1["input_ids"][:, -1:]],
            dim=1,
        )
        inp2 = {
            "input_ids": inp2_ids,
            "attention_mask": torch.ones_like(inp2_ids, dtype=torch.long, device=self.device),
        }
        self.fast_decoder.generate(
            inp2,
            max_new_tokens=1,
            eos_token_ids=self.eos_token_ids,
            do_sample=False,
        )
        self.fast_decoder.reset_prefix_cache()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        elif self.device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
        self.load_info["warmup_sec"] = round(time.perf_counter() - t0, 2)
        self.load_info["decode_backend"] = self.fast_decoder.backend_label
        print(
            f"[ToxSB] Warmup complete in {self.load_info['warmup_sec']}s "
            f"(backend={self.fast_decoder.backend_label}) — ready to serve!",
            flush=True,
        )

    def health(self) -> dict[str, Any]:
        if self.device.type == "cuda" and torch.cuda.is_available():
            dev_idx = self.device.index or 0
            vram_alloc = round(torch.cuda.memory_allocated(dev_idx) / 1e9, 2)
            vram_res = round(torch.cuda.memory_reserved(dev_idx) / 1e9, 2)
        elif self.device.type == "mps" and hasattr(torch, "mps"):
            vram_alloc = (
                round(float(torch.mps.current_allocated_memory()) / 1e9, 2)
                if hasattr(torch.mps, "current_allocated_memory")
                else 0.0
            )
            vram_res = (
                round(float(torch.mps.driver_allocated_memory()) / 1e9, 2)
                if hasattr(torch.mps, "driver_allocated_memory")
                else 0.0
            )
        else:
            vram_alloc = 0.0
            vram_res = 0.0
        return {
            "status": "ok",
            "model": self.model_id,
            "generation": getattr(self.model.config, "toxsb_generation", "Gen 4 v1.0"),
            "has_vision": self.has_vision,
            "expert_names": list(getattr(self.model.config, "toxsb_expert_names", [])),
            "device": str(self.device),
            "gpu": self.gpu_name,
            "quant_mode": self.load_info.get("mode", "unknown"),
            "decode_backend": self.fast_decoder.backend_label,
            "cuda_graph": self.fast_decoder.cuda_graph_active,
            "active_cache_cap": self.fast_decoder.active_cache_cap,
            "max_cache_cap": self.fast_decoder.max_cache_cap,
            "vram_allocated_gb": vram_alloc,
            "vram_reserved_gb": vram_res,
            "vram_total_gb": self.vram_total_gb,
            "load_info": self.load_info,
        }

    def prepare_inputs(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool = True,
    ) -> tuple[dict[str, torch.Tensor], int, bool, int | None, int | None]:
        """Convert OpenAI `messages` (text + Vision `image_url` + multi-turn `tool_calls`) into Qwen3.5 inputs."""
        norm_msgs, pil_images = normalize_openai_messages(messages)

        template_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": bool(enable_thinking),
        }
        if tools:
            template_kwargs["tools"] = tools

        prompt_text = str(self.tokenizer.apply_chat_template(norm_msgs, **template_kwargs))
        starts_inside_think = prompt_text.rstrip().endswith("<think>")

        model_inputs: dict[str, torch.Tensor] = {}
        if pil_images:
            if not self.has_vision or self.image_processor is None:
                raise ValueError("This loaded ToxSB model is text-only (no vision tower); image_url input is unsupported.")
            proc_out = self.image_processor(images=pil_images, return_tensors="pt")
            pixel_values = proc_out["pixel_values"]
            image_grid_thw = proc_out["image_grid_thw"].to(dtype=torch.long)
            merge_size = int(getattr(self.image_processor, "merge_size", 2))
            placeholder = "<|image_pad|>"
            for i in range(len(pil_images)):
                n_toks = int(image_grid_thw[i].prod().item()) // (merge_size ** 2)
                if placeholder in prompt_text:
                    prompt_text = prompt_text.replace(placeholder, placeholder * n_toks, 1)
                else:
                    # Fallback injection if template didn't emit placeholder
                    prompt_text = f"<|vision_start|>{placeholder * n_toks}<|vision_end|>" + prompt_text
            vis_dtype = getattr(self.fast_decoder, "dtype", torch.bfloat16)
            if not isinstance(vis_dtype, torch.dtype) or not vis_dtype.is_floating_point:
                vis_dtype = torch.bfloat16
            model_inputs["pixel_values"] = pixel_values.to(device=self.device, dtype=vis_dtype)
            model_inputs["image_grid_thw"] = image_grid_thw.to(device=self.device)

        full_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        sys_prefix_len, prompt_prefix_len = (
            (None, None)
            if pil_images
            else compute_prefix_split_lengths(
                self.tokenizer,
                prompt_text,
                full_ids,
                starts_inside_think=starts_inside_think,
            )
        )
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=self.device)
        model_inputs["input_ids"] = input_ids
        model_inputs["attention_mask"] = attention_mask
        if pil_images:
            model_inputs["mm_token_type_ids"] = (input_ids == self.image_token_id).to(dtype=torch.int32, device=self.device)
        return model_inputs, int(input_ids.shape[1]), starts_inside_think, sys_prefix_len, prompt_prefix_len

    def build_thinking_controller(
        self,
        *,
        starts_inside_think: bool,
        max_tokens: int,
        thinking_budget: int | None,
    ) -> tuple[int, ZeroSyncThinkingBudgetController | None]:
        clamped_max = max(1, min(MAX_TOKENS_HARD_CAP, int(max_tokens)))
        effective_budget: int | None = int(thinking_budget) if thinking_budget is not None else None
        if (
            starts_inside_think
            and effective_budget is not None
            and effective_budget > 0
            and self.end_think_token_id is not None
        ):
            if clamped_max >= 64 and effective_budget >= clamped_max - 32:
                answer_reserve = min(max(64, clamped_max // 4), 1024)
                effective_budget = max(16, clamped_max - answer_reserve)
            ctrl = ZeroSyncThinkingBudgetController(
                thinking_budget=effective_budget,
                end_think_id=self.end_think_token_id,
                nl_id=self.nl_token_id,
                dbl_nl_id=self.dbl_nl_token_id,
            )
            return clamped_max, ctrl
        return clamped_max, None

    def build_gen_kwargs(
        self,
        model_inputs: dict[str, torch.Tensor],
        *,
        prompt_tokens: int,
        starts_inside_think: bool,
        max_tokens: int,
        thinking_budget: int | None,
        temperature: float,
        top_p: float,
        top_k: int = 20,
        repetition_penalty: float = 1.0,
        stop_event: threading.Event,
        streamer: TextIteratorStreamer | None = None,
    ) -> tuple[dict[str, Any], int, ThinkingBudgetLogitsProcessor | None]:
        do_sample = float(temperature) > 1e-4
        clamped_max = max(1, min(MAX_TOKENS_HARD_CAP, int(max_tokens)))
        kw: dict[str, Any] = {
            **model_inputs,
            "max_new_tokens": clamped_max,
            "eos_token_id": self.eos_token_ids,
            "pad_token_id": self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.eos_token_ids[0],
            "do_sample": do_sample,
            "use_cache": True,
            "stopping_criteria": StoppingCriteriaList([_EventStoppingCriteria(stop_event)]),
        }
        think_proc: ThinkingBudgetLogitsProcessor | None = None
        effective_budget: int | None = int(thinking_budget) if thinking_budget is not None else None
        if (
            starts_inside_think
            and effective_budget is not None
            and effective_budget > 0
            and self.end_think_token_id is not None
        ):
            if clamped_max >= 64 and effective_budget >= clamped_max - 32:
                answer_reserve = min(max(64, clamped_max // 4), 1024)
                effective_budget = max(16, clamped_max - answer_reserve)
            think_proc = ThinkingBudgetLogitsProcessor(
                prompt_len=prompt_tokens,
                thinking_budget=effective_budget,
                end_think_id=self.end_think_token_id,
                nl_id=self.nl_token_id,
                dbl_nl_id=self.dbl_nl_token_id,
            )
            kw["logits_processor"] = LogitsProcessorList([think_proc])
        if float(repetition_penalty) != 1.0:
            kw["repetition_penalty"] = float(repetition_penalty)
        if do_sample:
            kw["temperature"] = float(temperature)
            kw["top_p"] = float(top_p)
            if int(top_k) > 0:
                kw["top_k"] = int(top_k)
        if streamer is not None:
            kw["streamer"] = streamer
        return kw, clamped_max, think_proc


def _clean_special_tokens(text: str) -> str:
    for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        text = text.replace(tok, "")
    return text


def _split_think_and_answer(raw_text: str, *, starts_inside_think: bool) -> tuple[str, str]:
    s = _clean_special_tokens(raw_text)
    if "</think>" in s:
        think_part, ans_part = s.split("</think>", 1)
        think_part = think_part.replace("<think>", "").strip()
        return think_part, ans_part.lstrip("\n")
    if starts_inside_think:
        return s.replace("<think>", "").strip(), ""
    return "", s


class _StreamThinkSplitter:
    """Incrementally routes streamed chunks into `reasoning_content` vs `content` across `<think>...</think>`."""

    def __init__(self, *, starts_inside_think: bool) -> None:
        self.in_think = bool(starts_inside_think)
        self.buf = ""
        self.full_raw = ""
        self._strip_leading_nl = False

    def feed(self, piece: str) -> list[tuple[str, str]]:
        if not piece:
            return []
        self.full_raw += piece
        cleaned = _clean_special_tokens(piece)
        if not cleaned:
            return []
        self.buf += cleaned
        emitted: list[tuple[str, str]] = []

        while self.buf:
            if self.in_think:
                idx = self.buf.find("</think>")
                if idx != -1:
                    before = self.buf[:idx].replace("<think>", "")
                    if before:
                        emitted.append(("reasoning_content", before))
                    self.buf = self.buf[idx + len("</think>") :]
                    self.in_think = False
                    self._strip_leading_nl = True
                    continue
                # Hold back up to 8 chars in case `</think>` spans chunk boundary
                safe_len = max(0, len(self.buf) - 8)
                if safe_len > 0:
                    chunk = self.buf[:safe_len].replace("<think>", "")
                    self.buf = self.buf[safe_len:]
                    if chunk:
                        emitted.append(("reasoning_content", chunk))
                break
            else:
                if self._strip_leading_nl:
                    self.buf = self.buf.lstrip("\r\n")
                    if not self.buf:
                        break
                    self._strip_leading_nl = False
                idx = self.buf.find("<think>")
                if idx != -1:
                    if idx > 0:
                        emitted.append(("content", self.buf[:idx]))
                    self.buf = self.buf[idx + len("<think>") :]
                    self.in_think = True
                    continue
                safe_len = max(0, len(self.buf) - 7)
                if safe_len > 0:
                    emitted.append(("content", self.buf[:safe_len]))
                    self.buf = self.buf[safe_len:]
                break
        return emitted

    def flush(self) -> list[tuple[str, str]]:
        if not self.buf:
            return []
        if not self.in_think and self._strip_leading_nl:
            self.buf = self.buf.lstrip("\r\n")
            self._strip_leading_nl = False
        rem = self.buf.replace("<think>", "").replace("</think>", "")
        self.buf = ""
        if not rem:
            return []
        return [("reasoning_content" if self.in_think else "content", rem)]


def _partial_tag_suffix_len(text: str, tag_lower: str) -> int:
    """Return length of the longest trailing suffix of `text` that matches a prefix of `tag_lower`."""
    if not text:
        return 0
    low = text.lower()
    max_k = min(len(low), len(tag_lower) - 1)
    for k in range(max_k, 0, -1):
        if tag_lower.startswith(low[-k:]):
            return k
    return 0


class _StreamThinkAndToolSplitter:
    """Incremental SSE splitter for `<think>...</think>` AND `<tool_call>...</tool_call>`.

    Guarantees:
    - Streams `reasoning_content` and visible `content` with minimal/zero latency.
    - Buffers `<tool_call>...</tool_call>` blocks inside visible content so raw XML NEVER leaks into `delta.content`.
    - Emits clean OpenAI `delta.tool_calls` immediately when `</tool_call>` closes (with monotonic `index`).
    - If `<tool_call>` never closes before EOS/max_tokens, flushes the buffered text as normal `content` so nothing is lost.
    """

    _OPEN_TAG = "<tool_call>"
    _CLOSE_TAG = "</tool_call>"

    def __init__(self, *, starts_inside_think: bool, enable_tools: bool = True) -> None:
        self._think = _StreamThinkSplitter(starts_inside_think=starts_inside_think)
        self.enable_tools = bool(enable_tools)
        self._content_buf = ""
        self._tool_buf = ""
        self._in_tool_call = False
        self._strip_nl_after_tool = False
        self._next_tool_idx = 0
        self.emitted_tool_calls: list[dict[str, Any]] = []

    @property
    def full_raw(self) -> str:
        return self._think.full_raw

    def _process_content(self, text: str) -> list[tuple[str, Any]]:
        if not text:
            return []
        if not self.enable_tools:
            return [("content", text)]

        emitted: list[tuple[str, Any]] = []
        if self._in_tool_call:
            self._tool_buf += text
        else:
            self._content_buf += text

        while True:
            if self._in_tool_call:
                close_pos = self._tool_buf.lower().find(self._CLOSE_TAG)
                if close_pos == -1:
                    break
                close_end = close_pos + len(self._CLOSE_TAG)
                block = self._tool_buf[:close_end]
                remainder = self._tool_buf[close_end:]
                self._tool_buf = ""
                self._in_tool_call = False

                _, parsed = parse_xml_tool_calls(block)
                if parsed:
                    indexed_batch: list[dict[str, Any]] = []
                    for tc in parsed:
                        entry = {"index": self._next_tool_idx, **tc}
                        self._next_tool_idx += 1
                        self.emitted_tool_calls.append(entry)
                        indexed_batch.append(entry)
                    emitted.append(("tool_calls", indexed_batch))
                    self._strip_nl_after_tool = True
                else:
                    # Malformed `<tool_call>...</tool_call>` — degrade gracefully to visible content
                    emitted.append(("content", block))

                if remainder:
                    self._content_buf += remainder
                continue

            if not self._content_buf:
                break
            if self._strip_nl_after_tool:
                self._content_buf = self._content_buf.lstrip("\r\n")
                if not self._content_buf:
                    break
                self._strip_nl_after_tool = False
            open_pos = self._content_buf.lower().find(self._OPEN_TAG)
            if open_pos != -1:
                if open_pos > 0:
                    emitted.append(("content", self._content_buf[:open_pos]))
                self._tool_buf = self._content_buf[open_pos:]
                self._content_buf = ""
                self._in_tool_call = True
                continue

            hold = _partial_tag_suffix_len(self._content_buf, self._OPEN_TAG)
            safe_len = len(self._content_buf) - hold
            if safe_len > 0:
                emitted.append(("content", self._content_buf[:safe_len]))
                self._content_buf = self._content_buf[safe_len:]
            break

        return emitted

    def feed(self, piece: str) -> list[tuple[str, Any]]:
        if not piece:
            return []
        emitted: list[tuple[str, Any]] = []
        for field, chunk_txt in self._think.feed(piece):
            if field == "content":
                emitted.extend(self._process_content(chunk_txt))
            else:
                emitted.append((field, chunk_txt))
        return emitted

    def flush(self) -> list[tuple[str, Any]]:
        emitted: list[tuple[str, Any]] = []
        # First drain think splitter so any trailing chars completing `</tool_call>` are parsed!
        for field, chunk_txt in self._think.flush():
            if field == "content":
                emitted.extend(self._process_content(chunk_txt))
            else:
                emitted.append((field, chunk_txt))

        if self._in_tool_call and self._tool_buf:
            emitted.append(("content", self._tool_buf))
            self._tool_buf = ""
            self._in_tool_call = False
        if self._content_buf:
            emitted.append(("content", self._content_buf))
            self._content_buf = ""
        return emitted


class _ToxSBHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_handler(
    engine: ToxSBEngine,
    *,
    enable_ui: bool = True,
    api_key: str | None = None,
) -> type[BaseHTTPRequestHandler]:
    expected_api_key = str(api_key).strip() if api_key else ""

    class ToxSBRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[ToxSB-HTTP] {self.address_string()} - {fmt % args}", flush=True)

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _model_object(self) -> dict[str, Any]:
            ctx_len = int(getattr(engine.fast_decoder, "max_cache_cap", 32768))
            return {
                "id": engine.model_id,
                "object": "model",
                "created": int(getattr(engine, "created_at", int(time.time()))),
                "owned_by": "toxsb-local",
                "max_model_len": ctx_len,
                "context_length": ctx_len,
            }

        def _check_auth(self) -> bool:
            if not expected_api_key:
                return True
            auth = str(self.headers.get("Authorization", "")).strip()
            if auth.lower().startswith("bearer "):
                token = auth[7:].strip()
                if hmac.compare_digest(token, expected_api_key):
                    return True
            self._send_json(
                401,
                {
                    "error": {
                        "message": "Invalid or missing API key. Provide 'Authorization: Bearer <api-key>'.",
                        "type": "authentication_error",
                    }
                },
            )
            return False

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            raw_path = urlparse(self.path).path
            path = raw_path.rstrip("/") or "/"
            if path in ("/", "/index.html"):
                if not enable_ui:
                    self._send_json(
                        200,
                        {
                            "service": "toxsb-openai-api",
                            "model": engine.model_id,
                            "ui": "disabled (--no-ui)",
                            "endpoints": ["/health", "/v1/models", f"/v1/models/{engine.model_id}", "/v1/chat/completions"],
                        },
                    )
                    return
                html_path = WEB_DIR / "index.html"
                body = html_path.read_bytes()
                self.send_response(200)
                self._send_cors_headers()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/health":
                self._send_json(200, engine.health())
                return
            if path in ("/v1/models", "/models"):
                if not self._check_auth():
                    return
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [self._model_object()],
                    },
                )
                return
            for prefix in ("/v1/models/", "/models/"):
                if path.startswith(prefix):
                    if not self._check_auth():
                        return
                    req_mid = unquote(path[len(prefix) :])
                    if req_mid == engine.model_id:
                        self._send_json(200, self._model_object())
                    else:
                        self._send_json(
                            404,
                            {
                                "error": {
                                    "message": f"Model '{req_mid}' not found. Loaded model: '{engine.model_id}'.",
                                    "type": "not_found",
                                }
                            },
                        )
                    return
            self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "not_found"}})

        def do_POST(self) -> None:
            path = urlparse(self.path).path.rstrip("/") or "/"
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "not_found"}})
                return
            if not self._check_auth():
                return

            try:
                clen = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(clen) if clen > 0 else b"{}"
                req = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}})
                return

            messages = req.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "'messages' must be a non-empty list.", "type": "invalid_request_error"}})
                return

            extra_body = req.get("extra_body") if isinstance(req.get("extra_body"), dict) else {}
            stream = bool(req.get("stream", False))
            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 4096)
            temperature = float(req.get("temperature", 0.6))
            top_p = float(req.get("top_p", 0.95))
            raw_top_k = req.get("top_k", extra_body.get("top_k", 20))
            top_k = max(0, int(raw_top_k)) if raw_top_k is not None else 20
            # Qwen3.5 official thinking sampling defaults (`top_k=20, presence_penalty=1.5` when sampling;
            # strictly `presence_penalty=0.0, repetition_penalty=1.0` in greedy mode unless explicitly passed!)
            raw_rep = req.get("repetition_penalty", extra_body.get("repetition_penalty"))
            repetition_penalty = float(raw_rep) if raw_rep is not None else 1.0
            raw_pp = req.get("presence_penalty", extra_body.get("presence_penalty"))
            if raw_pp is not None:
                presence_penalty = float(raw_pp)
            else:
                presence_penalty = 1.5 if temperature > 1e-4 else 0.0
            frequency_penalty = float(req.get("frequency_penalty", extra_body.get("frequency_penalty", 0.0)))
            raw_stop = req.get("stop")
            if isinstance(raw_stop, str):
                stop_sequences: list[str] = [raw_stop] if raw_stop else []
            elif isinstance(raw_stop, list):
                stop_sequences = [str(s) for s in raw_stop if isinstance(s, str) and s]
            else:
                stop_sequences = []
            tool_choice = req.get("tool_choice")
            tool_choice_none = isinstance(tool_choice, str) and tool_choice.strip().lower() == "none"
            raw_tools = req.get("tools") if isinstance(req.get("tools"), list) else None
            tools = None if tool_choice_none else raw_tools
            effort_label, enable_thinking, thinking_budget = resolve_effort_and_thinking(req)

            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if not stream:
                try:
                    with engine.lock:
                        model_inputs, prompt_tokens, starts_think, sys_plen, prompt_plen = engine.prepare_inputs(
                            messages, tools=tools, enable_thinking=enable_thinking
                        )
                        stop_ev = threading.Event()
                        clamped_max, think_ctrl = engine.build_thinking_controller(
                            starts_inside_think=starts_think,
                            max_tokens=max_tokens,
                            thinking_budget=thinking_budget,
                        )
                        dec_res: FastDecodeResult = engine.fast_decoder.generate(
                            model_inputs,
                            max_new_tokens=clamped_max,
                            eos_token_ids=engine.eos_token_ids,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            repetition_penalty=repetition_penalty,
                            presence_penalty=presence_penalty,
                            frequency_penalty=frequency_penalty,
                            stop_sequences=stop_sequences,
                            thinking_budget_ctrl=think_ctrl,
                            stop_event=stop_ev,
                            system_prefix_len=sys_plen,
                            prompt_prefix_len=prompt_plen,
                        )
                        comp_tokens = dec_res.completion_tokens
                        hit_max = dec_res.hit_max_tokens
                        raw_out = dec_res.text
                        experts = engine.model.get_toxsb_expert_telemetry()
                        elapsed = max(0.001, dec_res.total_sec)
                        dec_tps = round(comp_tokens / max(0.001, dec_res.decode_sec), 2) if comp_tokens > 0 else 0.0
                except ValueError as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                    return
                except Exception as exc:
                    self._send_json(500, {"error": {"message": f"Generation failed: {exc}", "type": "server_error"}})
                    return

                reasoning, content = _split_think_and_answer(raw_out, starts_inside_think=starts_think)
                tool_calls: list[dict[str, Any]] = []
                if (not tool_choice_none) and (tools or "<tool_call>" in content):
                    content, tool_calls = parse_xml_tool_calls(content)

                msg_obj: dict[str, Any] = {"role": "assistant", "content": content if content or not tool_calls else None}
                if reasoning:
                    msg_obj["reasoning_content"] = reasoning
                if tool_calls:
                    msg_obj["tool_calls"] = tool_calls

                finish_reason = "tool_calls" if tool_calls else ("length" if hit_max else "stop")
                self._send_json(
                    200,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": engine.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": msg_obj,
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "prompt_tokens_details": {"cached_tokens": dec_res.cached_prompt_tokens},
                            "completion_tokens": comp_tokens,
                            "total_tokens": prompt_tokens + comp_tokens,
                            "tokens_per_second": round(comp_tokens / elapsed, 2),
                            "decode_tokens_per_second": dec_tps,
                            "prefill_sec": dec_res.prefill_sec,
                            "decode_sec": dec_res.decode_sec,
                            "cuda_graph": dec_res.used_cuda_graph,
                            "reasoning_effort": effort_label,
                            "thinking_budget": think_ctrl.thinking_budget if think_ctrl is not None else thinking_budget,
                            "thinking_forced_close": dec_res.thinking_forced_close,
                        },
                        "toxsb_experts": experts,
                    },
                )
                return

            # ---- Zero-Overhead SSE Streaming Path ----
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def _write_sse(obj: dict[str, Any] | str) -> bool:
                try:
                    line = f"data: {obj}\n\n" if isinstance(obj, str) else f"data: {json.dumps(obj, ensure_ascii=False, separators=(',', ':'))}\n\n"
                    self.wfile.write(line.encode("utf-8"))
                    self.wfile.flush()
                    return True
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return False

            sse_delta_prefix = (
                f'data: {{"id":{json.dumps(req_id)},"object":"chat.completion.chunk",'
                f'"created":{created},"model":{json.dumps(engine.model_id, ensure_ascii=False)},'
                f'"choices":[{{"index":0,"delta":{{'
            )
            sse_delta_suffix = '},"finish_reason":null}]}\n\n'

            def _write_sse_deltas(deltas: list[tuple[str, Any]]) -> bool:
                if not deltas:
                    return True
                try:
                    parts: list[str] = []
                    for field, chunk_val in deltas:
                        parts.append(
                            f"{sse_delta_prefix}{json.dumps(field)}:{json.dumps(chunk_val, ensure_ascii=False, separators=(',', ':'))}{sse_delta_suffix}"
                        )
                    self.wfile.write("".join(parts).encode("utf-8"))
                    self.wfile.flush()
                    return True
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return False

            stop_ev = threading.Event()
            with engine.lock:
                try:
                    model_inputs, prompt_tokens, starts_think, sys_plen, prompt_plen = engine.prepare_inputs(
                        messages, tools=tools, enable_thinking=enable_thinking
                    )
                except Exception as exc:
                    _write_sse({"error": {"message": f"Input error: {exc}"}})
                    _write_sse("[DONE]")
                    return

                clamped_max, think_ctrl = engine.build_thinking_controller(
                    starts_inside_think=starts_think,
                    max_tokens=max_tokens,
                    thinking_budget=thinking_budget,
                )
                chunk_q: queue.Queue[str | None] = queue.Queue()
                gen_result: dict[str, Any] = {"res": None, "err": None}

                def _worker() -> None:
                    try:
                        res = engine.fast_decoder.generate(
                            model_inputs,
                            max_new_tokens=clamped_max,
                            eos_token_ids=engine.eos_token_ids,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            repetition_penalty=repetition_penalty,
                            presence_penalty=presence_penalty,
                            frequency_penalty=frequency_penalty,
                            stop_sequences=stop_sequences,
                            thinking_budget_ctrl=think_ctrl,
                            stop_event=stop_ev,
                            on_text_chunk=chunk_q.put,
                            system_prefix_len=sys_plen,
                            prompt_prefix_len=prompt_plen,
                        )
                        gen_result["res"] = res
                    except Exception as exc:
                        gen_result["err"] = str(exc)
                    finally:
                        chunk_q.put(None)

                worker = threading.Thread(target=_worker, daemon=True)
                worker.start()

                splitter = _StreamThinkAndToolSplitter(
                    starts_inside_think=starts_think,
                    enable_tools=not tool_choice_none,
                )
                if not _write_sse(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": engine.model_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                ):
                    stop_ev.set()

                saw_eof = False
                while not saw_eof:
                    text_piece = chunk_q.get()
                    if text_piece is None:
                        saw_eof = True
                        break
                    batch_pieces = [text_piece]
                    while True:
                        try:
                            nxt_piece = chunk_q.get_nowait()
                        except queue.Empty:
                            break
                        if nxt_piece is None:
                            saw_eof = True
                            break
                        batch_pieces.append(nxt_piece)
                    if stop_ev.is_set():
                        continue
                    deltas_out: list[tuple[str, Any]] = []
                    for piece_item in batch_pieces:
                        deltas_out.extend(splitter.feed(piece_item))
                    if deltas_out and not _write_sse_deltas(deltas_out):
                        stop_ev.set()

                worker.join(timeout=60.0)
                if gen_result["err"] and not stop_ev.is_set():
                    _write_sse({"error": {"message": f"Generation failed: {gen_result['err']}"}})
                    _write_sse("[DONE]")
                elif not stop_ev.is_set():
                    flushed_deltas = splitter.flush()
                    if flushed_deltas:
                        _write_sse_deltas(flushed_deltas)
                    dec_res_s: FastDecodeResult | None = gen_result["res"]
                    comp_tokens = dec_res_s.completion_tokens if dec_res_s is not None else 0
                    cached_toks_s = dec_res_s.cached_prompt_tokens if dec_res_s is not None else 0
                    elapsed = max(0.001, dec_res_s.total_sec) if dec_res_s is not None else 0.001
                    dec_tps = (
                        round(comp_tokens / max(0.001, dec_res_s.decode_sec), 2)
                        if (dec_res_s is not None and comp_tokens > 0)
                        else 0.0
                    )
                    experts = engine.model.get_toxsb_expert_telemetry()
                    hit_max_s = bool(dec_res_s.hit_max_tokens) if dec_res_s is not None else False
                    finish_reason = "tool_calls" if splitter.emitted_tool_calls else ("length" if hit_max_s else "stop")
                    _write_sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": engine.model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": finish_reason,
                                }
                            ],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "prompt_tokens_details": {"cached_tokens": cached_toks_s},
                                "completion_tokens": comp_tokens,
                                "total_tokens": prompt_tokens + comp_tokens,
                                "tokens_per_second": round(comp_tokens / elapsed, 2),
                                "decode_tokens_per_second": dec_tps,
                                "prefill_sec": dec_res_s.prefill_sec if dec_res_s is not None else 0.0,
                                "decode_sec": dec_res_s.decode_sec if dec_res_s is not None else 0.0,
                                "cuda_graph": dec_res_s.used_cuda_graph if dec_res_s is not None else False,
                                "reasoning_effort": effort_label,
                                "thinking_budget": think_ctrl.thinking_budget if think_ctrl is not None else thinking_budget,
                                "thinking_forced_close": dec_res_s.thinking_forced_close if dec_res_s is not None else False,
                            },
                            "toxsb_experts": experts,
                        }
                    )
                    _write_sse("[DONE]")
            self.close_connection = True

    return ToxSBRequestHandler


def main() -> None:
    p = argparse.ArgumentParser(description="ToxSB (`Gen 1..Gen 4`) Local OpenAI-Compatible Server & Web Chat UI.")
    p.add_argument("--model-dir", type=str, default=str(Path.cwd() / "checkpoints" / "release" / "ToxSB-Gen4-v1.0"))
    p.add_argument("--model-id", type=str, default="toxsb-gen4")
    p.add_argument(
        "--quant",
        type=str,
        default="auto",
        choices=("auto", "int4_mixed", "int4_g32", "int4", "int8", "nf4", "bf16"),
    )
    p.add_argument("--quant-vision", action="store_true", help="Also quantize Vision tower (for 8 GB GPUs).")
    p.add_argument(
        "--keep-bf16-lm-head",
        action="store_true",
        help="Force lm_head + embed_tokens in BF16 (+0.62 GB VRAM on int4*; int8 and bf16 already keep BF16 by default).",
    )
    p.add_argument("--no-cuda-graph", action="store_true", help="Disable Piecewise CUDA Graphs (use eager fast decode).")
    p.add_argument("--no-ui", action="store_true", help="Run headless OpenAI API only (disable Web Chat UI on /).")
    p.add_argument(
        "--default-cache-len",
        type=str,
        default="auto",
        help="Initial StaticHybridCache capacity in tokens, or 'auto' (4096 on 8-16GB CUDA VRAM with automatic lazy growth to 8K/16K/24K/32K; 16384 on >=22GB).",
    )
    p.add_argument(
        "--max-cache-len",
        type=str,
        default="auto",
        help="Maximum CUDA-Graph StaticHybridCache cap in tokens, or 'auto' (32768 on >=10GB, 24576 on 8GB, 65536 on >=22GB; longer prompts overflow cleanly to DynamicCache).",
    )
    p.add_argument("--device", type=str, default="auto", help="Target device: auto | cuda | mps | cpu (default: auto).")
    p.add_argument("--api-key", type=str, default=None, help="Optional Bearer API key for /v1/* endpoints (off by default).")
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    model_path = Path(args.model_dir)
    if not (model_path / "config.json").is_file() or not (model_path / "modeling_toxsb.py").is_file():
        raise FileNotFoundError(
            f"ToxSB model directory not found or incomplete at '{model_path}'. "
            "Pass `--model-dir /path/to/ToxSB-Gen4-v1.0` or launch via `toxsb serve gen4` (downloads from HuggingFace Hub)."
        )

    resolved_dev = _resolve_device(args.device)
    print(
        f"[ToxSB] Loading {model_path} (quant={args.quant}, device={resolved_dev}, cuda_graph={not args.no_cuda_graph})...",
        flush=True,
    )
    def _parse_cache_arg(raw_val: str) -> int | str:
        s = str(raw_val or "auto").strip().lower()
        if s == "auto":
            return "auto"
        return max(512, int(s))

    engine = ToxSBEngine(
        str(model_path),
        model_id=args.model_id,
        quant=args.quant,  # type: ignore[arg-type]
        device=resolved_dev,
        quant_vision=bool(args.quant_vision),
        quant_lm_head=False if bool(args.keep_bf16_lm_head) else None,
        use_cuda_graph=not bool(args.no_cuda_graph),
        default_cache_len=_parse_cache_arg(args.default_cache_len),
        max_cache_cap=_parse_cache_arg(args.max_cache_len),
    )
    h = engine.health()
    ui_line = (
        f"[ToxSB] Web Chat UI:  http://127.0.0.1:{args.port}/\n"
        if not args.no_ui
        else "[ToxSB] Web Chat UI:  disabled (--no-ui headless harness mode)\n"
    )
    auth_line = "[ToxSB] Auth:         Bearer API key enabled\n" if args.api_key else ""
    print(
        f"[ToxSB] Ready! Device={h['device']} ({h['gpu']}) | quant={h['quant_mode']} | backend={h['decode_backend']} | "
        f"VRAM={h['vram_allocated_gb']}/{h['vram_total_gb']} GB\n"
        f"{ui_line}"
        f"{auth_line}"
        f"[ToxSB] OpenAI API:   http://127.0.0.1:{args.port}/v1/chat/completions",
        flush=True,
    )
    server = _ToxSBHTTPServer(
        (args.host, int(args.port)),
        make_handler(engine, enable_ui=not bool(args.no_ui), api_key=args.api_key),
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[ToxSB] Shutting down cleanly...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
