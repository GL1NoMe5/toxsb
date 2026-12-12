"""Friendly 1-command cross-platform CLI for ToxSB (`Gen 1..Gen 4`) — Windows, Linux & macOS.

Commands:
  toxsb serve [gen4|gen3|gen2|gen1|<path-or-hf-repo>]            Start fast OpenAI API server (CUDA Graphs + Prefix Cache)
  toxsb models                                                   Show all 4 ToxSB generations, VRAM & local status
  toxsb check                                                    Inspect OS/GPU/VRAM/MPS & recommend best ToxSB generation
  toxsb config [opencode|hermes|cline|roo|continue|aider|openai|curl|all]  Generate harness config (supports --write)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from toxsb import quantize as _toxsb_quantize

# Default HuggingFace Hub namespace (override at runtime via `TOXSB_HF_NAMESPACE`, e.g. if migrating to an org).
DEFAULT_HF_NAMESPACE: str | None = "ToxGl"
_PKG_PARENT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class GenModelSpec:
    alias: str
    prod_name: str
    rel_name: str
    gen_label: str
    model_id: str
    params: str
    has_vision: bool
    vram_int4_gb: str
    vram_bf16_gb: str
    domain: str


GEN_SPECS: tuple[GenModelSpec, ...] = (
    GenModelSpec(
        alias="gen1",
        prod_name="ToxSB-Gen1-v1.3",
        rel_name="ToxSB-Gen1-v1.3",
        gen_label="Gen 1 v1.3",
        model_id="toxsb-gen1",
        params="5.34B",
        has_vision=False,
        vram_int4_gb="~3.9 GB",
        vram_bf16_gb="~10.7 GB",
        domain="ISO C17/C23 systems",
    ),
    GenModelSpec(
        alias="gen2",
        prod_name="ToxSB-Gen2-v1.0",
        rel_name="ToxSB-Gen2-v1.0",
        gen_label="Gen 2 v1.0",
        model_id="toxsb-gen2",
        params="6.48B",
        has_vision=False,
        vram_int4_gb="~4.6 GB",
        vram_bf16_gb="~13.0 GB",
        domain="Backend Py/TS/SQL + C",
    ),
    GenModelSpec(
        alias="gen3",
        prod_name="ToxSB-Gen3-v1.0",
        rel_name="ToxSB-Gen3-v1.0",
        gen_label="Gen 3 v1.0",
        model_id="toxsb-gen3",
        params="7.95B",
        has_vision=True,
        vram_int4_gb="~5.7 GB",
        vram_bf16_gb="~15.9 GB",
        domain="Frontend/Vision UI + Backend + C",
    ),
    GenModelSpec(
        alias="gen4",
        prod_name="ToxSB-Gen4-v1.0",
        rel_name="ToxSB-Gen4-v1.0",
        gen_label="Gen 4 v1.0",
        model_id="toxsb-gen4",
        params="9.08B",
        has_vision=True,
        vram_int4_gb="~6.6 GB",
        vram_bf16_gb="~18.5 GB",
        domain="Repo/SWE Agent + Vision + Full Stack",
    ),
)

_SPEC_BY_ALIAS: dict[str, GenModelSpec] = {spec.alias: spec for spec in GEN_SPECS}

# Backwards-compatible tuple view `(prod_name, rel_name, gen_label, model_id)`
_ALIAS_MAP: dict[str, tuple[str, str, str, str]] = {
    s.alias: (s.prod_name, s.rel_name, s.gen_label, s.model_id) for s in GEN_SPECS
}


def _resolve_device(device: str = "auto") -> str:
    fn = getattr(_toxsb_quantize, "resolve_device", None)
    if callable(fn):
        return str(fn(device))
    import torch

    req = str(device or "auto").strip().lower()
    if req != "auto":
        return str(device)
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _candidate_roots() -> list[Path]:
    roots: list[Path] = []
    for p in (Path.cwd(), _PKG_PARENT):
        try:
            rp = p.resolve()
        except OSError:
            rp = p
        if rp not in roots:
            roots.append(rp)
    return roots


def _find_local_gen_dirs(spec: GenModelSpec) -> tuple[Path | None, Path | None]:
    """Return `(ready_release_dir, None)` searching CWD and package parent for pre-downloaded local releases."""
    ready_rel: Path | None = None
    for root in _candidate_roots():
        for rel_dir in (root / spec.rel_name, root / "checkpoints" / "release" / spec.rel_name):
            if ready_rel is None and (rel_dir / "config.json").is_file() and (rel_dir / "model.safetensors").is_file():
                ready_rel = rel_dir
    return ready_rel, None


def _active_hf_namespace() -> str | None:
    env_ns = os.environ.get("TOXSB_HF_NAMESPACE", "").strip().strip("/")
    if env_ns:
        return env_ns
    if DEFAULT_HF_NAMESPACE:
        return str(DEFAULT_HF_NAMESPACE).strip().strip("/")
    return None


def _is_hf_repo_id(target: str) -> bool:
    if ":" in target or "\\" in target:
        return False
    if target.startswith((".", "/", "~")):
        return False
    parts = target.split("/")
    return len(parts) == 2 and all(bool(p.strip()) for p in parts)


def _download_hf_repo(repo_id: str) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "Downloading a HuggingFace Hub model requires `huggingface-hub` (`pip install huggingface-hub`)."
        ) from exc
    print(f"[ToxSB] Downloading/resolving HuggingFace model '{repo_id}'...", flush=True)
    return str(snapshot_download(repo_id=repo_id))


def resolve_model_target(target: str) -> tuple[str, str]:
    """Resolve `gen1..gen4`, local directory, or HuggingFace Hub repo ID -> `(local_model_dir, default_model_id)`."""
    raw = str(target).strip()
    key = raw.lower()
    if key in _SPEC_BY_ALIAS:
        spec = _SPEC_BY_ALIAS[key]
        ready_rel, _ = _find_local_gen_dirs(spec)
        if ready_rel is not None and (ready_rel / "modeling_toxsb.py").is_file():
            return str(ready_rel), spec.model_id

        hf_ns = _active_hf_namespace()
        if hf_ns:
            repo_id = f"{hf_ns}/{spec.rel_name}"
            local_dir = _download_hf_repo(repo_id)
            return local_dir, spec.model_id

        raise FileNotFoundError(
            f"Local release for '{raw}' ({spec.rel_name}) was not found.\n"
            f"  Run with a HuggingFace repo ID:  toxsb serve ToxGl/{spec.rel_name}\n"
            f"  Or pass a local model folder:    toxsb serve /path/to/{spec.rel_name}\n"
            f"  Or set HF namespace:             TOXSB_HF_NAMESPACE=ToxGl toxsb serve {spec.alias}"
        )

    p = Path(raw).expanduser()
    if p.is_dir():
        slug = p.name.lower().replace("_", "-")
        return str(p.resolve()), slug

    if _is_hf_repo_id(raw):
        local_dir = _download_hf_repo(raw)
        slug = raw.split("/")[-1].lower().replace("_", "-")
        return local_dir, slug

    raise FileNotFoundError(
        f"Model target not found: {target!r}. Expected `gen1..gen4`, a local folder, or `<owner>/<repo>`."
    )


def _gen_local_status(spec: GenModelSpec) -> str:
    ready_rel, prod_src = _find_local_gen_dirs(spec)
    if ready_rel is not None:
        return "READY"
    if prod_src is not None:
        return "PACKAGABLE"
    hf_ns = _active_hf_namespace()
    if hf_ns:
        return f"HF ({hf_ns}/{spec.rel_name})"
    return "not downloaded"


def _cmd_models() -> int:
    print("=== ToxSB Model Family (Gen 1 .. Gen 4 · Zero-Forgetting SnowBall MoE) ===")
    header = (
        f"{'Alias':<6} {'Release':<17} {'Params':<7} {'Vision':<7} "
        f"{'VRAM INT4':<10} {'VRAM BF16':<10} {'Status':<16} {'Domain'}"
    )
    print(header)
    print("-" * len(header))
    for spec in GEN_SPECS:
        vis = "Yes" if spec.has_vision else "No"
        status = _gen_local_status(spec)
        print(
            f"{spec.alias:<6} {spec.rel_name:<17} {spec.params:<7} {vis:<7} "
            f"{spec.vram_int4_gb:<10} {spec.vram_bf16_gb:<10} {status:<16} {spec.domain}"
        )
    print("\nQuick launch:")
    print("  toxsb serve gen4                 # auto device + auto quant + Web UI + OpenAI API")
    print("  toxsb config opencode --write    # generate opencode.json in current directory")
    print("  toxsb config hermes --write      # safely update Hermes Agent config.yaml `model:` block")
    return 0


def _detect_system_ram_gb() -> float | None:
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names and "SC_PAGE_SIZE" in os.sysconf_names:
            return (os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")) / 1e9
    except Exception:
        pass
    if platform.system() == "Windows":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return float(stat.ullTotalPhys) / 1e9
        except Exception:
            pass
    return None


def _cmd_check() -> int:
    import torch

    from toxsb.fast_kernels import is_triton_usable, supports_tinygemm_int4
    from toxsb.quantize import choose_quant_mode

    os_name = platform.system()
    os_rel = platform.release()
    arch = platform.machine()
    py_ver = platform.python_version()
    auto_dev = _resolve_device("auto")
    hip_ver = getattr(torch.version, "hip", None)
    cuda_ver = getattr(torch.version, "cuda", None)

    print("=== ToxSB Cross-Platform Hardware & Fast-Inference Check ===")
    print(f"OS / Arch:      {os_name} {os_rel} ({arch})")
    print(f"Python:         {py_ver}")
    print(f"PyTorch:        {torch.__version__}")
    print(f"Auto Device:    {auto_dev}")

    if auto_dev == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / 1e9
        cc = f"sm_{props.major}{props.minor}" if not hip_ver else f"ROCm {hip_ver}"
        backend_tag = f"AMD ROCm {hip_ver} (experimental)" if hip_ver else f"NVIDIA CUDA {cuda_ver or 'unknown'}"
        tiny_ok = supports_tinygemm_int4("cuda")
        triton_ok = is_triton_usable("cuda")
        qmode = choose_quant_mode("auto", device="cuda")
        print(f"Accelerator:    {props.name} ({vram_gb:.2f} GB VRAM, {cc}, {backend_tag})")
        print(
            f"TinyGEMM INT4:  {'YES (built-in PyTorch kernel, 0 external deps, CUDA-Graph safe)' if tiny_ok else 'NO (fallback to bitsandbytes NF4 / BF16)'}"
        )
        print(
            f"Triton Kernels: {'YES (fused RMSNorm + GatedDeltaNet + dynamic-len Flash-Decoding active)' if triton_ok else 'NO (using pure-PyTorch fallback; install triton-windows on Windows CUDA for extra speed)'}"
        )
        print(f"Auto Quant:     {qmode}")
        if vram_gb >= 22.0:
            rec = "gen4 (9.08B + Vision, pure lossless BF16 ~18.5 GB VRAM)"
        elif vram_gb >= 14.5:
            rec = "gen4 (9.08B + Vision, native W8A16 INT8 + BF16 lm_head ~10.6 GB VRAM)"
        elif vram_gb >= 9.5:
            rec = "gen4 (9.08B + Vision, int4_mixed Full-Trunk-INT8 ~7.9 GB VRAM, near-BF16 accuracy)"
        elif vram_gb >= 7.5:
            rec = "gen4 (9.08B + Vision, int4_g32 MSE-clip ~6.8 GB VRAM; or --quant-vision for extra KV headroom)"
        elif vram_gb >= 6.0:
            rec = "gen2 (6.48B Backend+C, ~4.6 GB VRAM) or gen1 (5.34B ISO C, ~3.9 GB VRAM)"
        else:
            rec = "gen1 (5.34B ISO C, ~3.9 GB VRAM)"
        print(f"Recommended:    {rec}")
    elif auto_dev == "mps":
        mps_mod = getattr(torch, "mps", None)
        max_gb = 0.0
        if mps_mod is not None and hasattr(mps_mod, "recommended_max_memory"):
            try:
                max_gb = float(mps_mod.recommended_max_memory()) / 1e9
            except Exception:
                max_gb = 0.0
        ram_gb = _detect_system_ram_gb()
        mem_desc = f"{max_gb:.1f} GB MPS budget" if max_gb > 0 else (f"{ram_gb:.1f} GB unified RAM" if ram_gb else "Apple Silicon")
        qmode = choose_quant_mode("auto", device="mps")
        print(f"Accelerator:    Apple Silicon Metal (MPS · {mem_desc}, experimental)")
        print("TinyGEMM INT4:  NO (CUDA-only; MPS uses native BF16/FP16 Metal kernels, experimental)")
        print(f"Auto Quant:     {qmode}")
        budget = max_gb or (ram_gb or 0.0)
        if budget >= 24.0:
            rec = "gen4 (9.08B + Vision, BF16 ~18.5 GB unified RAM, experimental MPS)"
        elif budget >= 16.0:
            rec = "gen2 (6.48B Backend+C, ~13 GB, experimental MPS) or gen1 (5.34B ISO C, ~10.7 GB)"
        else:
            rec = "gen1 (5.34B ISO C, ~10.7 GB unified RAM, experimental MPS)"
        print(f"Recommended:    {rec}")
    else:
        ram_gb = _detect_system_ram_gb()
        ram_txt = f" ({ram_gb:.1f} GB RAM)" if ram_gb else ""
        print(f"Accelerator:    CPU only{ram_txt} (GPU strongly recommended for interactive coding)")
        print("TinyGEMM INT4:  NO (requires NVIDIA CUDA GPU sm >= 8.0)")
        print("Auto Quant:     bf16")
        print("Recommended:    gen1 (5.34B ISO C, lightest model for CPU testing)")

    for pkg, note in (
        ("triton", "Triton fused kernels (Windows triton-windows / Linux)"),
        ("fla", "optional Linux/WSL GatedDeltaNet prefill speedup"),
        ("bitsandbytes", "optional legacy Turing GPU NF4/INT8 fallback"),
        ("huggingface_hub", "Hub model downloads"),
    ):
        try:
            mod = __import__(pkg)
            print(f"Accel [{pkg:<15}]: OK ({getattr(mod, '__version__', 'installed')})")
        except Exception:
            print(f"Accel [{pkg:<15}]: not installed ({note})")

    print("\nToxSB Generations:")
    for spec in GEN_SPECS:
        vis = "Vision" if spec.has_vision else "Text  "
        print(f"  {spec.alias:<5} ({spec.gen_label:<10} · {spec.params:<5} · {vis}) -> {_gen_local_status(spec)}")
    return 0


def default_hermes_config_path() -> Path:
    """Return the active NousResearch Hermes Agent `config.yaml` path across Windows, Linux, and macOS."""
    hermes_home = os.environ.get("HERMES_HOME", "").strip()
    if hermes_home:
        return Path(os.path.expanduser(os.path.expandvars(hermes_home))) / "config.yaml"
    suffix = os.environ.get("HERMES_DATA_DIR_SUFFIX", "")
    if sys.platform == "win32" or platform.system() == "Windows":
        local_appdata = os.environ.get("LOCALAPPDATA", "").strip()
        base = Path(local_appdata) if local_appdata else (Path.home() / "AppData" / "Local")
        return base / ("hermes" + suffix) / "config.yaml"
    return Path.home() / (".hermes" + suffix) / "config.yaml"


def _build_hermes_model_block(
    *,
    base_url: str,
    model_id: str,
    api_key: str,
    include_api_key: bool,
    context_length: int = 32768,
) -> dict[str, Any]:
    block: dict[str, Any] = {
        "provider": "custom",
        "default": model_id,
        "base_url": base_url,
        "api_mode": "chat_completions",
        "context_length": int(context_length),
    }
    if include_api_key and api_key:
        block["api_key"] = api_key
    return block


def _format_hermes_yaml_snippet(
    *,
    base_url: str,
    model_id: str,
    api_key: str,
    include_api_key: bool,
    context_length: int = 32768,
) -> str:
    lines = [
        "# Hermes Agent (NousResearch/hermes-agent) config",
        "# Default path:",
        "#   Windows:     %LOCALAPPDATA%\\hermes\\config.yaml",
        "#   Linux/macOS: ~/.hermes/config.yaml",
        "#",
        "# Auto-configure (safely creates or updates ONLY the `model:` block, preserving all other settings):",
        f"#   toxsb config hermes --write",
        "#",
        "# Or configure interactively via Hermes CLI:",
        f"#   hermes model   # -> Custom endpoint -> Base URL: {base_url} -> Model: {model_id}",
        "model:",
        "  provider: custom",
        f"  default: {model_id}",
        f"  base_url: {base_url}",
        "  api_mode: chat_completions",
        f"  context_length: {int(context_length)}",
    ]
    if include_api_key and api_key:
        lines.append(f"  api_key: {api_key}")
    return "\n".join(lines) + "\n"


def _write_hermes_config(
    target: Path,
    *,
    base_url: str,
    model_id: str,
    api_key: str,
    include_api_key: bool,
    context_length: int = 32768,
) -> tuple[bool, str]:
    """Create or safely update ONLY the `model:` section in Hermes `config.yaml`, preserving all other settings."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Writing Hermes YAML config requires `pyyaml` (`pip install pyyaml`).") from exc

    model_block = _build_hermes_model_block(
        base_url=base_url,
        model_id=model_id,
        api_key=api_key,
        include_api_key=include_api_key,
        context_length=context_length,
    )

    existed = target.is_file()
    if existed:
        raw_text = target.read_text(encoding="utf-8")
        loaded = yaml.safe_load(raw_text)
        if loaded is None:
            data: dict[str, Any] = {}
        elif isinstance(loaded, dict):
            data = dict(loaded)
        else:
            raise ValueError(
                f"Existing Hermes config at {target} is not a YAML mapping (got {type(loaded).__name__}); refusing to overwrite."
            )
        prev_model = data.get("model")
        merged_model = dict(prev_model) if isinstance(prev_model, dict) else {}
        prev_url = str(merged_model.get("base_url") or "").strip().rstrip("/")
        # Drop legacy conflicting aliases normalized by Hermes (`config_model_section.py`)
        for stale_alias in ("model", "name", "api_base"):
            merged_model.pop(stale_alias, None)
        merged_model.update(model_block)
        # Avoid leaking an old cloud provider's inline api_key when switching to a keyless local URL
        if (not include_api_key) and prev_url and prev_url != base_url.strip().rstrip("/"):
            merged_model.pop("api_key", None)
        data["model"] = merged_model
        rendered = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=False)
        if not rendered.endswith("\n"):
            rendered += "\n"
    else:
        rendered = _format_hermes_yaml_snippet(
            base_url=base_url,
            model_id=model_id,
            api_key=api_key,
            include_api_key=include_api_key,
            context_length=context_length,
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(target.name + ".toxsb.tmp")
    tmp_path.write_text(rendered, encoding="utf-8", newline="\n")
    os.replace(tmp_path, target)
    action = "Updated Hermes config (preserved existing settings)" if existed else "Wrote Hermes config"
    return existed, action


def _build_harness_snippets(
    *,
    base_url: str,
    model_id: str,
    display_name: str,
    api_key: str,
    hermes_include_api_key: bool = False,
) -> dict[str, str]:
    opencode_obj = {
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "toxsb": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "ToxSB Local",
                "options": {"baseURL": base_url, "apiKey": api_key},
                "models": {
                    model_id: {
                        "name": display_name,
                        "limit": {"context": 32768, "output": 16384},
                    }
                },
            }
        },
        "model": f"toxsb/{model_id}",
    }
    continue_obj = {
        "models": [
            {
                "title": display_name,
                "provider": "openai",
                "apiBase": base_url,
                "apiKey": api_key,
                "model": model_id,
            }
        ]
    }
    return {
        "opencode": json.dumps(opencode_obj, indent=2),
        "hermes": _format_hermes_yaml_snippet(
            base_url=base_url,
            model_id=model_id,
            api_key=api_key,
            include_api_key=hermes_include_api_key,
            context_length=32768,
        ),
        "cline": (
            f"# Cline -> Settings -> API Provider: OpenAI Compatible\n"
            f"Base URL:  {base_url}\n"
            f"API Key:   {api_key}\n"
            f"Model ID:  {model_id}\n"
        ),
        "roo": (
            f"# Roo Code -> Providers -> API Provider: OpenAI Compatible\n"
            f"Base URL:          {base_url}\n"
            f"API Key:           {api_key}\n"
            f"Model:             {model_id}\n"
            f"Context Window:    32768\n"
            f"Max Output Tokens: 16384\n"
        ),
        "continue": json.dumps(continue_obj, indent=2),
        "aider": f"aider --openai-api-base {base_url} --openai-api-key {api_key} --model openai/{model_id}",
        "openai": (
            "from openai import OpenAI\n\n"
            f'client = OpenAI(base_url="{base_url}", api_key="{api_key}")\n'
            "stream = client.chat.completions.create(\n"
            f'    model="{model_id}",\n'
            '    reasoning_effort="medium",\n'
            '    messages=[{"role": "user", "content": "Write popcount32 in strict ISO C17."}],\n'
            "    stream=True,\n"
            ")\n"
            "for chunk in stream:\n"
            "    delta = chunk.choices[0].delta\n"
            "    if delta.content:\n"
            '        print(delta.content, end="", flush=True)\n'
            "print()\n"
        ),
        "curl": (
            f"curl {base_url}/chat/completions \\\n"
            f"  -H 'Content-Type: application/json' \\\n"
            f"  -H 'Authorization: Bearer {api_key}' \\\n"
            f"  -d '{{\"model\":\"{model_id}\",\"reasoning_effort\":\"medium\",\"messages\":[{{\"role\":\"user\",\"content\":\"Write popcount32 in ISO C17.\"}}]}}'"
        ),
    }


def _cmd_config(
    harness: str,
    *,
    base_url: str,
    model_alias: str = "gen4",
    model_id: str | None = None,
    api_key: str = "toxsb-local",
    write: bool = False,
    force: bool = False,
    out_path: str | None = None,
) -> int:
    h = harness.strip().lower()
    spec = _SPEC_BY_ALIAS.get(model_alias.strip().lower(), _SPEC_BY_ALIAS["gen4"])
    eff_model_id = model_id or spec.model_id
    display_name = f"ToxSB {spec.gen_label} (Local)"
    hermes_include_key = bool(api_key and api_key != "toxsb-local")
    snippets = _build_harness_snippets(
        base_url=base_url,
        model_id=eff_model_id,
        display_name=display_name,
        api_key=api_key,
        hermes_include_api_key=hermes_include_key,
    )

    if write:
        if h == "opencode":
            target = Path(out_path) if out_path else (Path.cwd() / "opencode.json")
            if target.exists() and not force:
                print(
                    f"Refusing to overwrite existing {target}. Re-run with `--force` to overwrite.",
                    file=sys.stderr,
                )
                return 1
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(snippets["opencode"] + "\n", encoding="utf-8", newline="\n")
            print(f"[ToxSB] Wrote OpenCode config -> {target}")
            return 0
        if h == "hermes":
            target = Path(out_path).expanduser() if out_path else default_hermes_config_path()
            try:
                _existed, action = _write_hermes_config(
                    target,
                    base_url=base_url,
                    model_id=eff_model_id,
                    api_key=api_key,
                    include_api_key=hermes_include_key,
                    context_length=32768,
                )
            except Exception as exc:
                print(f"[ToxSB] Failed to update Hermes config at {target}: {exc}", file=sys.stderr)
                return 1
            print(f"[ToxSB] {action} -> {target}")
            print("[ToxSB] Verify connection with `hermes doctor` or start with `hermes`.")
            return 0
        print(
            f"--write is supported for `opencode` (opencode.json) and `hermes` (config.yaml); got {harness!r}.",
            file=sys.stderr,
        )
        return 2

    if h == "all":
        for name, body in snippets.items():
            print(f"\n=== {name.upper()} ===\n{body}")
        return 0
    if h not in snippets:
        print(f"Unknown harness {harness!r}. Choose from: {', '.join(snippets.keys())}, all", file=sys.stderr)
        return 2
    print(snippets[h])
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="toxsb",
        description="ToxSB (SnowBall MoE) — fast cross-platform local OpenAI server for coding & agent harnesses.",
    )
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Launch fast OpenAI-compatible local server (CUDA Graphs + Prefix Cache).")
    p_serve.add_argument(
        "model",
        nargs="?",
        default="gen4",
        help="Model alias (`gen4`, `gen3`, `gen2`, `gen1`), local directory, or HuggingFace repo ID (default: gen4).",
    )
    p_serve.add_argument("--model-id", type=str, default=None, help="OpenAI model ID exposed at /v1/models.")
    p_serve.add_argument(
        "--quant",
        type=str,
        default="auto",
        choices=("auto", "int4_mixed", "int4_g32", "int4", "int8", "nf4", "bf16"),
    )
    p_serve.add_argument("--quant-vision", action="store_true", help="Quantize Vision tower too (saves ~0.6 GB on 8 GB GPUs).")
    p_serve.add_argument(
        "--keep-bf16-lm-head",
        action="store_true",
        help="Force lm_head + embed_tokens in BF16 (+0.62 GB VRAM on int4*; int8 and bf16 already keep BF16 by default).",
    )
    p_serve.add_argument("--no-cuda-graph", action="store_true", help="Disable Piecewise CUDA Graphs.")
    p_serve.add_argument("--no-ui", action="store_true", help="Headless API mode (disables built-in Web Chat UI).")
    p_serve.add_argument(
        "--default-cache-len",
        type=str,
        default="auto",
        help="Initial StaticHybridCache length, or 'auto' (4096 on 8-16GB CUDA VRAM with lazy auto-growth to 8K/16K/24K/32K; 16384 on >=22GB).",
    )
    p_serve.add_argument(
        "--max-cache-len",
        type=str,
        default="auto",
        help="Max CUDA-Graph StaticHybridCache cap, or 'auto' (32768 on >=10GB, 24576 on 8GB, 65536 on >=22GB).",
    )
    p_serve.add_argument("--device", type=str, default="auto", help="Device: auto | cuda | mps | cpu (default: auto).")
    p_serve.add_argument("--api-key", type=str, default=None, help="Optional Bearer API key for /v1/* endpoints.")
    p_serve.add_argument("--host", type=str, default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)

    sub.add_parser("models", help="List all 4 ToxSB generations (Gen 1..Gen 4), VRAM requirements, and local status.")
    sub.add_parser("check", help="Check OS, GPU/MPS/VRAM, fast kernels, and recommended ToxSB generation.")

    p_cfg = sub.add_parser(
        "config",
        help="Print or write config for OpenCode, Hermes, Cline, Roo Code, Continue, Aider, or OpenAI SDK.",
    )
    p_cfg.add_argument(
        "harness",
        nargs="?",
        default="all",
        help="opencode | hermes | cline | roo | continue | aider | openai | curl | all",
    )
    p_cfg.add_argument("--model", type=str, default="gen4", choices=("gen1", "gen2", "gen3", "gen4"))
    p_cfg.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    p_cfg.add_argument("--model-id", type=str, default=None, help="Override OpenAI model ID (defaults to chosen --model).")
    p_cfg.add_argument("--api-key", type=str, default="toxsb-local")
    p_cfg.add_argument(
        "--write",
        action="store_true",
        help="Write/merge config directly (`opencode` -> ./opencode.json; `hermes` -> safe `model:` merge in Hermes config.yaml).",
    )
    p_cfg.add_argument("--force", action="store_true", help="Allow `--write` to overwrite an existing config file.")
    p_cfg.add_argument("--out", type=str, default=None, help="Optional custom output file path for `--write`.")

    args = parser.parse_args(argv)
    if args.command is None or args.command == "check":
        return _cmd_check()
    if args.command == "models":
        return _cmd_models()
    if args.command == "config":
        return _cmd_config(
            args.harness,
            base_url=args.base_url,
            model_alias=args.model,
            model_id=args.model_id,
            api_key=args.api_key,
            write=bool(args.write),
            force=bool(args.force),
            out_path=args.out,
        )
    if args.command == "serve":
        model_dir, default_mid = resolve_model_target(args.model)
        mid = args.model_id or default_mid
        srv_argv = [
            "--model-dir",
            model_dir,
            "--model-id",
            mid,
            "--quant",
            args.quant,
            "--default-cache-len",
            str(args.default_cache_len),
            "--max-cache-len",
            str(args.max_cache_len),
            "--device",
            args.device,
            "--host",
            args.host,
            "--port",
            str(args.port),
        ]
        if args.api_key:
            srv_argv.extend(["--api-key", str(args.api_key)])
        if args.quant_vision:
            srv_argv.append("--quant-vision")
        if args.keep_bf16_lm_head:
            srv_argv.append("--keep-bf16-lm-head")
        if args.no_cuda_graph:
            srv_argv.append("--no-cuda-graph")
        if args.no_ui:
            srv_argv.append("--no-ui")
        from toxsb import server as toxsb_server

        old_argv = sys.argv
        try:
            sys.argv = ["toxsb-serve", *srv_argv]
            toxsb_server.main()
        finally:
            sys.argv = old_argv
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
