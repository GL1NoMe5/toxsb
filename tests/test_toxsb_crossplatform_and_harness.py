"""Cross-platform CLI, OpenAI streaming tool-call contract, auth, and packaging tests for ToxSB."""

from __future__ import annotations

import json
import sys
import threading
import tomllib
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

_LAB_ROOT = Path(__file__).resolve().parent.parent
if str(_LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_LAB_ROOT))

from toxsb import cli as toxsb_cli
from toxsb.fast_decode import FastDecodeResult
from toxsb.server import _StreamThinkAndToolSplitter, make_handler


def _feed_char_by_char(splitter: _StreamThinkAndToolSplitter, text: str) -> list[tuple[str, Any]]:
    events: list[tuple[str, Any]] = []
    for ch in text:
        events.extend(splitter.feed(ch))
    events.extend(splitter.flush())
    return events


def _collect_streams(events: list[tuple[str, Any]]) -> tuple[str, str, list[dict[str, Any]]]:
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for field, val in events:
        if field == "reasoning_content":
            reasoning_parts.append(str(val))
        elif field == "content":
            content_parts.append(str(val))
        elif field == "tool_calls":
            tool_calls.extend(val)
    return "".join(reasoning_parts), "".join(content_parts), tool_calls


def test_stream_splitter_plain_text_and_think_answer() -> None:
    # 1. Plain text (no think, no tools)
    sp1 = _StreamThinkAndToolSplitter(starts_inside_think=False)
    r1, c1, tc1 = _collect_streams(_feed_char_by_char(sp1, "Hello, std::vector<int> & <div>!"))
    assert r1 == ""
    assert c1 == "Hello, std::vector<int> & <div>!"
    assert tc1 == []

    # 2. Think + answer (also mentions <tool_call> inside <think> which MUST stay in reasoning_content!)
    sp2 = _StreamThinkAndToolSplitter(starts_inside_think=True)
    raw = "Plan: maybe use <tool_call> later.\n</think>\nFinal clean answer."
    r2, c2, tc2 = _collect_streams(_feed_char_by_char(sp2, raw))
    assert "<tool_call>" in r2
    assert c2 == "Final clean answer."
    assert tc2 == []


def test_stream_splitter_single_and_double_tool_calls_char_sliced_no_xml_leak() -> None:
    # 1. Single XML tool call preceded by prose, sliced 1 char at a time
    sp1 = _StreamThinkAndToolSplitter(starts_inside_think=True)
    raw1 = (
        "Let me inspect the C file.\n</think>\n"
        "Reading `main.c` now.\n"
        "<tool_call>\n"
        "<function=read_file>\n"
        "<parameter=path>src/main.c</parameter>\n"
        "<parameter=start_line>1</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    r1, c1, tc1 = _collect_streams(_feed_char_by_char(sp1, raw1))
    assert "inspect the C file" in r1
    assert c1 == "Reading `main.c` now.\n"
    for forbidden in ("<tool_call>", "</tool_call>", "<function=", "<parameter="):
        assert forbidden not in c1, f"XML leaked into content: {c1!r}"
    assert len(tc1) == 1
    assert tc1[0]["index"] == 0
    assert tc1[0]["type"] == "function"
    assert tc1[0]["function"]["name"] == "read_file"
    assert json.loads(tc1[0]["function"]["arguments"]) == {"path": "src/main.c", "start_line": "1"}

    # 2. Two consecutive tool calls (XML + mixed-case JSON fallback), sliced 1 char at a time
    sp2 = _StreamThinkAndToolSplitter(starts_inside_think=False)
    raw2 = (
        "<tool_call>\n<function=grep>\n<parameter=pattern>TODO</parameter>\n</function>\n</tool_call>\n"
        "<TOOL_CALL>{\"name\": \"run_tests\", \"arguments\": {\"fast\": true}}</TOOL_CALL>"
    )
    r2, c2, tc2 = _collect_streams(_feed_char_by_char(sp2, raw2))
    assert r2 == ""
    assert c2 == ""
    assert len(tc2) == 2
    assert [t["index"] for t in tc2] == [0, 1]
    assert tc2[0]["function"]["name"] == "grep"
    assert json.loads(tc2[0]["function"]["arguments"]) == {"pattern": "TODO"}
    assert tc2[1]["function"]["name"] == "run_tests"
    assert json.loads(tc2[1]["function"]["arguments"]) == {"fast": True}


def test_stream_splitter_unclosed_tool_call_and_disabled_tools() -> None:
    # 1. Unclosed <tool_call> (e.g., max_tokens truncation) flushes cleanly as content at EOF
    sp = _StreamThinkAndToolSplitter(starts_inside_think=False)
    partial = "Start. <tool_call>\n<function=edit_file>\n<parameter=path>a.py"
    mid_events: list[tuple[str, Any]] = []
    for ch in partial:
        mid_events.extend(sp.feed(ch))
    _, mid_content, mid_tcs = _collect_streams(mid_events)
    assert mid_content == "Start. "
    assert mid_tcs == []

    flushed = sp.flush()
    _, flush_content, flush_tcs = _collect_streams(flushed)
    assert flush_tcs == []
    assert flush_content == "<tool_call>\n<function=edit_file>\n<parameter=path>a.py"

    # 2. Trailing partial `<tool_` tag at EOF flushes cleanly
    sp_partial_tag = _StreamThinkAndToolSplitter(starts_inside_think=False)
    _, c_part, tc_part = _collect_streams(_feed_char_by_char(sp_partial_tag, "Example <tool_"))
    assert c_part == "Example <tool_"
    assert tc_part == []

    # 3. enable_tools=False (tool_choice="none") passes XML verbatim as content
    sp_off = _StreamThinkAndToolSplitter(starts_inside_think=False, enable_tools=False)
    raw = "<tool_call><function=foo><parameter=x>1</parameter></function></tool_call>"
    _, c_off, tc_off = _collect_streams(_feed_char_by_char(sp_off, raw))
    assert c_off == raw
    assert tc_off == []


class _FakeModel:
    def get_toxsb_expert_telemetry(self) -> dict[str, Any]:
        return {"experts": {"E0_ISO_C": 0.0, "E3_Repo_SWE": 1.0}}


class _FakeFastDecoder:
    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text

    def generate(self, model_inputs: dict[str, Any], **kwargs: Any) -> FastDecodeResult:
        on_chunk = kwargs.get("on_text_chunk")
        if callable(on_chunk):
            # Stream in small 3-char chunks to stress tag-boundary splitting over real HTTP SSE!
            for i in range(0, len(self.reply_text), 3):
                on_chunk(self.reply_text[i : i + 3])
        return FastDecodeResult(
            text=self.reply_text,
            generated_ids=[1, 2, 3],
            prompt_tokens=12,
            cached_prompt_tokens=0,
            completion_tokens=max(1, len(self.reply_text) // 4),
            hit_max_tokens=False,
            stopped_by_sequence=None,
            thinking_forced_close=False,
            prefill_sec=0.01,
            decode_sec=0.02,
            total_sec=0.03,
            used_cuda_graph=False,
        )


class _FakeEngine:
    def __init__(self, reply_text: str, *, model_id: str = "toxsb-gen4") -> None:
        self.model_id = model_id
        self.created_at = 1770000000
        self.lock = threading.Lock()
        self.model = _FakeModel()
        self.eos_token_ids = [0]
        self.fast_decoder = _FakeFastDecoder(reply_text)
        self.seen_prepare_tools: list[Any] = []

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "model": self.model_id}

    def prepare_inputs(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool = True,
    ) -> tuple[dict[str, Any], int, bool, int | None, int | None]:
        self.seen_prepare_tools.append(tools)
        return {"input_ids": None}, 12, bool(enable_thinking), None, None

    def build_thinking_controller(
        self,
        *,
        starts_inside_think: bool,
        max_tokens: int,
        thinking_budget: int | None,
    ) -> tuple[int, None]:
        return int(max_tokens), None


def _start_test_server(engine: _FakeEngine, *, api_key: str | None = None) -> tuple[ThreadingHTTPServer, str]:
    handler_cls = make_handler(engine, enable_ui=False, api_key=api_key)  # type: ignore[arg-type]
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


def _http_req(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Content-Type": "application/json"} if data is not None else {}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return int(resp.status), resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return int(err.code), err.read().decode("utf-8")


def test_http_models_by_id_streaming_tool_calls_tool_choice_none_and_api_key() -> None:
    tool_reply = (
        "Thinking step.\n</think>\n"
        "Calling tool.\n"
        "<tool_call>\n<function=list_files>\n<parameter=dir>.</parameter>\n</function>\n</tool_call>"
    )
    engine = _FakeEngine(tool_reply, model_id="toxsb-gen4")
    srv, base = _start_test_server(engine, api_key="top-secret-key")
    try:
        # 1. /health requires no auth
        code, body = _http_req(f"{base}/health")
        assert code == 200
        assert json.loads(body)["status"] == "ok"

        # 2. Auth rejection on /v1/models and /v1/models/{id}
        code, _ = _http_req(f"{base}/v1/models")
        assert code == 401
        code, _ = _http_req(f"{base}/v1/models/toxsb-gen4", headers={"Authorization": "Bearer wrong"})
        assert code == 401

        auth_hdr = {"Authorization": "Bearer top-secret-key"}
        # 3. GET /v1/models/{model_id} -> 200; unknown id -> 404
        code, body = _http_req(f"{base}/v1/models/toxsb-gen4", headers=auth_hdr)
        assert code == 200
        mobj = json.loads(body)
        assert mobj["id"] == "toxsb-gen4"
        assert mobj["object"] == "model"
        assert int(mobj["max_model_len"]) >= 16384
        assert int(mobj["context_length"]) == int(mobj["max_model_len"])

        code, _ = _http_req(f"{base}/v1/models/nonexistent-model", headers=auth_hdr)
        assert code == 404

        # 4. Streaming chat completion with tool_calls: ZERO XML leak + ZERO duplicate final tool_calls
        tools_spec = [{"type": "function", "function": {"name": "list_files", "parameters": {"type": "object"}}}]
        code, sse_raw = _http_req(
            f"{base}/v1/chat/completions",
            method="POST",
            headers=auth_hdr,
            payload={
                "model": "toxsb-gen4",
                "messages": [{"role": "user", "content": "List files"}],
                "tools": tools_spec,
                "stream": True,
            },
        )
        assert code == 200
        assert engine.seen_prepare_tools[-1] == tools_spec

        chunks = []
        saw_done = False
        for line in sse_raw.splitlines():
            if not line.startswith("data: "):
                continue
            val = line[6:].strip()
            if val == "[DONE]":
                saw_done = True
                continue
            chunks.append(json.loads(val))
        assert saw_done

        streamed_reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
        streamed_content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        streamed_tcs: list[dict[str, Any]] = []
        for c in chunks:
            d_tcs = c["choices"][0]["delta"].get("tool_calls")
            if d_tcs:
                streamed_tcs.extend(d_tcs)

        assert "Thinking step." in streamed_reasoning
        assert streamed_content == "Calling tool.\n"
        assert "<tool_call>" not in streamed_content
        assert "<function=" not in streamed_content
        assert len(streamed_tcs) == 1, f"Expected exactly 1 tool_call (no duplicate!), got {streamed_tcs}"
        assert streamed_tcs[0]["index"] == 0
        assert streamed_tcs[0]["function"]["name"] == "list_files"
        assert chunks[-1]["choices"][0]["delta"] == {}
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"

        # 5. tool_choice == "none" MUST omit tools from prepare_inputs and suppress tool_calls parsing
        engine.fast_decoder.reply_text = "Just text without calling tools."
        code, body = _http_req(
            f"{base}/v1/chat/completions",
            method="POST",
            headers=auth_hdr,
            payload={
                "model": "toxsb-gen4",
                "messages": [{"role": "user", "content": "Hi"}],
                "tools": tools_spec,
                "tool_choice": "none",
                "enable_thinking": False,
                "stream": False,
            },
        )
        assert code == 200
        assert engine.seen_prepare_tools[-1] is None
        resp_obj = json.loads(body)
        assert resp_obj["choices"][0]["finish_reason"] == "stop"
        assert "tool_calls" not in resp_obj["choices"][0]["message"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_models_check_and_config_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. `toxsb models`
    rc = toxsb_cli.main(["models"])
    assert rc == 0
    out_models = capsys.readouterr().out
    for token in ("gen1", "gen2", "gen3", "gen4", "5.34B", "6.48B", "7.95B", "9.08B"):
        assert token in out_models

    # 2. `toxsb check`
    rc = toxsb_cli.main(["check"])
    assert rc == 0
    out_check = capsys.readouterr().out
    for token in ("OS / Arch:", "Python:", "PyTorch:", "Auto Device:", "Recommended:", "ToxSB Generations:"):
        assert token in out_check

    # 3. `toxsb config roo` & `toxsb config openai`
    rc = toxsb_cli.main(["config", "roo", "--model", "gen3"])
    assert rc == 0
    out_roo = capsys.readouterr().out
    assert "toxsb-gen3" in out_roo
    assert "Roo Code" in out_roo

    rc = toxsb_cli.main(["config", "openai", "--model", "gen1"])
    assert rc == 0
    out_openai = capsys.readouterr().out
    assert "from openai import OpenAI" in out_openai
    assert 'model="toxsb-gen1"' in out_openai

    # 4. `toxsb config opencode --model gen2 --write` with overwrite protection + --force
    monkeypatch.chdir(tmp_path)
    rc = toxsb_cli.main(["config", "opencode", "--model", "gen2", "--write"])
    assert rc == 0
    cfg_path = tmp_path / "opencode.json"
    assert cfg_path.is_file()
    raw_bytes = cfg_path.read_bytes()
    assert b"\r" not in raw_bytes
    cfg = json.loads(raw_bytes.decode("utf-8"))
    assert cfg["model"] == "toxsb/toxsb-gen2"
    assert "toxsb-gen2" in cfg["provider"]["toxsb"]["models"]
    assert "Gen 2 v1.0" in cfg["provider"]["toxsb"]["models"]["toxsb-gen2"]["name"]

    # Second write without --force must refuse cleanly
    rc = toxsb_cli.main(["config", "opencode", "--model", "gen4", "--write"])
    assert rc == 1
    assert json.loads(cfg_path.read_text(encoding="utf-8"))["model"] == "toxsb/toxsb-gen2"

    # With --force it overwrites cleanly
    rc = toxsb_cli.main(["config", "opencode", "--model", "gen4", "--write", "--force"])
    assert rc == 0
    assert json.loads(cfg_path.read_text(encoding="utf-8"))["model"] == "toxsb/toxsb-gen4"


def test_cli_hermes_config_print_and_safe_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import yaml

    # 1. Print snippet (`toxsb config hermes`)
    rc = toxsb_cli.main(["config", "hermes", "--model", "gen4"])
    assert rc == 0
    out_h = capsys.readouterr().out
    assert "provider: custom" in out_h
    assert "default: toxsb-gen4" in out_h
    assert "base_url: http://127.0.0.1:8000/v1" in out_h
    assert "api_mode: chat_completions" in out_h
    assert "hermes model" in out_h
    parsed_snippet = yaml.safe_load(out_h)
    assert parsed_snippet["model"]["provider"] == "custom"
    assert parsed_snippet["model"]["default"] == "toxsb-gen4"
    assert "api_key" not in parsed_snippet["model"]

    # 2. Fresh write respecting HERMES_HOME
    hermes_home = tmp_path / "hermes_home"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    assert toxsb_cli.default_hermes_config_path() == hermes_home / "config.yaml"

    rc = toxsb_cli.main(["config", "hermes", "--model", "gen3", "--write"])
    assert rc == 0
    cfg_file = hermes_home / "config.yaml"
    assert cfg_file.is_file()
    raw = cfg_file.read_bytes()
    assert b"\r" not in raw
    fresh = yaml.safe_load(raw.decode("utf-8"))
    assert fresh["model"]["provider"] == "custom"
    assert fresh["model"]["default"] == "toxsb-gen3"
    assert fresh["model"]["api_mode"] == "chat_completions"

    # 3. Safe merge on pre-existing Hermes config with unrelated settings + legacy aliases + old cloud key
    existing_cfg = {
        "_config_version": 58,
        "database": {"journal_mode": "wal"},
        "toolsets": ["hermes-cli", "mcp-custom"],
        "agent": {"max_turns": 40},
        "model": {
            "provider": "openrouter",
            "model": "anthropic/claude-opus-4.6",
            "api_base": "https://openrouter.ai/api/v1",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": "sk-or-v1-old-cloud-secret",
            "streaming": True,
        },
        "providers": {"other_gw": {"base_url": "https://gw.example.com/v1"}},
    }
    cfg_file.write_text(yaml.safe_dump(existing_cfg, sort_keys=False), encoding="utf-8", newline="\n")

    rc = toxsb_cli.main(["config", "hermes", "--model", "gen4", "--write"])
    assert rc == 0
    merged_bytes = cfg_file.read_bytes()
    assert b"\r" not in merged_bytes
    merged = yaml.safe_load(merged_bytes.decode("utf-8"))
    # Preserved unrelated top-level and model keys!
    assert merged["_config_version"] == 58
    assert merged["database"] == {"journal_mode": "wal"}
    assert merged["toolsets"] == ["hermes-cli", "mcp-custom"]
    assert merged["agent"] == {"max_turns": 40}
    assert merged["providers"]["other_gw"]["base_url"] == "https://gw.example.com/v1"
    assert merged["model"]["streaming"] is True
    # Updated canonical model fields & dropped stale aliases/old cloud api_key!
    assert merged["model"]["provider"] == "custom"
    assert merged["model"]["default"] == "toxsb-gen4"
    assert merged["model"]["base_url"] == "http://127.0.0.1:8000/v1"
    assert merged["model"]["api_mode"] == "chat_completions"
    assert merged["model"]["context_length"] == 32768
    assert "model" not in merged["model"]
    assert "api_base" not in merged["model"]
    assert "api_key" not in merged["model"]

    # 4. Explicit custom --api-key is written into model.api_key
    rc = toxsb_cli.main(["config", "hermes", "--model", "gen4", "--api-key", "my-local-secret", "--write"])
    assert rc == 0
    with_key = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    assert with_key["model"]["api_key"] == "my-local-secret"
    assert with_key["toolsets"] == ["hermes-cli", "mcp-custom"]

    # 5. Non-mapping YAML file is refused cleanly without overwriting
    bad_file = tmp_path / "bad_hermes.yaml"
    bad_file.write_text("- not\n- a\n- mapping\n", encoding="utf-8")
    rc = toxsb_cli.main(["config", "hermes", "--write", "--out", str(bad_file)])
    assert rc == 1
    assert bad_file.read_text(encoding="utf-8").startswith("- not")


def test_cache_bucket_selection_never_clamps_below_required() -> None:
    from toxsb.fast_decode import _select_cache_bucket, choose_default_cache_limits

    assert _select_cache_bucket(1500, max_cap=32768) == 2048
    assert _select_cache_bucket(8192, max_cap=32768) == 8192
    assert _select_cache_bucket(10500, max_cap=32768) == 16384
    assert _select_cache_bucket(18000, max_cap=32768) == 24576
    assert _select_cache_bucket(25000, max_cap=32768) == 32768
    # Crucial regression check: if required_len > max_cap, NEVER clamp below required_len!
    assert _select_cache_bucket(20000, max_cap=16384) == 20000
    assert _select_cache_bucket(40000, max_cap=32768) == 40000

    dlen, mcap = choose_default_cache_limits("cpu")
    assert dlen == 8192 and mcap == 16384


def test_splitk_gqa_decode_attention_matches_sdpa_with_empty_splits() -> None:
    import torch
    import torch.nn.functional as F

    from toxsb.fast_kernels import torch_splitk_gqa_decode_attention

    torch.manual_seed(42)
    n_kv, g, D, L = 4, 4, 64, 4096
    scale = D ** -0.5
    q = torch.randn(1, n_kv * g, 1, D, dtype=torch.float32)
    k = torch.randn(1, n_kv, L, D, dtype=torch.float32)
    v = torch.randn(1, n_kv, L, D, dtype=torch.float32)
    mask = torch.full((1, 1, 1, L), float("-inf"), dtype=torch.float32)
    mask[:, :, :, :317] = 0.0  # Leaves >90% of splits completely masked (-inf)

    got = torch_splitk_gqa_decode_attention(q, k, v, mask, num_key_value_groups=g, scaling=scale)
    q_pk = q.view(1, n_kv, g, D)
    m_pk = mask.expand(1, 1, g, L)
    ref = F.scaled_dot_product_attention(q_pk, k, v, attn_mask=m_pk, scale=scale).reshape(1, n_kv * g, 1, D).transpose(1, 2)
    assert torch.isfinite(got).all()
    assert (got - ref).abs().max().item() < 1e-5


def test_resolve_model_target_local_hf_namespace_and_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Local directory resolves directly
    local_dir = tmp_path / "My_Local_Model"
    local_dir.mkdir()
    resolved, slug = toxsb_cli.resolve_model_target(str(local_dir))
    assert Path(resolved) == local_dir.resolve()
    assert slug == "my-local-model"

    # Isolate alias resolution from repo checkpoints
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(toxsb_cli, "_PKG_PARENT", tmp_path)
    monkeypatch.setattr(toxsb_cli, "DEFAULT_HF_NAMESPACE", None)
    monkeypatch.delenv("TOXSB_HF_NAMESPACE", raising=False)

    # 2. Missing local alias + unset namespace prints actionable HF/path instructions
    with pytest.raises(FileNotFoundError, match=r"toxsb serve ToxGl/ToxSB-Gen4-v1\.0"):
        toxsb_cli.resolve_model_target("gen4")

    # 3. With TOXSB_HF_NAMESPACE set, delegates cleanly to HF download helper
    seen_repos: list[str] = []

    def _fake_download(repo_id: str) -> str:
        seen_repos.append(repo_id)
        return str(tmp_path / "hf_cache" / repo_id.replace("/", "__"))

    monkeypatch.setattr(toxsb_cli, "_download_hf_repo", _fake_download)
    monkeypatch.setenv("TOXSB_HF_NAMESPACE", "toxsb-org")
    dl_dir, mid = toxsb_cli.resolve_model_target("gen4")
    assert seen_repos == ["toxsb-org/ToxSB-Gen4-v1.0"]
    assert mid == "toxsb-gen4"
    assert dl_dir.endswith("toxsb-org__ToxSB-Gen4-v1.0")

    # 4. Explicit HF repo ID resolves cleanly
    dl_dir2, mid2 = toxsb_cli.resolve_model_target("alice/ToxSB-Gen2-v1.0")
    assert seen_repos[-1] == "alice/ToxSB-Gen2-v1.0"
    assert mid2 == "toxsb-gen2-v1.0"
    assert dl_dir2.endswith("alice__ToxSB-Gen2-v1.0")

    # 5. Nonexistent Windows-style drive path with `/` must NOT trigger HF download
    with pytest.raises(FileNotFoundError):
        toxsb_cli.resolve_model_target("Z:/nonexistent/path")
    assert len(seen_repos) == 2


def test_packaging_metadata_license_and_installers_lf_clean() -> None:
    expected_files = (
        _LAB_ROOT / "pyproject.toml",
        _LAB_ROOT / "LICENSE",
        _LAB_ROOT / "NOTICE",
        _LAB_ROOT / "install.ps1",
        _LAB_ROOT / "run_toxsb.ps1",
        _LAB_ROOT / "install.sh",
    )
    for fpath in expected_files:
        assert fpath.is_file(), f"Missing release file: {fpath}"
        raw = fpath.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {fpath.name}; expected pure LF (CR=0)"

    proj = tomllib.loads((_LAB_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert proj["project"]["name"] == "toxsb"
    assert proj["project"]["version"] == "1.0.0"
    assert proj["project"]["scripts"]["toxsb"] == "toxsb.cli:main"
    assert proj["tool"]["setuptools"]["packages"]["find"]["include"] == ["toxsb*"]
    assert proj["tool"]["setuptools"]["package-data"]["toxsb"] == ["web/*.html"]
    assert "Qwen/Qwen3.5-4B" in (_LAB_ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "Apache License" in (_LAB_ROOT / "LICENSE").read_text(encoding="utf-8")
