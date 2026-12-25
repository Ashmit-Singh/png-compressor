"""Tests for the zero-dependency first-party stdio MCP server."""

from __future__ import annotations

import io
import json

from pngc.mcp.server import handle_rpc_request, run_stdio_server
from tests.corpus_gen import gen_corpus


def _call_tool(name: str, arguments: dict) -> dict:
    resp = handle_rpc_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    assert resp is not None
    assert "result" in resp
    result = resp["result"]
    assert result["isError"] is False, result["content"]
    return json.loads(result["content"][0]["text"])


def test_mcp_initialize_tools_and_notifications() -> None:
    init = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None
    assert init["result"]["serverInfo"]["name"] == "pngc-mcp"

    assert handle_rpc_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    ping = handle_rpc_request({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert ping == {"jsonrpc": "2.0", "id": 2, "result": {}}

    listed = handle_rpc_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert listed is not None
    names = {t["name"] for t in listed["result"]["tools"]}
    assert names == {
        "compress_png",
        "compare_presets",
        "audit_png_quality",
        "list_presets_and_capabilities",
        "run_pipeline",
    }

    unknown = handle_rpc_request(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nope", "arguments": {}}}
    )
    assert unknown is not None and "error" in unknown


def test_mcp_tools_end_to_end(tmp_path) -> None:
    src = tmp_path / "shot.png"
    src.write_bytes(gen_corpus()["screenshot"])
    out = tmp_path / "shot_out.png"
    audit = tmp_path / "shot.audit.json"

    caps = _call_tool("list_presets_and_capabilities", {})
    assert caps["license_policy"]["bundled_ai_weights"] is False
    assert "forensic" in caps["presets"]
    assert caps["delivery_codecs"]["png"] is True

    comp = _call_tool(
        "compress_png",
        {
            "input_path": str(src),
            "output_path": str(out),
            "audit_path": str(audit),
            "preset": "forensic",
        },
    )
    assert out.exists() and audit.exists()
    assert comp["bit_exact"] is True
    assert comp["audit"]["schema_version"] == "1.1"

    cmp_res = _call_tool(
        "compare_presets",
        {"input_path": str(src), "presets": ["fast", "forensic", "lossy-balanced"], "goal": "archival"},
    )
    assert cmp_res["recommended"] == "forensic"
    assert len(cmp_res["results"]) == 3

    aud = _call_tool(
        "audit_png_quality",
        {"reference_path": str(src), "candidate_path": str(out), "ignore_transparent_rgb": False},
    )
    assert aud["pixels_bit_exact"] is True
    assert aud["ms_ssim"] == 1.0
    assert aud["delta_e_mean"] == 0.0

    wf_out = tmp_path / "wf_master.png"
    wf = _call_tool(
        "run_pipeline",
        {
            "input_path": str(src),
            "output_path": str(wf_out),
            "steps": [
                {"type": "validate"},
                {"type": "compress", "preset": "forensic"},
                {"type": "assert_quality", "bit_exact": True, "min_ms_ssim": 1.0, "max_delta_e_mean": 0.0},
                {"type": "emit_variant", "format": "webp", "quality": 85, "only_if_smaller": True},
                {"type": "audit"},
            ],
        },
    )
    assert wf_out.exists()
    assert len(wf["steps"]) == 5
    assert wf["audit"]["pixels_bit_exact"] is True


def test_mcp_stdio_loop_and_parse_error() -> None:
    stdin = io.StringIO(
        "{bad json\n"
        + json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        + "\n"
    )
    stdout = io.StringIO()
    run_stdio_server(stdin=stdin, stdout=stdout)
    lines = [json.loads(line) for line in stdout.getvalue().strip().splitlines()]
    assert len(lines) == 2
    assert lines[0]["error"]["code"] == -32700
    assert lines[1] == {"jsonrpc": "2.0", "id": 10, "result": {}}
