"""Unit tests for the pngc CLI sharing the core compression engine."""

from __future__ import annotations

from typer.testing import CliRunner

from pngc.cli.main import app
from tests.corpus_gen import gen_corpus

runner = CliRunner()


def test_cli_lossless_and_lossy(tmp_path) -> None:
    in_file = tmp_path / "shot.png"
    in_file.write_bytes(gen_corpus()["screenshot"])

    out_lossless = tmp_path / "shot_fast.png"
    res1 = runner.invoke(
        app,
        ["compress", str(in_file), "--preset", "fast", "-o", str(out_lossless)],
    )
    assert res1.exit_code == 0, res1.output
    assert out_lossless.exists()
    assert out_lossless.stat().st_size <= in_file.stat().st_size

    out_lossy = tmp_path / "shot_lossy.png"
    res2 = runner.invoke(
        app,
        ["compress", str(in_file), "--preset", "max", "--lossy", "90", "-o", str(out_lossy)],
    )
    assert res2.exit_code == 0, res2.output
    assert out_lossy.exists()
    assert out_lossy.stat().st_size <= in_file.stat().st_size

    import json

    out_forensic = tmp_path / "shot_forensic.png"
    audit_file = tmp_path / "shot_forensic.audit.json"
    res3 = runner.invoke(
        app,
        [
            "compress",
            str(in_file),
            "--preset",
            "forensic",
            "-o",
            str(out_forensic),
            "--audit",
            str(audit_file),
        ],
    )
    assert res3.exit_code == 0, res3.output
    assert out_forensic.exists() and audit_file.exists()
    receipt = json.loads(audit_file.read_text(encoding="utf-8"))
    assert receipt["preset"] == "forensic"
    assert receipt["pixels_bit_exact"] is True
    assert receipt["deterministic"] is True
    assert receipt["input_pixel_sha256"] == receipt["output_pixel_sha256"]
