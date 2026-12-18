"""Log compaction, token-budget and artifact-offload unit tests."""

from __future__ import annotations

from pathlib import Path

from cli import compactor


def test_strip_ansi() -> None:
    assert compactor.strip_ansi("\x1b[31mERROR\x1b[0m\n") == "ERROR\n"


def test_collapse_repeats() -> None:
    lines = ["a", "a", "a", "a", "b", "c", "c", "c"]
    assert compactor.collapse_repeats(lines) == ["[repeated 4x] a", "b", "[repeated 3x] c"]


def test_error_lines_include_context() -> None:
    lines = ["start", "ctx1", "ctx2", "ERROR: disk full", "ctx3", "ctx4", "end"]
    selected = compactor.error_lines(lines)
    assert "ERROR: disk full" in selected
    assert "ctx2" in selected and "ctx3" in selected
    assert "start" not in selected


def test_compact_offloads_artifact_and_bounds_envelope(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ORCHESTRATOR_RUN_DIR", str(tmp_path / "runs"))
    stdout = "\n".join(f"line {i}" for i in range(400))
    stderr = "ERROR: something failed\n" + "\n".join(f"detail {i}" for i in range(200))
    result = compactor.compact(stdout, stderr, 1, goal="check disk")

    artifact = Path(result.artifact_path)
    assert artifact.exists()
    assert "line 0" in artifact.read_text()
    assert "ERROR: something failed" in artifact.read_text()
    assert result.token_count <= compactor.MAX_ENVELOPE_TOKENS
    assert "exit_code=1" in result.envelope
    assert str(artifact) in result.envelope
    assert "ERROR: something failed" in result.envelope


def test_compact_small_output() -> None:
    result = compactor.compact("ok\n", "", 0)
    assert result.token_count <= compactor.MAX_ENVELOPE_TOKENS
    assert "exit_code=0" in result.envelope
    assert not result.truncated
