# Copyright (c) 2026 Joshua V. Dillon.
"""Test session-log file recovery against a small synthetic log."""

from pathlib import Path

import json
import sys

import pytest

from sagent.scripts.extract_write_from_session import recover_session_file


def _record(path: str, content: str, *, state: str = "done") -> dict[str, object]:
    return {
        "py/object": "ToolMessage",
        "state": state,
        "result": {"py/object": "WriteResult", "path": path, "content": content},
    }


@pytest.fixture
def session(tmp_path: Path) -> Path:
    """Write a log mixing kept, superseded, failed, and unrelated records."""
    records: list[object] = [
        _record("/p/notes.md", "old"),
        {"py/object": "AssistantMessage", "text": "hi"},
        ["not", "a", "record"],
        {"py/object": "ToolMessage", "state": "done", "result": "text"},
        {"py/object": "UserMessage", "state": "done", "result": {}},
        _record("/p/notes.md", "\u00e9t\u00e9\n\n"),
        _record("/p/notes.md", "failed", state="error"),
        _record("/p/run.sh", "#!/bin/sh\necho hi\n"),
        _record("/p/Makefile", "all:\n\ttrue\n"),
        _record("/p/empty", "full"),
        _record("/p/empty", ""),
    ]
    path = tmp_path / "session.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("/p/notes.md", "\u00e9t\u00e9\n\n"),
        ("/p/run.sh", "#!/bin/sh\necho hi\n"),
        ("/p/Makefile", "all:\n\ttrue\n"),
        ("/p/empty", ""),
    ],
)
def test_last_write_returns_latest_successful_content(
    session: Path,
    source: str,
    expected: str,
) -> None:
    """Any file type; later failed writes do not displace an earlier success."""
    assert recover_session_file.last_write(session, source=source) == expected


def test_last_write_rejects_missing_source_and_bad_json(session: Path) -> None:
    """Report absent writes and name the malformed line."""
    with pytest.raises(LookupError, match="/p/missing"):
        recover_session_file.last_write(session, source="/p/missing")
    with session.open("a", encoding="utf-8") as log:
        log.write("{not JSON}\n")
    with pytest.raises(ValueError, match="line 12"):
        recover_session_file.last_write(session, source="/p/notes.md")


def test_main_writes_private_file_and_refuses_overwrite(
    session: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Create a 0600 UTF-8 file; a second run leaves it unchanged."""
    output = session.with_name("notes.md")
    argv = ["recover_session_file.py", str(session), "/p/notes.md", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    assert recover_session_file.main() == 0
    assert output.read_bytes() == "\u00e9t\u00e9\n\n".encode()
    assert output.stat().st_mode & 0o777 == 0o600
    output.write_bytes(b"keep")
    with pytest.raises(SystemExit) as exit_info:
        recover_session_file.main()
    assert exit_info.value.code == 1
    assert output.read_bytes() == b"keep"
    assert "File exists" in capsys.readouterr().err


def test_main_creates_nothing_when_source_missing(
    session: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed lookup leaves no destination behind."""
    output = session.with_name("missing")
    argv = ["recover_session_file.py", str(session), "/p/missing", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        recover_session_file.main()
    assert exit_info.value.code == 1
    assert not output.exists()


def test_main_help_shows_prose_without_shell_lines(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Help keeps the whole docstring prose and drops the polyglot exec line."""
    monkeypatch.setattr(sys, "argv", ["recover_session_file.py", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        recover_session_file.main()
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert "\nRecover the last successful Write of a file" in out
    assert "\nMatches ORIGINAL_PATH exactly as logged." in out
    assert "\n  recover_session_file.py session.jsonl /project/notes.md" in out
    assert "--frozen" not in out


def test_main_help_without_docstring(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Under ``python -OO`` the docstring is gone; help still works."""
    monkeypatch.setattr(recover_session_file, "__doc__", None)
    monkeypatch.setattr(sys, "argv", ["recover_session_file.py", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        recover_session_file.main()
    assert exit_info.value.code == 0
    assert "Recover" not in capsys.readouterr().out


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
