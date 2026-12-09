#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# Copyright (c) 2026 Joshua V. Dillon
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Recover the last successful Write of a file from an sagent session log.

Matches ORIGINAL_PATH exactly as logged. Edits made after that Write are not
replayed. NEW_FILE must not exist; it is created with mode 0600.

Examples:
  recover_session_file.py session.jsonl /project/notes.md notes.md

'''
# fmt: on

from pathlib import Path
from typing import Protocol, cast

import argparse
import os

from treekle import from_plain, json_loads


def main() -> int:
    """Run the program.

    Returns:
        exit_code: Zero once ``new_file`` holds the recovered content.

    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 2)[2] if __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args())
    try:
        content = last_write(flags.session, source=flags.original_path)
        write_private(flags.new_file, content=content)
    except (OSError, LookupError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


class Flags(Protocol):
    """Parsed command-line flags."""

    session: Path
    original_path: str
    new_file: Path


def last_write(session: Path, *, source: str) -> str:
    """Return the content of the last successful Write of ``source`` in ``session``.

    Args:
        session: Sagent session log, one JSON record per line.
        source: Path exactly as the Write logged it.

    Returns:
        content: Text of the latest successful Write.

    Raises:
        ValueError: A log line is not JSON.
        LookupError: No successful Write of ``source`` exists.

    """
    content = None
    with session.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            try:
                record = json_loads(line)
            except ValueError as error:
                raise ValueError(
                    f"Invalid JSON in {session} at line {number}.",
                ) from error
            written = _write_content(record, source=source)
            if written is not None:
                content = written
    if content is None:
        raise LookupError(f"No successful Write for {source}.")
    return content


def write_private(path: Path, *, content: str) -> None:
    """Create ``path`` with mode 0600 and write ``content``; refuse to overwrite."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as output:
        output.write(content.encode())


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("session", type=Path, help="Session log (.jsonl).")
    parser.add_argument("original_path", help="Path as the Write logged it.")
    parser.add_argument("new_file", type=Path, help="Destination; must not exist.")


def _write_content(record: object, *, source: str) -> str | None:
    """Return the Write content in ``record`` when it wrote ``source`` successfully."""
    # Records carry sagent's `py/object` tags, which a typed treekle read would
    # resolve as classes; read the plain tree instead.
    if not isinstance(record, dict):
        return None
    record = cast(dict[str, object], record)
    if record.get("py/object") != "ToolMessage" or record.get("state") != "done":
        return None
    result = record.get("result")
    if not isinstance(result, dict):
        return None
    result = cast(dict[str, object], result)
    if result.get("py/object") != "WriteResult" or result.get("path") != source:
        return None
    return from_plain(result.get("content"), str)


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
