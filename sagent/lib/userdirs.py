"""Utilities for per-user filesystem locations following OS conventions.

These helpers satisfy the XDG Base Directory Specification:
https://specifications.freedesktop.org/basedir/latest/

Each function returns a BASE directory and takes no arguments. The
namespace is a path segment the caller joins, exactly like every other
segment::

    config_dir() / "rekursiv-ai" / "secrets"
    cache_dir() / "uv"                          # another vendor's dir

Each reads one environment variable and falls back to a platform default
when it is unset *or empty*, per spec:

==========  =================  ==============  =============================
Function    Env var (POSIX)    Linux/BSD       macOS
==========  =================  ==============  =============================
data_dir    XDG_DATA_HOME      ~/.local/share  ~/Library/Application Support
config_dir  XDG_CONFIG_HOME    ~/.config       ~/Library/Application Support
cache_dir   XDG_CACHE_HOME     ~/.cache        ~/Library/Caches
state_dir   XDG_STATE_HOME     ~/.local/state  ~/Library/Application Support
==========  =================  ==============  =============================

On Windows all four read ``LOCALAPPDATA`` (default ``~/AppData/Local``) and
ignore the XDG variables. That branch reads the variable rather than calling
``SHGetKnownFolderPath``, so AppData redirected via group policy is not
detected -- acceptable for development tools, not for shipped end-user
software.

Windows convention places a ``Cache`` leaf *below* the application name
(``…/Local/<app>/Cache``). A base directory has no application name to sit
above, so that leaf is not expressible here and ``cache_dir`` returns the
same ``LOCALAPPDATA`` root as the others. No shell caller runs on Windows
(see ``userdirs.sh``), and callers that care can append ``"Cache"`` after
their own namespace segment.

Two deliberate deviations from the specification:

* A relative ``XDG_*_HOME`` is honored, where the spec says to treat it as
  invalid and ignore it. Tests and sandboxes point these at relative scratch
  dirs, and silently substituting ``$HOME`` would write outside the sandbox --
  a wrong path that is loud beats a right-looking one that escapes isolation.
* The ``XDG_*`` variables are honored on macOS too, ahead of
  ``Library/Application Support``. The spec is silent on macOS; an operator who
  exports the variable means it on every platform.

Consequently the returned path is absolute only when the consulted variable is
absolute, which is the usual case but not guaranteed.

Note: we opted to not use the third-party ``platformdirs`` because we only need
a very tiny surface: four base directories on Linux, macOS, and Windows.
"""

# house-ignore[xdg-literal] -- This module IS the one place that derives the XDG layout.

from __future__ import annotations

from pathlib import Path
from typing import Final

import os
import sys


__all__ = [
    "RUNTIME_DIR_VARIABLE",
    "base_dir_variables",
    "cache_dir",
    "config_dir",
    "data_dir",
    "relocated_base_dir_variables",
    "runtime_dir_variables",
    "state_dir",
]

RUNTIME_DIR_VARIABLE: Final = "XDG_RUNTIME_DIR"
"""The variable naming a login session's runtime folder, which ends with it."""


def data_dir(*, platform: str | None = None) -> Path:
    """Resolve the per-user data base directory.

    Holds user-specific data files: the durable, portable content a user would
    expect to keep -- the things worth backing up and carrying to another
    machine. State that is merely resumable belongs in :func:`state_dir`, and
    regenerable content in :func:`cache_dir`.

    Reads ``XDG_DATA_HOME``, or ``LOCALAPPDATA`` on Windows.

    Args:
      platform: ``sys.platform`` string. Override for testing; ``None``
        reads ``sys.platform`` at CALL time. A ``= sys.platform`` default
        would bind at import, freezing the value before any monkeypatch.

    Returns:
      path: The data base directory, absolute unless the consulted
        environment variable was relative. Join your own namespace segment;
        nothing is created.

    References:
      https://specifications.freedesktop.org/basedir/latest/

    """
    platform = platform or sys.platform
    if platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")  # noqa: TID251 -- this module IS the userdirs layout.
    if xdg_data_home := _env("XDG_DATA_HOME"):
        return Path(xdg_data_home)
    if platform == "darwin":
        return Path.home() / "Library" / "Application Support"  # noqa: TID251 -- this module IS the userdirs layout.
    return Path.home() / ".local" / "share"  # noqa: TID251 -- this module IS the userdirs layout.


def config_dir(*, platform: str | None = None) -> Path:
    """Resolve the per-user config base directory.

    Holds user-specific configuration files: settings the user chose, which the
    application reads to decide how to behave. Anything the application itself
    wrote to remember what it was doing is state, not config.

    Reads ``XDG_CONFIG_HOME``, or ``LOCALAPPDATA`` on Windows.

    Args:
      platform: ``sys.platform`` string. Override for testing; ``None``
        reads ``sys.platform`` at CALL time. A ``= sys.platform`` default
        would bind at import, freezing the value before any monkeypatch.

    Returns:
      path: The config base directory, absolute unless the consulted
        environment variable was relative. Join your own namespace segment;
        nothing is created.

    References:
      https://specifications.freedesktop.org/basedir/latest/

    """
    platform = platform or sys.platform
    if platform == "win32":
        return data_dir(platform=platform)
    if xdg_config_home := _env("XDG_CONFIG_HOME"):
        return Path(xdg_config_home)
    if platform == "darwin":
        return data_dir(platform=platform)
    return Path.home() / ".config"  # noqa: TID251 -- this module IS the userdirs layout.


def cache_dir(*, platform: str | None = None) -> Path:
    """Resolve the per-user cache base directory.

    Holds user-specific non-essential (cached) data -- downloaded model
    weights, build artifacts, memoized computation. Every file here must be
    reconstructible: deleting the whole tree may cost time but must not lose
    anything.

    Reads ``XDG_CACHE_HOME``, or ``LOCALAPPDATA`` on Windows.

    Args:
      platform: ``sys.platform`` string. Override for testing; ``None``
        reads ``sys.platform`` at CALL time. A ``= sys.platform`` default
        would bind at import, freezing the value before any monkeypatch.

    Returns:
      path: The cache base directory, absolute unless the consulted
        environment variable was relative. Join your own namespace segment;
        nothing is created.

    References:
      https://specifications.freedesktop.org/basedir/latest/

    """
    platform = platform or sys.platform
    if platform == "win32":
        return data_dir(platform=platform)
    if xdg_cache_home := _env("XDG_CACHE_HOME"):
        return Path(xdg_cache_home)
    if platform == "darwin":
        return Path.home() / "Library" / "Caches"  # noqa: TID251 -- this module IS the userdirs layout.
    return Path.home() / ".cache"  # noqa: TID251 -- this module IS the userdirs layout.


def state_dir(*, platform: str | None = None) -> Path:
    """Resolve the per-user state base directory.

    Holds state that should persist across restarts but is not important or
    portable enough for :func:`data_dir`. The spec names two kinds: action
    history (logs, recently-used files, session captures) and the state needed
    to resume where the application left off (view, layout, open files, undo
    history).

    Reads ``XDG_STATE_HOME``, or ``LOCALAPPDATA`` on Windows.

    Args:
      platform: ``sys.platform`` string. Override for testing; ``None``
        reads ``sys.platform`` at CALL time. A ``= sys.platform`` default
        would bind at import, freezing the value before any monkeypatch.

    Returns:
      path: The state base directory, absolute unless the consulted
        environment variable was relative. Join your own namespace segment;
        nothing is created.

    References:
      https://specifications.freedesktop.org/basedir/latest/

    """
    platform = platform or sys.platform
    if platform == "win32":
        return data_dir(platform=platform)
    if xdg_state_home := _env("XDG_STATE_HOME"):
        return Path(xdg_state_home)
    if platform == "darwin":
        return data_dir(platform=platform)
    return Path.home() / ".local" / "state"  # noqa: TID251 -- this module IS the userdirs layout.


def base_dir_variables() -> dict[str, str]:
    """Return the variables the base directories are read from, as set now.

    A child process given them resolves the same base directories as this one,
    where its own environment would set them otherwise or not at all: a process a
    service manager starts, say.

    Returns:
      variables: ``HOME`` (which ``Path.home`` reads), the four ``XDG_*_HOME``
        and ``LOCALAPPDATA``, each with its value; one unset or empty, which reads
        as unset, is left out.

    """
    return {
        name: value
        for name in (
            "HOME",
            "XDG_DATA_HOME",
            "XDG_CONFIG_HOME",
            "XDG_CACHE_HOME",
            "XDG_STATE_HOME",
            "LOCALAPPDATA",
        )
        if (value := _env(name))
    }


def relocated_base_dir_variables(folder: Path) -> dict[str, str]:
    """Return the variables that lay out each base directory under ``folder``.

    A child process given them keeps its own files in ``folder`` while its ``HOME``
    stays another's: one that signs in with a login a vendor keeps under ``~``
    (``~/.codex``), say. Each lies where a ``HOME`` of ``folder`` puts it, and apart
    from the others, so deleting the cache loses no data or state.

    Args:
      folder: The folder that stands in for ``HOME``.

    Returns:
      variables: The four ``XDG_*_HOME``, as on Linux, and ``LOCALAPPDATA``, as on
        Windows.

    """
    return {
        "XDG_DATA_HOME": str(folder / ".local" / "share"),
        "XDG_CONFIG_HOME": str(folder / ".config"),
        "XDG_CACHE_HOME": str(folder / ".cache"),
        "XDG_STATE_HOME": str(folder / ".local" / "state"),
        "LOCALAPPDATA": str(folder / "AppData" / "Local"),
    }


def runtime_dir_variables(*, logind: Path = Path("/run/user")) -> dict[str, str]:
    """Return ``XDG_RUNTIME_DIR`` as set now, else the runtime folder logind keeps.

    A login without PAM (sshd's ``UsePAM no``) sets no ``XDG_RUNTIME_DIR``, though
    logind keeps ``/run/user/<uid>`` for a lingering user's systemd manager, which
    ``systemctl --user`` finds only through it.

    Args:
      logind: Where logind keeps each user's runtime folder.

    Returns:
      variables: ``XDG_RUNTIME_DIR`` with its value; empty where neither is set or
        found, as on macOS and Windows.

    """
    if value := _env(RUNTIME_DIR_VARIABLE):
        return {RUNTIME_DIR_VARIABLE: value}
    if sys.platform in {"darwin", "win32"}:
        return {}
    found = logind / str(os.getuid())
    return {RUNTIME_DIR_VARIABLE: str(found)} if found.is_dir() else {}


def _env(name: str) -> str:
    """Return ``name``'s value, or empty when unset: both read as unset, per spec."""
    # pragma: no mutate[truthiness] start -- Only truth is read.
    return os.environ.get(name, "")
    # pragma: no mutate end
