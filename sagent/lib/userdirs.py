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

# house-ignore[xdg-literal] -- This module IS the one place for the XDG layout and for browser_caches' vendor paths.

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast

import os
import re
import sys


if TYPE_CHECKING:
    from collections.abc import Collection


__all__ = [
    "RUNTIME_DIR_VARIABLE",
    "BaseDir",
    "base_dir_variables",
    "browser_caches",
    "cache_dir",
    "chrome_for_testing",
    "config_dir",
    "data_dir",
    "relocated_base_dir_variables",
    "runtime_dir_variables",
    "state_dir",
]

RUNTIME_DIR_VARIABLE: Final = "XDG_RUNTIME_DIR"
"""The variable naming a login session's runtime folder, which ends with it."""

type BaseDir = Literal["data", "config", "cache", "state"]
"""A base directory, by the name of the function that resolves it, less ``_dir``."""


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
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    if xdg_data_home := _env("XDG_DATA_HOME"):
        return Path(xdg_data_home)
    if platform == "darwin":
        return Path.home() / "Library" / "Application Support"
    return Path.home() / ".local" / "share"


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
    return Path.home() / ".config"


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
        return Path.home() / "Library" / "Caches"
    return Path.home() / ".cache"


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
    return Path.home() / ".local" / "state"


# Vendors' rules, not ours: Playwright keeps ``~/Library/Caches`` on macOS whatever
# ``XDG_CACHE_HOME`` says, so ``cache_dir`` there would look in the wrong place.
def browser_caches(*, platform: str | None = None) -> dict[str, Path]:
    """Return where Puppeteer and Playwright keep the browsers they download.

    Args:
      platform: ``sys.platform`` string; ``None`` reads it at call time.

    Returns:
      caches: ``PUPPETEER_CACHE_DIR`` and ``PLAYWRIGHT_BROWSERS_PATH``, each the
        variable's value, else its vendor's default. A child given them finds the
        same browsers. Not followed, deliberately: Playwright's npm settings
        ``npm_config_playwright_browsers_path`` and
        ``npm_package_config_playwright_browsers_path``, and Puppeteer's
        config-file ``cacheDirectory``. ``PLAYWRIGHT_BROWSERS_PATH=0`` (browsers
        inside the playwright package) reads as the relative path ``0``.

    References:
      https://github.com/puppeteer/puppeteer/blob/231e17c901/packages/puppeteer/src/getConfiguration.ts#L162-L165
      https://github.com/microsoft/playwright/blob/09928942e7/packages/playwright-core/src/server/registry/index.ts#L377-L415

    """
    platform = platform or sys.platform
    playwright = (
        # Playwright's fixed macOS path, not ours.
        Path.home() / "Library" / "Caches"
        if platform == "darwin"
        else cache_dir(platform=platform)
    )
    return {
        # Puppeteer's ``??`` would keep an empty value (the working directory); an
        # empty variable reads as unset here, as every other one in this module.
        "PUPPETEER_CACHE_DIR": Path(
            # Puppeteer's fixed path on every platform, not ours.
            _env("PUPPETEER_CACHE_DIR") or Path.home() / ".cache" / "puppeteer",
        ),
        "PLAYWRIGHT_BROWSERS_PATH": Path(
            _env("PLAYWRIGHT_BROWSERS_PATH") or playwright / "ms-playwright",
        ),
    }


def chrome_for_testing(
    *,
    platform: str | None = None,
    machine: str = "",
) -> Path | None:
    """Return the newest Chrome for Testing Puppeteer or Playwright downloaded.

    Args:
      platform: ``sys.platform`` string; ``None`` reads it at call time.
      machine: The CPU, as ``os.uname().machine`` names it; empty reads the host's.

    Returns:
      chrome: Its executable, Puppeteer's before Playwright's; ``None`` when there
        is none, or on Windows.

    """
    platform = platform or sys.platform
    caches = browser_caches(platform=platform)
    for root in (
        caches["PUPPETEER_CACHE_DIR"] / "chrome",
        caches["PLAYWRIGHT_BROWSERS_PATH"],
    ):
        if not root.is_dir():
            continue
        for build in sorted(root.iterdir(), key=_build_order, reverse=True):
            for chrome in _download_executables(
                build,
                platform=platform,
                machine=machine,
            ):
                if chrome.is_file():
                    return chrome
    return None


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


def relocated_base_dir_variables(
    folder: Path,
    *,
    bases: Collection[BaseDir] = ("data", "config", "cache", "state"),
) -> dict[str, str]:
    """Return the variables that lay out each of ``bases`` under ``folder``.

    A child process given them keeps its own files in ``folder`` while its ``HOME``
    stays another's: one that signs in with a login a vendor keeps under ``~``
    (``~/.codex``), say. Each lies where a ``HOME`` of ``folder`` puts it, and apart
    from the others, so deleting the cache loses no data or state. Moving some
    alone keeps the rest the parent's: its own state -- a daemon, its peers --
    beside the parent's config, data and logins.

    Args:
      folder: The folder that stands in for ``HOME``.
      bases: Which base directories move; every one by default.

    Returns:
      variables: An ``XDG_*_HOME`` per base, as on Linux; and ``LOCALAPPDATA``, as
        on Windows, when all four move, since Windows reads every one from it.

    """
    placed: dict[BaseDir, tuple[str, Path]] = {
        "data": ("XDG_DATA_HOME", folder / ".local" / "share"),
        "config": ("XDG_CONFIG_HOME", folder / ".config"),
        "cache": ("XDG_CACHE_HOME", folder / ".cache"),
        "state": ("XDG_STATE_HOME", folder / ".local" / "state"),
    }
    variables = {
        name: str(path) for base, (name, path) in placed.items() if base in bases
    }
    if set(placed) <= set(bases):
        variables["LOCALAPPDATA"] = str(folder / "AppData" / "Local")
    return variables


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


def _download_executables(build: Path, *, platform: str, machine: str) -> list[Path]:
    """Where a download keeps its executable on ``platform``, likeliest first."""
    if platform == "darwin":
        arches = ["chrome-mac-arm64", "chrome-mac-x64"]
    elif platform.startswith("linux"):
        arches = ["chrome-linux-arm64", "chrome-linux64"]
    else:
        return []
    # The host's own first; the other still runs on Apple silicon, under Rosetta.
    if (machine or os.uname().machine) not in {"arm64", "aarch64"}:
        arches.reverse()
    if platform == "darwin":
        # Chromium.app: Playwright's builds from before it shipped Chrome for Testing.
        return [
            build / arch / f"{app}.app" / "Contents" / "MacOS" / app
            for arch in arches
            for app in ("Google Chrome for Testing", "Chromium")
        ]
    return [build / arch / "chrome" for arch in arches]


def _build_order(build: Path) -> tuple[list[int], str]:
    """Order builds by their numbers: as text, version 99 ranks above 100."""
    # ``re.findall`` returns ``list[Any]``; one group-free pattern finds strings.
    numbers = cast(list[str], re.findall(r"\d+", build.name))
    return [int(number) for number in numbers], build.name


def _env(name: str) -> str:
    """Return ``name``'s value, or empty when unset: both read as unset, per spec."""
    # pragma: no mutate[truthiness] start -- Only truth is read.
    return os.environ.get(name, "")
    # pragma: no mutate end
