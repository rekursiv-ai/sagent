"""Tests for :mod:`sagent.lib.userdirs`."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import os
import sys

import pytest

from sagent.lib.userdirs import (
    base_dir_variables,
    browser_caches,
    cache_dir,
    chrome_for_testing,
    config_dir,
    data_dir,
    relocated_base_dir_variables,
    runtime_dir_variables,
    state_dir,
)


@pytest.fixture
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    def _home(cls: type[Path]) -> Path:
        del cls
        return tmp_path

    monkeypatch.setattr(Path, "home", classmethod(_home))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    return tmp_path


@pytest.mark.parametrize("plat", ["linux", "darwin", "win32"])
def test_data_dir_shape(home: Path, plat: str) -> None:
    result = data_dir(platform=plat)

    if plat == "linux":
        assert result == home / ".local" / "share"
    elif plat == "darwin":
        assert result == home / "Library" / "Application Support"
    else:
        assert result == home / "AppData" / "Local"


@pytest.mark.parametrize("plat", ["linux", "darwin", "win32"])
def test_config_dir_shape(home: Path, plat: str) -> None:
    result = config_dir(platform=plat)

    if plat == "linux":
        assert result == home / ".config"
    elif plat == "darwin":
        assert result == home / "Library" / "Application Support"
    else:
        assert result == home / "AppData" / "Local"


@pytest.mark.parametrize("plat", ["linux", "darwin", "win32"])
def test_cache_dir_shape(home: Path, plat: str) -> None:
    result = cache_dir(platform=plat)

    if plat == "linux":
        assert result == home / ".cache"
    elif plat == "darwin":
        assert result == home / "Library" / "Caches"
    else:
        assert result == home / "AppData" / "Local"


@pytest.mark.parametrize("plat", ["linux", "darwin", "win32"])
def test_state_dir_shape(home: Path, plat: str) -> None:
    result = state_dir(platform=plat)

    if plat == "linux":
        assert result == home / ".local" / "state"
    elif plat == "darwin":
        assert result == home / "Library" / "Application Support"
    else:
        assert result == home / "AppData" / "Local"


def test_base_dir_carries_no_app_leaf(home: Path) -> None:
    """The base is a base: the caller's namespace is the next segment.

    Guards the CORE-004 shape from the other direction -- previously the
    risk was a doubled ``app`` leaf; now it is a base that smuggles one.
    """
    del home
    assert data_dir(platform="win32").name == "Local"
    assert (data_dir(platform="win32") / "rekursiv-ai").name == "rekursiv-ai"


@pytest.mark.parametrize("plat", ["linux", "darwin"])
def test_data_dir_xdg_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    plat: str,
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "custom"))
    assert data_dir(platform=plat) == tmp_path / "custom"


@pytest.mark.parametrize("plat", ["linux", "darwin"])
def test_config_dir_xdg_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    plat: str,
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    assert config_dir(platform=plat) == tmp_path / "cfg"


@pytest.mark.parametrize("plat", ["linux", "darwin"])
def test_cache_dir_xdg_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    plat: str,
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    assert cache_dir(platform=plat) == tmp_path / "cache"


@pytest.mark.parametrize("plat", ["linux", "darwin"])
def test_state_dir_xdg_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    plat: str,
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    assert state_dir(platform=plat) == tmp_path / "state"


def test_data_dir_localappdata_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "AppData" / "Local"))
    assert data_dir(platform="win32") == tmp_path / "AppData" / "Local"


def test_base_dir_variables_are_those_set_and_not_empty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    # Empty reads as unset, so a child given it would resolve nothing differently.
    monkeypatch.setenv("XDG_CACHE_HOME", "")
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setenv("EDITOR", "vim")

    assert base_dir_variables() == {
        "HOME": str(tmp_path / "home"),
        "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
    }


@pytest.mark.parametrize("plat", ["linux", "darwin", "win32"])
def test_a_child_given_the_base_dir_variables_alone_resolves_the_same_dirs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    plat: str,
) -> None:
    """A service manager starts a child with little of its parent's environment."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    helpers = (data_dir, config_dir, cache_dir, state_dir)
    parent = [helper(platform=plat) for helper in helpers]
    given = base_dir_variables()

    monkeypatch.setattr(os, "environ", {})
    for name, value in given.items():
        monkeypatch.setenv(name, value)

    assert [helper(platform=plat) for helper in helpers] == parent


@pytest.mark.parametrize("plat", ["linux", "darwin", "win32"])
def test_a_child_given_relocated_base_dir_variables_lays_out_its_folder_as_a_home(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    plat: str,
) -> None:
    """As a HOME of its folder would, on Linux, and on Windows ``data_dir``'s rule.

    Each its own, so deleting the cache loses no data or state; its HOME stays its
    parent's, where a vendor keeps a login (``~/.codex``).
    """
    own = tmp_path / "own"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "parent"))
    given = relocated_base_dir_variables(own)

    monkeypatch.setattr(os, "environ", {"HOME": str(tmp_path / "home")})
    for name, value in given.items():
        monkeypatch.setenv(name, value)

    assert "HOME" not in given
    assert [
        helper(platform=plat) for helper in (data_dir, config_dir, cache_dir, state_dir)
    ] == (
        [own / "AppData" / "Local"] * 4
        if plat == "win32"
        else [
            own / ".local" / "share",
            own / ".config",
            own / ".cache",
            own / ".local" / "state",
        ]
    )


@pytest.mark.parametrize("plat", ["linux", "darwin"])
def test_a_child_given_relocated_state_alone_keeps_its_parent_s_other_dirs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    plat: str,
) -> None:
    """Its state goes under ``folder``; its config, data and cache stay its parent's."""
    own = tmp_path / "own"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "parent"))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    others = [helper(platform=plat) for helper in (data_dir, config_dir, cache_dir)]
    given = relocated_base_dir_variables(own, bases=("state",))

    for name, value in given.items():
        monkeypatch.setenv(name, value)

    # Windows reads all four from LOCALAPPDATA, so moving one alone leaves it be.
    assert "LOCALAPPDATA" not in given
    assert state_dir(platform=plat) == own / ".local" / "state"
    assert [
        helper(platform=plat) for helper in (data_dir, config_dir, cache_dir)
    ] == others


@pytest.mark.parametrize(
    ("plat", "made", "found"),
    [("linux", True, True), ("linux", False, False), ("darwin", True, False)],
)
def test_a_runtime_dir_not_set_is_logind_s_where_it_keeps_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    plat: str,
    made: bool,
    found: bool,
) -> None:
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(sys, "platform", plat)
    if made:
        (tmp_path / str(os.getuid())).mkdir()

    variables = runtime_dir_variables(logind=tmp_path)

    assert variables == (
        {"XDG_RUNTIME_DIR": str(tmp_path / str(os.getuid()))} if found else {}
    )


def test_a_runtime_dir_set_is_kept_as_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1001")

    assert runtime_dir_variables(logind=Path("/nowhere")) == {
        "XDG_RUNTIME_DIR": "/run/user/1001",
    }


@pytest.mark.parametrize(
    ("plat", "variables", "puppeteer", "playwright"),
    [
        ("darwin", {}, ".cache/puppeteer", "Library/Caches/ms-playwright"),
        # Playwright ignores XDG_CACHE_HOME on macOS, where ``cache_dir`` reads it.
        (
            "darwin",
            {"XDG_CACHE_HOME": "/x"},
            ".cache/puppeteer",
            "Library/Caches/ms-playwright",
        ),
        ("linux", {}, ".cache/puppeteer", ".cache/ms-playwright"),
        ("linux", {"XDG_CACHE_HOME": "/x"}, ".cache/puppeteer", "/x/ms-playwright"),
        ("win32", {}, ".cache/puppeteer", "AppData/Local/ms-playwright"),
        ("win32", {"LOCALAPPDATA": "/l"}, ".cache/puppeteer", "/l/ms-playwright"),
        (
            "darwin",
            {"PUPPETEER_CACHE_DIR": "/q", "PLAYWRIGHT_BROWSERS_PATH": "/p"},
            "/q",
            "/p",
        ),
        # Empty reads as unset, as every variable here; Puppeteer's ``??`` would not.
        (
            "linux",
            {"PUPPETEER_CACHE_DIR": ""},
            ".cache/puppeteer",
            ".cache/ms-playwright",
        ),
    ],
)
def test_browser_caches_follow_each_vendors_own_rule(
    *,
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    plat: str,
    variables: dict[str, str],
    puppeteer: str,
    playwright: str,
) -> None:
    monkeypatch.delenv("PUPPETEER_CACHE_DIR", raising=False)
    monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)

    assert browser_caches(platform=plat) == {
        "PUPPETEER_CACHE_DIR": home / puppeteer,
        "PLAYWRIGHT_BROWSERS_PATH": home / playwright,
    }


@pytest.fixture
def roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path]:
    """Point both vendors' variables at tmp roots, as ``(puppeteer, playwright)``."""
    monkeypatch.setenv("PUPPETEER_CACHE_DIR", str(tmp_path / "puppeteer"))
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "ms-playwright"))
    return tmp_path / "puppeteer" / "chrome", tmp_path / "ms-playwright"


@pytest.mark.parametrize("plat", ["linux", "win32"])
def test_a_macos_download_is_no_browser_elsewhere(
    roots: tuple[Path, Path],
    plat: str,
) -> None:
    _ = _install(roots[1], "chromium-1217")
    assert chrome_for_testing(platform=plat) is None


@pytest.mark.parametrize(
    ("machine", "host", "first"),
    [
        ("aarch64", "x86_64", "chrome-linux-arm64"),
        ("arm64", "x86_64", "chrome-linux-arm64"),
        ("x86_64", "aarch64", "chrome-linux64"),
        ("", "aarch64", "chrome-linux-arm64"),
        ("", "x86_64", "chrome-linux64"),
    ],
)
def test_a_download_for_the_hosts_architecture_comes_first(
    *,
    roots: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    machine: str,
    host: str,
    first: str,
) -> None:
    for arch in ("chrome-linux64", "chrome-linux-arm64"):
        chrome = roots[1] / "chromium-1217" / arch / "chrome"
        chrome.parent.mkdir(parents=True)
        _ = chrome.write_text("#!/bin/sh\n")
    monkeypatch.setattr(os, "uname", lambda: SimpleNamespace(machine=host))
    found = (
        chrome_for_testing(platform="linux", machine=machine)
        if machine
        else chrome_for_testing(platform="linux")
    )
    assert found == roots[1] / "chromium-1217" / first / "chrome"


@pytest.mark.parametrize("arch", ["chrome-linux64", "chrome-linux-arm64"])
def test_a_linux_download_is_found(roots: tuple[Path, Path], arch: str) -> None:
    chrome = roots[1] / "chromium-1217" / arch / "chrome"
    chrome.parent.mkdir(parents=True)
    _ = chrome.write_text("#!/bin/sh\n")
    # A Windows download is not looked for.
    _ = _install(roots[1], "chromium-1217", name="chrome.exe", arch="chrome-win64")
    assert chrome_for_testing(platform="linux") == chrome
    assert chrome_for_testing(platform="win32") is None


def test_chrome_for_testing_reads_the_platform_at_call_time(
    roots: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installed = _install(roots[1], "chromium-1217")
    monkeypatch.setattr(sys, "platform", "darwin")
    assert chrome_for_testing() == installed


def test_no_chrome_for_testing_is_none(roots: tuple[Path, Path]) -> None:
    roots[0].mkdir(parents=True)
    # Playwright's root holds ``ffmpeg-*`` and other payloads beside its browsers.
    (roots[1] / "ffmpeg-1011").mkdir(parents=True)
    assert chrome_for_testing(platform="darwin") is None


@pytest.mark.parametrize(
    ("which", "build", "name", "arch"),
    [
        (0, "mac_arm-147.0.7727.57", "Google Chrome for Testing", "chrome-mac-arm64"),
        (1, "chromium-1217", "Google Chrome for Testing", "chrome-mac-arm64"),
        # Rosetta runs x64 on Apple silicon: keying to the host's arch would skip it.
        (0, "mac-147.0.7727.57", "Google Chrome for Testing", "chrome-mac-x64"),
        (1, "chromium-1124", "Chromium", "chrome-mac-x64"),
    ],
    ids=["puppeteer", "playwright", "intel", "chromium-app"],
)
def test_each_download_is_found(
    *,
    roots: tuple[Path, Path],
    which: int,
    build: str,
    name: str,
    arch: str,
) -> None:
    expected = _install(roots[which], build, name=name, arch=arch)
    assert chrome_for_testing(platform="darwin") == expected


def test_puppeteer_s_download_comes_before_playwright_s(
    roots: tuple[Path, Path],
) -> None:
    expected = _install(roots[0], "mac_arm-131.0.6778.85")
    _ = _install(roots[1], "chromium-1217")
    assert chrome_for_testing(platform="darwin") == expected


@pytest.mark.parametrize(
    ("older", "newer"),
    [
        ("mac_arm-99.0.4844.51", "mac_arm-100.0.4896.60"),
        ("chromium-999", "chromium-1000"),
        ("alpha", "beta"),
    ],
)
def test_the_newest_build_wins_by_number_then_name(
    roots: tuple[Path, Path],
    older: str,
    newer: str,
) -> None:
    # Builds accumulate across upgrades, and a stale one cannot read a profile the
    # current one wrote; as text, "99" ranks above "100".
    _ = _install(roots[0], older)
    expected = _install(roots[0], newer)
    assert chrome_for_testing(platform="darwin") == expected


def test_unset_variables_mean_each_vendors_default_on_macos(
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PUPPETEER_CACHE_DIR", raising=False)
    monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / "xdg"))
    expected = _install(home / "Library" / "Caches" / "ms-playwright", "chromium-1217")
    assert chrome_for_testing(platform="darwin") == expected


def _install(
    root: Path,
    build: str,
    *,
    name: str = "Google Chrome for Testing",
    arch: str = "chrome-mac-arm64",
) -> Path:
    """Write a stub browser where a download puts a real one."""
    folder = root / build / arch / f"{name}.app" / "Contents" / "MacOS"
    folder.mkdir(parents=True, exist_ok=True)
    executable = folder / name
    _ = executable.write_text("#!/bin/sh\n")
    return executable


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
