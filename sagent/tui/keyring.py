"""Manage provider keys from the terminal, outside the agent and its history."""

from __future__ import annotations

from getpass import GetPassWarning, getpass
from typing import TYPE_CHECKING

import argparse
import sys
import warnings

from sagent.model.exceptions import AuthError, UnknownProviderError
from sagent.providers.anthropic.api import Anthropic
from sagent.providers.catalog import ModelCatalog, listings
from sagent.providers.google.api import Google
from sagent.providers.keyring import save_key
from sagent.providers.llamacpp.server import LlamaCpp
from sagent.providers.openai.compat import OpenAICompatible


if TYPE_CHECKING:
    from collections.abc import Sequence


__all__ = ["main"]


def main(argv: Sequence[str]) -> int:
    """Prompt for and save a provider's API key.

    Args:
      argv: Arguments after ``sagent keyring``.

    Returns:
      code: The CLI exit status.

    """
    parser = argparse.ArgumentParser(
        prog="sagent keyring",
        description="Manage API keys in the system keyring.",
    )
    store = _add_arguments(parser)
    args, extra = parser.parse_known_args(argv)
    if extra:
        store.error("pass only a provider name; enter the API key at the prompt")

    try:
        name = ModelCatalog().name(args.provider)
        variable = _variable(name)
        save_key(variable, _prompt(name))
    except (GetPassWarning, EOFError):
        sys.stderr.write(
            "Error: run this command in a terminal to enter the key privately.\n",
        )
        return 1
    except (AuthError, UnknownProviderError) as error:
        sys.stderr.write(f"Error: {error}\n")
        return 1

    sys.stdout.write(f"Saved the API key for {name} in the system keyring.\n")
    return 0


def _variable(name: str) -> str:
    provider = next(cls for cls in listings() if cls.section == name)
    if provider is Anthropic or provider is Google:
        return provider.key_variable
    if (
        name != LlamaCpp.section
        and isinstance(provider, type)
        and issubclass(provider, OpenAICompatible)
        and provider.key_variable
    ):
        return provider.key_variable
    raise AuthError(f"{name} does not use an API key from the system keyring.")


def _prompt(name: str) -> str:
    with warnings.catch_warnings():
        warnings.simplefilter("error", GetPassWarning)
        key = getpass(f"API key for {name}: ").strip()
    if not key:
        raise AuthError("Enter a non-empty API key.")
    return key


def _add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    commands = parser.add_subparsers(required=True)
    store = commands.add_parser("set", help="save or replace a provider's API key")
    store.add_argument("provider", help="provider name or alias, such as openai")
    return store
