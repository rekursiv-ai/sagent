"""An API key saved for the user, and the sign-in that saves it.

A provider billed to an API key takes it from its constructor, else its
environment variable, else the file ``save_key`` wrote: ``<section>.json`` in
the user's secrets, holding the key as plain text, readable by its owner alone.
``SAGENT_KEY_STORE=keyring`` saves and reads it in the system keyring instead
(``sagent.providers.keyring``).
A provider keeps one key: a second of the same vendor is given by the
environment of the job that spends it.

Typical usage example:

  await OpenAI().save_key(key)      # <config>/rekursiv-ai/secrets/openai.json
  await OpenAI().login()            # The same, the key typed or piped.
  OpenAI().saved_key()              # The key saved; "" for none.
"""

from __future__ import annotations

from typing import ClassVar

import asyncio

from treekle import json_dumps, json_loads

from sagent.lib.files.owner_only import write_private
from sagent.lib.userdirs import config_dir
from sagent.model.exceptions import AuthError
from sagent.providers import keyring
from sagent.providers.login import read_login_input


__all__ = ["HasSavedKey"]


class HasSavedKey:
    """A provider signed in by one API key, saved for the user.

    A class that names no ``key_variable`` takes no key, and a subclass with a
    ``login`` of its own signs in by that login: for neither is a key saved or
    read, and ``save_key`` refuses.
    """

    section: ClassVar[str]
    """The catalog section the provider serves, which names its key's file."""

    key_variable: ClassVar[str] = ""
    """The environment variable holding the key; empty for an endpoint with none."""

    _keyring_key: str | None = None
    """The key the chosen keyring gave this provider; ``None`` until asked."""

    # By the class, never an instance's choice: a subclass that defines its own
    # ``login`` signs every request with it, so a key saved here would be a
    # secret on disk that nothing sends, or would replace that login's file.
    @classmethod
    def signs_in_by_key(cls) -> bool:
        """Return whether signing in saves an API key, as it does unless overridden."""
        return cls.login is HasSavedKey.login

    def saved_key(self) -> str:
        """Return the key ``save_key`` wrote.

        Returns:
          key: The key; ``""`` for none, for a file that does not read, or for
            a provider that saves no key.

        """
        if not self.key_variable or not self.signs_in_by_key():
            return ""
        if keyring.chosen():
            # Asked once: each request reads the key, and a keyring can be slow.
            if self._keyring_key is None:
                self._keyring_key = keyring.read(self.section)
            return self._keyring_key
        saved = config_dir() / "rekursiv-ai" / "secrets" / f"{self.section}.json"
        try:
            return json_loads(saved.read_text(), dict[str, str]).get("api_key", "")
        except (OSError, ValueError):
            return ""

    async def save_key(self, key: str) -> None:
        """Save ``key``, private to the user; nothing is asked and nothing is printed.

        Args:
          key: The key, as the vendor issued it; space around it is dropped.

        Raises:
          AuthError: ``key`` is empty, or the provider saves no key: it takes
            none, or has a sign-in of its own.

        """
        self._check_saves_key()
        given = key.strip()
        if not given:
            raise AuthError(f"No API key was given for {self.section}.")
        if keyring.chosen():
            await asyncio.to_thread(keyring.write, self.section, given)
            self._keyring_key = given
            return
        await asyncio.to_thread(
            write_private,
            config_dir() / "rekursiv-ai" / "secrets" / f"{self.section}.json",
            json_dumps({"api_key": given}),
        )

    # ``HasLogin`` declares ``headless``'s default, so callers may omit it; a key
    # needs no browser, so no value is observable.
    async def login(
        self,
        *,
        headless: bool = False,  # pragma: no mutate -- unread.
    ) -> None:
        """Save the key typed, or piped to standard input.

        Args:
          headless: Whether the sign-in authorizes elsewhere; a key needs no browser.

        Raises:
          AuthError: No key was given, or the provider takes no key.

        """
        del headless
        self._check_saves_key()
        await self.save_key(
            await read_login_input(f"{self.section} API key: ", secret=True),
        )

    # A provider with a sign-in of its own says what it always said: its login
    # saves its key, not ``sagent login`` as this class would.
    def _missing_key_error(self, unset: str, *, fix: str = "set it") -> AuthError:
        """Return what a request with no key raises: ``unset``, and how to give one."""
        if not self.signs_in_by_key():
            return AuthError(f"{unset}.")
        return AuthError(
            f"{unset}; {fix}, or run `sagent login --provider {self.section}`"
            " to save one.",
        )

    def _check_saves_key(self) -> None:
        """Refuse a provider with a sign-in of its own, or that names no key variable."""
        if not self.signs_in_by_key():
            raise AuthError(
                f"{self.section} signs in by a login of its own, and saves no API key.",
            )
        if not self.key_variable:
            raise AuthError(f"{self.section} takes no API key.")
