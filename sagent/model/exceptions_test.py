"""Tests for the model errors: which retry, and what a caller catches them as."""

from __future__ import annotations

import pytest

from sagent.model.exceptions import (
    AuthError,
    BillingError,
    ContextOverflowError,
    DisconnectedError,
    OverloadedError,
    RateLimitedError,
    RefusedError,
    RequestTooLargeError,
    RetryableError,
    UnknownModelError,
    UnknownProviderError,
    UnsupportedTagError,
)


def test_a_retryable_error_carries_the_advised_wait() -> None:
    error = RateLimitedError("slow down", retry_after_sec=30.0)
    assert error.retry_after_sec == 30.0
    assert str(error) == "slow down"


@pytest.mark.parametrize(
    ("advised", "wait_sec"),
    [(-3.0, 0.0), (691_200.0, 691_200.0), (999_999.0, 691_200.0)],
)
def test_a_wait_is_at_most_eight_days(advised: float, wait_sec: float) -> None:
    """A spent weekly window refills up to seven days away; more is a bad clock."""
    assert OverloadedError("x", retry_after_sec=advised).retry_after_sec == wait_sec


def test_a_rate_limit_names_the_window_spent_if_told() -> None:
    told = RateLimitedError("spent", limit="weekly")
    untold = RateLimitedError("spent")

    assert (told.limit, told.retry_after_sec) == ("weekly", 0.0)
    assert untold.limit == ""


def test_an_overflow_carries_the_count_the_vendor_named_if_told() -> None:
    told = ContextOverflowError("too long", tokens=1_376_130, limit=1_000_000)
    untold = ContextOverflowError("too long")

    assert (str(told), told.tokens, told.limit) == ("too long", 1_376_130, 1_000_000)
    assert (untold.tokens, untold.limit) == (0, 0)


def test_no_advised_wait_is_zero() -> None:
    assert RetryableError("x").retry_after_sec == 0.0
    assert DisconnectedError("x").retry_after_sec == 0.0


@pytest.mark.parametrize(
    ("advised", "cap_sec", "waited", "same"),
    [
        (3_599.0, 60.0, 60.0, False),
        (7.0, 60.0, 7.0, True),
        (3_599.0, None, 3_599.0, True),
    ],
    ids=["capped", "within", "untrusted"],
)
def test_a_rate_limit_s_advice_is_capped_where_the_server_overstates_it(
    advised: float,
    cap_sec: float | None,
    waited: float,
    same: bool,
) -> None:
    error = RateLimitedError("slow", retry_after_sec=advised, limit="weekly")

    capped = error.capped(cap_sec=cap_sec)

    assert capped.retry_after_sec == waited
    assert capped.limit == "weekly"
    assert (capped is error) == same


@pytest.mark.parametrize("kind", [RateLimitedError, OverloadedError, DisconnectedError])
def test_transient_failures_are_retryable(kind: type[RetryableError]) -> None:
    assert isinstance(kind("x"), RetryableError)


@pytest.mark.parametrize(
    "kind",
    [AuthError, BillingError, ContextOverflowError, RequestTooLargeError, RefusedError],
)
def test_waiting_does_not_help_these(kind: type[Exception]) -> None:
    assert not isinstance(kind("x"), RetryableError)


@pytest.mark.parametrize(
    "kind",
    [UnknownModelError, UnknownProviderError, UnsupportedTagError],
)
def test_a_bad_model_name_is_a_value_error(kind: type[ValueError]) -> None:
    """``/model`` reports a bad name by catching ``ValueError``."""
    assert isinstance(kind("x"), ValueError)


if __name__ == "__main__":
    from sagent.lib.testing.runner import test_main

    test_main(__file__)
