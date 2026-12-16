"""Bootstrap tests verifying ``meridian.domain.bounds`` Z3 posture, limit, and backoff kernels."""

from hypothesis import given
from hypothesis import strategies as st

from meridian.domain.bounds import (
    admits_profile_capability_rank,
    admits_vertical_readonly_rank,
    clamp_backoff_delay_ms,
    clamp_feed_item_limit,
    clamp_http_timeout_sec,
)


@given(
    ceiling=st.integers(min_value=0, max_value=2),
    rank=st.integers(min_value=0, max_value=2),
    allowlisted=st.booleans(),
)
def test_admits_profile_capability_rank_requires_allowlist_and_ceiling(
    ceiling: int,
    rank: int,
    allowlisted: bool,
) -> None:
    """Profile capability admission requires explicit allowlisting and rank <= ceiling."""
    assert admits_profile_capability_rank(ceiling, rank, allowlisted) is (
        allowlisted and rank <= ceiling
    )


def test_admits_vertical_readonly_rank_rejects_mutations() -> None:
    """Vertical feed and PocketCasts connectors admit strictly READ_ONLY (rank == 0)."""
    assert admits_vertical_readonly_rank(0) is True
    assert admits_vertical_readonly_rank(1) is False
    assert admits_vertical_readonly_rank(2) is False


@given(limit=st.integers(min_value=0, max_value=10_000))
def test_clamp_feed_item_limit_bounds(limit: int) -> None:
    """Clamped vertical feed item limits stay within [1, 200]."""
    assert 1 <= clamp_feed_item_limit(limit) <= 200


@given(timeout_sec=st.integers(min_value=0, max_value=300))
def test_clamp_http_timeout_sec_bounds(timeout_sec: int) -> None:
    """Clamped vertical HTTP timeouts stay within [1, 30] seconds."""
    assert 1 <= clamp_http_timeout_sec(timeout_sec) <= 30


@given(delay_ms=st.integers(min_value=0, max_value=300_000))
def test_clamp_backoff_delay_ms_bounds(delay_ms: int) -> None:
    """Clamped vertical backoff delays stay within [100, 60000] milliseconds."""
    assert 100 <= clamp_backoff_delay_ms(delay_ms) <= 60_000
