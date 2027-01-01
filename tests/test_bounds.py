"""Bootstrap tests verifying ``meridian.domain.bounds`` Z3 posture, limit, and backoff kernels."""

from hypothesis import given
from hypothesis import strategies as st

from meridian.domain.bounds import (
    admits_fact_under_profile_rubric,
    admits_profile_capability_rank,
    admits_vertical_readonly_rank,
    clamp_backoff_delay_ms,
    clamp_feed_item_limit,
    clamp_http_timeout_sec,
    classify_bibliographic_match_bps,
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


def test_classify_bibliographic_match_bps_lag_and_chimera_bounds() -> None:
    """Bibliographic match kernel tolerates <=2y lag and rejects missing-DOI/title chimeras."""
    assert classify_bibliographic_match_bps(9_000, 1, 2, False) >= 7_250
    assert classify_bibliographic_match_bps(9_500, 2, 0, True) == 10_000
    assert classify_bibliographic_match_bps(4_000, 3, 0, False) == 0
    assert classify_bibliographic_match_bps(8_500, 0, 0, False) == 0
    assert classify_bibliographic_match_bps(4_500, 2, 0, True) == 0
    assert classify_bibliographic_match_bps(9_200, 2, 3, True) == 0


@given(
    title_bps=st.integers(min_value=0, max_value=10_000),
    authors=st.integers(min_value=0, max_value=10),
    year_delta=st.integers(min_value=0, max_value=20),
    has_doi=st.booleans(),
)
def test_hypothesis_classify_bibliographic_match_bps_invariants(
    title_bps: int,
    authors: int,
    year_delta: int,
    has_doi: bool,
) -> None:
    """Property: bibliographic match score stays in [0, 10000] and enforces chimera/lag laws."""
    score = classify_bibliographic_match_bps(title_bps, authors, year_delta, has_doi)
    assert 0 <= score <= 10_000
    if year_delta > 2 or title_bps < 5_500:
        assert score == 0
    if not has_doi and (title_bps < 7_500 or authors < 1):
        assert score == 0
    if title_bps >= 7_500 and authors >= 1 and year_delta <= 2:
        assert score >= 7_250


def test_admits_fact_under_profile_rubric_deductive_laws() -> None:
    """FactNode rubric kernel rejects dropped scopes/rank<=1 and enforces witness laws."""
    assert admits_fact_under_profile_rubric(4, 3, 1, True) is False
    assert admits_fact_under_profile_rubric(0, 5, 1, False) is False
    assert admits_fact_under_profile_rubric(1, 5, 1, False) is False
    assert admits_fact_under_profile_rubric(3, 0, 1, False) is True
    assert admits_fact_under_profile_rubric(3, 1, 2, False) is False
    assert admits_fact_under_profile_rubric(2, 1, 1, False) is True
    assert admits_fact_under_profile_rubric(2, 1, 2, False) is False
    assert admits_fact_under_profile_rubric(4, 2, 2, False) is True
    assert admits_fact_under_profile_rubric(4, 1, 2, False) is False


@given(
    rank=st.integers(min_value=0, max_value=4),
    witnesses=st.integers(min_value=0, max_value=10),
    min_witnesses=st.integers(min_value=1, max_value=10),
    dropped_scopes=st.booleans(),
)
def test_hypothesis_admits_fact_under_profile_rubric_properties(
    rank: int,
    witnesses: int,
    min_witnesses: int,
    dropped_scopes: bool,
) -> None:
    """Property: admits_fact_under_profile_rubric matches deductive witness and scope formula."""
    expected = (
        (not dropped_scopes)
        and (rank > 1)
        and ((witnesses >= min_witnesses) or (rank == 3 and min_witnesses == 1))
    )
    assert (
        admits_fact_under_profile_rubric(rank, witnesses, min_witnesses, dropped_scopes) is expected
    )
