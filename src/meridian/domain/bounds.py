"""Z3-proved profile capability posture, vertical read-only, feed limit, and backoff kernels."""

from typing import Annotated, Final

import icontract
from jezz.guards import NonNegativeInt, PositiveInt, jezz_callable
from pydantic import Field

type CapabilityRankInt = Annotated[int, Field(ge=0, le=2)]
type FactSubtypeRank = Annotated[int, Field(ge=0, le=4)]
type BoundedFeedItemLimit = Annotated[int, Field(ge=1, le=200)]
type BoundedHttpTimeoutSec = Annotated[int, Field(ge=1, le=30)]
type BoundedBackoffDelayMs = Annotated[int, Field(ge=100, le=60_000)]
type BasisPointsInt = Annotated[int, Field(ge=0, le=10_000)]

MIN_FEED_ITEM_LIMIT: Final[int] = 1
MAX_FEED_ITEM_LIMIT: Final[int] = 200
MIN_HTTP_TIMEOUT_SEC: Final[int] = 1
MAX_HTTP_TIMEOUT_SEC: Final[int] = 30
MIN_BACKOFF_DELAY_MS: Final[int] = 100
MAX_BACKOFF_DELAY_MS: Final[int] = 60_000
MAX_BIBLIO_SCORE_BPS: Final[int] = 10_000
MIN_BIBLIO_TITLE_MATCH_BPS: Final[int] = 7_500
MIN_DOI_TITLE_MATCH_BPS: Final[int] = 5_500
MAX_PREPRINT_LAG_YEARS: Final[int] = 2


@jezz_callable
@icontract.require(lambda profile_ceiling_rank: 0 <= profile_ceiling_rank <= 2)
@icontract.require(lambda callable_rank: 0 <= callable_rank <= 2)
@icontract.ensure(
    lambda profile_ceiling_rank, callable_rank, explicitly_allowlisted, result: (
        result == (explicitly_allowlisted and (callable_rank <= profile_ceiling_rank))
    )
)
def admits_profile_capability_rank(
    profile_ceiling_rank: CapabilityRankInt,
    callable_rank: CapabilityRankInt,
    explicitly_allowlisted: bool,
) -> bool:
    """Return True iff capability is allowlisted by the profile and within its posture ceiling."""
    if not explicitly_allowlisted:
        return False
    return callable_rank <= profile_ceiling_rank


@jezz_callable
@icontract.require(lambda callable_rank: 0 <= callable_rank <= 2)
@icontract.ensure(lambda callable_rank, result: result == (callable_rank == 0))
def admits_vertical_readonly_rank(callable_rank: CapabilityRankInt) -> bool:
    """Return True iff a vertical feed/media capability is strictly READ_ONLY (rank == 0)."""
    return callable_rank == 0


@jezz_callable
@icontract.require(lambda requested_limit: requested_limit >= 0)
@icontract.ensure(lambda result: 1 <= result <= 200)
def clamp_feed_item_limit(requested_limit: NonNegativeInt) -> BoundedFeedItemLimit:
    """Clamp per-poll RSS/Atom/JSONFeed/PocketCasts item count into ``[1, 200]``."""
    if requested_limit < 1:
        return 1
    if requested_limit > 200:
        return 200
    return requested_limit


@jezz_callable
@icontract.require(lambda timeout_sec: timeout_sec >= 0)
@icontract.ensure(lambda result: 1 <= result <= 30)
def clamp_http_timeout_sec(timeout_sec: NonNegativeInt) -> BoundedHttpTimeoutSec:
    """Clamp outbound vertical feed and PocketCasts HTTP timeout seconds into ``[1, 30]``."""
    if timeout_sec < 1:
        return 1
    if timeout_sec > 30:
        return 30
    return timeout_sec


@jezz_callable
@icontract.require(lambda delay_ms: delay_ms >= 0)
@icontract.ensure(lambda result: 100 <= result <= 60_000)
def clamp_backoff_delay_ms(delay_ms: NonNegativeInt) -> BoundedBackoffDelayMs:
    """Clamp unofficial/vertical API retry backoff milliseconds into ``[100, 60000]``."""
    if delay_ms < 100:
        return 100
    if delay_ms > 60_000:
        return 60_000
    return delay_ms


@jezz_callable
@icontract.require(lambda title_similarity_bps: 0 <= title_similarity_bps <= 10_000)
@icontract.require(lambda author_overlap_count: author_overlap_count >= 0)
@icontract.require(lambda abs_year_delta: abs_year_delta >= 0)
@icontract.ensure(lambda result: 0 <= result <= 10_000)
@icontract.ensure(lambda abs_year_delta, result: (abs_year_delta <= 2) or (result == 0))
@icontract.ensure(
    lambda title_similarity_bps, result: (title_similarity_bps >= 5_500) or (result == 0)
)
@icontract.ensure(
    lambda title_similarity_bps, author_overlap_count, has_exact_doi, result: (
        has_exact_doi
        or ((title_similarity_bps >= 7_500 and author_overlap_count >= 1) or (result == 0))
    )
)
@icontract.ensure(
    lambda title_similarity_bps, author_overlap_count, abs_year_delta, result: (
        (not (title_similarity_bps >= 7_500 and author_overlap_count >= 1 and abs_year_delta <= 2))
        or (result >= 7_250)
    )
)
def classify_bibliographic_match_bps(
    title_similarity_bps: BasisPointsInt,
    author_overlap_count: NonNegativeInt,
    abs_year_delta: NonNegativeInt,
    has_exact_doi: bool,
) -> BasisPointsInt:
    """Score bibliographic match in ``[0, 10000]`` bps, rejecting chimeras and >2y lag."""
    if abs_year_delta > 2:
        return 0
    if title_similarity_bps < 5_500:
        return 0
    if not has_exact_doi and (title_similarity_bps < 7_500 or author_overlap_count < 1):
        return 0
    if title_similarity_bps < 7_500 and author_overlap_count < 1:
        return 0
    doi_bonus = 1_500 if has_exact_doi else 0
    author_bonus = 500 if author_overlap_count >= 2 else (250 if author_overlap_count == 1 else 0)
    raw_score = title_similarity_bps + doi_bonus + author_bonus - (abs_year_delta * 250)
    if raw_score > 10_000:
        return 10_000
    return raw_score


@jezz_callable
@icontract.require(lambda fact_subtype_rank: 0 <= fact_subtype_rank <= 4)
@icontract.require(lambda root_witness_count: root_witness_count >= 0)
@icontract.require(lambda min_root_witnesses: min_root_witnesses >= 1)
@icontract.ensure(
    lambda has_dropped_required_scopes, result: (not has_dropped_required_scopes) or (not result)
)
@icontract.ensure(lambda fact_subtype_rank, result: (fact_subtype_rank > 1) or (not result))
@icontract.ensure(
    lambda fact_subtype_rank, root_witness_count, min_root_witnesses, result: (
        (not result)
        or (root_witness_count >= min_root_witnesses)
        or (fact_subtype_rank == 3 and min_root_witnesses == 1)
    )
)
@icontract.ensure(
    lambda fact_subtype_rank, min_root_witnesses, has_dropped_required_scopes, result: (
        has_dropped_required_scopes
        or (fact_subtype_rank != 3)
        or (min_root_witnesses != 1)
        or result
    )
)
def admits_fact_under_profile_rubric(
    fact_subtype_rank: FactSubtypeRank,
    root_witness_count: NonNegativeInt,
    min_root_witnesses: PositiveInt,
    has_dropped_required_scopes: bool,
) -> bool:
    """Return True iff FactNode rank, root witnesses, and preserved scopes satisfy rubric."""
    if has_dropped_required_scopes:
        return False
    if fact_subtype_rank <= 1:
        return False
    if root_witness_count >= min_root_witnesses:
        return True
    return fact_subtype_rank == 3 and min_root_witnesses == 1
