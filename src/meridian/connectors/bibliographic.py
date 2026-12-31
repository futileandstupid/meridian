"""READ_ONLY primary bibliographic registry connector and 3-tier OA/abstract verifier."""

import asyncio
import re
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Final, Self
from xml.etree.ElementTree import Element

import httpx
from alloy.domain import ValidatedCoreEnvelope
from augur.domain import (
    BoundConnectorCapability,
    BoundedCitationHopDepth,
    BoundedIngestBatchLimit,
    BoundedPublicationYear,
    CitationVerificationOutput,
    ConnectorCapabilitySpec,
    ExternalCitationRef,
    HttpUrlStr,
    MutationPosture,
    UpstreamCitationStatus,
    clamp_citation_hop_depth,
)
from bedrock.domain import (
    ArtifactLakePort,
    ArtifactWriteReceipt,
    HybridIndexPort,
    IndexedPassage,
    ProvenanceSpan,
)
from conduit.domain import SanitizedUrlStr, sanitize_captured_url
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedText,
    BudgetExceededError,
    IdentifierStr,
    InstanceGuard,
    LoopBudget,
    NonNegativeInt,
    ShortText,
    jezz_callable,
)
from pydantic import BaseModel, Field, TypeAdapter, ValidationError, model_validator

from meridian.connectors.feeds import (
    BoundedFeedResponseBytes,
    FeedJsonValue,
    GuardedAsyncHttpClient,
    assert_xml_free_of_doctype_and_entities,
    validate_public_feed_url,
)
from meridian.connectors.pocketcasts import compute_pocketcasts_retry_delay_ms
from meridian.domain.bounds import (
    BasisPointsInt,
    BoundedBackoffDelayMs,
    BoundedFeedItemLimit,
    BoundedHttpTimeoutSec,
    admits_vertical_readonly_rank,
    clamp_backoff_delay_ms,
    clamp_feed_item_limit,
    clamp_http_timeout_sec,
    classify_bibliographic_match_bps,
)

type AsyncSleepMsFn = Callable[[int], Awaitable[None]]
type GuardedSleepFn = Annotated[AsyncSleepMsFn, InstanceGuard(Callable)]
type InvertedIndexMap = Annotated[
    Mapping[BoundedText, Sequence[NonNegativeInt]],
    InstanceGuard(Mapping),
]
type AuthorNameSeq = Annotated[Sequence[ShortText], Field(max_length=128)]

_JSON_ADAPTER: Final[TypeAdapter[FeedJsonValue]] = TypeAdapter(FeedJsonValue)
_MAX_BIBLIO_RESPONSE_BYTES: Final[int] = 524_288
_STREAM_CHUNK_BYTES: Final[int] = 16_384
_MAX_REDIRECT_HOPS: Final[int] = 5
_MAX_HTTP_ATTEMPTS: Final[int] = 3
_PASSAGE_CHUNK_BYTES: Final[int] = 4_000
_REDIRECT_CODES: Final[frozenset[int]] = frozenset({301, 302, 303, 307, 308})
_RETRYABLE_CODES: Final[frozenset[int]] = frozenset({429, 503})
_FORBIDDEN_SCRAPER_SUBSTRINGS: Final[tuple[str, ...]] = (
    "scholar.google.",
    "www.google.",
    "//google.",
    "bing.com",
    "duckduckgo.com",
    "search.yahoo.com",
)
_TITLE_STOPWORDS: Final[frozenset[str]] = frozenset(
    {"the", "and", "for", "with", "from", "into", "over", "under", "via", "using", "that", "this"}
)
_WORD_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]{2,}")
_HTML_TAG_RE: Final[re.Pattern[str]] = re.compile(r"<[^>]+>")
_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_DOI_RE: Final[re.Pattern[str]] = re.compile(r"\b10\.\d{4,9}/[^\s\"'<>)\]]+", flags=re.IGNORECASE)
_ARXIV_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:arxiv:|/abs/|/pdf/|^)(\d{4}\.\d{4,5})(?:v\d+)?",
    flags=re.IGNORECASE,
)
_PMID_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:pmid:\s*|pubmed\.ncbi\.nlm\.nih\.gov/)(\d{4,10})\b",
    flags=re.IGNORECASE,
)
_YEAR_PARENS_RE: Final[re.Pattern[str]] = re.compile(r"\(\s*(?:19|20)\d{2}\s*\)")


class _BiblioHttpFetchError(RuntimeError):
    """Transient HTTP retry exhaustion or redirect limit failure on a registry hop."""


class BibliographicRegistryKind(StrEnum):
    """Curated primary scholarly metadata and open-access full-text registries."""

    CROSSREF = "crossref"
    OPENALEX = "openalex"
    ARXIV = "arxiv"
    PUBMED = "pubmed"


class BibliographicWorkRecord(BaseModel):
    """Normalized scholarly work metadata resolved from a curated primary registry."""

    model_config = STRICT_FROZEN_CONFIG

    registry: BibliographicRegistryKind
    title: ShortText
    authors: Annotated[
        tuple[ShortText, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=128),
    ] = ()
    published_year: BoundedPublicationYear | None = None
    venue: BoundedText = ""
    doi: ShortText | None = None
    arxiv_id: ShortText | None = None
    pmid: ShortText | None = None
    pmcid: ShortText | None = None
    oa_fulltext_url: SanitizedUrlStr | None = None
    abstract_text: BoundedText = ""
    match_score_bps: BasisPointsInt = 0


class BibliographicLookupResult(BaseModel):
    """Plane B JSON-clean response model for ``bibliographic_lookup_work`` and search tools."""

    model_config = STRICT_FROZEN_CONFIG

    count: NonNegativeInt
    works: Annotated[
        tuple[BibliographicWorkRecord, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=200),
    ] = ()


def _assert_curated_registry_url(raw_url: str, label: str) -> None:
    lowered = raw_url.strip().lower()
    if any(bad in lowered for bad in _FORBIDDEN_SCRAPER_SUBSTRINGS):
        msg = (
            f"BibliographicConnectorConfig '{label}' forbids uncurated web/scraper index "
            f"'{raw_url}' (INV-BIB-001)."
        )
        raise ValueError(msg)


class BibliographicConnectorConfig(BaseModel):
    """Configuration for ``BibliographicRegistryConnector`` enforcing curated registries."""

    model_config = STRICT_FROZEN_CONFIG

    connector_id: IdentifierStr = "bibliographic"
    polite_mailto: ShortText | None = None
    crossref_base_url: HttpUrlStr = "https://api.crossref.org"
    openalex_base_url: HttpUrlStr = "https://api.openalex.org"
    arxiv_api_url: HttpUrlStr = "https://export.arxiv.org/api/query"
    pubmed_base_url: HttpUrlStr = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    corpus_namespace: IdentifierStr = "meridian_scientific_literature"
    timeout_sec: BoundedHttpTimeoutSec = 15
    item_limit: BoundedFeedItemLimit = 10
    base_backoff_ms: BoundedBackoffDelayMs = 250
    max_response_bytes: BoundedFeedResponseBytes = _MAX_BIBLIO_RESPONSE_BYTES

    @model_validator(mode="after")
    def _enforce_curated_endpoints(self) -> Self:
        for label, url_val in (
            ("crossref_base_url", self.crossref_base_url),
            ("openalex_base_url", self.openalex_base_url),
            ("arxiv_api_url", self.arxiv_api_url),
            ("pubmed_base_url", self.pubmed_base_url),
        ):
            _assert_curated_registry_url(url_val, label)
        return self

    @classmethod
    @jezz_callable
    def from_unclamped(
        cls,
        *,
        polite_mailto: ShortText | None = None,
        corpus_namespace: IdentifierStr = "meridian_scientific_literature",
        timeout_sec: NonNegativeInt = 15,
        item_limit: NonNegativeInt = 10,
        base_backoff_ms: NonNegativeInt = 250,
    ) -> BibliographicConnectorConfig:
        """Clamp timeout, item limit, and retry backoff bounds for bibliographic lookups."""
        cleaned_mailto = polite_mailto.strip() if polite_mailto and polite_mailto.strip() else None
        return cls(
            polite_mailto=cleaned_mailto,
            corpus_namespace=corpus_namespace,
            timeout_sec=clamp_http_timeout_sec(timeout_sec),
            item_limit=clamp_feed_item_limit(item_limit),
            base_backoff_ms=clamp_backoff_delay_ms(base_backoff_ms),
        )


@dataclass(frozen=True)
class _BiblioRuntimeCtx:
    config: BibliographicConnectorConfig
    http_client: httpx.AsyncClient | None
    sleep_ms_fn: AsyncSleepMsFn


async def _default_biblio_sleep_ms(delay_ms: int) -> None:
    clamped_ms = clamp_backoff_delay_ms(max(0, delay_ms))
    async with asyncio.timeout((clamped_ms / 1000.0) + 5.0):
        await asyncio.sleep(clamped_ms / 1000.0)


def _strip_markup(raw_text: str) -> str:
    without_tags = _HTML_TAG_RE.sub(" ", raw_text)
    return _WHITESPACE_RE.sub(" ", without_tags).strip()


def _tokenize_title(raw_title: str) -> frozenset[str]:
    all_tokens = [tok for tok in _WORD_TOKEN_RE.findall(raw_title.lower()) if not tok.isdigit()]
    filtered = [tok for tok in all_tokens if tok not in _TITLE_STOPWORDS]
    chosen = filtered if filtered else all_tokens
    return frozenset(chosen[:128])


@jezz_callable
def compute_title_similarity_bps(
    expected_title: BoundedText,
    candidate_title: BoundedText,
) -> BasisPointsInt:
    """Compute Sorensen-Dice lexical title similarity in ``[0, 10000]`` basis points."""
    left = _tokenize_title(expected_title)
    right = _tokenize_title(candidate_title)
    if not left or not right:
        return 0
    overlap = len(left & right)
    score = (2 * overlap * 10_000) // (len(left) + len(right))
    return min(10_000, max(0, score))


def _extract_surname_tokens(author_name: str) -> set[str]:
    cleaned = author_name.strip().lower()
    if not cleaned:
        return set()
    if "," in cleaned:
        family_part = cleaned.split(",", maxsplit=1)[0]
        return {tok for tok in _WORD_TOKEN_RE.findall(family_part) if len(tok) >= 2}
    parts = [tok for tok in _WORD_TOKEN_RE.findall(cleaned) if len(tok) >= 2]
    return {parts[-1]} if parts else set()


@jezz_callable
def count_author_surname_overlap(
    attributed_authors: AuthorNameSeq,
    work_authors: AuthorNameSeq,
) -> NonNegativeInt:
    """Count overlapping normalized author surnames between attributed and registry authors."""
    attr_set: set[str] = set()
    for name in attributed_authors[:64]:
        attr_set.update(_extract_surname_tokens(name))
    work_set: set[str] = set()
    for name in work_authors[:128]:
        work_set.update(_extract_surname_tokens(name))
    return len(attr_set & work_set)


@jezz_callable
def reconstruct_openalex_abstract(inverted_index: InvertedIndexMap) -> BoundedText:
    """Reconstruct linear abstract prose from OpenAlex ``abstract_inverted_index`` map."""
    positioned: list[tuple[int, str]] = []
    budget = LoopBudget(max_steps=8_192)
    for token, positions in inverted_index.items():
        clean_tok = token.strip()
        if not clean_tok:
            continue
        for pos in positions[:512]:
            budget.tick()
            positioned.append((int(pos), clean_tok))
            if len(positioned) >= 4_096:
                break
        if len(positioned) >= 4_096:
            break
    if not positioned:
        return ""
    positioned.sort(key=lambda pair: pair[0])
    return " ".join(word for _pos, word in positioned)[:65_536]


def _extract_doi(raw: str | None) -> str | None:
    if raw is None or not raw.strip():
        return None
    cleaned = raw.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:", "DOI:"):
        if cleaned.startswith(prefix):
            cleaned = cleaned.removeprefix(prefix)
            break
    match = _DOI_RE.search(cleaned)
    if match is None:
        return None
    norm = match.group(0).rstrip(".,;:!?)]'\"")
    return norm.lower()[:256] if norm else None


def _extract_arxiv_id(raw: str | None) -> str | None:
    if raw is None or not raw.strip():
        return None
    match = _ARXIV_RE.search(raw.strip())
    return match.group(1)[:64] if match is not None else None


def _extract_pmid(raw: str | None) -> str | None:
    if raw is None or not raw.strip():
        return None
    match = _PMID_RE.search(raw.strip())
    return match.group(1)[:32] if match is not None else None


def _sanitize_allowed_oa_url(raw_url: str | None) -> SanitizedUrlStr | None:
    if raw_url is None or not raw_url.strip():
        return None
    lowered = raw_url.strip().lower()
    if any(bad in lowered for bad in _FORBIDDEN_SCRAPER_SUBSTRINGS):
        return None
    try:
        sanitized = sanitize_captured_url(raw_url.strip())
    except ValueError:
        return None
    parsed = httpx.URL(sanitized)
    if parsed.scheme not in {"http", "https"} or not parsed.host:
        return None
    return sanitized


def _build_polite_user_agent(mailto: str | None) -> str:
    if mailto:
        return f"meridian-bibliographic/0.4 (mailto:{mailto})"
    return "meridian-bibliographic/0.4"


def _append_mailto_param(url_str: str, mailto: str | None) -> str:
    if not mailto:
        return url_str
    sep = "&" if "?" in url_str else "?"
    return f"{url_str}{sep}mailto={urllib.parse.quote(mailto, safe='@.')}"


async def _read_streamed_bytes(resp: httpx.Response, max_bytes: int) -> bytes:
    cap = min(_MAX_BIBLIO_RESPONSE_BYTES, max(1_024, max_bytes))
    buf = bytearray()
    budget = LoopBudget(max_steps=(cap // _STREAM_CHUNK_BYTES) + 64)
    async for chunk in resp.aiter_bytes(chunk_size=_STREAM_CHUNK_BYTES):
        budget.tick()
        if len(buf) + len(chunk) > cap:
            msg = f"Bibliographic HTTP response exceeded {cap}-byte cap (INV-BIB-001)."
            raise BudgetExceededError(msg)
        buf.extend(chunk)
    return bytes(buf)


async def _send_single_biblio_hop(
    client: httpx.AsyncClient,
    url: httpx.URL,
    headers: Mapping[str, str],
    timeout_sec: int,
    max_bytes: int,
) -> tuple[int, str | None, str | None, bytes, str]:
    req = client.build_request("GET", url, headers=headers, timeout=float(timeout_sec))
    async with asyncio.timeout(float(timeout_sec)):
        resp = await client.send(req, stream=True, follow_redirects=False)
        try:
            code = resp.status_code
            if code in _REDIRECT_CODES:
                return code, resp.headers.get("location", "").strip(), None, b"", ""
            if code in _RETRYABLE_CODES:
                return code, None, resp.headers.get("retry-after"), b"", ""
            resp.raise_for_status()
            body = await _read_streamed_bytes(resp, max_bytes)
            return code, None, None, body, resp.headers.get("content-type", "")
        finally:
            await resp.aclose()


async def _fetch_with_retries_and_redirects(
    client: httpx.AsyncClient,
    ctx: _BiblioRuntimeCtx,
    raw_url: str,
) -> tuple[bytes, str]:
    _assert_curated_registry_url(raw_url, "outbound_url")
    require_dns = ctx.http_client is None
    timeout_sec = clamp_http_timeout_sec(ctx.config.timeout_sec)
    validated = await validate_public_feed_url(raw_url, require_resolvable_dns=require_dns)
    current_url = httpx.URL(validated)
    headers = {
        "User-Agent": _build_polite_user_agent(ctx.config.polite_mailto),
        "Accept": "application/json, application/atom+xml, application/xml, text/xml, text/plain",
    }
    hops = 0
    attempt = 1
    budget = LoopBudget(max_steps=(_MAX_REDIRECT_HOPS + 1) * _MAX_HTTP_ATTEMPTS + 2)
    while hops <= _MAX_REDIRECT_HOPS:
        budget.tick()
        code, redir, retry_hdr, body, ct = await _send_single_biblio_hop(
            client,
            current_url,
            headers,
            timeout_sec,
            ctx.config.max_response_bytes,
        )
        if code in _RETRYABLE_CODES:
            if attempt >= _MAX_HTTP_ATTEMPTS:
                msg = f"Bibliographic registry '{current_url}' returned HTTP {code} after retries."
                raise _BiblioHttpFetchError(msg)
            delay_ms = compute_pocketcasts_retry_delay_ms(
                retry_hdr,
                attempt=attempt,
                base_backoff_ms=ctx.config.base_backoff_ms,
            )
            await ctx.sleep_ms_fn(delay_ms)
            attempt += 1
            continue
        if redir is None:
            return body, ct
        if not redir or hops >= _MAX_REDIRECT_HOPS:
            msg = f"Invalid or excessive HTTP redirect from '{current_url}'."
            raise _BiblioHttpFetchError(msg)
        hops += 1
        attempt = 1
        next_raw = str(current_url.join(redir))
        _assert_curated_registry_url(next_raw, "redirect_url")
        next_valid = await validate_public_feed_url(next_raw, require_resolvable_dns=require_dns)
        current_url = httpx.URL(next_valid)
    msg = f"Exceeded maximum redirect hops ({_MAX_REDIRECT_HOPS}) for '{raw_url}'."
    raise _BiblioHttpFetchError(msg)


async def _dispatch_biblio_get(ctx: _BiblioRuntimeCtx, raw_url: str) -> tuple[bytes, str]:
    if ctx.http_client is not None:
        return await _fetch_with_retries_and_redirects(ctx.http_client, ctx, raw_url)
    timeout_sec = clamp_http_timeout_sec(ctx.config.timeout_sec)
    async with httpx.AsyncClient(timeout=float(timeout_sec), follow_redirects=False) as owned:
        return await _fetch_with_retries_and_redirects(owned, ctx, raw_url)


def _clamp_pub_year(raw_year: object) -> BoundedPublicationYear | None:
    if isinstance(raw_year, int) and not isinstance(raw_year, bool) and 1000 <= raw_year <= 2100:
        return raw_year
    if isinstance(raw_year, str) and len(raw_year) >= 4 and raw_year[:4].isdigit():
        parsed = int(raw_year[:4])
        return parsed if 1000 <= parsed <= 2100 else None
    return None


def _extract_crossref_year(item: Mapping[str, FeedJsonValue]) -> BoundedPublicationYear | None:
    for key in ("issued", "published-print", "published-online", "created"):
        node = item.get(key)
        parts = node.get("date-parts") if isinstance(node, dict) else None
        if isinstance(parts, list) and parts and isinstance(parts[0], list) and parts[0]:
            yr = _clamp_pub_year(parts[0][0])
            if yr is not None:
                return yr
    return None


def _extract_crossref_authors(item: Mapping[str, FeedJsonValue]) -> tuple[ShortText, ...]:
    raw_authors = item.get("author")
    if not isinstance(raw_authors, list):
        return ()
    names: list[str] = []
    for entry in raw_authors[:64]:
        if not isinstance(entry, dict):
            continue
        fam = entry.get("family")
        giv = entry.get("given")
        fam_s = fam.strip() if isinstance(fam, str) else ""
        giv_s = giv.strip() if isinstance(giv, str) else ""
        full = f"{giv_s} {fam_s}".strip() if giv_s else fam_s
        if full:
            names.append(full[:512])
    return tuple(names)


def _parse_crossref_work(item: Mapping[str, FeedJsonValue]) -> BibliographicWorkRecord | None:
    raw_titles = item.get("title")
    first_title = (
        raw_titles[0].strip()
        if isinstance(raw_titles, list) and raw_titles and isinstance(raw_titles[0], str)
        else ""
    )
    if not first_title:
        return None
    raw_doi = item.get("DOI")
    doi = _extract_doi(raw_doi) if isinstance(raw_doi, str) else None
    raw_containers = item.get("container-title")
    venue = (
        raw_containers[0].strip()[:1024]
        if isinstance(raw_containers, list)
        and raw_containers
        and isinstance(raw_containers[0], str)
        else ""
    )
    raw_abs = item.get("abstract")
    abstract_txt = _strip_markup(raw_abs)[:65_536] if isinstance(raw_abs, str) else ""
    return BibliographicWorkRecord(
        registry=BibliographicRegistryKind.CROSSREF,
        title=_strip_markup(first_title)[:512],
        authors=_extract_crossref_authors(item),
        published_year=_extract_crossref_year(item),
        venue=venue,
        doi=doi,
        abstract_text=abstract_txt,
    )


def _extract_openalex_authors(item: Mapping[str, FeedJsonValue]) -> tuple[ShortText, ...]:
    raw_auth = item.get("authorships")
    if not isinstance(raw_auth, list):
        return ()
    names: list[str] = []
    for entry in raw_auth[:64]:
        author_obj = entry.get("author") if isinstance(entry, dict) else None
        disp = author_obj.get("display_name") if isinstance(author_obj, dict) else None
        if isinstance(disp, str) and disp.strip():
            names.append(disp.strip()[:512])
    return tuple(names)


def _extract_openalex_oa_url(item: Mapping[str, FeedJsonValue]) -> SanitizedUrlStr | None:
    best_oa = item.get("best_oa_location")
    if isinstance(best_oa, dict) and best_oa.get("is_oa") is not False:
        landing = best_oa.get("landing_page_url")
        pdf = best_oa.get("pdf_url")
        cand = landing if isinstance(landing, str) and landing.strip() else pdf
        if isinstance(cand, str):
            sanitized = _sanitize_allowed_oa_url(cand)
            if sanitized is not None:
                return sanitized
    oa_blk = item.get("open_access")
    raw_oa = oa_blk.get("oa_url") if isinstance(oa_blk, dict) else None
    return _sanitize_allowed_oa_url(raw_oa) if isinstance(raw_oa, str) else None


def _extract_openalex_external_ids(
    item: Mapping[str, FeedJsonValue],
) -> tuple[str | None, str | None]:
    ids_blk = item.get("ids")
    if not isinstance(ids_blk, dict):
        return None, None
    raw_pmid = ids_blk.get("pmid")
    raw_pmc = ids_blk.get("pmcid")
    pmid = (
        (_extract_pmid(raw_pmid) or raw_pmid.rsplit("/", maxsplit=1)[-1][:32])
        if isinstance(raw_pmid, str) and raw_pmid.strip()
        else None
    )
    pmcid = (
        raw_pmc.rsplit("/", maxsplit=1)[-1].strip()[:32]
        if isinstance(raw_pmc, str) and raw_pmc.strip()
        else None
    )
    return pmid, pmcid


def _extract_openalex_inverted_abstract(item: Mapping[str, FeedJsonValue]) -> str:
    raw_inv = item.get("abstract_inverted_index")
    if not isinstance(raw_inv, dict):
        return ""
    typed_inv: dict[str, list[int]] = {}
    for word, pos_list in raw_inv.items():
        if isinstance(word, str) and isinstance(pos_list, list):
            ints = [
                p
                for p in pos_list[:512]
                if isinstance(p, int) and not isinstance(p, bool) and p >= 0
            ]
            if ints:
                typed_inv[word[:1024]] = ints
    return reconstruct_openalex_abstract(typed_inv)


def _parse_openalex_work(item: Mapping[str, FeedJsonValue]) -> BibliographicWorkRecord | None:
    raw_title = item.get("display_name") or item.get("title")
    title = _strip_markup(raw_title)[:512] if isinstance(raw_title, str) else ""
    if not title:
        return None
    raw_doi = item.get("doi")
    doi = _extract_doi(raw_doi) if isinstance(raw_doi, str) else None
    oa_url = _extract_openalex_oa_url(item)
    pmid, pmcid = _extract_openalex_external_ids(item)
    prim_loc = item.get("primary_location")
    src_obj = prim_loc.get("source") if isinstance(prim_loc, dict) else None
    raw_venue = src_obj.get("display_name") if isinstance(src_obj, dict) else None
    venue = raw_venue.strip()[:1024] if isinstance(raw_venue, str) else ""
    return BibliographicWorkRecord(
        registry=BibliographicRegistryKind.OPENALEX,
        title=title,
        authors=_extract_openalex_authors(item),
        published_year=_clamp_pub_year(item.get("publication_year")),
        venue=venue,
        doi=doi,
        pmid=pmid,
        pmcid=pmcid,
        oa_fulltext_url=oa_url,
        abstract_text=_extract_openalex_inverted_abstract(item),
    )


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", maxsplit=1)[-1].lower()


def _elem_full_text(elem: Element) -> str:
    return _WHITESPACE_RE.sub(" ", "".join(elem.itertext())).strip()


def _child_elem_text(parent: Element, local_name: str) -> str:
    for child in parent:
        if _local_tag(child.tag) == local_name:
            return _elem_full_text(child)
    return ""


def _first_descendant_text(root_el: Element, local_name: str) -> str:
    for node in root_el.iter():
        if _local_tag(node.tag) == local_name:
            txt = _elem_full_text(node)
            if txt:
                return txt
    return ""


def _extract_arxiv_authors(entry: Element) -> tuple[ShortText, ...]:
    names = [
        nm[:512]
        for sub in entry
        if _local_tag(sub.tag) == "author"
        if (nm := _child_elem_text(sub, "name"))
    ]
    return tuple(names[:64])


def _extract_arxiv_oa_link(entry: Element) -> SanitizedUrlStr | None:
    for sub in entry:
        if _local_tag(sub.tag) == "link" and sub.attrib.get("title", "").lower() == "html":
            sanitized = _sanitize_allowed_oa_url(sub.attrib.get("href"))
            if sanitized is not None:
                return sanitized
    return None


def _parse_single_arxiv_entry(entry: Element) -> BibliographicWorkRecord | None:
    title = _child_elem_text(entry, "title")[:512]
    summary = _child_elem_text(entry, "summary")[:65_536]
    aid = _extract_arxiv_id(_child_elem_text(entry, "id"))
    if not title or not (aid or summary):
        return None
    return BibliographicWorkRecord(
        registry=BibliographicRegistryKind.ARXIV,
        title=title,
        authors=_extract_arxiv_authors(entry),
        published_year=_clamp_pub_year(_child_elem_text(entry, "published")),
        venue="arXiv",
        doi=_extract_doi(_child_elem_text(entry, "doi")),
        arxiv_id=aid,
        oa_fulltext_url=_extract_arxiv_oa_link(entry),
        abstract_text=summary,
    )


def _parse_arxiv_atom_xml(raw_bytes: bytes) -> tuple[BibliographicWorkRecord, ...]:
    xml_text = raw_bytes.decode("utf-8", errors="replace")
    assert_xml_free_of_doctype_and_entities(xml_text)
    root = ET.fromstring(xml_text)
    parsed = [
        _parse_single_arxiv_entry(child) for child in root[:64] if _local_tag(child.tag) == "entry"
    ]
    return tuple(w for w in parsed if w is not None)


def _extract_pubmed_authors(art_el: Element) -> tuple[ShortText, ...]:
    authors: list[str] = []
    for node in art_el.iter():
        if _local_tag(node.tag) == "author":
            full = f"{_child_elem_text(node, 'forename')} {_child_elem_text(node, 'lastname')}"
            cleaned = full.strip()
            if cleaned:
                authors.append(cleaned[:512])
    return tuple(authors[:64])


def _parse_single_pubmed_article(art_el: Element) -> BibliographicWorkRecord | None:
    title = _first_descendant_text(art_el, "articletitle")[:512]
    if not title:
        return None
    abstract_parts = [
        txt
        for node in art_el.iter()
        if _local_tag(node.tag) == "abstracttext"
        if (txt := _elem_full_text(node))
    ]
    id_map = {
        node.attrib.get("IdType", "").lower(): _elem_full_text(node)
        for node in art_el.iter()
        if _local_tag(node.tag) == "articleid"
    }
    raw_pmid = id_map.get("pubmed", "")
    raw_pmc = id_map.get("pmc", "")
    return BibliographicWorkRecord(
        registry=BibliographicRegistryKind.PUBMED,
        title=title,
        authors=_extract_pubmed_authors(art_el),
        published_year=_clamp_pub_year(_first_descendant_text(art_el, "year")),
        venue=_first_descendant_text(art_el, "title")[:1024],
        doi=_extract_doi(id_map.get("doi")),
        pmid=raw_pmid[:32] if raw_pmid else None,
        pmcid=raw_pmc[:32] if raw_pmc else None,
        abstract_text=" ".join(abstract_parts)[:65_536],
    )


def _parse_pubmed_xml(raw_bytes: bytes) -> tuple[BibliographicWorkRecord, ...]:
    xml_text = raw_bytes.decode("utf-8", errors="replace")
    assert_xml_free_of_doctype_and_entities(xml_text)
    root = ET.fromstring(xml_text)
    parsed = [
        _parse_single_pubmed_article(child)
        for child in root[:64]
        if _local_tag(child.tag) == "pubmedarticle"
    ]
    return tuple(w for w in parsed if w is not None)


async def _safe_registry_get(ctx: _BiblioRuntimeCtx, url: str) -> bytes | None:
    try:
        body, _ct = await _dispatch_biblio_get(ctx, url)
        return body
    except httpx.HTTPError, TimeoutError, BudgetExceededError, _BiblioHttpFetchError:
        return None


async def _query_crossref(
    ctx: _BiblioRuntimeCtx,
    doi: str | None,
    query: str | None,
    limit: int,
) -> tuple[BibliographicWorkRecord, ...]:
    base = ctx.config.crossref_base_url.rstrip("/")
    mailto = ctx.config.polite_mailto
    url = (
        _append_mailto_param(f"{base}/works/{urllib.parse.quote(doi, safe='')}", mailto)
        if doi
        else _append_mailto_param(
            f"{base}/works?query.bibliographic={urllib.parse.quote(query or '')}&rows={limit}",
            mailto,
        )
    )
    raw = await _safe_registry_get(ctx, url)
    if not raw:
        return ()
    try:
        decoded = _JSON_ADAPTER.validate_json(raw)
    except ValidationError:
        return ()
    msg_node = decoded.get("message") if isinstance(decoded, dict) else None
    if not isinstance(msg_node, dict):
        return ()
    if doi:
        single = _parse_crossref_work(msg_node)
        return (single,) if single is not None else ()
    items = msg_node.get("items")
    if not isinstance(items, list):
        return ()
    out = [_parse_crossref_work(it) for it in items[:limit] if isinstance(it, dict)]
    return tuple(w for w in out if w is not None)


async def _query_openalex(
    ctx: _BiblioRuntimeCtx,
    doi: str | None,
    query: str | None,
    limit: int,
) -> tuple[BibliographicWorkRecord, ...]:
    base = ctx.config.openalex_base_url.rstrip("/")
    mailto = ctx.config.polite_mailto
    url = (
        _append_mailto_param(f"{base}/works/https://doi.org/{doi}", mailto)
        if doi
        else _append_mailto_param(
            f"{base}/works?search={urllib.parse.quote(query or '')}&per-page={limit}",
            mailto,
        )
    )
    raw = await _safe_registry_get(ctx, url)
    if not raw:
        return ()
    try:
        decoded = _JSON_ADAPTER.validate_json(raw)
    except ValidationError:
        return ()
    if not isinstance(decoded, dict):
        return ()
    if doi:
        single = _parse_openalex_work(decoded)
        return (single,) if single is not None else ()
    results = decoded.get("results")
    if not isinstance(results, list):
        return ()
    out = [_parse_openalex_work(it) for it in results[:limit] if isinstance(it, dict)]
    return tuple(w for w in out if w is not None)


async def _query_arxiv(
    ctx: _BiblioRuntimeCtx,
    arxiv_id: str | None,
    query: str | None,
    limit: int,
) -> tuple[BibliographicWorkRecord, ...]:
    api = ctx.config.arxiv_api_url
    sep = "&" if "?" in api else "?"
    url = (
        f"{api}{sep}id_list={urllib.parse.quote(arxiv_id)}&max_results=5"
        if arxiv_id
        else f"{api}{sep}search_query=all:{urllib.parse.quote(query or '')}&max_results={limit}"
    )
    raw = await _safe_registry_get(ctx, url)
    if not raw:
        return ()
    try:
        return _parse_arxiv_atom_xml(raw)
    except ET.ParseError:
        return ()


async def _search_pubmed_ids(
    ctx: _BiblioRuntimeCtx,
    base: str,
    term: str,
    limit: int,
) -> list[str]:
    search_url = (
        f"{base}/esearch.fcgi?db=pubmed&retmode=json&retmax={limit}&term={urllib.parse.quote(term)}"
    )
    s_raw = await _safe_registry_get(ctx, search_url)
    if not s_raw:
        return []
    try:
        s_doc = _JSON_ADAPTER.validate_json(s_raw)
    except ValidationError:
        return []
    es = s_doc.get("esearchresult") if isinstance(s_doc, dict) else None
    id_list = es.get("idlist") if isinstance(es, dict) else None
    if not isinstance(id_list, list):
        return []
    return [x.strip() for x in id_list[:limit] if isinstance(x, str) and x.strip()]


async def _query_pubmed(
    ctx: _BiblioRuntimeCtx,
    pmid: str | None,
    term: str | None,
    limit: int,
) -> tuple[BibliographicWorkRecord, ...]:
    base = ctx.config.pubmed_base_url.rstrip("/")
    pmids: list[str] = [pmid] if pmid else []
    if not pmids and term:
        pmids = await _search_pubmed_ids(ctx, base, term, limit)
    if not pmids:
        return ()
    fetch_url = f"{base}/efetch.fcgi?db=pubmed&retmode=xml&id={','.join(pmids)}"
    f_raw = await _safe_registry_get(ctx, fetch_url)
    if not f_raw:
        return ()
    try:
        return _parse_pubmed_xml(f_raw)
    except ET.ParseError:
        return ()


def _extract_claimed_title_text(
    ref: ExternalCitationRef,
    doi: str | None,
    arxiv_id: str | None,
) -> str:
    txt = ref.raw_citation_text
    if doi:
        txt = re.sub(re.escape(doi), " ", txt, flags=re.IGNORECASE)
    if arxiv_id:
        txt = re.sub(rf"(?:arxiv:)?{re.escape(arxiv_id)}(?:v\d+)?", " ", txt, flags=re.IGNORECASE)
    txt = _YEAR_PARENS_RE.sub(" ", txt)
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:", "arXiv:"):
        txt = txt.replace(prefix, " ")
    for author in ref.attributed_authors:
        for surname in _extract_surname_tokens(author):
            txt = re.sub(rf"\b{re.escape(surname)}\b", " ", txt, flags=re.IGNORECASE)
    if ref.venue:
        txt = re.sub(rf"\b{re.escape(ref.venue)}\b", " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bet\s+al\.?\b", " ", txt, flags=re.IGNORECASE)
    return _WHITESPACE_RE.sub(" ", txt).strip(" ,.;:-")


def _score_candidate_against_ref(
    ref: ExternalCitationRef,
    work: BibliographicWorkRecord,
    ref_doi: str | None,
    ref_arxiv: str | None,
) -> BibliographicWorkRecord:
    exact_doi = bool(ref_doi and work.doi and ref_doi.lower() == work.doi.lower())
    exact_arxiv = bool(ref_arxiv and work.arxiv_id and ref_arxiv == work.arxiv_id)
    has_exact_id = exact_doi or exact_arxiv

    claimed_title = _extract_claimed_title_text(ref, ref_doi, ref_arxiv)
    claimed_tokens = _tokenize_title(claimed_title)
    title_bps = (
        10_000
        if (has_exact_id and len(claimed_tokens) < 2)
        else compute_title_similarity_bps(claimed_title, work.title)
    )
    if ref.attributed_authors:
        author_overlap = count_author_surname_overlap(ref.attributed_authors, work.authors)
    elif has_exact_id:
        author_overlap = 1
    else:
        author_overlap = count_author_surname_overlap((ref.raw_citation_text,), work.authors)

    year_delta = (
        abs(ref.published_year - work.published_year)
        if (ref.published_year is not None and work.published_year is not None)
        else 0
    )
    score = classify_bibliographic_match_bps(title_bps, author_overlap, year_delta, has_exact_id)
    return work.model_copy(update={"match_score_bps": score})


def _merge_admitted_candidates(
    scored: Sequence[BibliographicWorkRecord],
) -> BibliographicWorkRecord | None:
    admitted = sorted(
        (w for w in scored if w.match_score_bps > 0),
        key=lambda w: w.match_score_bps,
        reverse=True,
    )
    if not admitted:
        return None
    best = admitted[0]
    oa_url = best.oa_fulltext_url or next(
        (w.oa_fulltext_url for w in admitted if w.oa_fulltext_url),
        None,
    )
    pmcid = best.pmcid or next((w.pmcid for w in admitted if w.pmcid), None)
    abstract_txt = best.abstract_text or next(
        (w.abstract_text for w in admitted if w.abstract_text),
        "",
    )
    doi = best.doi or next((w.doi for w in admitted if w.doi), None)
    arxiv_id = best.arxiv_id or next((w.arxiv_id for w in admitted if w.arxiv_id), None)
    pmid = best.pmid or next((w.pmid for w in admitted if w.pmid), None)
    venue = best.venue or next((w.venue for w in admitted if w.venue), "")
    return best.model_copy(
        update={
            "oa_fulltext_url": oa_url,
            "pmcid": pmcid,
            "abstract_text": abstract_txt,
            "doi": doi,
            "arxiv_id": arxiv_id,
            "pmid": pmid,
            "venue": venue,
        }
    )


async def _fetch_candidates_for_ref(
    ctx: _BiblioRuntimeCtx,
    ref: ExternalCitationRef,
) -> tuple[tuple[BibliographicWorkRecord, ...], str | None, str | None]:
    doi = _extract_doi(ref.doi) or _extract_doi(ref.url) or _extract_doi(ref.raw_citation_text)
    arxiv_id = (
        _extract_arxiv_id(ref.arxiv_id)
        or _extract_arxiv_id(ref.url)
        or _extract_arxiv_id(ref.raw_citation_text)
    )
    pmid = _extract_pmid(ref.url) or _extract_pmid(ref.raw_citation_text)
    candidates: list[BibliographicWorkRecord] = []
    lim = min(10, ctx.config.item_limit)

    if doi:
        candidates.extend(await _query_crossref(ctx, doi, None, lim))
        candidates.extend(await _query_openalex(ctx, doi, None, lim))
        if not any(w.oa_fulltext_url or w.abstract_text for w in candidates):
            candidates.extend(await _query_pubmed(ctx, pmid, f"{doi}[AID]", lim))
    if arxiv_id:
        candidates.extend(await _query_arxiv(ctx, arxiv_id, None, lim))
    if pmid and not doi:
        candidates.extend(await _query_pubmed(ctx, pmid, None, lim))
    if not doi and not arxiv_id and not pmid:
        q_text = ref.raw_citation_text[:256]
        candidates.extend(await _query_openalex(ctx, None, q_text, lim))
        candidates.extend(await _query_crossref(ctx, None, q_text, lim))
    return tuple(candidates), doi, arxiv_id


def _normalize_primary_fulltext_bytes(raw_bytes: bytes, content_type: str) -> bytes | None:
    if not raw_bytes or raw_bytes.lstrip().startswith(b"%PDF-"):
        return None
    low_ct = content_type.lower()
    if "pdf" in low_ct or "octet-stream" in low_ct:
        return None
    text = raw_bytes.decode("utf-8", errors="replace")
    if "xml" in low_ct or text.lstrip().startswith("<?xml"):
        assert_xml_free_of_doctype_and_entities(text)
        try:
            extracted = _elem_full_text(ET.fromstring(text))
        except ET.ParseError:
            extracted = _strip_markup(text)
    elif "html" in low_ct or "<html" in text[:512].lower():
        assert_xml_free_of_doctype_and_entities(text)
        extracted = _strip_markup(text)
    else:
        extracted = text.strip()
    return extracted.encode("utf-8") if len(extracted) >= 24 else None


async def _fetch_optional_tier1_url(
    ctx: _BiblioRuntimeCtx,
    url: str,
    default_ct: str = "",
) -> bytes | None:
    try:
        raw_bytes, ct = await _dispatch_biblio_get(ctx, url)
    except httpx.HTTPError, TimeoutError, BudgetExceededError, _BiblioHttpFetchError:
        return None
    return _normalize_primary_fulltext_bytes(raw_bytes, ct or default_ct)


async def _try_fetch_tier1_primary_bytes(
    ctx: _BiblioRuntimeCtx,
    work: BibliographicWorkRecord,
) -> bytes | None:
    if work.oa_fulltext_url is not None:
        norm_oa = await _fetch_optional_tier1_url(ctx, work.oa_fulltext_url)
        if norm_oa is not None:
            return norm_oa
    if not work.pmcid:
        return None
    pmc_num = work.pmcid.removeprefix("PMC").strip()
    if not pmc_num:
        return None
    pmc_url = (
        f"{ctx.config.pubmed_base_url.rstrip('/')}/efetch.fcgi"
        f"?db=pmc&id=PMC{urllib.parse.quote(pmc_num)}&retmode=xml"
    )
    return await _fetch_optional_tier1_url(ctx, pmc_url, "application/xml")


def _format_abstract_archive_bytes(work: BibliographicWorkRecord) -> bytes:
    header_lines = [
        f"Title: {work.title}",
        f"Registry: {work.registry.value}",
    ]
    if work.authors:
        header_lines.append(f"Authors: {', '.join(work.authors)}")
    if work.published_year is not None:
        header_lines.append(f"Year: {work.published_year}")
    if work.venue:
        header_lines.append(f"Venue: {work.venue}")
    if work.doi:
        header_lines.append(f"DOI: {work.doi}")
    if work.arxiv_id:
        header_lines.append(f"arXiv: {work.arxiv_id}")
    header_lines.extend(("", f"Official Abstract: {work.abstract_text}"))
    return "\n".join(header_lines).encode("utf-8")


def _align_utf8_chunk_end(payload: bytes, offset: int, raw_end: int) -> int:
    end = raw_end
    for _ in range(4):
        if end >= len(payload) or (payload[end] & 0xC0) != 0x80:
            break
        end -= 1
    return end if end > offset else raw_end


def _archive_verified_blob(
    payload: bytes,
    ref_id: str,
    namespace: str,
    artifact_lake: ArtifactLakePort,
    hybrid_index: HybridIndexPort,
) -> tuple[ArtifactWriteReceipt, tuple[IndexedPassage, ...]]:
    receipt = artifact_lake.put_blob(payload, media_type="text/plain")
    passages: list[IndexedPassage] = []
    offset = 0
    chunk_idx = 0
    total = len(payload)
    budget = LoopBudget(max_steps=(total // _PASSAGE_CHUNK_BYTES) + 16)
    while offset < total:
        budget.tick()
        raw_end = min(total, offset + _PASSAGE_CHUNK_BYTES)
        end = _align_utf8_chunk_end(payload, offset, raw_end)
        chunk_text = payload[offset:end].decode("utf-8", errors="replace").strip()
        if chunk_text:
            passages.append(
                IndexedPassage(
                    passage_id=f"bib_{ref_id}_p{chunk_idx}",
                    corpus_namespace=namespace,
                    text=chunk_text[:32_000],
                    provenance=ProvenanceSpan(
                        artifact_uri=receipt.artifact_uri,
                        artifact_sha256=receipt.sha256_hex,
                        start_byte=offset,
                        end_byte=end,
                    ),
                )
            )
            chunk_idx += 1
        offset = end
    if passages:
        _ = hybrid_index.upsert_passages(tuple(passages))
    return receipt, tuple(passages)


async def _resolve_single_citation_ladder(
    ctx: _BiblioRuntimeCtx,
    ref: ExternalCitationRef,
    artifact_lake: ArtifactLakePort,
    hybrid_index: HybridIndexPort,
) -> tuple[ExternalCitationRef, tuple[ArtifactWriteReceipt, ...], tuple[IndexedPassage, ...]]:
    candidates, doi, arxiv_id = await _fetch_candidates_for_ref(ctx, ref)
    scored = tuple(_score_candidate_against_ref(ref, w, doi, arxiv_id) for w in candidates)
    matched = _merge_admitted_candidates(scored)
    if matched is None:
        phantom = ref.model_copy(
            update={
                "status": UpstreamCitationStatus.PHANTOM_OR_MISQUOTED,
                "resolved_artifact_uri": None,
                "resolved_artifact_sha256": None,
            }
        )
        return phantom, (), ()

    primary_bytes = await _try_fetch_tier1_primary_bytes(ctx, matched)
    if primary_bytes is not None:
        rec, psgs = _archive_verified_blob(
            primary_bytes,
            ref.ref_id,
            ctx.config.corpus_namespace,
            artifact_lake,
            hybrid_index,
        )
        verified_pri = ref.model_copy(
            update={
                "doi": matched.doi or ref.doi,
                "arxiv_id": matched.arxiv_id or ref.arxiv_id,
                "status": UpstreamCitationStatus.VERIFIED_PRIMARY_TEXT,
                "resolved_artifact_uri": rec.artifact_uri,
                "resolved_artifact_sha256": rec.sha256_hex,
            }
        )
        return verified_pri, (rec,), psgs

    if matched.abstract_text.strip():
        abs_bytes = _format_abstract_archive_bytes(matched)
        rec, psgs = _archive_verified_blob(
            abs_bytes,
            ref.ref_id,
            ctx.config.corpus_namespace,
            artifact_lake,
            hybrid_index,
        )
        verified_abs = ref.model_copy(
            update={
                "doi": matched.doi or ref.doi,
                "arxiv_id": matched.arxiv_id or ref.arxiv_id,
                "status": UpstreamCitationStatus.VERIFIED_ABSTRACT_ONLY,
                "resolved_artifact_uri": rec.artifact_uri,
                "resolved_artifact_sha256": rec.sha256_hex,
            }
        )
        return verified_abs, (rec,), psgs

    meta_only = ref.model_copy(
        update={
            "doi": matched.doi or ref.doi,
            "arxiv_id": matched.arxiv_id or ref.arxiv_id,
            "status": UpstreamCitationStatus.VERIFIED_METADATA_ONLY,
            "resolved_artifact_uri": None,
            "resolved_artifact_sha256": None,
        }
    )
    return meta_only, (), ()


async def _lookup_work_plane_b(
    ctx: _BiblioRuntimeCtx,
    identifier: ShortText,
) -> BibliographicLookupResult:
    doi = _extract_doi(identifier)
    if doi:
        cr = await _query_crossref(ctx, doi, None, 5)
        oa = await _query_openalex(ctx, doi, None, 5)
        combined = (*cr, *oa)[:50]
        return BibliographicLookupResult(count=len(combined), works=combined)
    arxiv_id = _extract_arxiv_id(identifier)
    if arxiv_id:
        arx = (await _query_arxiv(ctx, arxiv_id, None, 5))[:50]
        return BibliographicLookupResult(count=len(arx), works=arx)
    pmid = _extract_pmid(identifier)
    if pmid:
        pm = (await _query_pubmed(ctx, pmid, None, 5))[:50]
        return BibliographicLookupResult(count=len(pm), works=pm)
    searched = (await _query_openalex(ctx, None, identifier, 5))[:50]
    return BibliographicLookupResult(count=len(searched), works=searched)


async def _search_works_plane_b(
    ctx: _BiblioRuntimeCtx,
    query: ShortText,
    limit: BoundedFeedItemLimit,
) -> BibliographicLookupResult:
    clamped = clamp_feed_item_limit(limit)
    per_reg = max(1, min(25, clamped))
    works: list[BibliographicWorkRecord] = []
    works.extend(await _query_openalex(ctx, None, query, per_reg))
    works.extend(await _query_crossref(ctx, None, query, per_reg))
    works.extend(await _query_arxiv(ctx, None, query, min(10, per_reg)))
    works.extend(await _query_pubmed(ctx, None, query, min(10, per_reg)))
    scored = [
        w.model_copy(update={"match_score_bps": compute_title_similarity_bps(query, w.title)})
        for w in works
    ]
    scored.sort(key=lambda w: w.match_score_bps, reverse=True)
    trimmed = tuple(scored[:clamped])
    return BibliographicLookupResult(count=len(trimmed), works=trimmed)


def _build_biblio_capability_specs(connector_id: str) -> tuple[ConnectorCapabilitySpec, ...]:
    specs = (
        ConnectorCapabilitySpec(
            connector_id=connector_id,
            name="bibliographic_lookup_work",
            description="Look up a DOI, arXiv ID, or PMID across curated primary registries.",
            posture=MutationPosture.READ_ONLY,
            posture_rank=0,
        ),
        ConnectorCapabilitySpec(
            connector_id=connector_id,
            name="bibliographic_search_works",
            description="Search Crossref, OpenAlex, arXiv, and PubMed metadata (READ_ONLY).",
            posture=MutationPosture.READ_ONLY,
            posture_rank=0,
        ),
    )
    for spec in specs:
        if not admits_vertical_readonly_rank(spec.posture_rank):
            msg = f"Bibliographic capability '{spec.name}' violated READ_ONLY rank == 0."
            raise ValueError(msg)
    return specs


class BibliographicRegistryConnector:
    """READ_ONLY ConnectorPort and UpstreamCitationVerifierPort over primary registries."""

    @jezz_callable
    def __init__(
        self,
        config: BibliographicConnectorConfig | None = None,
        *,
        http_client: GuardedAsyncHttpClient | None = None,
        sleep_ms_fn: GuardedSleepFn | None = None,
    ) -> None:
        self._ctx: _BiblioRuntimeCtx = _BiblioRuntimeCtx(
            config=config if config is not None else BibliographicConnectorConfig(),
            http_client=http_client,
            sleep_ms_fn=sleep_ms_fn if sleep_ms_fn is not None else _default_biblio_sleep_ms,
        )

    @property
    def connector_id(self) -> IdentifierStr:
        """Stable connector namespace identifier."""
        return self._ctx.config.connector_id

    @jezz_callable
    def capability_specs(self) -> tuple[ConnectorCapabilitySpec, ...]:
        """Return strictly READ_ONLY (rank == 0) Plane B lookup descriptors (INV-BIB-001)."""
        return _build_biblio_capability_specs(self._ctx.config.connector_id)

    @jezz_callable
    def bind_capabilities(self) -> tuple[BoundConnectorCapability, ...]:
        """Bind strictly READ_ONLY Plane B bibliographic lookup and search callables."""
        ctx = self._ctx
        specs = {s.name: s for s in self.capability_specs()}

        async def bibliographic_lookup_work(
            identifier: ShortText,
        ) -> BibliographicLookupResult:
            return await _lookup_work_plane_b(ctx, identifier)

        async def bibliographic_search_works(
            query: ShortText,
            limit: BoundedFeedItemLimit = 10,
        ) -> BibliographicLookupResult:
            return await _search_works_plane_b(ctx, query, limit)

        return (
            BoundConnectorCapability(
                spec=specs["bibliographic_lookup_work"],
                handler=bibliographic_lookup_work,
            ),
            BoundConnectorCapability(
                spec=specs["bibliographic_search_works"],
                handler=bibliographic_search_works,
            ),
        )

    @jezz_callable
    async def ingest_batch(
        self,
        *,
        limit: BoundedIngestBatchLimit = 50,
    ) -> tuple[ValidatedCoreEnvelope, ...]:
        """On-demand bibliographic lookup connector emits zero unsolicited Plane A batches."""
        _ = (self._ctx, limit)
        return ()

    @jezz_callable
    async def verify_citations(
        self,
        citations: Annotated[
            tuple[ExternalCitationRef, ...],
            WIRE_TUPLE_VALIDATOR,
            Field(max_length=64),
        ],
        artifact_lake: Annotated[ArtifactLakePort, InstanceGuard(ArtifactLakePort)],
        hybrid_index: Annotated[HybridIndexPort, InstanceGuard(HybridIndexPort)],
        *,
        max_hop_depth: BoundedCitationHopDepth = 1,
    ) -> CitationVerificationOutput:
        """Resolve citations within <= 1 hop via the 3-tier OA -> abstract -> metadata ladder."""
        if clamp_citation_hop_depth(max_hop_depth) == 0 or not citations:
            return citations, (), ()
        resolved_refs: list[ExternalCitationRef] = []
        receipts_by_uri: dict[str, ArtifactWriteReceipt] = {}
        all_passages: list[IndexedPassage] = []
        for ref in citations[:64]:
            updated_ref, new_recs, new_psgs = await _resolve_single_citation_ladder(
                self._ctx,
                ref,
                artifact_lake,
                hybrid_index,
            )
            resolved_refs.append(updated_ref)
            for rec in new_recs:
                receipts_by_uri[rec.artifact_uri] = rec
            all_passages.extend(new_psgs)
        return tuple(resolved_refs), tuple(receipts_by_uri.values()), tuple(all_passages)
