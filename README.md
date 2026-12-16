# `meridian` — Domain Research Agent Profiles & Vertical Connectors

`futileandstupid/meridian` implements **Stage 5** parameterized domain-specific research agent profiles, least-privilege Monty/MCP capability binding, and on-demand read-only vertical connectors (`RSS/Atom/JSONFeed` and `PocketCasts`), governed by **Jezz Software Building Code (`JBC` Edition 1.3)** and **Permit-and-Contract Engineering (`PCE`)**, pinned downward to `jezz@v0.9.3`, `bedrock@v0.1.0`, `alloy@v0.1.0`, `augur@v0.1.0`, and `conduit@v0.1.0`.

## Architecture (`src/meridian/`)

- **`meridian/domain`** — Z3-proved profile-posture, vertical read-only admission, feed-item limit, HTTP timeout, and exponential-backoff kernels (`admits_profile_capability_rank`, `admits_vertical_readonly_rank`, `clamp_feed_item_limit`, `clamp_http_timeout_sec`, `clamp_backoff_delay_ms`), declarative `DomainResearchProfile` & domain rubric schemas, and domain-typed output contracts.
- **`meridian/connectors`** — Two zero-kernel-churn `augur.domain.ConnectorPort` vertical adapters (`INV-STG5-003`):
  1. `FeedVerticalConnector` (`RSS 2.0`, `Atom 1.0`, and `JSONFeed 1.1`) with XXE-blocking XML verification (`<!DOCTYPE` / `<!ENTITY` rejected), SSRF global-IP validation, streamed `512 KiB` byte ceilings, URL secret sanitization, and `bedrock` `OperationalStatePort` ETag/entry-GUID watermarks.
  2. `PocketCastsVerticalConnector` (`READ_ONLY`, `rank == 0`) normalizing subscribed feeds, starred/in-progress episodes, and listening history via `CredentialVaultUriRef` bearer auth and `alloy` Tier-1 `MalformedQuarantine` schema-drift isolation.
- **`meridian/profiles`** — Least-privilege capability binder pruning undeclared `augur`/`conduit`/vertical connectors and tools (`INV-STG5-001`), domain rubric evaluator (`INV-STG5-002`), and three built-in domain profiles:
  1. `software_advisory` — Software architecture, security advisory (CVE/GHSA), & dependency research.
  2. `personal_synthesis` — Cross-context Firefox + Discord + Proton mail -> Capacities typed draft synthesis.
  3. `media_feeds` — Podcast / long-form media & RSS/PocketCasts feed -> claim-verified Capacities show-note synthesis.
- **`meridian/gateway`** — Stream-injected `meridian` CLI (`list-profiles`, `run-profile [--publish-capacities --apply]`, `ingest-vertical`, `mcp`, `seal`), workspace-contained stdio MCP server with truthful `ToolAnnotations`, and transactional two-file `blueprint.json` + `dossier.json` sealer.
