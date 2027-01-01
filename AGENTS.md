# `meridian` — Statutory Workspace Instructions

## Role & Topological Dependencies
`futileandstupid/meridian` depends downward on `jezz@v0.9.4`, `bedrock@v0.2.0`, `alloy@v0.2.0`, `augur@v0.4.0`, and `conduit@v0.2.1` under **Permit-and-Contract Engineering (`PCE`)** and **Jezz Software Building Code (`JBC` Edition 1.3)**:
- Zero hardcoded filesystem paths (`JBC-SEC-006`), personal feed subscriptions, PocketCasts tokens, or Capacities space IDs (`JBC-SEC-002`). All paths derive from `ContainedPath` anchors; all credentials resolve via `CredentialVaultUriRef` (`pass://`, `keychain://`, `op://`, `env://`).
- Vertical connectors (`FeedVerticalConnector`, `PocketCastsVerticalConnector`, `BibliographicRegistryConnector`) enforce strictly `MutationPosture.READ_ONLY` (`rank == 0`, proved via `admits_vertical_readonly_rank`), implement `augur.domain.ConnectorPort` with `0` upstream edits to `augur` or `bedrock` (`INV-STG5-003`), reject XML `<!DOCTYPE` / `<!ENTITY` declarations prior to parsing, and stream HTTP bodies under a `512 KiB` cap with global-IP SSRF checks.
- Every `DomainResearchProfile` enforces least-privilege toolset binding (`INV-STG5-001`) and zero bibliographic egress on `personal_synthesis` (`INV-MRD-GRAPH-001`): undeclared connector IDs and undeclared capability names are unreachable in Monty `CodeMode`, corpus-graph compilation/correlation, and stdio MCP sessions.

## Compartment Topology (`src/meridian/`)
- `meridian/domain` — Frozen Pydantic v2 profile/rubric/domain-output/corpus-graph schemas and Z3-proved posture, limit, timeout, backoff, bibliographic chimera, and `FactNode` rubric admission kernels (`admits_fact_under_profile_rubric`).
- `meridian/connectors` — `FeedVerticalConnector` (RSS/Atom/JSONFeed), `PocketCastsVerticalConnector`, and `BibliographicRegistryConnector` (`READ_ONLY`).
- `meridian/profiles` — Least-privilege capability binder, domain rubric verifier, profile-scoped corpus-graph compiler/outline/correlator (`graph_runner.py`), and `software_advisory`, `personal_synthesis`, `media_feeds`, and `scientific_literature` profiles.
- `meridian/gateway` — `meridian` CLI (`list-profiles`, `run-profile`, `ingest-vertical`, `compile-document`, `inspect-outline`, `correlate-corpus`, `mcp`, `seal`), stdio MCP server, and transactional workspace sealer.
