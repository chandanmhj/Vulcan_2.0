# Feature Schema (DRAFT — not yet finalized)

This is the blocking artifact for the whole project. Every feature below needs:
- name
- type (numeric / categorical)
- category (raw transaction / windowed velocity / entity-relative deviation / graph-relational / device-geo)
- sensitivity tag (safe / restricted) — determines what the masking layer strips before
  the user-facing LLM explanation is generated

## Categories to cover (see project discussion for reasoning)

1. Raw transaction fields
2. Windowed behavioral aggregates (velocity across time windows)
3. Entity-relative deviation (this transaction vs. this specific merchant/user's own baseline)
4. Graph/relational signals (shared device/IP/card across entities — ring detection)
5. Device/network consistency

## Table (TO BE FILLED)

| Feature name | Type | Category | Sensitivity | Notes |
|---|---|---|---|---|
| | | | | |

Target: 25–40 features total, with representation from every category above.
