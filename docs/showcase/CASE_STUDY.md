# SOURYA Intelligence | Engineering case study

Read-only historical market research and a simulated ledger.

![Documented workflow](workflow.svg)

## Implementation

The read-only data adapter and indicator calculations support market research. Simulated orders are recorded separately; the project does not submit broker instructions.

1. **Retrieve** — Historical data adapter.
2. **Analyze** — Indicators and screening.
3. **Simulate** — Risk-checked order ledger.
4. **Review** — SQLite research history.

## Evidence

The repository records a prior historical lookup and five passing tests. No tests were rerun, no order was sent and no new feed was queried for this private documentation update.

## Boundaries and safe reproducibility

Historical quotes can be delayed and feed availability varies. The new diagram includes no price records, balances, transactions, or live data. It represents workflow, not investment advice or returns.

[Repository documentation and instructions](../../README.md)
