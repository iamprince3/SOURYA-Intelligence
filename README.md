# SOURYA Intelligence

![Documented engineering workflow](docs/showcase/workflow.svg)

[Engineering case study](docs/showcase/CASE_STUDY.md) · [Run locally](#run-locally)

**Market research workstation** · Python · Streamlit · pandas · SQLite

Inspect historical market data and exercise a simulated order ledger without connecting a broker.

## What is implemented

The source includes indicator calculations, a simulated ledger with risk limits, and separate adapters for market data; external feeds can be unavailable.


## Run locally

From the project root, after installing the declared tools:

```text
uv sync
uv run streamlit run src/sourya_intelligence/app.py
uv run pytest
```



These are intended entry points. Local verification for this preview: **5 passed**.

## Limitations

No investment advice, live brokerage execution, or proven returns. Review upstream market-data usage terms before redistribution; local databases and market records are excluded.

## Credits

Portfolio project: Prince Kumar. Confirm contributor and third-party credits before selecting a license.
