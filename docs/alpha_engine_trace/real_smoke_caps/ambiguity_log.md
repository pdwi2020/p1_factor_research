# P1 Ambiguity Log

- Public free-data coverage varies by ticker; yfinance earnings calendars and SEC filings can be incomplete or late relative to institutional feeds.
- Sector labels come from SEC SIC descriptions when available and fall back to `Unknown` otherwise.
- Sloan accruals are filing-dated using SEC companyfacts annual records, which reduces lookahead bias but still depends on companyfacts completeness.
- The pipeline reports Bonferroni-adjusted multiple-testing context for the two implemented factors only; it does not claim broader model-search control outside this repo.
- The root drive note about Python 3.11 remains technical debt. P1 currently runs on the shared `/Volumes/Crucial X9/alpha_engine/.venv` Python 3.14.3 environment.