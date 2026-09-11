# P1 Ambiguity Log

- Public free-data coverage varies by ticker; yfinance earnings calendars and SEC filings can be incomplete or late relative to institutional feeds.
- Sector labels come from SEC SIC descriptions when available and fall back to `Unknown` otherwise.
- Sloan accruals are filing-dated using SEC companyfacts annual records, which reduces lookahead bias but still depends on companyfacts completeness.
- The pipeline reports Bonferroni-adjusted multiple-testing context for the two implemented factors only; it does not claim broader model-search control outside this repo.
- Python 3.11 or newer is required; local results still depend on public-data coverage and endpoint availability.
