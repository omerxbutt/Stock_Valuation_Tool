# US Stock Valuation MVP

A transparent Streamlit valuation tool for US-listed stocks using free Yahoo Finance data through `yfinance`.

## Features

- Ticker lookup with basic company info.
- Sector-aware model selection:
  - Financial services, banks, and insurers skip standard FCF DCF and use P/B plus ROE context.
  - Companies with negative or missing free cash flow skip DCF and fall back to multiples.
- WACC calculation from risk-free rate, beta, equity risk premium, market cap, debt, and cost of debt.
- 10-year DCF with visible assumptions, calculation bridge, and sensitivity table.
- Peer multiples table using hardcoded sector peer lists.
- Summary view with DCF fair value, multiples-implied range, and one-year price chart.
- Required educational and data-source disclaimers.

## Run Locally

Use Python 3.11, 3.12, or 3.13. If `pip` starts building `pandas` from source
on Windows, stop it with `Ctrl+C`; that usually means the pinned package version
does not have a compatible wheel for your Python version.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy Free on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Go to [Streamlit Community Cloud](https://streamlit.io/cloud).
3. Create a new app and select the repository.
4. Set the main file path to `app.py`.
5. Deploy.

## Data Notes

This MVP uses Yahoo Finance through the unofficial `yfinance` package. Data may be delayed, incomplete, temporarily unavailable, or inconsistent across tickers. This is suitable for an educational MVP, but a production product should use a licensed financial data provider before charging customers.

This application is for education only and is not financial or investment advice.
