from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


st.set_page_config(
    page_title="US Stock Valuation MVP",
    page_icon="USD",
    layout="wide",
)


ERP_DEFAULT = 0.045
TERMINAL_GROWTH_DEFAULT = 0.025
TREASURY_TICKER = "^TNX"

# yfinance is an unofficial free data source. Before charging customers, replace
# it with a licensed market and fundamentals provider with clear SLAs.
PEER_UNIVERSE = {
    "Technology": [
        "AAPL",
        "MSFT",
        "NVDA",
        "AVGO",
        "ORCL",
        "CRM",
        "ADBE",
        "AMD",
        "INTC",
        "CSCO",
        "QCOM",
        "IBM",
        "NOW",
        "INTU",
        "TXN",
        "MU",
        "PANW",
        "SNPS",
        "ANET",
        "ADSK",
        "SHOP",
        "UBER",
        "ABNB",
        "SNOW",
        "PLTR",
        "CRWD",
        "DDOG",
        "NET",
        "TEAM",
        "WDAY",
    ],
    "Healthcare": [
        "LLY",
        "UNH",
        "JNJ",
        "MRK",
        "ABBV",
        "TMO",
        "ABT",
        "DHR",
        "PFE",
        "AMGN",
        "ISRG",
        "SYK",
        "BSX",
        "GILD",
        "VRTX",
        "REGN",
        "MDT",
        "CI",
        "CVS",
        "HUM",
        "BDX",
        "ZTS",
        "ELV",
        "BMY",
        "MCK",
        "COR",
        "HCA",
        "IDXX",
        "EW",
        "DXCM",
    ],
    "Financial Services": [
        "JPM",
        "BAC",
        "WFC",
        "C",
        "GS",
        "MS",
        "BLK",
        "AXP",
        "SCHW",
        "USB",
        "PNC",
        "TFC",
        "COF",
        "BK",
        "STT",
        "AIG",
        "MET",
        "PRU",
        "ALL",
        "TRV",
        "CB",
        "MMC",
        "AON",
        "ICE",
        "CME",
        "SPGI",
        "MCO",
        "DFS",
        "AMP",
        "AFL",
    ],
    "Consumer Cyclical": [
        "AMZN",
        "TSLA",
        "HD",
        "MCD",
        "NKE",
        "LOW",
        "SBUX",
        "TJX",
        "BKNG",
        "MAR",
        "HLT",
        "GM",
        "F",
        "ORLY",
        "AZO",
        "ROST",
        "CMG",
        "YUM",
        "EBAY",
        "LEN",
        "DHI",
        "LULU",
        "DECK",
        "RCL",
        "CCL",
        "DRI",
        "GPC",
        "APTV",
        "KMX",
        "BBY",
    ],
    "Consumer Defensive": [
        "WMT",
        "COST",
        "PG",
        "KO",
        "PEP",
        "PM",
        "MO",
        "MDLZ",
        "CL",
        "TGT",
        "KMB",
        "GIS",
        "KHC",
        "KR",
        "MNST",
        "HSY",
        "SYY",
        "STZ",
        "KDP",
        "EL",
        "ADM",
        "CHD",
        "TSN",
        "CLX",
        "MKC",
        "BG",
        "HRL",
        "CAG",
        "TAP",
        "CPB",
    ],
    "Energy": [
        "XOM",
        "CVX",
        "COP",
        "EOG",
        "SLB",
        "MPC",
        "PSX",
        "VLO",
        "OXY",
        "HES",
        "KMI",
        "WMB",
        "OKE",
        "HAL",
        "BKR",
        "FANG",
        "DVN",
        "TRGP",
        "CTRA",
        "EQT",
        "MRO",
        "APA",
        "CHRD",
        "PXD",
        "XLE",
        "LNG",
        "MUR",
        "AR",
        "NOV",
        "RRC",
    ],
    "Industrials": [
        "GE",
        "CAT",
        "RTX",
        "UNP",
        "HON",
        "UPS",
        "BA",
        "DE",
        "LMT",
        "ADP",
        "ETN",
        "ITW",
        "NOC",
        "GD",
        "WM",
        "EMR",
        "CSX",
        "NSC",
        "FDX",
        "PCAR",
        "ROP",
        "PH",
        "CARR",
        "JCI",
        "OTIS",
        "MMM",
        "URI",
        "FAST",
        "CPRT",
        "GWW",
    ],
}


MULTIPLE_COLUMNS = {
    "trailingPE": "Trailing P/E",
    "forwardPE": "Forward P/E",
    "enterpriseToEbitda": "EV/EBITDA",
    "priceToSalesTrailing12Months": "P/S",
    "priceToBook": "P/B",
    "pegRatio": "PEG",
}


@dataclass
class TickerData:
    ticker: str
    info: dict[str, Any]
    price_history: pd.DataFrame
    cashflow: pd.DataFrame
    financials: pd.DataFrame
    balance_sheet: pd.DataFrame
    as_of: date


def fmt_money(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    value = float(value)
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1e12:
        return f"{sign}${value / 1e12:,.2f}T"
    if value >= 1e9:
        return f"{sign}${value / 1e9:,.2f}B"
    if value >= 1e6:
        return f"{sign}${value / 1e6:,.2f}M"
    return f"{sign}${value:,.2f}"


def fmt_pct(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value * 100:.2f}%"


def safe_float(value: Any) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def latest_statement_value(statement: pd.DataFrame, names: list[str]) -> float | None:
    if statement is None or statement.empty:
        return None
    for name in names:
        if name in statement.index:
            series = pd.to_numeric(statement.loc[name], errors="coerce").dropna()
            if not series.empty:
                return float(series.iloc[0])
    return None


def statement_series(statement: pd.DataFrame, names: list[str]) -> pd.Series:
    if statement is None or statement.empty:
        return pd.Series(dtype=float)
    for name in names:
        if name in statement.index:
            series = pd.to_numeric(statement.loc[name], errors="coerce").dropna()
            return series.sort_index()
    return pd.Series(dtype=float)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_ticker_data(ticker: str) -> TickerData:
    ticker = ticker.strip().upper()
    stock = yf.Ticker(ticker)
    try:
        info = stock.info or {}
        price_history = stock.history(period="1y", auto_adjust=False)
        cashflow = stock.cashflow
        financials = stock.financials
        balance_sheet = stock.balance_sheet
    except Exception as exc:  # yfinance can raise on throttling, timeouts, or bad symbols.
        raise RuntimeError(
            "Yahoo Finance data is temporarily unavailable. Please wait a moment and retry."
        ) from exc

    if price_history.empty and not info.get("regularMarketPrice") and not info.get("currentPrice"):
        raise ValueError(f"No active Yahoo Finance data was found for ticker '{ticker}'.")

    return TickerData(
        ticker=ticker,
        info=info,
        price_history=price_history,
        cashflow=cashflow if cashflow is not None else pd.DataFrame(),
        financials=financials if financials is not None else pd.DataFrame(),
        balance_sheet=balance_sheet if balance_sheet is not None else pd.DataFrame(),
        as_of=date.today(),
    )


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_risk_free_rate() -> tuple[float, str]:
    try:
        history = yf.Ticker(TREASURY_TICKER).history(period="5d")
    except Exception:
        return 0.04, "Fallback 4.00% because ^TNX was unavailable"
    if history.empty or "Close" not in history:
        return 0.04, "Fallback 4.00% because ^TNX returned no close price"
    close = safe_float(history["Close"].dropna().iloc[-1])
    if close is None:
        return 0.04, "Fallback 4.00% because ^TNX close price was missing"
    return close / 100, f"{TREASURY_TICKER} latest close from Yahoo Finance"


def is_financial_company(info: dict[str, Any]) -> bool:
    sector = str(info.get("sector") or "")
    industry = str(info.get("industry") or "")
    return (
        sector.lower() == "financial services"
        or "bank" in industry.lower()
        or "insurance" in industry.lower()
    )


def get_free_cash_flow_history(cashflow: pd.DataFrame) -> pd.Series:
    fcf = statement_series(cashflow, ["Free Cash Flow"])
    if not fcf.empty:
        return fcf.tail(5)

    operating_cf = statement_series(cashflow, ["Operating Cash Flow", "Total Cash From Operating Activities"])
    capex = statement_series(cashflow, ["Capital Expenditure", "Capital Expenditures"])
    if operating_cf.empty or capex.empty:
        return pd.Series(dtype=float)

    aligned = pd.concat([operating_cf, capex], axis=1, keys=["operating_cf", "capex"]).dropna()
    # Free cash flow = operating cash flow - capital expenditures. Yahoo often
    # stores capex as a negative cash outflow, so normalize the sign first.
    capex_spend = aligned["capex"].abs()
    return (aligned["operating_cf"] - capex_spend).tail(5)


def historical_revenue_cagr(financials: pd.DataFrame) -> float | None:
    revenue = statement_series(financials, ["Total Revenue"])
    if len(revenue) < 2:
        return None
    first = safe_float(revenue.iloc[0])
    last = safe_float(revenue.iloc[-1])
    years = len(revenue) - 1
    if first is None or last is None or first <= 0 or last <= 0 or years <= 0:
        return None
    return (last / first) ** (1 / years) - 1


def get_total_debt(balance_sheet: pd.DataFrame, info: dict[str, Any]) -> float:
    debt = latest_statement_value(balance_sheet, ["Total Debt"])
    if debt is not None and debt > 0:
        return debt
    short_debt = latest_statement_value(balance_sheet, ["Short Long Term Debt", "Current Debt"])
    long_debt = latest_statement_value(balance_sheet, ["Long Term Debt"])
    parts = [value for value in [short_debt, long_debt] if value is not None and value > 0]
    if parts:
        return float(sum(parts))
    return float(info.get("totalDebt") or 0)


def get_cash(balance_sheet: pd.DataFrame, info: dict[str, Any]) -> float:
    cash = latest_statement_value(
        balance_sheet,
        ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"],
    )
    if cash is not None and cash > 0:
        return cash
    return float(info.get("totalCash") or 0)


def calculate_wacc(data: TickerData, equity_risk_premium: float) -> dict[str, Any]:
    info = data.info
    risk_free_rate, rf_source = fetch_risk_free_rate()
    beta = safe_float(info.get("beta")) or 1.0
    market_cap = safe_float(info.get("marketCap")) or 0
    total_debt = get_total_debt(data.balance_sheet, info)
    interest_expense = latest_statement_value(data.financials, ["Interest Expense"])

    # Cost of equity = risk-free rate + beta * equity risk premium.
    cost_of_equity = risk_free_rate + beta * equity_risk_premium

    if total_debt > 0 and interest_expense not in (None, 0):
        cost_of_debt = min(abs(float(interest_expense)) / total_debt, 0.25)
        debt_source = "Interest expense / total debt from Yahoo Finance statements"
    else:
        cost_of_debt = risk_free_rate + 0.02
        debt_source = "Fallback risk-free rate + 2.00% spread"

    invested_capital = market_cap + total_debt
    if invested_capital <= 0:
        equity_weight = 1.0
        debt_weight = 0.0
    else:
        equity_weight = market_cap / invested_capital
        debt_weight = total_debt / invested_capital

    # WACC = equity weight * cost of equity + debt weight * cost of debt.
    wacc = equity_weight * cost_of_equity + debt_weight * cost_of_debt
    return {
        "risk_free_rate": risk_free_rate,
        "risk_free_source": rf_source,
        "beta": beta,
        "equity_risk_premium": equity_risk_premium,
        "cost_of_equity": cost_of_equity,
        "market_cap": market_cap,
        "total_debt": total_debt,
        "interest_expense": interest_expense,
        "cost_of_debt": cost_of_debt,
        "cost_of_debt_source": debt_source,
        "equity_weight": equity_weight,
        "debt_weight": debt_weight,
        "wacc": wacc,
    }


def calculate_dcf(
    latest_revenue: float,
    fcf_margin: float,
    revenue_growth: float,
    discount_rate: float,
    terminal_growth: float,
    net_debt: float,
    shares_outstanding: float,
) -> dict[str, Any]:
    if shares_outstanding <= 0:
        raise ValueError("Shares outstanding must be positive for per-share valuation.")
    if discount_rate <= terminal_growth:
        raise ValueError("Discount rate must be greater than terminal growth rate.")

    years = list(range(1, 11))
    revenue = []
    fcf = []
    pv_fcf = []
    current_revenue = latest_revenue
    for year in years:
        current_revenue *= 1 + revenue_growth
        projected_fcf = current_revenue * fcf_margin
        revenue.append(current_revenue)
        fcf.append(projected_fcf)
        pv_fcf.append(projected_fcf / ((1 + discount_rate) ** year))

    # Gordon Growth terminal value = year 10 FCF * (1 + g) / (discount rate - g).
    terminal_value = fcf[-1] * (1 + terminal_growth) / (discount_rate - terminal_growth)
    pv_terminal_value = terminal_value / ((1 + discount_rate) ** 10)
    enterprise_value = sum(pv_fcf) + pv_terminal_value
    equity_value = enterprise_value - net_debt
    intrinsic_value = equity_value / shares_outstanding

    return {
        "projection": pd.DataFrame(
            {
                "Year": years,
                "Projected Revenue": revenue,
                "Projected FCF": fcf,
                "PV of FCF": pv_fcf,
            }
        ),
        "terminal_value": terminal_value,
        "pv_terminal_value": pv_terminal_value,
        "enterprise_value": enterprise_value,
        "equity_value": equity_value,
        "intrinsic_value": intrinsic_value,
    }


def dcf_sensitivity(
    latest_revenue: float,
    fcf_margin: float,
    revenue_growth: float,
    discount_rate: float,
    terminal_growth: float,
    net_debt: float,
    shares_outstanding: float,
) -> pd.DataFrame:
    discount_rates = np.clip(np.linspace(discount_rate - 0.02, discount_rate + 0.02, 5), 0.01, 0.30)
    terminal_rates = np.clip(np.linspace(terminal_growth - 0.01, terminal_growth + 0.01, 5), 0.0, 0.03)
    table = pd.DataFrame(index=[fmt_pct(rate) for rate in discount_rates])
    for terminal_rate in terminal_rates:
        values = []
        for rate in discount_rates:
            if rate <= terminal_rate:
                values.append(np.nan)
                continue
            result = calculate_dcf(
                latest_revenue,
                fcf_margin,
                revenue_growth,
                rate,
                terminal_rate,
                net_debt,
                shares_outstanding,
            )
            values.append(result["intrinsic_value"])
        table[fmt_pct(terminal_rate)] = values
    table.index.name = "Discount rate"
    return table


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_multiples(tickers: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    for ticker in tickers:
        try:
            info = yf.Ticker(ticker).info or {}
        except Exception:
            info = {}
        row = {
            "Ticker": ticker,
            "Name": info.get("shortName") or info.get("longName") or ticker,
            "Sector": info.get("sector"),
            "Industry": info.get("industry"),
            "Market Cap": info.get("marketCap"),
        }
        for key, label in MULTIPLE_COLUMNS.items():
            row[label] = safe_float(info.get(key))
        rows.append(row)
    return pd.DataFrame(rows)


def select_peer_tickers(ticker: str, info: dict[str, Any]) -> list[str]:
    sector = str(info.get("sector") or "")
    candidates = PEER_UNIVERSE.get(sector)
    if candidates is None:
        candidates = PEER_UNIVERSE.get("Technology", [])
    ticker = ticker.upper()
    return [ticker, *[candidate for candidate in candidates if candidate != ticker]]


def rank_peer_rows(target: pd.Series, candidates: pd.DataFrame) -> pd.DataFrame:
    target_industry = str(target.get("Industry") or "").lower()
    target_terms = {term for term in target_industry.replace("-", " ").split() if len(term) > 3}

    def score(row: pd.Series) -> tuple[int, float]:
        industry = str(row.get("Industry") or "").lower()
        terms = {term for term in industry.replace("-", " ").split() if len(term) > 3}
        exact = 2 if industry and industry == target_industry else 0
        overlap = len(target_terms & terms)
        market_cap = safe_float(row.get("Market Cap")) or 0
        return exact + overlap, market_cap

    ranked = candidates.copy()
    ranked["_score"] = ranked.apply(lambda row: score(row)[0], axis=1)
    ranked["_market_cap"] = ranked["Market Cap"].apply(lambda value: safe_float(value) or 0)
    return ranked.sort_values(["_score", "_market_cap"], ascending=[False, False]).drop(
        columns=["_score", "_market_cap"]
    )


def multiples_implied_values(info: dict[str, Any], medians: pd.Series) -> list[dict[str, Any]]:
    price = safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
    shares = safe_float(info.get("sharesOutstanding"))
    rows = []

    eps = safe_float(info.get("trailingEps"))
    if eps is not None and eps > 0 and pd.notna(medians.get("Trailing P/E")):
        rows.append({"Method": "Trailing P/E", "Value / Share": eps * medians["Trailing P/E"]})

    revenue = safe_float(info.get("totalRevenue"))
    ps = medians.get("P/S")
    if revenue is not None and shares and shares > 0 and pd.notna(ps):
        rows.append({"Method": "P/S", "Value / Share": (revenue / shares) * ps})

    book_value = safe_float(info.get("bookValue"))
    pb = medians.get("P/B")
    if book_value is not None and book_value > 0 and pd.notna(pb):
        rows.append({"Method": "P/B", "Value / Share": book_value * pb})

    if price is not None:
        rows.append({"Method": "Current price reference", "Value / Share": price})
    return rows


def render_disclaimer() -> None:
    st.warning(
        "Educational tool only. Not financial or investment advice. Estimates depend heavily "
        "on user-adjustable assumptions and may be wrong. Data may be delayed or inaccurate."
    )


def render_company_header(data: TickerData) -> None:
    info = data.info
    price = safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
    cols = st.columns(5)
    cols[0].metric("Company", info.get("shortName") or info.get("longName") or data.ticker)
    cols[1].metric("Current Price", fmt_money(price))
    cols[2].metric("Market Cap", fmt_money(info.get("marketCap")))
    cols[3].metric("Sector", info.get("sector") or "N/A")
    cols[4].metric("Industry", info.get("industry") or "N/A")
    st.caption(f"Company data source: Yahoo Finance via yfinance. As of {data.as_of.isoformat()}.")


def render_wacc(wacc: dict[str, Any], as_of: date) -> None:
    with st.expander("How WACC was calculated", expanded=False):
        st.markdown(
            "Cost of equity = risk-free rate + beta x equity risk premium. "
            "WACC = equity weight x cost of equity + debt weight x cost of debt."
        )
        table = pd.DataFrame(
            [
                ["Risk-free rate", fmt_pct(wacc["risk_free_rate"]), wacc["risk_free_source"]],
                ["Beta", f"{wacc['beta']:.2f}", "Yahoo Finance company info"],
                ["Equity risk premium", fmt_pct(wacc["equity_risk_premium"]), "Editable default; simplified Damodaran-style ERP"],
                ["Cost of equity", fmt_pct(wacc["cost_of_equity"]), "CAPM formula"],
                ["Market cap", fmt_money(wacc["market_cap"]), "Yahoo Finance company info"],
                ["Total debt", fmt_money(wacc["total_debt"]), "Yahoo Finance balance sheet"],
                ["Interest expense", fmt_money(wacc["interest_expense"]), "Yahoo Finance income statement"],
                ["Cost of debt", fmt_pct(wacc["cost_of_debt"]), wacc["cost_of_debt_source"]],
                ["Equity weight", fmt_pct(wacc["equity_weight"]), "Market cap / (market cap + debt)"],
                ["Debt weight", fmt_pct(wacc["debt_weight"]), "Debt / (market cap + debt)"],
                ["WACC", fmt_pct(wacc["wacc"]), "Weighted cost of capital"],
            ],
            columns=["Input", "Value", "Source / Formula"],
        )
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.caption(f"WACC inputs as of {as_of.isoformat()} unless Yahoo Finance reports older statement dates.")


def render_dcf(data: TickerData, wacc: dict[str, Any]) -> dict[str, Any] | None:
    info = data.info
    fcf_history = get_free_cash_flow_history(data.cashflow)
    latest_fcf = safe_float(fcf_history.iloc[-1]) if not fcf_history.empty else None
    if latest_fcf is None:
        st.info("DCF skipped because free cash flow history is missing from Yahoo Finance.")
        return None
    if latest_fcf <= 0:
        st.info(
            "DCF skipped because trailing free cash flow is negative or zero. "
            "For this MVP, the fallback view uses revenue and peer multiples instead."
        )
        return None

    latest_revenue = latest_statement_value(data.financials, ["Total Revenue"]) or safe_float(info.get("totalRevenue"))
    shares = safe_float(info.get("sharesOutstanding"))
    if latest_revenue is None or latest_revenue <= 0 or shares is None or shares <= 0:
        st.info("DCF skipped because revenue or shares outstanding is missing or non-positive.")
        return None

    cash = get_cash(data.balance_sheet, info)
    debt = get_total_debt(data.balance_sheet, info)
    net_debt = debt - cash
    default_growth = historical_revenue_cagr(data.financials)
    if default_growth is None or not np.isfinite(default_growth):
        default_growth = 0.05
    default_margin = latest_fcf / latest_revenue

    st.subheader("DCF Assumptions")
    with st.expander("Historical free cash flow used by the DCF", expanded=False):
        fcf_df = fcf_history.rename("Free Cash Flow").to_frame()
        fcf_df.index = [str(idx.date()) if hasattr(idx, "date") else str(idx) for idx in fcf_df.index]
        st.dataframe(fcf_df.style.format({"Free Cash Flow": "${:,.0f}"}), use_container_width=True)
        st.caption("Free cash flow = operating cash flow - capital expenditures. Source: Yahoo Finance cash flow statement.")

    col1, col2, col3, col4 = st.columns(4)
    revenue_growth_pct = col1.slider(
        "Revenue growth rate",
        min_value=-10.0,
        max_value=25.0,
        value=float(np.clip(default_growth, -0.10, 0.25) * 100),
        step=0.5,
        format="%0.1f%%",
    )
    fcf_margin_pct = col2.slider(
        "FCF margin assumption",
        min_value=-10.0,
        max_value=40.0,
        value=float(np.clip(default_margin, -0.10, 0.40) * 100),
        step=0.5,
        format="%0.1f%%",
    )
    discount_rate_pct = col3.slider(
        "Discount rate",
        min_value=1.0,
        max_value=25.0,
        value=float(np.clip(wacc["wacc"], 0.01, 0.25) * 100),
        step=0.5,
        format="%0.1f%%",
    )
    terminal_growth_pct = col4.slider(
        "Terminal growth rate",
        min_value=0.0,
        max_value=3.0,
        value=TERMINAL_GROWTH_DEFAULT * 100,
        step=0.1,
        format="%0.1f%%",
    )
    revenue_growth = revenue_growth_pct / 100
    fcf_margin = fcf_margin_pct / 100
    discount_rate = discount_rate_pct / 100
    terminal_growth = terminal_growth_pct / 100

    try:
        dcf = calculate_dcf(
            latest_revenue,
            fcf_margin,
            revenue_growth,
            discount_rate,
            terminal_growth,
            net_debt,
            shares,
        )
    except ValueError as exc:
        st.error(str(exc))
        return None

    price = safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("DCF Value / Share", fmt_money(dcf["intrinsic_value"]))
    c2.metric("Current Price", fmt_money(price))
    if price and price > 0:
        c3.metric("DCF vs Current Price", fmt_pct((dcf["intrinsic_value"] / price) - 1))
    else:
        c3.metric("DCF vs Current Price", "N/A")
    c4.metric("Net Debt", fmt_money(net_debt))
    st.caption(f"DCF estimate as of {data.as_of.isoformat()}. Estimate only, not advice.")

    with st.expander("10-year DCF calculation", expanded=False):
        st.dataframe(
            dcf["projection"].style.format(
                {
                    "Projected Revenue": "${:,.0f}",
                    "Projected FCF": "${:,.0f}",
                    "PV of FCF": "${:,.0f}",
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
        bridge = pd.DataFrame(
            [
                ["PV of projected FCF", sum(dcf["projection"]["PV of FCF"])],
                ["PV of terminal value", dcf["pv_terminal_value"]],
                ["Enterprise value", dcf["enterprise_value"]],
                ["Less net debt", net_debt],
                ["Equity value", dcf["equity_value"]],
                ["Shares outstanding", shares],
                ["Intrinsic value / share", dcf["intrinsic_value"]],
            ],
            columns=["Line item", "Value"],
        )
        st.dataframe(bridge.style.format({"Value": "${:,.2f}"}), hide_index=True, use_container_width=True)

    st.subheader("DCF Sensitivity")
    sensitivity = dcf_sensitivity(
        latest_revenue,
        fcf_margin,
        revenue_growth,
        discount_rate,
        terminal_growth,
        net_debt,
        shares,
    )
    st.dataframe(sensitivity.style.format("${:,.2f}"), use_container_width=True)
    return {
        "value": dcf["intrinsic_value"],
        "discount_rate": discount_rate,
        "terminal_growth": terminal_growth,
    }


def render_multiples(data: TickerData) -> dict[str, Any]:
    candidate_tickers = select_peer_tickers(data.ticker, data.info)
    candidate_multiples = fetch_multiples(tuple(candidate_tickers))
    if candidate_multiples.empty:
        multiples = pd.DataFrame()
    else:
        target_rows = candidate_multiples[candidate_multiples["Ticker"] == data.ticker]
        target_row = target_rows.iloc[0] if not target_rows.empty else pd.Series(data.info)
        peer_candidates = candidate_multiples[candidate_multiples["Ticker"] != data.ticker]
        ranked_peers = rank_peer_rows(target_row, peer_candidates).head(5)
        multiples = pd.concat([target_rows, ranked_peers], ignore_index=True)
    metric_cols = list(MULTIPLE_COLUMNS.values())
    peer_only = multiples[multiples["Ticker"] != data.ticker]
    medians = peer_only[metric_cols].median(numeric_only=True)

    def premium_discount(row: pd.Series, label: str) -> str:
        value = row.get(label)
        median = medians.get(label)
        if pd.isna(value) or pd.isna(median) or median == 0:
            return ""
        spread = (value / median) - 1
        if spread > 0.20:
            return f"{label}: trades at a premium to peer median ({spread:.0%})"
        if spread < -0.20:
            return f"{label}: trades at a discount to peer median ({spread:.0%})"
        return ""

    flags = [
        premium_discount(multiples.iloc[0], label)
        for label in metric_cols
        if not multiples.empty
    ]
    flags = [flag for flag in flags if flag]

    display = pd.concat(
        [
            multiples,
            pd.DataFrame([{**{"Ticker": "Peer median", "Name": "Median of selected peers"}, **medians.to_dict()}]),
        ],
        ignore_index=True,
    )

    st.subheader("Multiples and Peer Comparison")
    st.dataframe(
        display.style.format(
            {
                "Market Cap": "${:,.0f}",
                "Trailing P/E": "{:,.2f}",
                "Forward P/E": "{:,.2f}",
                "EV/EBITDA": "{:,.2f}",
                "P/S": "{:,.2f}",
                "P/B": "{:,.2f}",
                "PEG": "{:,.2f}",
            },
            na_rep="N/A",
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.caption(f"Peer data source: Yahoo Finance via yfinance. As of {data.as_of.isoformat()}.")

    if flags:
        for flag in flags:
            st.info(flag)
    else:
        st.caption("No >20% premium/discount flags against selected peer medians.")

    implied_rows = multiples_implied_values(data.info, medians)
    implied = pd.DataFrame(implied_rows)
    if not implied.empty:
        st.subheader("Multiples-Implied Range")
        st.dataframe(implied.style.format({"Value / Share": "${:,.2f}"}), hide_index=True, use_container_width=True)
    return {"medians": medians, "implied": implied, "flags": flags}


def render_financial_company_view(data: TickerData, multiples_result: dict[str, Any]) -> None:
    st.info(
        "Standard FCF DCF is skipped for banks and insurers because financing activity "
        "is core to operations, so free cash flow is not comparable to industrial companies."
    )
    info = data.info
    book_value = safe_float(info.get("bookValue"))
    roe = safe_float(info.get("returnOnEquity"))
    pb = safe_float(info.get("priceToBook"))
    peer_pb = multiples_result["medians"].get("P/B")

    rows = [
        ["Book value / share", fmt_money(book_value), "Yahoo Finance company info"],
        ["Return on equity", fmt_pct(roe), "Yahoo Finance company info"],
        ["Current P/B", f"{pb:.2f}" if pb else "N/A", "Yahoo Finance company info"],
        ["Peer median P/B", f"{peer_pb:.2f}" if pd.notna(peer_pb) else "N/A", "Selected peer median"],
    ]
    if book_value and book_value > 0 and pd.notna(peer_pb):
        rows.append(["P/B-implied value / share", fmt_money(book_value * peer_pb), "Book value / share x peer median P/B"])
    st.dataframe(pd.DataFrame(rows, columns=["Input", "Value", "Source / Formula"]), hide_index=True, use_container_width=True)


def render_price_chart(data: TickerData, dcf_value: float | None) -> None:
    history = data.price_history
    if history.empty or "Close" not in history:
        st.info("Price chart unavailable because Yahoo Finance returned no one-year price history.")
        return
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history.index,
            y=history["Close"],
            mode="lines",
            name="Close price",
        )
    )
    if dcf_value is not None and np.isfinite(dcf_value):
        fig.add_hline(y=dcf_value, line_dash="dash", annotation_text="DCF fair value")
    fig.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=20, b=10),
        yaxis_title="Price",
        xaxis_title="",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"One-year daily price history from Yahoo Finance. As of {data.as_of.isoformat()}.")


def main() -> None:
    render_disclaimer()
    st.title("US Stock Valuation")
    st.caption("Transparent MVP: each valuation output is tied to a visible input, formula, and source.")

    with st.sidebar:
        st.header("Ticker")
        ticker = st.text_input("US ticker symbol", value="AAPL", max_chars=12).strip().upper()
        st.caption("MVP scope: US-listed equities only, using free Yahoo Finance data.")
        equity_risk_premium_pct = st.slider(
            "Equity risk premium",
            min_value=2.0,
            max_value=8.0,
            value=ERP_DEFAULT * 100,
            step=0.1,
            format="%0.1f%%",
        )
        equity_risk_premium = equity_risk_premium_pct / 100

    if not ticker:
        st.stop()

    try:
        with st.spinner("Fetching Yahoo Finance data..."):
            data = fetch_ticker_data(ticker)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()

    render_company_header(data)
    wacc = calculate_wacc(data, equity_risk_premium)

    tab_summary, tab_dcf, tab_multiples, tab_data = st.tabs(
        ["Summary", "DCF / Model", "Multiples", "Source Data"]
    )

    with tab_multiples:
        multiples_result = render_multiples(data)

    dcf_result: dict[str, Any] | None = None
    with tab_dcf:
        render_wacc(wacc, data.as_of)
        if is_financial_company(data.info):
            dcf_result = None
            render_financial_company_view(data, multiples_result)
        else:
            dcf_result = render_dcf(data, wacc)

    with tab_summary:
        st.subheader("Triangulation Summary")
        price = safe_float(data.info.get("currentPrice") or data.info.get("regularMarketPrice"))
        implied = multiples_result.get("implied", pd.DataFrame())
        low = high = None
        if not implied.empty:
            values = implied[implied["Method"] != "Current price reference"]["Value / Share"].dropna()
            if not values.empty:
                low = float(values.min())
                high = float(values.max())
        c1, c2, c3 = st.columns(3)
        c1.metric("Current Price", fmt_money(price))
        c2.metric("DCF Fair Value", fmt_money(dcf_result["value"]) if dcf_result else "Skipped")
        c3.metric(
            "Multiples-Implied Range",
            f"{fmt_money(low)} - {fmt_money(high)}" if low is not None and high is not None else "N/A",
        )
        st.caption("These are separate estimates for triangulation, not a single verdict or recommendation.")
        render_price_chart(data, dcf_result["value"] if dcf_result else None)

    with tab_data:
        st.subheader("Raw Source Data")
        st.caption(f"All tables below are pulled from Yahoo Finance via yfinance. As of {data.as_of.isoformat()}.")
        with st.expander("Company info", expanded=False):
            info_rows = pd.DataFrame(
                [{"Field": key, "Value": value} for key, value in sorted(data.info.items()) if isinstance(value, (str, int, float, bool, type(None)))]
            )
            st.dataframe(info_rows, hide_index=True, use_container_width=True)
        with st.expander("Cash flow statement", expanded=False):
            st.dataframe(data.cashflow, use_container_width=True)
        with st.expander("Income statement", expanded=False):
            st.dataframe(data.financials, use_container_width=True)
        with st.expander("Balance sheet", expanded=False):
            st.dataframe(data.balance_sheet, use_container_width=True)

    st.divider()
    st.caption(
        "Data via Yahoo Finance (unofficial). May be delayed, incomplete, or temporarily unavailable."
    )


if __name__ == "__main__":
    main()
