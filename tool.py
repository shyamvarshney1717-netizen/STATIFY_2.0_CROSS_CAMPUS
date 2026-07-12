"""Week 1 custom LangChain tools.
Defines two modular, LangChain-compatible tools:
    1. get_stock_price      -> yfinance real-time quote
    2. search_company_news  -> DuckDuckGo news search
Every tool uses Pydantic schemas from ``schema.py`` for typed input/output.
"""
from __future__ import annotations
from typing import Any, Dict, List
import yfinance as yf
from duckduckgo_search import DDGS
from langchain_core.tools import StructuredTool
from schema import (
    NewsArticle,
    NewsSearchInput,
    NewsSearchOutput,
    StockPriceInput,
    StockPriceOutput,
)
# ---------------------------------------------------------------------------
# Tool 1 — real-time stock price via yfinance
# ---------------------------------------------------------------------------
def _get_stock_price(ticker: str) -> Dict[str, Any]:
    """Fetch a real-time quote for ``ticker`` using yfinance."""
    try:
        StockPriceInput(ticker=ticker)  # validation
        yf_ticker = yf.Ticker(ticker)
        fast = getattr(yf_ticker, "fast_info", {}) or {}
        last_price = fast.get("last_price") or fast.get("lastPrice")
        prev_close = fast.get("previous_close") or fast.get("previousClose")
        if last_price is None:
            hist = yf_ticker.history(period="1d", interval="1m")
            if not hist.empty:
                last_price = float(hist["Close"].iloc[-1])
        info = {}
        try:
            info = yf_ticker.get_info()  # may throw on some tickers
        except Exception:
            info = {}
        change_pct = None
        if last_price is not None and prev_close:
            change_pct = ((last_price - prev_close) / prev_close) * 100.0
        payload = StockPriceOutput(
            ticker=ticker.upper(),
            price=float(last_price) if last_price is not None else None,
            currency=fast.get("currency") or info.get("currency"),
            previous_close=float(prev_close) if prev_close else None,
            day_change_pct=round(change_pct, 2) if change_pct is not None else None,
            market_state=fast.get("market_state") or info.get("marketState"),
            long_name=info.get("longName") or info.get("shortName"),
        )
        return payload.model_dump()
    except Exception as exc:  # noqa: BLE001
        return StockPriceOutput(ticker=ticker, error=str(exc)).model_dump()
get_stock_price_tool = StructuredTool.from_function(
    func=_get_stock_price,
    name="get_stock_price",
    description=(
        "Fetch the real-time stock price and daily change for a ticker symbol "
        "using Yahoo Finance. Input MUST be a valid Yahoo ticker such as "
        "'AAPL', 'TSLA', 'RELIANCE.NS' or 'INFY.NS'."
    ),
    args_schema=StockPriceInput,
)
# ---------------------------------------------------------------------------
# Tool 2 — live news via DuckDuckGo
# ---------------------------------------------------------------------------
def _search_company_news(query: str, max_results: int = 5) -> Dict[str, Any]:
    """Return the latest news articles about ``query`` from DuckDuckGo."""
    try:
        NewsSearchInput(query=query, max_results=max_results)
        articles: List[NewsArticle] = []
        with DDGS() as ddgs:
            for item in ddgs.news(query, max_results=max_results, safesearch="moderate"):
                articles.append(
                    NewsArticle(
                        title=item.get("title", ""),
                        url=item.get("url", ""),
                        source=item.get("source"),
                        snippet=item.get("body"),
                        date=item.get("date"),
                    )
                )
        return NewsSearchOutput(query=query, articles=articles).model_dump()
    except Exception as exc:  # noqa: BLE001
        return NewsSearchOutput(query=query, error=str(exc)).model_dump()
search_company_news_tool = StructuredTool.from_function(
    func=_search_company_news,
    name="search_company_news",
    description=(
        "Search the web (DuckDuckGo News) for the latest headlines, market "
        "updates and sentiment around a company or ticker. Input: a company "
        "name or ticker plus optional max_results (default 5)."
    ),
    args_schema=NewsSearchInput,
)
ALL_TOOLS = [get_stock_price_tool, search_company_news_tool]