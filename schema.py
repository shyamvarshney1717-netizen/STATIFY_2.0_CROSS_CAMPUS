"""Pydantic schemas for Week 1 tools and structured responses."""
from __future__ import annotations
from typing import List, Optional
from pydantic import BaseModel, Field
# ---------------------------------------------------------------------------
# Tool 1: real-time stock price
# ---------------------------------------------------------------------------
class StockPriceInput(BaseModel):
    """Input payload for the get_stock_price tool."""
    ticker: str = Field(
        ...,
        description=(
            "Ticker symbol as used by Yahoo Finance. "
            "Examples: 'AAPL', 'TSLA', 'RELIANCE.NS', 'INFY.NS'."
        ),
    )
class StockPriceOutput(BaseModel):
    """Structured response returned by the get_stock_price tool."""
    ticker: str
    price: Optional[float] = None
    currency: Optional[str] = None
    previous_close: Optional[float] = None
    day_change_pct: Optional[float] = None
    market_state: Optional[str] = None
    long_name: Optional[str] = None
    error: Optional[str] = None
# ---------------------------------------------------------------------------
# Tool 2: DuckDuckGo news search
# ---------------------------------------------------------------------------
class NewsSearchInput(BaseModel):
    """Input payload for the search_company_news tool."""
    query: str = Field(..., description="Company name or ticker to search news for.")
    max_results: int = Field(
        5, ge=1, le=15, description="Number of news headlines to return (1-15)."
    )
class NewsArticle(BaseModel):
    title: str
    url: str
    source: Optional[str] = None
    snippet: Optional[str] = None
    date: Optional[str] = None
class NewsSearchOutput(BaseModel):
    query: str
    articles: List[NewsArticle] = Field(default_factory=list)
    error: Optional[str] = None