"""Pydantic schemas for the Week 2 multi-agent pipeline."""
from __future__ import annotations
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
class Headline(BaseModel):
    title: str
    url: str
    source: Optional[str] = None
    snippet: Optional[str] = None
    date: Optional[str] = None
class MarketSnapshot(BaseModel):
    """Raw quantitative facts produced by Node 1 (Data Fetcher)."""
    ticker: str
    price: Optional[float] = None
    currency: Optional[str] = None
    previous_close: Optional[float] = None
    day_change_pct: Optional[float] = None
    rsi_14: Optional[float] = None
    headlines: List[Headline] = Field(default_factory=list)
    error: Optional[str] = None
class TechnicalReport(BaseModel):
    """Preliminary recommendation produced by Node 2 (Technical Analyst)."""
    ticker: str
    verdict: str  # e.g. BUY / SELL / HOLD
    rationale: str
    rag_context: str  # excerpts pulled from Chroma DB
class AuditDecision(BaseModel):
    """Output of Node 3 (Risk Auditor)."""
    aligned: bool
    reason: str
    final_report: Optional[str] = None
    needs_more_data: bool = False
    catalyst_query: Optional[str] = None  # what to re-search on the loop-back
class AgentState(BaseModel):
    """State object passed between graph nodes.
    The Risk Auditor mutates ``needs_more_data`` and increments
    ``revert_count`` to guarantee the conditional edge terminates.
    """
    query: str
    ticker: str
    snapshot: Optional[MarketSnapshot] = None
    technical: Optional[TechnicalReport] = None
    audit: Optional[AuditDecision] = None
    needs_more_data: bool = False
    catalyst_query: Optional[str] = None
    revert_count: int = 0
    max_reverts: int = 2  # hard safety gate against infinite loops
    final_report: Optional[str] = None
    trace: List[Dict[str, Any]] = Field(default_factory=list)
    class Config:
        arbitrary_types_allowed = True