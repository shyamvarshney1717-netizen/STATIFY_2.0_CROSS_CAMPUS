"""Week 2 tools: data fetcher (price + RSI + news) and Chroma DB RAG query.
All functions are import-safe and stateless, apart from a cached
``get_vectorstore()`` used by the RAG tool.
"""
from __future__ import annotations
import os
from functools import lru_cache
from typing import List, Optional
import numpy as np
import pandas as pd
import yfinance as yf
from duckduckgo_search import DDGS
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from schema2 import Headline, MarketSnapshot
DATA_DIR = os.getenv("STATIFY_DATA_DIR", "data")
CHROMA_DIR = os.getenv("STATIFY_CHROMA_DIR", "chroma_db")
EMBED_MODEL = os.getenv("STATIFY_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
# ---------------------------------------------------------------------------
# Technical indicator
# ---------------------------------------------------------------------------
def compute_rsi(closes: pd.Series, period: int = 14) -> Optional[float]:
    if closes is None or len(closes) < period + 1:
        return None
    delta = closes.diff().dropna()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(period).mean().iloc[-1]
    avg_loss = loss.rolling(period).mean().iloc[-1]
    if avg_loss == 0 or np.isnan(avg_loss):
        return 100.0
    rs = avg_gain / avg_loss
    return float(round(100 - (100 / (1 + rs)), 2))
# ---------------------------------------------------------------------------
# Node 1 helper — Data Fetcher
# ---------------------------------------------------------------------------
def fetch_market_snapshot(
    ticker: str,
    news_query: Optional[str] = None,
    max_news: int = 6,
) -> MarketSnapshot:
    """Fetch price, 14-day RSI and latest headlines for ``ticker``."""
    try:
        yf_ticker = yf.Ticker(ticker)
        hist = yf_ticker.history(period="3mo", interval="1d")
        price = float(hist["Close"].iloc[-1]) if not hist.empty else None
        prev = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else None
        change = None
        if price is not None and prev:
            change = round((price - prev) / prev * 100.0, 2)
        rsi_14 = compute_rsi(hist["Close"], 14) if not hist.empty else None
        fast = getattr(yf_ticker, "fast_info", {}) or {}
        currency = fast.get("currency")
        headlines: List[Headline] = []
        q = news_query or ticker
        try:
            with DDGS() as ddgs:
                for item in ddgs.news(q, max_results=max_news, safesearch="moderate"):
                    headlines.append(
                        Headline(
                            title=item.get("title", ""),
                            url=item.get("url", ""),
                            source=item.get("source"),
                            snippet=item.get("body"),
                            date=item.get("date"),
                        )
                    )
        except Exception as exc:  # noqa: BLE001
            # Non-fatal — still return price data.
            headlines = []
            print(f"[warn] DuckDuckGo news failed: {exc}")
        return MarketSnapshot(
            ticker=ticker.upper(),
            price=price,
            currency=currency,
            previous_close=prev,
            day_change_pct=change,
            rsi_14=rsi_14,
            headlines=headlines,
        )
    except Exception as exc:  # noqa: BLE001
        return MarketSnapshot(ticker=ticker, error=str(exc))
# ---------------------------------------------------------------------------
# Chroma DB RAG
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)
@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    """Return a persisted Chroma vector store, building it on first run."""
    embed = _embeddings()
    if os.path.isdir(CHROMA_DIR) and os.listdir(CHROMA_DIR):
        return Chroma(persist_directory=CHROMA_DIR, embedding_function=embed)
    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(
            f"Expected reference PDFs under '{DATA_DIR}/'. See README (Week 2 setup)."
        )
    print(f"[rag] Building Chroma DB from PDFs in {DATA_DIR}/ ...")
    loader = PyPDFDirectoryLoader(DATA_DIR)
    docs = loader.load()
    if not docs:
        raise RuntimeError(f"No PDF documents found in {DATA_DIR}/.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    store = Chroma.from_documents(
        chunks, embedding=embed, persist_directory=CHROMA_DIR
    )
    print(f"[rag] Indexed {len(chunks)} chunks into {CHROMA_DIR}/")
    return store
def query_knowledge_base(query: str, k: int = 4) -> str:
    """Return concatenated top-k passages relevant to ``query``."""
    store = get_vectorstore()
    docs = store.similarity_search(query, k=k)
    if not docs:
        return ""
    return "\n---\n".join(d.page_content.strip() for d in docs)