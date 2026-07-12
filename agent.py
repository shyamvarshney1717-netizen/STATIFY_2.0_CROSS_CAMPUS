"""Week 2 entry point: Multi-Agent Financial Analyst & Risk Auditor.

Pipeline (LangGraph):
    Data Fetcher  ->  Technical Analyst (RAG)  ->  Risk Auditor
                                                    |
                                            aligned | contradicted
                                                    v          |
                                                 FINISH  <---- |
                                                               v
                                                     back to Data Fetcher
                                                     (bounded by max_reverts)

Persistent chat memory lives in ``chat_history.db`` (SQLite).
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import uuid
from datetime import datetime
from typing import Any, Dict

from dotenv import load_dotenv
from langgraph.graph import END, StateGraph

from schema2 import AgentState, AuditDecision, TechnicalReport
from tools2 import fetch_market_snapshot, query_knowledge_base

DB_PATH = os.getenv("STATIFY_DB", "chat_history.db")


# ---------------------------------------------------------------------------
# SQLite persistent memory
# ---------------------------------------------------------------------------
def init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    with conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_history (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                user_query TEXT NOT NULL,
                ticker TEXT,
                final_report TEXT,
                snapshot_json TEXT,
                technical_json TEXT,
                audit_json TEXT
            )
            """
        )
    conn.close()


def persist_interaction(session_id: str, state: "AgentState") -> None:
    conn = sqlite3.connect(DB_PATH)
    with conn:
        conn.execute(
            """
            INSERT INTO chat_history
            (id, session_id, created_at, user_query, ticker, final_report,
             snapshot_json, technical_json, audit_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                session_id,
                datetime.utcnow().isoformat(timespec="seconds"),
                state.query,
                state.ticker,
                state.final_report,
                json.dumps(state.snapshot.model_dump() if state.snapshot else None),
                json.dumps(state.technical.model_dump() if state.technical else None),
                json.dumps(state.audit.model_dump() if state.audit else None),
            ),
        )
    conn.close()


# ---------------------------------------------------------------------------
# Node 1 - Data Fetcher
# ---------------------------------------------------------------------------
def node_fetch(state: AgentState) -> Dict[str, Any]:
    news_query = state.catalyst_query or state.ticker
    snap = fetch_market_snapshot(state.ticker, news_query=news_query)
    state.snapshot = snap
    state.trace.append({"node": "data_fetcher", "news_query": news_query})
    return state.model_dump()


# ---------------------------------------------------------------------------
# Node 2 - Technical Analyst (RAG synthesis)
# ---------------------------------------------------------------------------
def _rsi_rag_query(rsi: float) -> str:
    if rsi >= 70:
        return "RSI above 70 overbought condition pullback"
    if rsi <= 30:
        return "RSI below 30 oversold condition bounce"
    return "RSI between 30 and 70 neutral momentum trend"


def node_analyst(state: AgentState) -> Dict[str, Any]:
    snap = state.snapshot
    if snap is None or snap.error:
        state.technical = TechnicalReport(
            ticker=state.ticker,
            verdict="HOLD",
            rationale=f"Could not fetch market data: {snap.error if snap else 'no data'}.",
            rag_context="",
        )
        return state.model_dump()

    rsi = snap.rsi_14 if snap.rsi_14 is not None else 50.0
    try:
        rag_context = query_knowledge_base(_rsi_rag_query(rsi), k=3)
    except Exception as exc:
        rag_context = f"[RAG unavailable: {exc}]"

    if rsi >= 70:
        verdict = "SELL / trim"
        reason = (
            f"14-day RSI = {rsi} indicates overbought momentum; the reference "
            "material suggests looking for pullbacks."
        )
    elif rsi <= 30:
        verdict = "BUY / accumulate"
        reason = (
            f"14-day RSI = {rsi} indicates oversold momentum; the reference "
            "material suggests looking for mean-reversion bounces."
        )
    else:
        verdict = "HOLD"
        reason = f"14-day RSI = {rsi} is in the neutral band. No aggressive stance."

    state.technical = TechnicalReport(
        ticker=state.ticker,
        verdict=verdict,
        rationale=reason,
        rag_context=rag_context[:1200],
    )
    state.trace.append({"node": "technical_analyst", "rsi": rsi, "verdict": verdict})
    return state.model_dump()


# ---------------------------------------------------------------------------
# Node 3 - Risk Auditor (agentic loop + conditional edge)
# ---------------------------------------------------------------------------
BULLISH_TOKENS = {
    "surge", "soars", "record", "beats", "upgrade", "wins", "contract",
    "acquires", "acquisition", "partnership", "approval", "breakthrough",
    "bullish", "rally",
}
BEARISH_TOKENS = {
    "plunge", "plunges", "crash", "misses", "downgrade", "probe", "fraud",
    "lawsuit", "recall", "layoff", "bearish", "warning", "resigns",
}


def _news_tone(headlines) -> str:
    text = " ".join(f"{h.title} {h.snippet or ''}" for h in headlines).lower()
    bull = sum(t in text for t in BULLISH_TOKENS)
    bear = sum(t in text for t in BEARISH_TOKENS)
    if bull > bear + 1:
        return "bullish"
    if bear > bull + 1:
        return "bearish"
    return "neutral"


def _catalyst_query(headlines) -> str:
    for h in headlines:
        title = (h.title or "").lower()
        if any(tok in title for tok in BULLISH_TOKENS | BEARISH_TOKENS):
            return h.title
    return headlines[0].title if headlines else ""


def node_auditor(state: AgentState) -> Dict[str, Any]:
    tech = state.technical
    snap = state.snapshot
    assert tech is not None and snap is not None

    tone = _news_tone(snap.headlines)
    verdict = tech.verdict.upper()
    contradicts = (
        (verdict.startswith("SELL") and tone == "bullish")
        or (verdict.startswith("BUY") and tone == "bearish")
    )

    if contradicts and state.revert_count < state.max_reverts:
        catalyst = _catalyst_query(snap.headlines)
        state.audit = AuditDecision(
            aligned=False,
            reason=(
                f"Technicals say {verdict} but news tone is {tone}. "
                f"Reverting to Data Fetcher for a deeper search on: {catalyst!r}"
            ),
            needs_more_data=True,
            catalyst_query=catalyst,
        )
        state.needs_more_data = True
        state.catalyst_query = catalyst
        state.revert_count += 1
        state.trace.append(
            {
                "node": "risk_auditor",
                "decision": "revert",
                "revert_count": state.revert_count,
                "tone": tone,
            }
        )
        return state.model_dump()

    caveat = ""
    if contradicts and state.revert_count >= state.max_reverts:
        caveat = (
            "\n\n[caveat] Chart vs. news contradiction persisted after "
            f"{state.revert_count} deeper searches. Treat this recommendation "
            "with extra caution."
        )

    news_block = "\n".join(
        f"  - {h.title} ({h.source or 'unknown'})" for h in snap.headlines[:5]
    ) or "  (no fresh headlines available)"

    final = (
        f"=== Statify Final Report - {snap.ticker} ===\n"
        f"Price     : {snap.price} {snap.currency or ''} "
        f"(prev close {snap.previous_close}, day change {snap.day_change_pct}%)\n"
        f"RSI(14)   : {snap.rsi_14}\n"
        f"Verdict   : {tech.verdict}\n"
        f"Rationale : {tech.rationale}\n"
        f"News tone : {tone}\n"
        f"Top headlines:\n{news_block}\n"
        f"RAG excerpts:\n{tech.rag_context or '  (none)'}"
        f"{caveat}"
    )

    state.audit = AuditDecision(
        aligned=True,
        reason=f"News tone ({tone}) aligns with technical verdict ({verdict}).",
        final_report=final,
        needs_more_data=False,
    )
    state.needs_more_data = False
    state.final_report = final
    state.trace.append({"node": "risk_auditor", "decision": "approve", "tone": tone})
    return state.model_dump()


# ---------------------------------------------------------------------------
# Conditional edge
# ---------------------------------------------------------------------------
def route_after_audit(state: AgentState) -> str:
    return "data_fetcher" if state.needs_more_data else END


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("data_fetcher", node_fetch)
    g.add_node("technical_analyst", node_analyst)
    g.add_node("risk_auditor", node_auditor)

    g.set_entry_point("data_fetcher")
    g.add_edge("data_fetcher", "technical_analyst")
    g.add_edge("technical_analyst", "risk_auditor")
    g.add_conditional_edges(
        "risk_auditor",
        route_after_audit,
        {"data_fetcher": "data_fetcher", END: END},
    )
    return g.compile()


def parse_ticker(query: str) -> str:
    tokens = [t.strip(",.?!") for t in query.split() if t.strip(",.?!")]
    for tok in reversed(tokens):
        if tok.upper() == tok and any(c.isalpha() for c in tok) and len(tok) <= 15:
            return tok
    return tokens[-1] if tokens else query.strip()


def main() -> None:
    load_dotenv()
    init_db()
    session_id = str(uuid.uuid4())
    graph = build_graph()

    print("=" * 60)
    print(" Statify 2.0 - Multi-Agent Analyst & Risk Auditor (Week 2)")
    print(" Team CROSS CAMPUS")
    print(f" Session: {session_id}")
    print(" Type 'exit' to leave.")
    print("=" * 60)

    while True:
        try:
            user = input("\nQuery > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return
        if not user:
            continue
        if user.lower() in {"exit", "quit"}:
            print("Bye!")
            return

        ticker = parse_ticker(user)
        initial = AgentState(query=user, ticker=ticker)
        try:
            raw = graph.invoke(initial, config={"recursion_limit": 15})
            final_state = AgentState.model_validate(raw)
        except Exception as exc:
            print(f"[graph error] {exc}")
            continue

        print("\n" + (final_state.final_report or "(no report produced)"))
        persist_interaction(session_id, final_state)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fatal] {exc}")
        sys.exit(1)