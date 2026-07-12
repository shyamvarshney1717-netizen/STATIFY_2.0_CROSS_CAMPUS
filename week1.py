"""Week 1 entry point: GenAI Financial Analyst Chatbot.
Boots a HuggingFace-powered LLM agent bound to the custom tools defined in
``tool.py`` and starts an interactive REPL. Uses schemas from ``schema.py``
for typed I/O validation.
Run:
    python Week1.py
"""
from __future__ import annotations
import os
import sys
from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from tool import ALL_TOOLS
SYSTEM_PROMPT = (
    "You are Statify, an expert financial analyst assistant.\n"
    "You have access to two tools:\n"
    "  1. get_stock_price(ticker)      -> real-time Yahoo Finance quote\n"
    "  2. search_company_news(query)   -> live DuckDuckGo news headlines\n\n"
    "Rules:\n"
    "- ALWAYS call get_stock_price when the user asks about a price, quote, "
    "  move, or performance.\n"
    "- ALWAYS call search_company_news when the user asks about news, "
    "  sentiment, catalysts or 'what's happening'.\n"
    "- For open-ended 'analyze X' style queries, call BOTH tools.\n"
    "- Cite the ticker, currency and the news source in your final answer.\n"
    "- Never fabricate prices or headlines. If a tool errors, say so."
)
def build_agent() -> AgentExecutor:
    load_dotenv()
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "Missing HF_TOKEN. Copy .env.example to .env and add your "
            "HuggingFace token."
        )
    model_id = os.getenv("HF_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
    llm = HuggingFaceEndpoint(
        repo_id=model_id,
        task="text-generation",
        max_new_tokens=768,
        temperature=0.2,
        huggingfacehub_api_token=token,
    )
    chat = ChatHuggingFace(llm=llm)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )
    agent = create_tool_calling_agent(chat, ALL_TOOLS, prompt)
    return AgentExecutor(
        agent=agent,
        tools=ALL_TOOLS,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=6,
    )
def main() -> None:
    print("=" * 60)
    print(" Statify 2.0 — GenAI Financial Analyst (Week 1)")
    print(" Team CROSS CAMPUS")
    print(" Type 'exit' or 'quit' to leave.")
    print("=" * 60)
    try:
        agent = build_agent()
    except Exception as exc:  # noqa: BLE001
        print(f"[startup error] {exc}")
        sys.exit(1)
    history: list = []
    while True:
        try:
            user = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return
        if not user:
            continue
        if user.lower() in {"exit", "quit"}:
            print("Bye!")
            return
        try:
            result = agent.invoke({"input": user, "chat_history": history})
            answer = result.get("output", "")
            print(f"\nStatify > {answer}")
            history.append(("human", user))
            history.append(("ai", answer))
        except Exception as exc:  # noqa: BLE001
            print(f"[agent error] {exc}")
if __name__ == "__main__":
    main()