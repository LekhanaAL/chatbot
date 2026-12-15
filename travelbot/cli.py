"""Ask the chatbot from the terminal: python -m travelbot.cli "free temples in Karnataka"."""

from __future__ import annotations

import sys

from .rag import TravelRAG


def main() -> None:
    rag = TravelRAG()
    queries = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else None
    if queries is None:
        print("India Travel Chatbot (type 'quit' to exit)")
    while True:
        query = queries.pop() if queries else input("\nYou: ").strip()
        if not query or query.lower() in {"quit", "exit"}:
            break
        ans = rag.ask(query)
        print(f"\nBot ({ans.mode}):\n{ans.text}")
        if queries is not None and not queries:
            break


if __name__ == "__main__":
    main()
