from __future__ import annotations

import os
from dotenv import load_dotenv

from langchain_core.messages import HumanMessage

from autostream_agent import build_graph


def main():
    load_dotenv()
    app = build_graph()

    state = {"messages": [], "lead": {}, "lead_mode": False, "lead_captured": False}

    print("AutoStream Agent (type 'exit' to quit)")
    while True:
        user = input("\nYou: ").strip()
        if user.lower() in {"exit", "quit"}:
            break

        state["messages"] = state.get("messages", []) + [HumanMessage(content=user)]
        state = app.invoke(state)

        last = state["messages"][-1]
        print(f"Agent: {last.content}")


if __name__ == "__main__":
    main()

