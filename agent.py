"""Research agent construction, memory, execution, and diagnostics."""

from __future__ import annotations

import os
from typing import Any

from langchain.agents import create_agent
from langchain.messages import AIMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from openai import APIConnectionError, APITimeoutError, RateLimitError

from config import (
    GRAPH_RECURSION_LIMIT,
    MODEL,
    MODEL_MAX_RETRIES,
    MODEL_REQUEST_TIMEOUT_SECONDS,
    SYSTEM_PROMPT,
    TOOL_LIMITS,
)
from tools import AgentToolState, build_tools


def ensure_openai_api_key() -> None:
    """Load an API key from environment or Google Colab Secrets."""
    if os.getenv("OPENAI_API_KEY"):
        return

    try:
        from google.colab import userdata  # type: ignore
        from google.colab.userdata import (  # type: ignore
            NotebookAccessError,
            SecretNotFoundError,
        )

        try:
            api_key = userdata.get("OPENAI_API_KEY")
        except SecretNotFoundError as exc:
            raise RuntimeError(
                "OPENAI_API_KEY was not found. Add it to Colab Secrets or a .env file."
            ) from exc
        except NotebookAccessError as exc:
            raise RuntimeError(
                "OPENAI_API_KEY exists in Colab Secrets, but notebook access is disabled."
            ) from exc

        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
            return
    except ImportError:
        pass

    raise RuntimeError(
        "OPENAI_API_KEY is missing. Set it in the environment or create a .env file."
    )


class ResearchAgent:
    """Stateful ReAct-style LangChain agent with conversation memory."""

    def __init__(self, model: str = MODEL, verbose: bool = True) -> None:
        ensure_openai_api_key()

        self.model_name = model
        self.state = AgentToolState(verbose=verbose)
        self.model = ChatOpenAI(
            model=model,
            use_responses_api=True,
            timeout=MODEL_REQUEST_TIMEOUT_SECONDS,
            max_retries=MODEL_MAX_RETRIES,
        )
        self.tools = build_tools(self.state)
        self.memory = InMemorySaver()

        # LangChain v1's create_agent builds a ReAct-style LangGraph agent.
        # It replaces the older create_react_agent entry point.
        self.graph = create_agent(
            model=self.model,
            tools=self.tools,
            system_prompt=SYSTEM_PROMPT,
            checkpointer=self.memory,
        )

    @staticmethod
    def _message_to_text(message: AIMessage) -> str:
        if getattr(message, "text", None):
            return str(message.text)

        content = message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    text_parts.append(block)
                elif isinstance(block, dict) and block.get("text"):
                    text_parts.append(str(block["text"]))
            return "\n".join(text_parts).strip()
        return str(content)

    def run(self, user_input: str, thread_id: str = "default") -> str:
        """Run one user turn while preserving chat memory for thread_id."""
        if not isinstance(user_input, str):
            raise TypeError("user_input must be a string.")
        if not user_input.strip():
            raise ValueError("user_input cannot be empty.")

        # Tool limits and caches apply to one request, while message memory
        # remains available through the LangGraph checkpointer.
        self.state.reset()

        try:
            result = self.graph.invoke(
                {"messages": [{"role": "user", "content": user_input}]},
                config={
                    "configurable": {"thread_id": thread_id},
                    "recursion_limit": GRAPH_RECURSION_LIMIT,
                },
            )
        except GraphRecursionError:
            return (
                "Агент досяг ліміту кроків LangGraph. Використайте вже зібрану "
                "інформацію або збільште GRAPH_RECURSION_LIMIT."
            )
        except APITimeoutError:
            return (
                "OpenAI API не завершив відповідь у межах "
                f"{MODEL_REQUEST_TIMEOUT_SECONDS} секунд навіть після "
                f"{MODEL_MAX_RETRIES} повторних спроб."
            )
        except RateLimitError:
            return (
                "OpenAI API тимчасово обмежив частоту запитів. "
                "Повторіть запуск пізніше."
            )
        except APIConnectionError as exc:
            return f"Не вдалося стабільно з'єднатися з OpenAI API: {exc}"

        messages = result.get("messages", [])
        for message in reversed(messages):
            if isinstance(message, AIMessage):
                text = self._message_to_text(message)
                if text:
                    return text

        return "Агент завершив роботу, але не повернув текстової відповіді."

    def usage_summary(self) -> dict[str, Any]:
        return {
            "tools": {
                name: {
                    "used": self.state.tool_usage[name],
                    "limit": limit,
                }
                for name, limit in TOOL_LIMITS.items()
            },
            "unique_searches": len(self.state.search_cache),
            "unique_urls_read": len(self.state.url_cache),
            "reports_written": len(self.state.written_files),
        }

    def print_usage_summary(self) -> None:
        summary = self.usage_summary()
        print("\n=== Agent usage summary ===")
        for tool_name, values in summary["tools"].items():
            print(f"{tool_name}: {values['used']}/{values['limit']}")
        print(f"Unique searches: {summary['unique_searches']}")
        print(f"Unique URLs read: {summary['unique_urls_read']}")
        print(f"Reports written: {summary['reports_written']}")
