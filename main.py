"""Command-line entry point with an interactive REPL loop."""

from __future__ import annotations

import argparse
import uuid

from agent import ResearchAgent

EXIT_COMMANDS = {"exit", "quit", "/exit", "/quit", "вихід"}
HELP_COMMANDS = {"help", "/help", "допомога"}


def print_help() -> None:
    print(
        """
Commands:
  /help       show this help
  /stats      show tool usage for the latest request
  /new        start a new conversation thread
  /exit       close the application

Examples:
  Research the latest Python release and summarize the main changes.
  Підготуй короткий Markdown-звіт і збережи його як report.md.
""".strip()
    )


def run_repl(verbose: bool = True) -> None:
    agent = ResearchAgent(verbose=verbose)
    thread_id = uuid.uuid4().hex

    print("Research Agent is ready. Type /help for commands or /exit to quit.")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue

        lowered = user_input.casefold()
        if lowered in EXIT_COMMANDS:
            print("Goodbye.")
            break
        if lowered in HELP_COMMANDS:
            print_help()
            continue
        if lowered == "/stats":
            agent.print_usage_summary()
            continue
        if lowered == "/new":
            thread_id = uuid.uuid4().hex
            print("Started a new conversation thread.")
            continue

        answer = agent.run(user_input, thread_id=thread_id)
        print(f"\nAgent: {answer}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive LangChain research agent")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Hide detailed tool input/output logs.",
    )
    args = parser.parse_args()
    run_repl(verbose=not args.quiet)


if __name__ == "__main__":
    main()
