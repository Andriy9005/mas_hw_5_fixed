"""Application settings and the research agent system prompt."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from prompts import SYSTEM_PROMPT

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", BASE_DIR / "output"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")

MAX_SEARCH_RESULTS = int(os.getenv("MAX_SEARCH_RESULTS", "10"))
MAX_PAGE_CHARS = int(os.getenv("MAX_PAGE_CHARS", "12000"))
MAX_REPORT_CHARS = int(os.getenv("MAX_REPORT_CHARS", "100000"))
MIN_USEFUL_PAGE_CHARS = int(os.getenv("MIN_USEFUL_PAGE_CHARS", "100"))

GRAPH_RECURSION_LIMIT = int(os.getenv("GRAPH_RECURSION_LIMIT", "24"))
WEB_REQUEST_TIMEOUT_SECONDS = int(os.getenv("WEB_REQUEST_TIMEOUT_SECONDS", "20"))
MODEL_REQUEST_TIMEOUT_SECONDS = int(os.getenv("MODEL_REQUEST_TIMEOUT_SECONDS", "120"))
MODEL_MAX_RETRIES = int(os.getenv("MODEL_MAX_RETRIES", "4"))

TOOL_LIMITS: dict[str, int] = {
    "search_knowledge_base": int(os.getenv("KNOWLEDGE_SEARCH_LIMIT", "3")),
    "search_web": int(os.getenv("SEARCH_WEB_LIMIT", "3")),
    "read_url": int(os.getenv("READ_URL_LIMIT", "4")),
    "write_report": int(os.getenv("WRITE_REPORT_LIMIT", "1")),
}
