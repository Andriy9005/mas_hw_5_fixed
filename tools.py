"""LangChain tools and per-run safety/cache state."""

from __future__ import annotations

import ipaddress
import json
import re
import socket
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
import trafilatura
from ddgs import DDGS
from langchain.tools import tool

from config import (
    MAX_PAGE_CHARS,
    MAX_REPORT_CHARS,
    MAX_SEARCH_RESULTS,
    MIN_USEFUL_PAGE_CHARS,
    OUTPUT_DIR,
    TOOL_LIMITS,
    WEB_REQUEST_TIMEOUT_SECONDS,
)


def json_result(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def normalize_search_query(query: str) -> str:
    query = query.casefold().strip()
    query = re.sub(r"\s+", " ", query)
    query = re.sub(r"[^\w\sА-Яа-яІіЇїЄєҐґ]", " ", query)
    return re.sub(r"\s+", " ", query).strip()


def normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    hostname = parsed.hostname.lower() if parsed.hostname else ""
    port = parsed.port

    if (scheme == "https" and port == 443) or (scheme == "http" and port == 80):
        port = None

    netloc = hostname if port is None else f"{hostname}:{port}"
    path = parsed.path.rstrip("/") or "/"
    return parsed._replace(
        scheme=scheme,
        netloc=netloc,
        path=path,
        fragment="",
    ).geturl()


def normalize_markdown_filename(filename: str) -> str:
    filename = Path(filename.strip()).name
    filename = re.sub(r"[^A-Za-z0-9А-Яа-яІіЇїЄєҐґ._ -]+", "_", filename)
    filename = re.sub(r"\s+", "_", filename).strip("._ ") or "report"
    return filename if filename.lower().endswith(".md") else f"{filename}.md"


def validate_public_url(url: str) -> tuple[bool, str | None]:
    """Reject local/private network destinations to reduce SSRF risk."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            return False, "Only HTTP and HTTPS URLs are allowed."
        if not parsed.hostname:
            return False, "URL does not contain a hostname."

        hostname = parsed.hostname.lower().rstrip(".")
        if hostname in {"localhost", "localhost.localdomain"}:
            return False, "Localhost URLs are not allowed."

        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        address_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        resolved_ips = {entry[4][0] for entry in address_info}

        if not resolved_ips:
            return False, "Hostname could not be resolved."

        for ip_text in resolved_ips:
            ip = ipaddress.ip_address(ip_text)
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_reserved
                or ip.is_multicast
                or ip.is_unspecified
            ):
                return False, "Private or local addresses are not allowed."

        return True, None
    except Exception as exc:
        return False, f"URL validation failed: {type(exc).__name__}: {exc}"


def try_fix_mojibake(text: str) -> str:
    suspicious_markers = ("╨", "╤", "▓", "╬", "├", "└", "Ґ")
    if sum(text.count(marker) for marker in suspicious_markers) < 5:
        return text

    candidates = [text]
    for source_encoding, target_encoding in (
        ("latin1", "cp1251"),
        ("cp866", "cp1251"),
        ("latin1", "utf-8"),
    ):
        try:
            candidates.append(text.encode(source_encoding).decode(target_encoding))
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue

    def quality_score(candidate: str) -> int:
        ukrainian_letters = len(re.findall(r"[А-Яа-яІіЇїЄєҐґ]", candidate))
        broken_symbols = sum(candidate.count(marker) for marker in suspicious_markers)
        return ukrainian_letters - broken_symbols * 3

    return max(candidates, key=quality_score)


class AgentToolState:
    """Caches tool results and enforces limits for one user request."""

    def __init__(self, verbose: bool = True) -> None:
        self.verbose = verbose
        self.reset()

    def reset(self) -> None:
        self.tool_usage: Counter[str] = Counter()
        self.search_cache: dict[str, dict[str, Any]] = {}
        self.url_cache: dict[str, dict[str, Any]] = {}
        self.written_files: dict[str, dict[str, Any]] = {}
        self.call_signatures: Counter[tuple[str, str]] = Counter()
        self.tool_history: list[dict[str, Any]] = []

    def log(self, message: str) -> None:
        if self.verbose:
            print(message)

    def before_call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any] | None:
        signature = (
            tool_name,
            json.dumps(args, ensure_ascii=False, sort_keys=True),
        )
        self.call_signatures[signature] += 1

        if self.call_signatures[signature] > 2:
            return {
                "ok": False,
                "tool": tool_name,
                "loop_detected": True,
                "error": (
                    "Loop protection triggered: this exact tool call has been "
                    "requested repeatedly. Stop calling tools and finish."
                ),
            }

        limit = TOOL_LIMITS.get(tool_name)
        if limit is not None and self.tool_usage[tool_name] >= limit:
            return {
                "ok": False,
                "tool": tool_name,
                "limit_reached": True,
                "used": self.tool_usage[tool_name],
                "limit": limit,
                "error": (
                    f"Tool limit reached for {tool_name}: "
                    f"{self.tool_usage[tool_name]}/{limit}. "
                    "Use the collected information and finish."
                ),
            }

        self.tool_usage[tool_name] += 1
        return None

    def record(self, tool_name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
        self.tool_history.append(
            {"tool": tool_name, "arguments": args, "result": result}
        )
        self.log(f"\nTool called: {tool_name}")
        self.log("Arguments: " + json.dumps(args, ensure_ascii=False))
        self.log("Result: " + json.dumps(result, ensure_ascii=False, indent=2))


def build_tools(state: AgentToolState) -> list[Any]:
    """Build tools bound to one agent instance's runtime state."""

    @tool
    def search_knowledge_base(query: str, top_k: int = 5) -> str:
        """Search the local PDF knowledge base using hybrid retrieval and reranking."""
        args = {"query": query, "top_k": top_k}
        guard_error = state.before_call("search_knowledge_base", args)
        if guard_error:
            state.record("search_knowledge_base", args, guard_error)
            return json_result(guard_error)
        query = query.strip()
        if not query:
            result = {"ok": False, "error": "Knowledge-base query cannot be empty.", "results": []}
        else:
            try:
                from retriever import search_knowledge
                results = search_knowledge(query, top_k=max(1, min(int(top_k), 10)))
                result = {"ok": True, "query": query, "result_count": len(results), "results": results}
            except Exception as exc:
                result = {"ok": False, "query": query, "results": [], "error": f"{type(exc).__name__}: {exc}"}
        state.record("search_knowledge_base", args, result)
        return json_result(result)

    @tool
    def search_web(query: str, max_results: int = 5) -> str:
        """Search the public web and return titles, URLs, and snippets."""
        args = {"query": query, "max_results": max_results}
        guard_error = state.before_call("search_web", args)
        if guard_error:
            state.record("search_web", args, guard_error)
            return json_result(guard_error)

        query = query.strip()
        if not query:
            result = {"ok": False, "error": "Search query cannot be empty.", "results": []}
            state.record("search_web", args, result)
            return json_result(result)

        max_results = max(1, min(int(max_results), MAX_SEARCH_RESULTS))
        normalized_query = normalize_search_query(query)

        if normalized_query in state.search_cache:
            result = {
                **state.search_cache[normalized_query],
                "cached": True,
                "notice": "This search was already executed. Do not repeat it.",
            }
            state.record("search_web", args, result)
            return json_result(result)

        try:
            raw_results = DDGS(timeout=10).text(
                query=query,
                region="wt-wt",
                safesearch="moderate",
                max_results=max_results,
            )
            results = [
                {
                    "title": str(item.get("title", "")).strip(),
                    "href": str(item.get("href", "")).strip(),
                    "body": str(item.get("body", "")).strip(),
                }
                for item in raw_results
                if str(item.get("href", "")).strip()
            ]
            result = {
                "ok": True,
                "query": query,
                "result_count": len(results),
                "results": results,
                "notice": (
                    "Search results contain snippets. Use read_url only for "
                    "the most relevant pages."
                ),
            }
        except Exception as exc:
            result = {
                "ok": False,
                "query": query,
                "results": [],
                "error": f"{type(exc).__name__}: {exc}",
            }

        state.search_cache[normalized_query] = result
        state.record("search_web", args, result)
        return json_result(result)

    @tool
    def read_url(url: str) -> str:
        """Read the main text of one relevant public webpage."""
        args = {"url": url}
        guard_error = state.before_call("read_url", args)
        if guard_error:
            state.record("read_url", args, guard_error)
            return json_result(guard_error)

        url = url.strip()
        if not url:
            result = {"ok": False, "error": "URL cannot be empty."}
            state.record("read_url", args, result)
            return json_result(result)

        normalized = normalize_url(url)
        if normalized in state.url_cache:
            result = {
                **state.url_cache[normalized],
                "cached": True,
                "notice": "This URL was already read. Do not request it again.",
            }
            state.record("read_url", args, result)
            return json_result(result)

        is_valid, validation_error = validate_public_url(url)
        if not is_valid:
            result = {"ok": False, "url": url, "error": validation_error}
            state.url_cache[normalized] = result
            state.record("read_url", args, result)
            return json_result(result)

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/124 Safari/537.36"
            ),
            "Accept-Language": "uk,en;q=0.8",
        }

        try:
            response = requests.get(
                url,
                headers=headers,
                timeout=WEB_REQUEST_TIMEOUT_SECONDS,
                allow_redirects=True,
            )
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").lower()

            if content_type and (
                "text/html" not in content_type
                and "application/xhtml+xml" not in content_type
            ):
                result = {
                    "ok": False,
                    "url": url,
                    "error": f"Unsupported content type: {content_type}",
                }
            else:
                extracted = trafilatura.extract(
                    response.text,
                    url=response.url,
                    include_links=False,
                    include_images=False,
                    include_tables=True,
                    include_comments=False,
                    favor_precision=True,
                )

                if not extracted or not extracted.strip():
                    result = {
                        "ok": False,
                        "url": url,
                        "error": (
                            "No readable main text was found. The page may "
                            "require JavaScript or block scraping."
                        ),
                    }
                else:
                    full_text = try_fix_mojibake(extracted.strip())
                    if len(full_text) < MIN_USEFUL_PAGE_CHARS:
                        result = {
                            "ok": False,
                            "url": response.url,
                            "text": full_text,
                            "character_count": len(full_text),
                            "error": "The extracted page is too short to be useful.",
                        }
                    else:
                        returned_text = full_text[:MAX_PAGE_CHARS]
                        result = {
                            "ok": True,
                            "url": response.url,
                            "text": returned_text,
                            "character_count": len(returned_text),
                            "original_character_count": len(full_text),
                            "truncated": len(full_text) > MAX_PAGE_CHARS,
                        }
        except requests.Timeout:
            result = {
                "ok": False,
                "url": url,
                "error": (
                    f"Request timed out after {WEB_REQUEST_TIMEOUT_SECONDS} seconds."
                ),
            }
        except requests.RequestException as exc:
            result = {"ok": False, "url": url, "error": f"Request failed: {exc}"}
        except Exception as exc:
            result = {"ok": False, "url": url, "error": f"{type(exc).__name__}: {exc}"}

        state.url_cache[normalized] = result
        state.record("read_url", args, result)
        return json_result(result)

    @tool
    def write_report(filename: str, content: str) -> str:
        """Save a completed final Markdown report in the output directory."""
        args = {"filename": filename, "content": content}
        guard_error = state.before_call("write_report", args)
        if guard_error:
            state.record("write_report", args, guard_error)
            return json_result(guard_error)

        if not isinstance(filename, str) or not filename.strip():
            result = {"ok": False, "error": "Filename must be a non-empty string."}
        elif not isinstance(content, str) or not content.strip():
            result = {"ok": False, "error": "Content must be a non-empty string."}
        elif len(content) > MAX_REPORT_CHARS:
            result = {
                "ok": False,
                "error": f"Report exceeds the limit of {MAX_REPORT_CHARS} characters.",
            }
        else:
            safe_filename = normalize_markdown_filename(filename)
            if safe_filename in state.written_files:
                result = {
                    **state.written_files[safe_filename],
                    "cached": True,
                    "notice": "This report has already been written.",
                }
            else:
                output_path = OUTPUT_DIR / safe_filename
                try:
                    output_path.write_text(content, encoding="utf-8")
                    result = {
                        "ok": True,
                        "filename": safe_filename,
                        "path": str(output_path.resolve()),
                        "character_count": len(content),
                        "message": "Markdown report saved successfully.",
                    }
                    state.written_files[safe_filename] = result
                except Exception as exc:
                    result = {
                        "ok": False,
                        "filename": safe_filename,
                        "error": f"{type(exc).__name__}: {exc}",
                    }

        state.record("write_report", args, result)
        return json_result(result)

    return [search_knowledge_base, search_web, read_url, write_report]
