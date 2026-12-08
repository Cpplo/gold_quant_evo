"""Quota-limited OpenAI-compatible providers with first-write telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import time
from typing import Any
from uuid import uuid4

from dotenv import dotenv_values, load_dotenv
from openai import APIError, OpenAI, RateLimitError


ROOT = Path(__file__).resolve().parent
USAGE_DB = ROOT / "archive" / "llm_usage.sqlite3"
load_dotenv(ROOT / ".env")
MAX_TOKENS_CAP = 4096
RETRIES_PER_PROVIDER = 2
PLACEHOLDER_TOKENS = ("your_", "placeholder", "changeme", "replace_me", "replace_with_", "xxx")
_USAGE_COLUMNS = {
    "id", "run_id", "timestamp_utc", "provider", "model", "prompt_tokens",
    "completion_tokens", "cached_tokens", "latency_ms", "parse_status", "error_detail",
}


@dataclass(frozen=True)
class LLMResponse:
    run_id: str
    usage_id: int
    content: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    latency_ms: int


def _create_usage_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """CREATE TABLE IF NOT EXISTS llm_usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            timestamp_utc TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            prompt_tokens INTEGER DEFAULT 0,
            completion_tokens INTEGER DEFAULT 0,
            cached_tokens INTEGER DEFAULT 0,
            latency_ms INTEGER DEFAULT 0,
            parse_status TEXT NOT NULL,
            error_detail TEXT
        )"""
    )


def _ensure_usage_schema(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(llm_usage)")}
    if not columns:
        _create_usage_table(connection)
        return
    if _USAGE_COLUMNS.issubset(columns):
        # Normalize provisional/legacy statuses to the documented enum.
        connection.execute(
            """UPDATE llm_usage
               SET parse_status = 'schema_error',
                   error_detail = COALESCE(error_detail, 'awaiting_parse_validation')
               WHERE parse_status = 'pending'"""
        )
        connection.execute(
            """UPDATE llm_usage SET parse_status = 'api_error'
               WHERE parse_status NOT IN ('ok', 'json_error', 'schema_error', 'api_error')"""
        )
        return

    # Migrate the earlier request_id/parsed_cleanly layout without losing usage history.
    connection.row_factory = sqlite3.Row
    legacy_rows = connection.execute("SELECT * FROM llm_usage").fetchall()
    connection.execute("ALTER TABLE llm_usage RENAME TO llm_usage_legacy")
    _create_usage_table(connection)
    for row in legacy_rows:
        old = dict(row)
        parsed = old.get("parsed_cleanly")
        outcome = str(old.get("outcome", ""))
        if parsed == 1:
            parse_status = "ok"
        elif parsed == 0:
            parse_status = "json_error"
        elif outcome.startswith(("api_error", "rate_limited", "client_error")):
            parse_status = "api_error"
        else:
            parse_status = "schema_error"
        connection.execute(
            """INSERT INTO llm_usage
               (run_id, timestamp_utc, provider, model, prompt_tokens,
                completion_tokens, cached_tokens, latency_ms, parse_status, error_detail)
               VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, ?)""",
            (
                str(old.get("request_id", old.get("run_id", "legacy"))),
                str(old.get("timestamp_utc", datetime.now(timezone.utc).isoformat())),
                str(old.get("provider", "unknown")),
                str(old.get("model", "unknown")),
                int(old.get("prompt_tokens", 0) or 0),
                int(old.get("completion_tokens", 0) or 0),
                parse_status,
                outcome or None,
            ),
        )
    connection.execute("DROP TABLE llm_usage_legacy")
    connection.row_factory = None


def log_llm_usage(
    db_path: Path,
    *,
    run_id: str,
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
    latency_ms: int,
    parse_status: str,
    error_detail: str | None = None,
) -> int:
    """Persist one provider attempt using the shared llm_usage storage schema."""
    if parse_status not in {"ok", "json_error", "schema_error", "api_error"}:
        raise ValueError("Unsupported LLM parse status.")
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path, timeout=10) as connection:
        _ensure_usage_schema(connection)
        cursor = connection.execute(
            """INSERT INTO llm_usage
               (run_id, timestamp_utc, provider, model, prompt_tokens,
                completion_tokens, cached_tokens, latency_ms, parse_status, error_detail)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run_id,
                datetime.now(timezone.utc).isoformat(),
                provider,
                model,
                int(prompt_tokens or 0),
                int(completion_tokens or 0),
                int(cached_tokens or 0),
                int(latency_ms or 0),
                parse_status,
                error_detail,
            ),
        )
        return int(cursor.lastrowid)


def _log_usage(
    *,
    run_id: str,
    provider: str,
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cached_tokens: int = 0,
    latency_ms: int = 0,
    parse_status: str,
    error_detail: str | None = None,
) -> int:
    return log_llm_usage(
        USAGE_DB,
        run_id=run_id,
        provider=provider,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        latency_ms=latency_ms,
        parse_status=parse_status,
        error_detail=error_detail,
    )


def mark_parse_status(usage_id: int, parse_status: str, error_detail: str | None = None) -> None:
    if parse_status not in {"ok", "json_error", "schema_error", "api_error"}:
        raise ValueError("Unsupported LLM parse status.")
    with sqlite3.connect(USAGE_DB, timeout=10) as connection:
        _ensure_usage_schema(connection)
        connection.execute(
            "UPDATE llm_usage SET parse_status = ?, error_detail = ? WHERE id = ?",
            (parse_status, error_detail, usage_id),
        )


def _providers() -> list[dict[str, Any]]:
    providers = [
        {
            "name": "Groq",
            "base_url": os.getenv("PRIMARY_BASE_URL", "https://api.groq.com/openai/v1"),
            "api_key": os.getenv("PRIMARY_API_KEY", "").strip(),
            "model": os.getenv("PRIMARY_MODEL", "openai/gpt-oss-120b"),
        },
        {
            "name": "Google AI Studio",
            "base_url": os.getenv(
                "FALLBACK_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta/openai/",
            ),
            "api_key": os.getenv("FALLBACK_API_KEY", "").strip(),
            "model": os.getenv("FALLBACK_MODEL", "gemini-3.8-flash"),
        },
    ]
    return [provider for provider in providers if provider["api_key"]]


def assert_rotated_env_keys(required_vars: tuple[str, ...]) -> None:
    """Fail before any provider request if .env keys are absent or placeholders."""
    env_path = ROOT / ".env"
    if not env_path.is_file():
        raise RuntimeError("Missing .env; provider keys are required before an API call.")
    values = dotenv_values(env_path)
    invalid = []
    for variable in required_vars:
        value = str(values.get(variable) or "").strip()
        if not value or any(marker in value.lower() for marker in PLACEHOLDER_TOKENS):
            invalid.append(variable)
    if invalid:
        raise RuntimeError(f"Invalid or missing provider key(s) in .env: {', '.join(invalid)}.")
    load_dotenv(env_path, override=True)
    invalid_environment = [
        variable for variable in required_vars
        if not (os.getenv(variable) or "").strip()
        or any(token in os.getenv(variable, "").lower() for token in PLACEHOLDER_TOKENS)
    ]
    if invalid_environment:
        raise RuntimeError(
            f"Invalid or missing provider key(s) in environment: {', '.join(invalid_environment)}."
        )


def validate_credentials() -> None:
    """Compatibility wrapper for the required two-provider startup check."""
    assert_rotated_env_keys(("PRIMARY_API_KEY", "FALLBACK_API_KEY"))


def ask_llm(
    system_prompt: str,
    user_input: str,
    max_tokens: int = 400,
    *,
    run_id: str | None = None,
) -> LLMResponse:
    """Call providers in order, retry 429s, and log token telemetry before caller parsing."""
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValueError("system_prompt must be a non-empty string.")
    if not isinstance(user_input, str) or not user_input.strip():
        raise ValueError("user_input must be a non-empty string.")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer.")
    validate_credentials()
    run_id = run_id or str(uuid4())
    token_budget = min(max_tokens, MAX_TOKENS_CAP)
    providers = _providers()
    failures: list[str] = []

    for provider in providers:
        try:
            client = OpenAI(
                base_url=provider["base_url"],
                api_key=provider["api_key"],
                timeout=60.0,
            )
        except Exception as exc:
            error_type = type(exc).__name__
            failures.append(f"{provider['name']}: {error_type}")
            _log_usage(
                run_id=run_id, provider=provider["name"], model=provider["model"],
                parse_status="api_error", error_detail=error_type,
            )
            continue

        try:
            for attempt in range(RETRIES_PER_PROVIDER):
                started = time.perf_counter()
                try:
                    request_params = {
                        "model": provider["model"],
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_input},
                        ],
                        "max_tokens": token_budget,
                        "temperature": 0.65,
                    }
                    if provider["name"] == "Groq":
                        request_params["response_format"] = {"type": "json_object"}
                        request_params["extra_body"] = {
                            "reasoning_format": "hidden",
                            "reasoning_effort": "low",
                        }
                    elif provider["name"] == "Google AI Studio":
                        request_params["reasoning_effort"] = "low"
                    response = client.chat.completions.create(**request_params)
                    latency_ms = int((time.perf_counter() - started) * 1000)
                    usage = response.usage
                    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                    prompt_details = getattr(usage, "prompt_tokens_details", None)
                    cached_tokens = int(getattr(prompt_details, "cached_tokens", 0) or 0)
                    content = response.choices[0].message.content
                    usage_id = _log_usage(
                        run_id=run_id,
                        provider=provider["name"],
                        model=provider["model"],
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        cached_tokens=cached_tokens,
                        latency_ms=latency_ms,
                        # The row is durable before caller-side JSON/schema parsing. A
                        # provisional schema_error remains within the declared schema
                        # if the process stops before it can finalize the status.
                        parse_status="schema_error",
                        error_detail="awaiting_parse_validation",
                    )
                    if not isinstance(content, str) or not content.strip():
                        mark_parse_status(usage_id, "json_error", "empty_response")
                        failures.append(f"{provider['name']}: empty response")
                        break
                    return LLMResponse(
                        run_id=run_id,
                        usage_id=usage_id,
                        content=content,
                        provider=provider["name"],
                        model=provider["model"],
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        cached_tokens=cached_tokens,
                        latency_ms=latency_ms,
                    )
                except RateLimitError:
                    error_type = "RateLimitError"
                    latency_ms = int((time.perf_counter() - started) * 1000)
                    failures.append(f"{provider['name']}: {error_type}")
                    _log_usage(
                        run_id=run_id, provider=provider["name"], model=provider["model"],
                        latency_ms=latency_ms, parse_status="api_error", error_detail=error_type,
                    )
                    time.sleep(2 ** (attempt + 1))
                except APIError as exc:
                    error_type = type(exc).__name__
                    latency_ms = int((time.perf_counter() - started) * 1000)
                    failures.append(f"{provider['name']}: {error_type}")
                    _log_usage(
                        run_id=run_id, provider=provider["name"], model=provider["model"],
                        latency_ms=latency_ms, parse_status="api_error", error_detail=error_type,
                    )
                    break
        finally:
            client.close()

    raise RuntimeError("All LLM providers failed: " + "; ".join(failures))
