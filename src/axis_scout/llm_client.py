"""OpenAI-compatible httpx client with SQLite disk cache and token usage logging."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from axis_scout.config import ScoutConfig
from axis_scout.io_utils import append_jsonl, ensure_dir, utc_now_iso

logger = logging.getLogger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)


def compute_prompt_hash(
    api_model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int | None = None,
) -> str:
    payload: dict[str, Any] = {
        "api_model": api_model,
        "temperature": round(float(temperature), 4),
        "messages": messages,
    }
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from LLM output, stripping thinking tags and fences."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text)
    # Handle templates that pre-fill `<think>` in the prompt so only `</think>` appears in output.
    close_think = re.search(r"</think>", cleaned, flags=re.IGNORECASE)
    if close_think is not None:
        cleaned = cleaned[close_think.end() :]
    cleaned = cleaned.strip()

    # Try direct JSON parse first.
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Try fenced code blocks.
    for match in _CODE_FENCE_RE.finditer(cleaned):
        candidate = match.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # Scan for the outermost balanced JSON object.
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escaped = False
        for i in range(start, len(cleaned)):
            ch = cleaned[i]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    snippet = cleaned[start : i + 1]
                    try:
                        parsed = json.loads(snippet)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        break
        start = cleaned.find("{", start + 1)

    raise ValueError(f"No valid JSON object found in model output: {raw_text[:240]!r}")


@dataclass
class ChatResult:
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cached: bool
    prompt_hash: str
    finish_reason: str | None = None
    reasoning_chars: int = 0


class DiskAPICache:
    """SQLite-backed disk cache keyed by (axis_id, stage, prompt_hash)."""

    def __init__(self, db_path: Path) -> None:
        ensure_dir(db_path.parent)
        self.db_path = db_path
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS api_cache (
                axis_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                prompt_hash TEXT NOT NULL,
                api_model TEXT NOT NULL,
                response_content TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (axis_id, stage, prompt_hash)
            )
            """
        )
        self._conn.commit()

    def get(self, axis_id: str, stage: str, prompt_hash: str) -> ChatResult | None:
        cur = self._conn.execute(
            """
            SELECT response_content, prompt_tokens, completion_tokens, total_tokens
            FROM api_cache
            WHERE axis_id = ? AND stage = ? AND prompt_hash = ?
            """,
            (axis_id, stage, prompt_hash),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return ChatResult(
            content=str(row[0]),
            prompt_tokens=int(row[1]),
            completion_tokens=int(row[2]),
            total_tokens=int(row[3]),
            cached=True,
            prompt_hash=prompt_hash,
        )

    def put(
        self,
        axis_id: str,
        stage: str,
        prompt_hash: str,
        api_model: str,
        content: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
    ) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO api_cache (
                axis_id, stage, prompt_hash, api_model,
                response_content, prompt_tokens, completion_tokens, total_tokens, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                axis_id,
                stage,
                prompt_hash,
                api_model,
                content,
                int(prompt_tokens),
                int(completion_tokens),
                int(total_tokens),
                utc_now_iso(),
            ),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


class LocalLLMClient:
    """Thin OpenAI-compatible chat client with persistent cache and per-stage token accounting."""

    def __init__(
        self,
        cfg: ScoutConfig,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.cfg = cfg
        self.api_base = cfg.api_base.rstrip("/")
        self.api_model = cfg.api_model
        self.api_key = (
            os.environ.get("AXIS_SCOUT_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or cfg.api_key
            or "EMPTY"
        )
        self.cache = DiskAPICache(cfg.cache_db_path)
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=cfg.api_timeout)
        self._stage_stats: dict[str, dict[str, int]] = {}

    def close(self) -> None:
        self.cache.close()
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "LocalLLMClient":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _bucket(self, stage: str) -> dict[str, int]:
        return self._stage_stats.setdefault(
            stage,
            {
                "api_calls": 0,
                "cache_hits": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "saved_tokens_from_cache": 0,
            },
        )

    def get_stage_usage(self, stage: str) -> dict[str, int]:
        return dict(self._bucket(stage))

    def chat_completion(
        self,
        axis_id: str,
        stage: str,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        bypass_cache: bool = False,
        store_in_cache: bool = True,
    ) -> ChatResult:
        temp = self.cfg.api_temperature if temperature is None else temperature
        max_tok = self.cfg.api_max_tokens if max_tokens is None else max_tokens
        prompt_hash = compute_prompt_hash(self.api_model, messages, temp)
        bucket = self._bucket(stage)

        if not bypass_cache:
            cached = self.cache.get(axis_id, stage, prompt_hash)
            if cached is None:
                # Backward-compatible lookup for entries cached before max_tokens was excluded.
                for legacy_mt in dict.fromkeys((max_tok, 512)):
                    legacy_hash = compute_prompt_hash(self.api_model, messages, temp, max_tokens=legacy_mt)
                    cached = self.cache.get(axis_id, stage, legacy_hash)
                    if cached is not None:
                        break
            if cached is not None:
                bucket["cache_hits"] += 1
                bucket["saved_tokens_from_cache"] += cached.total_tokens
                return cached

        url = f"{self.api_base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.api_model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": max_tok,
        }
        if self.cfg.api_disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if self.cfg.api_reasoning_effort:
            payload["reasoning_effort"] = self.cfg.api_reasoning_effort
        if self.cfg.api_json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        response_data: dict[str, Any] | None = None

        for attempt in range(1, max(1, self.cfg.api_max_retries) + 1):
            try:
                resp = self._client.post(url, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"Transient HTTP {resp.status_code}: {resp.text[:200]}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                response_data = resp.json()
                break
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_err = exc
                if attempt >= max(1, self.cfg.api_max_retries):
                    break
                sleep_s = min(8.0, 0.5 * (2 ** (attempt - 1)))
                logger.warning(
                    "LLM request failed (%s, attempt %d/%d); retrying in %.1fs...",
                    exc,
                    attempt,
                    self.cfg.api_max_retries,
                    sleep_s,
                )
                time.sleep(sleep_s)

        if response_data is None:
            raise RuntimeError(f"LLM API call failed after retries for {axis_id} ({stage}): {last_err}")

        choices = response_data.get("choices") or []
        if not choices:
            raise RuntimeError(f"LLM response contained no choices: {response_data}")
        choice0 = choices[0]
        finish_reason = choice0.get("finish_reason")
        msg = choice0.get("message") or {}
        content = str(msg.get("content") or "")
        reasoning_text = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        reasoning_chars = len(reasoning_text)

        usage = response_data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))

        if store_in_cache:
            self.cache.put(
                axis_id=axis_id,
                stage=stage,
                prompt_hash=prompt_hash,
                api_model=self.api_model,
                content=content,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            )

        bucket["api_calls"] += 1
        bucket["prompt_tokens"] += prompt_tokens
        bucket["completion_tokens"] += completion_tokens
        bucket["total_tokens"] += total_tokens

        append_jsonl(
            self.cfg.token_log_path,
            {
                "timestamp": utc_now_iso(),
                "stage": stage,
                "axis_id": axis_id,
                "prompt_hash": prompt_hash,
                "api_model": self.api_model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "cached": False,
            },
        )

        return ChatResult(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cached=False,
            prompt_hash=prompt_hash,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            reasoning_chars=reasoning_chars,
        )
