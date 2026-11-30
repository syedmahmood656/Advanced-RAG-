"""
Minimal OpenRouter client designed around the FREE-tier limits.

Free models (ids ending in ":free") are limited by REQUEST COUNT, not tokens:
  * 20 requests / minute (always)
  * 50 requests / day on accounts that never bought credits (1000/day after $10)

So this client's job is to *spend requests carefully*:
  * paces calls so we never exceed the per-minute limit (default: 15 RPM, safety margin)
  * keeps a persistent per-day counter and refuses to send once the budget is used
  * counts EVERY HTTP attempt (including retries) - a retry loop can silently eat a day
  * caps retries (default 2) instead of looping forever
  * recognises the "daily limit reached" 429 and stops the whole run cleanly
  * supports OpenRouter's `models` fallback list (free model ids rotate often)
"""
from __future__ import annotations

import datetime as dt
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import requests

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


class DailyQuotaExhausted(RuntimeError):
    """The daily request budget is used up (locally, or the API said so)."""


class FatalAPIError(RuntimeError):
    """Retrying will not help: bad key, no credits (402), malformed request..."""


class TransientAPIError(RuntimeError):
    """Temporary failure and the retry budget for this call was used up."""


def _today_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")


class QuotaTracker:
    """Persistent request counter, one bucket per UTC day, stored as a tiny JSON file."""

    def __init__(self, path: str | Path, daily_budget: int):
        self.path = Path(path)
        self.daily_budget = daily_budget

    def _load(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keep = sorted(data)[-7:]  # keep a week of history, drop the rest
        self.path.write_text(json.dumps({k: data[k] for k in keep}, indent=2))

    def used_today(self) -> int:
        return int(self._load().get(_today_utc(), 0))

    def remaining(self) -> int:
        return max(0, self.daily_budget - self.used_today())

    def record(self, n: int = 1) -> None:
        data = self._load()
        today = _today_utc()
        data[today] = int(data.get(today, 0)) + n
        self._save(data)

    def mark_exhausted(self) -> None:
        """The API told us the daily limit is hit - trust it over our own counter."""
        data = self._load()
        today = _today_utc()
        data[today] = max(int(data.get(today, 0)), self.daily_budget)
        self._save(data)


@dataclass
class ChatResult:
    text: str
    model: str = ""
    attempts: int = 1
    usage: dict = field(default_factory=dict)


class OpenRouterClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        fallbacks: Sequence[str] = (),
        rpm: float = 15,
        quota: Optional[QuotaTracker] = None,
        max_retries: int = 2,
        timeout: float = 120,
        base_url: str = DEFAULT_BASE_URL,
        backoff_base: float = 5.0,
        rate_limit_wait: float = 60.0,
        app_name: str = "adv-rag-eval",
    ):
        self.api_key = api_key
        self.model = model
        self.fallbacks = [m for m in fallbacks if m and m != model]
        self.min_interval = 60.0 / rpm if rpm > 0 else 0.0
        self.quota = quota
        self.max_retries = max_retries
        self.timeout = timeout
        self.base_url = base_url.rstrip("/")
        self.backoff_base = backoff_base
        self.rate_limit_wait = rate_limit_wait
        self.app_name = app_name
        self._last_request = 0.0
        self.session = requests.Session()

    # ------------------------------------------------------------------ helpers
    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Title": self.app_name,
        }

    def _pace(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)

    @staticmethod
    def _safe_json(resp: requests.Response) -> dict:
        try:
            data = resp.json()
            return data if isinstance(data, dict) else {}
        except ValueError:
            return {}

    @staticmethod
    def _is_daily_limit(status: int, body: dict, raw_text: str) -> bool:
        if status != 429:
            return False
        blob = (json.dumps(body) if body else raw_text).lower()
        return "per-day" in blob or "per day" in blob or "daily" in blob

    # --------------------------------------------------------------------- main
    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 1500,
        temperature: float = 0.0,
        json_mode: bool = True,
    ) -> ChatResult:
        payload: dict = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.fallbacks:
            payload["models"] = [self.model, *self.fallbacks]
        else:
            payload["model"] = self.model
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_error = "unknown error"
        for attempt in range(1, self.max_retries + 2):
            if self.quota is not None and self.quota.remaining() <= 0:
                raise DailyQuotaExhausted(
                    f"daily budget of {self.quota.daily_budget} requests is used up"
                )

            self._pace()
            if self.quota is not None:
                self.quota.record(1)  # count BEFORE sending: failed attempts cost quota too
            self._last_request = time.monotonic()

            try:
                resp = self.session.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                    timeout=self.timeout,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_error = f"network error: {exc.__class__.__name__}"
                self._sleep_before_retry(attempt)
                continue

            body = self._safe_json(resp)
            status = resp.status_code
            # OpenRouter sometimes returns HTTP 200 with an {"error": {...}} body.
            if status == 200 and "choices" not in body and isinstance(body.get("error"), dict):
                code = body["error"].get("code")
                if isinstance(code, int):
                    status = code
            err_msg = ""
            if isinstance(body.get("error"), dict):
                err_msg = str(body["error"].get("message", ""))

            if status == 200:
                text = self._extract_text(body)
                if text:
                    return ChatResult(
                        text=text,
                        model=str(body.get("model", self.model)),
                        attempts=attempt,
                        usage=body.get("usage", {}) or {},
                    )
                last_error = "empty completion"  # free models sometimes return nothing
                self._sleep_before_retry(attempt)
                continue

            if self._is_daily_limit(status, body, resp.text):
                if self.quota is not None:
                    self.quota.mark_exhausted()
                raise DailyQuotaExhausted(err_msg or "OpenRouter daily free-model limit reached")

            if status == 429:
                last_error = f"429 rate limited: {err_msg or 'slow down'}"
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else self.rate_limit_wait
                self._sleep_before_retry(attempt, override=wait)
                continue

            if status in (401, 403):
                raise FatalAPIError(f"auth error {status}: {err_msg or 'check OPENROUTER_API_KEY'}")
            if status == 402:
                raise FatalAPIError(
                    f"402 payment required: {err_msg or 'negative balance - free models also need balance >= 0'}"
                )
            if status in (408, 500, 502, 503, 504):
                last_error = f"{status} upstream error: {err_msg}"
                self._sleep_before_retry(attempt)
                continue

            raise FatalAPIError(f"HTTP {status}: {err_msg or resp.text[:200]}")

        raise TransientAPIError(f"gave up after {self.max_retries + 1} attempts: {last_error}")

    def _sleep_before_retry(self, attempt: int, override: Optional[float] = None) -> None:
        if attempt > self.max_retries:  # no retry coming, don't sleep for nothing
            return
        delay = override if override is not None else min(65.0, self.backoff_base * (2 ** (attempt - 1)))
        time.sleep(delay)

    @staticmethod
    def _extract_text(body: dict) -> str:
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return ""
        if isinstance(content, list):  # some providers return content parts
            content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
        return (content or "").strip()


# ---------------------------------------------------------------------- utilities
def list_free_models(api_key: str = "", base_url: str = DEFAULT_BASE_URL) -> list[dict]:
    """Return currently-free models (free ids rotate weekly - always check before a run)."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    resp = requests.get(f"{base_url.rstrip('/')}/models", headers=headers, timeout=30)
    resp.raise_for_status()
    free = []
    for m in resp.json().get("data", []):
        pricing = m.get("pricing", {}) or {}
        is_free = str(m.get("id", "")).endswith(":free") or (
            str(pricing.get("prompt")) in ("0", "0.0") and str(pricing.get("completion")) in ("0", "0.0")
        )
        if is_free:
            free.append({"id": m["id"], "context": m.get("context_length", 0), "name": m.get("name", "")})
    return sorted(free, key=lambda x: x["context"] or 0, reverse=True)


def key_info(api_key: str, base_url: str = DEFAULT_BASE_URL) -> dict:
    """GET /key - OpenRouter's own view of your limits/usage (the source of truth)."""
    resp = requests.get(
        f"{base_url.rstrip('/')}/key", headers={"Authorization": f"Bearer {api_key}"}, timeout=30
    )
    resp.raise_for_status()
    return resp.json().get("data", resp.json())
