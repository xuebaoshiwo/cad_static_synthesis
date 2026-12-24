"""Safe streaming client for the local gm402-4 LLM relay."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import httpx

DEFAULT_ENDPOINT = os.environ.get("STRUCTGRAM_LLM_ENDPOINT", "http://127.0.0.1:18443/v1/responses")
DEFAULT_ENV_FILE = os.environ.get("STRUCTGRAM_ENV_FILE", "/data/leadcad_sft_clean_r100_prod/repo/config/.env")
DEFAULT_MODEL = os.environ.get("STRUCTGRAM_LLM_MODEL", "gpt-6.3-astra")
MAX_HARD_CONCURRENCY = 5


def _load_api_key(env_file: str = DEFAULT_ENV_FILE, var_name: str = "LEADCAD_TEACHER_API_KEY") -> str:
    env_val = os.environ.get(var_name) or os.environ.get("OPENAI_API_KEY")
    if env_val and env_val.strip():
        return env_val.strip()
    path = Path(env_file)
    if not path.is_file():
        raise FileNotFoundError(f"Env file not found: {env_file}")
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == var_name:
            val = v.strip().strip('"').strip("'")
            if not val:
                raise ValueError(f"{var_name} is empty in {env_file}")
            return val
    raise KeyError(f"{var_name} not found in {env_file}")


@dataclass
class UsageTracker:
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    n_calls: int = 0
    n_errors: int = 0
    latency_s: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        reasoning_tokens: int = 0,
        latency_s: float = 0.0,
        error: bool = False,
    ) -> None:
        with self._lock:
            self.n_calls += 1
            if error:
                self.n_errors += 1
            self.input_tokens += int(input_tokens)
            self.output_tokens += int(output_tokens)
            self.reasoning_tokens += int(reasoning_tokens)
            self.latency_s += float(latency_s)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "n_calls": self.n_calls,
                "n_errors": self.n_errors,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "latency_s": round(self.latency_s, 3),
            }


def _extract_text_from_response(resp_obj: dict[str, Any]) -> str:
    if isinstance(resp_obj.get("output_text"), str) and resp_obj["output_text"]:
        return resp_obj["output_text"]
    parts: list[str] = []
    for item in resp_obj.get("output", []) or []:
        if item.get("type") == "message":
            for content in item.get("content", []) or []:
                if content.get("type") in ("output_text", "text") and isinstance(content.get("text"), str):
                    parts.append(content["text"])
    return "".join(parts)


class RelayLLMClient:
    """Thread-safe streaming client for `http://127.0.0.1:18443/v1/responses`."""

    def __init__(
        self,
        *,
        endpoint: str = DEFAULT_ENDPOINT,
        model: str = DEFAULT_MODEL,
        reasoning_effort: str = "medium",
        max_concurrency: int = 3,
        timeout_s: float = 180.0,
        env_file: str = DEFAULT_ENV_FILE,
        log_jsonl: str | Path | None = None,
    ) -> None:
        if max_concurrency < 1 or max_concurrency > MAX_HARD_CONCURRENCY:
            raise ValueError(f"max_concurrency must be in [1, {MAX_HARD_CONCURRENCY}], got {max_concurrency}")
        self.endpoint = endpoint
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.timeout_s = float(timeout_s)
        self.env_file = env_file
        self.log_jsonl = Path(log_jsonl) if log_jsonl else None
        self._sem = threading.Semaphore(min(max_concurrency, 3))
        self._log_lock = threading.Lock()
        self.usage = UsageTracker()

    def _append_log(self, entry: dict[str, Any]) -> None:
        if self.log_jsonl is None:
            return
        self.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with self._log_lock:
            with self.log_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_output_tokens: int = 2048,
        reasoning_effort: str | None = None,
        tag: str = "default",
    ) -> dict[str, Any]:
        """Execute one streaming Responses API call and return text + metadata (never secrets)."""
        api_key = _load_api_key(self.env_file)
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "input": messages,
            "reasoning": {"effort": reasoning_effort or self.reasoning_effort},
            "max_output_tokens": int(max_output_tokens),
            "stream": True,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

        t0 = time.monotonic()
        completed_resp: dict[str, Any] | None = None
        deltas: list[str] = []
        status_code: int | None = None
        error_msg: str | None = None

        with self._sem:
            try:
                timeout = httpx.Timeout(self.timeout_s, connect=10.0)
                with httpx.Client(trust_env=False, timeout=timeout) as client:
                    with client.stream("POST", self.endpoint, headers=headers, json=payload) as resp:
                        status_code = resp.status_code
                        if resp.status_code >= 400:
                            body = resp.read().decode(errors="replace")[:500]
                            raise RuntimeError(f"HTTP {resp.status_code}: {body}")
                        for raw_line in resp.iter_lines():
                            if not raw_line:
                                continue
                            line = raw_line.strip()
                            if not line.startswith("data:"):
                                continue
                            data_str = line[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                evt = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue
                            etype = evt.get("type", "")
                            if etype == "response.output_text.delta":
                                delta = evt.get("delta")
                                if isinstance(delta, str):
                                    deltas.append(delta)
                            elif etype in ("response.completed", "response.incomplete"):
                                completed_resp = evt.get("response") or {}
                            elif etype == "response.failed":
                                resp_obj = evt.get("response") or {}
                                err_obj = resp_obj.get("error") or evt.get("error") or {}
                                error_msg = str(err_obj.get("message") or err_obj or "response.failed")[:400]
                                completed_resp = resp_obj
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {str(exc)[:400]}"
                if api_key and api_key in error_msg:
                    error_msg = error_msg.replace(api_key, "[REDACTED]")
            finally:
                latency_s = time.monotonic() - t0
                del api_key

        usage_obj = (completed_resp or {}).get("usage") or {}
        in_tok = int(usage_obj.get("input_tokens") or 0)
        out_tok = int(usage_obj.get("output_tokens") or 0)
        out_details = usage_obj.get("output_tokens_details") or {}
        reas_tok = int(out_details.get("reasoning_tokens") or 0)

        text = ""
        if completed_resp:
            text = _extract_text_from_response(completed_resp)
        if not text and deltas:
            text = "".join(deltas)

        resp_status = (completed_resp or {}).get("status")
        ok = error_msg is None and resp_status in (None, "completed", "incomplete") and bool(text)
        self.usage.record(
            input_tokens=in_tok,
            output_tokens=out_tok,
            reasoning_tokens=reas_tok,
            latency_s=latency_s,
            error=not ok,
        )
        meta = {
            "ts": round(time.time(), 3),
            "tag": tag,
            "model": self.model,
            "reasoning_effort": reasoning_effort or self.reasoning_effort,
            "http_status": status_code,
            "response_status": resp_status,
            "ok": ok,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "reasoning_tokens": reas_tok,
            "latency_s": round(latency_s, 3),
            "error": error_msg,
        }
        self._append_log(meta)
        return {"ok": ok, "text": text, "meta": meta}
