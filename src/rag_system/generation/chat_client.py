import http.client
import json
import os
import random
import time
from urllib import error, request

from ..config import CONFIG

RETRYABLE_HTTP_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
NON_RETRYABLE_HTTP_STATUS_CODES = frozenset({400, 401, 403, 404})


class ChatClientError(RuntimeError):
    """Base error raised by chat_completion."""


class ChatHTTPError(ChatClientError):
    """HTTP error returned by the Chat Completions endpoint."""

    def __init__(self, message: str, *, status_code: int, body: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class ContextLengthExceededError(ChatHTTPError):
    """Raised immediately (without retry) when input exceeds the model context window."""


class ChatTimeoutError(ChatClientError):
    """Raised when the Chat Completions request times out after retries."""


def _is_context_length_exceeded(status_code: int, details: str) -> bool:
    if not details:
        return False
    lowered = details.lower()
    if any(
        marker in lowered
        for marker in (
            "context_length_exceeded",
            "maximum context length",
            "context window",
            "too many tokens",
            "token limit",
            "prompt is too long",
            "context length",
        )
    ):
        return True
    return status_code in {400, 413, 422} and "input length" in lowered and "exceed" in lowered


def _compute_retry_delay(attempt: int, retry_after: str | None = None) -> float:
    if retry_after:
        try:
            parsed = float(retry_after.strip())
            if parsed >= 0.0:
                return parsed
        except ValueError:
            pass
    base_delay = float(2 ** attempt)  # 1s -> 2s -> 4s
    jitter = random.uniform(0.0, 0.5)
    return base_delay + jitter


def _is_retryable_url_error(exc: error.URLError) -> bool:
    return isinstance(
        exc.reason,
        (TimeoutError, http.client.IncompleteRead, http.client.RemoteDisconnected),
    )


def _parse_chat_response(response) -> tuple[dict, dict | None]:
    saw_sse = False
    saw_choice = False
    role = "assistant"
    content_parts: list[str] = []
    tool_calls_by_index: dict[int, dict] = {}
    usage: dict | None = None
    raw_lines: list[str] = []

    for raw_line in response:
        line = raw_line.decode("utf-8") if isinstance(raw_line, (bytes, bytearray)) else str(raw_line)
        stripped = line.strip()
        if not stripped or stripped.startswith(":"):
            continue
        if not stripped.startswith("data:"):
            if not saw_sse:
                raw_lines.append(line)
            continue

        saw_sse = True
        data_str = stripped[len("data:"):].strip()
        if data_str == "[DONE]":
            break
        chunk = json.loads(data_str)
        if not isinstance(chunk, dict):
            raise ValueError("Invalid SSE chunk payload.")
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]

        choices = chunk.get("choices") or []
        if not choices:
            continue
        saw_choice = True
        choice0 = choices[0]
        delta = choice0.get("delta")
        if delta is None:
            delta = choice0.get("message") or {}
        if not isinstance(delta, dict):
            continue

        if isinstance(delta.get("role"), str) and delta["role"]:
            role = delta["role"]
        if isinstance(delta.get("content"), str):
            content_parts.append(delta["content"])

        delta_calls = delta.get("tool_calls")
        if isinstance(delta_calls, list):
            for tc in delta_calls:
                if not isinstance(tc, dict):
                    continue
                idx = tc.get("index")
                if not isinstance(idx, int):
                    idx = len(tool_calls_by_index)
                # Ollama can emit multiple complete tool calls with the same index; start a new slot on a new id.
                existing = tool_calls_by_index.get(idx)
                tc_id = tc.get("id")
                if existing is not None and isinstance(tc_id, str) and tc_id and existing["id"] and existing["id"] != tc_id:
                    idx = max(tool_calls_by_index) + 1
                    existing = None
                if existing is None:
                    existing = {
                        "id": "",
                        "type": tc.get("type") or "function",
                        "function": {"name": "", "arguments": ""},
                    }
                    tool_calls_by_index[idx] = existing
                if isinstance(tc_id, str) and tc_id:
                    existing["id"] = tc_id
                if isinstance(tc.get("type"), str) and tc["type"]:
                    existing["type"] = tc["type"]
                fn = tc.get("function")
                if isinstance(fn, dict):
                    if isinstance(fn.get("name"), str) and fn["name"]:
                        existing["function"]["name"] += fn["name"]
                    fn_args = fn.get("arguments")
                    if isinstance(fn_args, str):
                        existing["function"]["arguments"] += fn_args
                    elif isinstance(fn_args, dict):
                        existing["function"]["arguments"] += json.dumps(fn_args, ensure_ascii=False)

    if not saw_sse:
        payload = json.loads("".join(raw_lines))
        message = payload["choices"][0]["message"]
        non_stream_usage = payload.get("usage") if isinstance(payload, dict) else None
        return message, non_stream_usage if isinstance(non_stream_usage, dict) else None

    if not saw_choice:
        raise ValueError("Empty SSE response stream.")

    message: dict = {"role": role, "content": "".join(content_parts)}
    if tool_calls_by_index:
        message["tool_calls"] = [tool_calls_by_index[i] for i in sorted(tool_calls_by_index)]
    return message, usage


def chat_completion(
    messages: list[dict],
    tools: list[dict] | None = None,
    tool_choice: str | None = None,
    *,
    response_format: dict | None = None,
    temperature: float | None = None,
    timeout: int | float | None = None,
    enable_thinking: bool | None = None,
    max_retries: int = 2,
) -> dict:
    base_url = (os.getenv("LLM_BASE_URL") or CONFIG.llm_base_url).strip().rstrip("/")
    model = (os.getenv("LLM_MODEL") or CONFIG.llm_model).strip()
    if not base_url.startswith(("http://", "https://")) or not model:
        raise RuntimeError("Set LLM_BASE_URL and LLM_MODEL in .env or config.py.")

    headers = {"Content-Type": "application/json"}
    api_key = (os.getenv("LLM_API_KEY") if "LLM_API_KEY" in os.environ else CONFIG.llm_api_key).strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body: dict = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
    if response_format is not None:
        body["response_format"] = response_format
    if temperature is not None:
        body["temperature"] = temperature
    if enable_thinking is not None:
        body["enable_thinking"] = bool(enable_thinking)

    if timeout is not None:
        effective_timeout: int | float = timeout
    else:
        timeout_raw = os.getenv("LLM_TIMEOUT_SECONDS")
        effective_timeout = int(timeout_raw) if timeout_raw else CONFIG.llm_timeout_seconds
    if effective_timeout <= 0:
        raise ValueError("LLM timeout must be positive.")

    payload_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
    endpoint = f"{base_url}/chat/completions"

    def _open(req_obj: request.Request, timeout_sec: int | float):
        if any(host in req_obj.full_url.lower() for host in ("127.0.0.1", "localhost")):
            return request.build_opener(request.ProxyHandler({})).open(req_obj, timeout=timeout_sec)
        return request.urlopen(req_obj, timeout=timeout_sec)

    attempts = max(0, int(max_retries)) + 1
    message: dict | None = None
    usage: dict | None = None

    for attempt in range(attempts):
        req = request.Request(endpoint, data=payload_bytes, headers=headers)
        try:
            with _open(req, effective_timeout) as response:
                message, usage = _parse_chat_response(response)
            break
        except error.HTTPError as exc:
            try:
                details = exc.read().decode("utf-8", errors="ignore")
            except Exception:
                details = ""
            if _is_context_length_exceeded(exc.code, details):
                raise ContextLengthExceededError(
                    f"LLM context length exceeded (HTTP {exc.code}): {details[:300]}",
                    status_code=exc.code,
                    body=details,
                ) from exc
            if exc.code in RETRYABLE_HTTP_STATUS_CODES and attempt < attempts - 1:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                time.sleep(_compute_retry_delay(attempt, retry_after))
                continue
            raise ChatHTTPError(
                f"LLM request failed with HTTP {exc.code}.",
                status_code=exc.code,
                body=details,
            ) from exc
        except (TimeoutError, http.client.IncompleteRead, http.client.RemoteDisconnected) as exc:
            if attempt < attempts - 1:
                time.sleep(_compute_retry_delay(attempt))
                continue
            if isinstance(exc, TimeoutError):
                raise ChatTimeoutError(
                    "LLM request timed out. Check LLM_BASE_URL and the configured timeout."
                ) from exc
            raise ChatClientError(f"LLM stream interrupted: {exc}") from exc
        except error.URLError as exc:
            if _is_retryable_url_error(exc) and attempt < attempts - 1:
                time.sleep(_compute_retry_delay(attempt))
                continue
            if isinstance(exc.reason, TimeoutError):
                raise ChatTimeoutError(
                    "LLM connection timed out. Check LLM_BASE_URL and the configured timeout."
                ) from exc
            raise ChatClientError(
                "LLM connection failed. Check LLM_BASE_URL and the configured timeout."
            ) from exc
        except http.client.HTTPException as exc:
            raise ChatClientError(
                "LLM connection failed. Check LLM_BASE_URL and the configured timeout."
            ) from exc
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ChatClientError("Invalid response from the Chat Completions endpoint.") from exc

    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ChatClientError("Expected an assistant message from the LLM.")
    if isinstance(usage, dict):
        message = {**message, "_usage": usage}
    return message
