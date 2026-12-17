import time
from threading import Lock
from urllib import error, request

DEFAULT_OLLAMA_CLOUD_RPM = 60
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 2.0


class RateLimiter:
    def __init__(self, requests_per_minute: int) -> None:
        self.interval_seconds = 60.0 / requests_per_minute if requests_per_minute > 0 else 0.0
        self.next_allowed_at = 0.0
        self.lock = Lock()

    def wait(self) -> None:
        if self.interval_seconds <= 0:
            return

        with self.lock:
            now = time.monotonic()
            wait_seconds = self.next_allowed_at - now
            if wait_seconds > 0:
                time.sleep(wait_seconds)
                now = time.monotonic()

            self.next_allowed_at = now + self.interval_seconds


OLLAMA_CLOUD_RATE_LIMITER = RateLimiter(DEFAULT_OLLAMA_CLOUD_RPM)


def urlopen_with_provider_limits(
        req: request.Request,
        provider: str,
        timeout: int,
):
    attempts = DEFAULT_MAX_RETRIES + 1

    for attempt in range(attempts):
        if provider == "ollama_cloud":
            OLLAMA_CLOUD_RATE_LIMITER.wait()

        try:
            if any(host in req.full_url.lower() for host in ("127.0.0.1", "localhost")):
                return request.build_opener(request.ProxyHandler({})).open(req, timeout=timeout)
            return request.urlopen(req, timeout=timeout)
        except error.HTTPError as exc:
            if provider != "ollama_cloud" or exc.code != 429 or attempt >= attempts - 1:
                raise

            time.sleep(_retry_after_seconds(exc, attempt))
        except (TimeoutError, error.URLError) as exc:
            is_timeout = isinstance(exc, TimeoutError) or isinstance(exc.reason, TimeoutError)
            if not is_timeout or attempt >= attempts - 1:
                raise

            time.sleep(DEFAULT_RETRY_BACKOFF_SECONDS * (2 ** attempt))

    raise RuntimeError("Unexpected retry loop exit.")


def _retry_after_seconds(exc: error.HTTPError, attempt: int) -> float:
    retry_after = exc.headers.get("Retry-After")
    if retry_after:
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            pass

    return DEFAULT_RETRY_BACKOFF_SECONDS * (2 ** attempt)
