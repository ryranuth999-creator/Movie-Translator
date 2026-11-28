from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from hashlib import sha256
from math import isfinite
from threading import Event, Lock
from time import monotonic, sleep


class QuotaExhausted(RuntimeError):
    pass


class RequestPacer:
    """Space requests across workers and propagate rate-limit delays to all of them."""

    def __init__(self, rpm: int) -> None:
        self.interval = 60 / max(1, rpm)
        self._lock = Lock()
        self._next = 0.0
        self._limited_until = 0.0

    def wait(self, stop: Event | None = None) -> None:
        while True:
            if stop is not None and stop.is_set():
                raise InterruptedError
            with self._lock:
                now = monotonic()
                if self._limited_until - now > 60:
                    raise QuotaExhausted
                delay = self._next - now
                if delay <= 0:
                    self._next = now + self.interval
                    return
            if stop is None:
                sleep(delay)
            else:
                stop.wait(delay)

    def defer(self, seconds: float) -> None:
        with self._lock:
            self._limited_until = max(self._limited_until, monotonic() + seconds)
            self._next = max(self._next, self._limited_until)


@lru_cache(maxsize=32)
def _pacer(account: bytes, model: str, rpm: int) -> RequestPacer:
    return RequestPacer(rpm)


def request_pacer(api_key: str, model: str, rpm: int) -> RequestPacer:
    return _pacer(sha256(api_key.encode()).digest(), model, rpm)


def retry_after(exc: Exception) -> float:
    """Honor HTTP Retry-After and Google RetryInfo, if supplied."""
    response = getattr(exc, 'response', None)
    if response is None:
        response = getattr(exc, 'raw_response', None)
    headers = getattr(response, 'headers', {})
    header = headers.get('retry-after')
    candidates = []
    if header:
        try:
            candidates.append(float(header))
        except ValueError:
            try:
                until = parsedate_to_datetime(header)
                if until.tzinfo is None:
                    until = until.replace(tzinfo=timezone.utc)
                candidates.append((until - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    try:
        candidates.append(float(headers.get('retry-after-ms', '0')) / 1000)
    except ValueError:
        pass
    details = getattr(exc, 'details', None) or getattr(exc, 'body', None)
    if isinstance(details, dict):
        error = details.get('error', details)
        details = error.get('details', ()) if isinstance(error, dict) else ()
    if isinstance(details, (list, tuple)):
        for item in details:
            if isinstance(item, dict) and str(item.get('@type', '')).endswith('RetryInfo'):
                try:
                    candidates.append(float(str(item.get('retryDelay', '')).removesuffix('s')))
                except ValueError:
                    pass
    return max((value for value in candidates if isfinite(value) and value > 0), default=0.0)


def daily_quota(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(label in message for label in ('per day', 'perday', 'daily', 'requestsperday', 'tokensperday'))
