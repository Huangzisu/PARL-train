"""Bound transient judge failures without stacking retries in the SDK."""

from concurrent.futures import CancelledError
import logging
import random
from threading import Event


NETWORK_ATTEMPTS = 8
logger = logging.getLogger(__name__)


class JudgeUnavailable(RuntimeError):
    """This request ran out of transient retries. Other rollouts can still run."""


def _transient(exc):
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    # Keep OpenAI optional for offline scoring and local validation.
    try:
        import httpx
        import openai
    except ImportError:
        return False

    if isinstance(exc, (openai.APIConnectionError, httpx.TransportError)):
        return True
    if isinstance(exc, openai.APIStatusError):
        if exc.code in ("insufficient_quota", "billing_hard_limit_reached"):
            return False
        return exc.status_code in (408, 409, 429) or 500 <= exc.status_code < 600
    return False


def _delay(exc, attempt):
    # Stagger concurrent workers after an outage. Respect numeric Retry-After hints.
    ceiling = min(60, 2 ** attempt)
    delay = random.uniform(ceiling / 2, ceiling)
    headers = getattr(getattr(exc, "response", None), "headers", {})
    try:
        return max(delay, min(float(headers.get("retry-after", 0)), 120))
    except (TypeError, ValueError):
        return delay


def request_with_retry(send, prompt, payload, *, label, stop=None):
    """Replay the same request. Only a received reply consumes an output-validation attempt."""
    stop = stop if stop is not None else Event()
    for attempt in range(1, NETWORK_ATTEMPTS + 1):
        if stop.is_set():
            raise CancelledError()
        try:
            return send(prompt, payload)
        except Exception as exc:
            if not _transient(exc):
                raise
            reason = type(exc).__name__
            if getattr(exc, "status_code", None):
                reason += f" HTTP {exc.status_code}"
            if attempt == NETWORK_ATTEMPTS:
                break
            delay = _delay(exc, attempt)
            logger.warning("%s %s, retry %d/%d in %.1fs", label, reason, attempt + 1, NETWORK_ATTEMPTS, delay)
        # Release exception tracebacks (including any base64 images) before sleeping.
        if stop.wait(delay):
            raise CancelledError()
    raise JudgeUnavailable(f"{label} failed after {NETWORK_ATTEMPTS} attempts ({reason})")
