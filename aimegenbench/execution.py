"""Shared request limits, durable call caching, and transport-only retries."""

from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from threading import Condition, Lock
import time

from .provider import BudgetExceeded, ProviderError
from .shutdown import check_stop, stop_run


def write_json(path, value):
    """Replace a derived/checkpoint file atomically; never expose partial JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


@dataclass
class Limit:
    concurrency: int = 2
    requests_per_minute: int | None = None
    tokens_per_minute: int | None = None

    def __post_init__(self):
        if type(self.concurrency) is not int or self.concurrency < 1:
            raise ValueError("Concurrency must be a positive integer")
        for value in (self.requests_per_minute, self.tokens_per_minute):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError("Rate limits must be positive integers")


@dataclass
class UsageWindow:
    limit: Limit
    active: int = 0
    requests: deque = field(default_factory=deque)
    tokens: list = field(default_factory=list)
    cooldown_until: float = 0


class RequestLimits:
    """Atomically reserve provider AND model capacity, avoiding nested limits.

    Model keys exclude reasoning effort, so mini-none and mini-low share a
    window. TPM reserves estimated total tokens, then reconciles reported usage.
    Long-running calls retain their token reservation until completion.
    """

    def __init__(self, policy=None):
        self.policy = policy or {}
        self.condition = Condition()
        self.windows = {}

    @staticmethod
    def provider_name(provider):
        return provider

    def _window(self, key):
        if key not in self.windows:
            provider, model = key.split(":", 1)
            if model == "*":
                values = {
                    "concurrency": 4,
                    **self.policy.get("providers", {}).get(provider, {}),
                }
            else:
                values = {
                    "concurrency": 2,
                    **self.policy.get("default", {}),
                    **self.policy.get("models", {}).get(key, {}),
                }
            self.windows[key] = UsageWindow(Limit(**values))
        return self.windows[key]

    @contextmanager
    def reserve(self, provider, model, estimated_tokens):
        provider = self.provider_name(provider)
        keys = (provider + ":*", provider + ":" + model)
        estimate = max(1, int(estimated_tokens))
        with self.condition:
            windows = [self._window(key) for key in keys]
            for window in windows:
                if (
                    window.limit.tokens_per_minute
                    and estimate > window.limit.tokens_per_minute
                ):
                    raise ValueError(
                        "A request reservation exceeds the configured per-minute token limit"
                    )
            while True:
                check_stop()
                now = time.monotonic()
                waits = []
                for window in windows:
                    while window.requests and window.requests[0] <= now - 60:
                        window.requests.popleft()
                    window.tokens[:] = [
                        v
                        for v in window.tokens
                        if not v["done"] or v["time"] > now - 60
                    ]
                    if window.active >= window.limit.concurrency:
                        waits.append(5.0)
                    if window.cooldown_until > now:
                        waits.append(window.cooldown_until - now)
                    if (
                        window.limit.requests_per_minute
                        and len(window.requests) >= window.limit.requests_per_minute
                    ):
                        waits.append(window.requests[0] + 60 - now)
                    if (
                        window.limit.tokens_per_minute
                        and sum(v["amount"] for v in window.tokens) + estimate
                        > window.limit.tokens_per_minute
                    ):
                        waits.append(
                            min(
                                (
                                    v["time"] + 60 - now
                                    for v in window.tokens
                                    if v["done"]
                                ),
                                default=5.0,
                            )
                        )
                if not waits:
                    break
                self.condition.wait(timeout=max(0.01, min(0.2, *waits)))
            reservations = []
            for window in windows:
                window.active += 1
                window.requests.append(now)
                reservation = {"amount": estimate, "time": now, "done": False}
                window.tokens.append(reservation)
                reservations.append(reservation)
        outcome = {"actual_tokens": None}
        try:
            yield outcome
        finally:
            with self.condition:
                for window, reservation in zip(windows, reservations):
                    window.active -= 1
                    reservation.update(done=True, time=time.monotonic())
                    if outcome["actual_tokens"] is not None:
                        reservation["amount"] = max(0, outcome["actual_tokens"])
                self.condition.notify_all()

    def cooldown(self, provider, model, seconds):
        provider = self.provider_name(provider)
        with self.condition:
            for key in (provider + ":*", provider + ":" + model):
                window = self._window(key)
                window.cooldown_until = max(
                    window.cooldown_until, time.monotonic() + max(0, seconds)
                )
            self.condition.notify_all()


def reported_tokens(response):
    if not isinstance(response, dict):
        return None
    usage = response.get("usage") or (response.get("metadata") or {}).get("usage") or {}
    if not isinstance(usage, dict):
        return None
    for name in ("total_tokens", "totalTokenCount"):
        if type(usage.get(name)) is int:
            return usage[name]
    incoming = usage.get("input_tokens", usage.get("inputTokens"))
    outgoing = usage.get("output_tokens", usage.get("outputTokens"))
    return (
        incoming + outgoing if type(incoming) is int and type(outgoing) is int else None
    )


class CallStore:
    """Cache a specific attempt, never reuse it as another independent draw."""

    def __init__(self, output, max_calls, limits=None, *, retry_failed=False):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.limits = limits or RequestLimits()
        self.max_calls = max_calls
        self.retry_failed = retry_failed
        self.lock = Lock()
        self.key_locks = {}
        self.ledger = self.output / "calls.jsonl"
        self.counts = Counter()
        self.started_keys = set()
        if self.ledger.exists():
            for line in self.ledger.read_text().splitlines():
                record = json.loads(line)
                self.counts[record["provider"]] += 1
                self.started_keys.add(record["key"])

    def call(self, provider, model, method, arguments, estimate, execute):
        check_stop()
        provider = self.limits.provider_name(provider)
        signature = {
            "provider": provider,
            "model": model,
            "method": method,
            "arguments": arguments,
        }
        key = sha256(
            json.dumps(signature, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        path = self.output / "responses" / (key + ".json")
        with self.lock:
            key_lock = self.key_locks.setdefault(key, Lock())
        with key_lock:
            if path.exists():
                saved = json.loads(path.read_text())
                if "error_type" not in saved:
                    return saved["response"]
                if not self.retry_failed:
                    raise ProviderError(
                        "A saved attempt has no usable response: " + saved["error_type"]
                    )
            if key in self.started_keys and not self.retry_failed:
                write_json(path, {**signature, "error_type": "InterruptedCall"})
                raise ProviderError(
                    "Previously started attempt was interrupted; no replacement draw made"
                )
            with self.lock:
                if self.counts[provider] >= self.max_calls:
                    raise BudgetExceeded("Shared call budget exhausted for " + provider)
            write_json(self.output / "requests" / (key + ".json"), signature)
            for retry in range(3):
                with self.limits.reserve(provider, model, estimate) as reservation:
                    with self.lock:
                        if self.counts[provider] >= self.max_calls:
                            raise BudgetExceeded(
                                "Shared call budget exhausted for " + provider
                            )
                        self.counts[provider] += 1
                        self.started_keys.add(key)
                        with self.ledger.open("a") as stream:
                            stream.write(
                                json.dumps(
                                    {
                                        "provider": provider,
                                        "model": model,
                                        "key": key,
                                        "retry": retry,
                                    }
                                )
                                + "\n"
                            )
                            stream.flush()
                    try:
                        check_stop()
                        response = execute(retry)
                    except Exception as error:
                        write_json(
                            path, {**signature, "error_type": type(error).__name__}
                        )
                        stop_run(type(error).__name__)
                        raise
                    status = (
                        response.get("http_status")
                        if isinstance(response, dict)
                        else None
                    )
                    reservation["actual_tokens"] = (
                        0 if status == 429 else reported_tokens(response)
                    )
                if status != 429 or retry == 2:
                    saved = {**signature, "response": response}
                    failed_http = isinstance(status, int) and status >= 400
                    missing_http = (
                        isinstance(response, dict)
                        and "http_status" in response
                        and status is None
                    )
                    if failed_http or missing_http:
                        saved["error_type"] = "ProviderRequestFailed"
                    write_json(path, saved)
                    if "error_type" in saved:
                        stop_run("ProviderRequestFailed")
                        raise ProviderError(
                            "Provider request failed; response retained for resume"
                        )
                    return response
                delay = response.get("retry_after_seconds")
                delay = delay if isinstance(delay, (int, float)) else 2 ** (retry + 1)
                self.limits.cooldown(provider, model, delay)


class LimitedClient:
    """Transparent shared client wrapper; raw clients still retain every call."""

    def __init__(self, client, store, judge_token_reservation=32768):
        self.client = client
        self.store = store
        self.judge_token_reservation = judge_token_reservation

    def __getattr__(self, name):
        return getattr(self.client, name)

    def _call(self, method, arguments, estimate):
        def execute(retry):
            request = dict(arguments)
            if retry:
                request["label"] += f"-transport-retry-{retry}"
            return getattr(self.client, method)(**request)

        return self.store.call(
            self.client.provider,
            arguments["model"],
            method,
            arguments,
            estimate,
            execute,
        )

    def complete(self, **arguments):
        return self._call("complete", arguments, self.judge_token_reservation)

    def solve(self, **arguments):
        estimate = (
            arguments["max_output_tokens"] + len(arguments["problem"].encode()) + 1024
        )
        return self._call("solve", arguments, estimate)


def wrap_clients(clients, store, reservation=32768):
    wrapped = {}
    result = []
    for client in clients:
        if id(client) not in wrapped:
            wrapped[id(client)] = LimitedClient(client, store, reservation)
        result.append(wrapped[id(client)])
    return result
