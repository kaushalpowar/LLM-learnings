"""
Parallel LLM calls under RPM and TPM limits: five strategies compared.
Runs offline against a simulated API that enforces limits like real providers
(continuously refilling token buckets, HTTP 429 with retry-after).
Standard library only. Run: python f2_parallel_llm_calls.py
"""

import asyncio
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor

# ---------------- The simulated provider ----------------

RPM_LIMIT = 600          # requests per minute  -> 10 per second
TPM_LIMIT = 300_000      # tokens per minute    -> 5,000 per second
COUNT_REJECTED = True    # OpenAI's docs say failed requests count toward per-minute limits


class Bucket:
    """Continuously refilling token bucket, the way providers enforce limits."""

    def __init__(self, per_minute, burst_seconds=1.0):
        self.rate = per_minute / 60.0
        self.capacity = self.rate * burst_seconds
        self.level = self.capacity
        self.t = time.monotonic()

    def _refill(self):
        now = time.monotonic()
        self.level = min(
            self.capacity,
            self.level + (now - self.t) * self.rate
        )
        self.t = now

    def wait_time(self, amount):
        self._refill()
        return (
            0.0
            if self.level >= amount
            else (amount - self.level) / self.rate
        )


class FakeProvider:
    def __init__(self):
        self.lock = threading.Lock()
        self.req = Bucket(RPM_LIMIT)
        self.tok = Bucket(TPM_LIMIT)
        self.attempts = 0
        self.rejected = 0

    def admit(self, tokens):
        """Returns (ok, retry_after_seconds)."""
        with self.lock:
            self.attempts += 1
            wait = max(
                self.req.wait_time(1),
                self.tok.wait_time(tokens)
            )

            if wait > 0:
                self.rejected += 1
                if COUNT_REJECTED:
                    self.req.level -= 1  # a 429 still spends a request slot
                return False, round(wait + 0.05, 2)  # HTTP 429 + retry-after

            self.req.level -= 1
            self.tok.level -= tokens
            return True, 0.0


def make_jobs(n=40, seed=3):
    rnd = random.Random(seed)
    # (estimated tokens = prompt + max output, model latency in seconds)
    return [
        (rnd.randint(300, 900), rnd.uniform(0.15, 0.45))
        for _ in range(n)
    ]


# ---------------- Strategy 1: one call at a time ----------------

def run_sequential(jobs, api):
    lat = []

    for tokens, model_s in jobs:
        start = time.monotonic()

        while True:
            ok, retry = api.admit(tokens)

            if ok:
                time.sleep(model_s)
                break

            time.sleep(retry)

        lat.append(time.monotonic() - start)

    return lat


# ---------------- Strategy 2: threads, naive retry ----------------

def run_threads_naive(jobs, api, workers=16, timeout_s=10):
    def call(job):
        tokens, model_s = job
        start = time.monotonic()

        while time.monotonic() - start < timeout_s:
            ok, _ = api.admit(tokens)

            if ok:
                time.sleep(model_s)
                return time.monotonic() - start

            time.sleep(0.05)  # hammer the API again almost immediately

        return None  # timed out: the user sees an error

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(call, jobs))


# ---------------- Strategy 3: threads, retry-after + jittered backoff ----------------

def run_threads_backoff(jobs, api, workers=16, max_tries=8):
    def call(job):
        tokens, model_s = job
        start = time.monotonic()

        for attempt in range(max_tries):
            ok, retry_after = api.admit(tokens)

            if ok:
                time.sleep(model_s)
                return time.monotonic() - start

            backoff = min(4.0, 0.25 * 2 ** attempt)
            time.sleep(
                retry_after + random.uniform(0, backoff)
            )  # honour retry-after, then spread out

        return None  # gave up after max_tries

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(call, jobs))


# ---------------- Strategy 4: threads + shared client-side limiter ----------------

class ThreadLimiter:
    """Client-side twin of the provider's buckets, set a little below the real limits."""

    def __init__(self, rpm, tpm, headroom=0.9):
        self.req = Bucket(rpm * headroom)
        self.tok = Bucket(tpm * headroom)
        self.lock = threading.Lock()

    def acquire(self, tokens):
        with self.lock:  # threads queue here, in order
            while True:
                wait = max(
                    self.req.wait_time(1),
                    self.tok.wait_time(tokens)
                )

                if wait == 0:
                    self.req.level -= 1
                    self.tok.level -= tokens
                    return

                time.sleep(wait)


def run_threads_limited(jobs, api, workers=16):
    limiter = ThreadLimiter(RPM_LIMIT, TPM_LIMIT)

    def call(job):
        tokens, model_s = job
        start = time.monotonic()

        while True:
            limiter.acquire(tokens)
            ok, retry_after = api.admit(tokens)

            if ok:
                time.sleep(model_s)
                return time.monotonic() - start

            time.sleep(retry_after + random.uniform(0, 0.25))

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(call, jobs))


# ---------------- Strategy 5: async + client-side limiter ----------------

class AsyncLimiter:
    """Client-side twin of the provider's buckets, set a little below the real limits."""

    def __init__(self, rpm, tpm, headroom=0.9):
        self.req = Bucket(rpm * headroom)
        self.tok = Bucket(tpm * headroom)
        self.lock = asyncio.Lock()

    async def acquire(self, tokens):
        async with self.lock:  # one waiter at a time keeps it fair (FIFO)
            while True:
                wait = max(
                    self.req.wait_time(1),
                    self.tok.wait_time(tokens)
                )

                if wait == 0:
                    self.req.level -= 1
                    self.tok.level -= tokens
                    return

                await asyncio.sleep(wait)


async def run_async_limited(jobs, api, max_in_flight=16):
    limiter = AsyncLimiter(RPM_LIMIT, TPM_LIMIT)
    sem = asyncio.Semaphore(max_in_flight)

    async def call(job):
        tokens, model_s = job
        start = time.monotonic()

        async with sem:
            while True:
                await limiter.acquire(tokens)
                ok, retry_after = api.admit(tokens)

                if ok:
                    await asyncio.sleep(
                        model_s
                    )  # stands in for `await client.messages.create(...)`
                    return time.monotonic() - start

                await asyncio.sleep(
                    retry_after
                )  # rare: limiter and provider disagreed

    return await asyncio.gather(*(call(j) for j in jobs))


# ---------------- Compare ----------------

def report(name, fn):
    random.seed(7)
    api = FakeProvider()
    jobs = make_jobs()
    t0 = time.monotonic()
    lat = fn(jobs, api)
    wall = time.monotonic() - t0

    done = sorted(x for x in lat if x is not None)
    failed = len(lat) - len(done)

    p50 = f"{statistics.median(done):4.2f}s" if done else "  n/a"
    p95 = f"{done[int(0.95 * len(done)) - 1]:4.2f}s" if done else "  n/a"

    print(
        f"{name:30} wall {wall:5.1f}s  ok {len(done):2}  failed {failed:2}  "
        f"attempts {api.attempts:5}  429s {api.rejected:5}  p50 {p50}  p95 {p95}"
    )


if __name__ == "__main__":
    import sys

    if "--sweep" in sys.argv:  # how many workers do you actually need?
        for w in (2, 3, 4, 16):
            report(
                f"threads + limiter, {w:2} workers",
                lambda j, a, w=w: run_threads_limited(j, a, workers=w)
            )
        sys.exit()

    jobs = make_jobs()
    ideal = max(
        len(jobs) / (RPM_LIMIT / 60),
        sum(t for t, _ in jobs) / (TPM_LIMIT / 60)
    )

    print(
        f"40 calls, limits {RPM_LIMIT} RPM / {TPM_LIMIT:,} TPM "
        f"-> rate-limit floor about {ideal:.1f}s\n"
    )

    report("1) sequential", run_sequential)
    report("2) 16 threads, naive retry", run_threads_naive)
    report("3) 16 threads, backoff", run_threads_backoff)
    report("4) 16 threads + limiter", run_threads_limited)
    report(
        "5) async + limiter",
        lambda j, a: asyncio.run(run_async_limited(j, a))
    )
