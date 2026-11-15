"""Scripted API load: N virtual users browse and edit while two "running jobs" publish live events.

It needs no GPU: the running jobs are simulated by writing progress and log events straight to the
Redis streams the API serves, so the API's fan-out (server-sent events) is exercised for real.

    python benchmarks/api_load.py --url http://127.0.0.1:18000 --redis-port 26379 --users 10 --seconds 60

Prints one JSON document: per-endpoint count, p50/p95/p99/max in milliseconds, error counts, and the
API's own event-loop lag from /health/ready before and after. The plan 06 targets: queries p95 under
100 ms, commands p95 under 300 ms, no request over 1 s, event-loop lag p99 under 20 ms.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time

import httpx

QUERY, COMMAND = "query", "command"


class Recorder:
    def __init__(self) -> None:
        self.samples: dict[tuple[str, str], list[float]] = {}
        self.errors: dict[str, int] = {}

    def add(self, kind: str, name: str, ms: float, status: int) -> None:
        self.samples.setdefault((kind, name), []).append(ms)
        if status >= 500 or status == 0:
            self.errors[name] = self.errors.get(name, 0) + 1


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


async def timed(rec: Recorder, client: httpx.AsyncClient, kind: str, name: str, method: str, url: str, **kw):
    started = time.perf_counter()
    try:
        response = await client.request(method, url, **kw)
        status = response.status_code
    except httpx.HTTPError:
        response, status = None, 0
    rec.add(kind, name, (time.perf_counter() - started) * 1000, status)
    return response


async def seed(client: httpx.AsyncClient, jobs: int) -> list[str]:
    ids: list[str] = []
    for index in range(jobs):
        response = await client.post(
            "/api/v1/jobs", json={"classes": [{"name": "car"}, {"name": f"thing-{index}"}]},
            headers={"Idempotency-Key": f"seed-{index}-{random.random()}"},
        )
        response.raise_for_status()
        ids.append(str(response.json()["jobId"]))
    return ids


async def user(rec: Recorder, client: httpx.AsyncClient, ids: list[str], stop: float) -> None:
    while time.monotonic() < stop:
        job = random.choice(ids)
        await timed(rec, client, QUERY, "GET /jobs", "GET", "/api/v1/jobs", params={"limit": 20})
        opened = await timed(rec, client, QUERY, "GET /jobs/{id}", "GET", f"/api/v1/jobs/{job}")
        await timed(rec, client, QUERY, "GET /jobs/{id}/logs", "GET", f"/api/v1/jobs/{job}/logs", params={"limit": 200})
        await timed(rec, client, QUERY, "GET /jobs/{id}/quality-issues", "GET", f"/api/v1/jobs/{job}/quality-issues")
        await timed(rec, client, QUERY, "GET /catalog/tracking-models", "GET", "/api/v1/catalog/tracking-models")
        await timed(rec, client, QUERY, "GET /me", "GET", "/api/v1/me")
        annotations = await timed(rec, client, QUERY, "GET /jobs/{id}/annotations", "GET", f"/api/v1/jobs/{job}/annotations")
        if annotations is not None and annotations.status_code == 200 and annotations.headers.get("etag"):
            body = annotations.json()
            await timed(
                rec, client, COMMAND, "PUT /jobs/{id}/annotations", "PUT", f"/api/v1/jobs/{job}/annotations",
                json={"classes": body.get("classes", []), "objects": body.get("objects", [])},
                headers={"If-Match": annotations.headers["etag"]},
            )
        await asyncio.sleep(random.uniform(0.05, 0.25))  # a person reading the screen
        del opened


async def running_jobs(redis_port: int, ids: list[str], stop: float) -> int:
    """Two jobs, each writing 20 log lines and a progress update per second to its stream."""
    import redis.asyncio as redis_asyncio

    client = redis_asyncio.Redis(host="127.0.0.1", port=redis_port)
    sent = 0
    tick = 0
    while time.monotonic() < stop:
        for job in ids[:2]:
            for line in range(20):
                event = {"ts": "", "jobId": job, "attemptId": "load", "scope": "tracking", "type": "log",
                         "level": "info", "event": "tracking.log", "message": f"frame {tick * 20 + line}", "data": {}}
                await client.xadd(f"cvf:job:{job}:events", {"d": json.dumps(event)}, maxlen=20000, approximate=True)
                sent += 1
        tick += 1
        await asyncio.sleep(1.0)
    await client.aclose()
    return sent


async def subscriber(base: str, path: str, stop: float, counter: list[int]) -> None:
    async with httpx.AsyncClient(base_url=base, timeout=None) as client:
        try:
            async with client.stream("GET", path, headers={"Accept": "text/event-stream"}) as response:
                async for line in response.aiter_lines():
                    if line.startswith("data:"):
                        counter[0] += 1
                    if time.monotonic() > stop:
                        return
        except httpx.HTTPError:
            return


async def lag(client: httpx.AsyncClient) -> dict:
    response = await client.get("/health/ready")
    return response.json().get("eventLoopLag", {})


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18000")
    parser.add_argument("--redis-port", type=int, default=6379)
    parser.add_argument("--users", type=int, default=10)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--jobs", type=int, default=60)
    args = parser.parse_args()

    rec = Recorder()
    async with httpx.AsyncClient(base_url=args.url, timeout=30.0) as client:
        ids = await seed(client, args.jobs)
        before = await lag(client)
        stop = time.monotonic() + args.seconds
        received = [0]
        extra = [
            running_jobs(args.redis_port, ids, stop),
            subscriber(args.url, f"/api/v1/jobs/{ids[0]}/events", stop, received),
            subscriber(args.url, f"/api/v1/jobs/{ids[1]}/events", stop, received),
            subscriber(args.url, "/api/v1/me/job-updates", stop, received),
        ]
        results = await asyncio.gather(*[user(rec, client, ids, stop) for _ in range(args.users)], *extra)
        after = await lag(client)

    sent = results[args.users]
    rows = {}
    for (kind, name), values in sorted(rec.samples.items()):
        rows[name] = {
            "kind": kind, "count": len(values), "p50": round(statistics.median(values), 1),
            "p95": round(percentile(values, 0.95), 1), "p99": round(percentile(values, 0.99), 1),
            "max": round(max(values), 1),
        }
    queries = [v for (k, _), vs in rec.samples.items() if k == QUERY for v in vs]
    commands = [v for (k, _), vs in rec.samples.items() if k == COMMAND for v in vs]
    summary = {
        "users": args.users, "seconds": args.seconds, "jobsSeeded": args.jobs,
        "liveEventsPublished": sent, "liveEventsReceived": received[0],
        "queryP95Ms": round(percentile(queries, 0.95), 1) if queries else None,
        "commandP95Ms": round(percentile(commands, 0.95), 1) if commands else None,
        "slowestMs": round(max(v for vs in rec.samples.values() for v in vs), 1),
        "errors": rec.errors, "eventLoopLagBefore": before, "eventLoopLagAfter": after,
    }
    print(json.dumps({"summary": summary, "endpoints": rows}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
