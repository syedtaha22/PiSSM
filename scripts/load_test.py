"""
Load test for a running PiSSM cluster.

Sends completion requests from several concurrent clients to the
OpenAI-compatible endpoint and reports throughput, latency percentiles
and errors. Uses only the standard library.

Usage:
    python scripts/load_test.py --url http://HOST:8080 --model mamba-130m \
        --concurrency 4 --requests 40 --max-tokens 32
"""

import argparse
import json
import statistics
import threading
import time
import urllib.error
import urllib.request


def one_request(url: str, model: str, prompt: str, max_tokens: int) -> dict:
    """
    Send one streaming completion request and time it.

    Parameters
    ----------
    url : str
        Base URL of the orchestrator.
    model : str
        Registered model name.
    prompt : str
        Prompt text.
    max_tokens : int
        Tokens to request.

    Returns
    -------
    dict
        ok, status, total seconds, seconds to first chunk and token count.
    """
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
        }
    ).encode()
    headers = {"Content-Type": "application/json"}
    request = urllib.request.Request(f"{url}/v1/completions", body, headers)
    start = time.monotonic()
    first = None
    tokens = 0
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                if "error" in chunk:
                    return {"ok": False, "status": 0, "total": time.monotonic() - start}
                if first is None:
                    first = time.monotonic() - start
                if "usage" in chunk:
                    tokens = chunk["usage"]["completion_tokens"]
        return {
            "ok": True,
            "status": 200,
            "total": time.monotonic() - start,
            "first": first,
            "tokens": tokens,
        }
    except urllib.error.HTTPError as err:
        return {"ok": False, "status": err.code, "total": time.monotonic() - start}
    except (urllib.error.URLError, OSError):
        return {"ok": False, "status": 0, "total": time.monotonic() - start}


def percentile(values: list, p: float) -> float:
    """
    Percentile of a list of numbers.

    Parameters
    ----------
    values : list[float]
        Samples.
    p : float
        Percentile from 0 to 100.

    Returns
    -------
    float
        The value, or 0 for an empty list.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(p / 100 * (len(ordered) - 1)))]


def main() -> None:
    """
    Parse arguments, run the load and print a summary.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--prompt", default="The quick brown fox")
    args = parser.parse_args()

    lock = threading.Lock()
    remaining = [args.requests]
    results = []

    def worker() -> None:
        while True:
            with lock:
                if remaining[0] <= 0:
                    return
                remaining[0] -= 1
            result = one_request(args.url, args.model, args.prompt, args.max_tokens)
            with lock:
                results.append(result)

    start = time.monotonic()
    threads = [threading.Thread(target=worker) for _ in range(args.concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.monotonic() - start

    ok = [r for r in results if r["ok"]]
    tokens = sum(r["tokens"] for r in ok)
    totals = [r["total"] for r in ok]
    firsts = [r["first"] for r in ok if r.get("first") is not None]
    statuses = sorted({r["status"] for r in results if not r["ok"]})
    print(
        f"requests      {len(results)} ({len(ok)} ok, {len(results) - len(ok)} failed {statuses})"
    )
    print(f"concurrency   {args.concurrency}")
    print(f"wall time     {elapsed:.2f} s")
    print(
        f"throughput    {tokens / elapsed:.1f} tokens/s  ({len(ok) / elapsed:.2f} requests/s)"
    )
    if totals:
        print(
            f"latency       p50 {percentile(totals, 50):.2f} s  p95 {percentile(totals, 95):.2f} s"
        )
        print(
            f"first token   p50 {percentile(firsts, 50) * 1000:.0f} ms  "
            f"p95 {percentile(firsts, 95) * 1000:.0f} ms"
        )
        print(
            "per request   "
            f"{statistics.mean(r['tokens'] / r['total'] for r in ok):.1f} tokens/s on average"
        )


if __name__ == "__main__":
    main()
