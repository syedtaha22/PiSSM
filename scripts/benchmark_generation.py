"""
End-to-end generation benchmark against a running PiSSM cluster.

Measures three things through the HTTP API, so the whole path from request to token is
included:

* speculative decoding: tokens per second with and without drafting, and whether the two
  runs produce the same text,
* time to first token for a long prompt,
* the prefix cache: time to first token for the next turn of a conversation, with and without
  the saved state.

The model must be registered with the orchestrator and loadable.

Usage:
    python scripts/benchmark_generation.py --url http://localhost:8080 --model smollm2-135m
    python scripts/benchmark_generation.py --model mamba-130m --new-tokens 64 --csv out.csv
"""

import argparse
import csv
import json
import sys
import urllib.request

CODE_PROMPT = (
    "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n\n"
    "def mul(a, b):\n    return a * b\n\ndef div(a, b):\n    return"
)
PROSE_PROMPT = "The history of the Roman Empire began when"
FILLER = "The quick brown fox jumps over the lazy dog. "


def infer(url: str, body: dict) -> dict:
    """
    Run one buffered generation.

    Parameters
    ----------
    url : str
        Base URL of the orchestrator.
    body : dict
        The /infer request body.

    Returns
    -------
    dict
        The response body.
    """
    request = urllib.request.Request(
        f"{url}/infer",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)


def tokens_per_second(result: dict) -> float:
    """
    Throughput of one generation, including the time to the first token.

    Parameters
    ----------
    result : dict
        An /infer response.

    Returns
    -------
    float
        Generated tokens per second.
    """
    return result["num_tokens"] / (result["latency_ms"] / 1000.0)


def speculation(url: str, model: str, new_tokens: int) -> list:
    """
    Compare generation with and without drafting.

    Parameters
    ----------
    url : str
        Base URL of the orchestrator.
    model : str
        Registered model name.
    new_tokens : int
        Tokens to generate per run.

    Returns
    -------
    list[dict]
        One row per prompt.
    """
    rows = []
    for name, prompt in (("code", CODE_PROMPT), ("prose", PROSE_PROMPT)):
        runs = {}
        for k in (0, 4):
            body = {
                "model_name": model,
                "input": prompt,
                "max_new_tokens": new_tokens,
                "speculate_k": k,
            }
            infer(url, body)
            runs[k] = infer(url, body)
        rows.append(
            {
                "scenario": f"speculation, {name} prompt",
                "baseline": f"{tokens_per_second(runs[0]):.1f} tok/s",
                "optimised": f"{tokens_per_second(runs[4]):.1f} tok/s",
                "same_output": runs[0]["output"] == runs[4]["output"],
            }
        )
    return rows


def prefix_cache(url: str, model: str, prompt_chars: int) -> list:
    """
    Compare the second turn of a conversation with and without the saved state.

    Parameters
    ----------
    url : str
        Base URL of the orchestrator.
    model : str
        Registered model name.
    prompt_chars : int
        Length of the first prompt in characters.

    Returns
    -------
    list[dict]
        One row for the time to first token and one for a long cold prompt.
    """
    first = (FILLER * (prompt_chars // len(FILLER) + 1))[:prompt_chars]
    base = {"model_name": model, "max_new_tokens": 8, "speculate_k": 0}
    reply = infer(url, {**base, "input": first})
    second = first + reply["output"] + " And then the fox"
    cold = infer(url, {**base, "input": second, "prefix_cache": False})
    warm = infer(url, {**base, "input": second})
    return [
        {
            "scenario": f"time to first token, {cold['prompt_tokens']} token prompt",
            "baseline": f"{cold['ttft_ms']:.0f} ms (whole prompt)",
            "optimised": f"{warm['ttft_ms']:.0f} ms (saved state)",
            "same_output": cold["output"] == warm["output"],
        }
    ]


def main() -> None:
    """
    Run the benchmarks and print a table.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--model", required=True)
    parser.add_argument("--new-tokens", type=int, default=48)
    parser.add_argument("--prompt-chars", type=int, default=1600)
    parser.add_argument("--csv", help="Also write the rows to this file")
    args = parser.parse_args()

    rows = speculation(args.url, args.model, args.new_tokens)
    rows += prefix_cache(args.url, args.model, args.prompt_chars)

    width = max(len(r["scenario"]) for r in rows)
    for r in rows:
        print(
            f"{r['scenario']:<{width}}  {r['baseline']:>26}  {r['optimised']:>26}  "
            f"same output: {r['same_output']}"
        )
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if not all(r["same_output"] for r in rows):
        print("outputs differ between the runs", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
