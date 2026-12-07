"""Latency of /hint with a real LLM: 3 tasks x 3 levels x 3 passes, sequential. Costs tokens.

set -a; . ./.env; set +a
LLM_MODEL=anthropic/claude-haiku-5.5 python loadtest/latency_llm.py results/latency_real_llm.json
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path

from fastapi.testclient import TestClient

from algomind import api, llm

TASKS = [
    (
        "graphs",
        "Given an undirected graph with n vertices and m edges (n, m <= 2e5), find the minimum "
        "number of edges to add to make it connected.",
        "Count connected components with DFS or DSU; the answer is components minus one.",
    ),
    (
        "dp",
        "A frog is on stone 1 of n stones with heights h. It jumps 1 or 2 stones forward and pays "
        "|h_i - h_j|. Find the minimum total cost to reach stone n (n <= 1e5).",
        "dp[i] = min(dp[i-1]+|h_i-h_{i-1}|, dp[i-2]+|h_i-h_{i-2}|), answer dp[n].",
    ),
    (
        "two pointers",
        "Given an array of positive integers and S, find the shortest segment with sum at least S "
        "(n <= 2e5).",
        "Move the right border forward; while the sum is at least S update the answer and move "
        "the left border.",
    ),
]
PASSES = 3


def main(out):
    client, real_chat, used = TestClient(api.app), llm.chat, []

    def counting_chat(*args, **params):
        reply = real_chat(*args, **params)
        used.append(reply[1])
        return reply

    llm.chat = counting_chat
    rows = []
    for _ in range(PASSES):
        for topic, statement, editorial in TASKS:
            shown = []
            for level in (1, 2, 3):
                used.clear()
                request = {"statement": statement, "editorial": editorial, "topic": topic}
                body = client.post("/hint", json={**request, "level": level, "shown": shown}).json()
                shown.append(body["hint"])
                rows.append({"topic": topic, "level": level, **body, "tokens": sum(used)})
                print(topic, level, body["source"], body["seconds"], flush=True)
    seconds = sorted(r["seconds"] for r in rows)
    entry = {
        "model": os.environ["LLM_MODEL"],
        "requests": len(rows),
        "p50": seconds[round(0.5 * (len(seconds) - 1))],
        "p95": seconds[round(0.95 * (len(seconds) - 1))],
        "max": seconds[-1],
        "sources": dict(Counter(r["source"] for r in rows)),
        "tokens_per_request": round(sum(r["tokens"] for r in rows) / len(rows)),
        "rows": rows,
    }
    path = Path(out)
    old = json.loads(path.read_text()) if path.exists() else []
    kept = [e for e in old if e["model"] != entry["model"]]
    path.write_text(json.dumps([*kept, entry], ensure_ascii=False, indent=2) + "\n")
    print({k: v for k, v in entry.items() if k != "rows"})


if __name__ == "__main__":
    main(sys.argv[1])
