"""Load test of /hint and /analyze; `stub` mode imitates the LLM so that a run costs nothing.

docker compose -f docker-compose.yml -f loadtest/compose.yml up -d --build --wait
python loadtest/loadtest.py results/loadtest.json
"""

import json
import random
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

URL = "http://127.0.0.1:8000/"
SECONDS = 30
CONCURRENCY = (1, 5, 10, 20, 50, 100)

GENERATE, GUARD, REJECT = 1.1, 0.7, 0.3

rng = random.Random(0)
numbers = " ".join(str(rng.randrange(10**5)) for _ in range(10_000))
REQUESTS = {
    "hint": {"statement": "s" * 1000, "editorial": "e" * 1000, "topic": "dp"},
    "analyze": {
        "code": "print(*sorted(map(int, input().split())))",
        "tests": [{"input": numbers, "output": " ".join(sorted(numbers.split(), key=int))}] * 5,
    },
}


class Stub(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        guard = "response_format" in body
        time.sleep((GUARD if guard else GENERATE) * random.uniform(0.7, 1.3))
        text = json.dumps({"leak": random.random() < REJECT}) if guard else "hint"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"choices": [{"message": {"content": text}}]}).encode())

    def log_message(self, *args):
        pass


def call(endpoint):
    """(seconds, outcome): hint source, analysis verdict or the error."""
    request = urllib.request.Request(
        URL + endpoint,
        json.dumps(REQUESTS[endpoint]).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = json.load(response)
        outcome = body.get("source") or body["verdict"]
    except OSError as error:
        outcome = f"error {getattr(error, 'code', type(error).__name__)}"
    return time.monotonic() - start, outcome


def percentile(ordered, share):
    return ordered[round(share * (len(ordered) - 1))]


def measure(endpoint, users):
    start = time.monotonic()

    def user(_):
        done = []
        while time.monotonic() - start < SECONDS:
            done.append(call(endpoint))
        return done

    with ThreadPoolExecutor(users) as pool:
        done = [r for rows in pool.map(user, range(users)) for r in rows]
    elapsed = time.monotonic() - start
    seconds = sorted(s for s, _ in done)
    return {
        "users": users,
        "requests": len(done),
        "rps": round(len(done) / elapsed, 2),
        **{f"p{p}": round(percentile(seconds, p / 100), 3) for p in (50, 95, 99)},
        "max": round(seconds[-1], 3),
        "outcomes": dict(Counter(o for _, o in done)),
    }


if __name__ == "__main__":
    if sys.argv[1] == "stub":
        ThreadingHTTPServer.request_queue_size = 256
        ThreadingHTTPServer(("0.0.0.0", 9000), Stub).serve_forever()
    report = {}
    for endpoint in REQUESTS:
        report[endpoint] = []
        for users in CONCURRENCY:
            report[endpoint].append(measure(endpoint, users))
            print(endpoint, report[endpoint][-1], flush=True)
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + "\n")
