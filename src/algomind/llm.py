"""Minimal client for any OpenAI-compatible chat endpoint, configured only by environment.

LLM_BASE_URL (e.g. http://host:8000/v1), LLM_MODEL, optional LLM_API_KEY and LLM_EXTRA
(JSON object merged into the request body, e.g. to switch off reasoning).
"""

import json
import math
import os
import time
import urllib.request


def _post(body, attempts=3, timeout=120):
    """POST to /chat/completions; retries transient errors (429, 5xx, timeouts)."""
    body = {
        "model": os.environ["LLM_MODEL"],
        **body,
        **json.loads(os.environ.get("LLM_EXTRA", "{}")),
    }
    for attempt in range(attempts):
        request = urllib.request.Request(
            os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions",
            json.dumps(body).encode(),
            {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {os.environ.get('LLM_API_KEY', 'none')}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)


def chat(messages, max_tokens=1024, attempts=3, timeout=120, **params):
    """Return (reply text, total tokens, finish reason). Temperature 0 for repeatable runs."""
    data = _post(
        {"messages": messages, "temperature": 0, "max_tokens": max_tokens, **params},
        attempts,
        timeout,
    )
    choice = data["choices"][0]
    return (
        choice["message"]["content"] or "",
        data.get("usage", {}).get("total_tokens", 0),
        choice.get("finish_reason"),
    )


def yes_probability(messages):
    """P(first token is yes) among yes/no tokens, from logprobs; None if neither is in the top."""
    data = _post(
        {
            "messages": messages,
            "temperature": 0,
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": 10,
        }
    )
    content = (data["choices"][0].get("logprobs") or {}).get("content")
    if not content:
        return None
    weight = {"yes": 0.0, "no": 0.0}
    for item in content[0]["top_logprobs"]:
        word = item["token"].strip().lower()
        if word in weight:
            weight[word] += math.exp(item["logprob"])
    total = sum(weight.values())
    return weight["yes"] / total if total else None
