"""HTTP inference service: hints, solution analysis, task recommendation.

Run: uvicorn algomind.api:app (LLM settings as in algomind.llm; without them hints are static).
The service is stateless: no database or task index yet, so the caller sends the data.
"""

import ctypes
import logging
import os
import sys
import threading
import time
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from algomind import complexity, hints, judge, llm, recs, sandbox
from algomind.data import TOPICS

if sys.platform == "linux":
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)

app = FastAPI(title="AlgoMind")
log = logging.getLogger("algomind")
SANDBOX_SLOTS = threading.Semaphore(int(os.environ.get("SANDBOX_SLOTS") or os.cpu_count() or 1))

Topic = Literal["sortings", "two pointers", "graphs", "dp"]


class HintRequest(BaseModel):
    statement: str = Field(min_length=1, max_length=4000)
    editorial: str = Field(min_length=1, max_length=4000)
    level: Literal[1, 2, 3] = 1
    shown: list[Annotated[str, Field(max_length=1000)]] = Field(default=[], max_length=10)
    topic: Topic | None = None


class Test(BaseModel):
    input: str = Field(max_length=100_000)
    output: str = Field(max_length=100_000)


class AnalyzeRequest(BaseModel):
    code: str = Field(min_length=1, max_length=20_000)
    tests: list[Test] = Field(min_length=1, max_length=50)
    seconds: float = Field(default=2.0, gt=0, le=5)
    task_id: str = ""


class Task(BaseModel):
    id: str
    rating: int
    labels: list[str]


class RecommendRequest(BaseModel):
    tasks: list[Task] = Field(min_length=1, max_length=5000)
    log: dict[Topic, tuple[int, int]] = {}
    seen: set[str] = set()
    level: float = 1200

    @field_validator("log")
    @classmethod
    def solved_within_tried(cls, log):
        if any(not 0 <= solved <= tried for solved, tried in log.values()):
            raise ValueError("log needs 0 <= solved <= tried")
        return log


@app.middleware("http")
async def arrival(http: Request, call_next):
    http.state.start = time.monotonic()
    return await call_next(http)


@app.get("/health")
def health():
    return {"status": "ok", "sandbox_network_isolated": sandbox.NETWORK_ISOLATED}


@app.post("/hint")
def hint(request: HintRequest, http: Request):
    start = http.state.start
    topics = [request.topic] if request.topic else []

    def chat(messages, **params):
        left = start + hints.DEADLINE - time.monotonic()
        if left <= 0:
            raise TimeoutError("request deadline")
        return llm.chat(messages, timeout=left, attempts=1, **params)

    row = {"text": request.statement, "editorial": request.editorial}
    try:
        step = hints.guarded_hint(row, request.level, request.shown, topics, chat, version="v2")
    except Exception:
        log.exception("LLM unavailable, static hint")
        step = {"hint": hints.static_hint(topics, request.level), "source": "static"}
    return {
        "hint": step["hint"],
        "source": step["source"],
        "seconds": round(time.monotonic() - start, 3),
    }


@app.post("/analyze")
def analyze(request: AnalyzeRequest, http: Request):
    if not sandbox.NETWORK_ISOLATED and os.environ.get("ALLOW_UNISOLATED_SANDBOX") != "1":
        raise HTTPException(503, "sandbox has no network isolation on this host")
    deadline = http.state.start + hints.DEADLINE
    if not SANDBOX_SLOTS.acquire(timeout=max(0, deadline - time.monotonic() - request.seconds)):
        raise HTTPException(503, "sandbox is busy, retry later")
    try:
        tests = [t.model_dump() for t in request.tests]
        result = judge.verdict(request.task_id, request.code, tests, request.seconds, deadline)
    finally:
        SANDBOX_SLOTS.release()
    try:
        estimate = (
            complexity.static_estimate(request.code) if "def solve(" in request.code else None
        )
    except (SyntaxError, ValueError, RecursionError):
        estimate = None
    return {**result, "complexity": estimate}


@app.post("/recommend")
def recommend(request: RecommendRequest):
    state = {
        "log": {t: request.log.get(t, (0, 0)) for t in TOPICS},
        "seen": request.seen,
        "level": request.level,
    }
    topic = recs.weakest(state["log"])
    pool = [t.model_dump() for t in request.tasks]
    if not any(topic in t["labels"] and t["id"] not in request.seen for t in pool):
        raise HTTPException(404, f"no unseen task for the weakest topic: {topic}")
    return {"topic": topic, "task": recs.pick_rule(pool, state)}
