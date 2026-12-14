import json
import time

from fastapi.testclient import TestClient

from algomind import api, hints, llm, sandbox

client = TestClient(api.app)
HINT = {"statement": "s", "editorial": "e", "level": 2, "topic": "dp"}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_hint_from_llm(monkeypatch):
    def chat(messages, max_tokens=1024, **params):
        reply = json.dumps({"leak": False}) if "response_format" in params else "think"
        return reply, 1, "stop"

    monkeypatch.setattr(llm, "chat", chat)
    body = client.post("/hint", json=HINT).json()
    assert (body["hint"], body["source"]) == ("think", "llm")


def test_hint_is_static_when_llm_is_down(monkeypatch):
    def chat(messages, **params):
        raise OSError("down")

    monkeypatch.setattr(llm, "chat", chat)
    body = client.post("/hint", json=HINT).json()
    assert (body["hint"], body["source"]) == (hints.STATIC["dp"][1], "static")


def test_hanging_llm_gets_the_remaining_time_and_late_calls_are_cut(monkeypatch):
    monkeypatch.setattr(hints, "DEADLINE", 0.2)
    timeouts = []

    def chat(messages, timeout, **params):
        timeouts.append(timeout)
        time.sleep(timeout)
        return "late", 1, "stop"

    monkeypatch.setattr(llm, "chat", chat)
    assert client.post("/hint", json=HINT).json()["source"] == "static"
    assert len(timeouts) == 1 and timeouts[0] <= 0.2


def test_analyze_verdicts_and_complexity():
    code = "def solve(a):\n    return sum(a)\nprint(solve(map(int, input().split())))"
    request = {"code": code, "tests": [{"input": "1 2", "output": "3"}]}
    body = client.post("/analyze", json=request).json()
    assert (body["verdict"], body["complexity"]) == ("accepted", "n")
    request["tests"] = [{"input": "1 2", "output": "4"}]
    assert client.post("/analyze", json=request).json()["verdict"] == "wrong_answer"
    request["code"] = "def solve(:"
    body = client.post("/analyze", json=request).json()
    assert (body["verdict"], body["complexity"]) == ("runtime_error", None)


def test_analyze_stops_at_the_deadline(monkeypatch):
    monkeypatch.setattr(hints, "DEADLINE", 2.5)
    request = {"code": "import time; time.sleep(1)", "tests": [{"input": "", "output": ""}] * 5}
    assert client.post("/analyze", json=request).json()["verdict"] == "not_checked"


def test_recommend_weakest_topic_and_nothing_left():
    request = {
        "tasks": [{"id": "a", "rating": 1300, "labels": ["dp"]}],
        "log": {"sortings": [3, 3], "two pointers": [3, 3], "graphs": [3, 3]},
    }
    assert client.post("/recommend", json=request).json()["task"]["id"] == "a"
    assert client.post("/recommend", json={**request, "seen": ["a"]}).status_code == 404


def test_invalid_requests_are_rejected():
    assert client.post("/hint", json={**HINT, "level": 4}).status_code == 422
    assert client.post("/analyze", json={"code": "x", "tests": []}).status_code == 422


def test_checker_gets_garbage_or_a_huge_n():
    request = {"code": "print('hello')", "tests": [{"input": "1\n3", "output": ""}]}
    for task_id in ("2011/B", "2039/A"):
        body = client.post("/analyze", json={**request, "task_id": task_id}).json()
        assert body["verdict"] == "wrong_answer"
    request = {"code": "print(1)", "tests": [{"input": "1\n1000000000000", "output": ""}]}
    body = client.post("/analyze", json={**request, "task_id": "2011/B"}).json()
    assert body["verdict"] == "wrong_answer"


def test_impossible_log_and_long_history_are_rejected():
    tasks = [{"id": "a", "rating": 1300, "labels": ["dp"]}]
    for counts in ([0, -2], [3, 1], [-1, 1]):
        request = {"tasks": tasks, "log": {"dp": counts}}
        assert client.post("/recommend", json=request).status_code == 422
    assert client.post("/hint", json={**HINT, "shown": ["x" * 1001]}).status_code == 422


def test_analyze_is_off_without_network_isolation(monkeypatch):
    monkeypatch.setattr(sandbox, "NETWORK_ISOLATED", False)
    monkeypatch.delenv("ALLOW_UNISOLATED_SANDBOX", raising=False)
    request = {"code": "print(1)", "tests": [{"input": "", "output": "1"}]}
    assert client.post("/analyze", json=request).status_code == 503
    monkeypatch.setenv("ALLOW_UNISOLATED_SANDBOX", "1")
    assert client.post("/analyze", json=request).json()["verdict"] == "accepted"
