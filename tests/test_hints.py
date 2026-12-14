import json

from algomind import hints

ROW = {"id": "1/A", "text": "statement", "editorial": "idea"}


def fake_chat(guard_leaks):
    """Generator replies 'hint N'; guard answers from guard_leaks in order."""
    verdicts = iter(guard_leaks)
    count = iter(range(100))

    def chat(messages, max_tokens=1024, **params):
        if params.get("response_format") is hints.GUARD_FORMAT:
            return json.dumps({"leak": next(verdicts)}), 10, "stop"
        return f"hint {next(count)}", 10, "stop"

    return chat


def test_guard_accepts_first_clean_hint():
    step = hints.guarded_hint(ROW, 1, [], ["dp"], fake_chat([False]))
    assert step["source"] == "llm" and step["attempts"] == 1 and step["hint"] == "hint 0"


def test_guard_retries_then_accepts():
    step = hints.guarded_hint(ROW, 2, [], ["dp"], fake_chat([True, False]))
    assert step["source"] == "llm" and step["attempts"] == 2 and step["hint"] == "hint 1"


def test_three_leaks_fall_back_to_static_topic_hint():
    step = hints.guarded_hint(ROW, 3, [], ["graphs"], fake_chat([True, True, True]))
    assert step["source"] == "static" and step["hint"] == hints.STATIC["graphs"][2]


def test_unparsable_verdict_and_no_topic_give_generic_hint():
    def chat(messages, max_tokens=1024, **params):
        return ("not json" if "response_format" in params else "hint"), 1, "stop"

    step = hints.guarded_hint(ROW, 1, [], [], chat)
    assert step["source"] == "static" and step["hint"] == hints.GENERIC[0]


def test_deadline_falls_back_without_showing_late_hint():
    ticks = iter([0, 0, 20, 20, 20])
    step = hints.guarded_hint(ROW, 1, [], ["dp"], fake_chat([False]), clock=lambda: next(ticks))
    assert step["source"] == "static"


def test_v2_uses_its_own_level_and_guard_prompts():
    seen = []

    def chat(messages, max_tokens=1024, **params):
        seen.append(
            messages[-1]["content"] if "response_format" in params else messages[0]["content"]
        )
        return (json.dumps({"leak": False}) if "response_format" in params else "hint"), 1, "stop"

    hints.guarded_hint(ROW, 2, [], ["dp"], chat, version="v2")
    assert hints.LEVELS_V2[2] in seen[0] and "When in doubt" in seen[1]


def test_summary_skips_failed_judge_calls():
    step = {"source": "llm", "attempts": 1, "tokens": 1, "seconds": 1.0}
    ok = {**step, "judge": {"leak": False, "useful": 4}}
    failed = {**step, "judge": {"leak": None, "useful": None}}
    report = hints.summary([{"steps": [ok, failed, ok], "session_leak": False}])
    assert report["useful_by_level"] == {1: 4.0, 2: None, 3: 4.0}
    assert report["judge_failures"] == 1
