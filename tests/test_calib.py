from algomind import calib, llm


def test_yes_probability(monkeypatch):
    top = [
        {"token": "Yes", "logprob": -0.1},
        {"token": " no", "logprob": -2.4},
        {"token": "Maybe", "logprob": -1.0},
    ]
    reply = {"choices": [{"logprobs": {"content": [{"top_logprobs": top}]}}]}
    monkeypatch.setattr(llm, "_post", lambda body: reply)
    p = llm.yes_probability([])
    assert 0.9 < p < 1
    reply["choices"][0]["logprobs"]["content"][0]["top_logprobs"] = [{"token": "x", "logprob": 0}]
    assert llm.yes_probability([]) is None


def row(labels, llm_p, lr_p):
    return {
        "labels": labels,
        "llm": dict.fromkeys(calib.TOPICS, llm_p),
        "lr": dict.fromkeys(calib.TOPICS, lr_p),
    }


def test_threshold_and_predict():
    dev = [row(["dp"], 0.9, 0.5), row(["dp"], 0.7, 0.5), row([], 0.6, 0.5), row([], 0.2, 0.5)]
    t = calib.tune(dev, "dp", lambda r: r["llm"]["dp"])
    assert 0.6 < t <= 0.7
    assert calib.predict([dev[0]], dict.fromkeys(calib.TOPICS, t), 1) == [list(calib.TOPICS)]
    assert calib.predict([dev[0]], dict.fromkeys(calib.TOPICS, 0.99), 1) == [[]]


def test_yes_probability_without_logprobs(monkeypatch):
    monkeypatch.setattr(llm, "_post", lambda body: {"choices": [{"logprobs": None}]})
    assert llm.yes_probability([]) is None
