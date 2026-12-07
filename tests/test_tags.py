from algomind import tags


def row(text, labels):
    return {"text": text, "labels": labels}


def test_rules_predict():
    rows = [row("Sort the array", []), row("a graph with n vertices", []), row("hello", [])]
    assert tags.rules_predict(rows) == [["sortings"], ["graphs"], []]


def test_score_macro_and_micro():
    rows = [row("", ["dp", "graphs"]), row("", ["dp"])]
    s = tags.score(rows, [["dp"], ["dp", "sortings"]])
    assert s["topics"]["dp"]["f1"] == 1.0
    assert s["topics"]["graphs"]["recall"] == 0.0
    assert s["topics"]["sortings"]["precision"] == 0.0
    assert s["micro_f1"] == 0.667
    assert s["macro_f1"] == 0.25


def test_lr_learns_toy_topics():
    train = [row("sort numbers order", ["sortings"]) for _ in range(5)] + [
        row("graph edges vertices", ["graphs"]) for _ in range(5)
    ]
    model = tags.fit_lr(train)
    assert tags.lr_predict(model, [row("sort order", [])]) == [["sortings"]]


def test_parse_topics_and_llm_predict():
    assert tags.parse_topics('Sure: ["dp", "math", "graphs"]') == ["graphs", "dp"]
    assert tags.parse_topics("no idea") == []

    def chat(messages, **params):
        if "boom" in messages[0]["content"]:
            raise OSError
        return 'think ["dp"]</think>["sortings"]', 10, "stop"

    predicted, cost = tags.llm_predict([row("sort", []), row("boom", [])], chat)
    assert predicted == [["sortings"], []]
    assert cost["tokens"] == 10 and cost["errors"] == 1 and cost["truncated"] == 0


def test_prompt_versions_run_over_many_rows():
    for version in tags.PROMPTS:
        predicted, _ = tags.llm_predict(
            [row("a", []), row("b", [])], lambda m, **kw: ("[]", 1, "stop"), version
        )
        assert predicted == [[], []]


def test_editorial_goes_into_prompt_only_when_asked():
    seen = []

    def chat(messages, **params):
        seen.append(messages[0]["content"])
        return "[]", 1, "stop"

    r = {"text": "statement", "labels": [], "editorial": "use dp"}
    tags.llm_predict([r], chat, workers=1)
    tags.llm_predict([r], chat, workers=1, editorial=True)
    assert "use dp" not in seen[0] and "use dp" in seen[1]


def test_few_shot_block_uses_labels_as_answers():
    rows = [
        {"id": i, "text": f"text {i}", "labels": ["dp"], "editorial": "ed"}
        for i in tags.FEW_SHOT_IDS
    ]
    block = tags.few_shot_block(rows, editorial=True)
    assert block.count("Example problem:") == len(tags.FEW_SHOT["v3"])
    assert tags.few_shot_block(rows, version="v4").count("Example problem:") == 13
    assert 'Answer: ["dp"]' in block and "Editorial: ed" in block
    prompt = tags.PROMPTS["v3"].format(topics="dp", text="X", examples=block)
    assert prompt.index("Example problem:") < prompt.index("Problem:\nX")
