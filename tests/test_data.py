from algomind import data


def row(i, contest, year=2024, tags=("dp",), aliases=()):
    return {
        "id": i,
        "contest_id": contest,
        "contest_start_year": year,
        "aliases": list(aliases),
        "tags": list(tags),
        "rating": 1200,
        "description": "  a   b ",
    }


def test_clean_and_labels():
    assert data.clean(" a \n b ") == "a b"
    assert len(data.clean("x" * 10_000)) == data.MAX_CHARS
    assert data.prepare(row("1/A", 1, tags=["dp", "math", "graphs"]))["labels"] == ["graphs", "dp"]


def test_families_merge_by_contest_and_alias():
    rows = [row("1/A", 1), row("1/B", 1), row("2/A", 2, aliases=["1/B"]), row("3/A", 3)]
    assert sorted(len(g) for g in data.families(rows)) == [1, 3]


def test_splits_disjoint_and_deterministic():
    test = [row(f"{c}/{k}", c) for c in range(100) for k in "AB"]
    golden, holdout = data.split_eval(test)
    ids = {r["id"] for r in golden}, {r["id"] for r in holdout}
    assert not ids[0] & ids[1]
    assert len(golden) >= data.GOLDEN and len(holdout) >= data.HOLDOUT
    assert data.split_eval(test[::-1]) == (golden, holdout)

    train = [row(f"{c}/A", c, year=2015 + c % 10) for c in range(200)] + [
        row("x/A", 999, year=2024)
    ]
    fit, ev = data.split_tags(train)
    assert not {r["id"] for r in fit} & {r["id"] for r in ev}
    assert "x/A" not in {r["id"] for r in fit + ev}
    assert {r["contest_id"] for r in fit}.isdisjoint(r["contest_id"] for r in ev)
