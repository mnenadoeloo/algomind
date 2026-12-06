from algomind import complexity


def test_static_classes():
    cases = {
        "def solve(a):\n    return a[0]\n": "1",
        "def solve(a):\n    return sum(a)\n": "n",
        "def solve(a):\n    return sorted(a)[0]\n": "n log n",
        "def solve(a):\n    for x in a:\n        for y in a:\n            pass\n": "n^2",
        "def solve(a):\n    for x in a:\n        for j in range(3):\n            pass\n": "n",
        "def solve(a):\n    def f(i):\n        return f(i) + f(i)\n    return f(0)\n": "2^n",
    }
    for code, expected in cases.items():
        assert complexity.static_estimate(code) == expected, code


def test_static_sees_hidden_linear_cost_inside_a_loop():
    code = "def solve(a):\n    for x in a:\n        if a.count(x) > 1:\n            pass\n"
    assert complexity.static_estimate(code) == "n^2"


def test_empirical_ranks_quadratic_above_linear():
    """Timing is noisy on shared runners, so compare the two estimates, not exact classes."""
    linear = complexity.empirical_estimate("def solve(a):\n    return sum(a)\n")
    quadratic = complexity.empirical_estimate(
        "def solve(a):\n    return sum(1 for x in a for y in a)\n"
    )
    assert linear in complexity.CLASSES and quadratic in complexity.CLASSES
    assert complexity.CLASSES.index(quadratic) > complexity.CLASSES.index(linear)


def test_crashing_code_is_an_error_not_a_complexity_class():
    assert complexity.empirical_estimate("def solve(a):\n    return 1 / 0\n") == "error"


def test_labelled_sets_use_known_classes_and_unique_ids():
    for name in ("complexity", "complexity_test"):
        rows = complexity.load(
            complexity.Path(complexity.__file__).parents[2] / "catalog" / f"{name}.jsonl"
        )
        assert {r["label"] for r in rows} <= set(complexity.CLASSES)
        assert len({r["id"] for r in rows}) == len(rows)
