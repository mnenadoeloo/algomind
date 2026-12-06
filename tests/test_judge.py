from algomind import judge

TESTS = [{"input": "2\n1 2\n3 3\n", "output": "1\n0\n"}]
GOOD = (
    "for _ in range(int(input())):\n    a, b = map(int, input().split())\n    print(abs(a - b))\n"
)


def test_accepts_correct_code():
    assert judge.verdict("x", GOOD, TESTS, 2)["verdict"] == "accepted"


def test_reports_wrong_answer_runtime_error_and_timeout():
    assert judge.verdict("x", GOOD.replace("abs(a - b)", "a + b"), TESTS, 2)["verdict"] == (
        "wrong_answer"
    )
    assert judge.verdict("x", "1 / 0", TESTS, 2)["verdict"] == "runtime_error"
    assert judge.verdict("x", "while True: pass", TESTS, 0.5)["verdict"] == "time_limit"


def test_yes_no_case_is_ignored_only_where_the_statement_allows_it():
    assert judge.grade("2008/A", "", "YES\n", "yes\n")
    assert not judge.grade("2009/A", "", "YES\n", "yes\n")


def test_permutation_checker_accepts_valid_and_rejects_invalid():
    assert judge.grade("2011/B", "1\n4\n", "", "1 4 3 2\n")
    assert not judge.grade("2011/B", "1\n4\n", "", "1 2 3 4\n")
    assert not judge.grade("2011/B", "1\n4\n", "", "1 4 3\n")


def test_mod_sequence_checker():
    assert judge.grade("2039/A", "1\n3\n", "", "1 3 5\n")
    assert not judge.grade("2039/A", "1\n3\n", "", "2 4 6\n")


def test_every_catalog_task_has_reference_and_mutants():
    for folder in (f for f in judge.CATALOG.iterdir() if f.is_dir()):
        for name in ("solution", *judge.DEFECTS):
            assert (folder / f"{name}.py").exists(), (folder.name, name)
        judge.stress_inputs(folder.name.replace("_", "/"))
