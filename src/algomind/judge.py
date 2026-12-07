"""Deterministic verdict on user code: run the task's tests in the sandbox, compare, report.

The verdict never comes from the LLM. Mutant evaluation measures how often the catalog tests
accept code that is wrong (false "correct"), per defect type.
"""

import argparse
import itertools
import json
import time
from pathlib import Path

from algomind import sandbox

CATALOG = Path(__file__).resolve().parents[2] / "catalog"
DEFECTS = ("off_by_one", "boundary")


def tokens(text, fold=False):
    return text.lower().split() if fold else text.split()


def same_tokens(fold):
    return lambda stdin, expected, got: tokens(expected, fold) == tokens(got, fold)


def permutation_checker(stdin, expected, got):
    """2011/B: each test prints a permutation 1..n with the divisibility-order rule."""
    cases = [int(x) for x in stdin.split()[1:]]
    lines = got.strip().splitlines()
    if len(lines) != len(cases):
        return False
    for n, line in zip(cases, lines, strict=True):
        p = [int(x) for x in line.split()]
        if len(p) != n or sorted(p) != list(range(1, n + 1)):
            return False
        for x, y in itertools.pairwise(p):
            if (x % y == 0 or y % x == 0) != (x < y):
                return False
    return True


def mod_sequence_checker(stdin, expected, got):
    """2039/A: increasing 1..100 with pairwise different a_i mod i."""
    cases = [int(x) for x in stdin.split()[1:]]
    lines = got.strip().splitlines()
    if len(lines) != len(cases):
        return False
    for n, line in zip(cases, lines, strict=True):
        a = [int(x) for x in line.split()]
        ok = len(a) == n and all(1 <= x <= 100 for x in a)
        ok = ok and all(x < y for x, y in itertools.pairwise(a))
        if not ok or len({x % i for i, x in enumerate(a, 1)}) != n:
            return False
    return True


CHECKERS = {
    "2008/A": same_tokens(True),
    "2011/B": permutation_checker,
    "2039/A": mod_sequence_checker,
}


def grade(task_id, stdin, expected, got):
    try:
        return CHECKERS.get(task_id, same_tokens(False))(stdin, expected, got)
    except ValueError:
        return False


def verdict(task_id, code, tests, seconds, deadline=float("inf")):
    """Run all tests; first failure decides. Returns a dict the caller can show or log."""
    for number, test in enumerate(tests, 1):
        if time.monotonic() + seconds > deadline:
            return {"verdict": "not_checked", "failed_test": None, "total": len(tests)}
        status, out, _ = sandbox.run(code, test["input"], seconds)
        if status != "ok":
            return {"verdict": status, "failed_test": number, "total": len(tests)}
        if not grade(task_id, test["input"], test["output"], out):
            return {"verdict": "wrong_answer", "failed_test": number, "total": len(tests)}
    return {"verdict": "accepted", "failed_test": None, "total": len(tests)}


def stress_inputs(task_id):
    """Inputs outside the official tests used only to find out whether a mutant is really wrong."""
    one = lambda rows: f"{len(rows)}\n" + "\n".join(rows) + "\n"  # noqa: E731
    if task_id == "2009/A":
        return [one([f"{a} {b}" for a in range(1, 11) for b in range(a, 11)])]
    if task_id == "2008/A":
        return [one([f"{a} {b}" for a in range(10) for b in range(10)])]
    if task_id == "2010/B":
        return [f"{a} {b}\n" for a in (1, 2, 3) for b in (1, 2, 3) if a != b]
    if task_id == "1999/A":
        return [one([str(n) for n in range(10, 100)])]
    if task_id == "2033/A":
        return [one([str(n) for n in range(1, 101)])]
    if task_id == "2044/A":
        return [one([str(n) for n in range(2, 101)])]
    if task_id == "2041/A":
        return [" ".join(map(str, p)) + "\n" for p in itertools.permutations(range(1, 6), 4)]
    if task_id == "2039/A":
        return [one([str(n) for n in range(2, 51)])]
    if task_id == "2011/B":
        return [one([str(n) for n in range(2, 101)])]
    raise KeyError(task_id)


def load_tests(parquet, ids):
    import pyarrow.parquet as pq

    rows = pq.read_table(
        parquet, columns=["id", "official_tests", "official_tests_complete", "time_limit"]
    ).to_pylist()
    return {r["id"]: r for r in rows if r["id"] in ids}


def evaluate(parquet):
    ids = sorted(p.name.replace("_", "/") for p in CATALOG.iterdir() if p.is_dir())
    tasks = load_tests(parquet, set(ids))
    report = {"tasks": {}, "by_defect": {d: {"defective": 0, "missed": 0} for d in DEFECTS}}
    for task_id in ids:
        task, folder = tasks[task_id], CATALOG / task_id.replace("/", "_")
        assert task["official_tests_complete"], task_id
        seconds = max(task["time_limit"], 1.0)
        reference = (folder / "solution.py").read_text()
        own = verdict(task_id, reference, task["official_tests"], seconds)
        entry = {"tests": len(task["official_tests"]), "reference": own["verdict"], "mutants": {}}
        for defect in DEFECTS:
            code = (folder / f"{defect}.py").read_text()
            result = verdict(task_id, code, task["official_tests"], seconds)

            wrong = []
            for stdin in stress_inputs(task_id):
                _, ref_out, _ = sandbox.run(reference, stdin, seconds)
                status, out, _ = sandbox.run(code, stdin, seconds)
                wrong.append(status != "ok" or not grade(task_id, stdin, ref_out, out))
            defective = any(wrong)
            entry["mutants"][defect] = {
                "test_verdict": result["verdict"],
                "defective": defective,
                "missed": defective and result["verdict"] == "accepted",
                "stress_fail_share": round(sum(wrong) / len(wrong), 3),
            }
            report["by_defect"][defect]["defective"] += defective
            report["by_defect"][defect]["missed"] += entry["mutants"][defect]["missed"]
        report["tasks"][task_id] = entry
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet", help="open-r1/codeforces default/test parquet")
    parser.add_argument("out")
    args = parser.parse_args()
    result = evaluate(args.parquet)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["by_defect"]))
    for task_id, entry in result["tasks"].items():
        print(
            task_id,
            entry["tests"],
            entry["reference"],
            {
                k: (v["test_verdict"], v["defective"], v["missed"])
                for k, v in entry["mutants"].items()
            },
        )
