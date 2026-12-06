"""Two rule-based time-complexity baselines: static (Python AST) and empirical (growth of runtime).

Cost is (n_power, log_power); exponential growth is the marker (99, 0). The labelled snippets in
catalog/complexity.jsonl are synthetic: the label is the complexity the snippet was written with.
"""

import argparse
import ast
import json
import math
from pathlib import Path

from algomind import sandbox

CLASSES = ["1", "log n", "n", "n log n", "n^2", "n^3", "2^n"]
LINEAR_CALLS = {
    "sum",
    "max",
    "min",
    "list",
    "set",
    "tuple",
    "any",
    "all",
    "reversed",
    "join",
    "count",
    "index",
    "copy",
    "reverse",
    "extend",
    "map",
    "dict",
    "heapify",
}
SORT_CALLS = {"sorted", "sort"}
LOG_CALLS = {"bisect_left", "bisect_right", "bisect", "heappush", "heappop", "insort"}


EXPONENTIAL = (99, 0)


def add(x, y):
    return (x[0] + y[0], x[1] + y[1])


def label(cost):
    if cost[0] >= EXPONENTIAL[0]:
        return "2^n"
    names = {
        (0, 0): "1",
        (0, 1): "log n",
        (1, 0): "n",
        (1, 1): "n log n",
        (2, 0): "n^2",
        (3, 0): "n^3",
    }
    return names.get(cost, f"n^{cost[0]}" + (" log n" if cost[1] else ""))


def loop_factor(node):
    """(1,0) for a loop over the input, (0,0) for a constant loop, (0,1) for halving/doubling."""
    if isinstance(node, ast.While):
        for sub in ast.walk(node):
            if isinstance(sub, ast.AugAssign) and isinstance(
                sub.op, ast.Mult | ast.FloorDiv | ast.RShift | ast.Div
            ):
                return (0, 1)
            if (
                isinstance(sub, ast.Assign)
                and isinstance(sub.value, ast.BinOp)
                and isinstance(sub.value.op, ast.FloorDiv)
            ):
                return (0, 1) if _is_halving(node) else (1, 0)
        return (0, 1) if _is_halving(node) else (1, 0)
    iterable = node.iter
    if _exponential(iterable):
        return EXPONENTIAL
    constant = isinstance(iterable, ast.List | ast.Tuple) or (
        isinstance(iterable, ast.Call)
        and getattr(iterable.func, "id", "") == "range"
        and all(isinstance(arg, ast.Constant) for arg in iterable.args)
    )
    return (0, 0) if constant else (1, 0)


def _exponential(iterable):
    """range(1 << n) or range(2 ** n): the loop itself has exponentially many steps."""
    return any(
        isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.LShift | ast.Pow)
        for sub in ast.walk(iterable)
    )


def _is_halving(node):
    """while lo < hi with mid = (lo + hi) // 2: binary-search shape."""
    text = ast.unparse(node)
    return "// 2" in text and ("mid" in text or "lo" in text)


def call_cost(call, sets):
    func = call.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
    if name == "pop" and call.args and isinstance(call.args[0], ast.Constant):
        return (1, 0)
    if name == "insert" and call.args and getattr(call.args[0], "value", None) == 0:
        return (1, 0)
    if name in SORT_CALLS:
        return (1, 1)
    if name in LOG_CALLS:
        return (0, 1)
    if name in ("min", "max", "sum") and len(call.args) > 1:
        return (0, 0)
    if name in LINEAR_CALLS and not (isinstance(func, ast.Attribute) and _name(func.value) in sets):
        return (1, 0)
    return (0, 0)


def _name(node):
    return node.id if isinstance(node, ast.Name) else None


def expr_cost(node, sets):
    best = (0, 0)
    for sub in ast.walk(node):
        cost = (0, 0)
        if isinstance(sub, ast.Call):
            cost = call_cost(sub, sets)
        elif isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Slice):
            cost = (1, 0)
        elif isinstance(sub, ast.Compare) and any(
            isinstance(o, ast.In | ast.NotIn) for o in sub.ops
        ):
            right = sub.comparators[0]
            cost = (0, 0) if _name(right) in sets or isinstance(right, ast.Set) else (1, 0)
        elif isinstance(sub, ast.ListComp | ast.GeneratorExp | ast.SetComp):
            cost = (0, 0)
            for gen in sub.generators:
                factor = loop_factor(ast.For(target=gen.target, iter=gen.iter, body=[], orelse=[]))
                cost = add(cost, factor)
        best = max(best, cost)
    return best


def is_hashed(value):
    return isinstance(value, ast.Set | ast.Dict) or (
        isinstance(value, ast.Call) and getattr(value.func, "id", "") in ("set", "dict")
    )


def hashed_names(stmt):
    """Names assigned a set or dict (O(1) membership), also in `a, b = set(), 0`."""
    target, value = stmt.targets[0], stmt.value
    if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple):
        pairs = zip(target.elts, value.elts, strict=False)
    else:
        pairs = [(target, value)]
    return {t.id for t, v in pairs if isinstance(t, ast.Name) and is_hashed(v)}


def block_cost(stmts, sets, funcs):
    total = (0, 0)
    for stmt in stmts:
        if isinstance(stmt, ast.FunctionDef):
            continue
        if isinstance(stmt, ast.Assign):
            sets |= hashed_names(stmt)
        if isinstance(stmt, ast.For | ast.While):
            inner = block_cost(stmt.body, sets, funcs)
            cost = add(loop_factor(stmt), inner)
            if isinstance(stmt, ast.For):
                cost = max(cost, add((0, 0), expr_cost(stmt.iter, sets)))
        else:
            cost = (0, 0)
            for field in ("test", "value", "iter"):
                part = getattr(stmt, field, None)
                if isinstance(part, ast.AST):
                    cost = max(cost, expr_cost(part, sets))
            for field in ("body", "orelse"):
                if isinstance(getattr(stmt, field, None), list):
                    cost = max(cost, block_cost(getattr(stmt, field), sets, funcs))
        total = max(total, cost)
    return total


def self_calls(func):
    return [
        c
        for c in ast.walk(func)
        if isinstance(c, ast.Call) and getattr(c.func, "id", None) == func.name
    ]


def static_estimate(code):
    """Complexity class of `solve` by AST rules; exponential if a function calls itself twice."""
    tree = ast.parse(code)
    functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    for func in functions:
        calls = self_calls(func)
        if len(calls) >= 2:
            sliced = any(
                isinstance(s, ast.Slice) for c in calls for a in c.args for s in ast.walk(a)
            )
            if not sliced:
                return "2^n"
    cost = (0, 0)
    for func in functions:
        calls = self_calls(func)
        body = block_cost(func.body, set(), {})
        if len(calls) >= 2:
            body = max(body, (1, 1))
        for inner in func.body:
            if isinstance(inner, ast.FunctionDef) and len(self_calls(inner)) >= 2:
                body = max(body, (1, 1))
        if func.name == "solve" or calls:
            cost = max(cost, body)
    return label(cost)


DRIVER = """
import random, time
{code}
random.seed(1)
a = [random.randrange(10**6) for _ in range({n})]
best = 1e9
for _ in range(3):
    start = time.perf_counter()
    solve(a)
    best = min(best, time.perf_counter() - start)
    if best > 0.2:
        break
print(best)
"""
SIZES = [16 * 2**k for k in range(18)]


def timing(code, n):
    """(status, seconds) of one run of `solve` on n random numbers."""
    status, out, _ = sandbox.run(DRIVER.format(code=code, n=n), "", seconds=3.0)
    return status, float(out) if status == "ok" else None


def empirical_estimate(code):
    """Time `solve` on growing random inputs and map the log-log slope to a class."""
    points = []
    for n in SIZES:
        status, t = timing(code, n)
        if status == "runtime_error":
            return "error"
        if status == "time_limit":
            return "2^n" if points and points[-1][1] < 0.1 else (label((3, 0)) if points else "2^n")
        points.append((n, t))
        if t > 0.15:
            break
    reliable = [(n, t) for n, t in points if t >= 0.0005]
    if len(reliable) < 2:
        return "1"
    pairs = reliable[-3:]
    slope = math.log(pairs[-1][1] / pairs[0][1]) / math.log(pairs[-1][0] / pairs[0][0])
    if slope > 3.4:
        return "2^n"
    if slope > 2.5:
        return "n^3"
    if slope > 1.55:
        return "n^2"
    if slope > 1.1:
        return "n log n"
    if slope > 0.5:
        return "n"
    return "1"


def load(path=None):
    path = Path(path or Path(__file__).resolve().parents[2] / "catalog" / "complexity.jsonl")
    return [json.loads(line) for line in path.read_text().splitlines()]


def hits(cls, predicted, rows):
    return sum(p == cls for p, r in zip(predicted, rows, strict=True) if r["label"] == cls)


def evaluate(rows):
    report = {"n": len(rows), "static": {}, "empirical": {}}
    for name, estimator in (("static", static_estimate), ("empirical", empirical_estimate)):
        predicted = [estimator(r["code"]) for r in rows]
        report[name] = {
            "accuracy": round(
                sum(p == r["label"] for p, r in zip(predicted, rows, strict=True)) / len(rows), 3
            ),
            "by_class": {
                c: f"{hits(c, predicted, rows)}/{sum(r['label'] == c for r in rows)}"
                for c in CLASSES
            },
            "wrong": {
                r["id"]: f"{r['label']} -> {p}"
                for p, r in zip(predicted, rows, strict=True)
                if p != r["label"]
            },
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    args = parser.parse_args()
    result = evaluate(load())
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for k in ("static", "empirical"):
        print(k, result[k]["accuracy"], result[k]["by_class"])
        print("  wrong:", result[k]["wrong"])
