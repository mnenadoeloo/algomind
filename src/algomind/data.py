"""Preprocessing and fixed splits for stage 2 (see docs/ml_system_design_doc.md, п. 2.1).

Splits are deterministic: families are ordered by a seeded hash, so the result does not depend on
row order and needs no stored id files.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

TOPICS = ["sortings", "two pointers", "graphs", "dp"]
SEED = "algomind-hw3"
GOLDEN, HOLDOUT = 100, 50
MAX_CHARS = 4000
FIT_SHARE = 0.8


def clean(text):
    return " ".join((text or "").split())[:MAX_CHARS]


def families(rows):
    """Group rows that share a contest or an alias; translations and variants stay together."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        for other in (f"contest:{r['contest_id']}", *(r["aliases"] or [])):
            parent[find(r["id"])] = find(other)
    groups = {}
    for r in rows:
        groups.setdefault(find(r["id"]), []).append(r)
    return [sorted(g, key=lambda r: r["id"]) for g in groups.values()]


def _order(group):
    return hashlib.sha256(f"{SEED}|{min(r['id'] for r in group)}".encode()).hexdigest()


def prepare(row):
    return {
        "id": row["id"],
        "contest_id": row["contest_id"],
        "rating": row["rating"],
        "text": clean(row["description"]),
        "editorial": clean(row.get("editorial")),
        "tags": list(row["tags"] or []),
        "labels": [t for t in TOPICS if t in (row["tags"] or [])],
    }


def split_eval(test_rows):
    """Golden set and holdout from default/test; whole families only, so sizes are approximate."""
    golden, holdout = [], []
    for group in sorted(families(test_rows), key=_order):
        if len(golden) < GOLDEN:
            golden += group
        elif len(holdout) < HOLDOUT:
            holdout += group
    return [prepare(r) for r in golden], [prepare(r) for r in holdout]


def split_tags(train_rows):
    """Tag-classifier fit/eval from default/train: contests before 2024, labelled, by family."""
    usable = [r for r in train_rows if r["contest_start_year"] < 2024 and r["tags"]]
    groups = sorted(families(usable), key=_order)
    cut = int(len(groups) * FIT_SHARE)

    def flat(gs):
        return [prepare(r) for g in gs for r in g]

    return flat(groups[:cut]), flat(groups[cut:])


def main(test_parquet, out):
    import pyarrow.parquet as pq

    sys.path.insert(0, str(Path(__file__).parents[2] / "eda"))
    import train as eda_train

    columns = [*eda_train.COLUMNS, "editorial"]
    test_rows = pq.read_table(test_parquet, columns=columns).to_pylist()
    parts = dict(zip(("golden", "holdout"), split_eval(test_rows), strict=True))
    parts |= dict(
        zip(("tags_fit", "tags_eval"), split_tags(eda_train.fetch_train(columns)), strict=True)
    )
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in parts.items():
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
        print(name, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("test_parquet")
    parser.add_argument("out", type=Path)
    main(parser.parse_args().test_parquet, parser.parse_args().out)
