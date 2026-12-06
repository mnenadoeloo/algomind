"""Per-topic yes/no scores from the LLM (via logprobs) and from TF-IDF + LR, with thresholds tuned
on a dev slice of train that no evaluation set shares (see docs п. 2.3)."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from algomind import llm
from algomind.data import TOPICS
from algomind.tags import fit_lr, load, score

DEV = 600
GRID = [i / 50 for i in range(1, 50)]
WEIGHTS = [0, 0.25, 0.5, 0.75, 1]
DESCRIPTION = {
    "sortings": "sorting (sorting the data is the key step)",
    "two pointers": "two pointers or sliding window",
    "graphs": "graph algorithms (BFS, DFS, shortest paths, trees, connectivity)",
    "dp": "dynamic programming",
}
QUESTION = (
    "Problem:\n{text}\n\nIs {topic} the main idea of the intended solution? "
    "Answer with one word, yes or no."
)


def llm_scores(rows, workers=8):
    """Return one {topic: P(yes)} dict per row; a missing score counts as 0.5 and is reported."""
    jobs = [(r, t) for r in rows for t in TOPICS]

    def ask(job):
        row, topic = job
        question = QUESTION.format(topic=DESCRIPTION[topic], text=row["text"])
        for _ in range(4):
            p = llm.yes_probability([{"role": "user", "content": question}])
            if p is not None:
                return p
        return None

    with ThreadPoolExecutor(workers) as pool:
        raw = list(pool.map(ask, jobs))
    flat = [0.5 if p is None else p for p in raw]
    missing = sum(p is None for p in raw)
    if missing:
        print(f"  no score for {missing} of {len(raw)} questions (counted as 0.5)", flush=True)
    n = len(TOPICS)
    return [dict(zip(TOPICS, flat[i : i + n], strict=True)) for i in range(0, len(flat), n)]


def lr_scores(model, rows):
    probs = model.predict_proba([r["text"] for r in rows])
    return [dict(zip(TOPICS, p, strict=True)) for p in probs]


def score_sets(data_dir, out):
    data_dir = Path(data_dir)
    fit = load(data_dir / "tags_fit.jsonl")
    model = fit_lr(fit[DEV:])
    sets = {"dev": fit[:DEV]} | {
        n: load(data_dir / f"{n}.jsonl") for n in ("golden", "tags_eval", "holdout")
    }
    with open(out, "w") as f:
        for name, rows in sets.items():
            for r, a, b in zip(rows, llm_scores(rows), lr_scores(model, rows), strict=True):
                f.write(
                    json.dumps(
                        {"set": name, "id": r["id"], "labels": r["labels"], "llm": a, "lr": b}
                    )
                    + "\n"
                )
            print(name, len(rows), flush=True)


def f1(rows, topic, p, threshold):
    tp = sum(topic in r["labels"] and p(r) >= threshold for r in rows)
    fp = sum(topic not in r["labels"] and p(r) >= threshold for r in rows)
    fn = sum(topic in r["labels"] and p(r) < threshold for r in rows)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def tune(dev, topic, p):
    return max(GRID, key=lambda t: f1(dev, topic, p, t))


def predict(rows, thresholds, weight):
    return [
        [t for t in TOPICS if weight * r["llm"][t] + (1 - weight) * r["lr"][t] >= thresholds[t]]
        for r in rows
    ]


def evaluate(scores_path, out):
    rows = [json.loads(line) for line in Path(scores_path).read_text().splitlines()]
    by_set = {}
    for r in rows:
        by_set.setdefault(r["set"], []).append(r)
    dev = by_set.pop("dev")
    result = {}
    for weight in WEIGHTS:
        thresholds = {
            t: tune(dev, t, lambda r, t=t, w=weight: w * r["llm"][t] + (1 - w) * r["lr"][t])
            for t in TOPICS
        }
        result[weight] = {
            "thresholds": thresholds,
            "dev": score(dev, predict(dev, thresholds, weight)),
        } | {name: score(sub, predict(sub, thresholds, weight)) for name, sub in by_set.items()}
    Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("llm_weight  dev(in-sample)  golden  tags_eval  holdout   (macro F1)")
    for weight, res in result.items():
        print(weight, *(res[n]["macro_f1"] for n in ("dev", "golden", "tags_eval", "holdout")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["score", "eval"])
    parser.add_argument("src")
    parser.add_argument("out")
    args = parser.parse_args()
    (score_sets if args.command == "score" else evaluate)(args.src, args.out)
