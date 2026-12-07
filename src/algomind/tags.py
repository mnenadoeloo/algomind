"""Topic (multi-label) classifiers for stage 2: keyword rules and TF-IDF + LR, with metrics."""

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

from algomind.data import TOPICS

RULES = {
    "sortings": r"\bsort",
    "two pointers": r"two pointers|subarray|subsegment|consecutive",
    "graphs": r"\bgraph|vertex|vertices|\bedges?\b|\btree\b",
    "dp": r"dynamic programming|\bnumber of ways|\bminimum cost|\bmaximum (?:sum|total)",
}


def rules_predict(rows):
    return [[t for t in TOPICS if re.search(RULES[t], r["text"].lower())] for r in rows]


def fit_lr(rows):
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        OneVsRestClassifier(LogisticRegression(class_weight="balanced", max_iter=1000)),
    )
    model.fit([r["text"] for r in rows], [[int(t in r["labels"]) for t in TOPICS] for r in rows])
    return model


def lr_predict(model, rows):
    flags = model.predict([r["text"] for r in rows])
    return [[t for t, f in zip(TOPICS, row, strict=True) if f] for row in flags]


RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "topics",
        "schema": {
            "type": "array",
            "items": {"type": "string", "enum": TOPICS},
        },
    },
}

PROMPTS = {
    "v1": (
        "You classify competitive programming problems. Allowed topics: {topics}. "
        "Pick every topic that the intended solution relies on. "
        'Answer with a JSON list of topics only, for example ["dp"] or [].\n\nProblem:\n{text}'
    ),
    "v3": (
        "You classify competitive programming problems. Allowed topics: {topics}. "
        "Pick a topic only if the intended solution is built on it; do not guess from the story "
        "(a permutation, a subarray or a game alone is not a topic). Trees without other graph "
        "algorithms are not graphs. "
        'Answer with a JSON list of topics only, for example ["dp"] or [].\n\n'
        "{examples}Problem:\n{text}"
    ),
    "v4": (
        "You classify competitive programming problems. Allowed topics: {topics}. "
        "Pick a topic only if the intended solution is built on it; do not guess from the story "
        "(a permutation, a subarray or a game alone is not a topic). Trees without other graph "
        "algorithms are not graphs. Sorting used only as a preliminary step is not sortings; "
        "a single scan or checking every window is not two pointers. "
        'Answer with a JSON list of topics only, for example ["dp"] or [].\n\n'
        "{examples}Problem:\n{text}"
    ),
    "v2": (
        "You classify competitive programming problems. Allowed topics: {topics}. "
        "Most problems belong to none of them: then answer []. "
        "Name a topic only if it is the main idea of the intended solution, "
        "not just one possible technique. "
        'Answer with a JSON list of topics only, for example ["dp"] or [].\n\nProblem:\n{text}'
    ),
}


FEW_SHOT = {
    "v3": ["1165/B", "1211/D", "1036/D", "1082/B", "1167/C", "1311/E", "1245/C", "1598/B"],
}
FEW_SHOT["v4"] = [*FEW_SHOT["v3"], "1165/D", "1509/C", "1879/A", "946/C", "774/J"]
FEW_SHOT_IDS = sorted({i for ids in FEW_SHOT.values() for i in ids})


def few_shot_block(rows, editorial=False, chars=500, version="v3"):
    """Render the examples with their topics as answers; rows must contain FEW_SHOT_IDS."""
    by_id = {r["id"]: r for r in rows}
    parts = []
    for i in FEW_SHOT[version]:
        r = by_id[i]
        text = r["text"][:chars]
        if editorial and r.get("editorial"):
            text += "\nEditorial: " + r["editorial"][:chars]
        parts.append(f"Example problem:\n{text}\nAnswer: {json.dumps(r['labels'])}\n\n")
    return "".join(parts)


def parse_topics(reply):
    reply = reply.rsplit("</think>", 1)[-1]
    match = re.search(r"\[.*?\]", reply, re.S)
    try:
        found = json.loads(match.group()) if match else []
    except json.JSONDecodeError:
        found = []
    return [t for t in TOPICS if t in found]


def llm_predict(rows, chat, version="v1", max_tokens=64, workers=8, editorial=False, examples=""):
    """chat(messages, **params) -> (text, tokens, finish_reason). A failed call gives []."""

    def one(row):
        text = row["text"]
        if editorial and row.get("editorial"):
            text += "\n\nEditorial (explanation of the intended solution):\n" + row["editorial"]
        prompt = PROMPTS[version].format(topics=", ".join(TOPICS), text=text, examples=examples)
        start = time.perf_counter()
        try:
            reply, used, finish = chat(
                [{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                response_format=RESPONSE_FORMAT,
            )
            error = None
        except OSError as exc:
            reply, used, finish, error = "", 0, None, repr(exc)
        return reply, used, finish, error, time.perf_counter() - start

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, rows))
    errors = [r[3] for r in results if r[3]]
    if rows and len(errors) == len(rows):
        raise RuntimeError(f"all {len(rows)} LLM calls failed, first: {errors[0]}")
    cut = [r[0] for r in results if r[2] == "length"]
    seconds = sorted(r[4] for r in results)
    cost = {
        "tokens": sum(r[1] for r in results),
        "errors": len(errors),
        "first_error": errors[0] if errors else None,
        "truncated": len(cut),
        "truncated_reply_tail": cut[0][-300:] if cut else None,
        "llm_extra": os.environ.get("LLM_EXTRA"),
        "latency_median_s": round(seconds[len(seconds) // 2], 2),
        "latency_p95_s": round(seconds[int(len(seconds) * 0.95)], 2),
    }
    return [parse_topics(r[0]) for r in results], cost


def score(rows, predicted):
    """Per-topic precision/recall/F1 plus micro and macro F1 over TOPICS."""
    y = [[int(t in r["labels"]) for t in TOPICS] for r in rows]
    p = [[int(t in pred) for t in TOPICS] for pred in predicted]
    out = {"n": len(rows)}
    for avg in ("micro", "macro"):
        out[f"{avg}_f1"] = round(
            precision_recall_fscore_support(y, p, average=avg, zero_division=0)[2], 3
        )
    prec, rec, f1, support = precision_recall_fscore_support(y, p, zero_division=0)
    out["topics"] = {
        t: {"precision": round(a, 3), "recall": round(b, 3), "f1": round(c, 3), "support": int(d)}
        for t, a, b, c, d in zip(TOPICS, prec, rec, f1, support, strict=True)
    }
    return out


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def main(data_dir, out, sets):
    data_dir = Path(data_dir)
    model = fit_lr(load(data_dir / "tags_fit.jsonl"))
    result = {}
    for name in sets:
        rows = load(data_dir / f"{name}.jsonl")
        result[name] = {
            "rules": score(rows, rules_predict(rows)),
            "tfidf_lr": score(rows, lr_predict(model, rows)),
        }
    Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for name, models in result.items():
        print(name, {m: (v["micro_f1"], v["macro_f1"]) for m, v in models.items()})


def main_llm(data_dir, out, limit, version, sets, max_tokens, editorial):
    """Run the LLM on golden and the first `limit` tags_eval rows; save scores and predictions."""
    from algomind import llm

    result, preds = {}, []
    examples = ""
    if version in FEW_SHOT:
        examples = few_shot_block(
            load(Path(data_dir) / "tags_fit.jsonl"), editorial, version=version
        )
    for name in sets:
        n = limit if name == "tags_eval" else None
        if n == 0:
            continue
        rows = load(Path(data_dir) / f"{name}.jsonl")[:n]
        assert not set(FEW_SHOT_IDS) & {r["id"] for r in rows}, "few-shot example in eval set"
        predicted, cost = llm_predict(
            rows, llm.chat, version, max_tokens, editorial=editorial, examples=examples
        )
        result[name] = {"llm": score(rows, predicted), "cost": cost, "prompt": version}
        result[name]["editorial_input"] = editorial
        for part, keep in (("with_editorial", True), ("without_editorial", False)):
            idx = [i for i, r in enumerate(rows) if bool(r.get("editorial")) == keep]
            result[name][part] = score([rows[i] for i in idx], [predicted[i] for i in idx])
        preds += [
            {
                "set": name,
                "id": r["id"],
                "true": r["labels"],
                "pred": p,
                "has_editorial": bool(r.get("editorial")),
            }
            for r, p in zip(rows, predicted, strict=True)
        ]
        print(name, result[name]["llm"]["macro_f1"], cost)
    out = Path(out)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    out.with_suffix(".preds.jsonl").write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir")
    parser.add_argument("out")
    parser.add_argument("--llm", action="store_true", help="run the LLM instead of the baselines")
    parser.add_argument(
        "--sets",
        default="golden,tags_eval",
        help="comma-separated; holdout only for the final run, after the configuration is frozen",
    )
    parser.add_argument("--editorial", action="store_true", help="add the editorial when present")
    parser.add_argument("--max-tokens", type=int, default=64, help="raise when reasoning is on")
    parser.add_argument("--prompt", choices=PROMPTS, default="v1")
    parser.add_argument("--limit", type=int, default=300, help="tags_eval rows for --llm")
    args = parser.parse_args()
    if args.llm:
        main_llm(
            args.data_dir,
            args.out,
            args.limit,
            args.prompt,
            args.sets.split(","),
            args.max_tokens,
            args.editorial,
        )
    else:
        main(args.data_dir, args.out, args.sets.split(","))
