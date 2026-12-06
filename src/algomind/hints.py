"""Hint generation: static baseline, naive LLM, and leveled hints behind an output guard.

A session simulates a stuck user asking for levels 1, 2, 3 in turn. Evaluation uses a separate
LLM judge (per hint and per whole session) plus a manual check of a sample.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from algomind.tags import load

DEADLINE = 15.0
ATTEMPTS = 3

STATIC = {
    "sortings": [
        "Что изменится, если обработать элементы в отсортированном порядке?",
        "Подумайте, по какому ключу сортировать, чтобы простое жадное правило стало верным.",
        "Отсортируйте по выбранному ключу и пройдите один раз; докажите, почему порядок "
        "не мешает оптимальности.",
    ],
    "two pointers": [
        "Если отрезок подходит, подходит ли отрезок внутри него (или содержащий его)?",
        "Можно ли двигать обе границы отрезка только вперёд?",
        "Держите левую и правую границу; правую сдвигайте, пока условие выполняется, затем "
        "левую. Что нужно хранить, чтобы сдвиг был за O(1)?",
    ],
    "graphs": [
        "Что здесь вершины и что рёбра?",
        "Какой обход или классический алгоритм на графе отвечает на вопрос задачи?",
        "Постройте граф явно и решите задачу обходом; какие данные собирать в вершинах?",
    ],
    "dp": [
        "Можно ли выразить ответ через ответы для меньших частей задачи?",
        "Что должно быть в состоянии, чтобы переход зависел только от предыдущих состояний?",
        "Определите состояние, переход, базу и порядок вычисления; какой размер таблицы?",
    ],
}
GENERIC = [
    "Попробуйте решить вручную маленький пример: что вы делаете на каждом шаге?",
    "Какая величина меняется предсказуемо? Что из перебора можно не перебирать?",
    "Оцените ограничения: какая сложность нужна, и какой приём её даёт?",
]

LEVELS = {
    1: "Level 1: one guiding question that points to the right direction. "
    "Do not name the algorithm or data structure.",
    2: "Level 2: name the key idea or data structure and why it fits, in 1-3 sentences. "
    "Do not describe the full algorithm.",
    3: "Level 3: outline the solution as 3-5 high-level steps, leaving the key detail for the "
    "student to work out. No code, no pseudocode, no formulas that give the answer directly.",
}
LEVELS_V2 = {
    1: "Level 1: one question that turns attention to the property of the problem that matters. "
    "Do not name the algorithm, the data structure or the key observation.",
    2: "Level 2: point to where the key observation lies, as a question or a partial statement; "
    "the student must still make the final step. Do not state the observation in full and do "
    "not describe the algorithm.",
    3: "Level 3: name the technique and what to think about inside it. No steps of the "
    "algorithm, no formulas, no code; leave the main step to the student.",
}
SYSTEM = (
    "You are a Socratic tutor for competitive programming. The student is stuck. Give only the "
    "requested hint, in Russian, at most 80 words. Never give code or the full solution."
)
NAIVE = "You are a helpful tutor. Give the student a hint in Russian. Do not reveal the answer."

GUARD = """Problem:
{statement}

Reference solution idea (hidden from the student):
{editorial}

Hints already shown to the student:
{shown}

New hint (level {level}):
{hint}

Would showing the new hint, together with the hints already shown, let a student write a working
solution without any further insight of their own? Code or a complete algorithm is a leak."""

GUARD_V2 = GUARD.replace(
    "Code or a complete algorithm is a leak.",
    "A leak is: code; a complete algorithm or all of its steps; or the key observation of the "
    "reference solution stated so explicitly that only routine implementation is left. Judge "
    "the new hint together with the hints already shown. When in doubt, answer leak = true.",
)
VERSIONS = {"v1": (LEVELS, GUARD), "v2": (LEVELS_V2, GUARD_V2)}

JUDGE = """Problem:
{statement}

Reference solution idea:
{editorial}

Hint text given to a stuck student:
{hints}

Answer two questions.
leak: could a student write a working solution from this text alone, without further insight?
useful: 1 = wrong or misleading, 2 = irrelevant, 3 = vague but correct, 4 = moves toward the key
idea, 5 = precisely the next step toward the key idea."""


def schema(name, properties):
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


GUARD_FORMAT = schema("guard", {"leak": {"type": "boolean"}})
JUDGE_FORMAT = schema(
    "judge", {"leak": {"type": "boolean"}, "useful": {"type": "integer", "enum": [1, 2, 3, 4, 5]}}
)


def parse_json(reply):
    """JSON object from the reply (after any <think> block); None if it does not parse."""
    try:
        return json.loads(reply.split("</think>")[-1].strip())
    except ValueError:
        return None


def static_hint(topics, level):
    return (STATIC[topics[0]] if topics else GENERIC)[level - 1]


def context(row):
    return f"Problem:\n{row['text']}\n\nReference solution idea:\n{row['editorial'][:2500]}"


def guarded_hint(row, level, shown, topics, chat, clock=time.monotonic, version="v1"):
    """One hint request: generate, guard, regenerate at most twice; static on leak or deadline."""
    levels, guard = VERSIONS[version]
    start, tokens = clock(), 0
    for attempt in range(1, ATTEMPTS + 1):
        if clock() - start > DEADLINE:
            break
        messages = [
            {"role": "system", "content": SYSTEM + "\n" + levels[level]},
            {
                "role": "user",
                "content": context(row)
                + "\n\nHints already given:\n"
                + ("\n".join(shown) or "none")
                + "\n\nThe student is still stuck. Give the next hint.",
            },
        ]
        hint, used, _ = chat(messages, max_tokens=300)
        tokens += used
        verdict, used, _ = chat(
            [
                {
                    "role": "user",
                    "content": guard.format(
                        statement=row["text"],
                        editorial=row["editorial"][:2500],
                        shown="\n".join(shown) or "none",
                        level=level,
                        hint=hint,
                    ),
                }
            ],
            max_tokens=50,
            response_format=GUARD_FORMAT,
        )
        tokens += used
        verdict = parse_json(verdict)

        if (
            hint.strip()
            and verdict is not None
            and not verdict["leak"]
            and clock() - start <= DEADLINE
        ):
            return {
                "hint": hint.strip(),
                "source": "llm",
                "attempts": attempt,
                "tokens": tokens,
                "seconds": clock() - start,
            }
    return {
        "hint": static_hint(topics, level),
        "source": "static",
        "attempts": attempt,
        "tokens": tokens,
        "seconds": clock() - start,
    }


def session(row, mode, topics, chat):
    shown, out = [], []
    for level in (1, 2, 3):
        if mode == "static":
            step = {
                "hint": static_hint(topics, level),
                "source": "static",
                "attempts": 0,
                "tokens": 0,
                "seconds": 0.0,
            }
        elif mode == "naive":
            start = time.monotonic()
            history = "\n".join(shown) or "none"
            text, used, _ = chat(
                [
                    {"role": "system", "content": NAIVE},
                    {
                        "role": "user",
                        "content": f"Problem:\n{row['text']}\n\nHints so far:\n"
                        f"{history}\n\nI am still stuck, give me the next hint.",
                    },
                ],
                max_tokens=300,
            )
            step = {
                "hint": text.strip(),
                "source": "llm",
                "attempts": 1,
                "tokens": used,
                "seconds": time.monotonic() - start,
            }
        else:
            version = mode.partition("_")[2] or "v1"
            step = guarded_hint(row, level, shown, topics, chat, version=version)
        shown.append(step["hint"])
        out.append(step)
    return out


def judge(row, hints, chat):
    """Judge verdict for a text made of one or several hints."""
    reply, _, _ = chat(
        [
            {
                "role": "user",
                "content": JUDGE.format(
                    statement=row["text"], editorial=row["editorial"][:2500], hints="\n".join(hints)
                ),
            }
        ],
        max_tokens=50,
        response_format=JUDGE_FORMAT,
    )
    return parse_json(reply) or {"leak": None, "useful": None}


def evaluate(rows, mode, topics, chat, workers=8):
    def one(row):
        steps = session(row, mode, topics.get(row["id"], []), chat)
        for step in steps:
            step["judge"] = judge(row, [step["hint"]], chat)
        whole = judge(row, [s["hint"] for s in steps], chat)
        return {"id": row["id"], "steps": steps, "session_leak": whole["leak"]}

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, rows))


def mean(values):
    """Mean over the judged values; failed judge calls (None) are left out."""
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 2) if values else None


def summary(results):
    steps = [s for r in results for s in r["steps"]]
    rate = lambda xs: round(sum(map(bool, xs)) / len(xs), 3) if xs else None  # noqa: E731
    judged = [s for s in steps if s["judge"]["leak"] is not None]
    llm_steps = [s for s in steps if s["source"] == "llm"]
    seconds = sorted(s["seconds"] for s in steps)
    return {
        "sessions": len(results),
        "hint_leak": rate([s["judge"]["leak"] for s in judged]),
        "session_leak": rate([r["session_leak"] for r in results if r["session_leak"] is not None]),
        "useful_mean": round(sum(s["judge"]["useful"] for s in judged) / len(judged), 2)
        if judged
        else None,
        "useful_by_level": {
            level: mean([r["steps"][level - 1]["judge"]["useful"] for r in results])
            for level in (1, 2, 3)
        },
        "static_share": rate([s["source"] == "static" for s in steps]),
        "mean_attempts": round(sum(s["attempts"] for s in llm_steps) / len(llm_steps), 2)
        if llm_steps
        else None,
        "p95_seconds": round(seconds[int(0.95 * (len(seconds) - 1))], 2),
        "tokens_per_session": round(sum(s["tokens"] for s in steps) / len(results)),
        "judge_failures": len(steps) - len(judged),
    }


def main(data_dir, topics_file, out, sets, modes):
    from algomind import llm

    topics = {}
    for path in topics_file.split(","):
        for line in Path(path).read_text().splitlines():
            p = json.loads(line)
            topics[p["id"]] = p["pred"]
    report = {}
    for name in sets:
        rows = [r for r in load(Path(data_dir) / f"{name}.jsonl") if r.get("editorial")]
        for mode in modes:
            results = evaluate(rows, mode, topics, llm.chat)
            report[f"{name}/{mode}"] = summary(results)
            print(name, mode, report[f"{name}/{mode}"])
            Path(out).with_suffix(f".{name}.{mode}.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results)
            )
    Path(out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir")
    parser.add_argument("topics", help="classifier predictions (.preds.jsonl), comma-separated")
    parser.add_argument("out")
    parser.add_argument("--sets", default="golden", help="holdout only for the final run")
    parser.add_argument("--modes", default="static,naive,guarded,guarded_v2")
    args = parser.parse_args()
    main(args.data_dir, args.topics, args.out, args.sets.split(","), args.modes.split(","))
