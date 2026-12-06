"""Task-recommendation baselines on synthetic users (no real attempts exist before the pilot).

A synthetic user has a skill (in rating points) per topic, one topic is weak. Solving follows an
Elo curve; practice raises a topic skill most when the task is neither trivial nor hopeless. That
learning curve is an assumption, so the learning gain is only a direction; the checks that do not
depend on it (profile finds the weak topic, no repeats, no held-out tasks, difficulty zone) are
the reliable part.
"""

import argparse
import json
import random
from pathlib import Path

from algomind.data import TOPICS
from algomind.tags import load

PRACTICE = 12
DIAGNOSTIC_RATING = 1200
WEAK_OFFSET = -300


def solve_probability(skill, rating):
    return 1 / (1 + 10 ** ((rating - skill) / 400))


def make_user(rng):
    level = rng.gauss(1400, 200)
    skills = {t: level + rng.gauss(0, 60) for t in TOPICS}
    weak = rng.choice(TOPICS)
    skills[weak] += WEAK_OFFSET
    return {"skills": skills, "weak": weak}


def attempt(user, task, rng, log):
    """Solve with Elo probability; practice raises every topic of the task, most at p = 0.5."""
    topics = [t for t in task["labels"] if t in TOPICS]
    p = solve_probability(min(user["skills"][t] for t in topics), task["rating"])
    solved = rng.random() < p
    for t in topics:
        user["skills"][t] += 15 * 4 * p * (1 - p)
    for t in topics:
        log[t][0] += solved
        log[t][1] += 1
    return solved, p


def weakest(log):
    """Weakest topic by smoothed success rate; ties go to the topic tried least."""
    return min(TOPICS, key=lambda t: ((log[t][0] + 1) / (log[t][1] + 2), log[t][1]))


def pick_fixed(pool, state):
    """Same list for everybody: tasks by rating, topics in turn."""
    topic = TOPICS[state["step"] % len(TOPICS)]
    for task in pool:
        if topic in task["labels"] and task["id"] not in state["seen"]:
            return task
    return None


def pick_random(pool, state):
    options = [t for t in pool if t["id"] not in state["seen"]]
    return state["rng"].choice(options)


def pick_rule(pool, state):
    """Weakest topic of the profile, rating one step above the estimated level."""
    topic, target = weakest(state["log"]), state["level"] + 100
    options = [t for t in pool if topic in t["labels"] and t["id"] not in state["seen"]]
    return min(options, key=lambda t: abs(t["rating"] - target))


STRATEGIES = {"fixed": pick_fixed, "random": pick_random, "weak_topic_zone": pick_rule}


def simulate(pool, strategy, users=300, seed=0):
    rng = random.Random(seed)
    stats = {
        "found_after_diagnostic": 0,
        "found_after_practice": 0,
        "weak_share": 0.0,
        "in_zone": 0.0,
        "mean_p": 0.0,
        "weak_gain": 0.0,
        "repeats": 0,
        "leaks": 0,
    }
    ids = {t["id"] for t in pool}
    for _ in range(users):
        user = make_user(rng)
        start = user["skills"][user["weak"]]
        log = {t: [0, 0] for t in TOPICS}
        state = {
            "seen": set(),
            "rng": random.Random(rng.random()),
            "log": log,
            "level": 1200.0,
            "step": 0,
        }
        for topic in TOPICS:
            easy = [t for t in pool if topic in t["labels"]]
            for task in sorted(easy, key=lambda t: abs(t["rating"] - DIAGNOSTIC_RATING))[:2]:
                solved, p = attempt(user, task, rng, log)
                state["seen"].add(task["id"])
                state["level"] += 25 * (solved - p)
        stats["found_after_diagnostic"] += weakest(log) == user["weak"]
        in_weak = in_zone = prob = 0
        for step in range(PRACTICE):
            state["step"] = step
            task = STRATEGIES[strategy](pool, state)
            stats["repeats"] += task["id"] in state["seen"]
            stats["leaks"] += task["id"] not in ids
            topics = [t for t in task["labels"] if t in TOPICS]
            solved, p = attempt(user, task, rng, log)
            state["seen"].add(task["id"])
            state["level"] += 25 * (solved - p)
            in_weak += user["weak"] in topics
            in_zone += 0.3 <= p <= 0.8
            prob += p
        stats["found_after_practice"] += weakest(log) == user["weak"]
        stats["weak_share"] += in_weak / PRACTICE
        stats["in_zone"] += in_zone / PRACTICE
        stats["mean_p"] += prob / PRACTICE
        stats["weak_gain"] += user["skills"][user["weak"]] - start
    return {
        k: (round(v / users, 3) if isinstance(v, float) or k.startswith("found") else v)
        for k, v in stats.items()
    } | {"users": users}


def pool_from(rows):
    """Tasks with a rating and a pilot topic; golden and holdout are separate splits."""
    pool = [r for r in rows if r["rating"] and any(t in TOPICS for t in r["labels"])]
    return sorted(pool, key=lambda r: (r["rating"], r["id"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir")
    parser.add_argument("out")
    args = parser.parse_args()
    held_out = {
        r["id"]
        for name in ("golden", "holdout")
        for r in load(Path(args.data_dir) / f"{name}.jsonl")
    }
    pool = pool_from(load(Path(args.data_dir) / "tags_eval.jsonl"))
    assert not held_out & {t["id"] for t in pool}
    report = {s: simulate(pool, s) for s in STRATEGIES}
    report["pool_size"] = len(pool)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    for name, row in report.items():
        print(name, row)
