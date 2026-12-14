from algomind import recs

POOL = [
    {"id": f"{i}/A", "rating": 800 + 50 * (i % 20), "labels": [recs.TOPICS[i % 4]]}
    for i in range(400)
]


def test_solve_probability_falls_with_rating():
    assert recs.solve_probability(1400, 1000) > recs.solve_probability(1400, 1800)
    assert recs.solve_probability(1400, 1400) == 0.5


def test_weakest_topic_uses_smoothed_rate():
    log = {t: [3, 4] for t in recs.TOPICS} | {"dp": [0, 4]}
    assert recs.weakest(log) == "dp"
    assert recs.weakest({t: [0, 0] for t in recs.TOPICS}) in recs.TOPICS


def test_strategies_never_repeat_or_leave_the_pool():
    for name in recs.STRATEGIES:
        result = recs.simulate(POOL, name, users=20)
        assert result["repeats"] == 0 and result["leaks"] == 0


def test_rule_targets_the_weak_topic_more_than_fixed_list():
    rule = recs.simulate(POOL, "weak_topic_zone", users=60)
    fixed = recs.simulate(POOL, "fixed", users=60)
    assert rule["weak_share"] > fixed["weak_share"]
