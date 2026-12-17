"""Checks of the algorithm against values printed in the paper.  python tests/test_core.py  (or pytest)"""
import json
import os
import sys
from itertools import islice

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from assay import Run, Step, admission_test, coverage_value, find_cases, p_admit, p_local, priority, within_task_gain  # noqa: E402
from webshop.rules import first_firing, validate  # noqa: E402


def make(run_id, actions, passed, task="t"):
    return Run(run_id, task, [Step(a, a) for a in actions], passed)


def test_priorities_of_figure_3():
    shown = {(1, 3): 1.03, (1, 2): 0.83, (2, 2): 0.59, (3, 1): 0.32, (4, 0): 0.14}
    assert all(round(priority(*k), 2) == v for k, v in shown.items())


def test_case_is_where_the_runs_part():
    runs = [make("a", ["search", "open", "buy"], True), make("b", ["search", "next", "next"], False)]
    case, = find_cases(runs)
    assert (case.failing.run_id, case.passing.run_id, case.fork_depth) == ("b", "a", 1)
    assert case.priority == priority(1, 1)


def test_screen_scores():
    runs = [make("a", [], True), make("b", [], False)]
    assert within_task_gain({"b"}, runs) == 1 / 10 and within_task_gain({"a"}, runs) == 0
    assert abs(coverage_value({"a", "b"}, runs) - 0.3) < 1e-12


def test_probabilities():
    assert p_admit(0, 0) == 0.5 and p_admit(3, 0) == 0.9375 and p_admit(0, 3) == 0.0625
    assert p_local([2] * 8, [0] * 8) > 0.99 and abs(p_local([1] * 8, [1] * 8) - 0.5) < 0.02


def run_gate(pairs):
    stream = iter(pairs)
    return admission_test(lambda n: list(islice(stream, n)))


def test_gate():
    assert run_gate([(1, 0)] * 200)["admitted"] and run_gate([(1, 0)] * 200)["states"] <= 10
    assert not run_gate([(0, 1)] * 200)["admitted"]
    assert not run_gate([(1, 1)] * 200)["admitted"] and run_gate([(1, 1)] * 200)["states"] <= 20
    assert not run_gate([(1, 0)] * 3)["admitted"]  # fewer than four states


def test_reported_rules():
    """The first rule opens a listed product when the agent is about to page on."""
    with open(os.path.join(ROOT, "webshop", "reported_rules.json"), encoding="utf-8") as f:
        rules = json.load(f)
    for rule in rules:
        validate(rule)
    page = "Page 1 (Total results: 50) [SEP] B000000001 [SEP] Blue Rug\nClickables: ['back to search', 'next >', 'b000000001']\nSearch bar available: False"
    steps = [{"k": 0, "action": "search[blue rug]", "out": page[:200], "page": "start"},
             {"k": 1, "action": "click[next >]", "out": "", "page": page}]
    fired, errors = first_firing(rules[0], {"instruction": "Find me a blue rug", "steps": steps}, 15)
    assert errors == 0 and (fired["step"], fired["action"]) == (1, "click[b000000001]")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
