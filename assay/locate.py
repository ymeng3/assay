"""Locate: merge the runs of a task into a prefix tree and rank the states where passing and failing runs part (Section 3.2)."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import sqrt
from typing import Dict, List, NamedTuple, Optional


class Step(NamedTuple):
    action: str
    observation: str


@dataclass
class Run:
    """One trajectory of the current harness on one task."""
    run_id: str
    task: str
    steps: List[Step]
    passed: bool


@dataclass
class Node:
    """A state: the executed prefix that leads to it, with the runs that go through it."""
    depth: int
    passed: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)
    children: Dict[tuple, "Node"] = field(default_factory=dict)


@dataclass
class Case:
    """A failing run and the passing run of the same task that shares the longest prefix with it."""
    task: str
    failing: Run
    passing: Optional[Run]
    fork_depth: int
    priority: float


def priority(n_pass, n_fail, lam=0.25, kappa=0.5):
    """Equation (3): success from the state has posterior Beta(1 + passes, 1 + failures)."""
    a, b = 1 + n_pass, 1 + n_fail
    mean = a / (a + b)
    sd = sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
    return (mean - 1) ** 2 / (mean * (1 - mean) + lam) + kappa * sd


def step_key(step):
    """Two steps are the same if the action and the first 200 characters of the observation match."""
    return " ".join(step.action.split()), step.observation[:200]


def build_tree(runs):
    """One prefix tree per task: {task: root node}."""
    roots = {}
    for run in runs:
        node = roots.setdefault(run.task, Node(0))
        for depth in range(len(run.steps) + 1):
            (node.passed if run.passed else node.failed).append(run.run_id)
            if depth < len(run.steps):
                node = node.children.setdefault(step_key(run.steps[depth]), Node(depth + 1))
    return roots


def shared_steps(a, b):
    n = 0
    for x, y in zip(a.steps, b.steps):
        if step_key(x) != step_key(y):
            break
        n += 1
    return n


def find_cases(runs, top=20, max_per_task=2):
    """The states to write edits for, highest priority first."""
    roots, by_task = build_tree(runs), defaultdict(list)
    for run in runs:
        by_task[run.task].append(run)
    cases = []
    for task, group in by_task.items():
        passing = [r for r in group if r.passed]
        for run in (r for r in group if not r.passed):
            node = roots[task]
            if passing:
                mate = max(passing, key=lambda p: shared_steps(run, p))
                fork = shared_steps(run, mate)
                for step in run.steps[:fork]:
                    node = node.children[step_key(step)]
                score = priority(len(node.passed), len(node.failed))
            else:  # no passing run to compare with: half the priority
                mate, fork, score = None, 0, 0.5 * priority(0, len(node.failed))
            cases.append(Case(task, run, mate, fork, score))
    cases.sort(key=lambda c: (-c.priority, c.task, c.failing.run_id))
    kept, used = [], Counter()
    for case in cases:
        if len(kept) < top and used[case.task] < max_per_task:
            used[case.task] += 1
            kept.append(case)
    return kept
