"""ASSAY on WebShop.

    python -m webshop.run --out runs/a                              one round: locate, propose, screen, test, admit
    python -m webshop.run --out runs/a --evaluate RULES.json        score a harness on the test goals ("none" = H0)

Every stage is saved under --out, so an interrupted run continues where it stopped."""
import argparse
import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from assay import Run, Step, admission_test, find_cases, p_local, select

from .agent import MAX_STEPS, play
from .propose import propose
from .rules import ACTS, blocked, first_firings

HERE = os.path.dirname(os.path.abspath(__file__))


class Search:
    def __init__(self, out, workers):
        self.out, self.workers, self.rollouts = out, workers, 0
        os.makedirs(out, exist_ok=True)

    def saved(self, name, make):
        """The content of <out>/<name>.json, made now if it does not exist yet."""
        path = os.path.join(self.out, name + ".json")
        if not os.path.exists(path):
            data = make()
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(path + ".tmp", path)
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def play_all(self, name, jobs):
        """Run episodes in parallel.  A job is a dict of arguments for play(); a crashed episode comes back as None."""
        def one(job):
            try:
                return play(**job)
            except Exception as e:
                print(f"  {name}: goal {job['goal']} crashed: {e}")
                return None
        with ThreadPoolExecutor(self.workers) as pool:
            episodes = self.saved(name, lambda: list(pool.map(one, jobs)))
        self.rollouts += len(episodes)
        return episodes

    def collect(self, name, goals, harness):
        """One run of the harness on each goal -> {run id: episode}."""
        episodes = self.play_all(name, [{"goal": g, "rules": harness} for g in goals])
        return {f"{name}:{e['goal']}": e for e in episodes if e}


def as_runs(episodes):
    return [Run(i, str(e["goal"]), [Step(s["action"], s["out"]) for s in e["steps"]], e["passed"]) for i, e in episodes.items()]


def firings(rule, episodes):
    """{run id: first firing} over logged episodes."""
    results = first_firings(rule, list(episodes.values()), MAX_STEPS)
    return {i: fired for i, (fired, _) in zip(episodes, results) if fired}


def arms(rule, episode, fired, harness):
    """The two continuations from the state where the rule first fires: (with the rule, without it)."""
    at = next(i for i, s in enumerate(episode["steps"]) if s["k"] == fired["step"])
    before, pending = [s["action"] for s in episode["steps"][:at]], episode["steps"][at]["action"]
    if rule["kind"] in ACTS:  # the rule acts on the pending action: force that step, then go on live
        forced = fired["action"] if rule["kind"] == "rewrite" else blocked(fired["note"])
        rules = harness if rule["kind"] == "block_once" else harness + [rule]
        on = {"prefix": before + [{"action": forced, "shown": pending}], "rules": rules, "used": {rule["name"]: 1}}
        off = {"prefix": before + [pending], "rules": harness}
    else:
        on, off = {"prefix": before, "rules": harness + [rule]}, {"prefix": before, "rules": harness}
    return {"goal": episode["goal"], **on}, {"goal": episode["goal"], **off}


def propose_all(search, name, cases, episodes):
    """-> {candidate id: rule}"""
    with ThreadPoolExecutor(12) as pool:
        found = search.saved(name, lambda: list(pool.map(lambda c: propose(c, episodes), cases)))
    return {f"{name}_c{i:02d}_{j}": rule for i, rules in enumerate(found, 1) for j, rule in enumerate(rules, 1)}


def screen(candidates, episodes, fired, always=3):
    """The candidates worth testing: select() for rules with a trigger, and at most three that are always on."""
    triggered = {c: (r["kind"], set(fired[c])) for c, r in candidates.items() if r["kind"] != "policy"}
    kept, notes = select(triggered, as_runs(episodes)), set()
    for c, rule in candidates.items():
        if rule["kind"] == "policy" and rule["note"].lower() not in notes and len(notes) < always:
            notes.add(rule["note"].lower())
            kept.append(c)
    return kept


def local_test(search, name, rule, fired, episodes, harness, first=10, states=20, reps=2):
    """Paired continuations at up to 20 logged states; stop after 10 if the mean effect is not positive.  -> (P, average gain, states)"""
    order = sorted(fired, key=lambda i: (i.split(":")[0], i.split(":")[1]))
    order = [order[j] for j in np.random.default_rng(0).permutation(len(order))[:states]]
    wins = {}
    for part, ids in (("a", order[:first]), ("b", order[first:])):
        jobs = [job for i in ids for job in arms(rule, episodes[i], fired[i], harness) for _ in range(reps)]
        results = search.play_all(f"{name}_{part}", jobs) if jobs else []
        for n, i in enumerate(ids):
            group = results[2 * reps * n:2 * reps * (n + 1)]
            if all(group):
                wins[i] = [sum(e["passed"] for e in group[:reps]), sum(e["passed"] for e in group[reps:])]
        if sum(on - off for on, off in wins.values()) <= 0:
            break
    if not wins:
        return 0.0, 0.0, 0
    by_goal = defaultdict(list)
    for i, (on, off) in wins.items():
        by_goal[episodes[i]["goal"]].append((on - off) / reps)
    on, off = zip(*wins.values())
    return p_local(on, off, reps), float(np.mean([np.mean(v) for v in by_goal.values()])), len(wins)


def gate(search, name, rule, held_out, harness, reserve):
    """The sequential test on held-out states; more goals are drawn from the reserve if too few states are left."""
    def queue(episodes):
        fired = firings(rule, episodes)
        key = {i: hashlib.sha256(f"assay|{episodes[i]['goal']}".encode()).hexdigest() for i in fired}
        return [arms(rule, episodes[i], fired[i], harness) for i in sorted(fired, key=key.get)]
    states, blocks, batch = queue(held_out), iter(reserve), [0]

    def next_pairs(n):
        while len(states) < n:
            block = next(blocks, None)
            if block is None:
                break
            states.extend(queue(block()))
        pairs = [states.pop(0) for _ in range(min(n, len(states)))]
        batch[0] += 1
        results = search.play_all(f"{name}_{batch[0]}", [job for pair in pairs for job in pair]) if pairs else []
        return [(a["passed"], b["passed"]) if a and b else (False, False) for a, b in zip(results[::2], results[1::2])]
    return admission_test(next_pairs)


def one_round(search, k, harness, goals):
    tag = f"r{k}"
    discovery, held_out = {}, []
    for s in (1, 2):
        discovery.update(search.collect(f"{tag}_discovery{s}", goals["discovery"], harness))
        held_out.append(search.collect(f"{tag}_validation{s}", goals["validation"], harness))
    runs = as_runs(discovery)
    results = defaultdict(set)
    for run in runs:
        results[run.task].add(run.passed)
    print(f"round {k}: H{k - 1} passes {sum(r.passed for r in runs)} of {len(runs)} discovery runs")

    candidates = propose_all(search, f"{tag}_propose", find_cases(runs), discovery)
    mixed = [r for r in runs if len(results[r.task]) == 2]  # goals that pass once and fail once
    candidates.update(propose_all(search, f"{tag}_propose_mixed", find_cases(mixed), discovery))
    fired = {c: firings(rule, discovery) for c, rule in candidates.items()}
    kept = screen(candidates, discovery, fired)
    print(f"  {len(candidates)} candidates, {len(kept)} kept by the screen")

    entered = []
    for c in kept:
        p, gain, n = local_test(search, f"{c}_local", candidates[c], fired[c], discovery, harness)
        print(f"  local test  {candidates[c]['name']}: P = {p:.3f}, gain {gain:+.2f}, {n} states")
        if p >= 0.9 and gain > 0 and n >= 4:
            entered.append((p, c))
    admitted = []
    reserve = [lambda i=i, g=g: search.collect(f"{tag}_reserve{i}", g, harness) for i, g in enumerate(goals["reserve"])]
    for _, c in sorted(entered, key=lambda x: (-x[0], x[1]))[:3]:
        result = gate(search, f"{c}_gate", candidates[c], held_out[0], harness, reserve)
        print(f"  admission   {candidates[c]['name']}: {'admitted' if result['admitted'] else 'rejected'}, P = {result['p']:.3f}, "
              f"{result['states']} states")
        if result["admitted"]:
            admitted.append((result["p"], candidates[c]))
    return harness + [rule for _, rule in sorted(admitted, key=lambda x: -x[0])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--workers", type=int, default=40, help="episodes run in parallel")
    ap.add_argument("--evaluate", default="", help='rules file to score on the test goals, or "none" for the starting harness')
    a = ap.parse_args()
    search = Search(a.out, a.workers)
    with open(os.path.join(HERE, "goals.json")) as f:
        goals = json.load(f)
    if a.evaluate:
        rules = []
        if a.evaluate != "none":
            with open(a.evaluate, encoding="utf-8") as f:
                rules = json.load(f)
        label = os.path.splitext(os.path.basename(a.evaluate))[0]
        runs = [search.collect(f"test_{label}_{i}", goals["test"], rules) for i in (1, 2)]
        print(f"test success: {100 * np.mean([e['passed'] for r in runs for e in r.values()]):.1f}%")
        return
    harness = []
    for k in range(1, a.rounds + 1):
        harness = one_round(search, k, harness, goals)
        with open(os.path.join(a.out, f"H{k}.json"), "w", encoding="utf-8") as f:
            json.dump(harness, f, indent=1, ensure_ascii=False)
        print(f"  H{k}: {len(harness)} rules, {search.rollouts} rollouts so far -> {a.out}/H{k}.json")


if __name__ == "__main__":
    main()
