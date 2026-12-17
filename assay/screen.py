"""Offline screen: rank candidate edits by where they would act in the logged runs, without new runs (Section 3.3, Appendix A.4)."""
from collections import defaultdict


def within_task_gain(fired, runs):
    """G_within: does the edit act on the failing rather than the passing run of the same task?  fired = set of run ids."""
    groups = defaultdict(lambda: ([], []))
    for run in runs:
        groups[run.task][0 if run.passed else 1].append(run.run_id in fired)
    diffs = [int(f) - int(p) for passing, failing in groups.values() for p in passing for f in failing]
    total, discordant = sum(diffs), sum(d != 0 for d in diffs)
    return total ** 2 / (2 * discordant + 8) if total > 0 else 0.0


def coverage_value(fired, runs, rho=0.5, c=0.2):
    """V: failing runs reached, minus a smaller cost for each passing run touched."""
    return rho * sum(r.run_id in fired for r in runs if not r.passed) - c * sum(r.run_id in fired for r in runs if r.passed)


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def select(candidates, runs, k_within=4, k_coverage=4, max_passing_rate=0.05, overlap=0.8):
    """candidates = {name: (kind, set of run ids on which the trigger activates)} -> names to test."""
    n_pass = sum(r.passed for r in runs)
    passing = {r.run_id for r in runs if r.passed}
    gain = {n: within_task_gain(f, runs) for n, (_, f) in candidates.items()}
    value = {n: coverage_value(f, runs) for n, (_, f) in candidates.items()}
    unique = []
    for name in sorted(candidates, key=lambda n: (-gain[n], -value[n], n)):
        kind, fired = candidates[name]
        if not any(candidates[u][0] == kind and jaccard(fired, candidates[u][1]) >= overlap for u in unique):
            unique.append(name)
    kept = [n for n in unique if gain[n] > 0][:k_within]
    rest = [n for n in unique if n not in kept and value[n] > 0
            and len(candidates[n][1] & passing) <= max_passing_rate * n_pass]
    return kept + sorted(rest, key=lambda n: (-value[n], n))[:k_coverage]
