"""Test and Admit: how strong is the evidence that an edit helps at the states where it acts? (Sections 3.3-3.4, Appendix A.4)"""
from math import comb

import numpy as np


def p_local(on, off, reps=2, draws=20_000, seed=0):
    """Equation (4).  on[s], off[s] = passes out of `reps` continuations from state s, with and without the edit.
    Returns the posterior probability that the average effect over the states is positive."""
    on, off = np.asarray(on)[:, None], np.asarray(off)[:, None]
    rng, size = np.random.default_rng(seed), (len(on), draws)
    effect = rng.beta(1 + on, 1 + reps - on, size) - rng.beta(1 + off, 1 + reps - off, size)
    return float((effect.mean(0) > 0).mean())


def p_admit(rescues, regressions):
    """Equation (5) in closed form: P[Bin(rescues + regressions + 1, 1/2) <= rescues]."""
    n = rescues + regressions + 1
    return sum(comb(n, j) for j in range(rescues + 1)) / 2 ** n


def passes_gate(rescues, regressions, n, threshold=0.9, min_states=4):
    return n >= min_states and rescues > regressions and p_admit(rescues, regressions) >= threshold


def _settled(counts, n_left, decision, rng, sims=2_000):
    """Share of simulated completions of the plan that keep the current decision."""
    rescues, regressions, same = counts
    n = sum(counts)
    # outcome classes: rescue, regression, and the two ways in which both arms agree
    probs = rng.dirichlet([1 + rescues, 1 + regressions, 2 + same], size=sims)
    extra = np.array([rng.multinomial(n_left, p) for p in probs])
    return float(np.mean([passes_gate(rescues + r, regressions + g, n + n_left) == decision for r, g, _ in extra]))


def admission_test(next_pairs, batch=5, plan=20, cap=120, stop=0.99, min_effect=0.10, seed=0):
    """Sequential test on held-out states.  next_pairs(n) runs one on/off pair at each of up to n new states and returns the
    list of (passed with the edit, passed without it); a short list means that no state is left."""
    rng, counts = np.random.default_rng(seed), [0, 0, 0]
    while True:
        pairs = next_pairs(min(batch, cap - sum(counts)))
        for on, off in pairs:
            counts[0 if on and not off else 1 if off and not on else 2] += 1
        rescues, regressions, _ = counts
        n = sum(counts)
        admit, p = passes_gate(rescues, regressions, n), p_admit(rescues, regressions)
        if len(pairs) < batch or n >= cap:
            break
        if n < plan:
            if _settled(counts, plan - n, admit, rng) >= stop:
                break
        else:  # past the plan, only a candidate on the boundary goes on
            if n >= 4 and not 0.5 <= p < 0.9:
                break
            if (rescues - regressions) / n < min_effect:
                break
    return {"admitted": admit, "p": p, "states": n, "rescues": rescues, "regressions": regressions}
