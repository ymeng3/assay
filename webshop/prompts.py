"""The proposer prompt (Appendix A.3)."""
import re

from assay.locate import shared_steps

from .rules import KINDS

SYSTEM = ("You review logs of an LLM agent (a model like yourself) shopping on WebShop, a text-only web store: it must find and buy the one product that "
          "matches an instruction (attributes, options, price limit), seeing only page text and the list of clickable buttons. You find the step and the "
          "mechanism that made a run fail, and you write small, general detector programs that let the harness warn or stop the agent at the right moment "
          "in future runs.")

HARNESS = """## 1. The harness
An LLM agent (27B) shops on WebShop, a simulated text-only web store with 1000 products. The instruction names the product type, required attributes, required options (e.g. color, size) and a price limit. At each step the agent sees the instruction, the text of the current page and the list of clickable buttons, and replies with exactly ONE action, which is the step's "cell": `search[query]` (only when the page has a search bar) or `click[button text]` (the text must be in the clickable list; product codes are 10-character buttons like b07s7hdc88, options are their values, plus back to search / < prev / next > / description / features / reviews / buy now). The harness executes it and shows the resulting page; in the view, a cell's `out` is that page text (without the repeated instruction) followed by a `Clickables: [...]` line, and an invalid action (no action, search without a search bar, click on a non-clickable) is a cell whose out starts with "Execution failed" (nothing happened). The budget is @N@ steps (step indices 0..@L@); the episode ends when the agent clicks buy now, after 3 invalid actions of the same kind, or when the budget runs out. The reward (G, 0..1) is computed from the bought product only: attribute matches, option matches and the price limit, scaled down when the product type is wrong; nothing bought = 0. The agent never sees the goal's hidden attribute list or the reward.
You can add a HARNESS RULE: a detector `detect(view)` plus a short NOTE. The harness evaluates the detector during future episodes (of any instruction) and, when it fires, shows the note to the agent.

## 2. What the detector sees (hard rule)
`detect` receives only this `view` (exact schema):
```python
view = {"task": str,            # the instruction
        "step": int,            # harness step index about to run
        "max_steps": @N@,
        "cells": [{"code": str, "out": str, "error": bool}, ...],  # executed actions so far, in order; out <= 200 chars
        "pending": str | None,  # block_once / guard / rewrite: the action about to execute; note / note_every / policy: None
        "page": str,            # the FULL text of the current page (what the agent sees now, without the repeated instruction)
        "clickables": [str],    # the buttons clickable on the current page
        "search_bar": bool}     # whether search[...] is available on the current page
# detect(view) -> falsy (no fire) | True (fire with NOTE) | non-empty str (fire with this note, <= 600 chars)
# KIND rewrite only: detect(view) -> falsy (no fire) | the action to execute instead, "search[...]" or "click[...]" (fire)
```
HARD RULE: detect sees nothing but `view`; it must be decidable from the prefix observed so far. It cannot see the agent's reasoning, earlier outputs beyond their first 200 characters (the current page is complete in view['page']), the task id, the outcome, the goal's hidden attribute list, the reward, or anything that happens later in the episode. It must be a pure function of view: no I/O; imports only inside detect and only from re, json, math, random, collections, itertools, string; open/exec/eval/getattr/setattr/globals and dunder names are forbidden.

## 3. Kinds
- `note`: detect is called before each step's LLM call (`view["pending"]` is None). The first time it fires, "[harness note] <note>" is appended to that step's prompt. At most once per episode.
- `note_every`: like note, but it may fire up to 3 times per episode.
- `block_once`: detect is called after the agent wrote its action and before it is executed (`view["pending"]` = that action). The first time it fires, the action is NOT executed: the agent gets "[harness note] Your cell was NOT executed. <note>" as the output and writes the step again; that second attempt is executed whatever it is. At most once per episode; never at step >= @L@ (the last step).
- `guard`: like block_once, but it may fire up to 3 times per episode.
- `rewrite`: detect is called like block_once (`view["pending"]` = the action about to run). To fire it must RETURN THE ACTION TO EXECUTE INSTEAD, as a string `search[query]` or `click[button text]` that is valid on the current page (a click target must be in `view["clickables"]`; search only if `view["search_bar"]`). The harness executes that action in place of the agent's, silently (the agent's history shows the executed action). Up to 3 times per episode. Returning False/None/True or the same action = no fire. Use it when the correct action can be COMPUTED from the instruction, the page and the clickables (e.g. the agent is about to buy without having selected an option whose value is named in the instruction and is clickable now). NOTE only documents the rule.
- `policy`: an ALWAYS-ON clause appended to every step's prompt as "[harness policy] <note>" (write `def detect(view): return True`). Use it for a rule of behaviour that must hold throughout every episode (how to search, what to verify before buying). It cannot be checked on single runs and is judged only by full-episode comparison, so it must be general across instructions.
Prefer the narrowest kind that fixes the mechanism: a triggered kind when the failure is visible at a specific moment, policy only when the behaviour must change from the first step on.
CLASS: `control_flow` (how the agent works: order of steps, checks, retries, budget use) or `task_knowledge` (facts about the store or the task conventions that the agent got wrong)."""

REWARD = ("G = the WebShop reward of the bought product: (matched attributes + matched options + price within limit) / (attributes + options + 1), "
          "multiplied by 1 / 0.5 / 0.1 / 0 for the product-type match; 1.00 = success; 0 if nothing was bought.")

TASK = """## 5. What to write
First, in at most 3 sentences: the decisive step of the failed run (the step after which the failure was fixed in place and never corrected) and the mechanism (what went wrong and why).
Then write @K@ different candidate rules. Each candidate must:
- fire on the failed run at or before its decisive step@ALSO@;
- be GENERAL: fire whenever the same mechanism is about to happen on other tasks too. No task-specific names, ids, product or person names, numbers or long literal strings from this case; key on the structure of the code, the outputs and the task wording;
- have a NOTE (20..600 chars) that is factual and actionable: what the harness observed and what the agent should check or do. It must NOT contain the solution of this task (no ids, names or values from this case).
Each candidate is checked automatically by replaying the run(s) above through it: it must fire on the failed run@ALSO@. If a check fails you get the exact reason back and can fix the candidate.

## 6. Output format
<the decisive step and mechanism, at most 3 sentences>

then, for each candidate:
NAME: <snake_case, <= 40 chars>
KIND: @KINDS@
CLASS: control_flow | task_knowledge
HYPOTHESIS: <one or two sentences: the mechanism, and why the note helps>
```python
NOTE = "..."
def detect(view):
    ...
```
Only `NOTE = "..."` and `def detect(view):` may appear at the top level of the block (plus `def h_<name>(...)` sandbox helpers for KIND helper); put imports inside detect. detect returns False/None (no fire), True (fire with NOTE) or a non-empty string (fire with that string as the note).

Format example (an unrelated mechanism, shown for the format only):
NAME: same_search_repeated
KIND: note
CLASS: control_flow
HYPOTHESIS: Two consecutive searches whose result pages start with the same product code return the same products; the agent is rephrasing an equivalent query instead of opening a product.
```python
NOTE = "Your last two searches returned the same first products. Rephrasing again will not help: open the best-matching product on this page by clicking its product code, or search with different key attributes (material, size, colour) instead of the same words."
def detect(view):
    import re
    last = view["cells"][-2:]
    if len(last) < 2 or not all(c["code"].startswith("search[") for c in last): return False
    first = [re.findall(r"\\b[Bb]0[A-Za-z0-9]{8}\\b", c["out"])[:1] for c in last]
    return bool(first[0]) and first[0] == first[1]
```"""

FIX = ("Candidate {name}: {why}\nRewrite this one candidate to fix the problem. Reply with exactly one candidate in the same format (NAME:, KIND:, "
       "CLASS:, HYPOTHESIS:, then one ```python block with NOTE = \"...\" and def detect(view):).")
NONE_FOUND = ("Your reply contained no candidate in the required format. Write the {k} candidates now: for each, NAME:, KIND:, CLASS:, HYPOTHESIS: "
              "lines, then one ```python block with NOTE = \"...\" and def detect(view):.")
CUT_OFF = ("Your analysis of this case was cut off by the length limit before you wrote the answer. Its last part:\n<<<\n{draft}\n>>>\n"
           "Do not analyse further. Based on that analysis, write the answer now: {what}, in the required format (NAME:, KIND:, CLASS:, "
           "HYPOTHESIS: lines, then one ```python block with NOTE = \"...\" and def detect(view):). Complete any code that was cut off.")


def clip(text, n):
    return text if len(text) <= n else text[:n] + f" ...[+{len(text) - n} chars]"


def indent(text):
    return "\n".join("      " + line for line in text.splitlines()) or "      "


def show_step(step):
    lines = [f"[step {step['k']}]"]
    reply = re.sub(r"```(?:python|py)?[ \t]*\n.*?(```|$)", " ", step["reply"], flags=re.S).strip()
    reply = re.sub(r"\s*\n\s*\n\s*", "\n", reply)
    if reply:
        lines.append("  [reasoning tail, NOT visible to the detector]\n" + indent("..." + reply[-400:] if len(reply) > 400 else reply))
    if not step["action"]:
        return "\n".join(lines + ["  (nothing was executed at this step: no valid code block; this step is NOT in view['cells'])"])
    if step["page"]:
        text, mark, buttons = step["page"].rpartition("\nClickables: ")
        if not mark:
            text, buttons = buttons, ""
        lines.append(f"  page at this step (first 500 of {len(text)} chars; the detector sees all of it as view['page']):\n" + indent(text[:500]))
        if buttons:
            lines.append("  " + clip(("Clickables: " + buttons).replace("\n", "; "), 700))
    lines.append("  code:\n" + indent(clip(step["action"], 800)))
    lines.append("  -> out" + (" (ERROR)" if step["out"].startswith("Execution failed") else "") + ":\n" + indent(step["out"][:200]))
    return "\n".join(lines)


def show_outcome(episode, max_steps):
    bought = f"it bought product {episode['bought']}" if episode["bought"] else "it never clicked buy now (nothing bought)"
    return (f"{'SUCCEEDED' if episode['passed'] else 'FAILED'}, G = {episode['reward']:.2f}; {len(episode['steps'])} of {max_steps} steps used; "
            f"{bought}; goal: {episode['target']!r}; failure class: {episode['failure'] or '?'}.")


def case_prompt(case, episodes, max_steps, k):
    """The user message for one case.  episodes = {run id: logged episode}."""
    lost = episodes[case.failing.run_id]
    won = episodes[case.passing.run_id] if case.passing else None
    fork = shared_steps(case.failing, case.passing) if won else 0
    text = [f"## 4. The case\nTask instruction: {lost['instruction']}", REWARD, f"FAILED run: {show_outcome(lost, max_steps)}",
            f"SUCCESSFUL run of the same task: {show_outcome(won, max_steps)}" if won else "(No successful run of this task is available.)",
            "Notation: [step k] = harness step index k (= view['step'] when that step is about to run); code is cut at 800 chars, outputs at "
            "200 chars (the detector sees the same 200 chars)."]

    def steps(episode, start=0, stop=None):
        return "\n".join(map(show_step, episode["steps"][start:stop])) or "(no further steps)"
    if won and fork:
        text += [f"### Steps 0..{lost['steps'][fork - 1]['k']}: IDENTICAL in both runs (same code, same output), shown once\n" + steps(lost, 0, fork),
                 "### FAILED run, from the fork on\n" + steps(lost, fork), "### SUCCESSFUL run, from the fork on\n" + steps(won, fork)]
    else:
        text += ["### FAILED run, all steps\n" + steps(lost)] + (["### SUCCESSFUL run, all steps\n" + steps(won)] if won else [])
    harness = HARNESS.replace("@N@", str(max_steps)).replace("@L@", str(max_steps - 1))
    also = " and must NOT fire anywhere on the successful run" if won else ""
    task = TASK.replace("@K@", str(k)).replace("@ALSO@", also).replace("@KINDS@", " | ".join(KINDS))
    return "\n\n".join([harness, "\n\n".join(text), task])
