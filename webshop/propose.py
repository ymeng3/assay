"""From a located case to candidate edits: one model call per case, then an offline self-check with up to two revisions."""
import ast
import json
import re

from . import prompts
from .agent import MAX_STEPS, chat
from .rules import ACTS, KINDS, first_firings, validate

CONTEXT, REVISIONS = 32768, 2
FIELD = r"^[ \t>#*_-]*{}[ \t*_]*:[ \t*_]*(.*)$"


def field(section, name, lines=1):
    match = re.search(FIELD.format(name), section, re.M | re.I)
    if not match:
        return ""
    value = match.group(1).strip()
    if lines > 1:  # the hypothesis may run over several lines
        for line in section[match.end():].split("\n")[1:]:
            if not line.strip() or line.strip().startswith("```") or re.match(r"^[ \t>#*_-]*[A-Z][A-Z_ ]{1,20}[ \t*_]*:", line):
                break
            value += " " + line.strip()
    return value.strip("*_ ").strip()


def split_code(block):
    """A python block -> (the NOTE string, the source of detect)."""
    try:
        tree = ast.parse(block)
    except SyntaxError:
        return "", block
    note, detect, other = "", None, False
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "NOTE" and isinstance(node.value, ast.Constant):
            note = node.value.value if isinstance(node.value.value, str) else ""
        elif isinstance(node, ast.FunctionDef) and node.name == "detect":
            detect = node
        else:
            other = True
    if detect is None or other:  # leave it to validate() to explain what is wrong
        return note, block
    return note, "\n".join(block.splitlines()[detect.lineno - 1:detect.end_lineno]) + "\n"


def shorten(note, n=600):
    note = note.strip()
    if len(note) <= n:
        return note
    cut = max(note.rfind(". ", 0, n - 1), note.rfind(".\n", 0, n - 1))
    return note[:cut + 1] if cut >= 20 else note[:n - 3].rstrip() + "..."


def parse(text):
    """The proposer's reply -> list of rules, not yet validated."""
    starts = [m.start() for m in re.finditer(FIELD.format("NAME"), text, re.M | re.I)]
    rules = []
    for a, b in zip(starts, starts[1:] + [len(text)]):
        section = text[a:b]
        blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", section, re.S)
        if blocks:
            code = blocks[-1].strip("\n") + "\n"
        else:
            at = max(section.find("NOTE ="), 0) or section.find("def detect(")
            code = section[at:].strip().strip("`") if "def detect(" in section else ""
        note, detect = split_code(code)
        hypothesis = field(section, "HYPOTHESIS", lines=9)
        name = re.sub(r"[^a-z0-9_]+", "_", field(section, "NAME").strip("`'\" ").lower()).strip("_")[:40]
        name = name or "_".join(re.findall(r"[a-z0-9]+", hypothesis.lower())[:5])[:40].strip("_")
        if name and not name[0].isalpha():
            name = ("r_" + name)[:40]
        said = field(section, "KIND").lower()
        kinds = sorted((said.find(k), -len(k), k) for k in KINDS if k in said)
        kind = kinds[0][2] if kinds else "block_once" if "pending" in detect else "note" if detect else ""
        rules.append({"name": name, "kind": kind, "hypothesis": hypothesis, "note": shorten(note), "detect": detect})
    return rules


def ask(messages, k, max_tokens=16000):
    """One proposer turn, thinking on.  If the thinking ran into the length limit, ask for the answer alone."""
    def room(msgs, limit):
        return max(1024, min(limit, CONTEXT - sum(len(m["content"]) for m in msgs) // 3 - 320))
    text, finish = chat(messages, 0.7, room(messages, max_tokens), thinking=True)
    if not text.strip() and finish == "length":
        text, finish = chat(messages, 0.7, room(messages, max_tokens), thinking=True, effort="medium")
    answer = text.split("</think>", 1)[-1]
    rules = parse(answer)
    if text.strip() and (not rules or (finish == "length" and any(not r["detect"] or not r["note"] for r in rules))):
        what = f"exactly {k} candidate(s)" if k > 1 else "exactly one candidate"
        extra = prompts.CUT_OFF.format(draft=text[-12000:], what=what)
        short = messages[:-1] + [{"role": "user", "content": messages[-1]["content"] + "\n\n" + extra}]
        retry = chat(short, 0.7, room(short, 6000))[0].split("</think>", 1)[-1]
        if parse(retry):
            return retry
    return answer


def self_check(rule, lost, won):
    """"" if the rule compiles, fires on the failing run and stays silent on the passing one; otherwise the reason."""
    try:
        validate(rule)
    except ValueError as e:
        return f"rejected by the validator: {e}"
    try:
        results = first_firings(rule, [lost] + ([won] if won else []), MAX_STEPS, timeout=60)
    except (TimeoutError, RuntimeError) as e:
        return f"the offline replay failed: {e}"
    fired, errors = results[0]
    if not fired:
        why = "detect never fired on the FAILED run; it must fire there, at or before the decisive step."
        return why + (f" On the failed run detect raised an exception {errors} time(s) (an exception counts as no fire)." if errors else "")
    if won and results[1][0] and rule["kind"] != "policy":
        step = results[1][0]["step"]
        pending = next(s["action"] for s in won["steps"] if s["k"] == step)
        cell = f"; the pending cell was:\n{prompts.clip(pending, 300)}" if rule["kind"] in ACTS else ""
        return (f"detect fired on the SUCCESSFUL run at step {step}{cell}\nIt must not fire on the successful run: make the condition "
                "specific to what goes wrong in the failed run.")
    return ""


def propose(case, episodes, k=2):
    """-> the valid candidate rules for one case (at most k)."""
    lost, won = episodes[case.failing.run_id], episodes[case.passing.run_id] if case.passing else None
    messages = [{"role": "system", "content": prompts.SYSTEM},
                {"role": "user", "content": prompts.case_prompt(case, episodes, MAX_STEPS, k)}]
    text = ask(messages, k)
    for _ in range(REVISIONS):
        if parse(text):
            break
        text = ask(messages + [{"role": "assistant", "content": text[-3000:]},
                               {"role": "user", "content": prompts.NONE_FOUND.format(k=k)}], k)
    good = []
    for rule in parse(text)[:k]:
        why = self_check(rule, lost, won)
        for _ in range(REVISIONS):
            if not why:
                break
            shown = (f"NAME: {rule['name']}\nKIND: {rule['kind']}\nCLASS: control_flow\nHYPOTHESIS: {rule['hypothesis']}\n"
                     f"```python\nNOTE = {json.dumps(rule['note'])}\n{rule['detect']}```")
            revised = parse(ask(messages + [{"role": "assistant", "content": shown},
                                            {"role": "user", "content": prompts.FIX.format(name=rule["name"], why=why)}], 1))
            rule = revised[0] if revised else rule
            why = self_check(rule, lost, won)
        if not why:
            good.append(rule)
    return good
