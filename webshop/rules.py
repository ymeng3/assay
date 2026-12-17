"""Harness edits as rules: a detector over the executed prefix, plus what to do when it fires (Section 3.1).

A rule is a dict with name, kind, hypothesis, note and detect (the source of `def detect(view)`).  Kinds:
  note         append the note to the prompt, once          block_once   do not execute the pending action, once
  note_every   the same, up to 3 times                      guard        the same, up to 3 times
  policy       append the note to every prompt              rewrite      execute the action returned by detect, up to 3 times

Detectors are code written by the model.  validate() allows only a short list of names and imports; it is not a security sandbox.
"""
import ast
import multiprocessing as mp
import re

KINDS = ("note", "block_once", "note_every", "guard", "policy", "rewrite")
LIMIT = {"note": 1, "block_once": 1, "note_every": 3, "guard": 3, "rewrite": 3}
NOTES, ACTS = ("note", "note_every"), ("block_once", "guard", "rewrite")
IMPORTS = {"re", "json", "math", "random", "collections", "itertools", "string"}
FORBIDDEN = {"open", "exec", "eval", "__import__", "compile", "globals", "locals", "getattr", "setattr", "delattr", "vars",
             "input", "breakpoint"}


def blocked(note):
    """What stands in the log for an action that a rule stopped."""
    return "print(" + repr("[harness note] Your cell was NOT executed. " + note) + ")"


def blocked_text(action):
    match = re.fullmatch(r"\s*print\((.*)\)\s*", action or "", re.S)
    try:
        return ast.literal_eval(match.group(1)) if match else None
    except (ValueError, SyntaxError):
        return None


def validate(rule):
    """Raises ValueError with a reason the proposer can act on."""
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", rule.get("name") or ""):
        raise ValueError(f"NAME must be snake_case, <= 40 chars: {rule.get('name')!r}")
    if rule.get("kind") not in KINDS:
        raise ValueError(f"KIND must be one of {KINDS}: {rule.get('kind')!r}")
    if not (rule.get("hypothesis") or "").strip():
        raise ValueError("HYPOTHESIS is missing")
    if not 20 <= len((rule.get("note") or "").strip()) <= 600:
        raise ValueError("NOTE must be a string literal of 20..600 chars")
    if not (rule.get("detect") or "").strip():
        raise ValueError("no python block with def detect(view)")
    try:
        tree = ast.parse(rule["detect"])
    except SyntaxError as e:
        raise ValueError(f"detect block is not valid Python (SyntaxError: {e.msg}, line {e.lineno})")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != "detect" \
            or len(tree.body[0].args.args) != 1:
        raise ValueError("the block must hold NOTE and exactly one top-level def detect(view); put imports and helpers inside detect")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(n.split(".")[0] not in IMPORTS for n in names):
                raise ValueError(f"detect: import not allowed: {names} (allowed: {sorted(IMPORTS)})")
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN or node.id.startswith("__")):
            raise ValueError(f"detect: forbidden name {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"detect: dunder attribute {node.attr}")


class RuleSet:
    """The edits of one harness, with their state in one episode.  `used` counts firings that happened in a replayed prefix."""

    def __init__(self, rules, task, max_steps, used=None):
        self.rules, self.task, self.max_steps = list(rules), task, max_steps
        self.detect = []
        for rule in self.rules:
            space = {"NOTE": rule["note"]}  # detectors may return the note itself
            exec(rule["detect"], space)  # validated source, see validate()
            self.detect.append(space["detect"])
        self.count = [(used or {}).get(r["name"], 0) for r in self.rules]
        self.cells, self.fired, self.errors = [], [], 0

    def executed(self, action, out):
        if action:
            self.cells.append({"code": action, "out": out[:200], "error": out.startswith("Execution failed")})

    def _call(self, i, step, page, pending):
        view = {"task": self.task, "step": step, "max_steps": self.max_steps, "cells": [dict(c) for c in self.cells],
                "pending": pending, **page}
        try:
            return self.detect[i](view)
        except Exception:
            self.errors += 1
            return None

    def _fire(self, i, step, note, action=None):
        self.count[i] += 1
        self.fired.append({"rule": self.rules[i]["name"], "kind": self.rules[i]["kind"], "step": step, "note": note, "action": action})

    def before_model(self, step, page):
        """Text to append to the prompt of this step."""
        added, noted = "", False
        for i, rule in enumerate(self.rules):
            if rule["kind"] == "policy":
                if not self.count[i]:
                    self._fire(i, step, rule["note"])
                added += "\n\n[harness policy] " + rule["note"]
            elif rule["kind"] in NOTES and not noted and self.count[i] < LIMIT[rule["kind"]]:
                result = self._call(i, step, page, None)
                if result:
                    note = (result if isinstance(result, str) and result.strip() else rule["note"])[:600]
                    self._fire(i, step, note)
                    added, noted = added + "\n\n[harness note] " + note, True
        return added

    def before_action(self, step, page, action):
        """The action to execute instead of `action` (at most one rule acts per step)."""
        for i, rule in enumerate(self.rules):
            if rule["kind"] not in ACTS or self.count[i] >= LIMIT[rule["kind"]]:
                continue
            if rule["kind"] != "rewrite" and step >= self.max_steps - 1:
                continue
            result = self._call(i, step, page, action)
            if not result:
                continue
            if rule["kind"] == "rewrite":
                new = result.strip() if isinstance(result, str) else ""
                if new == action.strip() or not re.fullmatch(r"(search|click)\[.*\]", new, re.S):
                    continue
                self._fire(i, step, rule["note"], new)
                return new
            note = (result if isinstance(result, str) and result.strip() else rule["note"])[:600]
            self._fire(i, step, note)
            return blocked(note)
        return action


def page_view(page):
    """The part of the view that comes from the current page (the logged page text ends with the two lines below)."""
    match = re.search(r"\nClickables: (\[.*\])\nSearch bar available: ", page or "", re.S)
    return {"page": page or "", "clickables": [str(x) for x in ast.literal_eval(match.group(1))] if match else [],
            "search_bar": "Search bar available: True" in (page or "")}


def first_firing(rule, episode, max_steps):
    """Replay a logged episode through one rule, without the model -> its first firing or None, and the number of errors."""
    rules = RuleSet([rule], episode["instruction"], max_steps)
    for step in episode["steps"]:
        page = page_view(step["page"])
        rules.before_model(step["k"], page)
        if step["action"] and not rules.fired:
            rules.before_action(step["k"], page, step["action"])
        if rules.fired:
            return rules.fired[0], rules.errors
        rules.executed(step["action"], step["out"])
    return None, rules.errors


def _worker(pipe, rule, episodes, max_steps):
    pipe.send([first_firing(rule, e, max_steps) for e in episodes])


def first_firings(rule, episodes, max_steps, timeout=120):
    """first_firing over many episodes in a separate process, so that a detector that hangs cannot stop the search."""
    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(sender, rule, episodes, max_steps), daemon=True)
    process.start()
    sender.close()
    try:
        if not receiver.poll(timeout):
            raise TimeoutError(f"the detector did not finish within {timeout} s")
        return receiver.recv()
    except EOFError:
        raise RuntimeError("the detector process ended early")
    finally:
        process.kill()
        process.join()
