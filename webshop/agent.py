"""The shopping agent: one action per step, the starting harness H0 plus the admitted rules, and exact replay of a logged prefix."""
import json
import os
import re
import time
import urllib.request

from .rules import RuleSet, blocked_text, page_view
from .shop import make_env

MAX_STEPS, HISTORY, PAGE_CHARS, TURN_CHARS = 15, 6, 3500, 1500
SYSTEM = (
    "You are shopping on a text-only web store. You get the instruction (what to buy, with attributes, options and a price limit), "
    "the text of the current page and the list of clickable buttons. Reply with EXACTLY ONE action and nothing else, in one of these "
    "two forms:\nsearch[your query]   (only when the search box is available)\nclick[button text]   (the text must be copied exactly "
    "from the clickable list)\nTypical flow: search with the key attributes -> click a matching product -> select the required options "
    "(click the option values) -> click[buy now]. "
    f"You have at most {MAX_STEPS} actions; the episode ends when you click buy now.")
INVALID = {"no_action": "the reply contained no search[...] or click[...] action",
           "search_unavailable": "search[...] is not available on this page (no search bar)",
           "click_not_clickable": "the click target is not in the clickable list of this page"}
EMPTY = "Nothing was executed: the reply was empty. Reply with exactly one action: search[query] or click[button text]."


def chat(messages, temperature=0.4, max_tokens=256, thinking=False, effort=None, retries=4, timeout=1800):
    """One call to an OpenAI-compatible server -> (text, finish reason)."""
    template = {"enable_thinking": thinking, **({"reasoning_effort": effort} if effort else {})}
    body = {"model": os.environ.get("ASSAY_MODEL", "qwen/qwen3.8-27b"), "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens, "chat_template_kwargs": template}
    request = urllib.request.Request(
        os.environ.get("ASSAY_BASE_URL", "http://127.0.0.1:8000/v1") + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('ASSAY_API_KEY', 'none')}"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                choice = json.loads(response.read())["choices"][0]
            return choice["message"].get("content") or "", choice.get("finish_reason")
        except Exception as e:
            error = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"model call failed: {error}")


def parse_action(text, available):
    """-> (action, None) or (None, reason)."""
    match = re.search(r"(search|click)\[([^\]]*)\]", text, re.I)
    if not match:
        return None, "no_action"
    kind, argument = match.group(1).lower(), match.group(2).strip()
    if kind == "search":
        return (f"search[{argument}]", None) if available["has_search_bar"] else (None, "search_unavailable")
    buttons = available["clickables"] or []
    exact = {b.lower(): b for b in buttons}
    if argument.lower() in exact:
        return f"click[{exact[argument.lower()]}]", None
    near = [b for b in buttons if argument.lower() in b.lower() or b.lower() in argument.lower()]
    return (f"click[{near[0]}]", None) if near else (None, "click_not_clickable")


def play(goal, rules=(), prefix=(), used=None, model=chat):
    """Run one episode.  The steps of `prefix` are replayed without the model; a step is an action, or a dict {"action", "shown"}
    if the agent's history should show something else than what is executed.  -> the episode as a dict."""
    env = make_env()
    observation, _ = env.reset(session=goal)
    target = env.server.goals[goal]
    instruction = target["instruction_text"]
    head = f"Instruction: [SEP] {instruction} [SEP] "
    live = RuleSet(rules, instruction, MAX_STEPS, used)
    history, steps, invalid, reward, done = [], [], {}, 0.0, False

    def suffix():
        available = env.get_available_actions()
        return f"\nClickables: {available['clickables']}\nSearch bar available: {available['has_search_bar']}"

    def body():
        return observation[len(head):] if observation.startswith(head) else observation

    for k in range(MAX_STEPS):
        available = env.get_available_actions()
        page = body() + suffix()
        text = observation if len(observation) <= PAGE_CHARS else observation[:PAGE_CHARS] + " ..."
        turn = f"Instruction: {instruction}\n\nPage:\n{text}\n{suffix()}\n\nYour action:"
        if k < len(prefix):
            logged = prefix[k] if isinstance(prefix[k], dict) else {"action": prefix[k]}
            reply, shown = logged["action"], logged.get("shown")
        else:
            turn += live.before_model(k, page_view(page))
            reply, shown = model([{"role": "system", "content": SYSTEM}] + history[-HISTORY:] + [{"role": "user", "content": turn}])[0], None
        history.append({"role": "user", "content": turn[-TURN_CHARS:]})
        if not reply.strip():
            history.append({"role": "assistant", "content": "(empty reply)"})
            steps.append({"k": k, "action": "", "out": EMPTY[:200], "page": page, "reply": reply})
            continue
        stopped = blocked_text(reply) if k < len(prefix) else None
        action, problem = (None, None) if stopped else parse_action(reply, available)
        cell = reply if stopped else action or reply.strip()
        if k >= len(prefix):
            changed = live.before_action(k, page_view(page), cell)
            if changed != cell:
                cell, stopped = changed, blocked_text(changed)
                action, problem = (None, None) if stopped else parse_action(changed, available)
                cell = action or cell
        if stopped:
            out = stopped
            history += [{"role": "assistant", "content": (shown or reply)[:200]}, {"role": "user", "content": out}]
        elif action is None:
            invalid[problem] = invalid.get(problem, 0) + 1
            out = f"Execution failed ({problem}): {INVALID[problem]}"
            history.append({"role": "assistant", "content": cell[:200]})
        else:
            observation, reward, done, _ = env.step(action)
            out = body() + suffix()
            history.append({"role": "assistant", "content": action})
        live.executed(cell, out)
        steps.append({"k": k, "action": cell, "out": out[:200], "page": page, "reply": reply[-600:]})
        if done or (problem and invalid[problem] >= 3):
            break
    session = env.server.user_sessions.get(env.session) or {}
    return {"goal": goal, "instruction": instruction, "passed": (reward or 0) >= 1.0, "reward": float(reward or 0), "steps": steps,
            "fired": live.fired, "bought": session.get("asin") if done else None, "failure": failure(reward, done, steps, session),
            "target": f"asin {target.get('asin')}; attributes {target.get('attributes')}; options {target.get('goal_options')}; "
                      f"price <= {target.get('price_upper')}"}


def failure(reward, done, steps, session):
    if (reward or 0) >= 1.0:
        return "ok"
    if not done:
        opened = any(re.fullmatch(r"click\[[A-Za-z0-9]{10}\]", s["action"]) for s in steps)
        if not opened:
            return "never_bought_search_loop"
        return "never_bought_after_product" if len(steps) == MAX_STEPS else "stuck_invalid_actions"
    parts = session.get("verbose_info") or {}
    for key, name in (("r_type", "wrong_item_type"), ("r_att", "wrong_attributes"), ("r_option", "wrong_options"),
                      ("r_price", "price_over_budget")):
        if parts.get(key, 1) < 1:
            return name
    return "bought_partial"
