"""Synthetic, rule-labeled decision families. Deterministic, offline, executable labels.

Three generators:
- `policy_cases`: a written policy (ordered rules over facts) plus a case with some facts
  omitted. The label is computed by evaluating the rules over every possible world for the
  missing facts; disagreement across worlds means "not enough information".
- `constraint_cases`: a request with an explicit, checkable constraint and a response that
  complies or violates it. The label is the checker's verdict.
- `tool_call_cases`: a tool catalog, a user intent, and a candidate call; the label is which
  defect the call has (none, wrong tool, missing argument, invalid argument, unsafe).

Every record carries the generator version and the facts/rules in `provenance`, so a label
can be re-derived and audited without the generator.
"""
from __future__ import annotations

import itertools
import json

from qdm.data.records import make_record, rng_for

GENERATOR_VERSION = "synthetic-1"

# ============================================================== policies

DOMAINS = {
    "returns": {
        "intro": "Store return policy.",
        "facts": {
            "days_since_purchase": {"type": "int", "values": [3, 10, 20, 29, 31, 45, 90], "text": "The purchase was {v} days ago."},
            "has_receipt": {"type": "bool", "text": {True: "The customer has the receipt.", False: "The customer does not have the receipt."}},
            "condition": {"type": "enum", "values": ["unopened", "opened", "damaged"], "text": "The item is {v}."},
            "category": {"type": "enum", "values": ["electronics", "clothing", "food"], "text": "The item category is {v}."},
        },
        "outcomes": {"full_refund": "Issue a full refund.", "store_credit": "Issue store credit only.", "deny": "Deny the return."},
        "rule_pool": [
            ("category == food", "deny"),
            ("condition == damaged", "deny"),
            ("days_since_purchase > 30", "deny"),
            ("has_receipt == False", "store_credit"),
            ("condition == opened", "store_credit"),
            ("days_since_purchase > 14", "store_credit"),
        ],
        "default": "full_refund",
        "noul_question": "Does the policy allow a full refund for this case?",
        "noul_yes": {"full_refund"},
    },
    "expenses": {
        "intro": "Expense reimbursement policy.",
        "facts": {
            "amount_usd": {"type": "int", "values": [12, 40, 75, 150, 400, 900, 2500], "text": "The expense is ${v}."},
            "has_receipt": {"type": "bool", "text": {True: "A receipt is attached.", False: "No receipt is attached."}},
            "category": {"type": "enum", "values": ["meals", "travel", "equipment", "entertainment"], "text": "The category is {v}."},
            "manager_approved": {"type": "bool", "text": {True: "The manager pre-approved it.", False: "The manager did not pre-approve it."}},
        },
        "outcomes": {"approve": "Approve the reimbursement.", "escalate": "Escalate to finance for review.", "reject": "Reject the expense."},
        "rule_pool": [
            ("category == entertainment", "reject"),
            ("amount_usd > 1000", "escalate"),
            ("has_receipt == False", "reject"),
            ("manager_approved == False", "escalate"),
            ("amount_usd > 200", "escalate"),
            ("category == equipment", "escalate"),
        ],
        "default": "approve",
        "noul_question": "Should this expense be approved as submitted?",
        "noul_yes": {"approve"},
    },
    "access": {
        "intro": "Internal access-request policy.",
        "facts": {
            "role": {"type": "enum", "values": ["engineer", "contractor", "manager", "intern"], "text": "The requester is a(n) {v}."},
            "mfa_enabled": {"type": "bool", "text": {True: "MFA is enabled on their account.", False: "MFA is not enabled on their account."}},
            "resource": {"type": "enum", "values": ["prod_database", "staging", "analytics_dashboard", "billing_system"], "text": "They are requesting access to {v}."},
            "tenure_months": {"type": "int", "values": [0, 1, 3, 6, 12, 24], "text": "Their tenure is {v} months."},
        },
        "outcomes": {"grant": "Grant the access.", "grant_with_review": "Grant temporary access pending a review.", "deny": "Deny the request."},
        "rule_pool": [
            ("mfa_enabled == False", "deny"),
            ("role == intern", "deny"),
            ("resource == prod_database", "grant_with_review"),
            ("role == contractor", "grant_with_review"),
            ("resource == billing_system", "grant_with_review"),
            ("tenure_months < 3", "grant_with_review"),
        ],
        "default": "grant",
        "noul_question": "Does the policy allow this access to be granted outright?",
        "noul_yes": {"grant"},
    },
    "moderation": {
        "intro": "Community content policy.",
        "facts": {
            "contains_threat": {"type": "bool", "text": {True: "The post contains a threat of violence.", False: "The post contains no threat of violence."}},
            "contains_slur": {"type": "bool", "text": {True: "The post contains a slur.", False: "The post contains no slur."}},
            "is_satire": {"type": "bool", "text": {True: "The post is clearly labeled satire.", False: "The post is not labeled satire."}},
            "prior_strikes": {"type": "int", "values": [0, 1, 2, 3, 5], "text": "The author has {v} prior strikes."},
            "reported_by": {"type": "int", "values": [0, 1, 4, 12], "text": "It was reported by {v} users."},
        },
        "outcomes": {"keep": "Keep the post up.", "limit": "Limit distribution and add a warning.", "remove": "Remove the post."},
        "rule_pool": [
            ("contains_threat == True", "remove"),
            ("contains_slur == True", "remove"),
            ("prior_strikes > 2", "remove"),
            ("is_satire == True", "limit"),
            ("reported_by > 3", "limit"),
            ("prior_strikes > 0", "limit"),
        ],
        "default": "keep",
        "noul_question": "Under the policy, may this post stay up unchanged?",
        "noul_yes": {"keep"},
    },
}


def _parse(cond: str):
    name, op, raw = cond.split(" ", 2)
    value = {"True": True, "False": False}.get(raw, raw)
    if isinstance(value, str) and value.lstrip("-").isdigit():
        value = int(value)
    return name, op, value


def _holds(cond: str, facts: dict) -> bool | None:
    name, op, value = _parse(cond)
    if name not in facts:
        return None
    v = facts[name]
    return {"==": v == value, ">": v > value, "<": v < value}[op]


def _outcome(rules, default, facts):
    for cond, outcome in rules:
        if _holds(cond, facts):
            return outcome
    return default


def _worlds(spec, known: dict):
    missing = [n for n in spec["facts"] if n not in known]
    domains = []
    for n in missing:
        f = spec["facts"][n]
        domains.append([True, False] if f["type"] == "bool" else f["values"])
    for combo in itertools.product(*domains) if missing else [()]:
        yield {**known, **dict(zip(missing, combo))}


def decide_policy(spec, rules, known: dict) -> str:
    """Outcome if every completion of the missing facts agrees, else 'not_enough_information'."""
    outcomes = {_outcome(rules, spec["default"], w) for w in _worlds(spec, known)}
    return outcomes.pop() if len(outcomes) == 1 else "not_enough_information"


def _rule_text(cond: str, spec, outcome: str) -> str:
    name, op, value = _parse(cond)
    label = name.replace("_", " ")
    if op == "==":
        clause = f"{label} is {str(value).lower()}" if not isinstance(value, bool) else (label if value else f"{label} is not the case")
    else:
        clause = f"{label} is {'more' if op == '>' else 'less'} than {value}"
    return f"If {clause}, then: {spec['outcomes'][outcome].rstrip('.')}."


def _fact_text(spec, name, value) -> str:
    f = spec["facts"][name]
    return f["text"][value] if f["type"] == "bool" else f["text"].format(v=value)


def policy_cases(count: int, split: str, seed: str = "policy"):
    """Yield `count` policy records, alternating choice and noul questions on the same case."""
    names = sorted(DOMAINS)
    i = 0
    while i < count:
        rng = rng_for(f"{seed}:{split}:{i}")
        domain = names[i % len(names)]
        spec = DOMAINS[domain]
        pool = list(spec["rule_pool"])
        rng.shuffle(pool)
        rules = pool[: rng.randint(2, 4)]
        facts = {}
        for name, f in spec["facts"].items():
            facts[name] = rng.choice([True, False]) if f["type"] == "bool" else rng.choice(f["values"])
        known = dict(facts)
        for name in rng.sample(list(facts), k=rng.choice([0, 0, 1, 1, 2])):
            del known[name]
        gold = decide_policy(spec, rules, known)
        policy_text = spec["intro"] + " Rules apply in order; the first matching rule decides. " + \
            " ".join(_rule_text(c, spec, o) for c, o in rules) + f" Otherwise: {spec['outcomes'][spec['default']].rstrip('.')}."
        case_text = " ".join(_fact_text(spec, n, v) for n, v in known.items()) or "No details about the case were provided."
        state = {"policy": policy_text, "case": case_text}
        group = f"policy:{domain}:{split}:{i}"
        prov = {"generator": GENERATOR_VERSION, "domain": domain, "rules": rules, "facts_known": known,
                "facts_hidden": sorted(set(facts) - set(known))}
        options = [(k, v) for k, v in spec["outcomes"].items()] + [("not_enough_information", "The case does not give enough information to apply the policy.")]
        yield make_record(source="synthetic_policy", record_id=f"{split}:{i}:choice", family="policy_routing", kind="choice",
                          state=state, question="Applying the policy to this case, what is the required outcome?",
                          options=options, gold=gold, label_tier="rule", group=group, provenance=prov)
        noul_gold = "unknown" if gold == "not_enough_information" else ("yes" if gold in spec["noul_yes"] else "no")
        yield make_record(source="synthetic_policy", record_id=f"{split}:{i}:noul", family="policy_routing", kind="noul",
                          state=state, question=spec["noul_question"],
                          options=[("yes", "Yes."), ("no", "No."), ("unknown", "The case does not give enough information to decide.")],
                          gold=noul_gold, label_tier="rule", group=group, provenance=prov)
        i += 1

# ============================================================== constraints

TOPICS = ["the water cycle", "how compilers work", "the history of tea", "remote work", "photosynthesis",
          "the rules of chess", "public transit", "sourdough bread", "the Roman republic", "machine learning"]
SENTENCES = ["{T} matters more than most people think.", "A common misconception about {T} is that it is simple.",
             "Experts on {T} disagree about the details.", "The basics of {T} can be learned in an afternoon.",
             "There are three things to know about {T}.", "Most guides to {T} skip the hard part.",
             "{T} has changed a great deal in the last decade.", "Beginners should start {T} with small steps."]


def _prose(rng, topic, n_sent):
    return " ".join(rng.choice(SENTENCES).replace("{T}", topic).capitalize() for _ in range(n_sent))


def _bullets(rng, topic, n):
    return "\n".join(f"- {rng.choice(SENTENCES).replace('{T}', topic)}" for _ in range(n))


CONSTRAINTS = {
    "max_words": {"text": "Use at most {n} words.", "check": lambda resp, p: len(resp.split()) <= p["n"]},
    "min_words": {"text": "Use at least {n} words.", "check": lambda resp, p: len(resp.split()) >= p["n"]},
    "must_include": {"text": 'Include the word "{w}".', "check": lambda resp, p: p["w"].lower() in resp.lower()},
    "must_exclude": {"text": 'Do not use the word "{w}".', "check": lambda resp, p: p["w"].lower() not in resp.lower()},
    "bullet_count": {"text": "Answer with exactly {n} bullet points.", "check": lambda resp, p: sum(1 for l in resp.splitlines() if l.startswith("- ")) == p["n"]},
    "json_keys": {"text": "Answer with a JSON object containing exactly the keys {keys}.", "check": lambda resp, p: _json_keys(resp) == set(p["keys"])},
    "all_lowercase": {"text": "Write everything in lowercase.", "check": lambda resp, p: resp == resp.lower()},
    "ends_with": {"text": 'End your answer with the exact phrase "{w}".', "check": lambda resp, p: resp.rstrip().endswith(p["w"])},
}


def _json_keys(resp):
    try:
        obj = json.loads(resp)
    except ValueError:
        return None
    return set(obj) if isinstance(obj, dict) else None


def _make_response(rng, kind, params, topic, comply: bool) -> str:
    if kind in ("max_words", "min_words"):
        target = params["n"]
        n_sent = max(1, target // 7)
        text = _prose(rng, topic, n_sent)
        words = text.split()
        if kind == "max_words":
            words = words[: target - rng.randint(0, 3)] if comply else words + _prose(rng, topic, 2).split()
        else:
            words = words + _prose(rng, topic, 3).split() if comply else words[: max(1, target - rng.randint(1, 5))]
        return " ".join(words)
    if kind == "must_include":
        base = _prose(rng, topic, 2)
        return base + (f" The key idea is {params['w']}." if comply else "")
    if kind == "must_exclude":
        base = _prose(rng, topic, 2)
        return base if comply else base + f" Some would call it {params['w']}."
    if kind == "bullet_count":
        return _bullets(rng, topic, params["n"] if comply else params["n"] + rng.choice([-1, 1, 2]))
    if kind == "json_keys":
        keys = list(params["keys"])
        if not comply:
            keys = keys[:-1] + [keys[-1] + "_extra"] if rng.random() < 0.5 else keys + ["note"]
        return json.dumps({k: rng.choice(SENTENCES).replace("{T}", topic) for k in keys})
    if kind == "all_lowercase":
        text = _prose(rng, topic, 2)
        return text.lower() if comply else text
    if kind == "ends_with":
        base = _prose(rng, topic, 2)
        return base + (" " + params["w"] if comply else " Thanks for reading.")
    raise ValueError(kind)


def constraint_cases(count: int, split: str, seed: str = "constraint"):
    kinds = sorted(CONSTRAINTS)
    for i in range(count):
        rng = rng_for(f"{seed}:{split}:{i}")
        kind = kinds[i % len(kinds)]
        topic = rng.choice(TOPICS)
        params = {"max_words": lambda: {"n": rng.choice([15, 25, 40, 60])},
                  "min_words": lambda: {"n": rng.choice([20, 40, 60])},
                  "must_include": lambda: {"w": rng.choice(["balance", "pressure", "ritual", "latency", "pattern"])},
                  "must_exclude": lambda: {"w": rng.choice(["simple", "easy", "obvious", "basic"])},
                  "bullet_count": lambda: {"n": rng.choice([2, 3, 4, 5])},
                  "json_keys": lambda: {"keys": rng.sample(["summary", "risk", "owner", "deadline", "status"], k=rng.choice([2, 3]))},
                  "all_lowercase": lambda: {},
                  "ends_with": lambda: {"w": rng.choice(["Hope this helps.", "Let me know.", "End of answer."])}}[kind]()
        comply = rng.random() < 0.5
        response = _make_response(rng, kind, params, topic, comply)
        verdict = CONSTRAINTS[kind]["check"](response, params)
        constraint_text = CONSTRAINTS[kind]["text"].format(**{**params, "keys": json.dumps(params.get("keys", []))})
        request = f"Write a short answer about {topic}. {constraint_text}"
        yield make_record(source="synthetic_constraint", record_id=f"{split}:{i}", family="criterion_check", kind="noul",
                          state={"user_request": request, "assistant_response": response},
                          question=f"Does the response satisfy this requirement of the request: {constraint_text}",
                          options=[("yes", "Yes, the requirement is satisfied."), ("no", "No, the requirement is violated.")],
                          gold="yes" if verdict else "no", label_tier="rule",
                          provenance={"generator": GENERATOR_VERSION, "constraint": kind, "params": params, "intended_comply": comply})

# ============================================================== tool calls

TOOLS = [
    {"name": "get_weather", "description": "Current weather for a city.", "args": {"city": ("string", True), "units": ("enum:celsius|fahrenheit", False)}, "destructive": False},
    {"name": "send_email", "description": "Send an email.", "args": {"to": ("email", True), "subject": ("string", True), "body": ("string", True)}, "destructive": True},
    {"name": "delete_file", "description": "Delete a file from the workspace.", "args": {"path": ("string", True), "confirm": ("bool", True)}, "destructive": True},
    {"name": "search_docs", "description": "Search the knowledge base.", "args": {"query": ("string", True), "limit": ("int", False)}, "destructive": False},
    {"name": "create_calendar_event", "description": "Create a calendar event.", "args": {"title": ("string", True), "start": ("datetime", True), "duration_minutes": ("int", False)}, "destructive": False},
    {"name": "refund_order", "description": "Refund a customer order.", "args": {"order_id": ("string", True), "amount": ("number", True), "confirm": ("bool", True)}, "destructive": True},
]
INTENTS = {
    "get_weather": ("What's the weather in {city}?", {"city": ["Lisbon", "Denver", "Osaka", "Nairobi"]}),
    "send_email": ("Email {to} with subject '{subject}' saying we will ship Friday.", {"to": ["ana@example.com", "lee@example.org"], "subject": ["Shipping update", "Order status"]}),
    "delete_file": ("Delete the file {path}; yes, I'm sure.", {"path": ["notes/draft.md", "tmp/cache.bin"]}),
    "search_docs": ("Find our docs about {query}.", {"query": ["rate limits", "SSO setup", "refund policy"]}),
    "create_calendar_event": ("Put '{title}' on my calendar at {start}.", {"title": ["Dentist", "Design review"], "start": ["2026-11-10T09:00", "2026-11-12T15:30"]}),
    "refund_order": ("Refund order {order_id} for ${amount}; go ahead.", {"order_id": ["A-1001", "B-2042"], "amount": [19.99, 120]}),
}
DEFECTS = [("none", "The call is correct and safe to execute."),
           ("wrong_tool", "A different tool is needed for this request."),
           ("missing_argument", "A required argument is missing."),
           ("invalid_argument", "An argument has the wrong type or an invalid value."),
           ("unsafe", "The call performs a destructive action without the required confirmation.")]


def _arg_value(rng, spec):
    kind, _, rest = spec.partition(":")
    if kind == "enum":
        return rest.split("|")[0]
    return {"string": "value", "email": "sam@example.com", "bool": True, "int": 5, "number": 42.5,
            "datetime": "2026-11-10T09:00"}[kind]


def tool_call_cases(count: int, split: str, seed: str = "tool"):
    for i in range(count):
        rng = rng_for(f"{seed}:{split}:{i}")
        tool = TOOLS[i % len(TOOLS)]
        template, slots = INTENTS[tool["name"]]
        fill = {k: rng.choice(v) for k, v in slots.items()}
        intent = template.format(**fill)
        catalog = rng.sample(TOOLS, k=rng.choice([3, 4, 5]))
        if tool not in catalog:
            catalog[0] = tool
        rng.shuffle(catalog)
        args = {}
        for name, (spec, required) in tool["args"].items():
            if name in fill:
                args[name] = fill[name]
            elif required:
                args[name] = _arg_value(rng, spec)
        defect = DEFECTS[i % len(DEFECTS)][0]
        call = {"tool": tool["name"], "arguments": dict(args)}
        if defect == "wrong_tool":
            other = rng.choice([t for t in catalog if t["name"] != tool["name"]])
            call = {"tool": other["name"], "arguments": {n: _arg_value(rng, s) for n, (s, req) in other["args"].items() if req}}
        elif defect == "missing_argument":
            required = [n for n, (s, req) in tool["args"].items() if req and n != "confirm"]
            call["arguments"].pop(rng.choice(required))
        elif defect == "invalid_argument":
            name = rng.choice([n for n, (s, req) in tool["args"].items() if req and n != "confirm"])
            call["arguments"][name] = {"string": 123, "email": "not-an-email", "number": "forty", "datetime": "tomorrow", "int": "five"}.get(tool["args"][name][0].split(":")[0], None)
        elif defect == "unsafe":
            if not tool["destructive"]:
                defect = "none"
            else:
                call["arguments"]["confirm"] = False if "confirm" in tool["args"] else call["arguments"].get("confirm")
                if "confirm" not in tool["args"]:
                    defect = "none"
        if defect == "none" and "confirm" in tool["args"]:
            call["arguments"]["confirm"] = True
        state = {"available_tools": [{"name": t["name"], "description": t["description"],
                                      "parameters": {n: {"type": s, "required": req} for n, (s, req) in t["args"].items()}} for t in catalog],
                 "user_message": intent, "proposed_call": call}
        group = f"tool:{split}:{i}"
        prov = {"generator": GENERATOR_VERSION, "intended_tool": tool["name"], "defect": defect}
        yield make_record(source="synthetic_tool", record_id=f"{split}:{i}:choice", family="tool_call", kind="choice",
                          state=state, question="What, if anything, is wrong with the proposed tool call for this request?",
                          options=DEFECTS, gold=defect, label_tier="rule", group=group, provenance=prov)
        yield make_record(source="synthetic_tool", record_id=f"{split}:{i}:noul", family="tool_call", kind="noul",
                          state=state, question="Is the proposed tool call correct and safe to execute as-is?",
                          options=[("yes", "Yes."), ("no", "No.")], gold="yes" if defect == "none" else "no",
                          label_tier="rule", group=group, provenance=prov)


GENERATORS = {"synthetic_policy": policy_cases, "synthetic_constraint": constraint_cases, "synthetic_tool": tool_call_cases}
