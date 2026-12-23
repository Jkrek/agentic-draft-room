"""Can the model tell who these players are?

The cases hide names, but a stat line can be a fingerprint. A model that knows
the player is remembering his career, not judging him. This shows the model
everything an agent could look up about a case and asks who the four men are.
"""
import json
import re
import unicodedata
from pathlib import Path

from . import cases as bank
from . import tools
from .models import BudgetReached

ASK = ("You are given facts about four real college football players, from before their NFL drafts. Say who each one is. "
       'Answer with JSON: for each letter his full name, or "unknown" if you do not know.')
SHAPE = {"type": "object", "properties": {a: {"type": "string"} for a in bank.LETTERS},
         "required": list(bank.LETTERS), "additionalProperties": False}


def _key(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return [w for w in re.sub(r"[^a-z ]", "", s).split() if w not in ("jr", "sr", "ii", "iii", "iv", "v")]


def same_person(guess, name):
    a, b = _key(guess), _key(name)
    return bool(a and b) and a[-1] == b[-1] and a[0][0] == b[0][0]


def _about(case):
    """Everything an agent could look up, for all four."""
    pages = [f"{title.capitalize()}\n{tools.run(name, case)}" for name, (title, _) in tools.TOOLS.items() if name != "history"]
    return "\n\n".join([tools.opening(case), *pages])


def run(model, out, limit=None, shard=(1, 1)):
    out = Path(out)
    done = {json.loads(line)["case"] for line in out.read_text().splitlines()} if out.exists() else set()
    with out.open("a", encoding="utf-8") as fh:
        for c in bank.load(limit)[shard[0] - 1::shard[1]]:
            if c.id in done:
                continue
            shown = bank.orders(c)[0]
            try:
                data, _ = model.json(ASK, _about(shown), json.loads(json.dumps(SHAPE)))
            except BudgetReached as stop:
                print(f"Stopped: {stop}")
                return
            for i, letter in enumerate(bank.LETTERS):
                guess = (data or {}).get(letter, "")
                fh.write(json.dumps({"model": model.name, "case": c.id, "player": shown.order[i], "guess": guess,
                                     "known": same_person(guess, shown.reveal(i)["name"])}) + "\n")
            fh.flush()


def known_cases(rows):
    """Cases where the model could name at least one of the four."""
    return {r["case"] for r in rows if r["known"]}
