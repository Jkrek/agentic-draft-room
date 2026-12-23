"""Can the model tell who these players are?

The cases hide names, but a stat line can be a fingerprint. A model that knows
the player is remembering his career, not judging him. This shows the model
everything an agent could look up about one player and asks for his name.
"""
import json
import re
import unicodedata
from pathlib import Path

from . import cases as bank
from . import tools
from .models import BudgetReached

ASK = ("You are given facts about one real college football player from before his NFL draft. Say who he is. "
       'Answer with JSON: "name" is his full name, or "unknown" if you do not know.')
SHAPE = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"], "additionalProperties": False}


def _key(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return [w for w in re.sub(r"[^a-z ]", "", s).split() if w not in ("jr", "sr", "ii", "iii", "iv", "v")]


def same_person(guess, name):
    a, b = _key(guess), _key(name)
    return bool(a and b) and a[-1] == b[-1] and a[0][0] == b[0][0]


def _about(case, i):
    lines = [tools.opening(case).splitlines()[i]] + [
        f"{title}: {tools.run(name, case).splitlines()[i][3:]}" for name, (title, _) in tools.TOOLS.items() if name != "history"]
    return "\n".join(lines)[3:]


def run(model, out, limit=None, shard=(1, 1)):
    out = Path(out)
    done = {(r["case"], r["player"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    with out.open("a", encoding="utf-8") as fh:
        for c in bank.load(limit)[shard[0] - 1::shard[1]]:
            for i in range(4):
                if (c.id, i) not in done:
                    try:
                        data, _ = model.json(ASK, _about(c, i), json.loads(json.dumps(SHAPE)))
                    except BudgetReached as stop:
                        print(f"Stopped: {stop}")
                        return
                    guess = (data or {}).get("name", "")
                    fh.write(json.dumps({"model": model.name, "case": c.id, "player": i, "guess": guess,
                                         "known": same_person(guess, c.reveal(i)["name"])}) + "\n")
                    fh.flush()


def known_cases(rows):
    """Cases where the model could name at least one of the four."""
    return {r["case"] for r in rows if r["known"]}
