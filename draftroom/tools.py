"""What an agent can look up. Each tool returns one line per player."""
from .cases import LETTERS, base_rate


def _facts(d):
    known = [f"{k} {v}" for k, v in d.items() if v is not None]
    return ", ".join(known) or "nothing on file"


def _field(name):
    return lambda case: [_facts(p[name]) for p in case.players]


def _history(case):
    out = []
    for p in case.players:
        won, n = base_rate(p["position"], p["rank"], case.year)
        out.append(f"{won} of {n} similar past picks succeeded" if n >= 5 else "too few similar past picks")
    return out


TOOLS = {
    "testing": ("combine results", _field("testing")),
    "final_season": ("last college season", _field("final_season")),
    "career": ("college career totals", _field("career")),
    "recruiting": ("high school recruiting", _field("recruiting")),
    "background": ("body size, age and team", lambda c: [_facts({**p["body"], **p["background"]}) for p in c.players]),
    "history": ("how past players at the same position and rank turned out", _history),
}


# Built later, for the agent that gets one more tool. Kept out of TOOLS so the
# published runs of the other agents stay comparable.
EXTRA = {
    "similar": ("how the 40 most similar past players turned out, matched on rank, college production, recruiting and age",
                lambda c: [f"{won} of {n} succeeded ({won / n:.0%})" for won, n in (p["similar"] for p in c.players)]),
}


def run(name, case):
    return "\n".join(f"{a}: {line}" for a, line in zip(LETTERS, {**TOOLS, **EXTRA}[name][1](case)))


def opening(case):
    """What every policy starts with."""
    return "\n".join(f"{a}: {p['position']}, ranked {p['rank']} before the draft" for a, p in zip(LETTERS, case.players))
