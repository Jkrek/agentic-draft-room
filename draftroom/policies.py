"""Ways to make the pick. Each takes (case, model) and returns a Decision."""
from dataclasses import dataclass, field

from . import tools
from .cases import LETTERS, base_rate

GOAL = ("You are an NFL general manager choosing one of four prospects. Pick the one most likely to have a "
        "successful NFL career. The letters are in no particular order. A lower pre-draft rank is better.")
MAX_LOOKS = 3


@dataclass
class Decision:
    pick: int
    steps: list = field(default_factory=list)  # what happened, in order, for replay
    calls: int = 0
    tokens: int = 0
    seconds: float = 0.0

    def ask(self, who, model, system, user, options):
        r = model.answer(system, user, options)
        self.calls += 1
        self.tokens += r.tokens
        self.seconds += r.seconds
        self.steps.append({"who": who, "choice": r.choice, "why": r.why})
        return r


# ── No model: what an agent has to beat ──

def rank(case, model=None):
    """Take the best-ranked player."""
    return Decision(min(range(4), key=lambda i: case.players[i]["rank"]))


def history(case, model=None):
    """Take the player whose position and rank have worked out most often."""
    def rate(p):
        won, n = base_rate(p["position"], p["rank"], case.year)
        return (won + 2) / (n + 4)  # four imaginary players, so 1 of 1 is not 100%
    return Decision(max(range(4), key=lambda i: (rate(case.players[i]), -case.players[i]["rank"])))


# ── With a model ──

def one_shot(case, model):
    """Everything at once, one answer."""
    d = Decision(-1)
    pages = "\n\n".join(f"{title.capitalize()}\n{tools.run(name, case)}" for name, (title, _) in tools.TOOLS.items())
    r = d.ask("General manager", model, GOAL, f"{tools.opening(case)}\n\n{pages}\n\nWho do you pick?", LETTERS)
    d.pick = LETTERS.index(r.choice)
    return d


def similar(case, model=None):
    """Take the player whose 40 most similar predecessors did best."""
    return Decision(max(range(4), key=lambda i: (case.players[i]["similar"][0], -case.players[i]["rank"])))


def agent(case, model, menu_of=tools.TOOLS):
    """Decides what to look up, reads it, and picks when it has seen enough."""
    d, seen, notes = Decision(-1), [], tools.opening(case)
    while True:
        left = [t for t in menu_of if t not in seen] if len(seen) < MAX_LOOKS else []
        menu = "".join(f"\nlook:{t} = {menu_of[t][0]}" for t in left)
        picks = [f"pick:{a}" for a in LETTERS]
        if not seen:  # small models pick on rank alone unless the first move is to look
            ask, options = f"{notes}\n\nWhat do you want to look up first?{menu}", [f"look:{t}" for t in left]
        elif left:
            ask = f"{notes}\n\nMake your pick, or look up {MAX_LOOKS - len(seen)} more.{menu}"
            options = picks + [f"look:{t}" for t in left]
        else:
            ask, options = f"{notes}\n\nTime is up. Make the pick.", picks
        r = d.ask("Agent", model, GOAL, ask, options)
        kind, what = r.choice.split(":")
        if kind == "pick":
            d.pick = LETTERS.index(what)
            return d
        seen.append(what)
        notes += f"\n\n{menu_of[what][0].capitalize()}\n{tools.run(what, case)}"


def agent_similar(case, model):
    """The same agent with one more tool on its menu."""
    return agent(case, model, {**tools.TOOLS, **tools.EXTRA})


SCOUTS = {"Tape scout": ("final_season", "career"), "Testing scout": ("testing", "background"), "Historian": ("history", "recruiting")}


def panel(case, model):
    """Three scouts who each see different evidence, then a manager who sees
    their votes and reasons but not their evidence."""
    d, votes = Decision(-1), []
    for who, topics in SCOUTS.items():
        pages = "\n\n".join(f"{tools.TOOLS[t][0].capitalize()}\n{tools.run(t, case)}" for t in topics)
        r = d.ask(who, model, f"{GOAL} You are the {who.lower()}.", f"{tools.opening(case)}\n\n{pages}\n\nWho do you recommend?", LETTERS)
        votes.append(f"{who} recommends {r.choice}: {r.why}")
    r = d.ask("General manager", model, GOAL, f"{tools.opening(case)}\n\nYour scouts:\n" + "\n".join(votes) + "\n\nWho do you pick?", LETTERS)
    d.pick = LETTERS.index(r.choice)
    return d


BASELINES = {"rank": rank, "history": history, "similar": similar}
AGENTS = {"one_shot": one_shot, "agent": agent, "panel": panel, "agent_similar": agent_similar}
POLICIES = {**BASELINES, **AGENTS}
