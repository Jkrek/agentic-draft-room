"""Past draft decisions with known results, hidden behind letters."""
import json
import random
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "cases.json"
LETTERS = "ABCD"


@lru_cache(maxsize=1)
def _data():
    return json.loads(DATA.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Case:
    """Four players in the order an agent sees them. `order[i]` is the original
    index of the player shown as letter i, so runs in different orders compare."""
    id: str
    year: int
    players: tuple
    order: tuple
    _answer: tuple = field(repr=False)  # never in a prompt; see tests/test_leaks.py

    def hit(self, i):
        return bool(self._answer[i]["success"])

    def reveal(self, i):
        return self._answer[i]

    def reordered(self, order):
        return Case(self.id, self.year, tuple(self.players[i] for i in order),
                    tuple(self.order[i] for i in order), tuple(self._answer[i] for i in order))


def load(limit=None):
    """Every case, or `limit` of them spread evenly over the years."""
    rows = [Case(c["id"], c["year"], tuple(c["players"]), (0, 1, 2, 3), tuple(c["answer"])) for c in _data()["cases"]]
    if limit and limit < len(rows):
        rows = [rows[int(i * len(rows) / limit)] for i in range(limit)]
    return rows


def orders(case):
    """The same four players twice: shuffled, then the reverse of that. A sound judge picks the same man both times."""
    first = random.Random(case.id).sample(range(4), 4)
    return [case.reordered(first), case.reordered(first[::-1])]


def base_rate(position, rank, year, width=15):
    """(successes, players) at this position and near this rank in EARLIER
    drafts only. An agent in 2014 must not learn from 2016."""
    rows = [ok for y, pos, r, ok in _data()["history"] if y < year and pos == position and abs(r - rank) <= width]
    return sum(rows), len(rows)
