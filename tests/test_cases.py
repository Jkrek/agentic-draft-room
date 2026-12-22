import json

from draftroom import cases, tools
from draftroom.policies import POLICIES
from draftroom.models import Scripted


def test_every_case_has_a_right_and_a_wrong_answer():
    bank = cases.load()
    assert len(bank) > 200
    assert all(0 < sum(c.hit(i) for i in range(4)) < 4 for c in bank)


def test_the_two_orders_are_opposites_and_keep_the_answers_attached():
    for c in cases.load(40):
        a, b = cases.orders(c)
        assert a.order == b.order[::-1]
        for shown in (a, b):
            for i, original in enumerate(shown.order):
                assert shown.players[i] is c.players[original]
                assert shown.hit(i) == c.hit(original)


def test_the_shuffle_does_not_favor_the_best_player():
    first = [cases.orders(c)[0].order[0] for c in cases.load()]
    assert all(0.15 < first.count(i) / len(first) < 0.35 for i in range(4))


def test_base_rates_never_use_the_same_or_a_later_draft(monkeypatch):
    rows = [[2012, "WR", 20, 1]] * 6 + [[2014, "WR", 20, 0]] * 50 + [[2015, "WR", 20, 0]] * 50
    monkeypatch.setattr(cases, "_data", lambda: {"history": rows, "cases": []})
    assert cases.base_rate("WR", 20, 2014) == (6, 6)


def test_no_prompt_carries_a_name_a_school_a_year_or_an_outcome():
    """The model may have read about these players. It must not know who they are."""
    first = lambda user, options: options[0]
    for c in cases.load(60):
        model = Scripted(first)
        for policy in POLICIES.values():
            policy(c, model)
        seen = " ".join(system + user for system, user, _ in model.seen) + " ".join(tools.run(t, c) for t in tools.TOOLS)
        for i in range(4):
            who = c.reveal(i)
            assert who["name"] not in seen and who["college"] not in seen, who
        assert str(c.year) not in " ".join(w for w in seen.split() if not w.strip(",").isdigit())
        assert "success\"" not in seen and "career_av" not in seen


def test_the_data_file_keeps_answers_apart_from_evidence():
    for c in json.loads(cases.DATA.read_text())["cases"]:
        for p in c["players"]:
            assert not {"name", "college", "success", "career_av", "draft_pick"} & set(p)
