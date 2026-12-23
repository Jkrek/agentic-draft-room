import pytest

from draftroom import cases, policies, tools
from draftroom.models import Scripted, schema


@pytest.fixture
def case():
    return cases.orders(cases.load()[10])[0]


def test_the_agent_must_look_before_it_picks_and_sees_what_it_asked_for(case):
    model = Scripted(["look:testing", "look:history", "pick:C"])
    d = policies.agent(case, model)
    assert (d.pick, d.calls) == (2, 3)
    assert not any(o.startswith("pick") for o in model.seen[0][2])
    assert tools.run("testing", case) in model.seen[1][1]
    assert "look:testing" not in model.seen[1][2]  # not offered twice


def test_the_agent_cannot_look_forever(case):
    d = policies.agent(case, Scripted(lambda user, options: options[-1]))  # always the last option: a lookup while there is one
    assert d.calls == policies.MAX_LOOKS + 1
    assert d.steps[-1]["choice"] == "pick:D"


def test_the_manager_hears_the_scouts_but_not_their_evidence(case):
    model = Scripted(["A", "B", "B", "D"])
    d = policies.panel(case, model)
    assert (d.pick, d.calls) == (3, 4)  # free to overrule all three
    last = model.seen[-1][1]
    assert "Tape scout recommends A" in last and "Historian recommends B" in last
    assert tools.run("testing", case) not in last


def test_each_scout_sees_different_evidence():
    topics = [t for pair in policies.SCOUTS.values() for t in pair]
    assert sorted(topics) == sorted(tools.TOOLS)


def test_a_model_cannot_leave_the_menu(case):
    with pytest.raises(ValueError):
        policies.one_shot(case, Scripted(["E"]))
    assert schema(["A", "B"], True)["properties"]["choice"]["enum"] == ["A", "B"]


def test_baselines_ignore_the_order():
    for c in cases.load():
        a, b = cases.orders(c)
        for p in policies.BASELINES.values():
            assert a.order[p(a).pick] == b.order[p(b).pick]


def test_only_the_new_agent_is_offered_the_new_tool(case):
    pick = lambda user, options: options[0]
    old, new = Scripted(pick), Scripted(pick)
    policies.agent(case, old)
    policies.agent_similar(case, new)
    assert "look:similar" not in old.seen[0][2]
    assert "look:similar" in new.seen[0][2]
