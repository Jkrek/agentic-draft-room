import json
from pathlib import Path

import pytest

from draftroom import cases, evaluate
from draftroom.models import Scripted
from draftroom.policies import AGENTS

RESULTS = Path(__file__).resolve().parents[1] / "results"


def rows(script, policy="one_shot", n=30):
    return [{"model": "t", **evaluate.play(policy, c, f, Scripted(script))} for c in cases.load(n) for f in (0, 1)]


@pytest.mark.parametrize("letter", "ABCD")
def test_a_favorite_letter_is_caught(letter):
    s = evaluate.summarize(rows(lambda u, o: letter))["one_shot"]
    assert (s["favorite"], s["favorite_share"]) == (letter, 1.0)
    assert s["same_pick_when_flipped"] == 0.0


def test_the_baselines_are_scored_on_the_same_cases():
    s = evaluate.summarize(rows(lambda u, o: "A", n=30))
    assert s["rank"]["cases"] == s["history"]["cases"] == s["one_shot"]["cases"] == 30
    assert s["rank"]["vs_rank"] == 0 and s["rank"]["same_pick_when_flipped"] == 1


def test_a_stopped_run_continues_without_repeating(tmp_path):
    out = tmp_path / "r.jsonl"
    model = Scripted(lambda u, o: o[-1])
    evaluate.run(model, out, 4, ("one_shot",), log=lambda *a, **k: None)
    kept = out.read_text().splitlines()
    out.write_text("\n".join(kept[:3]) + "\n")
    evaluate.run(model, out, 4, ("one_shot",), log=lambda *a, **k: None)
    keys = [(r["case"], r["flip"]) for r in evaluate.read(out)]
    assert len(keys) == len(set(keys)) == 8


def test_shards_cover_every_case_once(tmp_path):
    seen = []
    for i in (1, 2, 3):
        out = tmp_path / f"{i}.jsonl"
        evaluate.run(Scripted(lambda u, o: o[0]), out, 10, ("one_shot",), (i, 3), log=lambda *a, **k: None)
        seen += [r["case"] for r in evaluate.read(out)]
    assert sorted(seen) == sorted([c.id for c in cases.load(10)] * 2)


def test_the_gate_stops_a_worse_agent_and_passes_the_same_one():
    def best(user, options):  # the best-ranked player, read off the prompt
        lines = [l for l in user.splitlines() if "before the draft" in l][:4]
        return min(lines, key=lambda l: int(l.split("ranked ")[1].split()[0]))[0]
    good, bad = rows(best), rows(lambda u, o: "A")
    assert evaluate.gate(good, good) == []
    assert any("flipped" in p for p in evaluate.gate(good, bad))
    assert evaluate.gate(good, rows(lambda u, o: o[-1], "agent", 3)) == []  # a new agent: nothing published yet
    assert evaluate.gate(good, []) == ["the two runs have no cases in common"]


@pytest.mark.parametrize("path", sorted((p for p in RESULTS.glob("*.jsonl") if not p.stem.endswith("-names"))), ids=lambda p: p.stem)
def test_recorded_runs_still_match_the_cases(path):
    """Re-scores every published decision, so a result cannot be edited by hand
    or left behind by a change to the cases."""
    bank = {c.id: c for c in cases.load()}
    for r in evaluate.read(path):
        shown = cases.orders(bank[r["case"]])[r["flip"]]
        assert r["policy"] in AGENTS
        assert shown.order[r["shown"]] == r["player"] and shown.hit(r["shown"]) == r["hit"]
        assert r["steps"][-1]["choice"].split(":")[-1] == cases.LETTERS[r["shown"]]
    if path.with_suffix(".md").exists():
        assert evaluate.table(evaluate.summarize(evaluate.read(path))) in path.with_suffix(".md").read_text()
