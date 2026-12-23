import json

import httpx2 as httpx  # what the SDK uses
import pytest
from anthropic import Anthropic

from draftroom import cases, evaluate, policies, recognize
from draftroom.models import BudgetReached, Claude, clean_key


def fake(reply, tokens=(1000, 100), stop="end_turn", sent=None):
    """The real SDK talking to a pretend server, so the request itself is checked."""
    def serve(request):
        body = json.loads(request.content)
        if sent is not None:
            sent.append(body)
        text = reply(body) if callable(reply) else reply
        return httpx.Response(200, json={
            "id": "m", "type": "message", "role": "assistant", "model": body["model"], "stop_reason": stop, "stop_sequence": None,
            "content": [{"type": "thinking", "thinking": "", "signature": "x"}, {"type": "text", "text": text}],
            "usage": {"input_tokens": tokens[0], "output_tokens": tokens[1]}})
    return Anthropic(api_key="test", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(serve)))


def test_claude_may_only_choose_from_the_menu():
    sent = []
    m = Claude("claude-haiku-5-5", 1, fake('{"why": "w", "choice": "B"}', sent=sent))
    r = m.answer("s", "u", "ABCD")
    assert (r.choice, r.why, r.tokens) == ("B", "w", 1100)
    assert sent[0]["output_config"]["format"]["schema"]["properties"]["choice"]["enum"] == list("ABCD")
    assert not {"temperature", "top_p", "top_k"} & set(sent[0])  # current models refuse these
    assert m.spent == pytest.approx((1000 * 0.10 + 100 * 0.50) / 1e6)


def test_the_cap_stops_a_run_and_keeps_what_it_has(tmp_path):
    out = tmp_path / "r.jsonl"
    m = Claude("claude-opus-5-6", 0.02, fake('{"why": "w", "choice": "A"}'))  # $0.006 a call
    evaluate.run(m, out, 10, ("one_shot",), log=lambda *a, **k: None)
    assert len(evaluate.read(out)) == 4
    with pytest.raises(BudgetReached):
        m.answer("s", "u", "ABCD")


def test_a_model_without_a_price_cannot_run():
    with pytest.raises(ValueError):
        Claude("claude-mystery", 1, object())


def test_a_refusal_is_an_error_not_a_pick():
    with pytest.raises(ValueError):
        policies.one_shot(cases.load(1)[0], Claude("claude-haiku-5-5", 1, fake("no", stop="refusal")))


def test_names_match_across_suffixes_and_accents():
    assert recognize.same_person("Odell Beckham", "Odell Beckham Jr.")
    assert not recognize.same_person("unknown", "Odell Beckham Jr.")
    assert not recognize.same_person("Josh Allen", "Keenan Allen")


def test_recognized_cases_are_scored_apart(tmp_path):
    first, second = cases.load(2)
    who = {first.reveal(0)["name"]}
    out = tmp_path / "n.jsonl"
    sent = []
    m = Claude("claude-haiku-5-5", 1, fake(json.dumps(dict.fromkeys("ABCD", first.reveal(0)["name"])), sent=sent))
    recognize.run(m, out, 2)
    names = evaluate.read(out)
    assert len(names) == 8 and recognize.known_cases(names) == {first.id}
    assert not any(n in body["messages"][0]["content"] for body in sent for n in who)  # it was not told
    rows = [evaluate.play("rank", c, f, None) | {"policy": "one_shot"} for c in (first, second) for f in (0, 1)]
    assert "Without those cases" in evaluate.report(rows, names)


def test_a_pasted_key_is_cleaned_and_a_bad_one_is_explained_without_showing_it():
    good = "sk-ant-api03-" + "x" * 95
    assert clean_key(f" {good}\n") == clean_key(f'export ANTHROPIC_API_KEY="{good}"') == clean_key(f"my key: {good}") == good
    newer = "sk-ant-other01-" + "x" * 90  # the docs only promise sk-ant-
    assert clean_key(newer) == newer
    for bad, why in [("", "empty"), ("sk-ant-oat01-SECRET", "subscription"), ("SECRET", "much shorter"), ("apikey_01SECRET", "ID"), ("sk-ant-api03-R2D...SECRET", "shortened"),
                     ("sk-ant-api03-SECRET", "too short"), ("sk-ant-api03-SEC RET", "space"), ("sk-SECRET", "another company"), ("sk-ant-sid01-SECRET" + "x" * 90, "session")]:
        with pytest.raises(SystemExit) as e:
            clean_key(bad)
        assert why in str(e.value) and "SECRET" not in str(e.value) and "RET" not in str(e.value).replace("SECRET", "")
