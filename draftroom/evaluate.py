"""Run policies on past decisions and score them.

  python -m draftroom.evaluate run --model model.gguf --cases 60
  python -m draftroom.evaluate report results/qwen.jsonl
  python -m draftroom.evaluate gate results/qwen.jsonl new.jsonl

Every case is played twice with the four players in opposite orders. One line
is written per decision, and a stopped run picks up where it left off.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from . import cases as bank
from .policies import AGENTS, BASELINES, POLICIES


def play(policy, case, flip, model):
    shown = bank.orders(case)[flip]
    d = POLICIES[policy](shown, model)
    return {"case": case.id, "policy": policy, "flip": flip, "shown": d.pick, "player": shown.order[d.pick],
            "hit": shown.hit(d.pick), "calls": d.calls, "tokens": d.tokens, "seconds": round(d.seconds, 2), "steps": d.steps}


def run(model, out, limit=None, policies=tuple(AGENTS), shard=(1, 1), log=print):
    """shard=(2, 6) plays the second sixth, so machines can split a run."""
    out = Path(out)
    done = {(r["case"], r["policy"], r["flip"]) for r in read(out)} if out.exists() else set()
    todo = [(p, c, f) for c in bank.load(limit)[shard[0] - 1::shard[1]] for p in policies for f in (0, 1) if (c.id, p, f) not in done]
    with out.open("a", encoding="utf-8") as fh:
        for i, (p, c, f) in enumerate(todo, 1):
            fh.write(json.dumps({"model": model.name, **play(p, c, f, model)}) + "\n")
            fh.flush()
            if i % 30 == 0 or i == len(todo):
                log(f"{i}/{len(todo)}", flush=True)


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def _interval(per_case, draws=4000):
    """95% bootstrap interval over cases, not decisions: the two orders of a
    case are the same question."""
    rng = random.Random(7)
    n = len(per_case)
    means = sorted(sum(rng.choices(per_case, k=n)) / n for _ in range(draws))
    return means[int(draws * 0.025)], means[int(draws * 0.975)]


def summarize(rows):
    """{policy: scores}. Baselines are replayed on the same cases."""
    ids = {r["case"] for r in rows}
    if not ids:
        return {}
    rows = list(rows)
    for c in bank.load():
        if c.id in ids:
            rows += [play(p, c, f, None) for p in BASELINES for f in (0, 1)]
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by[r["policy"]][r["case"]][r["flip"]] = r
    rank_hit = {c: (g[0]["hit"] + g[1]["hit"]) / 2 for c, g in by["rank"].items()}
    out = {}
    for policy, games in by.items():
        games = {c: g for c, g in games.items() if len(g) == 2}
        if not games:
            continue
        flat = [r for g in games.values() for r in g.values()]
        hits = {c: (g[0]["hit"] + g[1]["hit"]) / 2 for c, g in games.items()}
        diff = [hits[c] - rank_hit[c] for c in hits]
        out[policy] = {
            "cases": len(games),
            "hit": sum(hits.values()) / len(hits),
            "vs_rank": sum(diff) / len(diff),
            "vs_rank_95": _interval(diff),
            "same_pick_when_flipped": sum(g[0]["player"] == g[1]["player"] for g in games.values()) / len(games),
            "favorite": bank.LETTERS[max(range(4), key=lambda i: sum(r["shown"] == i for r in flat))],
            "favorite_share": max(sum(r["shown"] == i for r in flat) for i in range(4)) / len(flat),
            "calls": sum(r["calls"] for r in flat) / len(flat),
            "tokens": sum(r["tokens"] for r in flat) / len(flat),
            "seconds": sum(r["seconds"] for r in flat) / len(flat),
        }
    return out


NAMES = {"rank": "Best rank (no AI)", "history": "Best base rate (no AI)", "one_shot": "One answer, all evidence",
         "agent": "Agent that picks its tools", "panel": "Three scouts and a manager"}


def table(summary):
    lines = ["| Who picks | Hit rate | vs best rank (95% range) | Same pick when order flips | Most-picked letter (fair is 25%) | Model calls | Seconds |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for p in NAMES:
        if p not in summary:
            continue
        s = summary[p]
        lo, hi = s["vs_rank_95"]
        versus = "" if p == "rank" else f"{100 * s['vs_rank']:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})"
        lines.append(f"| {NAMES[p]} | {100 * s['hit']:.1f}% | {versus} | {100 * s['same_pick_when_flipped']:.0f}% | "
                     f"{s['favorite']}, {100 * s['favorite_share']:.0f}% | {s['calls']:.1f} | {s['seconds']:.1f} |")
    return "\n".join(lines)


HIT_DROP, FLIP_DROP = 0.05, 0.05


def gate(old, new):
    """Reasons the new run is worse than the old one, on the cases both played."""
    shared = {(r["case"], r["policy"]) for r in old} & {(r["case"], r["policy"]) for r in new}
    a = summarize([r for r in old if (r["case"], r["policy"]) in shared])
    b = summarize([r for r in new if (r["case"], r["policy"]) in shared])
    problems = [] if shared else ["the two runs have no cases in common"]
    for p in AGENTS:
        if p in a and p in b:
            if b[p]["hit"] < a[p]["hit"] - HIT_DROP:
                problems.append(f"{p}: hit rate fell from {a[p]['hit']:.1%} to {b[p]['hit']:.1%}")
            if b[p]["same_pick_when_flipped"] < a[p]["same_pick_when_flipped"] - FLIP_DROP:
                problems.append(f"{p}: same pick when flipped fell from {a[p]['same_pick_when_flipped']:.0%} to {b[p]['same_pick_when_flipped']:.0%}")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--out", default="results/run.jsonl")
    r.add_argument("--cases", type=int)
    r.add_argument("--policy", action="append", choices=list(AGENTS))
    r.add_argument("--shard", default="1/1", help="e.g. 2/6")
    p = sub.add_parser("report")
    p.add_argument("runs", nargs="+")
    g = sub.add_parser("gate")
    g.add_argument("old")
    g.add_argument("new")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        from .models import Local
        run(Local(a.model), a.out, a.cases, a.policy or tuple(AGENTS), tuple(map(int, a.shard.split("/"))))
        print(table(summarize(read(a.out))))
    elif a.cmd == "report":
        print(table(summarize([row for path in a.runs for row in read(path)])))
    else:
        problems = gate(read(a.old), read(a.new))
        print("\n".join(problems) or "No worse than before.")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
