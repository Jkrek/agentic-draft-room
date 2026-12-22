"""Build data/cases.json from DraftVision's outcome table.

  python scripts/build_cases.py path/to/DraftVision/training_data/combine_outcomes.csv

A case is four players ranked next to each other before their draft, at least
one of whom became an NFL success and at least one of whom did not. What the
agents may see is under "players"; who they were and what happened is under
"answer", which draftroom.cases never puts in a prompt.
"""
import csv
import json
import sys
from pathlib import Path

FIRST, LAST = 2010, 2021  # later classes have not had time to succeed or fail
TOP = 100
OUT = Path(__file__).resolve().parents[1] / "data" / "cases.json"


def number(value, digits=1):
    try:
        x = round(float(value), digits)
    except (TypeError, ValueError):
        return None
    return int(x) if x == int(x) else x


STATS = {"pass_yds": "passing yards", "pass_td": "passing TDs", "pass_int": "interceptions thrown",
         "rush_yds": "rushing yards", "rush_td": "rushing TDs", "rec": "catches", "rec_yds": "receiving yards",
         "rec_td": "receiving TDs", "tackles": "tackles", "tfl": "tackles for loss", "sacks": "sacks",
         "pd": "passes defended", "def_int": "interceptions"}


def evidence(r):
    def stats(prefix):
        out = {label: number(r[f"{prefix}_{key}"]) for key, label in STATS.items()}
        return {k: v for k, v in out.items() if v}  # zeros and blanks say nothing
    return {
        "position": r["position"],
        "rank": int(r["consensus_rank"]),
        "body": {"height in": number(r["height_in"]), "weight lb": number(r["weight_lb"])},
        "testing": {"40 yard s": number(r["combine_forty"], 2), "vertical in": number(r["vertical"]),
                    "broad jump in": number(r["broad_in"]), "3 cone s": number(r["cone"], 2),
                    "shuttle s": number(r["shuttle"], 2), "bench reps": number(r["bench"])},
        "final_season": stats("fs"),
        "career": stats("car"),
        "recruiting": {"stars": number(r["rec_stars"]), "national rank": number(r["rec_ranking"])},
        "background": {"years in college": number(r["years_in_college"]), "left early": r["early_declare"] == "1" if r["early_declare"] else None,
                       "team strength SP+": number(r["sp_rating"])},
    }


def main(path):
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8"))
            if r["draft_year"] and r["consensus_rank"] and r["nfl_success"] in ("0", "1")]
    cases = []
    for year in range(FIRST, LAST + 1):
        board = sorted((r for r in rows if int(r["draft_year"]) == year and int(r["consensus_rank"]) <= TOP),
                       key=lambda r: int(r["consensus_rank"]))
        for i in range(0, len(board) - 3, 4):
            four = board[i:i + 4]
            hits = [int(r["nfl_success"]) for r in four]
            if 0 < sum(hits) < 4:
                cases.append({"id": f"{year}-{int(four[0]['consensus_rank']):03d}", "year": year,
                              "players": [evidence(r) for r in four],
                              "answer": [{"name": r["name"], "college": r["college"], "success": h, "career_av": number(r["career_av"])}
                                         for r, h in zip(four, hits)]})
    # Past drafts, for the base-rate tool: no names needed.
    history = sorted([int(r["draft_year"]), r["position"], int(r["consensus_rank"]), int(r["nfl_success"])]
                     for r in rows if int(r["draft_year"]) <= LAST and int(r["consensus_rank"]) <= TOP + 25)
    OUT.write_text(json.dumps({"source": "DraftVision combine_outcomes.csv (nflverse, College Football Data API, pre-draft consensus boards)",
                               "success": "Pro Bowl, 3+ seasons as a starter, or 30+ career Approximate Value",
                               "history": history, "cases": cases}, separators=(",", ":")))
    print(f"{len(cases)} cases, {len(history)} past players -> {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])
