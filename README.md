# Agentic Draft Room

LLM agents play NFL general manager on 219 real draft decisions, and get graded on how those careers turned out.

It runs on a free model on an ordinary CPU, no API key needed. It can also run on Claude, with a spending cap.

Part of [DraftVision](https://draft.jkrek.com), where the [AI Draft Room](https://draft.jkrek.com/draft-room) lives.

## The question

Does giving a model tools, or more agents, make it decide better? Or does it only cost more?

Each case is four players who were ranked next to each other before the 2010 to 2021 drafts. At least one became a success (a Pro Bowl, three seasons as a starter, or 30 career Approximate Value) and at least one did not. The agent picks one.

This is hard on purpose. Rules with no AI in them set the bar:

| Rule | Hit rate on all 219 |
| --- | ---: |
| Pick at random | 51.5% |
| Take the best-ranked player | 55.7% |
| Take the player whose position and rank have worked out most often before | 63.5% |

The second rule beats the first by 7.8 points, with a 95% range of +0.0 to +15.5.

## The agents

| | What it does |
| --- | --- |
| **One answer** | Reads all the evidence at once and answers. |
| **Agent** | Starts with position and rank. Chooses what to look up from six tools, one at a time, and picks when it is ready. Three lookups at most. |
| **Panel** | Three scouts each see different evidence and recommend someone. A manager reads their arguments, not their evidence, and decides. |

## What keeps the test honest

- **No names.** Players are letters. Prompts carry no name, school or draft year, because a model may have read how the career went. A [test](tests/test_cases.py) searches every prompt for them.
- **Does the model know them anyway?** A stat line can be a fingerprint, and larger models remember more football. `recognize` shows the model each player's facts and asks for his name. Cases where it names anyone are also scored apart.
- **No looking ahead.** The history tool only counts drafts before the one being decided.
- **Every case is played twice**, with the four players in opposite orders. An agent that changes its pick is reacting to the list, not the players. The report also shows each agent's favorite letter. The version of the panel this project replaces took the first name shown in all 12 of its cases.
- **Agents cannot answer off the menu.** Output is constrained to the legal choices, so a bad run is a bad decision and never a parsing error.
- **Ranges, not only averages.** 219 cases is not many. Results carry a 95% range against the best-rank rule, resampled by case.
- **Published runs are re-scored in CI.** Every decision is saved with its reasoning, and the tests recompute each result from the cases.
- **A pull request that changes an agent replays 60 cases** and fails if the hit rate or the steadiness falls by more than 5 points.

## Results

**Tools beat more agents.** On Claude Haiku 5.5, the agent that chooses what to look up hit 65.5%, about 10 points better than taking the best-ranked player, and better than the panel and the single answer. The panel makes twice as many calls and does no better than draft rank.

**It won by finding the simple rule, not by out-scouting it.** In all 438 games it looked up how similar past players turned out, and in 406 it took the one with the best record. That is the base-rate rule, and the agent is not measurably better than it (+2.1 points, 95% range -1.6 to +5.7).

### Claude Haiku 5.5

| Who picks | Hit rate | vs best rank (95% range) | Same pick when order flips | Most-picked letter (fair is 25%) | Model calls | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Best rank (no AI) | 55.7% |  | 100% | B, 26% | 0.0 | 0.0 |
| Best base rate (no AI) | 63.5% | +7.8 (+0.0 to +15.5) | 100% | A, 26% | 0.0 | 0.0 |
| Best record among similar players (no AI) | 63.9% | +8.2 (+0.5 to +16.0) | 100% | B, 26% | 0.0 | 0.0 |
| One answer, all evidence | 55.7% | +0.0 (-7.1 to +7.3) | 63% | A, 27% | 1.0 | 1.5 |
| Agent that picks its tools | 65.5% | +9.8 (+2.5 to +17.1) | 90% | A, 27% | 2.0 | 2.2 |
| Three scouts and a manager | 55.3% | -0.5 (-4.6 to +3.7) | 69% | B, 28% | 4.0 | 7.2 |

[The run](https://github.com/Jkrek/agentic-draft-room/actions/runs/51235303439) cost $0.56.

### Qwen3.5 2B, free, on a CPU

| Who picks | Hit rate | vs best rank (95% range) | Same pick when order flips | Most-picked letter (fair is 25%) | Model calls | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Best rank (no AI) | 55.7% |  | 100% | B, 26% | 0.0 | 0.0 |
| Best base rate (no AI) | 63.5% | +7.8 (+0.0 to +15.5) | 100% | A, 26% | 0.0 | 0.0 |
| Best record among similar players (no AI) | 63.9% | +8.2 (+0.5 to +16.0) | 100% | B, 26% | 0.0 | 0.0 |
| One answer, all evidence | 49.8% | -5.9 (-11.6 to -0.2) | 32% | C, 44% | 1.0 | 12.0 |
| Agent that picks its tools | 50.0% | -5.7 (-11.9 to +0.7) | 43% | C, 46% | 2.0 | 14.8 |
| Three scouts and a manager | 48.9% | -6.8 (-13.0 to -0.9) | 26% | C, 44% | 4.0 | 31.4 |

[The run](https://github.com/Jkrek/agentic-draft-room/actions/runs/51200936395). None of these beat picking at random (51.5%).

### What the two runs show

- **More evidence made the answer worse.** The single answer sees the same history as the agent, plus everything else, and takes the best record in 231 of 438 games instead of 406. The agent wins by reading one page.
- **The panel is held back by its weakest scouts.** On Haiku the historian alone hits 62.6%, the testing scout 52.1% and the tape scout 46.8%. The manager sides with the historian only about half the time.
- **The small model could not use what it found.** Qwen's agent looked up the same history in 418 games and took the best record in 111, about what chance gives. It also picked the letter C 46% of the time. Haiku has no favorite letter, and keeps its pick 90% of the time when the order flips.
- **Haiku was not remembering.** Shown every fact, it named 9 of the 876 players, in 7 cases. Without those cases the agent hits 64.4%, still about 10 points ahead of draft rank.

### A better lookup did not help

If the agent wins by finding the right page, does a better page make it win by more? The `similar` tool finds the 40 earlier players most like each prospect in rank, college production, recruiting and age. Its recipe was chosen on 827 players who are in no case, so it was never fitted to this test.

- **Used on its own, with no AI, it hits 63.9%.** The position-and-rank rule hits 63.5%. A handful of regressions on every fact in the data landed between 62% and 67%. That looks like about as far as this data goes.
- **The agent with one more tool hit 61.2%**, against 65.5% without it (-4.3 points, 95% range -9.8 to +1.1, so not a sure loss, but no gain).
- **It treated the two histories as alternatives.** In 437 of 438 games it opened one and never the other. Which one depended partly on the order of the names, and its pick held up in 73% of flips instead of 90%.

[The run](https://github.com/Jkrek/agentic-draft-room/actions/runs/51250244485) cost $0.10.

Every decision and its reasoning is in [results/](results).

## Run it

```bash
pip install -e '.[local,test]'
pytest
python -m draftroom.evaluate run --model path/to/model.gguf --cases 20
python -m draftroom.evaluate report results/run.jsonl
```

For Claude, put your key in `ANTHROPIC_API_KEY`. The run stops when it reaches the cap, and running the same command again picks up where it left off:

```bash
pip install -e '.[claude]'
python -m draftroom.evaluate run --model claude-haiku-5-5 --cap 0.50 --cases 20
```

Any chat model in GGUF format works. The workflow uses Qwen3.5 2B, pinned to an exact file. To play all 219 cases, run the **Evaluate agents** workflow from the Actions tab: six machines split the work. Qwen is free; Claude uses the repository's `ANTHROPIC_API_KEY` secret and only runs when started by hand.

`llama-cpp-python` ships a slow generic build. On a CPU, compile it: `CMAKE_ARGS="-DGGML_NATIVE=ON" pip install --no-binary llama-cpp-python llama-cpp-python`.

## Add an agent

Write a function that takes `(case, model)` and returns a `Decision`, and add it to `AGENTS` in [policies.py](draftroom/policies.py). `tools.run(name, case)` gives it evidence; `Decision.ask` makes the call and records it. Test it with `Scripted`, which needs no model.

## Limits

- The four players are close in rank, not options a real team weighed. No team needs are included.
- "Success" is a broad label, and some positions earn it more often than others. The history rule uses that, and an agent with the history tool can too.
- College stats are missing for many players, mostly linemen.
- These results are for one small model. They do not say what a larger one would do.

## Data

`data/cases.json` is built by [`scripts/build_cases.py`](scripts/build_cases.py) from DraftVision's outcome table, which joins nflverse, College Football Data and pre-draft consensus boards.

MIT license.
