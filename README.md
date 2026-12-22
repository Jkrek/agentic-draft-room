# Agentic Draft Room

LLM agents play NFL general manager on 219 real draft decisions, and get graded on how those careers turned out.

It runs on a free model on an ordinary CPU. No API key.

Part of [DraftVision](https://draft.jkrek.com), where the [AI Draft Room](https://draft.jkrek.com/draft-room) lives.

## The question

Does giving a model tools, or more agents, make it decide better? Or does it only cost more?

Each case is four players who were ranked next to each other before the 2010 to 2021 drafts. At least one became a success (a Pro Bowl, three seasons as a starter, or 30 career Approximate Value) and at least one did not. The agent picks one.

This is hard on purpose. Two rules with no AI in them set the bar:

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
- **No looking ahead.** The history tool only counts drafts before the one being decided.
- **Every case is played twice**, with the four players in opposite orders. An agent that changes its pick is reacting to the list, not the players. The version of the panel this project replaces took the first name shown in all 12 of its cases.
- **Agents cannot answer off the menu.** Output is constrained to the legal choices, so a bad run is a bad decision and never a parsing error.
- **Ranges, not only averages.** 219 cases is not many. Results carry a 95% range against the best-rank rule, resampled by case.
- **Published runs are re-scored in CI.** Every decision is saved with its reasoning, and the tests recompute each result from the cases.
- **A pull request that changes an agent replays 60 cases** and fails if the hit rate or the steadiness falls by more than 5 points.

## Results

No agent results are published yet. The first full run comes from the **Evaluate agents** workflow, and its table goes here whether the agents win or lose.

## Run it

```bash
pip install -e '.[local,test]'
pytest
python -m draftroom.evaluate run --model path/to/model.gguf --cases 20
python -m draftroom.evaluate report results/run.jsonl
```

Any chat model in GGUF format works. The workflow uses Qwen3.5 2B, pinned to an exact file. To play all 219 cases for free, run the **Evaluate agents** workflow from the Actions tab: six machines split the work.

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
