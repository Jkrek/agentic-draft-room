"""Language models behind one method: answer(system, user, options, reason).

`options` is the closed list of things the model may do. A model can never
return anything else, so a bad run is a bad decision, not a parsing error.
"""
import json
import time
from dataclasses import dataclass


@dataclass
class Reply:
    choice: str
    why: str = ""
    tokens: int = 0
    seconds: float = 0.0


def schema(options, reason):
    props = {"why": {"type": "string", "maxLength": 200}} if reason else {}
    props["choice"] = {"type": "string", "enum": list(options)}
    return {"type": "object", "properties": props, "required": list(props)}


FORMAT = (' Answer with JSON: "why" is one short sentence that names the evidence that decided it, '
          '"choice" is exactly one of the options.')


class Local:
    """A GGUF model on this machine, through llama.cpp. Free, and the same
    input gives the same output."""

    def __init__(self, path, threads=None):
        from llama_cpp import Llama
        self.name = str(path).rsplit("/", 1)[-1].removesuffix(".gguf")
        self.llm = Llama(model_path=str(path), n_ctx=4096, n_threads=threads, seed=7, verbose=False)

    def answer(self, system, user, options, reason=True):
        start = time.perf_counter()
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system + FORMAT},
                      {"role": "user", "content": f"{user}\nOptions: {', '.join(options)}"}],
            response_format={"type": "json_object", "schema": schema(options, reason)},
            temperature=0, max_tokens=160)
        text = out["choices"][0]["message"]["content"]
        try:
            data = json.loads(text)
        except ValueError:  # the reason ran past the token limit: ask for the choice alone
            if not reason:
                raise
            again = self.answer(system, user, options, reason=False)
            return Reply(again.choice, "", out["usage"]["total_tokens"] + again.tokens, time.perf_counter() - start)
        if data["choice"] not in options:
            raise ValueError(f"not an option: {data['choice']}")
        return Reply(data["choice"], data.get("why", ""), out["usage"]["total_tokens"], time.perf_counter() - start)


class Scripted:
    """Plays back a list of choices, or calls a function. For tests."""
    name = "scripted"

    def __init__(self, script):
        self.script = script if callable(script) else iter(script)
        self.seen = []

    def answer(self, system, user, options, reason=True):
        self.seen.append((system, user, tuple(options)))
        choice = self.script(user, options) if callable(self.script) else next(self.script)
        if choice not in options:
            raise ValueError(f"not an option: {choice}")
        return Reply(choice, "because", len(user) // 4, 0.0)
