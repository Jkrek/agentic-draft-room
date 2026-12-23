"""Language models behind one method: answer(system, user, options, reason).

`options` is the closed list of things the model may do. A model can never
return anything else, so a bad run is a bad decision, not a parsing error.
"""
import json
import os
import re
import time
from dataclasses import dataclass

FORMAT = (' Answer with JSON: "why" is one short sentence that names the evidence that decided it, '
          '"choice" is exactly one of the options.')


@dataclass
class Reply:
    choice: str
    why: str = ""
    tokens: int = 0
    seconds: float = 0.0


class BudgetReached(Exception):
    """The run has spent what it was allowed to. Its results so far are kept."""


def schema(options, reason):
    props = {"why": {"type": "string"}} if reason else {}
    props["choice"] = {"type": "string", "enum": list(options)}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


class Model:
    """Subclasses supply json(system, user, schema) -> (dict or None, tokens)."""
    name = ""
    spent = 0.0  # dollars

    def answer(self, system, user, options, reason=True):
        start = time.perf_counter()
        ask = f"{user}\nOptions: {', '.join(options)}"
        data, tokens = self.json(system + FORMAT, ask, schema(options, reason))
        if data is None and reason:  # the reason ran past the length limit: ask for the choice alone
            data, more = self.json(system + FORMAT, ask, schema(options, False))
            tokens += more
        if data is None or data.get("choice") not in options:
            raise ValueError(f"not an option: {data}")
        return Reply(data["choice"], data.get("why", ""), tokens, time.perf_counter() - start)


class Local(Model):
    """A GGUF model on this machine, through llama.cpp. Free, and the same
    input gives the same output."""

    def __init__(self, path, threads=None):
        from llama_cpp import Llama
        self.name = str(path).rsplit("/", 1)[-1].removesuffix(".gguf")
        self.llm = Llama(model_path=str(path), n_ctx=4096, n_threads=threads, seed=7, verbose=False)

    def json(self, system, user, shape):
        for key in ("why", "name"):
            if key in shape["properties"]:
                shape["properties"][key]["maxLength"] = 200
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object", "schema": shape}, temperature=0, max_tokens=160)
        try:
            data = json.loads(out["choices"][0]["message"]["content"])
        except ValueError:
            data = None
        return data, out["usage"]["total_tokens"]


# Dollars per million tokens, input and output, for prompts under 100,000
# tokens. https://platform.claude.com/docs/en/about-claude/pricing, 2026-12-22.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-6": (2.0, 10.0), "claude-opus-5-6": (4.0, 20.0)}


def clean_key(key):
    """The key without anything a paste can add. Says what is wrong with one
    that cannot work, and never repeats any of it: logs here are public."""
    inside = re.search(r"sk-ant-(?!oat|admin|sid)[\w-]{70,}", key)  # with anything pasted around it
    if inside:
        return inside.group()
    key = key.strip()
    looks_like = {"sk-ant-oat": "a Claude subscription token", "sk-ant-admin": "an admin key, which cannot call Claude",
                  "apikey_": "the key's ID", "wrkspc_": "a workspace ID", "org_": "an organization ID", "user_": "a user ID",
                  "gh": "a GitHub token", "github_": "a GitHub token", "sk-ant-sid": "a sign-in session, which should be kept private: sign out of claude.ai to cancel it",
                  "sk-": "a key from another company, such as OpenAI",
                  "aiza": "a Google key", "xai-": "an xAI key", "gsk_": "a Groq key", "hf_": "a Hugging Face token", "http": "a web address"}
    if not key:
        problem = "it is empty"
    elif any(c.isspace() for c in key):
        problem = "it has a space or line break inside it, so it is a phrase or more than one thing"
    elif "..." in key or "\u2026" in key or "*" in key:
        problem = "it is the shortened version from the keys list, not the full key"
    elif not key.startswith("sk-ant-") or key.startswith(("sk-ant-oat", "sk-ant-admin", "sk-ant-sid")):
        kind = next((what for start, what in looks_like.items() if key.lower().startswith(start)), None)
        size = "much shorter than" if len(key) < 80 else "about as long as" if len(key) < 130 else "much longer than"
        problem = f"it looks like {kind}" if kind else f"sk-ant- is nowhere in it, and it is {size} a real key"
    elif len(key) < 77:
        problem = "it is too short, so part of it is missing"
    else:
        problem = ""
    if problem:
        raise SystemExit(f"ANTHROPIC_API_KEY cannot be used: {problem}. Get one at https://platform.claude.com/settings/keys")
    return key


class Claude(Model):
    """Claude through the API, with your key in ANTHROPIC_API_KEY. Stops when
    it has spent `cap` dollars. Answers can differ from run to run."""

    def __init__(self, name, cap, client=None):
        if name not in PRICES:
            raise ValueError(f"no price on file for {name}; add it to PRICES so the cap works")
        if client is None:
            from anthropic import Anthropic
            client = Anthropic(api_key=clean_key(os.environ.get("ANTHROPIC_API_KEY", "")), max_retries=6)
        self.name, self.cap, self.client = name, cap, client

    def json(self, system, user, shape):
        if self.spent >= self.cap:
            raise BudgetReached(f"${self.spent:.2f} spent of ${self.cap:.2f}")
        out = self.client.messages.create(
            model=self.name, max_tokens=4000, system=system, messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema", "schema": shape}})
        used = out.usage
        rate_in, rate_out = PRICES[self.name]
        self.spent += (used.input_tokens * rate_in + used.output_tokens * rate_out) / 1e6
        data = None
        if out.stop_reason == "end_turn":
            data = json.loads(next(b.text for b in out.content if b.type == "text"))
        return data, used.input_tokens + used.output_tokens


class Scripted(Model):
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


def load(name, cap):
    return Local(name) if str(name).endswith(".gguf") else Claude(name, cap)
