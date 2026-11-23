"""The model step: rewrite a question into the handbook's register, then answer from passages or refuse.

Everything else in SourceLens is code. This module holds the only calls to a language model, behind
one small `Provider` interface, so that:

- the cost of a run can be estimated before the first call (`estimate`),
- every call is recorded and replayed for free on a rerun (`ReplayProvider`),
- tests run against a fake provider and never need a key.

The answer format is fixed: cite passages as `[n]`, or say exactly `Not in the handbook.` when no
passage holds the answer. The traps in the gold sets exist to measure that refusal.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

DEFAULT_MODEL = "claude-haiku-5-5"
REFUSAL = "Not in the handbook."

# Dollars per million tokens (input, output), first-party API, prompts under 100k tokens.
PRICING: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}
CHARS_PER_TOKEN = 4.0  # rough, used only for the estimate before a run

REWRITE_SYSTEM = (
    "You rewrite an employee's question into the words a company handbook would use, so that a "
    "search over the handbook finds the page that answers it. Keep the meaning. Prefer the "
    "handbook's nouns (receipt, expense, reimbursement, relocation, probation, harassment, "
    "retaliation, time off, people policies) over everyday phrasing. Output the rewritten question "
    "on one line and nothing else."
)

ANSWER_SYSTEM = (
    "You answer questions from GitLab team members using only the numbered handbook passages "
    "given. Rules: answer in at most three sentences; after each claim cite the passage that "
    f'supports it as [n]; if no passage answers the question, reply exactly "{REFUSAL}" and '
    "nothing else. Never use knowledge from outside the passages."
)

ANSWER_SYSTEM_STRICT = (
    "You answer questions from GitLab team members using only the numbered handbook passages "
    "given. First decide whether one of the passages states the specific fact the question asks "
    "for. A passage on a related topic is not enough, and neither is a rule for a different "
    "situation, place or group of people. If none states it, reply exactly "
    f'"{REFUSAL}" and nothing else: do not describe what the handbook does say instead. '
    "Otherwise answer in at most three sentences and cite the passage that supports each claim "
    "as [n]. Never use knowledge from outside the passages."
)
ANSWER_SYSTEM_PRECISE = ANSWER_SYSTEM_STRICT + (
    " Cite only a passage that itself states the claim it follows; a passage that merely relates "
    "to the topic or repeats the context is not cited. Most answers need one citation; add a "
    "second only when a different passage states a different part of the answer."
)
ANSWER_SYSTEM_GROUNDED = ANSWER_SYSTEM_STRICT + (
    " Write one fact per sentence and put the citation right after it. Cite a passage only for a "
    "fact that passage itself states; never cite a passage for background, and never state a fact "
    "that no passage states."
)
ANSWER_SYSTEM_QUOTED = (
    "You answer questions from GitLab team members using only the numbered handbook passages "
    "given. First decide whether one of the passages states the specific fact the question asks "
    "for. A passage on a related topic is not enough, and neither is a rule for a different "
    "situation, place or group of people. Reply with JSON only, no other text: "
    '{"claims": [{"text": "...", "passage": 1, "quote": "..."}]}. Each claim is one sentence of '
    "the answer, `passage` is the number of the one passage that states it, and `quote` is the "
    "shortest run of words, copied exactly from that passage, that states the claim (at most 200 "
    "characters). Give at most three claims. If no passage states the fact asked for, reply "
    '{"claims": []}. Never use knowledge from outside the passages.'
)
ANSWER_PROMPTS = {
    "quoted": ANSWER_SYSTEM_QUOTED,
    "v0.2.0": ANSWER_SYSTEM,
    "strict": ANSWER_SYSTEM_STRICT,
    "precise": ANSWER_SYSTEM_PRECISE,
    "grounded": ANSWER_SYSTEM_GROUNDED,
}

_CITE = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class Completion:
    """One model reply and what it cost."""

    text: str
    input_tokens: int
    output_tokens: int
    stop_reason: str = "end_turn"
    cached: bool = False


class Provider(Protocol):
    """Anything that can complete a system + user prompt."""

    model: str

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        """Return the model's reply."""
        ...


class AnthropicProvider:
    """The real call. Reads ANTHROPIC_API_KEY from the environment; imports the SDK lazily."""

    billed = True

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "low"):
        self.model = model
        self.effort = effort
        self._client: Any = None

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        """One Messages API call; a safety refusal comes back as an empty text with its stop reason."""
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        r = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort},
        )
        text = "".join(b.text for b in r.content if b.type == "text").strip()
        if r.stop_reason == "refusal":
            text = ""
        return Completion(text, r.usage.input_tokens, r.usage.output_tokens, r.stop_reason or "end_turn")


class CliProvider:
    """The same call through the `claude` command line, billed to a subscription, not API credit.

    The command line adds a short fixed preamble of its own to the system prompt, so token counts
    are higher than the API's and replies can differ slightly; `max_tokens` is not enforced on
    this route. Reported token counts include that preamble and any cached prompt tokens.
    """

    billed = False

    def __init__(self, model: str = DEFAULT_MODEL, binary: str = "claude", timeout: int = 300):
        self.model = model
        self.binary = binary
        self.timeout = timeout

    def command(self, system: str) -> list[str]:
        """The argument array for one call: no tools, no settings, no saved session, our system prompt."""
        return [
            self.binary,
            "-p",
            "--model",
            self.model,
            "--tools",
            "",
            "--no-session-persistence",
            "--setting-sources",
            "",
            "--strict-mcp-config",
            "--system-prompt",
            system,
            "--output-format",
            "json",
        ]

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        """One call; the user prompt goes on stdin; an error reply raises instead of scoring as empty."""
        if shutil.which(self.binary) is None:
            raise RuntimeError(f"{self.binary} is not on PATH")
        r = subprocess.run(
            self.command(system),
            input=user,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            check=False,
        )
        try:
            d = json.loads(r.stdout)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"{self.binary} returned no JSON (exit {r.returncode})") from e
        if d.get("is_error"):
            raise RuntimeError(f"{self.binary}: {str(d.get('result', ''))[:200]}")
        u = d.get("usage", {})
        inp = (
            int(u.get("input_tokens", 0))
            + int(u.get("cache_creation_input_tokens", 0))
            + int(u.get("cache_read_input_tokens", 0))
        )
        text = str(d.get("result", "")).strip()
        stop = d.get("stop_reason") or "end_turn"
        if stop == "refusal":
            text = ""
        return Completion(text, inp, int(u.get("output_tokens", 0)), stop)


class ReplayProvider:
    """Records every completion in a JSONL file and serves repeats from it, so reruns cost nothing.

    With `inner=None` it is replay-only and raises on a prompt it has not seen.
    """

    def __init__(self, path: Path, inner: Provider | None):
        self.path = path
        self.inner = inner
        self.model = inner.model if inner else self._stored_model()
        self.billed = getattr(inner, "billed", True) if inner else False
        self._cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._cache[rec["key"]] = rec

    def _stored_model(self) -> str:
        """The model named by the first record, or 'replay' for an empty file."""
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    return json.loads(line)["model"]
        return "replay"

    def key(self, system: str, user: str, max_tokens: int) -> str:
        """Content hash of everything that determines the reply."""
        h = hashlib.sha256()
        for part in (self.model, system, user, str(max_tokens)):
            h.update(part.encode("utf-8"))
            h.update(b"\0")
        return h.hexdigest()

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        """Serve from the record when possible; otherwise call through and append."""
        k = self.key(system, user, max_tokens)
        if k in self._cache:
            rec = self._cache[k]
            return Completion(
                rec["text"], rec["input_tokens"], rec["output_tokens"], rec["stop_reason"], True
            )
        if self.inner is None:
            raise LookupError(f"no recorded reply for this prompt in {self.path}")
        c = self.inner.complete(system, user, max_tokens=max_tokens)
        rec = {
            "key": k,
            "model": self.model,
            "text": c.text,
            "input_tokens": c.input_tokens,
            "output_tokens": c.output_tokens,
            "stop_reason": c.stop_reason,
        }
        with self._lock:
            self._cache[k] = rec
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return c


class BatchProvider:
    """Serves recorded replies and queues every other prompt as a file, for a run that answers in batches.

    Nothing is called from here. A prompt with no recorded reply is written to `pending/<key>.txt`
    (system prompt, then user prompt) and comes back as an empty completion with stop reason
    `pending`; `missing` counts them, so a caller can stop after a stage, have the queued prompts
    answered by `model` on any route, load the replies with `record`, and run again.
    """

    billed = False

    def __init__(self, path: Path, pending: Path, model: str):
        self.path = path
        self.pending = pending
        self.model = model
        self.missing = 0
        self._replay = ReplayProvider(path, None)
        self._replay.model = model
        self._lock = threading.Lock()

    def complete(self, system: str, user: str, *, max_tokens: int) -> Completion:
        """The recorded reply, or an empty `pending` completion after queueing the prompt."""
        try:
            return self._replay.complete(system, user, max_tokens=max_tokens)
        except LookupError:
            key = self._replay.key(system, user, max_tokens)
            with self._lock:
                self.missing += 1
                self.pending.mkdir(parents=True, exist_ok=True)
                (self.pending / f"{key}.txt").write_text(
                    f"=== REPLY ID: {key[:12]} | ECHO: {echo_words(user)} ===\n\n"
                    f"=== SYSTEM PROMPT ===\n{_wrap(system)}\n\n=== USER MESSAGE ===\n{_wrap(user)}\n",
                    encoding="utf-8",
                )
            return Completion("", 0, 0, "pending")

    def check_reply(self, key: str, raw: str) -> str | None:
        """The reply body when its first line names this prompt's id and echo words, else None.

        A reply written for one prompt and filed under another carries the other prompt's id and
        words, so it is refused instead of recorded.
        """
        first, _, body = raw.strip().partition("\n")
        prompt = (self.pending / f"{key}.txt").read_text(encoding="utf-8")
        user = prompt.split("=== USER MESSAGE ===\n", 1)[-1]
        head, _, echo = first.partition("| ECHO:")
        want = echo_words(user).split()
        got = echo.strip(" =").split()
        if _squash(head) != _squash(f"REPLY ID: {key[:12]}") or not body.strip():
            return None
        g, w = _squash(" ".join(got)), _squash(" ".join(want))
        if len(got) < min(4, len(want)) or not (w.startswith(g) or g.startswith(w)):
            return None
        return body.strip()

    def record(self, key: str, text: str) -> None:
        """Store the reply for a queued prompt and remove it from the queue."""
        rec = {
            "key": key,
            "model": self.model,
            "text": text.strip(),
            "input_tokens": 0,
            "output_tokens": 0,
            "stop_reason": "end_turn",
        }
        with self._lock:
            self._replay._cache[key] = rec
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            (self.pending / f"{key}.txt").unlink(missing_ok=True)


def echo_words(user: str, n: int = 8) -> str:
    """The first `n` words of the question in a user prompt (or of the prompt), for a reply to echo."""
    m = re.search(r"Question: (.+)", user)
    words = re.findall(r"[A-Za-z0-9]+", m.group(1) if m else user)
    return " ".join(words[:n])


def _squash(text: str) -> str:
    """Lowercase letters and digits only, for comparing an echoed line."""
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def _wrap(text: str, width: int = 1500) -> str:
    """Break lines longer than `width` at a space, so a queued prompt reads whole in any viewer."""
    out = []
    for line in text.split("\n"):
        while len(line) > width:
            cut = line.rfind(" ", 0, width)
            cut = cut if cut > 0 else width
            out.append(line[:cut])
            line = line[cut:].lstrip(" ")
        out.append(line)
    return "\n".join(out)


@dataclass
class Ledger:
    """Tokens and dollars spent in one run, cached replies excluded."""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    cached: int = 0
    billed: bool = True

    def add(self, c: Completion) -> None:
        """Record one completion."""
        if c.cached:
            self.cached += 1
            return
        self.calls += 1
        self.input_tokens += c.input_tokens
        self.output_tokens += c.output_tokens

    def dollars(self) -> float:
        """API cost at the first-party list price; 0 for an unknown model or a subscription route."""
        return cost(self.model, self.input_tokens, self.output_tokens) if self.billed else 0.0

    def as_dict(self) -> dict[str, Any]:
        """Plain data for the report."""
        return {
            "model": self.model,
            "calls": self.calls,
            "cached": self.cached,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "billed": self.billed,
            "dollars": round(self.dollars(), 4),
        }


def cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Dollars for a token count on a known model, 0 for an unknown one."""
    if model not in PRICING:
        return 0.0
    i, o = PRICING[model]
    return (input_tokens * i + output_tokens * o) / 1_000_000


def rewrite(provider: Provider, question: str) -> tuple[str, Completion]:
    """The question in the handbook's words; falls back to the original on an empty reply."""
    c = provider.complete(REWRITE_SYSTEM, question, max_tokens=120)
    text = c.text.strip().splitlines()[0].strip() if c.text.strip() else question
    return text, c


def format_passages(rows: list[dict[str, Any]]) -> str:
    """Numbered passages with their page and heading, the way the answer prompt shows them."""
    parts = []
    for i, row in enumerate(rows, start=1):
        where = row["path"].removeprefix("content/handbook/").removeprefix("content/wix/article/")
        if row.get("heading_path"):
            where += " > " + row["heading_path"]
        parts.append(f"[{i}] ({where})\n{row['text'].strip()}")
    return "\n\n".join(parts)


@dataclass
class Answer:
    """What the model said, which passages it cited, and whether it refused."""

    text: str
    citations: list[int] = field(default_factory=list)
    refused: bool = False
    completion: Completion | None = None
    claims: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Plain data for the report."""
        d: dict[str, Any] = {"text": self.text, "citations": self.citations, "refused": self.refused}
        if self.claims:
            d["claims"] = self.claims
        return d


_MD = re.compile(r"[*_`#>]+")
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?|\.\d+")


def _norm(text: str) -> str:
    """Lowercase, markdown marks removed, quotes and dashes unified, whitespace collapsed."""
    t = text.translate(
        str.maketrans(
            {
                "\u2018": "'",
                "\u2019": "'",
                "\u201c": '"',
                "\u201d": '"',
                "\u2013": "-",
                "\u2014": "-",
                "\u00a0": " ",
            }
        )
    )
    return " ".join(_MD.sub("", t).casefold().split())


_WORD_NUMS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}


def _numbers(text: str) -> set[float]:
    """Every number in a text as a float (0.20 matches .20); spelled-out numbers to twenty count."""
    found = {
        float(m.replace(",", ""))
        for m in _NUM.findall(text)
        if m.replace(",", "").replace(".", "", 1).isdigit()
    }
    found |= {float(_WORD_NUMS[w]) for w in re.findall(r"[a-z]+", text.casefold()) if w in _WORD_NUMS}
    return found


def verify_claim(claim: dict[str, Any], rows: list[dict[str, Any]], question: str = "") -> tuple[bool, str]:
    """Check one quoted claim: the passage exists and the quote is in it; flag numbers it cannot find."""
    n, quote, text = claim.get("passage"), claim.get("quote"), claim.get("text")
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= len(rows):
        return False, "no such passage"
    if not isinstance(quote, str) or not isinstance(text, str) or not text.strip():
        return False, "missing quote or text"
    passage = _norm(rows[n - 1]["text"])
    q = _norm(quote)
    if len(q.split()) < 3:
        return False, "quote too short"
    if q not in passage:
        return False, "quote not in passage"
    unchecked = sorted(_numbers(text) - (_numbers(passage) | _numbers(question)))
    if unchecked:
        return True, "ok, number not in passage or question: " + ", ".join(f"{n:g}" for n in unchecked)
    return True, "ok"


def _parse_claims(raw: str) -> list[dict[str, Any]] | None:
    """The claims list from a JSON reply (code fences tolerated), or None when the reply is not that JSON."""
    t = raw.strip()
    if t.startswith("```"):
        t = t.strip("`").removeprefix("json").strip()
    try:
        data = json.loads(t)
    except ValueError:
        return None
    claims = data.get("claims") if isinstance(data, dict) else None
    return [c for c in claims if isinstance(c, dict)] if isinstance(claims, list) else None


def _answer_quoted(
    c: Completion,
    rows: list[dict[str, Any]],
    question: str = "",
    max_claims: int = 3,
    refusal: str = REFUSAL,
) -> Answer:
    """Build the answer from the claims that pass verify_claim; a claim that fails is dropped and recorded."""
    claims = _parse_claims(c.text)
    if claims is None:
        return Answer(
            refusal, [], True, c, [{"verified": False, "reason": "reply was not the JSON asked for"}]
        )
    kept, record = [], []
    for cl in claims[:max_claims]:
        ok, why = verify_claim(cl, rows, question)
        record.append(
            {
                "text": cl.get("text"),
                "passage": cl.get("passage"),
                "quote": cl.get("quote"),
                "verified": ok,
                "reason": why,
            }
        )
        if ok:
            kept.append(cl)
    if not kept:
        return Answer(refusal, [], True, c, record)
    text = " ".join(f"{_CITE.sub('', str(cl['text'])).strip().rstrip('.')} [{cl['passage']}]." for cl in kept)
    cites: list[int] = []
    for cl in kept:
        if cl["passage"] not in cites:
            cites.append(cl["passage"])
    return Answer(text, cites, False, c, record)


def answer(
    provider: Provider,
    question: str,
    rows: list[dict[str, Any]],
    system: str = ANSWER_SYSTEM,
    *,
    max_claims: int | None = None,
    refusal: str = REFUSAL,
) -> Answer:
    """Answer from the passages or refuse; citations are the distinct [n] in order of appearance.

    `max_claims` marks a prompt that asks for quoted claims (the handbook's own does, with three);
    another corpus passes its own prompt and how many claims that prompt allows.
    """
    user = f"Passages:\n\n{format_passages(rows)}\n\nQuestion: {question}"
    if max_claims is None and system == ANSWER_SYSTEM_QUOTED:
        max_claims = 3
    if max_claims is not None:
        c = provider.complete(system, user, max_tokens=600 if max_claims <= 3 else 1500)
        return _answer_quoted(c, rows, question, max_claims, refusal)
    c = provider.complete(system, user, max_tokens=400)
    text = c.text.strip()
    refused = text.rstrip(".").casefold() == refusal.rstrip(".").casefold() or not text
    cites: list[int] = []
    for m in _CITE.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= len(rows) and n not in cites:
            cites.append(n)
    return Answer(text, cites, refused, c)


def estimate(questions: int, passages_chars: int, *, model: str, rewrite_step: bool) -> dict[str, Any]:
    """Tokens and dollars a run would cost before any call is made; deliberately generous."""
    answer_in = (len(ANSWER_SYSTEM) + passages_chars + 200) / CHARS_PER_TOKEN
    answer_out = 150.0
    rewrite_in = (len(REWRITE_SYSTEM) + 200) / CHARS_PER_TOKEN if rewrite_step else 0.0
    rewrite_out = 40.0 if rewrite_step else 0.0
    inp = int(questions * (answer_in + rewrite_in))
    out = int(questions * (answer_out + rewrite_out))
    return {
        "model": model,
        "questions": questions,
        "calls": questions * (2 if rewrite_step else 1),
        "input_tokens": inp,
        "output_tokens": out,
        "dollars": round(cost(model, inp, out), 4),
        "priced": model in PRICING,
    }
