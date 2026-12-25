"""Zero-shot (or few-shot) classification with Claude.

The prompt uses the annotation instruction from the original dataset paper:
label each sentence by its likely effect on the company's stock price, from
an investor's point of view. The model returns JSON with a label and a 0-100
confidence; that "verbalized" confidence is what we test for calibration.

Results are cached to a JSONL file, so a crashed or interrupted run resumes
without paying for the same call twice.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .data import LABEL2ID, LABELS, Example

SYSTEM = (
    "You label sentences from financial news for sentiment, as annotators did for the "
    "Financial PhraseBank. Take the view of an investor: would this sentence, on its own, "
    "likely have a positive, negative, or neutral effect on the company's stock price? "
    "Factual statements without clear good or bad news are neutral. "
    'Reply with JSON only: {"label": "positive"|"neutral"|"negative", "confidence": <0-100>}'
)


def build_messages(text: str, shots: list[Example] | None = None) -> list[dict]:
    msgs: list[dict] = []
    for ex in shots or []:
        msgs.append({"role": "user", "content": f"Sentence: {ex.text}"})
        msgs.append({"role": "assistant", "content": json.dumps({"label": LABELS[ex.label], "confidence": 90})})
    msgs.append({"role": "user", "content": f"Sentence: {text}"})
    return msgs


_LABEL_RE = re.compile(r'"?label"?\s*:\s*"?(positive|neutral|negative)', re.I)
_CONF_RE = re.compile(r'"?confidence"?\s*:\s*"?(\d+(?:\.\d+)?)', re.I)


def parse_reply(reply: str) -> tuple[int | None, float | None]:
    """Parse the model's reply. Tries strict JSON first, then a regex, so a
    reply wrapped in ```json fences or with extra words still parses.
    Returns (label id or None, confidence in [0,1] or None)."""
    cleaned = reply.strip().strip("`")
    cleaned = re.sub(r"^json\s*", "", cleaned, flags=re.I)
    label = conf = None
    try:
        obj = json.loads(cleaned)
        label = str(obj.get("label", "")).lower()
        conf = obj.get("confidence")
    except (json.JSONDecodeError, AttributeError):
        m = _LABEL_RE.search(reply)
        label = m.group(1).lower() if m else None
        c = _CONF_RE.search(reply)
        conf = c.group(1) if c else None
    label_id = LABEL2ID.get(label) if label else None
    try:
        conf_f = min(max(float(conf) / 100.0, 0.0), 1.0) if conf is not None else None
    except (TypeError, ValueError):
        conf_f = None
    return label_id, conf_f


class ClaudeClassifier:
    def __init__(self, model: str = "claude-haiku-5-5", shots: list[Example] | None = None,
                 cache_path: str | Path = "results/llm_cache.jsonl", client=None, workers: int = 4,
                 max_tokens: int = 1024):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self.client, self.model, self.shots = client, model, shots or []
        self.name = f"{model}_{len(self.shots)}shot"
        # max_tokens must leave room for any reasoning the model does before the JSON:
        # a 60-token cap cut off 11% of replies in the first run (all empty, stop_reason max_tokens).
        self.cache_path, self.workers, self.max_tokens = Path(cache_path), workers, max_tokens
        self.cache: dict[str, dict] = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                row = json.loads(line)
                self.cache[row["key"]] = row

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}|{len(self.shots)}|{self.max_tokens}|{text}".encode()).hexdigest()[:16]

    def _call(self, text: str, retries: int = 4) -> dict:
        for attempt in range(retries):
            try:
                t0 = time.perf_counter()
                resp = self.client.messages.create(
                    model=self.model, max_tokens=self.max_tokens, system=SYSTEM,
                    messages=build_messages(text, self.shots),
                )
                reply = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
                return {
                    "reply": reply,
                    "latency_s": round(time.perf_counter() - t0, 3),
                    "input_tokens": resp.usage.input_tokens,
                    "output_tokens": resp.usage.output_tokens,
                    "stop_reason": getattr(resp, "stop_reason", None),
                }
            except Exception as err:  # rate limits / overload: back off and retry
                if attempt == retries - 1:
                    return {"reply": "", "error": repr(err), "latency_s": None,
                            "input_tokens": 0, "output_tokens": 0}
                time.sleep(2 ** attempt)

    def classify(self, texts: list[str]) -> list[dict]:
        todo = [t for t in dict.fromkeys(texts) if self._key(t) not in self.cache]
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(self.workers) as pool, self.cache_path.open("a") as f:
            for text, out in zip(todo, pool.map(self._call, todo)):
                label, conf = parse_reply(out["reply"])
                row = {"key": self._key(text), "model": self.model, "shots": len(self.shots),
                       "text": text, "label": label, "confidence": conf, **out}
                self.cache[row["key"]] = row
                f.write(json.dumps(row) + "\n")
        return [self.cache[self._key(t)] for t in texts]
