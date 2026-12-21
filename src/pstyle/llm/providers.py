"""LLM providers behind one interface, with an on-disk cache of every response.

    answer, usage = provider.complete(system, parts, schema)

`answer` is the parsed JSON, or None if the model refused. Every call is cached under
results/llm_cache/<provider>/<hash>.json, keyed by model, prompt text, schema and the
image bytes, so reruns cost nothing and raw responses are kept for the thesis appendix.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import threading
from pathlib import Path

from PIL import Image

from pstyle.config import path

_IMG_CACHE: dict[tuple[str, int], str] = {}
_LOCK = threading.Lock()


def jpeg_b64(p, max_side: int) -> str:
    key = (str(p), max_side)
    with _LOCK:
        if key in _IMG_CACHE:
            return _IMG_CACHE[key]
    with Image.open(p) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
    data = base64.standard_b64encode(buf.getvalue()).decode("ascii")
    with _LOCK:
        _IMG_CACHE[key] = data
    return data


class Provider:
    name = "base"

    def __init__(self, cfg: dict, model: str, max_side: int, **opts):
        self.cfg, self.model, self.max_side, self.opts = cfg, model, max_side, opts
        self.cache_dir = path(cfg, "llm_cache") / self.name
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, system: str, parts: list[dict], schema: dict) -> str:
        h = hashlib.sha256()
        h.update(json.dumps([self.name, self.model, self.max_side, self.opts, system, schema],
                            sort_keys=True).encode())
        for p in parts:
            if p["type"] == "image":
                h.update(hashlib.sha1(Path(p["path"]).read_bytes()).digest())
            else:
                h.update(json.dumps(p, sort_keys=True).encode())
        return h.hexdigest()

    def complete(self, system: str, parts: list[dict], schema: dict, max_tokens: int = 8000):
        f = self.cache_dir / f"{self._key(system, parts, schema)}.json"
        if f.exists():
            rec = json.loads(f.read_text(encoding="utf-8"))
            return rec["answer"], rec["usage"]
        answer, usage, raw = self._call(system, parts, schema, max_tokens)
        rec = {"answer": answer, "usage": usage, "raw": raw, "model": self.model,
               "prompt_text": [p.get("text", p["type"]) for p in parts]}
        f.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        return answer, usage

    def _call(self, system, parts, schema, max_tokens):
        raise NotImplementedError


class ClaudeProvider(Provider):
    """Claude through the official Anthropic SDK.

    Uses structured outputs (JSON schema), the configured effort level, prompt caching on
    the reference gallery, and server-side refusal fallbacks.
    """

    name = "claude"

    def __init__(self, cfg, model, max_side, effort="medium"):
        super().__init__(cfg, model, max_side, effort=effort)
        import anthropic

        self.client = anthropic.Anthropic()

    def _call(self, system, parts, schema, max_tokens):
        content: list[dict] = []
        for p in parts:
            if p["type"] == "text":
                content.append({"type": "text", "text": p["text"]})
            elif p["type"] == "image":
                content.append({"type": "image", "source": {
                    "type": "base64", "media_type": "image/jpeg",
                    "data": jpeg_b64(p["path"], self.max_side)}})
            elif p["type"] == "cache" and content:
                content[-1]["cache_control"] = {"type": "ephemeral"}
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": self.opts["effort"],
                           "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        u = resp.usage
        usage = {"model": resp.model,
                 "input": u.input_tokens, "output": u.output_tokens,
                 "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0}
        if resp.stop_reason == "refusal":
            return None, usage, {"stop_reason": "refusal"}
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if resp.stop_reason == "max_tokens" or text is None:
            return None, usage, {"stop_reason": resp.stop_reason}
        return json.loads(text), usage, {"stop_reason": resp.stop_reason, "text": text}


class OpenAIProvider(Provider):
    """OpenAI vision models through the official OpenAI SDK (Chat Completions)."""

    name = "openai"

    def __init__(self, cfg, model, max_side, **_):
        super().__init__(cfg, model, max_side)
        from openai import OpenAI

        self.client = OpenAI()

    def _call(self, system, parts, schema, max_tokens):
        content = []
        for p in parts:
            if p["type"] == "text":
                content.append({"type": "text", "text": p["text"]})
            elif p["type"] == "image":
                url = "data:image/jpeg;base64," + jpeg_b64(p["path"], self.max_side)
                content.append({"type": "image_url", "image_url": {"url": url}})
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": content}],
            response_format={"type": "json_schema",
                             "json_schema": {"name": "answer", "schema": schema, "strict": True}},
            max_completion_tokens=max_tokens,
        )
        msg = resp.choices[0].message
        u = resp.usage
        details = getattr(u, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", 0) or 0
        usage = {"model": resp.model, "input": u.prompt_tokens - cached,
                 "output": u.completion_tokens, "cache_read": cached, "cache_write": 0}
        if getattr(msg, "refusal", None) or not msg.content:
            return None, usage, {"refusal": getattr(msg, "refusal", None)}
        return json.loads(msg.content), usage, {"text": msg.content}


PROVIDERS = {"claude": ClaudeProvider, "openai": OpenAIProvider}


def get_provider(cfg: dict, name: str) -> Provider:
    pc = dict(cfg["llm"]["providers"][name])
    model = pc.pop("model")
    if not model:
        raise ValueError(f"Set llm.providers.{name}.model in config.yaml first.")
    return PROVIDERS[name](cfg, model, cfg["llm"]["max_side"], **pc)


def cost_summary(cfg: dict) -> None:
    """Sum token usage over the response cache and price it with llm.prices."""
    prices = cfg["llm"].get("prices", {})
    totals: dict[str, dict[str, float]] = {}
    for f in path(cfg, "llm_cache").rglob("*.json"):
        u = json.loads(f.read_text(encoding="utf-8"))["usage"]
        t = totals.setdefault(u["model"], {"calls": 0, "input": 0, "output": 0,
                                           "cache_read": 0, "cache_write": 0})
        t["calls"] += 1
        for k in ("input", "output", "cache_read", "cache_write"):
            t[k] += u.get(k, 0)
    for model, t in totals.items():
        p = next((v for k, v in prices.items() if model.startswith(k)), None)
        usd = (sum(t[k] * p[k] for k in p) / 1e6) if p else float("nan")
        print(f"{model}: {t['calls']} calls, {t['input']:,} in, {t['output']:,} out, "
              f"{t['cache_read']:,} cache-read, {t['cache_write']:,} cache-write -> ${usd:,.2f}")
