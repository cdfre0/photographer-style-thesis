"""LLM providers behind one interface, with an on-disk cache of every response.

    answer, usage = provider.complete(system, parts, schema)

`answer` is the parsed JSON, or None if the model refused. Every call is cached under
results/llm_cache/<provider>/<hash>.json, keyed by model, prompt text, schema and the
image bytes, so reruns cost nothing and raw responses are kept for the thesis appendix.

Budget: `llm.budget_usd` in config.yaml is a hard limit on the total spend, summed over the
cache. Every paid call checks it first and raises BudgetExceeded instead of going over.
In mode "dry" a provider makes no calls: cache misses are recorded, so a run can be priced
before it starts and, for Claude, sent as a Message Batch (50% of the normal price).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import threading
import time
from pathlib import Path

import numpy as np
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


class BudgetExceeded(RuntimeError):
    pass


# Image tokens are roughly width * height / 750; a 768 px image is ~520-790 tokens.
IMG_TOKENS = 800
PRIOR_OUTPUT_TOKENS = 1000


def _price(cfg: dict, model: str) -> dict | None:
    prices = cfg["llm"].get("prices", {})
    return next((v for k, v in sorted(prices.items(), key=lambda kv: -len(kv[0]))
                 if model.startswith(k)), None)


def usage_usd(cfg: dict, usage: dict) -> float:
    """Cost of one call from its usage record; batch calls are billed at 50%."""
    p = _price(cfg, usage.get("model", ""))
    if p is None:
        return float("nan")
    usd = sum(usage.get(k, 0) * p[k] for k in ("input", "output", "cache_read", "cache_write")) / 1e6
    return usd * (0.5 if usage.get("batch") else 1.0)


def _records(cfg: dict):
    for f in path(cfg, "llm_cache").rglob("*.json"):
        yield json.loads(f.read_text(encoding="utf-8"))


def spent_usd(cfg: dict) -> float:
    costs = [usage_usd(cfg, r["usage"]) for r in _records(cfg)]
    return float(sum(c for c in costs if not np.isnan(c)))


class Provider:
    name = "base"

    def __init__(self, cfg: dict, model: str, max_side: int, **opts):
        self.cfg, self.model, self.max_side, self.opts = cfg, model, max_side, opts
        self.cache_dir = path(cfg, "llm_cache") / self.name
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.mode = "live"            # "live": call the API; "dry": only record cache misses
        self.misses: list[dict] = []
        self.pending_dependents = 0   # dry mode: calls that depend on a missing answer
        self.budget = cfg["llm"].get("budget_usd")
        self._lock = threading.Lock()
        self._spent = spent_usd(cfg)
        self._reserved = 0.0          # estimated cost of calls in flight (parallel workers)
        self._measured: dict[tuple[int, bool], list[float]] = {}
        for r in _records(cfg):
            u = r["usage"]
            if u.get("model", "").startswith(self.model) and "n_images" in r:
                self._measured.setdefault((r["n_images"], bool(u.get("batch"))), []).append(
                    usage_usd(cfg, u))

    # ------------------------------------------------------------------ cost estimates
    def estimate_call(self, n_images: int, batch: bool = False) -> float:
        """Measured mean cost of earlier calls with the same number of images, else a prior
        that assumes the reference gallery is read from the prompt cache."""
        m = self._measured.get((n_images, batch))
        if m:
            return float(np.mean(m))
        p = _price(self.cfg, self.model) or {"input": 0, "output": 0, "cache_read": 0}
        usd = ((max(0, n_images - 1) * IMG_TOKENS * p.get("cache_read", p["input"])
                + (IMG_TOKENS + 500) * p["input"] + PRIOR_OUTPUT_TOKENS * p["output"]) / 1e6)
        return usd * (0.5 if batch else 1.0)

    def estimate(self, misses: list[dict], batch: bool = False) -> float:
        return float(sum(self.estimate_call(m["n_images"], batch) for m in misses))

    @property
    def spent(self) -> float:
        return self._spent

    # ------------------------------------------------------------------ calls
    def _key(self, system: str, parts: list[dict], schema: dict, opts: dict) -> str:
        h = hashlib.sha256()
        h.update(json.dumps([self.name, self.model, self.max_side, opts, system, schema],
                            sort_keys=True).encode())
        for p in parts:
            if p["type"] == "image":
                h.update(hashlib.sha1(Path(p["path"]).read_bytes()).digest())
            else:
                h.update(json.dumps(p, sort_keys=True).encode())
        return h.hexdigest()

    def _opts(self, effort: str | None) -> dict:
        opts = dict(self.opts)
        if effort and "effort" in opts:
            opts["effort"] = effort
        return opts

    def _store(self, key: str, parts: list[dict], answer, usage: dict, raw) -> None:
        n_images = sum(p["type"] == "image" for p in parts)
        rec = {"answer": answer, "usage": usage, "raw": raw, "model": self.model,
               "n_images": n_images, "prompt_text": [p.get("text", p["type"]) for p in parts]}
        (self.cache_dir / f"{key}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        cost = usage_usd(self.cfg, usage)
        with self._lock:
            if not np.isnan(cost):
                self._spent += cost
                self._measured.setdefault((n_images, bool(usage.get("batch"))), []).append(cost)

    def complete(self, system: str, parts: list[dict], schema: dict, max_tokens: int = 8000,
                 effort: str | None = None):
        opts = self._opts(effort)
        key = self._key(system, parts, schema, opts)
        f = self.cache_dir / f"{key}.json"
        if f.exists():
            rec = json.loads(f.read_text(encoding="utf-8"))
            return rec["answer"], rec["usage"]
        n_images = sum(p["type"] == "image" for p in parts)
        if self.mode == "dry":
            with self._lock:
                self.misses.append({"key": key, "system": system, "parts": parts, "schema": schema,
                                    "max_tokens": max_tokens, "opts": opts, "n_images": n_images})
            return None, None
        est = self.estimate_call(n_images)
        with self._lock:
            if self.budget is not None and self._spent + self._reserved + est > self.budget:
                raise BudgetExceeded(
                    f"LLM budget reached: spent ${self._spent:.2f} of ${self.budget:.2f}. "
                    "Raise llm.budget_usd in config.yaml only if you mean to spend more.")
            self._reserved += est
        try:
            answer, usage, raw = self._call(system, parts, schema, max_tokens, opts)
        finally:
            with self._lock:
                self._reserved -= est
        self._store(key, parts, answer, usage, raw)
        return answer, usage

    def take_misses(self) -> tuple[list[dict], int]:
        """Unique cache misses recorded in dry mode, and the number of calls that depend on
        a missing answer (e.g. classifying from descriptions not written yet). Resets both."""
        with self._lock:
            seen, out = set(), []
            for m in self.misses:
                if m["key"] not in seen:
                    seen.add(m["key"])
                    out.append(m)
            self.misses, deps = [], self.pending_dependents
            self.pending_dependents = 0
        return out, deps

    def _call(self, system, parts, schema, max_tokens, opts):
        raise NotImplementedError

    def run_batch(self, misses: list[dict]) -> None:
        raise NotImplementedError(f"{self.name} has no batch mode; run without --batch.")


class ClaudeProvider(Provider):
    """Claude through the official Anthropic SDK.

    Uses structured outputs (JSON schema), the configured effort level, prompt caching on
    the reference gallery, and server-side refusal fallbacks (live calls only: the Batches
    API does not accept `fallbacks`, so a refused batch request is recorded as refused).
    """

    name = "claude"
    BATCH_BYTES = 180 * 2**20      # stay well under the 256 MB batch limit
    POLL_S = 60

    def __init__(self, cfg, model, max_side, effort="medium"):
        super().__init__(cfg, model, max_side, effort=effort)
        import anthropic

        self.client = anthropic.Anthropic()

    def _params(self, system, parts, schema, max_tokens, opts) -> dict:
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
        return {"model": self.model, "max_tokens": max_tokens, "system": system,
                "messages": [{"role": "user", "content": content}],
                "output_config": {"effort": opts["effort"],
                                  "format": {"type": "json_schema", "schema": schema}}}

    @staticmethod
    def _parse(resp, batch: bool = False):
        u = resp.usage
        usage = {"model": resp.model,
                 "input": u.input_tokens, "output": u.output_tokens,
                 "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0}
        if batch:
            usage["batch"] = True
        if resp.stop_reason == "refusal":
            return None, usage, {"stop_reason": "refusal"}
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if resp.stop_reason == "max_tokens" or text is None:
            return None, usage, {"stop_reason": resp.stop_reason}
        return json.loads(text), usage, {"stop_reason": resp.stop_reason, "text": text}

    def _call(self, system, parts, schema, max_tokens, opts):
        resp = self.client.beta.messages.create(
            **self._params(system, parts, schema, max_tokens, opts),
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        return self._parse(resp)

    def run_batch(self, misses: list[dict]) -> None:
        """Send cache misses as Message Batches, wait, and write the answers to the cache."""
        if not misses:
            return
        est = self.estimate(misses, batch=True)
        if self.budget is not None and self._spent + est > self.budget:
            raise BudgetExceeded(f"Batch of {len(misses)} calls (~${est:.2f}) would exceed the "
                                 f"budget: spent ${self._spent:.2f} of ${self.budget:.2f}.")
        chunks, cur, size = [], [], 0
        for m in misses:
            params = self._params(m["system"], m["parts"], m["schema"], m["max_tokens"], m["opts"])
            n = len(json.dumps(params))
            if cur and size + n > self.BATCH_BYTES:
                chunks.append(cur)
                cur, size = [], 0
            cur.append({"custom_id": m["key"], "params": params})
            size += n
        chunks.append(cur)
        by_key = {m["key"]: m for m in misses}
        ids = [self.client.messages.batches.create(requests=c).id for c in chunks]
        print(f"Submitted {len(misses)} requests in {len(ids)} batch(es): {', '.join(ids)}")
        pending = set(ids)
        while pending:
            time.sleep(self.POLL_S)
            for b in list(pending):
                st = self.client.messages.batches.retrieve(b)
                if st.processing_status == "ended":
                    pending.discard(b)
                    print(f"{b}: ended, {st.request_counts.succeeded} succeeded, "
                          f"{st.request_counts.errored} errored, {st.request_counts.expired} expired")
                else:
                    print(f"{b}: {st.processing_status}, {st.request_counts.processing} processing")
        failed = 0
        for b in ids:
            for r in self.client.messages.batches.results(b):
                m = by_key.get(r.custom_id)
                if m is None:
                    continue
                if r.result.type == "succeeded":
                    answer, usage, raw = self._parse(r.result.message, batch=True)
                    self._store(m["key"], m["parts"], answer, usage, raw)
                else:
                    failed += 1
        if failed:
            print(f"{failed} batch request(s) failed; the live pass will retry them.")


class OpenAIProvider(Provider):
    """OpenAI vision models through the official OpenAI SDK (Chat Completions)."""

    name = "openai"

    def __init__(self, cfg, model, max_side, **_):
        super().__init__(cfg, model, max_side)
        from openai import OpenAI

        self.client = OpenAI()

    def _call(self, system, parts, schema, max_tokens, opts):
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


def cost_summary(cfg: dict) -> float:
    """Sum token usage over the response cache, price it with llm.prices, return total USD."""
    totals: dict[tuple[str, bool], dict[str, float]] = {}
    for r in _records(cfg):
        u = r["usage"]
        t = totals.setdefault((u["model"], bool(u.get("batch"))),
                              {"calls": 0, "input": 0, "output": 0, "cache_read": 0,
                               "cache_write": 0, "usd": 0.0})
        t["calls"] += 1
        for k in ("input", "output", "cache_read", "cache_write"):
            t[k] += u.get(k, 0)
        t["usd"] += usage_usd(cfg, u)
    total = 0.0
    for (model, batch), t in sorted(totals.items()):
        print(f"{model}{' (batch)' if batch else ''}: {t['calls']} calls, {t['input']:,} in, "
              f"{t['output']:,} out, {t['cache_read']:,} cache-read, "
              f"{t['cache_write']:,} cache-write -> ${t['usd']:,.2f}")
        if not np.isnan(t["usd"]):
            total += t["usd"]
    budget = cfg["llm"].get("budget_usd")
    print(f"Total: ${total:,.2f}" + (f" of ${budget:,.2f} budget" if budget else ""))
    return total
