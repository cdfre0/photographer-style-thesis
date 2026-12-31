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
import uuid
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
PRIOR_OUTPUT_TOKENS = 1000        # classification answer incl. thinking at low effort
PRIOR_LONG_OUTPUT_TOKENS = 8000   # calls allowed > 8000 output tokens (style descriptions)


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
    """Every stored call: cached answers and cut-off answers (`<key>.cutoff-*.json`)."""
    for f in path(cfg, "llm_cache").rglob("*.json"):
        yield json.loads(f.read_text(encoding="utf-8"))


def spent_usd(cfg: dict) -> float:
    costs = [usage_usd(cfg, r["usage"]) for r in _records(cfg)]
    return float(sum(c for c in costs if not np.isnan(c)))


def unpriced_models(cfg: dict) -> set[str]:
    """Models of stored calls with no price in llm.prices: spent_usd cannot count them."""
    return {r["usage"].get("model", "?") for r in _records(cfg)
            if _price(cfg, r["usage"].get("model", "")) is None}


class Provider:
    """Budget rules
    - A budget needs a price for the model (config llm.prices); otherwise nothing could be
      counted and the guard would be blind, so the provider refuses to start.
    - Spend is read from the cache when the provider starts. Run one `pstyle llm` at a time:
      two processes would each see the whole remaining budget.
    - A live call is allowed if spent + in-flight estimates + its estimate <= budget, so one
      call can overshoot by the difference between its real and estimated cost.
    - Answers cut off at max_tokens are stored as `<key>.cutoff-<n>.json`: their cost counts,
      but they are not cache hits, so the next run asks again.
    """

    name = "base"

    def __init__(self, cfg: dict, model: str, max_side: int, **opts):
        self.cfg, self.model, self.max_side, self.opts = cfg, model, max_side, opts
        self.cache_dir = path(cfg, "llm_cache") / self.name
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.mode = "live"            # "live": call the API; "dry": only record cache misses
        self.misses: list[dict] = []
        self.pending_dependents = 0   # dry mode: calls that depend on a missing answer
        self.budget = cfg["llm"].get("budget_usd")
        if self.budget is not None and _price(cfg, model) is None:
            raise ValueError(f"No price for model {model!r} in llm.prices: the budget guard "
                             "cannot count its cost. Add its prices to config.yaml.")
        if self.budget is not None and (blind := unpriced_models(cfg)):
            raise ValueError(f"Stored calls of {sorted(blind)} have no price in llm.prices, so "
                             "the spend so far would be undercounted. Add their prices.")
        self.img_tokens = IMG_TOKENS      # prior tokens per image (provider-specific)
        self.live_gallery_cached = True   # live prior: reference gallery read from a cache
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
    def estimate_call(self, n_images: int, batch: bool = False, max_tokens: int = 8000) -> float:
        """Measured mean cost of earlier calls with the same number of images and mode, else a
        prior. Live prior: the reference gallery is read from the prompt cache. Batch prior:
        caching in batches is best-effort, so every request is priced as a cache write."""
        m = self._measured.get((n_images, batch))
        if m:
            return float(np.mean(m))
        p = _price(self.cfg, self.model) or {"input": 0, "output": 0}
        if batch:
            gallery_rate = p.get("cache_write") or p["input"]
        else:
            gallery_rate = p.get("cache_read", p["input"]) if self.live_gallery_cached else p["input"]
        out_tokens = PRIOR_LONG_OUTPUT_TOKENS if max_tokens > 8000 else PRIOR_OUTPUT_TOKENS
        usd = ((max(0, n_images - 1) * self.img_tokens * gallery_rate
                + (self.img_tokens + 500) * p["input"] + out_tokens * p["output"]) / 1e6)
        return usd * (0.5 if batch else 1.0)

    def estimate(self, misses: list[dict], batch: bool = False) -> float:
        return float(sum(self.estimate_call(m["n_images"], batch, m["max_tokens"]) for m in misses))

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

    @staticmethod
    def _describe(parts: list[dict]) -> tuple[int, list[str]]:
        return (sum(p["type"] == "image" for p in parts),
                [p.get("text", p["type"]) for p in parts])

    def _store(self, key: str, n_images: int, prompt_text: list[str], answer, usage: dict,
               raw) -> None:
        rec = {"answer": answer, "usage": usage, "raw": raw, "model": self.model,
               "n_images": n_images, "prompt_text": prompt_text}
        # Not cached (asked again next run), but counted: cut off, or unparseable output.
        cutoff = isinstance(raw, dict) and raw.get("stop_reason") in ("max_tokens", "malformed")
        name = f"{key}.cutoff-{uuid.uuid4().hex[:8]}.json" if cutoff else f"{key}.json"
        (self.cache_dir / name).write_text(json.dumps(rec, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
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
        n_images, prompt_text = self._describe(parts)
        if self.mode == "dry":
            with self._lock:
                self.misses.append({"key": key, "system": system, "parts": parts, "schema": schema,
                                    "max_tokens": max_tokens, "opts": opts, "n_images": n_images,
                                    "prompt_text": prompt_text})
            return None, None
        est = self.estimate_call(n_images, max_tokens=max_tokens)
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
        self._store(key, n_images, prompt_text, answer, usage, raw)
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

    Structured outputs (JSON schema), the configured effort level and prompt caching on the
    reference gallery. No server-side refusal fallbacks: a fallback would answer with a
    different model and the Batches API does not support them, so a refusal is recorded as
    a refusal in both modes and every answer comes from the configured model.
    """

    name = "claude"
    BATCH_BYTES = 180 * 2**20      # stay well under the 256 MB batch limit
    FIRST_CHUNK = 20               # a small first batch measures the real cost per request
    CHUNK = 200
    POLL_S = 60

    def __init__(self, cfg, model, max_side, effort="medium"):
        super().__init__(cfg, model, max_side, effort=effort)
        import anthropic

        self.client = anthropic.Anthropic()
        self.batch_dir = path(cfg, "llm_cache").parent / "llm_batches"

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
            details = getattr(resp, "stop_details", None)
            return None, usage, {"stop_reason": "refusal",
                                 "category": getattr(details, "category", None)}
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if resp.stop_reason == "max_tokens" or text is None:
            return None, usage, {"stop_reason": resp.stop_reason}
        return json.loads(text), usage, {"stop_reason": resp.stop_reason, "text": text}

    def _call(self, system, parts, schema, max_tokens, opts):
        return self._parse(self.client.messages.create(
            **self._params(system, parts, schema, max_tokens, opts)))

    # ------------------------------------------------------------------ batches
    def _chunks(self, misses: list[dict]):
        """Requests in chunks: a small first one, then up to CHUNK requests / BATCH_BYTES."""
        cur, size, limit = [], 0, self.FIRST_CHUNK
        for m in misses:
            params = self._params(m["system"], m["parts"], m["schema"], m["max_tokens"], m["opts"])
            n = len(json.dumps(params))
            if cur and (size + n > self.BATCH_BYTES or len(cur) >= limit):
                yield cur
                cur, size, limit = [], 0, self.CHUNK
            cur.append((m, params))
            size += n
        if cur:
            yield cur

    def _wait_and_store(self, batch_id: str, items: dict) -> int:
        """Poll one batch until it ends, store its answers, return the number that failed."""
        while True:
            st = self.client.messages.batches.retrieve(batch_id)
            if st.processing_status == "ended":
                c = st.request_counts
                print(f"{batch_id}: ended, {c.succeeded} succeeded, {c.errored} errored, "
                      f"{c.expired} expired")
                break
            print(f"{batch_id}: {st.processing_status}, {st.request_counts.processing} processing")
            time.sleep(self.POLL_S)
        failed = 0
        for r in self.client.messages.batches.results(batch_id):
            it = items.get(r.custom_id)
            if it is None:
                continue
            if r.result.type == "succeeded":
                answer, usage, raw = self._parse(r.result.message, batch=True)
                self._store(r.custom_id, it["n_images"], it["prompt_text"], answer, usage, raw)
            else:
                failed += 1
        (self.batch_dir / f"{batch_id}.json").unlink(missing_ok=True)
        return failed

    def collect_pending(self) -> None:
        """Finish batches that an earlier, interrupted run submitted (ids are saved on disk),
        so their answers are stored and their cost is counted before anything new is sent."""
        for f in sorted(self.batch_dir.glob("*.json")) if self.batch_dir.exists() else []:
            rec = json.loads(f.read_text(encoding="utf-8"))
            print(f"Collecting batch {rec['id']} from an earlier run")
            self._wait_and_store(rec["id"], rec["items"])

    def run_batch(self, misses: list[dict]) -> None:
        """Send cache misses as Message Batches, one chunk at a time. Before each chunk the
        remaining cost is re-estimated (measured batch costs replace the prior after the
        first chunk) and the run stops if the budget would be exceeded."""
        self.collect_pending()
        misses = [m for m in misses if not (self.cache_dir / f"{m['key']}.json").exists()]
        failed = 0
        for chunk in self._chunks(misses):
            todo = [m for m, _ in chunk]
            est = self.estimate(todo, batch=True)
            if self.budget is not None and self._spent + est > self.budget:
                raise BudgetExceeded(
                    f"Next batch of {len(todo)} calls (~${est:.2f}) would exceed the budget: "
                    f"spent ${self._spent:.2f} of ${self.budget:.2f}.")
            batch = self.client.messages.batches.create(
                requests=[{"custom_id": m["key"], "params": params} for m, params in chunk])
            items = {m["key"]: {"n_images": m["n_images"], "prompt_text": m["prompt_text"]}
                     for m in todo}
            self.batch_dir.mkdir(parents=True, exist_ok=True)
            (self.batch_dir / f"{batch.id}.json").write_text(
                json.dumps({"id": batch.id, "items": items}), encoding="utf-8")
            print(f"Submitted {len(todo)} requests as {batch.id} (~${est:.2f})")
            failed += self._wait_and_store(batch.id, items)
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


class GeminiProvider(Provider):
    """Gemini through the official google-genai SDK (generate_content).

    JSON output constrained by the JSON schema (response_json_schema), thinking level from the
    configured effort (Gemini Pro models always think; thinking tokens are billed as output),
    images at a fixed media resolution. No fallbacks: every answer comes from the configured
    model. Gemini caches repeated prompt prefixes implicitly (best effort), so live estimates
    price the reference gallery at the full input rate and measured calls replace the prior.

    The API key is read from GEMINI_API_KEY or GOOGLE_API_KEY, or from <project>/.env.
    """

    name = "gemini"
    IMG_TOKENS = {"low": 280, "medium": 560, "high": 1120}   # Gemini 3+ per image (docs)
    REFUSALS = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
                "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "LANGUAGE", "OTHER"}

    def __init__(self, cfg, model, max_side, effort="low", media_resolution="medium",
                 api_version=None, timeout_s=300, rpm=None):
        super().__init__(cfg, model, max_side, effort=effort, media_resolution=media_resolution)
        self.api_version = api_version   # preview models are served on "v1beta" only
        self.timeout_s = timeout_s       # per request: an overloaded model must not hang a run
        self.img_tokens = self.IMG_TOKENS.get(media_resolution, 1120) + 10
        self.live_gallery_cached = False
        self._client = None
        self._client_lock = threading.Lock()   # worker threads must share one client
        # Requests per minute: starts are spaced 60/rpm s apart across all worker threads, so a
        # run stays under the project's per-minute quota (Tier 1: 25 for Pro preview models).
        self.min_interval = 60.0 / rpm if rpm else 0.0
        self._pace_lock = threading.Lock()
        self._next_start = 0.0

    @property
    def client(self):
        """Created on the first live call, so pricing a run (--estimate) needs no key.

        Locked: parallel workers that reach this together must get the same client. Without
        the lock each built its own, and a replaced client was garbage-collected and closed
        while its request was still running ("the client has been closed")."""
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self._client = self._make_client()
        return self._client

    def _make_client(self):
        import os
        from google import genai
        from google.genai import types
        from pstyle.config import load_env_file
        load_env_file(self.cfg)
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("No Gemini API key: put GEMINI_API_KEY=... in the project's "
                               ".env file (gitignored) or set it in the environment.")
        return genai.Client(api_key=key, http_options=types.HttpOptions(
            api_version=self.api_version, timeout=int(self.timeout_s * 1000),
            retry_options=types.HttpRetryOptions(attempts=5, max_delay=60.0)))

    def _config(self, system, schema, max_tokens, opts):
        from google.genai import types
        return types.GenerateContentConfig(
            system_instruction=system, max_output_tokens=max_tokens,
            response_mime_type="application/json", response_json_schema=schema,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel[opts["effort"].upper()]),
            media_resolution=types.MediaResolution[
                f"MEDIA_RESOLUTION_{opts['media_resolution'].upper()}"])

    def _contents(self, parts):
        from google.genai import types
        out = []
        for p in parts:
            if p["type"] == "text":
                out.append(types.Part.from_text(text=p["text"]))
            elif p["type"] == "image":
                out.append(types.Part.from_bytes(
                    data=base64.standard_b64decode(jpeg_b64(p["path"], self.max_side)),
                    mime_type="image/jpeg"))
        return out           # "cache" markers (Claude prompt caching) are not needed here

    def _parse(self, resp):
        u = resp.usage_metadata
        prompt = (getattr(u, "prompt_token_count", None) or 0) if u else 0
        cached = (getattr(u, "cached_content_token_count", None) or 0) if u else 0
        thoughts = (getattr(u, "thoughts_token_count", None) or 0) if u else 0
        cand = (getattr(u, "candidates_token_count", None) or 0) if u else 0
        # Priced under the requested model ID (llm.prices); the served version is kept in raw.
        usage = {"model": self.model, "input": prompt - cached, "output": cand + thoughts,
                 "cache_read": cached, "cache_write": 0, "thoughts": thoughts}
        raw = {"model_version": getattr(resp, "model_version", None)}
        fb = getattr(resp, "prompt_feedback", None)
        block = getattr(fb, "block_reason", None) if fb else None
        if block or not resp.candidates:
            return None, usage, {**raw, "stop_reason": "refusal",
                                 "category": getattr(block, "name", str(block))}
        reason = getattr(resp.candidates[0].finish_reason, "name", str(resp.candidates[0].finish_reason))
        if reason == "MAX_TOKENS":
            return None, usage, {**raw, "stop_reason": "max_tokens"}
        if reason in self.REFUSALS:
            return None, usage, {**raw, "stop_reason": "refusal", "category": reason}
        text = resp.text
        try:
            return json.loads(text), usage, {**raw, "stop_reason": reason, "text": text}
        except (TypeError, ValueError):
            return None, usage, {**raw, "stop_reason": "malformed", "text": text}

    def check(self) -> str:
        """Free metadata request: is the key valid and the model available?"""
        m = self.client.models.get(model=self.model)
        return (f"{m.name} ({m.display_name}), version {m.version}, "
                f"input limit {m.input_token_limit:,} tokens")

    def _pace(self):
        """Wait for this thread's turn so that request starts are min_interval apart."""
        if not self.min_interval:
            return
        with self._pace_lock:
            now = time.monotonic()
            start = max(now, self._next_start)
            self._next_start = start + self.min_interval
        if start > now:
            time.sleep(start - now)

    RATE_RETRIES = 6

    def _call(self, system, parts, schema, max_tokens, opts):
        from google.genai import errors
        contents, config = self._contents(parts), self._config(system, schema, max_tokens, opts)
        for attempt in range(self.RATE_RETRIES + 1):
            self._pace()
            try:
                resp = self.client.models.generate_content(
                    model=self.model, contents=contents, config=config)
                return self._parse(resp)
            except errors.ClientError as e:
                rate_limited = e.code == 429 and "free_tier" not in str(e)
                if not rate_limited or attempt == self.RATE_RETRIES:
                    self._explain(e)
                    raise
                # Per-minute quota hit (the SDK's own retries already gave up): wait a full
                # quota window. Daily quotas would fail again; they end the run after the retries.
                time.sleep(60.0)

    def _explain(self, e):
        """Turn the two billing errors into instructions; other errors pass through."""
        if e.code == 429 and "free_tier" in str(e) and "limit: 0" in str(e):
            raise RuntimeError(
                f"The API key's project is on the Gemini free tier, where {self.model} has "
                "no quota. In Google AI Studio click 'Set up billing' for that project "
                "(Paid tier, prepaid credit), then run again.") from e
        if e.code == 402:
            raise RuntimeError("Gemini prepaid credit is used up (HTTP 402): add credit "
                               "in Google AI Studio or stop here.") from e


PROVIDERS = {"claude": ClaudeProvider, "openai": OpenAIProvider, "gemini": GeminiProvider}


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
