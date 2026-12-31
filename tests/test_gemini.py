"""Gemini provider with a fake client: request shape, usage and cost, refusals, cut-offs, .env."""
import os
from types import SimpleNamespace

import pytest
from PIL import Image

from pstyle.config import load_config, load_env_file
from pstyle.llm.providers import GeminiProvider, usage_usd

SCHEMA = {"type": "object", "properties": {"choice": {"type": "string", "enum": ["A", "B"]}},
          "required": ["choice"]}


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c["_root"] = str(tmp_path)
    c["llm"]["budget_usd"] = 1.0
    return c


@pytest.fixture
def img(tmp_path):
    p = tmp_path / "a.jpg"
    Image.new("RGB", (64, 48), (90, 10, 10)).save(p)
    return p


def response(text='{"choice": "A"}', finish="STOP", block=None, prompt=1000, cached=0,
             cand=20, thoughts=300):
    usage = SimpleNamespace(prompt_token_count=prompt, cached_content_token_count=cached,
                            candidates_token_count=cand, thoughts_token_count=thoughts)
    cands = [] if block else [SimpleNamespace(finish_reason=SimpleNamespace(name=finish))]
    return SimpleNamespace(usage_metadata=usage, candidates=cands, text=text,
                           model_version="gemini-3.1-pro-preview-xyz",
                           prompt_feedback=SimpleNamespace(block_reason=block and
                                                           SimpleNamespace(name=block)))


class FakeModels:
    def __init__(self, resp):
        self.resp, self.requests = resp, []

    def generate_content(self, **kw):
        self.requests.append(kw)
        return self.resp


def provider(cfg, resp):
    p = GeminiProvider(cfg, "gemini-3.1-pro-preview", 768, effort="low", media_resolution="medium")
    p._client = SimpleNamespace(models=FakeModels(resp))
    return p


def test_request_and_usage(cfg, img):
    p = provider(cfg, response(prompt=1000, cached=600, cand=20, thoughts=300))
    ans, usage = p.complete("sys", [{"type": "text", "text": "Who?"},
                                    {"type": "image", "path": str(img)},
                                    {"type": "cache"}], SCHEMA)
    assert ans == {"choice": "A"}
    req = p.client.models.requests[0]
    assert req["model"] == "gemini-3.1-pro-preview" and len(req["contents"]) == 2
    c = req["config"]
    assert c.response_mime_type == "application/json" and c.response_json_schema == SCHEMA
    assert c.thinking_config.thinking_level.name == "LOW"
    assert c.media_resolution.name == "MEDIA_RESOLUTION_MEDIUM"
    assert c.system_instruction == "sys"
    # cached tokens at the cache rate, thinking tokens billed as output
    assert usage == {"model": "gemini-3.1-pro-preview", "input": 400, "output": 320,
                     "cache_read": 600, "cache_write": 0, "thoughts": 300}
    assert usage_usd(cfg, usage) == pytest.approx((400 * 2.0 + 320 * 12.0 + 600 * 0.2) / 1e6)
    assert p.spent == pytest.approx(usage_usd(cfg, usage))


def test_effort_override_for_descriptions(cfg, img):
    p = provider(cfg, response())
    p.complete("sys", [{"type": "image", "path": str(img)}], SCHEMA, effort="medium")
    assert p.client.models.requests[0]["config"].thinking_config.thinking_level.name == "MEDIUM"


def test_blocked_prompt_is_a_cached_refusal(cfg, img):
    p = provider(cfg, response(block="PROHIBITED_CONTENT", cand=0, thoughts=0))
    parts = [{"type": "image", "path": str(img)}]
    assert p.complete("sys", parts, SCHEMA)[0] is None
    p.complete("sys", parts, SCHEMA)
    assert len(p.client.models.requests) == 1                 # cached: not asked again


@pytest.mark.parametrize("finish,text", [("MAX_TOKENS", ""), ("STOP", "not json")])
def test_cutoff_and_malformed_are_counted_not_cached(cfg, img, finish, text):
    p = provider(cfg, response(finish=finish, text=text))
    parts = [{"type": "image", "path": str(img)}]
    assert p.complete("sys", parts, SCHEMA)[0] is None
    p.complete("sys", parts, SCHEMA)
    assert len(p.client.models.requests) == 2                 # asked again
    assert p.spent > 0


def test_estimate_prices_gallery_at_full_input(cfg):
    p = GeminiProvider(cfg, "gemini-3.1-pro-preview", 768, effort="low", media_resolution="medium")
    est = p.estimate_call(n_images=11)                       # 10 references + 1 test image
    tokens_in = 10 * 570 + 570 + 500
    assert est == pytest.approx((tokens_in * 2.0 + 1000 * 12.0) / 1e6)


def test_env_file(cfg, tmp_path, monkeypatch):
    monkeypatch.delenv("PSTYLE_TEST_KEY", raising=False)
    monkeypatch.delenv("PSTYLE_TEST_SET", raising=False)
    monkeypatch.setenv("PSTYLE_TEST_SET", "from-env")
    (tmp_path / ".env").write_text('# comment\nPSTYLE_TEST_KEY="abc123"\nPSTYLE_TEST_SET=from-file\n',
                                   encoding="utf-8")
    load_env_file(cfg)
    assert os.environ["PSTYLE_TEST_KEY"] == "abc123"
    assert os.environ["PSTYLE_TEST_SET"] == "from-env"       # an existing variable wins


def test_missing_key_message(cfg, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    p = GeminiProvider(cfg, "gemini-3.1-pro-preview", 768)
    with pytest.raises(RuntimeError, match=".env"):
        p.client


def test_parallel_first_use_shares_one_client(cfg, monkeypatch):
    """Workers reaching the lazy client together must not each build one (a replaced client
    is closed while its request runs: 'Cannot send a request, as the client has been closed')."""
    import threading
    import time
    from google import genai
    made = []

    class SlowClient:
        def __init__(self, **kw):
            time.sleep(0.05)                                   # widen the race window
            made.append(self)

    monkeypatch.setattr(genai, "Client", SlowClient)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    p = GeminiProvider(cfg, "gemini-3.1-pro-preview", 768)
    start, got = threading.Barrier(8), []

    def use():
        start.wait()
        got.append(p.client)

    threads = [threading.Thread(target=use) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(made) == 1
    assert all(c is made[0] for c in got)


def test_check_uses_free_metadata_call(cfg):
    p = GeminiProvider(cfg, "gemini-3.1-pro-preview", 768)
    got = []
    p._client = SimpleNamespace(models=SimpleNamespace(get=lambda model: got.append(model) or
                                SimpleNamespace(name=f"models/{model}", display_name="Gemini",
                                                version="3.1", input_token_limit=1_000_000)))
    assert "models/gemini-3.1-pro-preview" in p.check() and got == ["gemini-3.1-pro-preview"]


def test_free_tier_quota_error_explains_billing(cfg, img):
    from google.genai import errors
    msg = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message":
           "Quota exceeded for metric: generate_content_free_tier_requests, limit: 0"}}

    class Raising:
        def generate_content(self, **kw):
            raise errors.ClientError(429, msg)

    p = GeminiProvider(cfg, "gemini-3.1-pro-preview", 768)
    p._client = SimpleNamespace(models=Raising())
    with pytest.raises(RuntimeError, match="Set up billing"):
        p.complete("sys", [{"type": "image", "path": str(img)}], SCHEMA)
    assert p.spent == 0


def test_per_minute_rate_limit_waits_and_retries(cfg, img, monkeypatch):
    """A Tier-1 per-minute 429 (not the free tier) waits a quota window and tries again."""
    from google.genai import errors
    import pstyle.llm.providers as prov
    msg = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message":
           "Quota exceeded for metric: generate_requests_per_model, limit: 25 ... on Tier 1"}}
    calls, slept = [], []

    class FlakyThenOk(FakeModels):
        def generate_content(self, **kw):
            calls.append(kw)
            if len(calls) < 3:
                raise errors.ClientError(429, msg)
            return super().generate_content(**kw)

    monkeypatch.setattr(prov.time, "sleep", slept.append)
    p = GeminiProvider(cfg, "gemini-3.1-pro-preview", 768)
    p._client = SimpleNamespace(models=FlakyThenOk(response()))
    ans, _ = p.complete("sys", [{"type": "image", "path": str(img)}], SCHEMA)
    assert ans == {"choice": "A"} and len(calls) == 3
    assert slept == [60.0, 60.0]


def test_pacing_spaces_request_starts(cfg, monkeypatch):
    import pstyle.llm.providers as prov
    clock, slept = [100.0], []
    monkeypatch.setattr(prov.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(prov.time, "sleep", slept.append)
    p = GeminiProvider(cfg, "gemini-3.1-pro-preview", 768, rpm=20)
    for _ in range(3):
        p._pace()                              # three threads arriving at the same moment
    assert slept == pytest.approx([3.0, 6.0])  # 60 / 20 = 3 s apart
    assert GeminiProvider(cfg, "gemini-3.1-pro-preview", 768).min_interval == 0


def test_named_photographers_and_pilot_plan():
    import pandas as pd
    from pstyle.llm.run import named_photographers, pilot_plan
    classes = ["loc:lange, dorothea", "loc:lee, russell", "loc:evans, walker"]
    text = "Lange's style... a sleek, elegant frame; Evans-like detachment"
    assert named_photographers(text, classes) == ["loc:lange, dorothea", "loc:evans, walker"]
    plan = [(0, {}, {}, pd.DataFrame({"x": range(8)})), (1, {}, {}, pd.DataFrame({"x": range(8)}))]
    got = pilot_plan(plan, 10)
    assert [len(p[3]) for p in got] == [8, 2]
    assert pilot_plan(plan, 5)[0][3].x.tolist() == [0, 1, 2, 3, 4] and len(pilot_plan(plan, 5)) == 1


def test_memo_correct_needs_the_right_surname():
    import pandas as pd
    from pstyle.llm.run import memo_correct
    m = pd.DataFrame({"label": ["loc:vachon, john", "loc:lange, dorothea", "loc:lee, russell"],
                      "photographer": ["Walker Evans", "Dorothea Lange", None]})
    assert memo_correct(m).tolist() == [False, True, False]


def test_budget_refuses_when_stored_calls_are_unpriced(cfg):
    import json
    from pstyle.config import path
    d = path(cfg, "llm_cache") / "gemini"
    d.mkdir(parents=True)
    (d / "x.json").write_text(json.dumps({"usage": {"model": "some-unpriced-model", "input": 5}}))
    with pytest.raises(ValueError, match="undercounted"):
        GeminiProvider(cfg, "gemini-3.1-pro-preview", 768)
