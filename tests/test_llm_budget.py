"""LLM budget guard, cost accounting and batch mode, with a fake API (no network, no cost)."""
from types import SimpleNamespace

import pytest
from PIL import Image

from pstyle.config import load_config
from pstyle.llm.providers import BudgetExceeded, ClaudeProvider, Provider, cost_summary, usage_usd
from pstyle.llm.run import guarded

SCHEMA = {"type": "object"}


@pytest.fixture
def cfg(tmp_path):
    c = load_config()
    c["_root"] = str(tmp_path)
    c["llm"]["budget_usd"] = 1.0
    c["llm"]["prices"] = {"fake-model": {"input": 4.0, "output": 20.0, "cache_read": 0.2,
                                         "cache_write": 5.0}}
    return c


@pytest.fixture
def images(tmp_path):
    out = []
    for i in range(3):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (64, 48), (i * 40, 10, 10)).save(p)
        out.append(p)
    return out


class FakeProvider(Provider):
    """Each call costs 10,000 output tokens = $0.20."""
    name = "fake"

    def __init__(self, cfg):
        super().__init__(cfg, "fake-model", 768, effort="low")
        self.calls = 0

    def _call(self, system, parts, schema, max_tokens, opts):
        self.calls += 1
        return ({"choice": "A"}, {"model": "fake-model", "input": 0, "output": 10_000,
                                  "cache_read": 0, "cache_write": 0}, {})


def parts(img, text="q"):
    return [{"type": "image", "path": str(img)}, {"type": "text", "text": text}]


def test_usage_usd_and_batch_discount(cfg):
    u = {"model": "fake-model", "input": 1_000_000, "output": 0, "cache_read": 0, "cache_write": 0}
    assert usage_usd(cfg, u) == pytest.approx(4.0)
    assert usage_usd(cfg, {**u, "batch": True}) == pytest.approx(2.0)


def test_cache_hit_is_free_and_counted_once(cfg, images):
    p = FakeProvider(cfg)
    p.complete("s", parts(images[0]), SCHEMA)
    p.complete("s", parts(images[0]), SCHEMA)
    assert p.calls == 1
    assert cost_summary(cfg) == pytest.approx(0.2)
    # A new provider instance reads the spend back from the cache.
    assert FakeProvider(cfg).spent == pytest.approx(0.2)


def test_budget_stops_calls(cfg, images):
    p = FakeProvider(cfg)
    with pytest.raises(BudgetExceeded):
        for i in range(10):
            p.complete("s", parts(images[0], f"q{i}"), SCHEMA)
    assert p.spent <= cfg["llm"]["budget_usd"] + 1e-9
    assert p.calls == 5  # 5 x $0.20 = $1.00, the sixth would go over


def test_effort_override_changes_cache_key(cfg, images):
    p = FakeProvider(cfg)
    p.complete("s", parts(images[0]), SCHEMA)
    p.complete("s", parts(images[0]), SCHEMA, effort="medium")
    assert p.calls == 2


def test_dry_mode_records_misses_without_calls(cfg, images):
    p = FakeProvider(cfg)
    p.complete("s", parts(images[0]), SCHEMA)          # cached
    p.mode = "dry"
    assert p.complete("s", parts(images[0]), SCHEMA)[0] == {"choice": "A"}   # hit, no call
    for img in images[1:]:
        assert p.complete("s", parts(img), SCHEMA) == (None, None)
    p.complete("s", parts(images[1]), SCHEMA)          # duplicate miss
    misses, deps = p.take_misses()
    assert p.calls == 1
    assert len(misses) == 2 and deps == 0
    # Measured cost of a one-image call ($0.20) is used for the estimate.
    assert p.estimate(misses) == pytest.approx(0.4)


def test_guarded_refuses_run_over_budget(cfg, images):
    p = FakeProvider(cfg)

    def execute():
        return [p.complete("s", parts(images[0], f"q{i}"), SCHEMA) for i in range(8)]

    p.complete("s", parts(images[0], "warm-up"), SCHEMA)  # measured cost $0.20
    with pytest.raises(BudgetExceeded):
        guarded(p, execute)                                # 8 x $0.20 > $0.80 left
    assert p.calls == 1 and p.mode == "live"
    guarded(p, execute, estimate_only=True)                # prints, never raises


def test_claude_batch_writes_cache(cfg, images, monkeypatch, tmp_path):
    """run_batch submits uncached calls and stores the parsed answers with batch pricing."""
    created = []

    def msg(text):
        return SimpleNamespace(
            model="fake-model", stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=100,
                                  cache_read_input_tokens=0, cache_creation_input_tokens=0))

    class Batches:
        def create(self, requests):
            created.append(requests)
            return SimpleNamespace(id=f"b{len(created)}")

        def retrieve(self, bid):
            return SimpleNamespace(processing_status="ended", request_counts=SimpleNamespace(
                succeeded=1, errored=0, expired=0, processing=0))

        def results(self, bid):
            for r in created[int(bid[1:]) - 1]:
                yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(
                    type="succeeded", message=msg('{"choice": "B"}')))

    monkeypatch.setattr(ClaudeProvider, "POLL_S", 0)
    prov = ClaudeProvider.__new__(ClaudeProvider)
    Provider.__init__(prov, cfg, "fake-model", 768, effort="low")
    prov.client = SimpleNamespace(messages=SimpleNamespace(batches=Batches()))
    prov.batch_dir = tmp_path / "llm_batches"

    prov.mode = "dry"
    for img in images:
        prov.complete("s", parts(img), SCHEMA)
    misses, _ = prov.take_misses()
    prov.mode = "live"
    prov.run_batch(misses)

    assert len(created) == 1 and len(created[0]) == 3
    assert "fallbacks" not in created[0][0]["params"]
    ans, usage = prov.complete("s", parts(images[0]), SCHEMA)   # now a cache hit
    assert ans == {"choice": "B"} and usage["batch"] is True
    assert usage_usd(cfg, usage) == pytest.approx((1000 * 4 + 100 * 20) / 1e6 / 2)
    assert prov.spent == pytest.approx(3 * usage_usd(cfg, usage))
    assert not list(prov.batch_dir.glob("*.json"))      # pending record removed once stored


def test_model_without_price_refuses_budget(cfg):
    cfg["llm"]["prices"] = {}
    with pytest.raises(ValueError, match="No price"):
        FakeProvider(cfg)


def test_cutoff_answer_is_paid_but_not_cached(cfg, images):
    class Cutoff(FakeProvider):
        def _call(self, system, parts, schema, max_tokens, opts):
            self.calls += 1
            return (None, {"model": "fake-model", "input": 0, "output": 10_000,
                           "cache_read": 0, "cache_write": 0}, {"stop_reason": "max_tokens"})

    p = Cutoff(cfg)
    assert p.complete("s", parts(images[0]), SCHEMA)[0] is None
    assert p.complete("s", parts(images[0]), SCHEMA)[0] is None
    assert p.calls == 2                                  # asked again: not a cache hit
    assert cost_summary(cfg) == pytest.approx(0.4)       # but both calls are counted


def test_batch_prior_prices_gallery_as_cache_write(cfg):
    p = FakeProvider(cfg)
    live, batch = p.estimate_call(41), p.estimate_call(41, batch=True)
    assert batch > live                                  # 40 gallery images at $5/M vs $0.2/M
    gallery = 40 * 800 * 5.0 / 1e6
    assert batch == pytest.approx((gallery + 1300 * 4.0 / 1e6 + 1000 * 20.0 / 1e6) / 2)


def test_interrupted_batch_is_collected(cfg, images, tmp_path, monkeypatch):
    import json as _json
    msg = SimpleNamespace(model="fake-model", stop_reason="end_turn",
                          content=[SimpleNamespace(type="text", text='{"choice": "C"}')],
                          usage=SimpleNamespace(input_tokens=10, output_tokens=10,
                                                cache_read_input_tokens=0,
                                                cache_creation_input_tokens=0))

    class Batches:
        def retrieve(self, bid):
            return SimpleNamespace(processing_status="ended", request_counts=SimpleNamespace(
                succeeded=1, errored=0, expired=0, processing=0))

        def results(self, bid):
            yield SimpleNamespace(custom_id=key, result=SimpleNamespace(type="succeeded",
                                                                       message=msg))

    prov = ClaudeProvider.__new__(ClaudeProvider)
    Provider.__init__(prov, cfg, "fake-model", 768, effort="low")
    prov.client = SimpleNamespace(messages=SimpleNamespace(batches=Batches()))
    prov.batch_dir = tmp_path / "llm_batches"
    prov.batch_dir.mkdir()
    key = prov._key("s", parts(images[0]), SCHEMA, prov._opts(None))
    (prov.batch_dir / "b9.json").write_text(_json.dumps(
        {"id": "b9", "items": {key: {"n_images": 1, "prompt_text": ["image", "q"]}}}))
    prov.collect_pending()
    assert prov.complete("s", parts(images[0]), SCHEMA)[0] == {"choice": "C"}
    assert prov.spent > 0 and not (prov.batch_dir / "b9.json").exists()
