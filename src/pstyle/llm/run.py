"""Run the LLM baselines on a pool.

Photographers are split into episodes of `episode_size` (labels A, B, C, ...). Within an
episode every test image is asked against the same candidates, so the reference gallery is
a fixed prompt prefix that prompt caching reuses. The candidate list is saved with each
prediction, so trained models can be re-scored on exactly the same choices.

Conditions
    fewshot_k<k>   k reference images per photographer, anonymous labels
    describe       LLM writes style descriptions from the gallery, then classifies from text only
    closed_zero    real names, no examples (only meaningful for famous photographers)
    open_zero      "who took this?", no list (memorization-heavy; archive only)

Every run is priced before it starts: a dry pass records which calls are not cached yet,
their cost is estimated from earlier calls (or a prior), and the run refuses to start if
it would exceed `llm.budget_usd`. With `batch=True` the missing calls go out as Message
Batches (Claude only, 50% price) and the live pass then reads them from the cache.
"""
from __future__ import annotations

import hashlib
import json
import re
import string
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from tqdm import tqdm

from pstyle.config import path
from pstyle.data.manifest import pool_table, proc_path
from pstyle.eval import predictions
from pstyle.llm import prompts
from pstyle.llm.providers import BudgetExceeded, get_provider


def display_name(label: str) -> str:
    """'loc:lange, dorothea' -> 'Dorothea Lange'."""
    name = label.split(":", 1)[1]
    if "," in name:
        last, first = name.split(",", 1)
        name = f"{first.strip()} {last.strip()}"
    return name.title()


def make_episodes(classes: list[str], size: int, rng) -> list[list[str]]:
    classes = list(classes)
    rng.shuffle(classes)
    n = max(1, round(len(classes) / size))
    return [list(map(str, chunk)) for chunk in np.array_split(classes, n)]


def _rows_for(t: pd.DataFrame, classes: list[str], split: str, per_class: int, rng) -> pd.DataFrame:
    parts = []
    for c in classes:
        rows = t[(t.label == c) & (t.split == split)]
        parts.append(rows.sample(min(per_class, len(rows)), random_state=int(rng.integers(1e9))))
    return pd.concat(parts)


def _clip01(x) -> float:
    try:
        return float(min(1.0, max(0.0, float(x))))
    except (TypeError, ValueError):
        return float("nan")


def _map_parallel(fn, items, workers: int, desc: str):
    """First item alone (writes the prompt cache), the rest in parallel."""
    items = list(items)
    if not items:
        return []
    out = [fn(items[0])]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        out += list(tqdm(ex.map(fn, items[1:]), total=len(items) - 1, desc=desc, unit="img"))
    return out


def episode_plan(cfg: dict, pool: str):
    """The seeded episodes of a pool: (classes, [(episode, letters->label, refs, test rows)]).
    Deterministic, so the LLM runs and the memorization check use the same test images."""
    lc = cfg["llm"]
    rng = np.random.default_rng(cfg["seed"])
    t = pool_table(cfg, pool)
    t = t[t.image_id.map(lambda i: proc_path(cfg, i).exists())]
    classes = sorted(t.label[t.split == "train"].unique())
    if len(classes) < 2:
        raise ValueError(f"Pool {pool} has {len(classes)} photographer(s) with training images; "
                         "need at least 2. Download, preprocess and split first.")
    episodes = make_episodes(classes, lc["episode_size"], rng)
    k_max = max(lc["few_shot_k"])

    plan = []  # (episode index, letters->label, refs, test rows)
    for e, ep in enumerate(episodes):
        letters = dict(zip(string.ascii_uppercase, ep))
        refs = {L: [proc_path(cfg, i) for i in
                    _rows_for(t, [lab], "train", k_max, rng).image_id] for L, lab in letters.items()}
        tests = _rows_for(t, ep, "test", lc["test_per_class"], rng).sample(frac=1, random_state=e)
        plan.append((e, letters, refs, tests))
    return classes, plan


def pilot_plan(plan: list, n: int) -> list:
    """The first n test images of the plan (in episode order): the pilot subset."""
    trimmed = []
    for e, letters, refs, tests in plan:
        take = tests.head(max(0, n))
        n -= len(take)
        if len(take):
            trimmed.append((e, letters, refs, take))
    return trimmed


def named_photographers(text: str, classes: list[str]) -> list[str]:
    """Pool photographers whose surname appears in a text (a leak in an anonymous description)."""
    low = text.lower()
    return [c for c in classes
            if re.search(rf"\b{re.escape(display_name(c).split()[-1].lower())}\b", low)]


def run(cfg: dict, pool: str, provider_name: str, conditions: list[str], pilot: bool = False,
        batch: bool = False, estimate_only: bool = False) -> None:
    lc = cfg["llm"]
    prov = get_provider(cfg, provider_name)
    classes, plan = episode_plan(cfg, pool)
    if pilot:
        plan = pilot_plan(plan, lc["pilot"])
    n_tests = sum(len(p[3]) for p in plan)
    print(f"{provider_name} on {pool}: {len(plan)} episode(s), {n_tests} test images per condition")

    def execute():
        out = {}
        for cond in conditions:
            rows = []
            for e, letters, refs, tests in plan:
                rows += _run_condition(cfg, prov, pool, cond, e, letters, refs, tests, classes, lc)
            out[cond] = rows
        return out

    guarded(prov, execute, batch, estimate_only)
    if estimate_only:
        return
    for cond, rows in execute().items():
        method = f"llm_{provider_name}_{cond}{'_pilot' if pilot else ''}"
        predictions.save(cfg, method, pool, pd.DataFrame(rows))


def guarded(prov, execute, batch: bool = False, estimate_only: bool = False) -> None:
    """Price the calls `execute` would make, refuse if over budget, optionally batch them.

    `execute` is run with the provider in dry mode (no API calls). Calls that depend on an
    answer not cached yet (classification from descriptions) are priced as one-image calls.
    """
    if hasattr(prov, "collect_pending") and not estimate_only:
        prov.collect_pending()   # answers of an interrupted batch run: store and count them first
    for round_ in range(3):
        prov.mode = "dry"
        try:
            execute()
        finally:
            prov.mode = "live"
        misses, deps = prov.take_misses()
        est = prov.estimate(misses, batch) + deps * prov.estimate_call(1, batch)
        left = (prov.budget - prov.spent) if prov.budget is not None else float("inf")
        print(f"Not cached: {len(misses)} call(s) + {deps} dependent call(s); estimated "
              f"${est:.2f}{' (batch price)' if batch else ''}. Spent so far ${prov.spent:.2f}"
              + (f", budget left ${left:.2f}." if prov.budget is not None else "."))
        if estimate_only or not misses:
            return
        if est > left:
            raise BudgetExceeded(
                f"This run would cost about ${est:.2f} but only ${left:.2f} of the budget is left. "
                "Use --pilot, fewer --conditions or a smaller llm.test_per_class.")
        if not batch:
            return
        prov.run_batch(misses)
        if not deps:
            return


def _row(test, pred, conf, candidates, extra) -> dict:
    return {"image_id": test.image_id, "source": test.source, "label": test.label, "split": "test",
            "pred": pred, "confidence": conf, "top": json.dumps([pred]),
            "candidates": json.dumps(candidates), "extra": json.dumps(extra, ensure_ascii=False)}


def _run_condition(cfg, prov, pool, cond, e, letters, refs, tests, classes, lc) -> list[dict]:
    candidates = list(letters.values())
    workers = lc["workers"]
    S = prompts.SYSTEM

    if cond.startswith("fewshot_k"):
        k = int(cond.removeprefix("fewshot_k"))
        sub = {L: ps[:k] for L, ps in refs.items()}
        schema = prompts.choice_schema(list(letters))

        def one(test):
            ans, _ = prov.complete(S, prompts.few_shot(sub, proc_path(cfg, test.image_id)), schema)
            if ans is None:
                return _row(test, "__refused__", 0.0, candidates, {"refused": True})
            return _row(test, letters[ans["choice"]], _clip01(ans["confidence"]), candidates,
                        {"letter": ans["choice"], "reasons": ans["reasons"]})

        return _map_parallel(one, [r for _, r in tests.iterrows()], workers, f"{cond} ep{e}")

    if cond == "describe":
        ans, _ = prov.complete(S, prompts.describe(refs), prompts.describe_schema(list(letters)),
                               max_tokens=16000, effort=lc.get("describe_effort"))
        if ans is None:
            if prov.mode == "dry":
                prov.pending_dependents += len(tests)
            else:
                print(f"Episode {e}: description request refused; skipping.")
            return []
        desc = {d["label"]: d["description"] for d in ans["descriptions"]}
        out = path(cfg, "reports") / f"descriptions__{prov.name}__{pool}__ep{e}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({letters[L]: d for L, d in desc.items()}, indent=2,
                                  ensure_ascii=False), encoding="utf-8")
        # The prompt forbids names; record any that slipped in (kept, not edited away).
        leaks = {letters[L]: named_photographers(d, classes) for L, d in desc.items()}
        leaks = {k: v for k, v in leaks.items() if v}
        out.with_name(out.stem + "__names.json").write_text(
            json.dumps(leaks, indent=2, ensure_ascii=False), encoding="utf-8")
        if leaks:
            print(f"Episode {e}: {len(leaks)} of {len(desc)} descriptions name a pool "
                  f"photographer despite the instruction (see {out.stem}__names.json).")
        schema = prompts.choice_schema(list(letters))

        def one(test):
            a, _ = prov.complete(S, prompts.from_descriptions(desc, proc_path(cfg, test.image_id)), schema)
            if a is None:
                return _row(test, "__refused__", 0.0, candidates, {"refused": True})
            return _row(test, letters[a["choice"]], _clip01(a["confidence"]), candidates,
                        {"letter": a["choice"], "reasons": a["reasons"]})

        return _map_parallel(one, [r for _, r in tests.iterrows()], workers, f"{cond} ep{e}")

    if cond == "closed_zero":
        names = {display_name(c): c for c in candidates}
        schema = prompts.choice_schema(sorted(names))

        def one(test):
            order = sorted(names)
            # Stable per-image shuffle (Python's hash() changes between runs).
            seed = int(hashlib.sha1(test.image_id.encode()).hexdigest()[:8], 16)
            np.random.default_rng(seed).shuffle(order)
            a, _ = prov.complete(S, prompts.closed_zero(order, proc_path(cfg, test.image_id)), schema)
            if a is None:
                return _row(test, "__refused__", 0.0, candidates, {"refused": True})
            return _row(test, names[a["choice"]], _clip01(a["confidence"]), candidates,
                        {"reasons": a["reasons"]})

        return _map_parallel(one, [r for _, r in tests.iterrows()], workers, f"{cond} ep{e}")

    if cond == "open_zero":
        def one(test):
            a, _ = prov.complete(S, prompts.open_zero(proc_path(cfg, test.image_id)), prompts.OPEN_SCHEMA)
            if a is None:
                return _row(test, "__refused__", 0.0, classes, {"refused": True})
            guess = a["photographer"].lower()
            # Match by last name against every photographer in the pool.
            hits = [c for c in classes if display_name(c).split()[-1].lower() in guess]
            pred = hits[0] if len(hits) == 1 else f"__other__:{a['photographer']}"
            return _row(test, pred, _clip01(a["confidence"]), classes,
                        {"answer": a["photographer"], "reasons": a["reasons"]})

        return _map_parallel(one, [r for _, r in tests.iterrows()], workers, f"{cond} ep{e}")

    raise ValueError(f"Unknown condition {cond}")


def memorization(cfg: dict, pool: str, provider_name: str, batch: bool = False,
                 estimate_only: bool = False, all_test: bool = False, pilot: bool = False) -> None:
    """Ask whether the model recognises each test photo; saves a flag per image.
    By default only the test images of the LLM episodes (the ones whose LLM accuracy is split
    into recognised / not recognised); pilot=True only the pilot's test images;
    all_test=True asks for every test image of the pool."""
    prov = get_provider(cfg, provider_name)
    if all_test:
        t = pool_table(cfg, pool)
        t = t[(t.split == "test") & t.image_id.map(lambda i: proc_path(cfg, i).exists())]
    else:
        plan = episode_plan(cfg, pool)[1]
        if pilot:
            plan = pilot_plan(plan, cfg["llm"]["pilot"])
        t = pd.concat([p[3] for p in plan])

    def one(test):
        a, _ = prov.complete(prompts.SYSTEM, prompts.memorization(proc_path(cfg, test.image_id)),
                             prompts.MEMO_SCHEMA, max_tokens=4000)
        a = a or {"recognized": False, "title": "", "photographer": "", "location": "", "year": ""}
        return {"image_id": test.image_id, "label": test.label, **a}

    items = [r for _, r in t.iterrows()]
    guarded(prov, lambda: [one(r) for r in items], batch, estimate_only)
    if estimate_only:
        return
    rows = _map_parallel(one, items, cfg["llm"]["workers"], "memorization")
    out = path(cfg, "reports") / f"memorization__{provider_name}__{pool}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df["photographer_correct"] = memo_correct(df)
    df.to_csv(out, index=False)
    print(f"{df.recognized.mean():.1%} of {len(df)} test photos claimed as recognised, "
          f"{(df.recognized & df.photographer_correct).mean():.1%} with the right photographer "
          f"-> {out}")


def memo_correct(df: pd.DataFrame) -> pd.Series:
    """Whether the photographer the model names has the true photographer's surname: a claim
    of recognition counts only if the attribution is right (models often claim falsely)."""
    return pd.Series([display_name(lab).split()[-1].lower() in str(who).lower()
                      for lab, who in zip(df.label, df.photographer.fillna(""))], index=df.index)
