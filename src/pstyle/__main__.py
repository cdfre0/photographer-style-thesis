"""Command line: `python -m pstyle <command> [options]` (or `pstyle ...` after `pip install -e .`)."""
from __future__ import annotations

import argparse

from pstyle.config import load_config


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="pstyle", description=__doc__)
    ap.add_argument("--config", default=None, help="path to config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("loc-download", help="FSA/OWI archive: Photogrammar metadata + tile.loc.gov images")
    sub.add_parser("unsplash-download", help="select and download Unsplash Lite photographers")
    sub.add_parser("commons-download", help="Wikimedia Commons 'Quality images by user' photographers")
    sub.add_parser("own-import", help="register your own photos from data/raw/own/")

    p = sub.add_parser("preprocess", help="trim borders, resize, save clean JPEGs")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("embed", help="compute frozen embeddings for one backbone")
    p.add_argument("--backbone", required=True)
    p.add_argument("--gray", action="store_true", help="grayscale images first (robustness run)")
    p.add_argument("--center", type=float, default=0.0,
                   help="keep only the central fraction, e.g. 0.7 (edge-shortcut control)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--force", action="store_true")

    sub.add_parser("split", help="deduplicate and split by shoot (needs dedup backbone embeddings)")

    for name, helptext in [("probe", "tier 1: logistic-regression probe"),
                           ("metric", "tier 2: metric learning (style space)")]:
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--pool", required=True)
        p.add_argument("--backbone", required=True)
        p.add_argument("--gray", action="store_true")
        if name == "probe":
            p.add_argument("--center", type=float, default=0.0,
                           help="embeddings of the central crop (see embed --center)")
            p.add_argument("--random-split", action="store_true",
                           help="leakage control: random image-level split instead of by shoot")
            p.add_argument("--topics", action="store_true",
                           help="subject control: probe on CLIP subject scores only (run `topics` first)")

    p = sub.add_parser("finetune", help="tier 3: fine-tune CLIP ViT-B/16 (GPU)")
    p.add_argument("--pool", required=True)
    p.add_argument("--gray", action="store_true")

    p = sub.add_parser("llm", help="LLM baselines")
    p.add_argument("--pool", required=True)
    p.add_argument("--provider", default=None, choices=["claude", "openai", "gemini"],
                   help="default: llm.provider in config.yaml")
    p.add_argument("--conditions", nargs="+", default=None,
                   help="fewshot_k1 fewshot_k3 fewshot_k5 describe closed_zero open_zero "
                        "(default: all few-shot k values + describe)")
    p.add_argument("--pilot", nargs="?", type=int, const=0, default=None, metavar="N",
                   help="only the first N test images (default llm.pilot), to measure cost")
    p.add_argument("--batch", action="store_true", help="send uncached calls as Message Batches (50%% price)")
    p.add_argument("--estimate", action="store_true", help="only price the run; no API calls")

    p = sub.add_parser("memorization", help="ask the LLM whether it recognises each test photo")
    p.add_argument("--pool", required=True)
    p.add_argument("--provider", default=None, choices=["claude", "openai", "gemini"],
                   help="default: llm.provider in config.yaml")
    p.add_argument("--batch", action="store_true", help="send uncached calls as Message Batches (50%% price)")
    p.add_argument("--estimate", action="store_true", help="only price the run; no API calls")
    p.add_argument("--all-test", action="store_true",
                   help="every test image of the pool, not only the LLM episodes' test images")
    p.add_argument("--pilot", nargs="?", type=int, const=0, default=None, metavar="N",
                   help="only the test images of `llm --pilot N` (default llm.pilot)")

    sub.add_parser("llm-cost", help="token usage and cost of all cached LLM calls")
    p = sub.add_parser("llm-check", help="free check that the API key works and the model exists")
    p.add_argument("--provider", default=None, choices=["gemini"],
                   help="default: llm.provider in config.yaml")

    sub.add_parser("report", help="summary tables, confusion matrices, UMAP plots")
    sub.add_parser("dataset-stats", help="per-photographer dataset table and example grid")
    p = sub.add_parser("topics", help="subject control: CLIP zero-shot subject scores + profiles")
    p.add_argument("--backbone", default="clip_b16")

    p = sub.add_parser("compare", help="paired tests: two prediction files, or all pairs in a pool")
    p.add_argument("files", nargs="*")
    p.add_argument("--pool")

    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if getattr(args, "provider", "unset") is None:
        args.provider = cfg["llm"].get("provider", "claude")
    if getattr(args, "pilot", None) is not None:      # --pilot [N]: N overrides llm.pilot
        if args.pilot > 0:
            cfg["llm"]["pilot"] = args.pilot
        args.pilot = True
    elif hasattr(args, "pilot"):
        args.pilot = False

    if args.cmd == "loc-download":
        from pstyle.data import photogrammar
        photogrammar.download(cfg)
    elif args.cmd == "unsplash-download":
        from pstyle.data import unsplash
        unsplash.download(cfg)
    elif args.cmd == "commons-download":
        from pstyle.data import commons
        commons.download(cfg)
    elif args.cmd == "own-import":
        from pstyle.data import own
        own.import_photos(cfg)
    elif args.cmd == "preprocess":
        from pstyle.data import preprocess
        preprocess.run(cfg, args.force)
    elif args.cmd == "embed":
        from pstyle.features import embed
        embed.run(cfg, args.backbone, args.gray, args.batch_size, args.force, args.center)
    elif args.cmd == "split":
        from pstyle.data import splits
        splits.run(cfg)
    elif args.cmd == "probe":
        from pstyle.models import probe
        probe.run(cfg, args.pool, args.backbone, args.gray, args.center, args.random_split,
                  args.topics)
    elif args.cmd == "metric":
        from pstyle.models import metric
        metric.run(cfg, args.pool, args.backbone, args.gray)
    elif args.cmd == "finetune":
        from pstyle.models import finetune
        finetune.run(cfg, args.pool, args.gray)
    elif args.cmd == "llm":
        from pstyle.llm import run as llm_run
        conds = args.conditions or [f"fewshot_k{k}" for k in cfg["llm"]["few_shot_k"]] + ["describe"]
        llm_run.run(cfg, args.pool, args.provider, conds, args.pilot, args.batch, args.estimate)
    elif args.cmd == "memorization":
        from pstyle.llm import run as llm_run
        llm_run.memorization(cfg, args.pool, args.provider, args.batch, args.estimate,
                             args.all_test, args.pilot)
    elif args.cmd == "llm-check":
        from pstyle.llm.providers import get_provider
        prov = get_provider(cfg, args.provider)
        print(f"OK: {prov.check()}. Budget ${prov.budget}, spent so far ${prov.spent:.2f}.")
    elif args.cmd == "llm-cost":
        from pstyle.llm.providers import cost_summary
        cost_summary(cfg)
    elif args.cmd == "topics":
        from pstyle.features import topics
        topics.run(cfg, args.backbone)
    elif args.cmd == "dataset-stats":
        from pstyle.eval import datastats
        datastats.run(cfg)
    elif args.cmd == "report":
        from pstyle.eval import report
        report.run(cfg)
    elif args.cmd == "compare":
        from pstyle.eval import compare
        if args.pool:
            compare.compare_pool(cfg, args.pool)
        elif len(args.files) == 2:
            r = compare.compare_files(*args.files, n_boot=cfg["eval"]["bootstrap"])
            for k, v in r.items():
                print(f"{k:>10}: {v:.4f}" if isinstance(v, float) else f"{k:>10}: {v}")
        else:
            ap.error("give two prediction files, or --pool")


if __name__ == "__main__":
    main()
