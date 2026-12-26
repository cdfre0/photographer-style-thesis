# Identifying photographers' styles: trained vision models vs. multimodal LLMs

Code for the master thesis *Identifying and Evaluating the Specific Styles of Individual
Photographers Using Large Language Models*. It answers four questions:

| RQ | Question | Command(s) |
|---|---|---|
| 1 | Can a trained model identify the photographer of an unseen photo? | `probe`, `metric`, `finetune` |
| 2 | How does it compare with vision-LLMs (zero-shot, few-shot)? | `llm`, `compare`, `report` |
| 3 | Do LLM style descriptions match expert descriptions? | `llm --conditions describe` → `results/reports/descriptions__*.json` |
| 4 | Does it hold for less famous photographers (and own photos, which no LLM has seen)? | pool `modern` (Commons + Unsplash + own), `report` → `by_source.csv`, `memorization` |

## Setup

Already done on this laptop (2026-12-21): `.venv` with PyTorch 2.14 + CUDA 13.0 (RTX 2070 Super).
To recreate it:

```powershell
cd C:\Users\Jan\photographer-style-thesis
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv pip install --python .venv\Scripts\python.exe -e .
.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"   # True
.venv\Scripts\python.exe -m pytest -q                                          # no network, no GPU, no API
```

Run commands as `.venv\Scripts\python.exe -m pstyle <command>` (or activate the venv and use `pstyle`).

LLM credentials (needed only for step 4). Default provider Gemini (`llm.provider`): create a
file `.env` in the project folder with one line `GEMINI_API_KEY=<your key>` (the file is
gitignored; never paste the key anywhere else). Gemini Pro models have no free quota: in Google
AI Studio click "Set up billing" for the key's project (Paid tier, prepaid credit; a monthly
spend cap can be set on the Spend page). `pstyle llm-check` tests the key and model for free.
Claude instead: `ant auth login` (or `ANTHROPIC_API_KEY`) and `--provider claude`.

## Workflow

Every step reads and writes files under `data/` and `results/`, so you can stop and resume.
Downloads skip files already on disk.

```powershell
# 1. Data
pstyle loc-download            # FSA/OWI: Photogrammar metadata + LoC images (public domain), ~4 h
pstyle commons-download        # Wikimedia Commons "Quality images by user" (CC BY-SA), ~3-4 h
pstyle unsplash-download       # optional: first unzip Unsplash Lite into data/raw/unsplash-lite/
pstyle own-import              # optional: data/raw/own/<your name>/<shoot>/*.jpg
pstyle preprocess              # trims scan borders, resizes to 768 px

# 2. Embeddings and leak-free splits
pstyle embed --backbone clip_b16
pstyle split                   # dedup + split by shoot; holds out 2 photographers per pool
pstyle dataset-stats           # per-photographer table + example grid (Methods chapter)
pstyle embed --backbone siglip_b16
pstyle embed --backbone dinov2_b14
pstyle embed --backbone clip_b16 --gray      # robustness: no colour information
pstyle embed --backbone clip_b16 --center 0.7  # control: central 70% only (edge marks)
pstyle topics                  # control: CLIP scores for 51 fixed subjects + subject profiles

# 3. Trained models (pools: archive, modern)
pstyle probe  --pool archive --backbone clip_b16      # tier 1, minutes
pstyle probe  --pool archive --backbone siglip_b16
pstyle probe  --pool archive --backbone dinov2_b14
pstyle probe  --pool archive --backbone clip_b16 --gray
pstyle probe  --pool archive --backbone clip_b16 --center 0.7   # edge-shortcut control
pstyle probe  --pool archive --backbone clip_b16 --topics       # subject-only control (H1c)
pstyle probe  --pool archive --backbone clip_b16 --random-split # leakage control
pstyle metric --pool archive --backbone clip_b16      # tier 2, style space + open-set
pstyle finetune --pool archive                        # tier 3, GPU, ~1 h per pool

# 4. LLM baselines (default Gemini 3.1 Pro; --provider claude for Claude).
#    Hard limit: llm.budget_usd in config.yaml (9 USD = the ~40 zl test run).
#    Test run in one command: bash scripts/gemini_test_run.sh
pstyle llm-check                                 # free: key valid, model available
pstyle llm --pool archive --pilot --estimate     # price only, no API calls
pstyle llm --pool archive --pilot 5              # first 5 test images: measures real cost
pstyle llm --pool archive --pilot                # 50 test images (llm.pilot)
pstyle llm-cost                                  # spend so far vs. budget
pstyle llm --pool archive --estimate             # price the full run with measured costs
pstyle llm --pool archive                        # fewshot_k1/3/5 + describe: live is cheaper here
                                                 # (cached reference gallery; batches rarely hit the cache)
pstyle llm --pool archive --conditions closed_zero open_zero --batch   # zero-shot: batch = 50% price
pstyle memorization --pool archive --batch     # the LLM episodes' test images; --all-test for all
                                               # (--batch: Claude only; --pilot [N] as for llm)

# 5. Results
pstyle report                  # results/reports/summary.md is the main thesis table
pstyle compare --pool archive  # McNemar + bootstrap for all pairs, Holm-corrected
```

Repeat steps 3–5 with `--pool modern`.

Shortcuts: `bash scripts/run_trained_pipeline.sh` runs steps 1–3 and 5 without the LLM.
`scripts/facts_tables.py` prints the results tables (`thesis_support/results_facts.md`),
`scripts/results_figure.py` draws `results/reports/main_results.png`.

**LLM budget rules.** Every run is priced first (a dry pass finds the calls not in the cache);
a run that would exceed the budget does not start, and every paid call checks the budget again.
Run one `pstyle llm` at a time. An interrupted `--batch` run is collected, not paid again, on
the next run (`results/llm_batches/`).

## Design decisions to describe in the methods chapter

- **Splits by shoot.** Archive: same photographer, year and state (months leak: trips cross
  month boundaries and some frames lack a month). Unsplash: same upload day. Commons: same
  capture day; files without a capture date are dropped.
  Own photos: shoot folder. Random splits would put near-identical frames in train and test.
- **Near-duplicates** (CLIP cosine > 0.95 within a photographer) are removed before splitting.
- **Unseen photographers** (2 per pool, never your own) test whether confidence drops on
  someone new (`open_auroc`).
- **Fair LLM comparison.** LLMs pick from episodes of up to 8 anonymous photographers (A–H).
  `report` also re-scores every trained model on exactly those candidate sets (`fair_<pool>.csv`),
  so the comparison is like for like, not 8-way against 40-way.
- **Memorization.** `memorization` asks whether the model recognises the specific photo; `report`
  splits LLM accuracy into recognised vs. not (`memorization.csv`). Your own photos are the
  control no model can have memorised.
- **Reproducibility.** Every LLM response is cached in `results/llm_cache/` with the prompt text
  and model ID; reruns are free. Seeds are fixed in `config.yaml`.
- **Licensing.** Archive images are public domain. Unsplash's terms forbid redistributing the
  images: publish image IDs and code only.

## Outputs

| File | Contents |
|---|---|
| `results/predictions/<method>__<pool>.csv` | one row per test/unseen image: prediction, confidence, scores, candidates |
| `results/reports/summary.md` | top-1 [95% CI], top-3, macro-F1, open-set AUROC, ECE per method |
| `results/reports/by_source.csv` | accuracy per source (e.g. own vs. Unsplash in `modern`) |
| `results/reports/fair_<pool>.csv` | trained models on the LLM's candidate sets |
| `results/reports/pairwise__<pool>.csv` | paired significance tests |
| `results/reports/confusion__*.png`, `umap__*.png` | figures |
| `results/reports/descriptions__*.json` | LLM style descriptions per photographer (RQ3) |

## Not included yet

- Tier 4 (QLoRA on a small open vision-LLM): needs the bigger GPU; add after tiers 1–3 work.
- Grad-CAM / attention maps for the fine-tuned model.
- The RQ3 human rating study itself (blind 1–5 ratings of the description files).
