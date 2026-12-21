# Identifying photographers' styles: trained vision models vs. multimodal LLMs

Code for the master thesis *Identifying and Evaluating the Specific Styles of Individual
Photographers Using Large Language Models*. It answers four questions:

| RQ | Question | Command(s) |
|---|---|---|
| 1 | Can a trained model identify the photographer of an unseen photo? | `probe`, `metric`, `finetune` |
| 2 | How does it compare with vision-LLMs (zero-shot, few-shot)? | `llm`, `compare`, `report` |
| 3 | Do LLM style descriptions match expert descriptions? | `llm --conditions describe` → `results/reports/descriptions__*.json` |
| 4 | Does it work on your own photos, which no LLM has seen? | pool `modern` (Unsplash + own), `report` → `by_source.csv`, `memorization` |

## Setup

```powershell
cd C:\Users\Jan\photographer-style-thesis
python -m venv .venv
.venv\Scripts\activate

# 1. PyTorch WITH CUDA (your current install is CPU-only). Pick the command for your
#    CUDA version at https://pytorch.org/get-started/locally/, for example:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available())"   # must print True

# 2. Everything else
pip install -r requirements.txt
pip install -e .
pytest                                                      # synthetic end-to-end test
```

LLM credentials: `ant auth login` (or set `ANTHROPIC_API_KEY`) for Claude, and
`OPENAI_API_KEY` for OpenAI. Set `llm.providers.openai.model` in `config.yaml` before using it.

## Workflow

Every step reads and writes files under `data/` and `results/`, so you can stop and resume.

```powershell
# 1. Data
pstyle loc-download            # Library of Congress FSA/OWI (public domain), ~hours: rate-limited
pstyle unsplash-download       # first unzip Unsplash Lite into data/raw/unsplash-lite/
pstyle own-import              # data/raw/own/<your name>/<shoot>/*.jpg
pstyle preprocess              # trims scan borders, resizes to 768 px

# 2. Embeddings and leak-free splits
pstyle embed --backbone clip_b16
pstyle split                   # dedup + split by shoot; holds out 2 photographers per pool
pstyle embed --backbone siglip_b16
pstyle embed --backbone dinov2_b14
pstyle embed --backbone clip_b16 --gray      # robustness: no colour information

# 3. Trained models (pools: archive, modern)
pstyle probe  --pool archive --backbone clip_b16      # tier 1, minutes on CPU
pstyle probe  --pool archive --backbone dinov2_b14
pstyle metric --pool archive --backbone clip_b16      # tier 2, style space + open-set
pstyle finetune --pool archive                        # tier 3, GPU, ~1 h per pool

# 4. LLM baselines: always pilot first to measure cost
pstyle llm --pool archive --pilot
pstyle llm-cost
pstyle llm --pool archive                                   # fewshot_k1/3/5 + describe
pstyle llm --pool archive --conditions closed_zero open_zero # names: archive only
pstyle memorization --pool archive

# 5. Results
pstyle report                  # results/reports/summary.md is the main thesis table
pstyle compare --pool archive  # McNemar + bootstrap for all pairs, Holm-corrected
```

Repeat steps 3–5 with `--pool modern`.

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
