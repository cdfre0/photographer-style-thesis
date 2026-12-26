# Facts for the Methods chapter (bullets; Jan writes the text)

Source of truth: `config.yaml`, the code in `src/pstyle`, and the files under `results/`.
Numbers marked ⟨run⟩ are filled from `results/reports/dataset_summary.md` after the full run.

## 3.1 Tools and versions (environment of 2026-12-21)

| Component | Version | Role |
|---|---|---|
| Python | 3.12.1 | language |
| PyTorch / torchvision | 2.14.1 (CUDA 13.0) / 0.29.1 | embeddings, fine-tuning |
| open_clip | 4.3.0 | CLIP ViT-B/16 (OpenAI weights), SigLIP ViT-B/16 (WebLI) |
| transformers | 5.27.1 | DINOv2-base (facebook/dinov2-base) |
| scikit-learn | 1.10.0 | logistic-regression probe, metrics |
| statsmodels | 0.15.0 | McNemar test, Holm correction |
| umap-learn | 0.6.1 | 2-D maps of the style space |
| anthropic SDK | 2.23.0 | Claude API (Messages, Message Batches) |
| google-genai SDK | 3.12.0 | Gemini API (generate_content) |
| GPU | NVIDIA RTX 2070 Super Max-Q, 8 GB | all trained models |

- No LangChain: every LLM call is one API request with a JSON schema (structured output);
  an orchestration framework adds nothing here. (The Word outline mentions LangChain; drop it or justify.)
- Reproducibility: seed 42 for sampling, splits, models and LLM episodes; seed 0 for the
  bootstrap CIs, paired bootstrap and UMAP; every LLM response cached with prompt text and model
  ID (`results/llm_cache/`); git history of the code.

## 3.2 Pipeline (draw as a figure)

download (Photogrammar SQL → LoC images; Commons API) → manifest.csv (one row per image:
source, photographer, label, shoot group, path, licence) → preprocess (border trim, 768 px JPEG)
→ embed (CLIP, SigLIP, DINOv2; grayscale and centre-crop variants) → deduplicate + split by shoot
→ trained models (probe, metric learning, fine-tuning) and LLM conditions (Claude) →
predictions/<method>__<pool>.csv → report (tables, confusion matrices, UMAP) and compare (tests).

## 3.3 Data

**Pool `archive`: FSA/OWI (1935–1944), US public domain**
- Metadata: Photogrammar public SQL API (table of 176,212 photo records with 123 distinct
  photographer-name values, queried 2026-12-21). Images: Library of
  Congress `tile.loc.gov` service JPEGs, "medium" variant (640 px long side).
  The 1024 px variant was abandoned: uncached files arrive at ~4 KB/s.
- 12 photographers: Lange, Evans, Lee, Rothstein, Delano, Vachon, Wolcott, Collier, Mydans, Shahn,
  Bubley, Parks. Up to 800 images each (Evans has only 811 scanned).
- Sampling: round-robin over shoots, then over film strips, seeded, so each photographer's sample
  spans as many shoots as possible.
- Shoot group = photographer | year | state; all frames of one 35 mm strip share a group. (Month
  groups were rejected: undated frames and month-crossing trips could split one trip.)
- Groups per photographer at 800 images: Lange 69, Evans 28, Lee 81, Rothstein 138, Delano 68,
  Vachon 114, Wolcott 66, Collier 41, Mydans 33, Shahn 15, Bubley 14, Parks 10. Largest single
  group: Evans 1936 Alabama, 30.6% of his sample.
- Excluded: items without a scan, colour transparencies, duplicates, images credited to two
  listed photographers.

**Pool `modern`: Wikimedia Commons "Quality images by user"** (+ Unsplash Lite and own photos if added)
- Uploader = photographer. 649 user categories; 182 candidates with ≥ 150 files.
- Selection rule: user is ≥ 90% of the category's uploads, ≥ 80% JPEG, ≥ 150 eligible images over
  ≥ 3 capture dates; bots, organisations and events excluded; seeded order; 25 photographers.
- Eligible image: JPEG, long side ≥ 800 px, aspect ratio ≤ 3 (no panoramas), with a capture
  date (`DateTimeOriginal` from the Commons file metadata: the EXIF date or the date given on the
  file page; files without one are dropped, because their shoot cannot be determined).
- Authorship check at split time: a file is excluded if its Artist field does not contain the
  username, "own work" or one of the user's author names (Artist values on ≥ 5 % of their files),
  or if its licence is "Public domain" (often a reproduction of an old work). 52 files excluded.
- Up to 300 images per photographer, 960 px thumbnails, round-robin over shoots.
- Shoot group = user | capture date.
- Licences recorded per image (mostly CC BY-SA 4.0). Figures showing Commons photos must credit
  author and licence.
- API etiquette: ≤ 10 requests/min (unidentified client), 1 image download/s.

**Counts after deduplication and splitting:** ⟨run⟩ table from `dataset__archive.csv`, `dataset__modern.csv`.

## 3.3b Preprocessing

- Archive scans: border trim, then 4% inset per side. A row/column is "border" if it is flat or
  ≥ 80% of its pixels are near-black (≤ 50) or near-white (≥ 215): removes the scan margin, black
  film frame, handwritten negative numbers and sprocket strips; at most 12% per side.
  Motivation: archival marks identify the archive series, not the photographer's style (shortcut).
- All images: EXIF orientation applied, resized down to at most 768 px on the long side (never
  enlarged), JPEG quality 92. Commons images end at 768 px; archive images come as 640 px LoC
  files and end at 450–576 px after trimming (median 552, sample of 200).
- Control: centre-crop variant (central 70%) of the embeddings, `probe --center 0.7`.

## 3.4 Splits (leak-free)

- Near-duplicates: CLIP ViT-B/16 cosine similarity > 0.95 within a photographer → one kept.
- Photographers with < 50 images or < 3 shoots are excluded.
- 2 photographers per pool held out entirely as "unseen" (open-set test); seeded choice.
- The rest: shoots assigned to train/val/test ≈ 70/15/15% of images; a shoot is never split.

## 3.5 Trained models

| Tier | Model | Details |
|---|---|---|
| 1 | Linear probe | multinomial logistic regression (balanced class weights) on frozen L2-normalised embeddings; C ∈ {0.01, 0.1, 1, 10, 100} chosen on val by log-loss, refit on train+val |
| 2 | Metric learning | projection head Linear(d→512)–GELU–Dropout 0.1–Linear(512→256) on frozen embeddings, supervised contrastive loss (τ = 0.1), 16 photographers × 8 images per batch, ≤ 3000 steps, AdamW (lr 1e-3, weight decay 1e-4), early stopping (patience 10 evaluations, every 100 steps); L2-normalised output; classification by nearest class prototype (cosine; prototypes = mean of train+val images) |
| 3 | Fine-tuning | CLIP ViT-B/16, last 4 transformer blocks + final layer norm + visual projection + linear head trained, 10 epochs, batch 32, AdamW (lr 1e-5 backbone, 1e-3 head, weight decay 0.05), one-cycle schedule (10% warm-up), label smoothing 0.1, RandomResizedCrop(224, scale 0.5–1), mixed precision on GPU; best epoch by validation top-1 kept |

Backbones: CLIP ViT-B/16 (text-supervised), SigLIP ViT-B/16 (text-supervised, sigmoid loss),
DINOv2-base (self-supervised, no text). Robustness: grayscale and centre-crop variants.

## 3.6 LLM protocol (Gemini; Claude kept as an alternative provider)

- Provider decision (2026-12-26): Gemini, because a Gemini API key was available; the Claude
  code path stays (`--provider claude`), same prompts, schemas, cache and budget guard.
- Model: `gemini-3.1-pro-preview` (Google, preview model; API version `v1beta`, served version
  recorded with every answer, e.g. `3.1-pro-preview-01-2026`; input limit 1,048,576 tokens).
  Output constrained by the JSON schema (`response_json_schema`); thinking level `low` for
  classification, `medium` for style descriptions (Pro models always think; no off switch).
- Images: resized to ≤ 768 px, sent at media resolution `medium` = 560 tokens per image
  (Gemini 3/4 table: low 280, medium 560, high 1120 = API default). Measured on archive images:
  a 50-image prompt ≈ 26,900 input tokens.
- Prices (paid tier, prompts ≤ 200k tokens, checked 2026-12-26 at aistudio.google.com/docs/pricing):
  input $2.00, output $12.00 per 1M tokens (output includes thinking tokens), cached input $0.20.
  No free tier for this model. Alternative: `gemini-4-carbon` $4 / $20.
- No fallback model: every answer comes from the configured model; refusals (blocked prompt or
  safety finish) recorded as refusals; answers cut off at the token limit or not valid JSON are
  counted in the cost but asked again.
- Claude settings if used: `claude-opus-5-5`, effort `low` / `medium`, adaptive thinking.
- Episodes: the pool's seen photographers shuffled and split into round(n/8) groups, anonymous
  labels A, B, C, …: the archive (10 photographers) is one 10-way episode (A–J); the modern pool
  (23) three episodes of 8, 8 and 7.
- Conditions:
  - `fewshot_k1/k3/k5`: k reference images per photographer, then one test image.
  - `describe`: the model writes a style description per photographer from the 5 references,
    then classifies test images from the descriptions only (describe-then-match) [32]. The prompt
    tells it to refer to photographers only by letter, never by name (added 2026-12-26: in a free
    validation run with `gemini-3.5-flash-lite`, all 10 archive descriptions named an FSA
    photographer, 0 of 10 correctly, which would let the matching step use name knowledge
    instead of the description). Any pool photographer's surname still found in a description is
    logged in `descriptions__*__names.json`.
  - `closed_zero`: real names, no examples.
  - `open_zero`: "who took this?" with no list.
  - Both zero-shot conditions are run on the archive pool only (planned): the names of Commons
    users mean nothing to a model, so these conditions measure prior knowledge of famous names.
  - `memorization`: does the model recognise this specific photo (title, photographer, place,
    year)? A photo counts as recognised only if the named photographer has the true surname
    (`photographer_correct`): in the validation run Flash-Lite claimed 3 of 3 photos as known,
    all with the wrong photographer. Report groups: recognised with the right photographer /
    claimed with a wrong photographer / not recognised.
- Test images: up to 25 per photographer per episode (`llm.test_per_class`, cost control), same
  images for every condition.
- Fair comparison: trained models are re-scored on exactly the LLM's candidate sets.
- Cost control: hard budget in `llm.budget_usd` (9 USD for the test run ≈ 37 zł at 4.15 PLN/USD,
  NBP 2026-12-23; the overall plan was ≤ 50 USD); every run priced before it starts (dry pass
  over the cache), every paid call checked again; stored calls of a model without a price block
  the start. Claude: prompt caching of the reference gallery and optional Message Batches (50%);
  Gemini: implicit caching only (best effort), so estimates price the gallery at the full rate.
- System prompt (verbatim, `src/pstyle/llm/prompts.py`): "You are an expert in photography, photo
  history and visual style. You analyse photographs the way a curator does: light, tonality,
  composition, framing, distance to the subject, timing, subject matter and mood. Answer only
  with the requested JSON."

## 3.7 Metrics and statistics

- Top-1 accuracy with 95% bootstrap CI (10,000 resamples); top-3 accuracy and macro-F1 as point
  values; chance level = 1 / number of seen photographers.
- Open set: AUROC of the confidence score, seen-photographer test images vs. unseen photographers.
- Calibration: expected calibration error, 15 bins (not for metric learning: cosine, not probability).
- Paired comparisons on the same test images: McNemar's test, Holm correction across all pairs.
