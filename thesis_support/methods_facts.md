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
| GPU | NVIDIA RTX 2070 Super Max-Q, 8 GB | all trained models |

- No LangChain: every LLM call is one Messages API request with a JSON schema (structured output);
  an orchestration framework adds nothing here. (The Word outline mentions LangChain; drop it or justify.)
- Reproducibility: seed 42 everywhere; every LLM response cached with prompt text and model ID
  (`results/llm_cache/`); git history of the code.

## 3.2 Pipeline (draw as a figure)

download (Photogrammar SQL → LoC images; Commons API) → manifest.csv (one row per image:
source, photographer, label, shoot group, path, licence) → preprocess (border trim, 768 px JPEG)
→ embed (CLIP, SigLIP, DINOv2; grayscale and centre-crop variants) → deduplicate + split by shoot
→ trained models (probe, metric learning, fine-tuning) and LLM conditions (Claude) →
predictions/<method>__<pool>.csv → report (tables, confusion matrices, UMAP) and compare (tests).

## 3.3 Data

**Pool `archive`: FSA/OWI (1935–1944), US public domain**
- Metadata: Photogrammar public SQL API (176,212 rows, 43 photographers). Images: Library of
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
- Eligible image: JPEG, long side ≥ 800 px, aspect ratio ≤ 3 (no panoramas), with an EXIF capture
  date (files without one are dropped, because their shoot cannot be determined).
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
- All images: EXIF orientation applied, long side 768 px, JPEG quality 92.
- Control: centre-crop variant (central 70%) of the embeddings, `probe --center 0.7`.

## 3.4 Splits (leak-free)

- Near-duplicates: CLIP ViT-B/16 cosine similarity > 0.95 within a photographer → one kept.
- Photographers with < 50 images or < 3 shoots are excluded.
- 2 photographers per pool held out entirely as "unseen" (open-set test); seeded choice.
- The rest: shoots assigned to train/val/test ≈ 70/15/15% of images; a shoot is never split.

## 3.5 Trained models

| Tier | Model | Details |
|---|---|---|
| 1 | Linear probe | multinomial logistic regression on frozen L2-normalised embeddings; C ∈ {0.01, 0.1, 1, 10, 100} chosen on val by log-loss, refit on train+val |
| 2 | Metric learning | projection head Linear(d→512)–GELU–Dropout 0.1–Linear(512→256) on frozen embeddings, supervised contrastive loss (τ = 0.1), 16 photographers × 8 images per batch, ≤ 3000 steps, AdamW (lr 1e-3, weight decay 1e-4), early stopping (patience 10 evaluations, every 100 steps); classification by nearest class prototype (cosine) |
| 3 | Fine-tuning | CLIP ViT-B/16, last 4 transformer blocks + linear head trained, 10 epochs, batch 32, AdamW (lr 1e-5 backbone, 1e-3 head, weight decay 0.05), one-cycle schedule (10% warm-up), mixed precision on GPU |

Backbones: CLIP ViT-B/16 (text-supervised), SigLIP ViT-B/16 (text-supervised, sigmoid loss),
DINOv2-base (self-supervised, no text). Robustness: grayscale and centre-crop variants.

## 3.6 LLM protocol (Claude)

- Model: `claude-opus-5-5` (Anthropic), structured JSON output; effort `low` for classification,
  `medium` for style descriptions; adaptive thinking (cannot be disabled on this model).
- No server-side fallback model: every answer comes from the configured model; refusals recorded.
- Images resized to ≤ 768 px before sending.
- Episodes: the pool's photographers split into groups of about 8, anonymous labels A, B, C, ….
- Conditions:
  - `fewshot_k1/k3/k5`: k reference images per photographer, then one test image.
  - `describe`: Claude writes a style description per photographer from the 5 references,
    then classifies test images from the descriptions only (describe-then-match) [32].
  - `closed_zero`: real names, no examples (archive pool only).
  - `open_zero`: "who took this?" with no list.
  - `memorization`: does the model recognise this specific photo (title, place, year)?
- Test images: up to 25 per photographer per episode (cost control), same images for every condition.
- Fair comparison: trained models are re-scored on exactly the LLM's candidate sets.
- Cost control: hard budget 50 USD; runs priced before they start; prompt caching of the
  reference gallery; optional Message Batches (50% price).
- System prompt (verbatim, `src/pstyle/llm/prompts.py`): "You are an expert in photography, photo
  history and visual style. You analyse photographs the way a curator does: light, tonality,
  composition, framing, distance to the subject, timing, subject matter and mood. Answer only
  with the requested JSON."

## 3.7 Metrics and statistics

- Top-1 and top-3 accuracy with 95% bootstrap CI (10,000 resamples); macro-F1; chance level.
- Open set: AUROC of the confidence score, seen-photographer test images vs. unseen photographers.
- Calibration: expected calibration error, 15 bins (not for metric learning: cosine, not probability).
- Paired comparisons on the same test images: McNemar's test, Holm correction across all pairs.
