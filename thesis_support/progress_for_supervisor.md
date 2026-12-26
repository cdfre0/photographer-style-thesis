# Progress facts for the update to Dr. Deja (bullets only; Jan writes the email)

Date of this state: 2026-12-21.

## Done
- Data pipeline on real, legally reusable photos:
  - FSA/OWI archive (Library of Congress, no known restrictions): 12 photographers, 9,396 images
    after deduplication, metadata from the Photogrammar database.
  - Wikimedia Commons "Quality images by user": 25 contemporary photographers, 6,772 images
    after deduplication and an authorship check (CC licences recorded per image).
  - Leak-free splits: whole shoots go to train, validation or test, never across; 2 photographers
    per pool held out entirely (open-set test).
- Trained models on both pools: linear probes on CLIP, SigLIP, DINOv2 embeddings; metric learning;
  CLIP fine-tuning. Top-1 accuracy: archive 35–37 % with 10 photographers (chance 10 %); modern
  61–66 % with 23 photographers (chance 4 %). Bootstrap CIs and McNemar tests with Holm correction.
- Validity controls, all reported:
  - shoot-disjoint vs random split: random split would overstate accuracy by 8–9 points;
  - subject-only control (51 fixed CLIP subjects): subjects explain 50 % (archive) / 61 % (modern)
    of the above-chance accuracy, the full model is significantly better in both pools;
  - grayscale (modern −7 points, still far above chance), centre crop (no archive-mark shortcut).
- Per-photographer subject profiles (themes) as data for the "key features" question.
- Vision-LLM experiment code ready for Gemini 3.1 Pro (provider changed from Claude on
  2026-12-26; Claude kept as an option) with a hard budget guard; all conditions validated end to
  end on a free model. First paid step: a ~40 zł test run (archive, 50 test images,
  few-shot k=1 and k=5, describe-then-match, zero-shot with names, memorization; ≈ $7 estimated).
- Supporting material for writing: verified bibliography (72 references), chapter outline with page
  budget, methods facts, results facts with tables and figures.

## Proposed changes to discuss
- Replace the hypothesis in the current draft ("digital vs scanned negatives … with high accuracy")
  with testable hypotheses H1/H1b/H1c (trained models), H2/H2b (Claude vs trained models,
  memorization), H3 (style descriptions) — see `outline.md`.
- Title unchanged.

## Next steps
- Gemini test run (~40 zł), then decide the scope of the main runs from the measured cost.
- Writing: theory chapter (Background) and Methods from the fact sheets.
- Optional: Unsplash Lite pool, own photos as a clean control no LLM has seen.

## Questions for the supervisor
- Is the Wikimedia Commons pool acceptable as the "modern photographers" pool, given that some
  photographers specialise in one subject (handled by the subject control)?
- Is one LLM (Gemini 3.1 Pro, preview) enough, or should a second model be compared?
- Which citation style does the department require (IEEE assumed)?
