# Thesis outline with page budget (bullets only; Jan writes the text)

Target: 50–70 pages (PJAIT master's thesis). Planned: ~60 pages of body text.
Numbers in [brackets] refer to `bibliography.md`.

| Part | Pages | Status on 2026-12-21 |
|---|---|---|
| Title page, abstracts PL/EN, contents | 4 | template from PJAIT |
| 1 Introduction | 4 | 1 paragraph exists |
| 2 Background (theory) | 16 | outline below + sources |
| 3 Methods / design / technology | 14 | facts in `methods_facts.md` |
| 4 Results | 14 | numbers in `results_facts.md` once runs finish |
| 5 Conclusion | 3 | — |
| Lists of figures and tables, bibliography | 5 | ≥ 20 references required; 43 core verified |

## Research questions and hypotheses (proposal to discuss with Dr. Deja)

The hypothesis in the Word file ("digital vs. scanned negatives … with high accuracy") does not match
the experiments: there is no digital-vs-film task and "high accuracy" is not testable. One testable
hypothesis per research question:

- **RQ1** Can a model trained on frozen image embeddings identify the photographer of an unseen photo?
  - H1: a linear probe on CLIP/SigLIP/DINOv2 embeddings beats chance and the majority class by a
    significant margin (McNemar / bootstrap CI) on shoot-disjoint test sets [1, 16, 19].
  - H1b: accuracy drops but stays above chance on grayscale images (style is not only colour).
    Only informative for the modern pool: the archive is black-and-white already.
  - H1c (added 2026-12-21, before its result was computed): the full embedding beats a probe on
    subject scores alone (51 fixed CLIP subjects), i.e. photographers are recognised by more than
    what they photograph. Motivated by the Commons contact sheet (several uploaders specialise in
    one subject). Concept-bottleneck idea: Koh et al. 2020; Yang et al. 2023 (LaBo) — add to
    bibliography if used.
  - Controls reported with H1, not hypotheses: shoot-disjoint vs random split (leakage size);
    central 70% crop (archive marks at the edges).
- **RQ2** How does a vision-LLM (Claude) compare with the trained models on the same candidate sets?
  - H2: few-shot Claude is less accurate than the best trained model on the same 8-way episodes [30].
  - H2b: Claude is more accurate on the famous archive pool than on the modern pool, and on photos
    it reports recognising than on the others (memorization) [56, 57].
- **RQ3** Do the LLM's style descriptions capture what distinguishes a photographer?
  - H3: classifying from the LLM's own written descriptions (describe-then-match) beats chance [32];
    the descriptions name traits that photo historians attribute to the same photographers [64, 67].
  - Supporting data for "key features and themes": per-photographer subject profiles
    (`results/reports/topics__<pool>.csv/png`: share of images per subject, entropy = how varied).

## 1 Introduction (4 pp)
- 1.1 Motivation (1.25 pp): style as an object of study and why compute it [63, 64, 70]; MLLMs claim to
  understand images [26, 29, 38]; untested for individual photographers [1, 37]; uses: archives,
  attribution of uncredited frames [69].
- 1.2 Problem, research questions, hypotheses (1 pp): see above.
- 1.3 Contributions and scope (0.5 pp): in: identification, LLM comparison, descriptions. Out: image
  generation, forgery, aesthetics scoring.
- 1.4 Structure of the thesis (0.25 pp).
- (1 pp reserve for the context paragraph that already exists.)

## 2 Background (16 pp)
- **2.1 What is a photographer's style? (3 pp)**
  - Style in art theory: Schapiro [62], Goodman [63].
  - Photography-specific: Szarkowski's five characteristics [64]; Barthes, limits of formalisation [65]; Sontag [66].
  - FSA/OWI as a case: Stryker's project, shared assignments [67, 68]; why a common mission makes the task harder.
  - Operational definition: regularities that separate photographers and survive content changes.
    Table: theory concept → measurable cue (vantage, framing, timing, tonality, subject choice).
- **2.2 Computational authorship and style recognition (2.5 pp)**
  - Attribution paradigm: closed set, open set, verification [8, 49].
  - Paintings and artists [3–7]; photographic style and photographer identification [1, 2].
  - The content confound [11]; near-duplicate frames on one strip [69] → grouped splits.
- **2.3 Representing visual style (1.5 pp)**: Gram/AdaIN statistics [9, 10]; learned style embeddings [12–14].
- **2.4 Foundation vision encoders and transfer (2 pp)**: ViT [15]; CLIP, SigLIP [16, 17]; DINOv2 [19];
  linear probe [20], metric learning [45–48], fine-tuning and LP-FT [21]; CLIP encodes aesthetics [44].
- **2.5 Multimodal LLMs (3 pp)**: architectures [23–25]; the model used and its system card [26];
  survey [29]; in-context learning and classification [22, 30, 31]; describe-then-match [32];
  MLLMs on art, aesthetics, photography [33–38] with a comparison table; failure modes.
- **2.6 Image aesthetics assessment: related but different (1 pp)** [39–43].
- **2.7 Evaluation methodology (2.5 pp)**: open set [49, 50]; few-shot episodes [45, 46];
  calibration/ECE [51]; McNemar, bootstrap, Holm [52–54]; contamination and memorization [55–57];
  evaluating free-text descriptions [58–61].
- **2.8 Research gap (0.5 pp)**: table of prior work [1, 2, 3, 30, 33, 37, 38] against six criteria
  (photographs; individual photographers; MLLMs tested; trained baseline on the same data;
  memorization control; description evaluation).

## 3 Methods / design / technology (14 pp) — facts in `methods_facts.md`
- 3.1 Tools and frameworks: Python, PyTorch, open_clip, transformers, scikit-learn, Anthropic SDK; why no LangChain.
- 3.2 Architecture: diagram of the `pstyle` pipeline (download → preprocess → embed → split → models → LLM → report).
- 3.3 Data: sources, licences, selection rules, counts per photographer, preprocessing (border trim, 768 px).
- 3.4 Leak-free splits: shoot groups, near-duplicate removal, unseen photographers.
- 3.5 Trained models: probe, metric learning (SupCon), fine-tuning; hyperparameters.
- 3.6 LLM protocol: episodes of ≤ 8 anonymous photographers, k = 1/3/5 examples, describe-then-match,
  zero-shot with names, memorization question, structured output, caching, cost control.
- 3.7 Metrics and statistics: top-1/top-3, macro-F1, open-set AUROC, ECE, McNemar + Holm, bootstrap CI.
- 3.8 Justification of the choices.

## 4 Results (14 pp)
- 4.1 Dataset statistics (table, examples figure).
- 4.2 Trained models per pool and backbone (main table, confusion matrices, UMAP of the style space).
- 4.3 Robustness and controls: grayscale, centre crop, random vs shoot-disjoint split, subject-only
  probe (H1c), per-photographer accuracy vs number of test shoots, unseen photographers (open set).
- 4.4 LLM results and fair comparison on the same episodes; cost table.
- 4.5 Memorization analysis.
- 4.6 Style descriptions (RQ3): examples, describe-then-match accuracy.
- 4.7 Interpretation, comparison with [1, 30, 37], limitations.
- 4.8 Verification of hypotheses H1–H3 incl. H1b/H1c/H2b (table: hypothesis, test, result, verdict).

## 5 Conclusion (3 pp)
- Main achievements; answer to the aim; practical applications (archives, photo editors); future work
  (QLoRA on an open MLLM, attention maps, expert rating study).
