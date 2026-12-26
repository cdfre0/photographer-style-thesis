# Verified bibliography (IEEE style) with the claim each reference supports

Checked by web search on 2026-12-21: title, authors, year, venue, DOI or arXiv ID.
★ = recommended core set (43). Unstarred = optional extras, checked to the same standard.
⚠ = only partly confirmed; the reason is given. Check every ⚠ item against the PDF before citing.
The "→" notes are reading notes for Jan, not thesis text. Write the thesis sentences yourself.

Two findings that shape the framing:
- The closest prior work overlaps the data. Thomas & Kovashka [1] took most images from the Library
  of Congress; five of their 41 photographers are FSA/OWI (Delano, Lange, Mydans, Rothstein, Wolcott).
  Their best score was an F-measure of 0.74, not an accuracy.
- No paper was found that tests multimodal LLMs on attributing photographs to individual photographers.
  Nearest: paintings [37], photo critique [38]. Phrase as "not found in the literature reviewed".

## A. Photographer and artist identification, authorship attribution

- **[1] ★** C. Thomas and A. Kovashka, "Seeing behind the camera: Identifying the authorship of a photograph," in *Proc. IEEE CVPR*, 2016, pp. 3494–3502, doi: 10.1109/CVPR.2016.380. arXiv:1508.05038.
  → Photographer identification is learnable (>180k images, 41 photographers, mostly LoC, 5 FSA/OWI); high-level CNN features beat low-level ones. Pre-foundation-model baseline.
- **[2] ★** S. Karayev *et al.*, "Recognizing image style," in *Proc. BMVC*, 2014, doi: 10.5244/C.28.122. arXiv:1311.3715.
  → Photographic style is recognisable (20 Flickr style labels); object-trained features transfer to style. Justifies probing frozen encoders.
- **[3] ★** B. Saleh and A. Elgammal, "Large-scale classification of fine-art paintings: Learning the right metric on the right feature," *Int. J. Digit. Art Hist.*, no. 2, 2016, doi: 10.11588/dah.2016.2.23376. arXiv:1505.00855.
  → Artist/style/genre classification at scale (WikiArt); metric learning on features.
- **[4]** W. R. Tan, C. S. Chan, H. E. Aguirre, and K. Tanaka, "Ceci n'est pas une pipe: A deep convolutional network for fine-art paintings classification," in *Proc. IEEE ICIP*, 2016, pp. 3703–3707, doi: 10.1109/ICIP.2016.7533051.
  → End-to-end CNN training for artist and style classification.
- **[5]** A. Lecoutre, B. Negrevergne, and F. Yger, "Recognizing art style automatically in painting with deep learning," in *Proc. ACML*, PMLR vol. 77, 2017, pp. 327–342.
  → Style recognition needed retraining deep layers; motivates the fine-tuning tier.
- **[6] ★** T. Mensink and J. van Gemert, "The Rijksmuseum Challenge: Museum-centered visual recognition," in *Proc. ACM ICMR*, 2014, pp. 451–454, doi: 10.1145/2578726.2578791.
  → Artist prediction from a heritage collection (includes photographs) as a benchmark.
- **[7]** C. R. Johnson Jr. *et al.*, "Image processing for artist identification: Computerized analysis of Vincent van Gogh's painting brushstrokes," *IEEE Signal Process. Mag.*, vol. 25, no. 4, pp. 37–48, 2008, doi: 10.1109/MSP.2008.923513.
  → Early computational authorship work with experts; "signature technique" view of style.
- **[8] ★** E. Stamatatos, "A survey of modern authorship attribution methods," *J. Amer. Soc. Inf. Sci. Technol.*, vol. 60, no. 3, pp. 538–556, 2009, doi: 10.1002/asi.21001.
  → General attribution framework and evaluation vocabulary from text stylometry.

## B. Representing visual style

- **[9] ★** L. A. Gatys, A. S. Ecker, and M. Bethge, "Image style transfer using convolutional neural networks," in *Proc. IEEE CVPR*, 2016, pp. 2414–2423, doi: 10.1109/CVPR.2016.265.
  → Gram-matrix feature correlations represent style largely independently of content.
- **[10]** X. Huang and S. Belongie, "Arbitrary style transfer in real-time with adaptive instance normalization," in *Proc. IEEE ICCV*, 2017, pp. 1501–1510. arXiv:1703.06868. ⚠ DOI not checked; cite via arXiv.
  → Channel mean/variance statistics carry style.
- **[11] ★** J. B. Tenenbaum and W. T. Freeman, "Separating style and content with bilinear models," *Neural Comput.*, vol. 12, pp. 1247–1283, 2000, doi: 10.1162/089976600300015349.
  → Formal style/content separation; anchor for the content-confound problem.
- **[12] ★** D. Ruta *et al.*, "ALADIN: All layer adaptive instance normalization for fine-grained style similarity," in *Proc. IEEE/CVF ICCV*, 2021, pp. 11926–11935, doi: 10.1109/ICCV48922.2021.01171. arXiv:2103.09776.
  → Weakly supervised style embedding for fine-grained style retrieval.
- **[13]** D. Ruta *et al.*, "StyleBabel: Artistic style tagging and captioning," in *Proc. ECCV*, 2022. arXiv:2203.05321. ⚠ pages not checked.
  → ~135k artworks with natural-language style descriptions; precedent for putting style into words.
- **[14] ★** G. Somepalli *et al.*, "Investigating style similarity in diffusion models," in *Proc. ECCV*, 2024. arXiv:2404.01292 (arXiv title: "Measuring style similarity in diffusion models"). ⚠ The expansion of "CSD" is not confirmed.
  → CSD style descriptor beats general encoders at style retrieval per artist; candidate style-specific encoder.

## C. Foundation vision encoders and transfer

- **[15] ★** A. Dosovitskiy *et al.*, "An image is worth 16x16 words: Transformers for image recognition at scale," in *Proc. ICLR*, 2021. arXiv:2010.11929. → ViT backbone.
- **[16] ★** A. Radford *et al.*, "Learning transferable visual models from natural language supervision," in *Proc. ICML*, PMLR vol. 139, 2021, pp. 8748–8763. arXiv:2103.00020. → CLIP; linear-probe and zero-shot protocol.
- **[17] ★** X. Zhai, B. Mustafa, A. Kolesnikov, and L. Beyer, "Sigmoid loss for language image pre-training," in *Proc. IEEE/CVF ICCV*, 2023, pp. 11941–11952, doi: 10.1109/ICCV51070.2023.01100. arXiv:2303.15343. → SigLIP (second text-supervised encoder).
- **[18]** M. Tschannen *et al.*, "SigLIP 2: Multilingual vision-language encoders…," arXiv:2502.14786, 2025. ⚠ arXiv only. → Cite only if SigLIP 2 is used.
- **[19] ★** M. Oquab *et al.*, "DINOv2: Learning robust visual features without supervision," *Trans. Mach. Learn. Res.*, 2024. arXiv:2304.07193. → Self-supervised encoder, no text supervision.
- **[20]** G. Alain and Y. Bengio, "Understanding intermediate layers using linear classifier probes," arXiv:1610.01644, 2016. → Linear probe as a measure of linearly decodable information.
- **[21] ★** A. Kumar, A. Raghunathan, R. Jones, T. Ma, and P. Liang, "Fine-tuning can distort pretrained features and underperform out-of-distribution," in *Proc. ICLR*, 2022. arXiv:2202.10054. → LP-FT order for the fine-tuning tier.

## D. Multimodal LLMs, art, aesthetics and photography

- **[22]** T. B. Brown *et al.*, "Language models are few-shot learners," in *Proc. NeurIPS*, vol. 33, 2020. arXiv:2005.14165. → In-context few-shot learning.
- **[23] ★** J.-B. Alayrac *et al.*, "Flamingo: A visual language model for few-shot learning," in *Proc. NeurIPS*, 2022. arXiv:2204.14198. → Interleaved image-text few-shot prompting.
- **[24] ★** J. Li, D. Li, S. Savarese, and S. Hoi, "BLIP-2: Bootstrapping language-image pre-training with frozen image encoders and large language models," in *Proc. ICML*, PMLR vol. 202, 2023, pp. 19730–19742. arXiv:2301.12597. → Frozen encoder + LLM pattern. (Already ref [4] in the Word file; update the venue from arXiv to ICML.)
- **[25] ★** H. Liu, C. Li, Q. Wu, and Y. J. Lee, "Visual instruction tuning," in *Proc. NeurIPS*, 2023. arXiv:2304.08485. → LLaVA uses a CLIP encoder: MLLM vision bounded by such encoders.
- **[26] ★** OpenAI, "GPT-4V(ision) system card," Sep. 2023. https://cdn.openai.com/papers/GPTV_System_Card.pdf → Also cite the model card of the model actually used: now Gemini 3.1 Pro (Google DeepMind model card, ⚠ find and verify the URL on deepmind.google before citing; record model ID `gemini-3.1-pro-preview`, served version and access date). If Claude is used: https://www.anthropic.com/system-cards.
- **[27]** Z. Yang *et al.*, "The dawn of LMMs: Preliminary explorations with GPT-4V(ision)," arXiv:2309.17421, 2023.
- **[28]** Gemini Team, "Gemini: A family of highly capable multimodal models," arXiv:2312.11805, 2023. → Only if Gemini is evaluated (it is not, per the 2026-12-21 decision).
- **[29] ★** S. Yin *et al.*, "A survey on multimodal large language models," *Natl. Sci. Rev.*, vol. 11, no. 12, nwae403, 2024, doi: 10.1093/nsr/nwae403. arXiv:2306.13549. → MLLM survey (can replace the IBM web page, ref [3] in the Word file).
- **[30] ★** Y. Zhang *et al.*, "Why are visually-grounded language models bad at image classification?" in *Proc. NeurIPS*, 2024, doi: 10.52202/079017-1639. arXiv:2405.18415. → MLLMs trail CLIP at classification; accuracy tracks class frequency in training data → "fame" hypothesis.
- **[31]** Y. Zong, O. Bohdal, and T. Hospedales, "VL-ICL Bench: The devil in the details of multimodal in-context learning," in *Proc. ICLR*, 2025. arXiv:2403.13164. → Few in-context gains; motivates the k = 1/3/5 ablation.
- **[32] ★** S. Menon and C. Vondrick, "Visual classification via description from large language models," in *Proc. ICLR*, 2023. arXiv:2210.07183. → Precedent for describe-then-match.
- **[33] ★** H. Wu *et al.*, "Q-Bench: A benchmark for general-purpose foundation models on low-level vision," in *Proc. ICLR*, 2024. arXiv:2309.14181. → MLLM description compared with expert descriptions (template for RQ3).
- **[34] ★** Y. Huang *et al.*, "AesBench: An expert benchmark for multimodal large language models on image aesthetics perception," arXiv:2401.08276, 2024. ⚠ preprint.
- **[35]** Z. Yuan *et al.*, "ArtGPT-4…," arXiv:2305.07490, 2023. ⚠ title and scores changed between versions; cite no numbers.
- **[36]** Y. Bin *et al.*, "GalleryGPT: Analyzing paintings with large multimodal models," in *Proc. ACM MM*, 2024, doi: 10.1145/3664647.3681656. arXiv:2408.00491. ⚠ DOI from a mirror listing.
- **[37] ★** O. Strafforello *et al.*, "Have large vision-language models mastered art history?" arXiv:2409.03521, 2024. ⚠ arXiv only; v1 and v2 test different model sets. → Closest analogue: zero-shot author/style/period with CLIP, LLaVA, GPT-4o.
- **[38] ★** D. Qi *et al.*, "The photographer's eye: Teaching multimodal large language models to see and critique like photographers," in *Proc. IEEE/CVF CVPR*, 2025. arXiv:2509.18582. ⚠ arXiv title differs; pages not checked. → Nearest photography-domain MLLM work.

## E. Image aesthetics assessment

- **[39]** R. Datta, D. Joshi, J. Li, and J. Z. Wang, "Studying aesthetics in photographic images using a computational approach," in *Proc. ECCV*, LNCS 3953, 2006, pp. 288–301, doi: 10.1007/11744078_23.
- **[40] ★** N. Murray, L. Marchesotti, and F. Perronnin, "AVA: A large-scale database for aesthetic visual analysis," in *Proc. IEEE CVPR*, 2012, pp. 2408–2415, doi: 10.1109/CVPR.2012.6247954. ⚠ the claim that AVA has style tags is unverified.
- **[41] ★** S. Kong, X. Shen, Z. Lin, R. Mech, and C. Fowlkes, "Photo aesthetics ranking network with attributes and content adaptation," in *Proc. ECCV*, 2016, pp. 662–679, doi: 10.1007/978-3-319-46448-0_40. arXiv:1606.01621. → AADB attributes (rule of thirds, depth of field) as a style vocabulary. (Replaces the GitHub link, ref [5] in the Word file.)
- **[42] ★** H. Talebi and P. Milanfar, "NIMA: Neural image assessment," *IEEE Trans. Image Process.*, vol. 27, no. 8, pp. 3998–4011, 2018, doi: 10.1109/TIP.2018.2831899.
- **[43] ★** Y. Yang *et al.*, "Personalized image aesthetics assessment with rich attributes," in *Proc. IEEE/CVF CVPR*, 2022, pp. 19861–19869, doi: 10.1109/CVPR52688.2022.01924. (Already ref [6] in the Word file; update venue.)
- **[44]** S. Hentschel, K. Kobs, and A. Hotho, "CLIP knows image aesthetics," *Front. Artif. Intell.*, vol. 5, 976235, 2022, doi: 10.3389/frai.2022.976235. → Same three tiers as the thesis (prompt, probe, fine-tune).

## F. Evaluation methodology

- **[45] ★** J. Snell, K. Swersky, and R. Zemel, "Prototypical networks for few-shot learning," in *Proc. NeurIPS*, 2017. arXiv:1703.05175.
- **[46]** W.-Y. Chen *et al.*, "A closer look at few-shot classification," in *Proc. ICLR*, 2019. arXiv:1904.04232.
- **[47] ★** P. Khosla *et al.*, "Supervised contrastive learning," in *Proc. NeurIPS*, vol. 33, 2020. arXiv:2004.11362. → Loss used in the metric-learning tier.
- **[48]** K. Musgrave, S. Belongie, and S.-N. Lim, "A metric learning reality check," in *Proc. ECCV*, LNCS 12370, 2020, pp. 681–699, doi: 10.1007/978-3-030-58595-2_41. ⚠ DOI/pages from secondary listings.
- **[49] ★** W. J. Scheirer, A. de Rezende Rocha, A. Sapkota, and T. E. Boult, "Toward open set recognition," *IEEE TPAMI*, vol. 35, no. 7, pp. 1757–1772, 2013, doi: 10.1109/TPAMI.2012.256.
- **[50]** S. Vaze, K. Han, A. Vedaldi, and A. Zisserman, "Open-set recognition: A good closed-set classifier is all you need?" in *Proc. ICLR*, 2022. arXiv:2110.06207.
- **[51] ★** C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, PMLR vol. 70, 2017, pp. 1321–1330. arXiv:1706.04599. → ECE.
- **[52] ★** Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947, doi: 10.1007/BF02295996.
- **[53] ★** T. G. Dietterich, "Approximate statistical tests for comparing supervised classification learning algorithms," *Neural Comput.*, vol. 10, no. 7, pp. 1895–1923, 1998, doi: 10.1162/089976698300017197.
- **[54] ★** B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. Chapman & Hall, 1993, doi: 10.1201/9780429246593. ⚠ DOI resolves to the CRC reissue record.
- **[55]** O. Sainz *et al.*, "NLP evaluation in trouble: On the need to measure LLM data contamination for each benchmark," in *Findings of EMNLP 2023*, pp. 10776–10787, doi: 10.18653/v1/2023.findings-emnlp.722.
- **[56] ★** L. Chen *et al.*, "Are we on the right way for evaluating large vision-language models?" in *Proc. NeurIPS*, 2024. arXiv:2403.20330. → Supports a text-only control.
- **[57] ★** B. Jayaraman, C. Guo, and K. Chaudhuri, "Déjà vu memorization in vision-language models," in *Proc. NeurIPS*, 2024. arXiv:2402.02103. → Motivates the memorization check.
- **[58] ★** L. Zheng *et al.*, "Judging LLM-as-a-judge with MT-Bench and Chatbot Arena," in *NeurIPS 2023 Datasets and Benchmarks*. arXiv:2306.05685.
- **[59]** D. Chen *et al.*, "MLLM-as-a-judge…," in *Proc. ICML*, PMLR vol. 235, 2024, pp. 6562–6595. arXiv:2402.04788.
- **[60]** T. Zhang *et al.*, "BERTScore: Evaluating text generation with BERT," in *Proc. ICLR*, 2020. arXiv:1904.09675.
- **[61]** J. Hessel *et al.*, "CLIPScore: A reference-free evaluation metric for image captioning," in *Proc. EMNLP*, 2021, pp. 7514–7528, doi: 10.18653/v1/2021.emnlp-main.595.

## G. Photography and style theory, FSA/OWI

- **[62]** M. Schapiro, "Style," in *Anthropology Today*, A. L. Kroeber, Ed. Univ. of Chicago Press, 1953, pp. 287–312. ⚠ pages from a secondary bibliography.
- **[63] ★** N. Goodman, "The status of style," *Critical Inquiry*, vol. 1, no. 4, pp. 799–811, 1975, doi: 10.1086/447816. ⚠ the summary of the argument is unverified; read it.
- **[64] ★** J. Szarkowski, *The Photographer's Eye*. Museum of Modern Art, 1966. ⚠ cite the edition you hold. → Five characteristics: the thing itself, the detail, the frame, time, vantage point.
- **[65] ★** R. Barthes, *Camera Lucida: Reflections on Photography*, R. Howard, Trans. Hill and Wang, 1981.
- **[66]** S. Sontag, *On Photography*. Farrar, Straus and Giroux, 1977.
- **[67] ★** R. E. Stryker and N. Wood, *In This Proud Land: America 1935–1943 as Seen in the FSA Photographs*. New York Graphic Society, 1973.
- **[68]** C. Fleischhauer and B. W. Brannan, Eds., *Documenting America, 1935–1943*. Univ. of California Press, 1988.
- **[69]** T. Arnold, S. Maples, L. Tilton, and L. Wexler, "Uncovering latent metadata in the FSA-OWI photographic archive," *Digit. Humanit. Q.*, vol. 11, no. 2, 2017. → Frames on one strip share photographer, date, place: split by strip.
- **[70] ★** T. Arnold and L. Tilton, "Distant viewing: Analyzing large visual corpora," *Digit. Scholarship Humanit.*, vol. 34, suppl. 1, pp. i3–i16, 2019, doi: 10.1093/llc/fqz013.

## H. Interpretable concepts (for the subject control, H1c) — added 2026-12-21, verified on the publishers' pages

- **[71]** P. W. Koh, T. Nguyen, Y. S. Tang, S. Mussmann, E. Pierson, B. Kim and P. Liang, "Concept bottleneck models," in *Proc. 37th Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 119, pp. 5338–5348, 2020. — Supports: predicting through a layer of human-named concepts; the subject profile is such a layer (51 subjects), used here as a control, not as the main model.
- **[72]** Y. Yang, A. Panagopoulou, S. Zhou, D. Jin, C. Callison-Burch and M. Yatskar, "Language in a bottle: Language model guided concept bottlenecks for interpretable image classification," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2023, pp. 19187–19197. — Supports: concepts scored with CLIP image–text similarity, then a linear classifier on the scores (same construction as `pstyle topics` + `probe --topics`).

## Data sources

- **[D1]** Library of Congress, Prints & Photographs Div., "FSA/OWI Black-and-White Negatives." https://www.loc.gov/collections/fsa-owi-black-and-white-negatives/ — "No known restrictions on publication."
- **[D2]** Photogrammar (Yale / Univ. of Richmond), FSA-OWI metadata, accessed through the public SQL API. Cite with [69, 70].
- **[D3]** Wikimedia Commons, "Category:Quality images by user." Licences per file (CC BY-SA / CC BY); record them.
- **[D4]** Unsplash, "The Unsplash Dataset — Lite." https://github.com/unsplash/datasets — images may not be redistributed.

## Notes on the six references already in the Word file

- [1] SWE-bench is about code agents, not vision. It supports only a general "LLMs are capable" sentence; consider dropping it.
- [2] (spatial reasoning, Wu et al.) has no venue or ID in the Word file. Complete or replace it.
- [3] IBM web page: replace with the peer-reviewed survey [29].
- [4] BLIP-2: update to ICML 2023 (see [24]).
- [5] GitHub repository: cite the ECCV 2016 paper [41] instead.
- [6] PARA: update to CVPR 2022 (see [43]).
