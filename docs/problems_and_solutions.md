# Engineering Postmortem: Problems Faced & Solutions

Throughout building and scaling this Egyptian Arabizi → Egyptian Arabic transliteration system on `dataset.csv` (`542,947` multi-line documents, `3.25 GB`) under strict CPU/RAM constraints and a zero-external-data rule, we diagnosed and resolved **12 distinct technical problems**. Each is documented below with observed symptoms, root causes, implemented fixes, and measured impact.

---

## Problem 1: Extreme Data Loss in Cleaning v1 (Only 3.66% Retained)

- **Symptom:** The original extractor ([clean_pairs.py](../clean_pairs.py)) kept only **3.66%** of raw Franco characters (41 complete paragraphs across 542,947 records), forcing `baseline_v1` to fall back on sparse lookup tables and leaving **5,983** untransliterated Latin words (`3.24%`) on `dev_eval_10k`.
- **Root Cause:**
  1. `clean_pairs.py` required 100% exact equality of normalized consonant strings (`word_groups()`).
  2. Asymmetric vowel handling: `FR_MAP` stripped all Latin vowels `a, e, i, o, u`, whereas `AR_MAP` mapped Arabic glides `ي/ى → y` and `و → w`. Everyday words like `eh` ↔ `إيه`, `fi` ↔ `في`, `3ala` ↔ `على`, and `kbir` ↔ `كبير` systematically mismatched (`eh` had `h` vs `إيه` `yh`) and dropped whole paragraphs.
  3. Arabizi digits `6` (ط) and `4` (ش) and apostrophe digraphs (`7'`, `3'`, `t'`) were absent or mis-mapped.
- **Solution ([phonetics.py](../cleaning/phonetics.py), [clean_v2.py](../cleaning/clean_v2.py)):**
  - Added complete Arabizi mappings (`6→t`, `4→S`, `7'→X`, `3'→G`, `5'→X`, `2'→Q`, `6'→z`, `9'→d`, etc.) in `DIGRAPH_MAP` and `FR_MAP`.
  - Introduced `sound_v2()` + glide-tolerant `soft_skeleton()` (`SOFT_STRIP_TRANS` strips `y, w, ~`) and `skeleton_similarity()` using Myers' bit-vector `edit_distance()`.
  - Built unequal-line bigram DP alignment (`_dp_align_blocks`) inside `clean_v2.py`, keeping clean Tier 1 (`sim >= 0.68`) and Tier 2 (`sim >= 0.50`) clause pairs instead of discarding entire paragraphs.
- **Measured Impact:** Franco character retention rose from **3.66% → 90.65%** (**24.8×** recovery), yielding **8,884,109** training pairs and **469,612** dev pairs in `1,612.07s`.

---

## Problem 2: Semantic Hallucinations, Paraphrases & Cross-Split Leakage

- **Symptom:** Naive line alignment without verification let long translated paraphrases pass partial prefix matches (`sim >= 0.68`), and normalized duplicate Franco lines overlapped between `train`, `dev`, and `review` splits.
- **Root Cause:** Long lines (`≥ 120` chars) could share matching numbers/proper nouns in the first half while diverging in the second half; additionally, different `ID`s in `dataset.csv` sometimes shared normalized sentences (`group(franco)`).
- **Solution ([clean_v2.py](../cleaning/clean_v2.py), [build_gold_test.py](../modeling/build_gold_test.py)):**
  - Enforced the **half-line anti-hallucination gate** (`min_half >= 0.58` on both halves of any line `≥ 120` chars) plus standalone multi-digit number consistency (`numbers_compatible()`).
  - Preserved frozen `results/modeling/source_split.csv` isolation and stripped any normalized Franco string appearing in `review` or `development` from `train.tsv` (**72,011** cross-split overlaps dropped; **38,103** intra-split duplicates removed).
  - For unseen `gold_test_500.tsv`, added `review.tsv` intrinsic alignment filters (`covered_f == len(fw)`, `covered_a == len(aw)`, `soft_skeleton` edit ratio `<= 0.025`, zero diacritics/lengthened spam) and verified `train_dev_overlap_count: 0`.
- **Measured Impact:** Clean Tier 1 pairs dominated `train.tsv` with strict zero-leakage isolation verified by [test_clean_v2.py](../tests/test_clean_v2.py) and `gold_test_500_audit.json`.

---

## Problem 3: English Loanwords Kept in Latin vs Transliterated Phonetically

- **Symptom:** Early `baseline_v1` and `stat_word_unigram` left **5,983** and **12,548** Latin words in their output (`enta 3amel eh?` → `انت عامل eh؟`, `org` → `org`, `book` → `book`).
- **Root Cause:** `ascii_keep` heuristics preserved common English/Latin words verbatim whenever raw training noise or English acronyms appeared in Arabic targets.
- **Solution ([statistical_lm.py](../modeling/models/statistical_lm.py), [features.py](../modeling/features.py), [neural_data.py](../modeling/neural_data.py)):**
  - Enforced the strict **English-as-Franco domain policy**: cleared `ascii_keep = set()` in `statistical_lm.py`, dropped any training alignment where Arabic target contained Latin (`LATIN_RE.search(ap)`), and added phonetic character fallback (`LATIN_TO_AR_FALLBACK`).
- **Measured Impact:** Untransliterated Latin leftovers dropped from **5,983** (`3.24%`) → **0 (`0.00%`)** on `dev_eval_10k` and `gold_test_500.tsv`; `org` → `أورج`, `book` → `بوك`.

---

## Problem 4: Unconstrained `2:1` Alignment Merges Deleting Content Words

- **Symptom:** In v1, frequent two-word collocations were merged `2:1` into a single Arabic target, causing `stat_viterbi_lm` and `hybrid_final` to swallow content words during decoding (e.g., `7elwa awy` → `حلوة`, deleting `أوي`; `ya hnm` → `هانم`, deleting `يا`).
- **Root Cause:**
  1. `_align_core` checked arbitrary `2:1` spans where `fsoft[i] == ""` (empty consonant skeleton like `ya`, `eh`, `awy`), so `"ya" + "hnm"` had the same consonant skeleton as `"hnm"` (`"hnm"`) and merged `2:1`.
  2. `statistical_lm.py` v1 scored `2:1` merges with only `1.0 * lambda_lm * lm_lp`, giving every `2:1` merge an unfair "free LM step" advantage over two `1:1` tokens.
- **Solution ([features.py](../modeling/features.py), [statistical_lm.py](../modeling/models/statistical_lm.py)):**
  - Restricted `2:1` merges strictly to `FRANCO_PROCLITICS` via `_can_merge_proclitic()`, requiring both a valid proclitic key, non-empty `sound_v2`, and matching Arabic prefix (`PROCLITIC_AR_PREFIXES`).
  - Length-normalized `2:1` LM steps (`2.0 * self.lambda_lm * lm_lp`) inside Viterbi decoding.
- **Measured Impact:** Preserved `حلوة أوي يا هانم` without word deletion and helped cut `stat_viterbi_lm` `dev_10k` CER from `8.40% → 7.42%` (`WER 25.98% → 21.58%`).

---

## Problem 5: Leading-`و` Poisoning from Proclitic `w` / `we` / `wa`

- **Symptom:** Common words decoded with spurious doubled conjunction `و` (e.g., `w ba3deen w yeb3ad w rabna` → `وبعدين و ويبعد و وربنا`, `ba3deen` → `وبعدين`, `bsh3'km` → `ووبشجعكم`).
- **Root Cause:** `_can_merge_proclitic` originally checked `bool(fsoft_tok)` (`w` has `sound_v2="w"`, `SOFT_STRIP_TRANS` strips `w` → `fsoft("w") == ""`), blocking `w + ba3deen` from merging `2:1` in `_align_core`. DP then aligned `w` to nothing and aligned `ba3deen` to `وبعدين`, poisoning `lexicon["ba3deen"]`.
- **Solution ([features.py](../modeling/features.py), [statistical_lm.py](../modeling/models/statistical_lm.py), [repair_stage.py](../modeling/models/repair_stage.py)):**
  - Changed `_can_merge_proclitic` and DP `can_proclitic` to check `bool(fs_tok)` (`sound_v2 != ""`) so `w`/`we`/`wa` always merge `2:1` cleanly.
  - Added `_has_leading_waw_mismatch()` (penalizing `ap.startswith("و")` when `not fp.startswith(("w", "o", "u", "v"))`) in `_align_core` and filtered leading-`و` poison in Pass B when `targets.get(ap[1:], 0) * 4 >= cnt`.
  - Protected Pass A of `PostDecodeRepairer` against unattested `وو` emissions.
- **Measured Impact:** `w ba3deen w yeb3ad w rabna ma3akom` now decodes cleanly as `وبعدين ويبعد وربنا معاكم` (with `w` merged only once per word).

---

## Problem 6: Double-Proclitic Neural Duplication & Autoregressive OOV Repeat Loops

- **Symptom:** Neural v1 mixed `2:1` proclitic merges (`"w rabna"` → `"وربنا"`) into single-word neural training data, causing `w` + `rabna` to emit `و وربنا`; meanwhile long OOV words caused Seq2Seq decoders to get stuck in repeating loops (`strypser` → `الستريبسرينسرينسرينس...`).
- **Root Cause:** Unconstrained greedy decoding up to `max_len=28` without cycle detection or proportional source-word length capping, combined with multi-word targets inside word-level Seq2Seq training TSVs.
- **Solution ([neural_data.py](../modeling/neural_data.py), [seq2seq_rnn.py](../modeling/models/seq2seq_rnn.py), [seq2seq_transformer.py](../modeling/models/seq2seq_transformer.py), [repair_stage.py](../modeling/models/repair_stage.py)):**
  - Enforced strict `1:1` single-word examples (`end_i - start_i == 1`, `" " not in fp/ap`) plus `_has_leading_waw_mismatch` and `soft_skeleton` distance checks inside `neural_data_v3` (`140k`/`5k`).
  - Added `_has_repeat_loop()` (stops generation on `4`-char cycle repeats or `4` identical consecutive characters) and `word_lens` proportional cap (`min(max_len, max(8, 2 * word_len + 3))`) to both `Seq2SeqRNN.decode_greedy` and `Seq2SeqTransformer.decode_greedy`.
  - Added `REPEAT_CYCLE_RE` fallback repair in `PostDecodeRepairer` Pass A.
- **Measured Impact:** Eliminated duplicated proclitics (`و وربنا`) and eliminated runaway OOV loop hallucinations (verified in [test_repair_stage.py](../tests/test_repair_stage.py)).

---

## Problem 7: Transformer v1 Convergence Failure (`25.48%` CER)

- **Symptom:** Model 3 (`Seq2SeqTransformer`) v1 stalled at high loss (`8.24` initial loss, `21.02%` val word CER, `25.48%` `dev_10k` CER), far worse than the BiGRU (`13.93%`).
- **Root Cause:** Default `N(0, 1)` PyTorch `nn.Embedding` weights combined with `* math.sqrt(d_model)` amplified initial embeddings ~11× relative to sinusoidal `PositionalEncoding`, while Post-LN (`norm_first=False`) without warmup destabilized early self-attention gradients.
- **Solution ([seq2seq_transformer.py](../modeling/models/seq2seq_transformer.py), [train_neural.py](../modeling/train_neural.py)):**
  - Switched to **`norm_first=True` Pre-LN** encoder/decoder blocks with final `LayerNorm(d_model)`.
  - Initialized token embeddings to `N(0, d_model ** -0.5)` so `emb * sqrt(d_model)` has unit scale matching `PositionalEncoding`.
  - Added 400-step linear LR warmup before cosine decay and scaled v3 to **3 encoder + 3 decoder layers** (`1,015,121` params) on `neural_data_v3`.
- **Measured Impact:** Transformer `val_word_CER` fell from **`21.02% → 6.89%` (v2) → `5.96%` (v3, `val_word_EM=80.88%`)**, and `dev_10k` CER dropped **`25.48% → 12.10%` (v2) → `10.56%` (v3)**.

---

## Problem 8: Repeated-Consonant Vowel Desync, Tanween `-an`, Leading Glottals & Suffix Splits

- **Symptom:** Even after 8.1M-pair counting, high-frequency everyday words missed `1:1` alignment: `gededa` → `جدا/جيدة` (no `جديدة`), `geded` → `جدد` (no `جديد`), `gedan` → `مدينة/جدا إننا` (no `جدا`), `aslan` → `أصلا أنا`, `abl` → `أبل` (no `قبل`), `l3almna` → `لعالم نا`.
- **Root Cause:**
  1. `sound_v2("gededa")` stripped Latin `e` before `REPEAT_RE` collapsed `d+d → d` (`"gd"`), whereas Arabic `جديدة` retained `ي` until `SOFT_STRIP_TRANS` (`"gdyd" → "gdd"`), giving `"gd"` vs `"gdd"` (`len=2 < 3`, failing both exact and fuzzy matches).
  2. Arabic tanween-fath (`جدا`, `أصلا`, `مثلا`) writes `-ا` without final `ن`, whereas Franco writes `-an` (`fsoft` ends in `n`, `len(ajs) == 2 < 3`).
  3. Initial-glottal omissions (`abl`=`"bl"` vs `قبل`=`"Qbl"`) had `len=2 < 3` and missed fuzzy matching.
  4. `1:2` splitting (`_valid_12_split`) allowed splitting suffixed words onto stray Arabic pronouns (`"إننا"`, `"أنا"`, `"من"`, `"نا"`, `"هم"`).
- **Solution ([features.py](../modeling/features.py), [statistical_lm.py](../modeling/models/statistical_lm.py)):**
  - Added `fsoft_dedup` / `asoft_dedup` (`REPEAT_RE` after `SOFT_STRIP_TRANS`) in `_align_core` fast path & DP (`s11 = 1.75`).
  - Added `_tanween_stem()` matching Franco `-an` stems against Arabic `ا`/`اً` words (`len(ajs) >= 2`), plus tanween priors in `statistical_lm.py`.
  - Added leading-glottal 1-edit DP match (`min_len >= 2`, `fis_tan[-1] == ajs[-1]`, `fi_raw[0] in "aeio" or ajs[0] in ("Q", "E")`).
  - Expanded `_valid_12_split()` & Pass B filters to reject `("إننا", "أننا", "إنا", "أول", "اول", "أنا", "انا", "من", "نا", "ني", "كم", "هم", "هن", "ها")` and leading `"جدا"`.
- **Measured Impact:** `gededa` recovered `جديدة (-0.00316)`, `geded` recovered `جديد (-0.0337)`, `abl` recovered `قبل (-0.00159)`, `gedan` recovered `جدا (-0.05)`, and `l3almna` recovered `[('لعالم', 0.0)]`.

---

## Problem 9: Stale `2:1` Proclitic Merges Shadowing `1:1` Fixes & Compound Proclitics

- **Symptom:** Even after `1:1` `gededa` → `جديدة` (`-0.00316`) was learned, full sentences still decoded `el gededa` → `الجيدة`, `el geded` → `الجدد`, `el ragm` → `الرجم`, `3al shasha` → `عالشاشة`, `fel-barnameg` → `فالبرامج`, and `ll-kornthyeen` → `إلى كورنثيين`.
- **Root Cause:**
  1. `2:1` `can_proclitic` alignment still lacked `f2_soft_dedup`, leaving older poisoned `2:1` distributions (`el gededa → الجيدة`, `el geded → الجدد`) in `lexicon` that overrode `el + gededa` during Viterbi (`lambda_merge=0.5`).
  2. Compound prepositions `3al`, `fel` were in `FRANCO_PROCLITICS` (`عال`, `فال`), and `ll`/`lel` contained `"إلى"` in `lexicon`.
- **Solution ([features.py](../modeling/features.py), [statistical_lm.py](../modeling/models/statistical_lm.py)):**
  - Removed `"fel"`, `"fil"`, `"3al"`, `"3l"` from `FRANCO_PROCLITICS` and `PROCLITIC_AR_PREFIXES`, anchored `compound_proclitics` (`3al→على ال`, `fel/fil→في ال`, `ll/lel→لل`), and added `(في|على)\s+ال\s+` merging in `clean_arabic_clitics_and_hyphens()`.
  - Added `f2_soft_dedup` to `_align_core` `2:1` merging **and** added a data-driven Pass B **`2:1` proclitic consistency rescue** in `statistical_lm.py` that promotes the composed Arabic form `pref + top_stem` whenever `unigrams` attests it strongly (`u_comp > u_cur + 0.5`).
- **Measured Impact:** Rescued **4,046** `2:1` proclitic lexicon entries (`el gededa→الجديدة`, `el geded→الجديد`, `w kal→وقال`, `el ragm→الرغم`), cutting `stat_viterbi_lm` `dev_10k` CER from **`7.42% (v2) → 6.99% (v3) → 6.67% (v4)`** and lifting `gold_500` WordAcc to **`94.01%`**.

---

## Problem 10: Mixed-Script Tokens, Attached Proclitic Digits & Stray Clitic Hyphens

- **Symptom:** Social/informal inputs containing intra-word Arabic+Latin script switches (`5tوتين`, `mمكن`, `eltلاتa2`), attached proclitics on numbers (`w10`), or hyphens (`ال-تلفزيون`, `le-shahr`, `fel-barnameg`) broke word tokenization and left artifacts in Arabic output.
- **Root Cause:** `WORD_RE` split mixed-script tokens cleanly only by script boundary or treated them as OOVs, while hyphenated proclitics (`l`, `le`, `fel`) mapped to standalone prepositions (`إلى`, `في ال`).
- **Solution ([features.py](../modeling/features.py), [statistical_lm.py](../modeling/models/statistical_lm.py), [hybrid_decoder.py](../modeling/models/hybrid_decoder.py)):**
  - Added `normalize_mixed_and_digit_tokens()` using `ARABIC_CHAR_TO_FRANCO` (converting `5tوتين→5twtyn`, `mمكن→mmkn`) and splitting `w10 → w-10` via `PROCLITIC_DIGITS_RE`.
  - Added `is_hyphen_merge` bound-prefix lattice forcing in both decoders plus `clean_arabic_clitics_and_hyphens()`.
- **Measured Impact:** `w10 atfal mato` → `و10 أطفال ماتوا`, `le-shahr ramadan` → `لشهر رمضان`, `fe 5tوتين bas w mمكن` → clean Arabic with zero mixed-script leftovers.

---

## Problem 11: Uncalibrated Hybrid Neural Rescoring & `DOUBLE_WAW_RE` False Positives

- **Symptom:** Early hybrid tuning pushed `lambda_neural` to `0.0` (ignoring neural scores on in-vocab homographs) or perturbed confident `1:1` entries; separately, Stage 5 `PostDecodeRepairer.repair_text()` stripped valid conjunction `و` from words beginning with `و` (`w wade7a` → `وواضحة` wrongly shortened to `واضحة`).
- **Root Cause:**
  1. `hybrid_decoder.py` initially scored raw neural log-probs across arbitrary words rather than relative margins (`nn_lp - max_nn`) gated by `ambig_thresh`, and OOV vs in-vocab tuning skipped fine `lambda_neural`/`lambda_trans` grids.
  2. `DOUBLE_WAW_RE` triggered whenever `unigrams[stem] > unigrams["و" + stem] + 2.0`, which is true for valid Arabic pairs like `واضحة` vs `وواضحة` (`w + wade7a`).
- **Solution ([hybrid_decoder.py](../modeling/models/hybrid_decoder.py), [repair_stage.py](../modeling/models/repair_stage.py)):**
  - Switched hybrid scoring to **confidence-gated centered relative margins** (`math.exp(cands[0][1]) < self.ambig_thresh`, `max(-4.0, nn_lp - max_nn)`), jointly ensembling `rnn_context_best.pt` (`0.15`) + `transformer_context_best.pt` (`0.12`) with `ambig_thresh=0.94`.
  - Guarded `PostDecodeRepairer.repair_segments` Pass B against altering bound proclitic prefixes (`"ل"`, `"لل"`, etc.) and restricted `_fix_double_waw` in `repair_text` strictly to unattested/extreme garbage (`full not in self.stat.unigrams or u_stem > u_full + 7.0`).
- **Measured Impact:** `dev_tune_1k` CER fell from **`6.259%` (`stat_v4`) → `6.007%` (`hybrid_final`)**, `gold_test_500` WordAcc crossed the gate (**`94.54% → 95.09%`**, `EM 66.00% → 69.00%`), `ana mesh fahm el mawdoo3` resolved to `أنا مش فاهم الموضوع`, and `w wade7a` stayed `وواضحة`.

---

## Problem 12: Local CPU/RAM Bottlenecks & Multi-Hour Run Interruptibility

- **Symptom:** Training on `8.14M` pairs and evaluating 70k+ sentences with PyTorch CPU models risked exceeding 15 GB RAM and losing hours of progress on OS sleep/shutdown.
- **Root Cause:** Unbounded in-memory n-gram dictionaries exceed 15 GB RAM; monolithic evaluation re-decoded overlapping slices (`dev_eval_10k`, `literal_92`, `no_latin`, `verified_195`) 2–3× redundantly.
- **Solution ([clean_v2.py](../cleaning/clean_v2.py), [statistical_lm.py](../modeling/models/statistical_lm.py), [train_neural.py](../modeling/train_neural.py), [eval_suite.py](../modeling/eval_suite.py), [predict_submission.py](../predict_submission.py)):**
  - Implemented **shard-level `--resume`** and atomic `.tmp` replacement across Cleaning v2, Statistical LM (2-pass disk-backed counting with `_prune_counter`), PyTorch training (per-150-step + per-epoch checkpoints), and `predict_submission.py`.
  - Upgraded `eval_suite.py` to decode `dev_eval_10k` and `verified_195` once per model via `predict_batch` lookup, giving a ~3× speedup with bit-identical metrics.
- **Measured Impact:** Survived multi-session restarts seamlessly without losing shard or epoch progress, finishing within the 15 GB local RAM ceiling.
