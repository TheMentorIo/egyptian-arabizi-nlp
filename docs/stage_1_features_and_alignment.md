# Stage 1: Tokenization, Normalization, Alignment & Feature Representations

**Primary Module:** [modeling/features.py](../modeling/features.py)  
**Verification:** [tests/test_statistical_lm.py](../tests/test_statistical_lm.py), [tests/test_modeling.py](../tests/test_modeling.py)

---

## 1. Input Normalization & Lossless Span Tokenization

### 1.1 Mixed-Script & Proclitic-Digit Repair (`normalize_mixed_and_digit_tokens`)
Before tokenization, real-world Arabizi inputs frequently mix Arabic keyboard characters mid-word or glue single-letter proclitics directly to multi-digit numbers:
- **Mixed-Script Repair:** Matches intra-word Latin+Arabic tokens (`MIXED_SCRIPT_TOK_RE`) and transliterates embedded Arabic characters back to canonical Franco via `ARABIC_CHAR_TO_FRANCO` (`ا→a`, `ع→3`, `ح→7`, `خ→5`, `ط→6`, `ق→2`, `ت→t`, `ي→y`, ...), skipping diacritics:
  - `5tوتين` → `5twtyn`, `mمكن` → `mmkn`, `eltلاتa2` → `eltlata2`
- **Attached Proclitic + Digits:** `PROCLITIC_DIGITS_RE` (`([wfbkl])(\d{2,}|[01]\d*)`) inserts a clean hyphen boundary while leaving genuine Arabizi numbers (`7al2a`, `3amel`, `2a2anat`) untouched:
  - `w10 atfal mato` → `w-10 atfal mato`

### 1.2 Lossless Span Tokenization (`tokenize_with_spans`)
`TOKENS_RE` splits text into `(start, end, token, is_word)` tuples:
- Word tokens (`WORD_TOKEN_RE`): `[a-zA-Z0-9]+(?:['\u2019][a-zA-Z0-9]+)*|[^\W_]+` — keeps apostrophe digraphs (`7'las`, `3'wamet`, `ma'ak`) as single tokens instead of shattering them on `'`.
- Non-word spans (spaces, hyphens `-`, quotes, colons `:`, commas `,`, question marks `?`, newlines): preserved verbatim for exact layout reconstruction.

---

## 2. Monotonic Phonetic Word Alignment (`_align_core`)

Training both `StatisticalLMTransliterator` and `neural_data.py` requires aligning Franco word sequences $f_0..f_{m-1}$ against Arabic word sequences $a_0..a_{n-1}$. `_align_core` uses a fast linear path ($O(m+n)$) when the whole sentence aligns monotonically, falling back to a **banded DP** (`band = max(4, int(0.18 * max(m, n)))`) otherwise.

### 2.1 Four `1:1` Phonetic Matching Tiers
1. **Exact / Consonant Core (`s11 = 2.0`):** `fi_raw == aw_cf[j-1]` or `sound_v2(f) == sound_v2(a)`.
2. **Soft Skeleton & Tanween `-an` Stem (`s11 = 1.85`):** `fsoft == asoft`, OR `_tanween_stem(fp, fis, aw) == ajs` (`len(ajs) >= 2`). Because Arabic tanween-fath writes `-ا` without `ن` (`جدا`, `أصلا`, `دائما`), `_tanween_stem` strips trailing `"n"` from `fis` when `fp.endswith("an")` and `aw.endswith(("ا", "اً"))`.
3. **Deduplicated Soft Skeleton (`soft_dedup`, `s11 = 1.75`):** Applies `REPEAT_RE` **after** `SOFT_STRIP_TRANS`. Solves vowel-separated duplicate consonants (`gededa` `sound_v2="gd"` vs `جديدة` `sound_v2="gdyd"` → `asoft="gdd"` → `asoft_dedup="gd"`), enabling `1:1` alignment for `gededa ↔ جديدة`, `geded ↔ جديد`, `ta7deed ↔ تحديد`, `mo7addad ↔ محدد`.
4. **Fuzzy & Leading-Glottal 1-Edit (`s11 = 1.1` / `1.05`):** Length $\ge 3$ 1-edit `soft_skeleton` match with shared first or last consonant, plus `min_len >= 2` leading-glottal 1-edit match (`fi_raw[0] in "aeio" or ajs[0] in ("Q", "E")` with `fis_tan[-1] == ajs[-1]`), aligning `abl ↔ قبل` and `adeem ↔ قديم`.
5. **Leading-`و` Guard (`_has_leading_waw_mismatch`, `s11 = -0.8`):** Rejects/penalizes pairing Arabic `و...` with non-`w/o/u/v` Franco tokens.

### 2.2 Guarded `2:1` Proclitic Merges & `1:2` Splits
- **`2:1` Proclitic Merge (`s21 = 2.45 / 2.25 / 2.15`):** Restricted strictly to `FRANCO_PROCLITICS` (`el, al, il, ul, w, we, wa, b, be, bi, f, fe, fi, l, le, li, ll, lel, wel, wal, bel, k, ka, s, sa`) via `_can_merge_proclitic()` (`bool(fs_tok)` required — crucial so `"w"`, `"f"`, `"b"` with empty `fsoft` merge properly!). Note `"3al"`, `"3l"`, `"fel"`, `"fil"` were removed from `FRANCO_PROCLITICS` so `3al` and `fel` remain `1:1` compound prepositions (`على ال`, `في ال`). Accepts exact, `soft`, and `f2_soft_dedup` joins.
- **`1:2` Arabic Split (`s12 = 2.3 / 2.1` via `_valid_12_split`):** Rejects corrupted two-word splits onto standalone particles or suffix fragments (`ap2 in ("إن", "أن", "ان", "إننا", "أننا", "إنا", "أول", "اول", "أنا", "انا", "ا", "أ", "إ", "نا", "ني", "كم", "هم", "هن", "ها")`, `ap2 == "من"` unless `fp.endswith(("men", "mn", "min"))`, `ap1 in ("جدا", "جداً")`, and single-char non-proclitic `ap1`).

---

## 3. Character Alignment & Feature Representations (F1–F4)

To investigate whether character-level features suit Arabizi transliteration better than word-level features, four feature sets were implemented in [modeling/features.py](../modeling/features.py) and benchmarked under controlled evaluation on `dev_eval_10k.tsv` (`v4` suite):

| Representation | Extraction Mechanism | Model | `dev_10k` CER ↓ | `dev_10k` WER ↓ | `dev_10k` EM ↑ | Latin Leftover |
|---|---|---|---:|---:|---:|---:|
| **F1: Word / Clitic Lookup** | Word & valid proclitic bigram spans normalized (`normalize_mixed_and_digit_tokens`) | `stat_word_unigram` | 13.62% | 26.19% | 8.61% | 11,829 (6.67%) |
| **F2: Hierarchical 1–5gram Char Rules** | `letters_v2()` monotonic char alignment + `extract_char_ngram_features(word, i)` (`5→4→3→2→1` window with `^`/`$`) | `stat_char_ngram` | 14.46% | 62.17% | 1.33% | **0 (0.00%)** |
| **F3: Trainable Char Embeddings** | Learned 64-dim dense embeddings on isolated word characters | `rnn_char` (BiGRU+Attn) | 10.74% | 37.00% | 3.37% | **0 (0.00%)** |
| **F4: Char + `±8`-Char Word Context** | `build_context_window(words, k, left=8, right=8)` → `<left> <W> w </W> <right>` | `rnn_context` (v3) / `transformer_context` (v3) | **10.27%** / 10.56% | **35.12%** / 35.30% | **3.71%** / 3.69% | **0 (0.00%)** |

**Key Takeaway:** Character representations (F2/F3/F4) eliminate untransliterated Latin leftovers (`0.00%`), while wrapping the target word in a `±8`-char local neighbor window (`F4`) slashes isolated neural `val_word_CER` from `8.01%` (`rnn_char`) to **`5.92%`** (`rnn_context_v3`).

---

## 4. Arabic Clitic & Hyphen Post-Cleanup (`clean_arabic_clitics_and_hyphens`)

Applied at the end of decoding to normalize Arabic spacing and punctuation boundaries:
- Strips stray direction marks (`\u200e`, `\u200f`) and trailing apostrophes on Arabic letters.
- Attaches unmerged clitic hyphens (`ال-تلفزيون` → `التلفزيون`, `ال-التوحد` → `التوحد`, `و-10` → `و10`, `ل-"..."` → `ل"..."`).
- Glues standalone compound definite prepositions `(في|على)\s+ال\s+` → `على ال...` / `في ال...`, standalone `ال`/`وال`/`بال`/`فال`/`كال`/`لل` onto following Arabic words, and standalone `و ` onto following non-`و` Arabic words (`و مية` → `ومية`).
