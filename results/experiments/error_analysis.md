# Experimental Comparison & Error Analysis

## 1. Overall Model Leaderboard (Unbiased `dev_eval_10k` + `verified_195`)

| System | `dev_10k` CER ↓ | `dev_10k` WER ↓ | `dev_10k` EM ↑ | Ortho-Norm CER ↓ | Latin Leftover | `ver_195` CER ↓ | `ver_195` EM ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed Lookup Baseline (v1 data + rules) | **16.18%** | 48.90% | 1.82% | 15.60% | 5,983 (3.24%) | 2.61% | 62.56% |
| F1: Word/Clitic Unigram Lookup (v2 data) | **13.62%** | 26.19% | 8.61% | 13.31% | 11,829 (6.67%) | 5.15% | 67.69% |
| F2: Hierarchical 1-5gram Char Transducer (v2 data) | **14.46%** | 62.17% | 1.33% | 13.55% | 0 (0.00%) | 10.67% | 13.85% |
| F3 + Model 2: BiGRU+Attn (Char Embeddings Only) | **10.74%** | 37.00% | 3.37% | 10.19% | 0 (0.00%) | 5.84% | 36.92% |
| F4 + Model 2: BiGRU+Attn (Char + ±8 Context) | **10.27%** | 35.12% | 3.71% | 9.59% | 0 (0.00%) | 5.29% | 46.67% |
| F4 + Model 3: Compact Char Transformer (±8 Context) | **10.56%** | 35.30% | 3.69% | 10.01% | 0 (0.00%) | 5.70% | 44.62% |
| Model 1: Full Statistical Viterbi + 3-gram Arabic LM | **6.67%** | 19.19% | 13.15% | 6.29% | 0 (0.00%) | 3.06% | 71.79% |
| Model 4 (No Repair): Hybrid Statistical + Neural | **6.50%** | 18.69% | 13.72% | 6.14% | 0 (0.00%) | 2.91% | 74.36% |
| Model 4+5 (Final): Hybrid + Post-Decode Repair | **6.42%** | 18.30% | 14.46% | 6.07% | 0 (0.00%) | 2.90% | 75.38% |

## 1b. Verified Unseen `gold_test_500` Accuracy (Target: ≥95% WordAcc / ≥98% CharAcc)

| System | `gold_test_500` WordAcc ↑ | `gold_test_500` CharAcc ↑ | Ortho CharAcc ↑ | EM ↑ |
|---|---:|---:|---:|---:|
| Fixed Lookup Baseline (v1 data + rules) | **70.29%** | **89.98%** | 90.31% | 16.60% |
| F1: Word/Clitic Unigram Lookup (v2 data) | **91.01%** | **94.69%** | 94.89% | 54.80% |
| F2: Hierarchical 1-5gram Char Transducer (v2 data) | **60.11%** | **92.33%** | 93.36% | 10.00% |
| F3 + Model 2: BiGRU+Attn (Char Embeddings Only) | **79.00%** | **95.10%** | 95.53% | 22.80% |
| F4 + Model 2: BiGRU+Attn (Char + ±8 Context) | **81.70%** | **95.75%** | 96.30% | 26.20% |
| F4 + Model 3: Compact Char Transformer (±8 Context) | **81.52%** | **95.57%** | 95.97% | 26.40% |
| Model 1: Full Statistical Viterbi + 3-gram Arabic LM | **94.01%** | **98.49%** | 98.72% | 63.80% |
| Model 4 (No Repair): Hybrid Statistical + Neural | **94.54%** | **98.66%** | 98.88% | 66.00% |
| Model 4+5 (Final): Hybrid + Post-Decode Repair | **95.09%** | **98.79%** | 98.98% | 69.00% |

## 2. Length-Bucket Breakdown (`dev_eval_10k`)

| System | 1–5 words CER / EM | 6–15 words CER / EM | 16+ words CER / EM |
|---|---|---|---|
| Fixed Lookup Baseline (v1 data + rules) | 17.43% / 16.99% | 16.51% / 1.04% | 16.07% / 0.07% |
| F1: Word/Clitic Unigram Lookup (v2 data) | 14.69% / 42.34% | 14.38% / 11.33% | 13.39% / 2.03% |
| F2: Hierarchical 1-5gram Char Transducer (v2 data) | 14.31% / 13.40% | 14.46% / 0.61% | 14.46% / 0.00% |
| F3 + Model 2: BiGRU+Attn (Char Embeddings Only) | 11.75% / 24.76% | 11.08% / 3.54% | 10.63% / 0.14% |
| F4 + Model 2: BiGRU+Attn (Char + ±8 Context) | 11.48% / 25.84% | 10.59% / 4.12% | 10.16% / 0.23% |
| F4 + Model 3: Compact Char Transformer (±8 Context) | 11.87% / 25.00% | 10.87% / 4.03% | 10.45% / 0.37% |
| Model 1: Full Statistical Viterbi + 3-gram Arabic LM | 7.92% / 50.24% | 6.99% / 18.06% | 6.56% / 4.76% |
| Model 4 (No Repair): Hybrid Statistical + Neural | 7.86% / 50.72% | 6.82% / 19.04% | 6.38% / 5.09% |
| Model 4+5 (Final): Hybrid + Post-Decode Repair | 7.72% / 52.15% | 6.74% / 20.00% | 6.30% / 5.60% |

## 3. Orthographic vs Transliteration Error Gap (`hybrid_final`)

- **Raw CER:** `6.42%`
- **Hamza-normalized CER (`أ/إ/آ→ا`):** `6.20%` (hamza accounts for `0.22%`)
- **Full Orthography-normalized CER (`أ/إ/آ→ا`, `ة→ه`, `ى→ي`):** `6.07%` (surface Egyptian spelling variants account for `0.35%`)
- **Untransliterated Latin leftovers:** `0` words (`0.00%` vs `5,983` in `baseline_v1`)
- **Multi-digit number mismatches:** `34` / 10,000 sentences

## 4. PDF Specification Sanity Examples

| Franco Input | Expected | `baseline_v1` | `stat_viterbi_lm` | `rnn_context` | `hybrid_final` |
|---|---|---|---|---|---|
| `ana 3ayz aroo7 el gam3a` | أنا عايز أروح الجامعة | أنا عايز أروح الجامعة | أنا عايز أروح الجامعة | أنا عايز أروح الجامعة | **أنا عايز أروح الجامعة** |
| `enta 3amel eh?` | أنت عامل إيه؟ | انت عامل eh؟ | انت عامل إيه؟ | انت عامل إيه؟ | **انت عامل إيه؟** |
| `ana mesh fahm el mawdoo3` | أنا مش فاهم الموضوع | أنا مش فهم الموضوع | أنا مش فهم الموضوع | أنا مش فهم الموضوع | **أنا مش فاهم الموضوع** |
| `momken tesa3edny?` | ممكن تساعدني؟ | ممكن تساعدني؟ | ممكن تساعدني؟ | ممكن تساعدني؟ | **ممكن تساعدني؟** |

## 5. Sample Remaining Errors (`hybrid_final` on `dev_eval_10k`)

- **ID 353842** (edit distance `12`)
  - Franco: `3olama' kteer bey2oolo en el-tw7od momken ykoon nata2'a 3'wamet gena2eya w tahfeezat bey'eya, w da momken ye7sal abl el-wlada w fe bdayet el-tofola.`
  - Reference: علماء كتير بيقولوا إن التوحد ممكن يكون نتيجة عوامل جينية وتحفيزات بيئية، وده ممكن يحصل قبل الولادة وفي بداية الطفولة.
  - Hybrid: علماء كتير بيقولوا إن التوحد ممكن يكون نتيجة عومت جنائية وتحفيزات بيا، ودا ممكن يحصل قبل الولادة وفي بدء الطفولة.
- **ID 200540** (edit distance `4`)
  - Franco: `- W ento tayebeen ya habibty, w rabena yet2abal menna game3an.`
  - Reference: - وانتوا طيبين يا حبيبتي، وربنا يتقبل مننا جميعاً.
  - Hybrid: - وانتوا طيبين يا هبتبت، وربنا يتقبل مننا جميعا.
- **ID 226071** (edit distance `25`)
  - Franco: `warka 3aml afkar Ansh6a ryaDa llsaf eltany mbahra 2nd Halloween nsh6a ryaDa mgaan2a msly.`
  - Reference: ورقة عمل أفكار أنشطة رياضيات للصف التاني مبهرة 2nd Halloween نشاط رياضيات مجاني مسلي.
  - Hybrid: واركا عمل أفكار أنشطة رياضة للصف التاني مبهرة اند هالوين نشطة رياضة مجانئة مسلي.
- **ID 449837** (edit distance `5`)
  - Franco: `Ana b5er, w bsh3'km ttaba3o el7al2a elly gaya mn "wa7ed mn elnas", ht3'rad yom elgom3a elgaya elsa3a 10 bellyl 3ala 2a2anat el7aya. Matnsosh ttaba3o Bawabat elgomhoria On Line 3ala Google News 3ashan t3rafo kol gdyd.`
  - Reference: أنا بخير، وبشجعكم تتابعوا الحلقة اللي جاية من "واحد من الناس"، هتتعرض يوم الجمعة الجاية الساعة 10 بالليل على قناة الحياة. متنسوش تتابعوا بوابة الجمهورية أون لاين على جوجل نيوز عشان تعرفوا كل جديد.
  - Hybrid: أنا بخير، وبشعكم تتابعوا الحلقة اللي جاية من "واحد من الناس"، هتتعرض يوم الجمعة الجاية الساعة 10 بالليل على قنوات الحياة. متنسوش تتابعوا بوابات الجمهورية أون لاين على جوجل نيوز عشان تعرفوا كل جديد.
- **ID 156010** (edit distance `8`)
  - Franco: `3alam elwelaayat elmet7eda howa elthalth a2dem elma3'yar elwatany fel3alam - 2'adam men 3alam el2e7'telal elbritany aw el3alam thalathy el2alwan elfaransawy.`
  - Reference: علم الولايات المتحدة هو ثالث أقدم المعايير الوطنية في العالم - أقدم من علم الاتحاد البريطاني أو العلم ثلاثي الألوان الفرنسي.
  - Hybrid: علم الولايات المتحدة هو ثالث أقدم المعايير الوطني في العالم - قدم من عالم الاحتلال البريطاني أو العالم ثلاثي القلوان الفرنسي.
- **ID 516566** (edit distance `13`)
  - Franco: `- Bey2ol en el montakhab el magreby gawy w motatawor, w la3boo matayart keteer ta7t keyada el modareb Hussein Amouta, w kaman fawezow ma3ah bebotola afreeka lilmohaleen. W fel betola de, sagaloh awda3 keteer w magash feehom gon.`
  - Reference: - بيقول إن المنتخب المغربي قوي ومتطور، ولعبوا مباريات كتير تحت قيادة المدرب حسين عموتة، وكمان فازوا معاه ببطولة أفريقيا للمحليين. وفي البطولة دي، سجلوا أهداف كتير ومجاش فيهم جون.
  - Hybrid: - بيقول إن المنتخب المغربي جوي ومتطور، ولعبوا مطايرت كتير تحت قيادة المدرب حسين أموتة، وكمان فازوا معاه ببطولة أفريقيا للمهلين. وفي البطولة دي، سجاله أوضاع كتير ومجاش فيهم جون.
- **ID 505747** (edit distance `1`)
  - Franco: `bema enhom by3melo el tawjeeh, mozwed el khdema beyb2a 3ando ma3refa kamla be kol el mawak3 elly betezorha (tar5 el tasef beta3k).`
  - Reference: بما إنهم بيعملوا التوجيه، مزود الخدمة بيبقى عنده معرفة كاملة بكل المواقع اللي بتزورها (تاريخ التصفح بتاعك).
  - Hybrid: بما إنهم بيعملوا التوجيه، مزود الخدمة بيبقى عنده معرفة كاملة بكل المواقع اللي بتزورها (تاريخ التصف بتاعك).
- **ID 468295** (edit distance `6`)
  - Franco: `Kaaman, ba3d el makmelat momken tehtawy 3ala mawad mamnoo3a momken te2ody lel esteb3ad men el monefasat.`
  - Reference: كمان، بعض المكملات ممكن تحتوي على مواد ممنوعة ممكن تؤدي إلى الاستبعاد من المنافسات.
  - Hybrid: كمان، بعض المكملات ممكن تحتوي على مواد ممنوعة ممكن تؤدي للاستبعاد من المنافسة.
- **ID 480120** (edit distance `5`)
  - Franco: `Elnaharda yom mesh 3ady, yom 26 Yooley 2016, w lesh sam3 khabar hayel men 3ala el-television.`
  - Reference: النهارده يوم مش عادي، يوم 26 يوليه 2016، ولسه سامع خبر هايل من على التلفزيون.
  - Hybrid: النهاردة يوم مش عادي، يوم 26 يوليو 2016, وليش سامع خبر هايل من على التلفزيون.
- **ID 131825** (edit distance `6`)
  - Franco: `El khadem kan beygeeb el mayya el sakhnah le7ad el awda bas sett el beet heya elly kant bet3mel taqosed e3dad el shay.`
  - Reference: الخادم كان بيجيب المية السخنة لغاية الاوضة بس ست البيت هي اللي كانت بتعمل طقوس اعداد الشاي.
  - Hybrid: الخادم كان بيجيب المية السخنة لحد الأوضة بس ست البيت هي اللي كانت بتعمل طقوس إعداد الشاي.
