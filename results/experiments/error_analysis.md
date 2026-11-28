# Experimental Comparison & Error Analysis

## 1. Overall Model Leaderboard (Unbiased `dev_eval_10k` + `verified_195`)

| System | `dev_10k` CER ↓ | `dev_10k` WER ↓ | `dev_10k` EM ↑ | Ortho-Norm CER ↓ | Latin Leftover | `ver_195` CER ↓ | `ver_195` EM ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed Lookup Baseline (v1 data + rules) | **16.18%** | 48.90% | 1.82% | 15.60% | 5,983 (3.24%) | 2.61% | 62.56% |
| F1: Word/Clitic Unigram Lookup (v2 data) | **15.73%** | 29.94% | 6.06% | 15.38% | 12,825 (7.33%) | 6.57% | 53.85% |
| F2: Hierarchical 1-5gram Char Transducer (v2 data) | **14.30%** | 62.25% | 1.33% | 13.40% | 0 (0.00%) | 10.63% | 13.85% |
| F3 + Model 2: BiGRU+Attn (Char Embeddings Only) | **17.12%** | 55.43% | 1.96% | 16.54% | 0 (0.00%) | 11.86% | 24.62% |
| F4 + Model 2: BiGRU+Attn (Char + ±8 Context) | **13.93%** | 43.28% | 2.40% | 13.20% | 0 (0.00%) | 8.73% | 28.72% |
| F4 + Model 3: Compact Char Transformer (±8 Context) | **25.48%** | 68.21% | 0.04% | 24.69% | 0 (0.00%) | 27.95% | 0.51% |
| Model 1: Full Statistical Viterbi + 3-gram Arabic LM | **8.40%** | 25.98% | 9.12% | 7.98% | 189 (0.11%) | 3.63% | 66.67% |
| Model 4 (Final): Hybrid Statistical LM + BiGRU Context | **8.00%** | 23.95% | 9.78% | 7.65% | 175 (0.10%) | 3.56% | 67.69% |

## 2. Length-Bucket Breakdown (`dev_eval_10k`)

| System | 1–5 words CER / EM | 6–15 words CER / EM | 16+ words CER / EM |
|---|---|---|---|
| Fixed Lookup Baseline (v1 data + rules) | 17.43% / 16.99% | 16.51% / 1.04% | 16.07% / 0.07% |
| F1: Word/Clitic Unigram Lookup (v2 data) | 16.60% / 37.20% | 16.48% / 7.51% | 15.52% / 0.63% |
| F2: Hierarchical 1-5gram Char Transducer (v2 data) | 14.26% / 13.52% | 14.31% / 0.58% | 14.30% / 0.00% |
| F3 + Model 2: BiGRU+Attn (Char Embeddings Only) | 17.21% / 16.75% | 17.07% / 1.54% | 17.13% / 0.05% |
| F4 + Model 2: BiGRU+Attn (Char + ±8 Context) | 15.23% / 19.26% | 14.31% / 2.12% | 13.80% / 0.10% |
| F4 + Model 3: Compact Char Transformer (±8 Context) | 35.90% / 0.48% | 27.61% / 0.00% | 24.68% / 0.00% |
| Model 1: Full Statistical Viterbi + 3-gram Arabic LM | 8.92% / 44.26% | 8.55% / 12.20% | 8.35% / 2.12% |
| Model 4 (Final): Hybrid Statistical LM + BiGRU Context | 8.75% / 45.10% | 8.23% / 13.19% | 7.93% / 2.56% |

## 3. Orthographic vs Transliteration Error Gap (`hybrid_final`)

- **Raw CER:** `8.00%`
- **Hamza-normalized CER (`أ/إ/آ→ا`):** `7.78%` (hamza accounts for `0.22%`)
- **Full Orthography-normalized CER (`أ/إ/آ→ا`, `ة→ه`, `ى→ي`):** `7.65%` (surface Egyptian spelling variants account for `0.35%`)
- **Untransliterated Latin leftovers:** `175` words (`0.10%` vs `5,983` in `baseline_v1`)
- **Multi-digit number mismatches:** `37` / 10,000 sentences

## 4. PDF Specification Sanity Examples

| Franco Input | Expected | `baseline_v1` | `stat_viterbi_lm` | `rnn_context` | `hybrid_final` |
|---|---|---|---|---|---|
| `ana 3ayz aroo7 el gam3a` | أنا عايز أروح الجامعة | أنا عايز أروح الجامعة | أنا عايز أروح الجامعة | أنا عايز أروح الجامعة | **أنا عايز أروح الجامعة** |
| `enta 3amel eh?` | أنت عامل إيه؟ | انت عامل eh؟ | انت عامل إيه؟ | إنت عمل إيه؟ | **إنت عامل إيه؟** |
| `ana mesh fahm el mawdoo3` | أنا مش فاهم الموضوع | أنا مش فهم الموضوع | أنا مش فهم الموضوع | أنا مش فهم الموضوع | **أنا مش فهم الموضوع** |
| `momken tesa3edny?` | ممكن تساعدني؟ | ممكن تساعدني؟ | ممكن تساعدني؟ | ممكن تساعدني؟ | **ممكن تساعدني؟** |

## 5. Sample Remaining Errors (`hybrid_final` on `dev_eval_10k`)

- **ID 353842** (edit distance `11`)
  - Franco: `3olama' kteer bey2oolo en el-tw7od momken ykoon nata2'a 3'wamet gena2eya w tahfeezat bey'eya, w da momken ye7sal abl el-wlada w fe bdayet el-tofola.`
  - Reference: علماء كتير بيقولوا إن التوحد ممكن يكون نتيجة عوامل جينية وتحفيزات بيئية، وده ممكن يحصل قبل الولادة وفي بداية الطفولة.
  - Hybrid: علماء كتير بيقولوا إن التوحد ممكن يكون نتيجة عوامت جنائية و وتحفيزات بيئية، ودا ممكن يحصل أبل الولادة وفي بدء الطفولة.
- **ID 200540** (edit distance `2`)
  - Franco: `- W ento tayebeen ya habibty, w rabena yet2abal menna game3an.`
  - Reference: - وانتوا طيبين يا حبيبتي، وربنا يتقبل مننا جميعاً.
  - Hybrid: - وانتوا طيبين يا هبيبتي، وربنا يتقبل مننا جميعا.
- **ID 226071** (edit distance `25`)
  - Franco: `warka 3aml afkar Ansh6a ryaDa llsaf eltany mbahra 2nd Halloween nsh6a ryaDa mgaan2a msly.`
  - Reference: ورقة عمل أفكار أنشطة رياضيات للصف التاني مبهرة 2nd Halloween نشاط رياضيات مجاني مسلي.
  - Hybrid: واركا عمل أفكار أنشطة رياضة للصف التاني مبهرة أند هالوين نشطة رياضة مجانقة مسلي.
- **ID 449837** (edit distance `14`)
  - Franco: `Ana b5er, w bsh3'km ttaba3o el7al2a elly gaya mn "wa7ed mn elnas", ht3'rad yom elgom3a elgaya elsa3a 10 bellyl 3ala 2a2anat el7aya. Matnsosh ttaba3o Bawabat elgomhoria On Line 3ala Google News 3ashan t3rafo kol gdyd.`
  - Reference: أنا بخير، وبشجعكم تتابعوا الحلقة اللي جاية من "واحد من الناس"، هتتعرض يوم الجمعة الجاية الساعة 10 بالليل على قناة الحياة. متنسوش تتابعوا بوابة الجمهورية أون لاين على جوجل نيوز عشان تعرفوا كل جديد.
  - Hybrid: أنا بخير، و وبشعكم تتابعوا الحلقة الجاية من "واحد من الناس"، هتتعرض يوم الجمعة الجاية الساعة 10 بالليل على قنوات الحياة. متنسوش تتابعوا بوابات الجمهورية أون لاين على جوجل news عشان تعرفوا كل جديد.
- **ID 156010** (edit distance `14`)
  - Franco: `3alam elwelaayat elmet7eda howa elthalth a2dem elma3'yar elwatany fel3alam - 2'adam men 3alam el2e7'telal elbritany aw el3alam thalathy el2alwan elfaransawy.`
  - Reference: علم الولايات المتحدة هو ثالث أقدم المعايير الوطنية في العالم - أقدم من علم الاتحاد البريطاني أو العلم ثلاثي الألوان الفرنسي.
  - Hybrid: عالم الولايات المتحدة هو الثالث أقدم المعايير الوطني في العالم - قدم من العالم الاحتلال البريطاني أو العالم ثلاثي القلون الفرنسي.
- **ID 516566** (edit distance `23`)
  - Franco: `- Bey2ol en el montakhab el magreby gawy w motatawor, w la3boo matayart keteer ta7t keyada el modareb Hussein Amouta, w kaman fawezow ma3ah bebotola afreeka lilmohaleen. W fel betola de, sagaloh awda3 keteer w magash feehom gon.`
  - Reference: - بيقول إن المنتخب المغربي قوي ومتطور، ولعبوا مباريات كتير تحت قيادة المدرب حسين عموتة، وكمان فازوا معاه ببطولة أفريقيا للمحليين. وفي البطولة دي، سجلوا أهداف كتير ومجاش فيهم جون.
  - Hybrid: - بيقول إن المنتخب المغربي جوي متطور، ولعبوا مطيرت كتير تحت كيادة المدرب حسين أموتة، وكمان فازوا معاه ببطولة أفريقيا للمهلين. و وفل بطولة دي، سجاله أوضاع كتير ماجاش فيهم جون.
- **ID 505747** (edit distance `1`)
  - Franco: `bema enhom by3melo el tawjeeh, mozwed el khdema beyb2a 3ando ma3refa kamla be kol el mawak3 elly betezorha (tar5 el tasef beta3k).`
  - Reference: بما إنهم بيعملوا التوجيه، مزود الخدمة بيبقى عنده معرفة كاملة بكل المواقع اللي بتزورها (تاريخ التصفح بتاعك).
  - Hybrid: بما إنهم بيعملوا التوجيه، مزود الخدمة بيبقى عنده معرفة كاملة بكل المواقع اللي بتزورها (تاريخ التصف بتاعك).
- **ID 468295** (edit distance `6`)
  - Franco: `Kaaman, ba3d el makmelat momken tehtawy 3ala mawad mamnoo3a momken te2ody lel esteb3ad men el monefasat.`
  - Reference: كمان، بعض المكملات ممكن تحتوي على مواد ممنوعة ممكن تؤدي إلى الاستبعاد من المنافسات.
  - Hybrid: كمان، بعض المكملات ممكن تحتوي على مواد ممنوعة ممكن تؤدي للاستبعاد من المنافسة.
- **ID 480120** (edit distance `10`)
  - Franco: `Elnaharda yom mesh 3ady, yom 26 Yooley 2016, w lesh sam3 khabar hayel men 3ala el-television.`
  - Reference: النهارده يوم مش عادي، يوم 26 يوليه 2016، ولسه سامع خبر هايل من على التلفزيون.
  - Hybrid: النهاردة يوم مش عادي، يوم 26 يوليو 2016, و لش سمع خبر هايل من على-تلفزيون.
- **ID 131825** (edit distance `6`)
  - Franco: `El khadem kan beygeeb el mayya el sakhnah le7ad el awda bas sett el beet heya elly kant bet3mel taqosed e3dad el shay.`
  - Reference: الخادم كان بيجيب المية السخنة لغاية الاوضة بس ست البيت هي اللي كانت بتعمل طقوس اعداد الشاي.
  - Hybrid: الخادم كان بيجيب المية السخنة لحد الأوضة بس ست البيت هي اللي كانت بتعمل طقوس إعداد الشاي.
