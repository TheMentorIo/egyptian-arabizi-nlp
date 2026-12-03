# Experimental Comparison & Error Analysis

## 1. Overall Model Leaderboard (Unbiased `dev_eval_10k` + `verified_195`)

| System | `dev_10k` CER ↓ | `dev_10k` WER ↓ | `dev_10k` EM ↑ | Ortho-Norm CER ↓ | Latin Leftover | `ver_195` CER ↓ | `ver_195` EM ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed Lookup Baseline (v1 data + rules) | **16.18%** | 48.90% | 1.82% | 15.60% | 5,983 (3.24%) | 2.61% | 62.56% |
| F1: Word/Clitic Unigram Lookup (v2 data) | **14.97%** | 32.74% | 6.50% | 14.61% | 12,548 (6.85%) | 6.41% | 49.23% |
| F2: Hierarchical 1-5gram Char Transducer (v2 data) | **14.38%** | 62.38% | 1.32% | 13.48% | 0 (0.00%) | 10.70% | 13.85% |
| F3 + Model 2: BiGRU+Attn (Char Embeddings Only) | **10.66%** | 36.87% | 3.41% | 10.11% | 0 (0.00%) | 5.73% | 37.95% |
| F4 + Model 2: BiGRU+Attn (Char + ±8 Context) | **11.27%** | 36.94% | 3.51% | 10.72% | 0 (0.00%) | 6.97% | 35.90% |
| F4 + Model 3: Compact Char Transformer (±8 Context) | **12.10%** | 39.19% | 2.95% | 11.52% | 0 (0.00%) | 7.43% | 30.26% |
| Model 1: Full Statistical Viterbi + 3-gram Arabic LM | **7.42%** | 21.58% | 11.37% | 6.98% | 0 (0.00%) | 3.48% | 66.67% |
| Model 4 (No Repair): Hybrid Statistical + Neural | **6.82%** | 19.74% | 12.81% | 6.45% | 0 (0.00%) | 2.90% | 74.87% |
| Model 4+5 (Final): Hybrid + Post-Decode Repair | **6.81%** | 19.65% | 13.09% | 6.45% | 0 (0.00%) | 2.91% | 74.87% |

## 1b. Verified Unseen `gold_test_500` Accuracy (Target: ≥95% WordAcc / ≥98% CharAcc)

| System | `gold_test_500` WordAcc ↑ | `gold_test_500` CharAcc ↑ | Ortho CharAcc ↑ | EM ↑ |
|---|---:|---:|---:|---:|
| Model 4 (No Repair): Hybrid Statistical + Neural | **90.60%** | **97.66%** | 97.94% | 45.00% |
| Model 4+5 (Final): Hybrid + Post-Decode Repair | **90.82%** | **97.68%** | 97.95% | 45.40% |

## 2. Length-Bucket Breakdown (`dev_eval_10k`)

| System | 1–5 words CER / EM | 6–15 words CER / EM | 16+ words CER / EM |
|---|---|---|---|
| Fixed Lookup Baseline (v1 data + rules) | 17.43% / 16.99% | 16.51% / 1.04% | 16.07% / 0.07% |
| F1: Word/Clitic Unigram Lookup (v2 data) | 15.58% / 40.19% | 15.49% / 8.20% | 14.82% / 0.54% |
| F2: Hierarchical 1-5gram Char Transducer (v2 data) | 14.28% / 13.52% | 14.36% / 0.55% | 14.39% / 0.00% |
| F3 + Model 2: BiGRU+Attn (Char Embeddings Only) | 11.75% / 25.12% | 11.03% / 3.57% | 10.54% / 0.14% |
| F4 + Model 2: BiGRU+Attn (Char + ±8 Context) | 11.79% / 26.08% | 11.34% / 3.62% | 11.24% / 0.14% |
| F4 + Model 3: Compact Char Transformer (±8 Context) | 12.80% / 22.73% | 12.15% / 2.93% | 12.08% / 0.07% |
| Model 1: Full Statistical Viterbi + 3-gram Arabic LM | 8.41% / 48.80% | 7.71% / 15.51% | 7.32% / 3.40% |
| Model 4 (No Repair): Hybrid Statistical + Neural | 8.01% / 49.76% | 7.12% / 17.62% | 6.72% / 4.50% |
| Model 4+5 (Final): Hybrid + Post-Decode Repair | 8.01% / 50.48% | 7.11% / 18.03% | 6.71% / 4.64% |

## 3. Orthographic vs Transliteration Error Gap (`hybrid_final`)

- **Raw CER:** `6.81%`
- **Hamza-normalized CER (`أ/إ/آ→ا`):** `6.59%` (hamza accounts for `0.23%`)
- **Full Orthography-normalized CER (`أ/إ/آ→ا`, `ة→ه`, `ى→ي`):** `6.45%` (surface Egyptian spelling variants account for `0.37%`)
- **Untransliterated Latin leftovers:** `0` words (`0.00%` vs `5,983` in `baseline_v1`)
- **Multi-digit number mismatches:** `34` / 10,000 sentences

## 4. PDF Specification Sanity Examples

| Franco Input | Expected | `baseline_v1` | `stat_viterbi_lm` | `rnn_context` | `hybrid_final` |
|---|---|---|---|---|---|
| `ana 3ayz aroo7 el gam3a` | أنا عايز أروح الجامعة | أنا عايز أروح الجامعة | أنا عايز أروح الجامعة | أنا عايز أروح الجامعة | **أنا عايز أروح الجامعة** |
| `enta 3amel eh?` | أنت عامل إيه؟ | انت عامل eh؟ | انت عامل إيه؟ | انت عامل إيه؟ | **انت عامل إيه؟** |
| `ana mesh fahm el mawdoo3` | أنا مش فاهم الموضوع | أنا مش فهم الموضوع | أنا مش فهم الموضوع | أنا مش فاهم الموضوع | **أنا مش فهم الموضوع** |
| `momken tesa3edny?` | ممكن تساعدني؟ | ممكن تساعدني؟ | ممكن تساعدني؟ | ممكن تساعدني؟ | **ممكن تساعدني؟** |

## 5. Sample Remaining Errors (`hybrid_final` on `dev_eval_10k`)

- **ID 353842** (edit distance `13`)
  - Franco: `3olama' kteer bey2oolo en el-tw7od momken ykoon nata2'a 3'wamet gena2eya w tahfeezat bey'eya, w da momken ye7sal abl el-wlada w fe bdayet el-tofola.`
  - Reference: علماء كتير بيقولوا إن التوحد ممكن يكون نتيجة عوامل جينية وتحفيزات بيئية، وده ممكن يحصل قبل الولادة وفي بداية الطفولة.
  - Hybrid: علماء كتير بيقولوا إن التوحد ممكن يكون نتيجة عومت جنائية وتحفيزات بيا، ودا ممكن يحصل أبل الولادة وفي بدء الطفولة.
- **ID 200540** (edit distance `4`)
  - Franco: `- W ento tayebeen ya habibty, w rabena yet2abal menna game3an.`
  - Reference: - وانتوا طيبين يا حبيبتي، وربنا يتقبل مننا جميعاً.
  - Hybrid: - وانتوا طيبين يا هبتبت، وربنا يتقبل مننا جميعا.
- **ID 226071** (edit distance `27`)
  - Franco: `warka 3aml afkar Ansh6a ryaDa llsaf eltany mbahra 2nd Halloween nsh6a ryaDa mgaan2a msly.`
  - Reference: ورقة عمل أفكار أنشطة رياضيات للصف التاني مبهرة 2nd Halloween نشاط رياضيات مجاني مسلي.
  - Hybrid: واركا عمل أفكار أنشطة رياضة للأسف التاني مبهرة اند هالوين نشطة رياضة مجانئة مسلي.
- **ID 449837** (edit distance `5`)
  - Franco: `Ana b5er, w bsh3'km ttaba3o el7al2a elly gaya mn "wa7ed mn elnas", ht3'rad yom elgom3a elgaya elsa3a 10 bellyl 3ala 2a2anat el7aya. Matnsosh ttaba3o Bawabat elgomhoria On Line 3ala Google News 3ashan t3rafo kol gdyd.`
  - Reference: أنا بخير، وبشجعكم تتابعوا الحلقة اللي جاية من "واحد من الناس"، هتتعرض يوم الجمعة الجاية الساعة 10 بالليل على قناة الحياة. متنسوش تتابعوا بوابة الجمهورية أون لاين على جوجل نيوز عشان تعرفوا كل جديد.
  - Hybrid: أنا بخير، وبشعكم تتابعوا الحلقة اللي جاية من "واحد من الناس"، هتتعرض يوم الجمعة الجاية الساعة 10 بالليل على قنوات الحياة. متنسوش تتابعوا بوابات الجمهورية أون لاين على جوجل نيوز عشان تعرفوا كل جديد.
- **ID 156010** (edit distance `11`)
  - Franco: `3alam elwelaayat elmet7eda howa elthalth a2dem elma3'yar elwatany fel3alam - 2'adam men 3alam el2e7'telal elbritany aw el3alam thalathy el2alwan elfaransawy.`
  - Reference: علم الولايات المتحدة هو ثالث أقدم المعايير الوطنية في العالم - أقدم من علم الاتحاد البريطاني أو العلم ثلاثي الألوان الفرنسي.
  - Hybrid: عالم الولايات المتحدة هو الثالث أقدم المعايير الوطني في العالم - قدم من عالم الاحتلال البريطاني أو العالم ثلاثي القلوان الفرنسي.
- **ID 516566** (edit distance `17`)
  - Franco: `- Bey2ol en el montakhab el magreby gawy w motatawor, w la3boo matayart keteer ta7t keyada el modareb Hussein Amouta, w kaman fawezow ma3ah bebotola afreeka lilmohaleen. W fel betola de, sagaloh awda3 keteer w magash feehom gon.`
  - Reference: - بيقول إن المنتخب المغربي قوي ومتطور، ولعبوا مباريات كتير تحت قيادة المدرب حسين عموتة، وكمان فازوا معاه ببطولة أفريقيا للمحليين. وفي البطولة دي، سجلوا أهداف كتير ومجاش فيهم جون.
  - Hybrid: - بيقول إن المنتخب المغربي جوي ومتطور، ولعبوا مطايرت كتير تحت أكيد المدرب حسين أموتة، وكمان فازوا معاه ببطولة أفريقيا للمهلين. وفي البطولة دي، سجاله أوضاع كتير ومجاش فيهم جون.
- **ID 468295** (edit distance `4`)
  - Franco: `Kaaman, ba3d el makmelat momken tehtawy 3ala mawad mamnoo3a momken te2ody lel esteb3ad men el monefasat.`
  - Reference: كمان، بعض المكملات ممكن تحتوي على مواد ممنوعة ممكن تؤدي إلى الاستبعاد من المنافسات.
  - Hybrid: كمان، بعض المكملات ممكن تحتوي على مواد ممنوعة ممكن تؤدي إلى استبعاد من المنافسة.
- **ID 480120** (edit distance `5`)
  - Franco: `Elnaharda yom mesh 3ady, yom 26 Yooley 2016, w lesh sam3 khabar hayel men 3ala el-television.`
  - Reference: النهارده يوم مش عادي، يوم 26 يوليه 2016، ولسه سامع خبر هايل من على التلفزيون.
  - Hybrid: النهاردة يوم مش عادي، يوم 26 يوليو 2016, وليش سامع خبر هايل من على التلفزيون.
- **ID 131825** (edit distance `7`)
  - Franco: `El khadem kan beygeeb el mayya el sakhnah le7ad el awda bas sett el beet heya elly kant bet3mel taqosed e3dad el shay.`
  - Reference: الخادم كان بيجيب المية السخنة لغاية الاوضة بس ست البيت هي اللي كانت بتعمل طقوس اعداد الشاي.
  - Hybrid: الخادم كان بيجيب المية السخنه لحد الأوضة بس ست البيت هي اللي كانت بتعمل طقوس إعداد الشاي.
- **ID 36646** (edit distance `17`)
  - Franco: `- W25eran wlesh akheran, hanbas 3ala mawsem a3aseer el-atlanty 2020 bel-arqam wmrاجعa lel-a7'das 3ala khreeta 7wad el-atlanty.`
  - Reference: - وأخيرًا وليس آخرًا، هنبص على موسم أعاصير الأطلنطي 2020 بالأرقام ومراجعة للأحداث على خريطة حوض الأطلنطي.
  - Hybrid: - وآخران وش أخيرا أنا، هنبص على موسم أعاصير الأطلنطي 2020 بالأرقام ومراجعة إلى أحدث على خريطة حوض الأطلنطي.
