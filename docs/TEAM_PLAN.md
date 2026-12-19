# Team plan: Akshara (PS1 Kannada Spell-Checker & Smart Keyboard)

One-line pitch: *A Kannada keyboard that checks words as root + suffixes, measures typos in aksharas,
and shows, task by task, where classical NLP still beats a transformer and where it doesn't.*

All numbers below come from `reports/RESULTS.md` (dev corpus: 6,172 training sentences). Re-run
`scripts/evaluate.py` after training on the full Wikipedia + IndicCorp data and with MuRIL, then update
the slides with those numbers.

---

## Rules checklist

| Rule | How we meet it |
|---|---|
| One problem statement | PS1 (Kannada) |
| Classical (Modules 1-4) vs transformer (Module 5) for **every** core task, metrics for both | Table below; every row is computed by `scripts/evaluate.py` |
| Open-source libraries / models | Python, NumPy, scikit-learn, Flask, PyTorch, Hugging Face Transformers; MuRIL / IndicBERT / our KanBERT-mini |
| Hidden test set, given format | `scripts/predict.py` (txt / tsv / csv / jsonl; keeps ids), rehearsed with `make_sample_testset.py` + `score.py` |
| Every member explains their own workstream | Sections M1-M5 below, each with a talk outline and Q&A prep |

| Core task | Classical (Modules 1-4) | Transformer (Module 5) | Metric |
|---|---|---|---|
| Tokenisation | regex tokenizer + akshara FSA | WordPiece (KanBERT-mini / MuRIL) | units per word, words kept whole |
| Morphology | FST analyser | subword boundaries | root/suffix accuracy, boundary F1 |
| Language modelling | Laplace / add-k / Good-Turing / Kneser-Ney | masked LM | perplexity vs pseudo-perplexity |
| Correction ranking | noisy channel + n-gram | noisy channel + MLM, hybrid | top-1 / top-5 / MRR |
| Next-word prediction | n-gram | MLM rerank and [MASK] fill | top-k, MRR, keystroke savings |

## Syllabus coverage

| Module | Topics used | Lab practicals covered | Files |
|---|---|---|---|
| 1 Word-level analysis | regex, FSA, tokenisation, corpus, morphological parsing, spelling error detection & correction | P1 tokenisation & stop words, P2 stemming/lemmatisation (analyser = Kannada lemmatiser), P3 corpus program, P4 text processing | `akshara.py`, `corpus.py`, `morphology.py`, `errormodel.py`, `translit.py` |
| 2 N-grams | n-gram LMs, perplexity, sampling, add-one/Laplace, Good-Turing; self-study: advanced Good-Turing | P1 n-gram model, P2 smoothing methods, P3 Good-Turing frequency | `ngram.py` |
| 3 Lexical semantics | TF-IDF weighting, cosine similarity, contextual embeddings (BERT) | P2 TF-IDF vectorisation, P3 vector similarity, P4 contextual BERT | `candidates.py` (TfidfRetriever), `transformer_lm.py` |
| 4 Information retrieval | indexing, inverted index, stemming in IR | P3 IR with indexing & stemming | `candidates.py` (SymSpell index) |
| 5 Large language models | BERT-family transformers, attention, positional encoding | P1 positional encoding (inside our BERT) | `transformer_lm.py`, `scripts/train_mini_bert.py` |

---

## M1: Corpus & Unicode (Workstream 1)

**Built:** `knlp/akshara.py`, `knlp/corpus.py`, `scripts/build_corpus.py`
- Wikipedia XML dump streamer + wikitext cleaner (regex cascade), IndicCorp streamer, de-duplication, train/dev/test split
- Unicode normalisation: NFC, ZWJ/ZWNJ removal, Kannada digits, legacy vowel-sign sequences (ೆ+ೕ → ೇ)
- **Akshara segmenter**: a finite-state pattern `(C ್)* C (್ | vowel-sign)? (ಂ|ಃ)? | V (ಂ|ಃ)?`
- Word-frequency lexicon, corpus statistics, stop-word list

**Numbers to present**
- Average Kannada word = **3.2 aksharas but 5.9 code points**, which is why edits are counted in aksharas
- Type/token ratio 0.34 and **66% of word types appear only once** (agglutination)
- 25.4% of test tokens are unseen in training, yet they are correct words. This sets up M2's story.
- Classical vs transformer: regex tokenizer keeps 100% of words whole; KanBERT WordPiece needs **1.68 pieces per word** and keeps only 59% whole

**Demo moment:** type ಲಕ್ಷ್ಮೀ and show 2 aksharas vs 6 code points (`python -m knlp.akshara`).

**Talk outline (90 s):** data sources → cleaning pipeline → why NFC + ZWJ matter → akshara FSA → statistics that motivate the project.

**Likely questions**
- *Why remove ZWJ/ZWNJ?* They change only rendering, not spelling. Keeping them would create two lexicon entries for one word.
- *Why not just use `\X` (grapheme clusters)?* Unicode grapheme rules split Kannada conjuncts (ಕ್ಷ) into separate clusters; our FSA keeps a conjunct with its vowel sign, which is the unit a writer thinks in.
- *How do you handle 2 GB IndicCorp?* Everything streams line by line (`read_plain`), and `--max-indiccorp` samples.

---

## M2: Morphology (Workstream 2)

**Built:** `knlp/morphology.py`, `data/seed_roots.txt`, `data/gold/morph_gold.tsv`
- Two-level, right-to-left finite-state analyser: clitic layer (-ಊ, -ಏ with vowel-replacement sandhi) → inflection layer (7 paradigms: noun classes A / AM / E / U / C, verb classes U / E; case, number, tense, person-number-gender, passive, modal) → root restoration (ಮಾಡ + ು → ಮಾಡು)
- Same tables run as a **generator** (`generate(root, suffix)`), which M3 uses to re-inflect a corrected root
- **Unsupervised root induction** from paradigm evidence, with a fragment guard (rejects ಮನೆಗೆ = ಮನೆ+ಗೆ and the bogus ಭಾರತದು)

**Numbers to present**
- Gold set (72 words): **100%** root+suffix accuracy with seed dictionary; **88.9% with corpus-induced roots only**
- Detection false alarms drop from **24.2% → 20.8%** from morphology alone (M3's table)
- Classical vs transformer: morpheme-boundary F1 **FST 100% vs WordPiece 43.7%**. A subword tokenizer doesn't find Kannada morpheme boundaries.
- Morpheme-level LM cuts the `<unk>` rate from 32.7% → 23.7%

**Demo moment:** click ಮರಗಳಲ್ಲಿಯೂ in the keyboard: ಮರ + PL.LOC.ALSO.

**Talk outline:** agglutination problem → FST design (draw the 3 layers) → sandhi examples → root induction → results.

**Likely questions**
- *Why rule-based, not neural?* Syllabus Module 1 (FST morphology), it works with zero labelled data, it's explainable, and it also generates forms, which a classifier cannot.
- *What doesn't it cover?* Irregular verbs (ಬಂದ, ಹೋದ), compounds, derivational morphology; those fall back to the lexicon.
- *Isn't 100% on gold cheating?* That row uses the seed dictionary; we also report 88.9% with induced roots only.

---

## M3: Error detection & correction (Workstream 3)

**Built:** `knlp/errormodel.py`, `knlp/candidates.py`, `knlp/corrector.py`
- **Akshara-weighted Damerau-Levenshtein**: vowel length 0.30, aspiration 0.35, sibilants 0.35, retroflex/dental 0.40, gemination 0.35, anusvara 0.40, voicing 0.60
- **Akshara SymSpell** (symmetric-delete inverted index, Module 4) and **TF-IDF + cosine** retriever (Module 3)
- **Morphology-factored candidates** (fix root + re-inflect, or fix suffix)
- Noisy channel: `log P(typo|c)·β + λ·log P_LM(c|context)`; β, λ, keep prior and real-word margin all grid-searched on dev
- Realistic typo generator (9 error types) for evaluation

**Numbers to present**
- Detection F1 64.4 → **67.1**, false alarms 24.2% → **13.7%**; auto-correct precision **86.3%** at a 2% false-alarm rate
- Retrieval: akshara index is **3.8x smaller** (83k vs 314k keys) with **higher recall** (69.1% vs 66.8%); with morphology **71.7%**, above the 69.4% whole-word lexicon ceiling
- Correction top-1: Levenshtein + frequency **54.2%** → weighted akshara distance **63.8%** → + Kneser-Ney **66.1%** (Good-Turing 66.7%)
- End-to-end word accuracy **81.3% → 89.3%** (401 errors fixed, 68 correct words changed)

**Demo moment:** type ಬಾಷೆಯ, ಭಾರತದಲಿ, ಪ್ರಶಸ್ತೀಯನ್ನು, then click a word to show ranked suggestions and the analysis.

**Talk outline:** why Levenshtein is wrong for Kannada (ಮನೆಯಲಿ→ಮನೆಯಲ್ಲಿ = 2 code points, 1 akshara) → error model → retrieval engines → noisy channel → results by error type.

**Likely questions**
- *Is synthetic error data valid?* The generator follows documented Kannada confusions; real error logs would be better, and the evaluation code accepts any (typo, gold) set. The judges' hidden set is the real test.
- *Why do akshara deletions score lowest?* Deleting a whole akshara changes word length and meaning the most; context (the LM) roughly doubles accuracy there (19% → 34%).
- *How are β and λ chosen?* Grid search on the dev split only; test is never used for tuning.

---

## M4: Language models (Workstream 4)

**Built:** `knlp/ngram.py`, `knlp/transformer_lm.py`, `scripts/train_mini_bert.py`
- From-scratch n-gram LMs: Laplace, add-k, **Simple Good-Turing (Gale & Sampson) + Katz backoff**, interpolated Kneser-Ney; perplexity; sentence sampling; next-word prediction
- Masked-LM scorer for MuRIL / IndicBERT / any BERT: pseudo-log-likelihood with within-word left-to-right masking, next-word via [MASK], pseudo-perplexity
- **KanBERT-mini**: WordPiece tokenizer + 4-layer BERT (3M parameters) trained from scratch on our corpus (attention, positional embeddings, 80/10/10 masking)

**Numbers to present**
- Trigram perplexity: Laplace **1098** → add-k 535 → Good-Turing/Katz **75.3** → Kneser-Ney **64.0** (Laplace bigram 452 is worse than unigram 158, because add-one steals too much mass)
- SGT diagnostics: trigram N1 = 26,316, P(unseen) = 0.60, r*(1) = 0.19
- Next word, top-1 / top-5: KN trigram **12.3% / 18.3%** vs KanBERT-mini rerank 6.5% / 12.5%
- Correction ranking on the same 400 items: KN **60.8%** vs KanBERT-mini 56.2% vs hybrid 60.5%. The tuned hybrid weight drops to 0.05, so the small transformer adds almost nothing.

**The honest message:** a transformer trained on 37k tokens loses to Kneser-Ney. Pretraining scale is what makes transformers win; MuRIL is the real comparison (`--mlm google/muril-base-cased`).

**Talk outline:** n-gram + smoothing derivations (Laplace vs GT vs KN, one slide each) → perplexity table → BERT architecture of KanBERT-mini → classical vs transformer table → what would change with MuRIL.

**Likely questions**
- *Why is MLM pseudo-perplexity not comparable?* It conditions on both sides, while n-gram perplexity uses left context only.
- *How do you predict the next word with a masked LM?* Put [MASK] after the context and either take whole-word tokens or rerank n-gram candidates by pseudo-log-likelihood.
- *What is the Katz discount?* d_r = (r*/r − (k+1)N_{k+1}/N_1)/(1 − (k+1)N_{k+1}/N_1) for r ≤ 5. The saved mass α(h) goes to the lower order.

---

## M5: Keyboard demo, integration & evaluation (Workstream 5)

**Built:** `app/server.py`, `app/templates/index.html`, `knlp/translit.py`, `scripts/predict.py`, `scripts/score.py`, `scripts/evaluate.py` (with the team)
- Web keyboard: on-screen Kannada keys, live underlines (non-word / possible / real-word / unknown), click-to-fix popover with morphology, 3-slot suggestion bar (next word + completion), auto-correct on space, engine switch (classical / transformer / hybrid), **Romanised input** (namaskaara → ನಮಸ್ಕಾರ, an FST), personal dictionary
- Hidden-test-set runner for 6 tasks and 4 file formats; scorer; mock hidden set

**Numbers to present**
- **Keystroke Savings Rate**: frequency-only 32.7% → Laplace trigram **37.6%** / KN 37.0%. About a third of keystrokes saved.
- Latency: check ≈ 30-50 ms per sentence, suggestions ≈ 1-2 ms (classical); transformer rerank ≈ 14 ms per prediction (KanBERT-mini, CPU)
- Mock hidden set: word accuracy 72.7% → **83.8%** after correction

**Demo script (2 min):** (1) type a sentence with three typos → underlines and fixes; (2) switch Classical → Hybrid; (3) Romanised mode: type *bengaLUru*; (4) type a rare name → "Add to dictionary"; (5) show suggestion chips completing ಚಲನ → ಚಲನಚಿತ್ರ.

**Likely questions**
- *Why a web keyboard and not Android?* The same Flask API can back an Android InputMethodService; the web version demos all features without an install.
- *What is KSR?* 1 − keystrokes typed / characters in the text, with a simulated user who taps a suggestion as soon as the intended word appears.
- *What if the hidden test format differs?* `predict.py` auto-detects txt/tsv/csv/jsonl and keeps ids; any other format is a 5-line adapter in `read_items`.

---

## 24-hour schedule (hackathon day)

| Hours | M1 | M2 | M3 | M4 | M5 |
|---|---|---|---|---|---|
| 0-2 | download knwiki dump + IndicCorp sample, `build_corpus.py` | extend paradigms / seed roots | review error confusions with native speakers | download MuRIL, test `--mlm` | set up env on demo laptop |
| 2-6 | corpus stats, tokenizer comparison | gold set → 150 words | `train.py`, inspect failures | `train_mini_bert.py` on full data (GPU if any) | UI polish, Android-style layout |
| 6-12 | help M3: real typo examples | morph LM experiments | tune, error analysis by type | `evaluate.py --mlm google/muril-base-cased` | integrate engines, latency |
| 12-18 | slides: corpus | slides: morphology | slides: correction | slides: LMs + comparison table | slides: demo + architecture |
| 18-22 | **hidden test set**: run `predict.py`, check format, submit | | | | |
| 22-24 | rehearsal ×2 and Q&A drill | | | | |

## Presentation order (≈12 min + Q&A)

1. Problem & pitch, architecture diagram (M5, 1 min)
2. Corpus & aksharas (M1, 2 min)
3. Morphology FST (M2, 2 min)
4. Error model & correction (M3, 2 min)
5. Language models: classical vs transformer (M4, 2 min)
6. Live demo + KSR + hidden-set result (M5, 2 min)
7. Summary table "classical vs transformer per task" + limitations (M4, 1 min)

## Hidden test runbook

```bash
python scripts/predict.py --task <task> --input <judges file> --output <name>.<same ext>   # classical
python scripts/predict.py --task <task> --input <file> --output <name>_hybrid.<ext> --engine hybrid --mlm google/muril-base-cased
head <output>     # check ids, order and format before submitting
```
Submit the engine that scored best on our own dev evaluation. If the judges score both, submit both.
