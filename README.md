# ಅಕ್ಷರ Akshara: morphology-aware Kannada spell-checker & smart keyboard

**PS1: Kannada Spell-Checker & Smart Keyboard** · 24CSE154 Natural Language Processing · team of 5

Kannada builds long words by stacking suffixes (ಮರ + ಗಳು + ಅಲ್ಲಿ + ಊ = ಮರಗಳಲ್ಲಿಯೂ, "in the trees too").
A dictionary-based checker therefore flags correct words it has never seen and misses real typos.
Akshara treats Kannada as Kannada: it measures errors in **aksharas** rather than Unicode code points,
checks words as **root + suffix chains** with a finite-state analyser, and ranks corrections and
next words with **n-gram language models**, compared head-to-head with **transformer masked LMs**
(MuRIL / IndicBERT, plus a small BERT trained from scratch).

## What's new here (innovation)

| # | Idea | Where |
|---|---|---|
| 1 | **Akshara-level weighted edit distance**: vowel-length, aspiration, retroflex/dental, sibilant, gemination and anusvara confusions cost 0.3-0.4 instead of 1-2 code-point edits | `knlp/errormodel.py` |
| 2 | **Akshara SymSpell index**: symmetric-delete inverted index over aksharas, so one Kannada typo is one unit (index ~4x smaller than a code-point index, with higher recall) | `knlp/candidates.py` |
| 3 | **Morphology-factored correction**: fix the root and re-inflect it, or fix the suffix and keep the root. This can propose correct forms that never occurred in the corpus | `knlp/corrector.py`, `knlp/morphology.py` |
| 4 | **Unsupervised root induction** from paradigm evidence (ಮರದ, ಮರಕ್ಕೆ, ಮರಗಳು ⇒ root ಮರ), with a guard that rejects inflected forms and fragments | `morphology.induce_roots` |
| 5 | **"Keep what was typed" competes in the noisy channel**, with its prior tuned on dev, so rare names aren't over-corrected | `SpellChecker._keep_score` |
| 6 | **Morpheme-level LM** (root + suffix tokens) vs word LM, and FST morpheme boundaries vs transformer subword boundaries | `scripts/evaluate.py` §2, §3.2 |
| 7 | **Keystroke Savings Rate** simulation: keyboard-level evaluation, not just top-k accuracy | `scripts/evaluate.py` §7 |
| 8 | **Dictionary-ranked phonetic typing**: casual English spellings are mapped to a "loose phonetic key" that ignores vowel length, aspiration, retroflexion and doubling; an inverted index + LM ranks the Kannada words | `knlp/phonetic.py` |
| 9 | Akshara-aware on-screen layout, English↔Kannada translation (NLLB) with dictionary check of the MT output, persistent personal dictionary | `app/`, `knlp/translate.py` |

## Architecture

```mermaid
flowchart LR
  T[typed text] --> N[normalise + tokenise<br/>akshara FSA]
  N --> D{in lexicon or<br/>FST-analysable?}
  D -- yes --> RW[real-word check<br/>LM context]
  D -- no --> C[candidates<br/>akshara SymSpell + TF-IDF<br/>+ morphology-factored]
  C --> R[noisy-channel ranking<br/>akshara edit distance x LM]
  R -->|n-gram: Laplace / GT / KN| O[suggestions / auto-correct]
  R -->|MuRIL / IndicBERT / KanBERT| O
  N --> P[next word + completion<br/>n-gram or masked LM] --> K[keyboard suggestion bar]
```

## Key results (dev corpus; see `reports/RESULTS.md`)

| Task | Classical | Transformer (KanBERT-mini) |
|---|---|---|
| Morpheme boundary F1 (gold) | FST **100%** | WordPiece 43.7% |
| Trigram perplexity | Laplace 1098 → Good-Turing/Katz 75.3 → **Kneser-Ney 64.0** | pseudo-PPL (not comparable) |
| Detection F1 / false alarms | dictionary 64.4 / 24.2% → **ours 67.1 / 13.7%** | n/a |
| Correction top-1 (all 738 errors) | Levenshtein 54.2% → akshara distance 63.8% → **+KN 66.1%** | n/a |
| Correction top-1 (same 400 errors) | **KN 60.8%** | MLM 56.2%, hybrid 60.5% |
| End-to-end word accuracy | 81.3% → **89.3%** | hybrid 74.3% → 84.3% (on 400 sentences; KN on the same 400: 84.5%) |
| Next word top-1 / top-5 | **KN 12.3% / 18.3%** | 6.5% / 12.5% |
| Keystroke savings | **Laplace 37.6%**, KN 37.0% (freq-only 32.7%) | 33.0% (KN 33.7% on the same 30 sentences) |

KanBERT-mini is trained here on only 37k tokens, so the classical models win. That is the expected
result at this scale, and the reason to run MuRIL (`--mlm google/muril-base-cased`), which is pretrained
on far more Indian-language text.

## Quick start (Windows, macOS or Linux)

Run each command on its own line (Windows Command Prompt does not support `#` comments after a command).

```
pip install -r requirements.txt
python app/server.py
```

Open http://127.0.0.1:5000 and keep that terminal open. Optional engines:

```
python app/server.py --mlm models/kanbert-mini
python app/server.py --mlm google/muril-base-cased --translate
python app/server.py --host 0.0.0.0
```

The last one lets a phone on the same Wi-Fi open `http://<your-PC-IP>:5000`.

### What the keyboard does
- **English → ಕನ್ನಡ phonetic typing**: type `naanu kannada maataadutteene` in plain English letters.
  Casual spelling works (`bharatha`, `kanada`, `maadidaru`). Candidates come from the dictionary and are
  ranked by the language model in context. Space picks #1, keys 1-6 pick others, Esc cancels.
- **ಕನ್ನಡ keys**: akshara-aware on-screen layout. After a consonant the vowel keys show ಕಾ ಕಿ ಕೀ … and insert
  the sign; ್ joins consonants. A physical Kannada layout (e.g. Windows Kannada / Nudi) also works.
- **Correction**: live underlines, click a word for suggestions and its morphology, auto-correct on space,
  **Fix all** for the whole text, and **Add to my dictionary** (saved in `models/user_dict.txt`).
- **Prediction**: 3-slot bar with next-word and completion. If the word being typed is misspelled, the
  correction appears first (red chip).
- **Translation**: English ↔ Kannada sentences with NLLB-200 (`--translate`; downloads ~2.5 GB once).
  Output words our dictionary doesn't know are listed.

### Train on full Kannada Wikipedia (recommended: better dictionary, predictions, corrections)

```
python scripts/fetch_data.py --models
python scripts/build_corpus.py --parquet data/raw/wikipedia_kn.parquet --max-sentences 400000 --with-dev-corpus
python scripts/train.py --big
python scripts/evaluate.py --mlm google/muril-base-cased --mlm-max 400
```

`fetch_data.py` downloads `wikimedia/wikipedia` (config `20231101.kn`, 147 MB), MuRIL and NLLB.
`--max-sentences 400000` (~4M tokens) needs about 6 GB of RAM; lower it on smaller machines.

### Offline pipeline on the bundled dev corpus

```
python scripts/build_corpus.py
python scripts/train.py
python scripts/train_mini_bert.py
python scripts/evaluate.py
python -m pytest -q
```

## Hidden test set (final evaluation)

`scripts/predict.py` reads `.txt`, `.tsv`, `.csv` or `.jsonl`, keeps the judges' ids and order, and
writes the same format back.

```bash
python scripts/predict.py --task correct  --input hidden.tsv   --output preds.tsv
python scripts/predict.py --task nextword --input hidden.jsonl --output preds.jsonl --k 5
python scripts/predict.py --task correct  --input hidden.tsv   --output preds.tsv --engine hybrid --mlm google/muril-base-cased
```

Tasks: `correct`, `detect`, `suggest` (word or `left ||| word ||| right`), `nextword`, `complete`
(`context ||| partial`), `morph`. Rehearse with the mock set:

```bash
python scripts/make_sample_testset.py
python scripts/predict.py --task correct --input data/sample_hidden/correct.tsv --output preds/correct.tsv
python scripts/score.py   --task correct --pred preds/correct.tsv --gold data/sample_hidden/correct.gold.tsv
```

## Layout

```
knlp/                     the library (one module per workstream)
  akshara.py              W1  Unicode normalisation, akshara FSA, tokeniser
  corpus.py               W1  Wikipedia/IndicCorp readers, cleaning, lexicon, splits
  morphology.py           W2  two-level FST analyser + generator, root induction
  errormodel.py           W3  akshara weighted edit distance, typo generator
  candidates.py           W3  akshara SymSpell (inverted index), TF-IDF + cosine retriever
  corrector.py            W3  detection, morphology-factored candidates, noisy-channel ranking
  ngram.py                W4  Laplace, add-k, Simple Good-Turing + Katz, Kneser-Ney; perplexity
  transformer_lm.py       W4  MuRIL / IndicBERT / KanBERT masked-LM scorer
  translit.py             W5  strict Romanised -> Kannada transducer
  phonetic.py             W5  casual English -> ranked Kannada candidates
  translate.py            W5  NLLB English <-> Kannada translation
  pipeline.py, evaldata.py    shared loader, evaluation data
scripts/                  fetch_data, build_corpus, train, train_mini_bert, evaluate, predict, score, make_sample_testset
app/                      Flask server + web keyboard
data/                     dev corpus, seed roots, morphology gold set, mock hidden set
models/                   trained artefacts (regenerate with the scripts)
reports/RESULTS.md        all metrics, classical vs transformer
docs/TEAM_PLAN.md         who owns what, syllabus mapping, presentation plan, Q&A prep
```
