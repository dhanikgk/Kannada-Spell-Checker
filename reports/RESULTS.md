# Evaluation report - Akshara: morphology-aware Kannada spell-checker & smart keyboard

Generated 2026-11-29 23:13.  Transformer models: kanbert-mini.

## 1. Corpus (Workstream 1)
| split | sentences | tokens | types | type_token_ratio | hapax_ratio_of_types | avg_aksharas_per_word | avg_codepoints_per_word |
|---|---|---|---|---|---|---|---|
| train | 6172 | 37652 | 12858 | 0.3415 | 0.6572 | 3.21 | 5.95 |
| dev | 363 | 2145 | 1554 | 0.7245 | 0.8443 | 3.16 | 5.89 |
| test | 726 | 4533 | 2752 | 0.6071 | 0.7929 | 3.2 | 5.91 |

Test-set OOV rate w.r.t. the training lexicon: **25.4%** of tokens. These are *correct* words, so a dictionary-only checker would flag every one of them.

### 1.1 Tokenisation: rule-based (regex + akshara FSA) vs transformer subwords
| Tokenizer | Units per word | Words kept whole % | Words with [UNK] % |
|---|---|---|---|
| Regex word tokenizer (Module 1) | 1.00 | 100.0 | 0.0 |
| Akshara FSA units | 3.03 | - | 0.0 |
| kanbert-mini WordPiece/SentencePiece (Module 5) | 1.68 | 59.4 | 0.0 |

## 2. Morphological analyser (Workstream 2)
| Root lexicon | Root acc. (gold) | Root+suffix acc. (gold) | Test OOV words accepted |
|---|---|---|---|
| seed dictionary + corpus-induced | 100.0 | 100.0 | 13.9 |
| corpus-induced only (no seed list) | 88.9 | 88.9 | 13.9 |

Gold set: 72 hand-segmented words (`data/gold/morph_gold.tsv`). Root lexicon size: 3973.

Root|suffix boundary detection on the gold words (does the segmentation find the morpheme boundary?):

| Segmenter | Boundary precision | Boundary recall | F1 |
|---|---|---|---|
| FST analyser (Module 1) | 100.0 | 100.0 | 100.0 |
| kanbert-mini subword boundaries (Module 5) | 40.7 | 47.1 | 43.7 |

Example analyses of test words never seen in training:

- `ಪ್ರೀತಿಯೇ` -> ಪ್ರೀತಿ+ಯೇ [NOUN:NOM.EMPH]
- `ಕಾರ್ಮಿಕರ` -> ಕಾರ್ಮಿಕ+ರ [NOUN:PL.GEN]
- `ಪರಿಸರದ` -> ಪರಿಸರ+ದ [NOUN:GEN]
- `ಮಂಡಲದ` -> ಮಂಡಲ+ದ [NOUN:GEN]
- `ಮುಳ್ಳು` -> ಮುಳ್ಳು [ROOT]
- `ಅರಣ್ಯದಲ್ಲಿ` -> ಅರಣ್ಯ+ದಲ್ಲಿ [NOUN:LOC]
- `ಅರಮನೆಗಳು` -> ಅರಮನೆ+ಗಳು [NOUN:PL]
- `ಏರಿಕೆಯ` -> ಏರಿಕೆ+ಯ [NOUN:GEN]

## 3. Language models (Workstream 4)
### 3.1 Perplexity on the test split (lower is better)
| Smoothing | Unigram | Bigram | Trigram |
|---|---|---|---|
| Laplace (add-1) | 157.7 | 452.4 | 1098.4 |
| Add-k (k=0.05) | 153.0 | 188.4 | 535.3 |
| Good-Turing (SGT) + Katz backoff | 155.1 | 76.1 | 75.3 |
| Interpolated Kneser-Ney | 152.8 | 71.2 | 64.0 |

Simple Good-Turing diagnostics (count-of-counts and smoothed counts r*):

| n-gram order | N1 | N2 | N3 | P(unseen) | r* for r=1..5 |
|---|---|---|---|---|---|
| 1 | 0 | 1797 | 798 | 0.0 | 1.39, 2.378, 3.407, 4.457, 5.519 |
| 2 | 14802 | 3278 | 1027 | 0.3378 | 0.413, 1.167, 2.017, 2.906, 3.815 |
| 3 | 26316 | 2549 | 649 | 0.6005 | 0.192, 0.756, 1.623, 2.947, 3.889 |

Unigram N1 = 0 because words seen once are folded into <unk> (open-vocabulary training); for bigrams and trigrams, most of the probability mass Good-Turing reserves for unseen events is visible in P(unseen).

### 3.2 Word-level vs morpheme-level LM (innovation)
| Model (KN trigram) | Tokens are | OOV (<unk>) rate | Perplexity per word |
|---|---|---|---|
| word LM | words | 32.7 | 64.0 |
| morph LM | root + suffix tags | 23.7 | 116.0 |

Note: <unk> absorbs probability mass, so lower OOV makes the morph LM's task *harder*; the comparison that matters for the keyboard is how many words become predictable.

### 3.3 Transformer pseudo-perplexity (Module 5)
| Model | Pseudo-perplexity per word | #sentences | time |
|---|---|---|---|
| kanbert-mini | 161035.9 | 66 | 2.4s |
| KN trigram (true perplexity, same sentences) | 50.6 | 66 | - |

Pseudo-perplexity uses both left and right context, so it is not directly comparable with n-gram perplexity; it is reported for completeness.

### 3.4 Sentences sampled from the KN trigram model
- ಐಪಿಎಲ್ ಇತಿಹಾಸದಲ್ಲಿ ನಾಯಕನಾಗಿ ಮೆರೆದ ಆಟಗಾರರಿವರು ಧೋನಿ ಕ್ಯಾಪ್ಟನ್ ಕೊಹ್ಲಿ ಧೋನಿ ಕೈ ಹಿಡಿಯುತ್ತಾನಾ ಪ್ರೇಕ್ಷಕ ಅಭಿಮಾನಿಗಳಿಗೆ ಸಿಹಿ ಸುದ್ದಿ ಮೊಬೈಲ್ ಸಂದೇಶ ವಿಡಿಯೋಗಳನ್ನು ಸೇವ್ ಮಾಡಿಕೊಳ್ಳಿ
- ಶ್ರೀ ರಾಮಾಯಣ ಧೋನಿ ಕಾರಣ ಎಂದು ತಿಳಿಸಲು ತೆರೆ ಕಾಣಲಿದೆ ಮೈ ಸ್ಪಿನ್ ಈ ಚಿತ್ರದ ಸೆಟ್ ಸಂಸ್ಥೆ ಮುಂಬೈ ನ ರೋಚಕ ಕ್ಷಣಗಳು ಮತ್ತು ಒಂದು
- ಫೇಸ್ ನ ಈ ಹೊಸ ಫೋಟೋಶೂಟ್ ದಿನ ಸಂಜೆ ಕಾಲೇಜ್ ಮೈಸೂರು ವಿಶ್ವವಿದ್ಯಾನಿಲಯ ಸಂಜೆ ಕಾಲೇಜ್ ಮೈಸೂರು ಟೀಂ ಇಂಡಿಯಾಗೆ ಕಬ್ಬಿಣದ ಮೊಬೈಲ್ ಬಿಡುಗಡೆ ಬೆಲೆ

## 4. Error detection (Workstream 3)
Synthetic test set: 726 test sentences, 777 injected errors (39 happen to be real words). Error types: vowel_length 215, aspiration_or_place 162, random_consonant 86, akshara_delete 67, gemination 65, anusvara 53, transpose 45, vowel_drop 43, akshara_duplicate 41.

| Detector | Precision | Recall | F1 | False alarms on correct words |
|---|---|---|---|---|
| Dictionary lookup only (baseline) | 48.1 | 97.6 | 64.4 | 24.2 |
| Dictionary + FST morphology | 51.2 | 95.0 | 66.5 | 20.8 |
| + 'unknown word' filter (no candidate within distance 1.0) | 57.5 | 80.3 | 67.0 | 13.7 |
| + real-word detection with KN trigram context | 57.5 | 80.6 | 67.1 | 13.7 |
| Auto-correct subset (correction beats 'keep as typed') | 86.3 | 55.0 | 67.1 | 2.0 |

The first four rows decide what gets *underlined*; the last row is what the keyboard replaces automatically - high precision by design, because breaking a correct word costs the user more than missing a typo.

## 5. Candidate retrieval (Modules 1, 3, 4)
| Retriever | Gold in candidates (%) | Avg #candidates | ms / query | index size |
|---|---|---|---|---|
| SymSpell, code-point deletes (d<=2) | 66.8 | 21.0 | 0.2 | 314239 |
| SymSpell, code-point deletes (d<=2) + morph-factored | 69.5 | 23.1 | 0.3 | 314239 |
| SymSpell, AKSHARA deletes (d<=2) | 69.1 | 85.4 | 0.5 | 82905 |
| SymSpell, AKSHARA deletes (d<=2) + morph-factored | 71.7 | 87.4 | 0.6 | 82905 |
| TF-IDF char n-grams + cosine (top 40) | 68.2 | 40.0 | 2.3 | 282121 |
| TF-IDF char n-grams + cosine (top 40) + morph-factored | 70.7 | 42.1 | 2.5 | 282121 |

69.4% of the correct words exist in the training lexicon, so this is the ceiling for any retriever that only looks up whole words. Morphology-factored candidates can go past it because they generate inflected forms the corpus never contained.

## 6. Correction ranking - classical vs transformer (Workstream 3 + 4)
Oracle detection, 738 non-word errors. Channel weight beta=4.0, LM weight lambda=0.3 (grid-searched on dev).

| Ranker | Syllabus | Top-1 % | Top-5 % | MRR |
|---|---|---|---|---|
| Levenshtein (code points) + word frequency  [baseline] | Module 1 | 54.2 | 63.8 | 0.586 |
| Weighted akshara distance only | Module 1 | 63.8 | 70.1 | 0.664 |
| + unigram LM (noisy channel) | Module 2 | 64.5 | 69.2 | 0.666 |
| + Laplace trigram | Module 2 | 63.4 | 68.8 | 0.659 |
| + Good-Turing/Katz trigram | Module 2 | 66.7 | 70.5 | 0.682 |
| + Kneser-Ney trigram | Module 2 | 66.1 | 70.3 | 0.680 |
| + Kneser-Ney trigram, same subset (first 400) | Module 2 | 60.5 | 62.5 | 0.617 |
| + kanbert-mini masked LM (first 400) | Module 5 | 56.2 | 62.0 | 0.590 |
| + hybrid KN + 0.05 x kanbert-mini (first 400) | Modules 2+5 | 60.5 | 62.7 | 0.616 |

Top-1 accuracy by error type:

| Error type | Weighted akshara distance only | + Kneser-Ney trigram | + kanbert-mini masked LM |
|---|---|---|---|
| vowel_length | 70.2 | 70.2 | 56.6 |
| aspiration_or_place | 76.7 | 75.5 | 66.3 |
| random_consonant | 55.3 | 62.4 | 58.3 |
| akshara_delete | 15.8 | 35.1 | 21.9 |
| gemination | 65.6 | 65.6 | 60.0 |
| anusvara | 69.8 | 69.8 | 58.3 |
| transpose | 56.8 | 59.1 | 48.1 |
| vowel_drop | 71.1 | 71.1 | 68.4 |
| akshara_duplicate | 57.5 | 60.0 | 50.0 |

Ablation: KN ranker **without** morphology-factored candidates -> Top-1 64.2% (vs 66.1% with them).

### 6.1 End-to-end sentence correction (detection + correction)
| System | #sentences | Word acc. before | Word acc. after | Errors fixed | Correct words broken |
|---|---|---|---|---|---|
| KN trigram (non-word only) | 726 | 81.3 | 89.3 | 399 | 68 |
| KN trigram + real-word | 726 | 81.3 | 89.3 | 401 | 68 |
| KN trigram + real-word | 400 | 74.3 | 84.5 | 177 | 31 |
| hybrid KN + 0.05 x kanbert-mini | 400 | 74.3 | 84.3 | 181 | 38 |

## 7. Next-word prediction & keystroke savings (Workstream 4 + 5)
1452 (context -> next word) pairs from test sentences; 71.7% of the gold next words occur in the training lexicon.

| Predictor | Syllabus | Top-1 % | Top-5 % | MRR | ms / prediction |
|---|---|---|---|---|---|
| Laplace trigram | Module 2 | 12.4 | 17.5 | 0.148 | 0.2 |
| Good-Turing/Katz trigram | Module 2 | 11.7 | 17.1 | 0.142 | 0.3 |
| Kneser-Ney bigram | Module 2 | 9.8 | 16.6 | 0.128 | 0.3 |
| Kneser-Ney trigram | Module 2 | 12.3 | 18.3 | 0.149 | 0.4 |
| Kneser-Ney trigram (same first 400) | Module 2 | 11.8 | 17.5 | 0.145 | - |
| kanbert-mini: rerank KN top-30 (first 400) | Module 5 | 6.5 | 12.5 | 0.094 | 13.9 |
| kanbert-mini: [MASK] fill, whole-word tokens (first 400) | Module 5 | 5.2 | 10.0 | 0.073 | 3.7 |

**Keystroke Savings Rate (KSR)** - simulated typist: types the word code point by code point and taps a suggestion as soon as the word appears in the 3-slot suggestion bar (next-word + completion).

| Suggestion engine | #sentences | KSR % |
|---|---|---|
| Frequency-only completion (no LM) | 120 | 32.7 |
| Laplace trigram | 120 | 37.6 |
| Kneser-Ney trigram | 120 | 37.0 |
| Kneser-Ney trigram (same 30) | 30 | 33.7 |
| kanbert-mini rerank | 30 | 33.0 |
