"""
Workstream 4 (Language model) - transformer comparison.

Syllabus: Module 5 - Transformer-based language models (BERT family), attention,
positional encoding, analysis of generated text.

A masked language model (MuRIL or IndicBERT) is used in three ways:
  1. score_slot()   : rank spelling candidates in context.
                      Pseudo-log-likelihood (Salazar et al., 2020) with the
                      "within-word left-to-right" masking fix (Kauf & Ivanova, 2023):
                      to score subword j of a candidate, mask j and every later
                      subword of the same word, so multi-piece words aren't overrated.
  2. next_words()   : next-word prediction. A *masked* LM is not a left-to-right model,
                      so we put a [MASK] after the context and read whole-word tokens
                      ("generate" mode) or rerank n-gram/lexicon candidates ("rerank").
  3. pseudo_perplexity(): an intrinsic score comparable in spirit to n-gram perplexity.

Models (Hugging Face hub, open source):
    google/muril-base-cased                (default, WordPiece, 17 Indian languages)
    ai4bharat/indic-bert                   (ALBERT, SentencePiece)
    ai4bharat/IndicBERTv2-MLM-only         (BERT, larger Indic corpus)
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from .akshara import KANNADA_RANGE

DEFAULT_MODEL = "google/muril-base-cased"


class MaskedLMScorer:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: Optional[str] = None,
                 max_context_tokens: int = 48, batch_size: int = 32, model=None, tokenizer=None):
        import torch
        self.torch = torch
        if model is None or tokenizer is None:
            from transformers import AutoModelForMaskedLM, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForMaskedLM.from_pretrained(model_name)
        self.tok, self.model = tokenizer, model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.max_ctx, self.bs = max_context_tokens, batch_size
        self.name = model_name
        vocab = self.tok.get_vocab()
        self.wordpiece = any(t.startswith("##") for t in list(vocab)[:5000])
        self.id2tok = {i: t for t, i in vocab.items()}
        # ids of tokens that start a Kannada word (used by generate-mode prediction)
        self.word_start_ids = [i for t, i in vocab.items() if self._is_word_start(t)]

    # ------------------------------------------------------------ helpers
    def _is_word_start(self, t: str) -> bool:
        if self.wordpiece:
            return not t.startswith("##") and bool(KANNADA_RANGE.search(t))
        return t.startswith("▁") and bool(KANNADA_RANGE.search(t))

    def _clean(self, t: str) -> str:
        return t.replace("▁", "").replace("##", "")

    def _ids(self, words: Sequence[str]) -> List[int]:
        if not words:
            return []
        return self.tok(" ".join(words), add_special_tokens=False)["input_ids"]

    def _word_ids(self, word: str) -> List[int]:
        return self.tok(word, add_special_tokens=False)["input_ids"]

    def _run(self, rows: List[List[int]]):
        """Run the MLM on a list of id sequences (already with special tokens)."""
        torch = self.torch
        outs = []
        for b in range(0, len(rows), self.bs):
            chunk = rows[b:b + self.bs]
            L = max(len(r) for r in chunk)
            pad = self.tok.pad_token_id or 0
            ids = torch.tensor([r + [pad] * (L - len(r)) for r in chunk], device=self.device)
            att = torch.tensor([[1] * len(r) + [0] * (L - len(r)) for r in chunk], device=self.device)
            with torch.no_grad():
                logits = self.model(input_ids=ids, attention_mask=att).logits
            outs.append(torch.log_softmax(logits.float(), dim=-1).cpu())
        return outs

    # ------------------------------------------------------- 1. slot scoring
    def score_slot(self, left: Sequence[str], candidates: Sequence[str],
                   right: Sequence[str]) -> List[float]:
        """log P_MLM(candidate | left, right) for every candidate (higher = better)."""
        cls, sep, mask = self.tok.cls_token_id, self.tok.sep_token_id, self.tok.mask_token_id
        L = self._ids(left)[-self.max_ctx:]
        R = self._ids(right)[: self.max_ctx]
        rows, meta = [], []
        for ci, c in enumerate(candidates):
            cid = self._word_ids(c) or [self.tok.unk_token_id]
            base = [cls] + L + cid + R + [sep]
            start = 1 + len(L)
            for j in range(len(cid)):
                row = list(base)
                for jj in range(j, len(cid)):       # within-word l2r masking
                    row[start + jj] = mask
                rows.append(row)
                meta.append((ci, start + j, cid[j]))
        scores = [0.0] * len(candidates)
        if not rows:
            return scores
        k = 0
        for lp in self._run(rows):
            for r in range(lp.shape[0]):
                ci, pos, tid = meta[k]
                scores[ci] += float(lp[r, pos, tid])
                k += 1
        return scores

    # --------------------------------------------------- 2. next word
    def next_words(self, context: Sequence[str], k: int = 5, prefix: str = "",
                   candidates: Optional[Sequence[str]] = None) -> List[Tuple[str, float]]:
        if candidates:   # rerank mode: same candidate set as the n-gram model
            cands = [c for c in dict.fromkeys(candidates) if c.startswith(prefix)]
            sc = self.score_slot(context, cands, ["."])
            return sorted(zip(cands, sc), key=lambda x: -x[1])[:k]
        cls, sep, mask = self.tok.cls_token_id, self.tok.sep_token_id, self.tok.mask_token_id
        row = [cls] + self._ids(context)[-self.max_ctx:] + [mask, sep]
        lp = self._run([row])[0][0, len(row) - 2]
        ids = self.torch.tensor(self.word_start_ids)
        vals, order = lp[ids].sort(descending=True)
        out = []
        for v, o in zip(vals.tolist(), order.tolist()):
            w = self._clean(self.id2tok[self.word_start_ids[o]])
            if w.startswith(prefix):
                out.append((w, v))
            if len(out) >= k:
                break
        return out

    # ------------------------------------------- 3. pseudo-perplexity
    def pseudo_perplexity(self, sents: Sequence[Sequence[str]]) -> float:
        tot, n_words = 0.0, 0
        for s in sents:
            s = list(s)
            if not s:
                continue
            # score each word in its full context; sum over the sentence
            for i, w in enumerate(s):
                tot += self.score_slot(s[:i], [w], s[i + 1:])[0]
            n_words += len(s)
        return math.exp(-tot / max(1, n_words))


def tiny_random_mlm(vocab_words: Sequence[str]):
    """A small randomly-initialised BERT + WordPiece tokenizer built locally.
    Only for offline smoke tests (no internet / no downloads) - the numbers it
    produces are meaningless, but every code path above is exercised."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import BertConfig, BertForMaskedLM, PreTrainedTokenizerFast
    tk = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.train_from_iterator(list(vocab_words), trainers.WordPieceTrainer(
        vocab_size=2000, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
    hf = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]",
                                 cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    cfg = BertConfig(vocab_size=hf.vocab_size, hidden_size=64, num_hidden_layers=2,
                     num_attention_heads=2, intermediate_size=128, max_position_embeddings=256)
    return BertForMaskedLM(cfg), hf
