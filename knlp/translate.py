"""
English <-> Kannada sentence translation (Module 5: transformer seq2seq).

Default model: facebook/nllb-200-distilled-600M (open, 200 languages, ~2.5 GB download,
runs on CPU at ~1-3 s per sentence). Kannada code: kan_Knda, English: eng_Latn.
For higher quality on a GPU you can point --translator at
facebook/nllb-200-distilled-1.3B.

The translated Kannada is passed through the spell checker's normaliser, and each
output word is marked if our lexicon/morphology doesn't know it - so the UI can show
where the MT output may be unusual.
"""
from __future__ import annotations

from typing import List

DEFAULT_TRANSLATOR = "facebook/nllb-200-distilled-600M"
LANG = {"en": "eng_Latn", "kn": "kan_Knda"}


class Translator:
    def __init__(self, model_name: str = DEFAULT_TRANSLATOR, device: str | None = None):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch = torch
        self.name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device).eval()

    def translate(self, texts: List[str], src: str = "en", tgt: str = "kn",
                  max_new_tokens: int = 256, num_beams: int = 4) -> List[str]:
        if not texts:
            return []
        self.tok.src_lang = LANG[src]
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=400).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, forced_bos_token_id=self.tok.convert_tokens_to_ids(LANG[tgt]),
                                      max_new_tokens=max_new_tokens, num_beams=num_beams)
        return self.tok.batch_decode(out, skip_special_tokens=True)
