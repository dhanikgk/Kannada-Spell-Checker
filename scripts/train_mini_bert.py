#!/usr/bin/env python3
"""Module 5 - train a small BERT masked LM from scratch ("KanBERT-mini").

Why: the official comparison model is MuRIL / IndicBERT (downloaded from the
Hugging Face hub). This script additionally shows the team can *build* a
transformer: WordPiece tokenizer + BERT encoder (self-attention, learned
positional embeddings) + masked-LM objective, trained on our own corpus.

    python scripts/train_mini_bert.py --epochs 40          # CPU: a few minutes
    -> models/kanbert-mini/   (load with --mlm models/kanbert-mini)
"""
import argparse
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from knlp.pipeline import MODELS, load_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--vocab", type=int, default=6000)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--maxlen", type=int, default=64)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--out", default=str(MODELS / "kanbert-mini"))
    args = ap.parse_args()

    import torch
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
    from transformers import BertConfig, BertForMaskedLM, PreTrainedTokenizerFast

    torch.manual_seed(0)
    random.seed(0)
    train = [" ".join(s) for s in load_split("train") if s]
    dev = [" ".join(s) for s in load_split("dev") if s]

    # 1) WordPiece tokenizer trained on our corpus ---------------------------
    tk = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tk.normalizer = normalizers.NFC()
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.train_from_iterator(train, trainers.WordPieceTrainer(
        vocab_size=args.vocab, min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
    from tokenizers.processors import TemplateProcessing
    tk.post_processor = TemplateProcessing(single="[CLS] $A [SEP]",
                                           special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]",
                                  cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")

    # 2) model ---------------------------------------------------------------
    cfg = BertConfig(vocab_size=tok.vocab_size, hidden_size=args.hidden,
                     num_hidden_layers=args.layers, num_attention_heads=args.heads,
                     intermediate_size=4 * args.hidden, max_position_embeddings=args.maxlen + 2,
                     hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1)
    model = BertForMaskedLM(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"vocab {tok.vocab_size}  params {n_params/1e6:.2f}M")

    def encode(texts):
        return [tok(t, truncation=True, max_length=args.maxlen)["input_ids"] for t in texts]

    tr_ids, dv_ids = encode(train), encode(dev)
    special = {tok.pad_token_id, tok.cls_token_id, tok.sep_token_id}

    def batchify(seqs, mask_all=False):
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), tok.pad_token_id)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            att[i, :len(s)] = 1
        labels = ids.clone()
        prob = torch.full(ids.shape, 0.15)
        for sp in special:
            prob[ids == sp] = 0
        m = torch.bernoulli(prob).bool()
        labels[~m] = -100
        inp = ids.clone()
        r = torch.rand(ids.shape)
        inp[m & (r < 0.8)] = tok.mask_token_id                      # 80% [MASK]
        rnd_ids = torch.randint(5, tok.vocab_size, ids.shape)
        sel = m & (r >= 0.8) & (r < 0.9)                             # 10% random
        inp[sel] = rnd_ids[sel]                                      # 10% unchanged
        return inp, att, labels

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(tr_ids) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        random.shuffle(tr_ids)
        tot = 0.0
        for b in range(0, len(tr_ids), args.bs):
            inp, att, lab = batchify(tr_ids[b:b + args.bs])
            loss = model(input_ids=inp, attention_mask=att, labels=lab).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        if ep % 5 == 4 or ep == args.epochs - 1:
            model.eval()
            torch.manual_seed(1)
            with torch.no_grad():
                dl = [model(input_ids=i, attention_mask=a, labels=l).loss.item()
                      for i, a, l in (batchify(dv_ids[b:b + 64]) for b in range(0, len(dv_ids), 64))]
            print(f"epoch {ep+1:3d}  train loss {tot / math.ceil(len(tr_ids)/args.bs):.3f}  "
                  f"dev MLM loss {sum(dl)/len(dl):.3f}  ({time.time()-t0:.0f}s)")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
