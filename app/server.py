#!/usr/bin/env python3
"""Workstream 5 - Akshara keyboard web app (Flask).

    python app/server.py                                   # classical engine
    python app/server.py --mlm models/kanbert-mini         # + transformer / hybrid ranking
    python app/server.py --mlm google/muril-base-cased --translate
    python app/server.py --host 0.0.0.0                    # open from a phone on the same Wi-Fi

Then open http://127.0.0.1:5000  (keep this window open while you use it)
"""
import argparse
import sys
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from knlp.akshara import aksharas, is_kannada_word, normalize, tokenize  # noqa: E402
from knlp.pipeline import MODELS, Engine  # noqa: E402
from knlp.translit import to_kannada  # noqa: E402

app = Flask(__name__, template_folder="templates", static_folder="static")
ENGINE: Engine = None  # type: ignore
RANKER = {"classical": "ngram", "transformer": "mlm", "hybrid": "hybrid"}
TRANSLATOR = {"obj": None, "status": "off", "name": None, "error": None}


def _engine_name(data) -> str:
    e = data.get("engine", "classical")
    return e if (e == "classical" or ENGINE.mlm is not None) else "classical"


def _context(text: str):
    return [t for t in tokenize(normalize(text)) if is_kannada_word(t)][-10:] if text.strip() else []


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/manifest.webmanifest")
def manifest():
    return send_from_directory(app.static_folder, "manifest.webmanifest", mimetype="application/manifest+json")


@app.get("/api/info")
def info():
    return jsonify({
        "engines": ["classical"] + (["transformer", "hybrid"] if ENGINE.mlm else []),
        "transformer": ENGINE.mlm.name if ENGINE.mlm else None,
        "lexicon": len(ENGINE.lexicon.words()), "roots": len(ENGINE.morph.roots),
        "lm": f"{ENGINE.lm.smoothing.upper()} {ENGINE.lm.order}-gram", "load_seconds": ENGINE.load_seconds,
        "translator": TRANSLATOR["status"], "translator_name": TRANSLATOR["name"],
        "user_words": len(ENGINE.checker.user_words),
    })


@app.post("/api/check")
def check():
    data = request.get_json(force=True)
    text = normalize(data.get("text", ""))
    eng = _engine_name(data)
    ENGINE.checker.cfg.ranker = RANKER[eng]
    t = time.time()
    res = ENGINE.checker.check_tokens(tokenize(text), k=5)
    out = []
    for r in res:
        a = ENGINE.morph.analyse(r.token) if r.is_word else None
        out.append({"token": r.token, "flag": r.reason if (r.flagged or r.reason) else "",
                    "auto": r.autocorrect, "suggestions": [s for s, _ in r.suggestions],
                    "analysis": str(a) if a else "", "aksharas": len(aksharas(r.token)) if r.is_word else 0})
    return jsonify({"tokens": out, "engine": eng, "ms": round(1000 * (time.time() - t), 1)})


@app.post("/api/fix")
def fix():
    """Correct a whole sentence/paragraph: apply every confident correction."""
    data = request.get_json(force=True)
    ENGINE.checker.cfg.ranker = RANKER[_engine_name(data)]
    fixed, res = ENGINE.checker.correct(normalize(data.get("text", "")))
    return jsonify({"text": fixed, "changes": [{"from": r.token, "to": r.best} for r in res if r.autocorrect]})


@app.post("/api/suggest")
def suggest():
    data = request.get_json(force=True)
    raw = data.get("text", "")
    eng = _engine_name(data)
    toks = [t for t in tokenize(normalize(raw)) if is_kannada_word(t) or t[0].isdigit()] if raw.strip() else []
    partial = toks.pop() if (raw and not raw[-1].isspace() and toks) else ""
    t = time.time()
    sugg = ENGINE.suggest(toks[-10:], partial, k=3, engine="mlm" if eng != "classical" else "ngram")
    words = [w for w, _ in sugg]
    # if the word being typed is misspelled, offer the correction first
    if partial and not ENGINE.checker.is_valid(partial):
        cands = ENGINE.checker.candidates(partial)
        if cands:
            fixw = ENGINE.checker.rank(toks + [partial], len(toks), cands)[0][0]
            words = [fixw] + [w for w in words if w != fixw][:2]
    return jsonify({"suggestions": words, "partial": partial, "engine": eng, "ms": round(1000 * (time.time() - t), 1)})


@app.post("/api/phonetic")
def phonetic():
    """English letters -> ranked Kannada candidates (dictionary + LM in context)."""
    data = request.get_json(force=True)
    t = time.time()
    cands = ENGINE.phonetic.candidates(data.get("roman", ""), _context(data.get("context", "")), ENGINE.lm, k=6)
    return jsonify({"candidates": cands, "ms": round(1000 * (time.time() - t), 1)})


@app.post("/api/translit")
def translit():
    return jsonify({"kannada": to_kannada(request.get_json(force=True).get("roman", ""))})


@app.post("/api/translate")
def translate():
    data = request.get_json(force=True)
    if TRANSLATOR["obj"] is None:
        msg = {"off": "Translation is off. Restart with:  python app/server.py --translate",
               "loading": "Translation model is still loading (first time downloads ~2.5 GB)...",
               "error": f"Translation model failed to load: {TRANSLATOR['error']}"}[TRANSLATOR["status"]]
        return jsonify({"error": msg, "status": TRANSLATOR["status"]}), 503
    src, tgt = ("en", "kn") if data.get("direction", "en-kn") == "en-kn" else ("kn", "en")
    text = data.get("text", "").strip()
    t = time.time()
    lines = [l for l in text.split("\n") if l.strip()]
    out = TRANSLATOR["obj"].translate(lines, src, tgt)
    out_text = "\n".join(out)
    unknown = []
    if tgt == "kn":
        unknown = [w for w in tokenize(normalize(out_text)) if is_kannada_word(w) and not ENGINE.checker.is_valid(w)]
    return jsonify({"text": out_text, "unknown_words": unknown, "ms": round(1000 * (time.time() - t))})


@app.post("/api/learn")
def learn():
    w = normalize(request.get_json(force=True).get("word", ""))
    if is_kannada_word(w):
        ENGINE.learn(w)
    return jsonify({"ok": True, "word": w})


@app.get("/api/analyse")
def analyse():
    w = normalize(request.args.get("word", ""))
    return jsonify({"word": w, "analyses": [str(a) for a in ENGINE.morph.analyses(w)[:5]]})


def _load_translator(name):
    TRANSLATOR.update(status="loading", name=name)
    try:
        from knlp.translate import Translator
        TRANSLATOR["obj"] = Translator(name)
        TRANSLATOR["status"] = "ready"
        print(f"translator ready: {name}")
    except Exception as e:  # noqa: BLE001
        TRANSLATOR.update(status="error", error=str(e))
        print("translator failed:", e)


def main():
    global ENGINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlm", default=None, help="models/kanbert-mini, google/muril-base-cased, ...")
    ap.add_argument("--translate", nargs="?", const="facebook/nllb-200-distilled-600M", default=None,
                    help="enable English<->Kannada translation (default model: NLLB-200 distilled 600M)")
    ap.add_argument("--models", default=str(MODELS))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    ENGINE = Engine(Path(args.models), mlm_name=args.mlm)
    if args.translate:
        threading.Thread(target=_load_translator, args=(args.translate,), daemon=True).start()
    print(f"engine ready in {ENGINE.load_seconds}s  (transformer: {args.mlm or 'off'}, "
          f"translation: {args.translate or 'off'})")
    print(f"open http://{'127.0.0.1' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
