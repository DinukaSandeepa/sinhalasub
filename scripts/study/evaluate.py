"""Evaluation harness: translate held-out dialogue chunks under prompt variants, score vs human Sinhala.

Usage: python evalh.py VARIANT [VARIANT...]     (results cached per variant+movie in results/)
"""
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import os  # noqa: E402

os.chdir(Path(__file__).resolve().parents[2])
from dotenv import load_dotenv  # noqa: E402

load_dotenv(".env")
from src import translator as T  # noqa: E402
from src.utils import foreign_script, load_clean_srt  # noqa: E402

HERE = Path(__file__).resolve().parents[2] / "data" / "study"
RES = HERE / "results"
RES.mkdir(exist_ok=True)
EVAL = json.loads((HERE / "eval_set.json").read_text())  # {movie: [[en, si_ref], ...]}
VARIANTS = json.loads((HERE / "variants.json").read_text())  # name -> {style: str, lexicon: bool, genre_rag: bool}
META = json.loads(Path("data/tmdb_meta.json").read_text())


# ---------------- metrics ----------------
def chrf(hyps, refs, n=6, beta=2.0):
    """Corpus chrF (character n-grams, whitespace removed)."""
    tp = [0] * n; hl = [0] * n; rl = [0] * n
    for h, r in zip(hyps, refs):
        h, r = re.sub(r"\s+", "", h), re.sub(r"\s+", "", r)
        for k in range(1, n + 1):
            hc = collections.Counter(h[i:i + k] for i in range(len(h) - k + 1))
            rc = collections.Counter(r[i:i + k] for i in range(len(r) - k + 1))
            tp[k - 1] += sum((hc & rc).values()); hl[k - 1] += sum(hc.values()); rl[k - 1] += sum(rc.values())
    p = sum(tp[i] / hl[i] for i in range(n) if hl[i]) / n
    r = sum(tp[i] / rl[i] for i in range(n) if rl[i]) / n
    return 0 if p + r == 0 else (1 + beta ** 2) * p * r / (beta ** 2 * p + r) * 100


W = lambda *ws: re.compile(r"(?<![඀-෿‍])(" + "|".join(ws) + r")(?![඀-෿‍])")
LIT = W("නැත", "ඇත", "නොවේ", "වේ", "යුතුය", "කරමි", "වෙමි", "වූයේ", "විය", "හැක", "නොහැක", "කුමක්", "ඔහු", "ඇය", "ඔවුන්")
SPK = W("නෑ", "නැහැ", "තියෙනවා", "ඉන්නවා", "කරනවා", "එකක්", "නේ", "ඕනේ", "ඕන", "හරි", "එපා", "බෑ", "මොකද", "මොනවද", "එයා")


def style(hyps):
    t = "\n".join(hyps)
    lines = [l for h in hyps for l in h.split("\n")]
    return {"lit_per_line": len(LIT.findall(t)) / len(hyps), "spk_per_line": len(SPK.findall(t)) / len(hyps),
            "chars_line": sum(map(len, lines)) / len(lines), "foreign": sum(map(foreign_script, hyps)),
            "latin_chars": sum(c.isascii() and c.isalpha() for c in t) / max(1, len(t))}


# ---------------- run ----------------
def run(tr, variant, movie, pairs, lexicon):
    out = RES / f"{variant}__{movie}.json"
    if out.exists():
        return json.loads(out.read_text())
    v = VARIANTS[variant]
    brief_p = HERE / "briefs" / f"{movie}.json"
    brief = json.loads(brief_p.read_text()) if brief_p.exists() else None
    tr.system = T.SYSTEM_PROMPT + (("\n\n" + v["style"]) if v.get("style") else "") + \
        (("\n\n" + T.render_brief(brief)) if brief else "")
    genres = set((META.get(movie) or {}).get("genres", []))
    tid = (META.get(movie) or {}).get("tmdb_id")
    orig_search = tr.retriever.search.__func__ if hasattr(tr.retriever.search, "__func__") else None

    def search(queries, k_per_query=2, max_total=30, min_score=0.25):
        hits = orig_search(tr.retriever, queries, k_per_query=6, max_total=200, min_score=min_score)
        # held out: never show this movie's lines, including other releases of the same film
        hits = [h for h in hits if h["source"] != movie and not (tid and (META.get(h["source"]) or {}).get("tmdb_id") == tid)]
        if v.get("genre_rag") and genres:
            same = [h for h in hits if genres & set((META.get(h["source"]) or {}).get("genres", []))]
            hits = same + [h for h in hits if h not in same]
        return hits[:max_total]

    tr.retriever.search = search
    tr.model = v.get("model") or T.DEFAULT_MODEL
    lines = [(i + 1, en) for i, (en, _) in enumerate(pairs)]
    orig_build = T.Translator._build_prompt

    def build(self, batch, before, after, examples=True):
        p = orig_build(self, batch, before, after, examples)
        if v.get("lexicon"):
            hints = []
            for _, en in batch:
                key = re.sub(r"[^a-z0-9?!' ]+", "", en.lower().replace("’", "'")).strip()
                if key in lexicon:
                    hints.append(f'"{en}" -> usually: ' + " / ".join(lexicon[key][:3]))
            if hints:
                p += "\n\nHow Sri Lankan subtitlers usually render some of these lines (pick what fits the scene):\n" + "\n".join(hints)
        return p

    T.Translator._build_prompt = build
    try:
        res = {}
        for s in range(0, len(lines), 40):
            batch = lines[s:s + 40]
            before = [(en, res[i]) for i, en in lines[max(0, s - 5):s] if i in res]
            res.update(tr._translate_batch(batch, before, [en for _, en in lines[s + 40:s + 43]]))
    finally:
        T.Translator._build_prompt = orig_build
        del tr.retriever.search
    hyps = [res.get(i, "") for i, _ in lines]
    out.write_text(json.dumps(hyps, ensure_ascii=False))
    return hyps


def main():
    variants = sys.argv[1:]
    lexicon = json.loads((HERE / "lexicon.json").read_text()) if (HERE / "lexicon.json").exists() else {}
    tr = T.Translator(dataset_path=Path("data/dataset.jsonl"))
    for variant in variants:
        allh, allr = [], []
        for movie, pairs in EVAL.items():
            hyps = run(tr, variant, movie, pairs, lexicon)
            refs = [si for _, si in pairs]
            print(f"  {variant:10s} {movie[:40]:40s} chrF={chrf(hyps, refs):5.1f}")
            allh += hyps; allr += refs
        st = style(allh)
        print(f"{variant:10s} ALL chrF={chrf(allh, allr):5.1f} " + " ".join(f"{k}={v:.3f}" for k, v in st.items()))
    print(f"{'human':10s} ref style  " + " ".join(f"{k}={v:.3f}" for k, v in style(allr).items()))


if __name__ == "__main__":
    main()
