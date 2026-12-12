"""Translate a long stretch of a film (several batches, so scene context matters) and score it against a human
Sinhala subtitle aligned by timing.

Usage: python scripts/study/segment_eval.py TAG --en EN.srt --si HUMAN_SI.srt --brief BRIEF.json
         [--start 300] [--n 300] [--context 5] [--spoken-examples] [--model gemini-3.5-flash-lite] [--exclude endgame]
Results cached in data/study/segment/TAG.json; prints chrF and style counts next to the human's.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
from scripts.study.metrics import chrf  # noqa: E402
from src import translator as T  # noqa: E402
from src.dataset_builder import align  # noqa: E402
from src.utils import load_clean_srt  # noqa: E402

B = r"(?<![඀-෿‍])({})(?![඀-෿‍])"
FEATS = {"spoken -න්නෙ": r"[඀-෿‍]+න්නෙ", "standard -න්නේ": r"[඀-෿‍]+න්නේ",
         "ඔයා*": "ඔයා|ඔයාට|ඔයාගේ|ඔයාව|ඔයාල|ඔයාලා", "එයා*": "එයා|එයාට|එයාගේ|එයාව", "ඌ/මූ": "ඌ|ඌට|උගේ|ඌව|මූ|මූට|මූගේ",
         "නම්": "නම්", "-පන්": r"[඀-෿‍]+පන්"}


def counts(lines):
    t = "\n".join(lines)
    out = {k: len(re.findall(B.format(p), t)) for k, p in FEATS.items()}
    ls = [x for line in lines for x in line.split("\n") if x.strip()]
    out["chars/line"] = round(sum(map(len, ls)) / max(1, len(ls)), 1)
    return out


def main():
    import logging
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    logging.getLogger("src.translator").setLevel(logging.DEBUG)  # shows each review fix
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--film", help="a film in data/raw_pairs: sets --en/--si/--brief and hides that film "
                                    "(and other releases of it) from the examples")
    ap.add_argument("--en")
    ap.add_argument("--si")
    ap.add_argument("--brief")
    ap.add_argument("--start", type=int, default=300)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--context", type=int, default=5)
    ap.add_argument("--spoken-examples", action="store_true")
    ap.add_argument("--review", action="store_true", help="run the second Gemini pass per batch")
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--exclude", default="endgame", help="hide example lines whose source contains this")
    a = ap.parse_args()
    tmdb_id, meta = None, {}
    if a.film:
        a.en, a.si = str(ROOT / f"data/raw_pairs/{a.film}_en.srt"), str(ROOT / f"data/raw_pairs/{a.film}_si.srt")
        b = ROOT / f"data/study/briefs/{a.film}.json"
        a.brief = a.brief or (str(b) if b.exists() else None)
        meta = json.loads((ROOT / "data/tmdb_meta.json").read_text())
        tmdb_id = (meta.get(a.film) or {}).get("tmdb_id")

    def held_out(src: str) -> bool:
        return a.exclude in src.lower() or (a.film is not None and (
            src == a.film or (tmdb_id and (meta.get(src) or {}).get("tmdb_id") == tmdb_id)))

    en = load_clean_srt(Path(a.en))[a.start:a.start + a.n]
    out = ROOT / "data/study/segment" / f"{a.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        hyp = {int(k): v for k, v in json.loads(out.read_text()).items()}
    else:
        tr = T.Translator(model=a.model, review=a.review, context_before=a.context)
        tr.fallback_model = None  # stay on the model under test
        tr.corrections = T.Retriever(Path("/nonexistent"))
        brief = json.loads(Path(a.brief).read_text()) if a.brief else None
        tr.brief, tr.system = brief, T.SYSTEM_PROMPT + ("\n\n" + T.render_brief(brief) if brief else "")
        spoken = tr.spoken_sources() if a.spoken_examples else None
        orig = tr.retriever.search
        tr.retriever.search = lambda q, **kw: [h for h in orig(q, **{**kw, "max_total": 200})
                                               if not held_out(h["source"])
                                               and (spoken is None or h["source"] in spoken)][:kw.get("max_total", 30)]
        lines = [(s.index, s.text) for s in en]
        hyp = {}
        for b in range(0, len(lines), tr.batch_size):
            batch = lines[b:b + tr.batch_size]
            before = [(t, hyp[i]) for i, t in lines[max(0, b - a.context):b] if i in hyp]
            hyp.update(tr._translate_batch(batch, before, [t for _, t in lines[b + tr.batch_size:b + tr.batch_size + 3]]))
        out.write_text(json.dumps(hyp, ensure_ascii=False))

    # align the segment's EN cues with the human SI cues by time, then compare grouped text
    for s in en:
        s.text = f"#{s.index}#"
    human = load_clean_srt(Path(a.si))
    rows = []
    for marks, hu in align(en, human):
        ids = [int(x) for x in re.findall(r"#(\d+)#", marks)]
        rows.append((" ".join(hyp.get(i, "").replace("\n", " ") for i in ids), hu))
    hyps, refs = [r[0] for r in rows], [r[1] for r in rows]
    out.with_suffix(".rows.json").write_text(json.dumps(rows, ensure_ascii=False))  # for pooled scores
    print(f"{a.tag}: {len(rows)} aligned groups  chrF={chrf(hyps, refs):.1f}  {counts(hyps)}")
    print(f"{'human':>{len(a.tag)}}:  {counts(refs)}")


if __name__ == "__main__":
    main()
