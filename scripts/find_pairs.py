"""Match Sinhala subtitle files to English subtitles from a Subscene dump.

Writes a CSV: si_file, en_file, match_type, score, title, year.
match_type, best first:
  release_exact  - Sinhala filename == a Subscene release name (same video release, timing should match)
  loose_exact    - Sinhala filename == a loose English .srt/.ass filename
  title_release  - same title, closest release name by token overlap (timing may need checking)

Usage: python scripts/find_pairs.py SI_DIR EN_DIR [--out data/matches.csv]
"""
import argparse
import csv
import html
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import YEAR, norm, parse_name  # noqa: E402

NOISE = {"si", "sin", "sinhala", "sub", "subs", "srt", "en", "eng", "english", "copy", "1", "2"}


def tokens(s: str) -> set[str]:
    return {t for t in norm(s).split() if t not in NOISE}


def title_keys(title: str) -> list[str]:
    """Main title plus alternate titles in parentheses: 'Forest (Poreseuteu / ...)'."""
    title = html.unescape(title)
    keys = [norm(re.sub(r"\(.*?\)", "", title))]
    for alt in re.findall(r"\((.*?)\)", title):
        keys += [norm(a) for a in alt.split("/")]
    keys = [re.sub(r"^the ", "", k) for k in keys if k]
    return list(dict.fromkeys(keys))


def _decodes(raw: bytes, enc: str) -> bool:
    try:
        raw.decode(enc)
        return True
    except UnicodeError:
        return False


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("si_dir", type=Path)
    ap.add_argument("en_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/matches.csv"))
    ap.add_argument("--min-score", type=float, default=0.3)
    args = ap.parse_args()

    dl_root = args.en_dir / "english subtitles"
    loose_root = args.en_dir / "Srt + ass"

    print("Loading metadata (large file)...", file=sys.stderr)
    with (args.en_dir / "english_metadata.json").open(encoding="utf-8") as f:
        meta = json.load(f)

    by_release: dict[str, list[dict]] = defaultdict(list)
    by_title: dict[str, list[dict]] = defaultdict(list)
    for e in meta:
        if "english" not in str(e.get("language", "")).lower() or not e.get("download"):
            continue
        e["_rel"] = [norm(r) for r in e.get("releases") or [] if r.strip()]
        for r in e["_rel"]:
            by_release[r].append(e)
        for k in title_keys(e.get("title", "")):
            by_title[k].append(e)
    del meta

    loose = {norm(p.stem): p for p in loose_root.iterdir() if p.suffix.lower() in {".srt", ".ass", ".ssa"}} \
        if loose_root.exists() else {}

    def exists(e) -> Path | None:
        p = dl_root / e["download"]
        return p if p.exists() else None

    def best_existing(entries, si_tok, year):
        scored = []
        for e in entries:
            if "season" in e.get("title", "").lower():
                continue  # Sinhala folder is movies; skip TV series with the same name
            p = exists(e)
            if not p:
                continue
            rel_tok = [tokens(r) for r in e["_rel"]] or [set()]
            s = max(jaccard(si_tok, rt) for rt in rel_tok)
            years = {y for r in e["_rel"] for y in YEAR.findall(r)}
            if year and years and year not in years:
                continue  # different film with same title (remake)
            s += 0.05 if "_HI_" in e["download"] else 0.1  # prefer non-HI (fewer [sound] cues)
            scored.append((s, e, p))
        return max(scored, key=lambda x: x[0], default=None)

    si_files = sorted(p for p in args.si_dir.iterdir() if p.suffix.lower() in {".srt", ".ssa", ".ass"})
    rows, unmatched, not_sinhala = [], [], []
    for si in si_files:
        raw = si.read_bytes()
        text = next((raw.decode(enc) for enc in ("utf-8-sig", "utf-16") if _decodes(raw, enc)), "")
        if sum("඀" <= c <= "෿" for c in text) < 200:  # English or legacy-font file
            not_sinhala.append(si.name)
            continue
        stem = re.sub(r"\s*\(\d\)$", "", si.stem)  # 'Name (1)'
        n = norm(stem)
        n_clean = " ".join(t for t in n.split() if t not in NOISE)
        title, year = parse_name(stem)
        si_tok = tokens(stem)

        hit = None
        for key in (n, n_clean):
            if key in by_release:
                b = best_existing(by_release[key], si_tok, year)
                if b:
                    hit = ("release_exact", 1.0, b[1], b[2])
                    break
        if not hit:
            for key in (n, n_clean):
                if key in loose:
                    hit = ("loose_exact", 1.0, None, loose[key])
                    break
        if not hit:
            key = re.sub(r"^the ", "", title)
            cands = by_title.get(key) or by_title.get(re.sub(r" (1|i)$", "", key), [])  # 'American Pie 1'
            b = best_existing(cands, si_tok, year)
            if b and b[0] >= args.min_score:
                hit = ("title_release", round(b[0], 3), b[1], b[2])
        if hit:
            kind, score, e, p = hit
            rows.append([str(si), str(p), kind, score, html.unescape(e["title"]) if e else title, year or ""])
        else:
            unmatched.append(si.name)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["si_file", "en_file", "match_type", "score", "title", "year"])
        w.writerows(rows)
    args.out.with_suffix(".unmatched.txt").write_text("\n".join(unmatched), encoding="utf-8")
    args.out.with_suffix(".not_sinhala.txt").write_text("\n".join(not_sinhala), encoding="utf-8")

    counts = defaultdict(int)
    for r in rows:
        counts[r[2]] += 1
    print(f"{len(si_files)} Sinhala files | matched {len(rows)} {dict(counts)} | unmatched {len(unmatched)} "
          f"| not Sinhala {len(not_sinhala)}")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
