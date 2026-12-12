"""Look up TMDB metadata (genres, year, original language) for every pair in data/raw_pairs.

Writes data/tmdb_meta.json: {pair_name: {tmdb_id, title, year, genres, lang, popularity} | null}.
Cached: reruns only look up pairs not already in the file.

Usage: python scripts/tmdb_meta.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(".env")
from src.movie_context import TMDB  # noqa: E402
from src.utils import guess_media  # noqa: E402

OUT = Path("data/tmdb_meta.json")


def main() -> int:
    tmdb = TMDB()
    if not tmdb.enabled:
        print("TMDB_API_KEY not set", file=sys.stderr)
        return 1
    genres = {g["id"]: g["name"] for kind in ("movie", "tv")
              for g in tmdb._get(f"/genre/{kind}/list")["genres"]}
    meta = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    names = sorted(p.name[: -len("_si.srt")] for p in Path("data/raw_pairs").glob("*_si.srt"))
    todo = [n for n in names if n not in meta]
    for k, name in enumerate(todo, 1):
        g = guess_media(name)
        try:
            hits = tmdb.search("movie", g["title"], g["year"]) or tmdb.search("tv", g["title"], g["year"])
        except Exception as e:  # network hiccup: leave for the next run
            print(f"{name}: {e}", file=sys.stderr)
            time.sleep(2)
            continue
        h = hits[0] if hits else None
        meta[name] = h and {
            "tmdb_id": h["id"],
            "title": h.get("title") or h.get("name"),
            "year": (h.get("release_date") or h.get("first_air_date") or "")[:4],
            "genres": [genres.get(i, str(i)) for i in h.get("genre_ids", [])],
            "lang": h.get("original_language"),
            "popularity": h.get("popularity"),
        }
        if k % 50 == 0:
            OUT.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{k}/{len(todo)}", file=sys.stderr)
        time.sleep(0.05)  # TMDB allows ~40 req/s; stay well under
    OUT.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    found = sum(1 for v in meta.values() if v)
    print(f"{found}/{len(meta)} pairs matched on TMDB -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
