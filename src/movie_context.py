"""TMDB lookup: title, year, genres, overview and character names for a subtitle file."""
import logging
import os
import re

import requests
import urllib3.util.connection

from .utils import guess_media

# Where IPv6 is broken, requests waits out the timeout on each of TMDB's 8 IPv6 addresses (~160 s) before trying IPv4.
# shortcut: turns IPv6 off for every requests call in the process; revisit if run on an IPv6-only network.
urllib3.util.connection.HAS_IPV6 = False

log = logging.getLogger(__name__)
API = "https://api.themoviedb.org/3"


class TMDB:
    def __init__(self, key: str | None = None):
        key = key or os.getenv("TMDB_API_KEY", "")
        self.enabled = bool(key)
        # v4 read-access tokens are JWTs ("eyJ..."); v3 keys go in the query string
        self.headers = {"Authorization": f"Bearer {key}"} if key.startswith("eyJ") else {}
        self.params = {} if key.startswith("eyJ") else {"api_key": key}

    def _get(self, path: str, **params) -> dict:
        r = requests.get(f"{API}{path}", params={**self.params, **params}, headers=self.headers, timeout=20)
        r.raise_for_status()
        return r.json()

    def search(self, kind: str, title: str, year: str | None = None) -> list[dict]:
        """TMDB search results (retries without the year if nothing matches)."""
        year_key = "first_air_date_year" if kind == "tv" else "year"
        for params in ([{year_key: year}, {}] if year else [{}]):
            hits = self._get(f"/search/{kind}", query=title, **params).get("results", [])
            if hits:
                return hits
        return []

    def _search(self, kind: str, title: str, year: str | None) -> dict | None:
        return next(iter(self.search(kind, title, year)), None)

    def lookup(self, stem: str, override: str | None = None) -> dict | None:
        """Find the movie/show for a filename stem. override: 'movie:603' or 'tv:1396'."""
        if not self.enabled:
            return None
        g = guess_media(stem)
        try:
            if override:
                kind, _, tid = override.partition(":")
                tid = int(tid)
            else:
                kind = "tv" if g["season"] else "movie"
                hit = self._search(kind, g["title"], g["year"])
                if not hit and kind == "movie":  # some "movies" in filenames are TV (and vice versa)
                    kind, hit = "tv", self._search("tv", g["title"], g["year"])
                if not hit:
                    log.warning("TMDB: no match for %r (%s)", g["title"], g["year"])
                    return None
                tid = hit["id"]
            return self._details(kind, tid, g["season"], g["episode"])
        except (requests.RequestException, ValueError) as e:
            log.warning("TMDB lookup failed: %s", e)
            return None

    def _details(self, kind: str, tid: int, season: int | None, episode: int | None) -> dict:
        credits_key = "aggregate_credits" if kind == "tv" else "credits"
        d = self._get(f"/{kind}/{tid}", append_to_response=credits_key)
        cast = d.get(credits_key, {}).get("cast", [])
        chars = [c.get("character") or "" for c in cast] if kind == "movie" else \
            [r.get("character") or "" for c in cast for r in c.get("roles", [])[:1]]
        info = {
            "type": kind,
            "tmdb_id": tid,
            "title": d.get("title") or d.get("name"),
            "original_title": d.get("original_title") or d.get("original_name"),
            "year": (d.get("release_date") or d.get("first_air_date") or "")[:4],
            "original_language": d.get("original_language"),
            "genres": [x["name"] for x in d.get("genres", [])],
            "overview": d.get("overview", ""),
        }
        if kind == "tv" and season and episode:
            try:
                ep = self._get(f"/tv/{tid}/season/{season}/episode/{episode}")
                info["episode"] = f"S{season:02d}E{episode:02d} {ep.get('name', '')}".strip()
                info["episode_overview"] = ep.get("overview", "")
                chars += [g.get("character") or "" for g in ep.get("guest_stars", [])]
            except requests.RequestException:
                pass
        info["characters"] = clean_characters(chars)[:40]
        return info


def clean_characters(raw: list[str]) -> list[str]:
    """'Tony Stark / Iron Man (voice)' -> ['Tony Stark', 'Iron Man']; drops 'Self', 'Himself', extras."""
    out = []
    for c in raw:
        c = re.sub(r"\((?:voice|uncredited|archive footage)[^)]*\)", "", c, flags=re.I)
        for part in re.split(r"\s*/\s*|\s+-\s+", c):
            part = part.strip(" '\"")
            if (part and part not in out and len(part) < 40
                    and not re.fullmatch(r"(?i)(self|himself|herself|narrator|additional voices.*|.*#\d+)", part)):
                out.append(part)
    return out
