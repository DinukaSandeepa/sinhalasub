"""SRT loading, cleaning and validation helpers."""
import html
import re
import unicodedata
from pathlib import Path

import pysrt

_HTML = re.compile(r"</?[^>]+>")
_ASS = re.compile(r"\{\\[^}]*\}")                       # {\an8}, {\i1} ...
_SDH = re.compile(r"\[[^\]]*\]|\([^)]*\)")               # [sighs], (door creaks)
_SPEAKER = re.compile(r"^\s*-?\s*[A-Z][A-Z0-9 .'\-]{1,30}:\s*", re.M)  # "JOHN:" labels
_MUSIC = re.compile(r"[♪♫#]+")
# subtitle credit / ad lines ("Subtitles by X / subscene.com", Sinhala site credits)
_CREDIT = re.compile(r"(?i)subscene|opensubtitles|addic7ed|yifysubtitles|baiscope|cineru|\bsubtitles? by\b|"
                     r"\bsync(ed)? (and corrected )?by\b|\bwww\.|https?://|උපසිරැසි")


def clean_text(text: str) -> str:
    """Strip markup, SDH cues and speaker labels; keep line breaks and dialogue dashes."""
    text = _ASS.sub("", text)
    text = _HTML.sub("", text)
    text = _SDH.sub("", text)
    text = _SPEAKER.sub(lambda m: "- " if m.group(0).lstrip().startswith("-") else "", text)
    text = _MUSIC.sub("", text)
    if _CREDIT.search(text):
        return ""
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and ln not in {"-", "..."}]
    return "\n".join(lines)


def decode(raw: bytes) -> str:
    """Decode subtitle bytes: BOM-marked UTF-16, else UTF-8, else cp1252."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def _ass_time(t: str) -> pysrt.SubRipTime:
    h, m, s = t.strip().split(":")
    sec, _, cs = s.partition(".")
    return pysrt.SubRipTime(int(h), int(m), int(sec), int(cs.ljust(2, "0")[:2]) * 10)


def parse_ass(text: str) -> pysrt.SubRipFile:
    """Convert SSA/ASS [Events] Dialogue lines to SubRip items (styling tags kept for clean_text)."""
    subs, fields = pysrt.SubRipFile(), None
    for line in text.splitlines():
        if line.startswith("Format:") and fields is None and "Text" in line:
            fields = [f.strip().lower() for f in line[7:].split(",")]
        elif line.startswith("Dialogue:") and fields:
            parts = line[9:].split(",", len(fields) - 1)
            if len(parts) < len(fields):
                continue
            d = dict(zip(fields, parts))
            body = d["text"].replace("\\N", "\n").replace("\\n", "\n")
            subs.append(pysrt.SubRipItem(len(subs) + 1, _ass_time(d["start"]), _ass_time(d["end"]), body))
    subs.sort()
    subs.clean_indexes()
    return subs


def parse_subs(text: str, ext: str = ".srt") -> pysrt.SubRipFile:
    if ext.lower() in (".ass", ".ssa") or "[Events]" in text[:5000]:
        return parse_ass(text)
    return pysrt.from_string(text)


def load_srt(path: Path | str) -> pysrt.SubRipFile:
    """Open an SRT/SSA/ASS file in any common encoding."""
    path = Path(path)
    return parse_subs(decode(path.read_bytes()), path.suffix)


def load_clean_srt(path: Path | str) -> pysrt.SubRipFile:
    """Load an SRT, clean every cue, drop cues that become empty (pure SDH) and renumber."""
    return clean_subs(load_srt(path))


# speaker tags in SDH subtitles: "[Kiki] I can explain." / "-[Dalton laughs] Yes." / "JOHN: Hi."
_SPK_BRACKET = re.compile(r"^\s*-?\s*[\[(]([A-Z][\w'.-]*(?:\s+[A-Z][\w'.-]*){0,2})[^\])]*[\])]\s*(\S.*)$")
_SPK_COLON = re.compile(r"^\s*-?\s*([A-Z][A-Z0-9 .'\-]{1,30}):\s*(\S.*)$")


def speakers(raw: str) -> str:
    """Who says each dialogue line of a cue, from SDH speaker tags ("Polina / Kiki"); "" if the cue has none.

    Only capitalised tags count ([Kiki], [Dalton laughs] -> Dalton); sound tags like [door slams] are not names."""
    names = []
    for ln in _ASS.sub("", _HTML.sub("", raw)).splitlines():
        if not clean_text(ln):
            continue  # pure SDH line, dropped from the dialogue anyway
        m = _SPK_BRACKET.match(ln) or _SPK_COLON.match(ln)
        names.append((m.group(1).title() if m.re is _SPK_COLON else m.group(1)) if m else "")
    return " / ".join(n or "?" for n in names) if any(names) else ""


def clean_subs(subs: pysrt.SubRipFile) -> pysrt.SubRipFile:
    """Clean every cue and drop pure-SDH cues; each kept cue gets .speaker from its speaker tags ("" if none)."""
    kept = pysrt.SubRipFile()
    for sub in subs:
        text = clean_text(sub.text)
        if text:
            sub.speaker = speakers(sub.text)
            sub.text = text
            kept.append(sub)
    kept.clean_indexes()
    return kept


def to_ms(t: pysrt.SubRipTime) -> int:
    return t.ordinal


def has_sinhala(text: str) -> bool:
    return any("\u0d80" <= ch <= "\u0dff" for ch in text)


def foreign_script(text: str) -> bool:
    """True if text has letters that are neither Sinhala nor Latin (model slipped into Tamil, Korean, ...)."""
    # letters and vowel signs (category L*/M*) outside Latin, Latin accents and Sinhala
    return any(ord(c) > 0x36F and not "\u0d80" <= c <= "\u0dff" and unicodedata.category(c)[0] in "LM"
               for c in text)


# a Sinhala vowel sign / virama right after a non-letter (space, punctuation, start) or an independent vowel
_STRAY_SIGN = re.compile(r"(?:^|[^\u0d9a-\u0dc6\u0dca-\u0df3\u200d])[\u0dca-\u0ddf\u0df2\u0df3]")


def broken_sinhala(text: str) -> bool:
    """True for malformed Sinhala such as 'බයි!ෝ' (vowel sign with no consonant before it)."""
    return bool(_STRAY_SIGN.search(text))


_MIXED_WORD = re.compile(r"[\u0d80-\u0dff\u200d][A-Za-z]|[A-Za-z][\u0d80-\u0dff]")


def mixed_word(text: str) -> bool:
    """True when Latin and Sinhala letters touch inside one word, e.g. 'හැdle' (half-translated word)."""
    return bool(_MIXED_WORD.search(text))


def validate_translations(ids: list[int], result: dict[int, str]) -> list[int]:
    """Return ids that are missing, empty, not Sinhala, mixed with another script, or malformed."""
    return [i for i in ids
            if not result.get(i, "").strip() or not has_sinhala(result[i]) or foreign_script(result[i])
            or broken_sinhala(result[i]) or mixed_word(result[i])]


# ---- filename -> title / year ------------------------------------------------
YEAR = re.compile(r"\b(19[2-9]\d|20[0-3]\d)\b")
# tokens that mark the end of a title in a release name
STOP = re.compile(r"\b(720p|1080p|2160p|480p|4k|bluray|blu ray|brrip|bdrip|dvdrip|dvdscr|hdrip|webrip|web dl|web|"
                  r"hdtv|hdcam|camrip|x264|x265|h264|hevc|amzn|nf|extended|unrated|remastered|proper|repack|"
                  r"dual audio|s\d{1,2}e\d{1,3}|\d{1,2}x\d{2}|hindi|tamil|telugu|kannada|malayalam|esubs|yify|yts)\b")


def norm(s: str) -> str:
    s = html.unescape(s).lower().replace("&", " and ").replace("'", "")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def parse_name(stem: str) -> tuple[str, str | None]:
    """'The.Dark.Knight.2008.720p.BluRay' -> ('the dark knight', '2008')."""
    n = re.sub(r"(?<=[a-z])((?:19|20)\d\d)(?=[a-z]|\b)", r" \1 ", norm(stem)).strip()  # 'Avenger2011BRRip'
    m = YEAR.search(n)
    if m and m.start() > 0:
        return n[: m.start()].strip(), m.group(1)
    s = STOP.search(n)
    title = n[: s.start()].strip() if s and s.start() > 0 else n
    return title, (m.group(1) if m else None)


def guess_media(stem: str) -> dict:
    """'Breaking.Bad.S02E05.720p' -> {'title': 'breaking bad', 'year': None, 'season': 2, 'episode': 5}."""
    title, year = parse_name(stem)
    m = re.search(r"\bs(\d{1,2})\s?e(\d{1,3})\b|\b(\d{1,2})x(\d{2})\b", norm(stem))
    season = episode = None
    if m:
        season, episode = int(m.group(1) or m.group(3)), int(m.group(2) or m.group(4))
    return {"title": title, "year": year, "season": season, "episode": episode}
