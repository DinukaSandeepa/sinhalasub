"""SRT loading, cleaning and validation helpers."""
import re
from pathlib import Path

import pysrt

_HTML = re.compile(r"</?[^>]+>")
_ASS = re.compile(r"\{\\[^}]*\}")                       # {\an8}, {\i1} ...
_SDH = re.compile(r"\[[^\]]*\]|\([^)]*\)")               # [sighs], (door creaks)
_SPEAKER = re.compile(r"^\s*-?\s*[A-Z][A-Z0-9 .'\-]{1,30}:\s*", re.M)  # "JOHN:" labels
_MUSIC = re.compile(r"[♪♫#]+")


def clean_text(text: str) -> str:
    """Strip markup, SDH cues and speaker labels; keep line breaks and dialogue dashes."""
    text = _ASS.sub("", text)
    text = _HTML.sub("", text)
    text = _SDH.sub("", text)
    text = _SPEAKER.sub(lambda m: "- " if m.group(0).lstrip().startswith("-") else "", text)
    text = _MUSIC.sub("", text)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and ln not in {"-", "..."}]
    return "\n".join(lines)


def load_srt(path: Path | str) -> pysrt.SubRipFile:
    """Open an SRT, trying UTF-8 first then common legacy encodings."""
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            return pysrt.open(str(path), encoding=enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError(f"Cannot decode {path}")


def load_clean_srt(path: Path | str) -> pysrt.SubRipFile:
    """Load an SRT, clean every cue, drop cues that become empty (pure SDH) and renumber."""
    subs = load_srt(path)
    kept = pysrt.SubRipFile()
    for sub in subs:
        text = clean_text(sub.text)
        if text:
            sub.text = text
            kept.append(sub)
    kept.clean_indexes()
    return kept


def to_ms(t: pysrt.SubRipTime) -> int:
    return t.ordinal


def has_sinhala(text: str) -> bool:
    return any("඀" <= ch <= "෿" for ch in text)


def validate_translations(ids: list[int], result: dict[int, str]) -> list[int]:
    """Return ids that are missing or have empty / non-Sinhala output."""
    return [i for i in ids if not result.get(i, "").strip() or not has_sinhala(result[i])]
