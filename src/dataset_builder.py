"""Align paired English/Sinhala SRTs by timecode and write a JSONL dataset.

Pairs are found in data/raw_pairs as <name>_en.srt + <name>_si.srt.
Each line: {"text_input": <en>, "output": <si>, "source": <name>}
(text_input/output match google-genai TuningExample fields, so the file works for tuning and RAG.)
"""
import json
import logging
from pathlib import Path

from .utils import has_sinhala, load_clean_srt, to_ms

log = logging.getLogger(__name__)

MIN_OVERLAP = 0.5  # fraction of the shorter cue that must overlap


def _overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    inter = min(a_end, b_end) - max(a_start, b_start)
    shorter = max(1, min(a_end - a_start, b_end - b_start))
    return max(0, inter) / shorter


def align(en_subs, si_subs) -> list[tuple[str, str]]:
    """Attach every Sinhala cue to the English cue it overlaps most, then merge.

    Handles 1:1, 1:N (EN split into several SI cues) and N:1 (several EN cues -> one SI cue,
    which are grouped together so no SI text is duplicated).
    """
    en = [(to_ms(s.start), to_ms(s.end), s.text) for s in en_subs]
    si = [(to_ms(s.start), to_ms(s.end), s.text) for s in si_subs]

    # SI cue -> best EN index
    si_to_en: dict[int, int] = {}
    j0 = 0
    for k, (ss, se, _) in enumerate(si):
        best, best_ov = None, 0.0
        while j0 < len(en) and en[j0][1] < ss:  # both lists are time-sorted
            j0 += 1
        j = max(0, j0 - 1)
        while j < len(en) and en[j][0] <= se:
            ov = _overlap(en[j][0], en[j][1], ss, se)
            if ov > best_ov:
                best, best_ov = j, ov
            j += 1
        if best is not None and best_ov >= MIN_OVERLAP:
            si_to_en[k] = best

    # EN cues overlapping one SI cue strongly get grouped (N:1)
    groups: list[tuple[list[int], list[int]]] = []  # (en_idx, si_idx)
    en_group: dict[int, int] = {}
    for k in sorted(si_to_en):
        e = si_to_en[k]
        ss, se, _ = si[k]
        members = [j for j in range(max(0, e - 3), min(len(en), e + 4))
                   if _overlap(en[j][0], en[j][1], ss, se) >= MIN_OVERLAP]
        gid = next((en_group[j] for j in members if j in en_group), None)
        if gid is None:
            gid = len(groups)
            groups.append(([], []))
        for j in members:
            if j not in en_group:
                en_group[j] = gid
                groups[gid][0].append(j)
        groups[gid][1].append(k)

    pairs = []
    for en_idx, si_idx in groups:
        en_text = " ".join(en[j][2].replace("\n", " ") for j in sorted(en_idx))
        si_text = " ".join(si[k][2].replace("\n", " ") for k in sorted(si_idx))
        if en_text and has_sinhala(si_text):
            pairs.append((en_text, si_text))
    return pairs


def build_dataset(raw_dir: Path, out_path: Path) -> int:
    en_files = sorted(raw_dir.glob("*_en.srt"))
    if not en_files:
        raise FileNotFoundError(f"No *_en.srt files in {raw_dir}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total, seen = 0, set()
    with out_path.open("w", encoding="utf-8") as f:
        for en_file in en_files:
            name = en_file.name[: -len("_en.srt")]
            si_file = en_file.with_name(f"{name}_si.srt")
            if not si_file.exists():
                log.warning("Skipping %s: missing %s", en_file.name, si_file.name)
                continue
            pairs = align(load_clean_srt(en_file), load_clean_srt(si_file))
            n = 0
            for en_text, si_text in pairs:
                if (en_text, si_text) in seen:
                    continue
                seen.add((en_text, si_text))
                f.write(json.dumps({"text_input": en_text, "output": si_text, "source": name},
                                   ensure_ascii=False) + "\n")
                n += 1
            log.info("%s: %d pairs", name, n)
            total += n
    return total
