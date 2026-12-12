"""Unpack matched English subs (zip/rar/srt) and keep only pairs whose timing lines up.

Reads data/matches.csv (from find_pairs.py). For each row it tries every subtitle inside the
English archive, finds the constant time offset that best lines it up with the Sinhala file,
and keeps the best member if enough cue start times agree. Writes UTF-8 SRTs to
data/raw_pairs/<name>_en.srt (offset applied) + <name>_si.srt, and data/pairs_report.csv.

Archives are read in memory; nothing from them is extracted to disk by path.

Usage: python scripts/extract_pairs.py [--matches data/matches.csv] [--out data/raw_pairs]
"""
import argparse
import csv
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import clean_subs, decode, has_sinhala, load_srt, parse_subs  # noqa: E402

SUB_EXT = (".srt", ".ass", ".ssa")
TOL_MS = 300            # cue starts within this count as agreeing
MAX_OFFSET_MS = 30_000  # search window for constant offset
MIN_CUES = 100
# EN timed for another framerate (e.g. 25 vs 23.976 fps) drifts linearly; try common ratios
RATIOS = (1.0, 23.976 / 25, 25 / 23.976, 24 / 25, 25 / 24, 23.976 / 24, 24 / 23.976)


def archive_members(path: Path) -> list[tuple[str, bytes]]:
    """(name, bytes) for every subtitle file inside a zip/rar, or the file itself."""
    ext = path.suffix.lower()
    if ext in SUB_EXT:
        return [(path.name, path.read_bytes())]
    out = []
    if ext == ".zip":
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if info.filename.lower().endswith(SUB_EXT) and info.file_size < 5_000_000:
                    out.append((info.filename, z.read(info)))
    elif ext == ".rar":
        names = subprocess.run(["bsdtar", "-tf", str(path)], capture_output=True, text=True).stdout.splitlines()
        for n in names:
            if n.lower().endswith(SUB_EXT):
                # -n literal match is not available; escape glob characters in the member name
                pat = re.sub(r"([\[\]*?\\])", r"\\\1", n)
                data = subprocess.run(["bsdtar", "-xOf", str(path), pat], capture_output=True).stdout
                if data:
                    out.append((n, data))
    return out


def starts(subs) -> np.ndarray:
    return np.array(sorted(s.start.ordinal for s in subs), dtype=np.int64)


def sync_score(si: np.ndarray, en: np.ndarray) -> tuple[float, int]:
    """Best constant offset (ms, add to EN) and fraction of cues whose starts agree after it."""
    diffs = []
    for t in si:
        lo, hi = np.searchsorted(en, [t - MAX_OFFSET_MS, t + MAX_OFFSET_MS])
        diffs.append(t - en[lo:hi])
    if not diffs:
        return 0.0, 0
    d = np.concatenate(diffs)
    if d.size == 0:
        return 0.0, 0
    span = MAX_OFFSET_MS // 100
    counts = np.bincount(np.round(d / 100).astype(np.int64) + span, minlength=2 * span + 1)
    smooth = np.convolve(counts, [1, 1, 1], mode="same")  # peak may straddle two 100ms bins
    offset = (int(smooth.argmax()) - span) * 100
    shifted = en + offset
    idx = np.clip(np.searchsorted(shifted, si), 1, len(shifted) - 1)
    near = np.minimum(np.abs(si - shifted[idx - 1]), np.abs(si - shifted[idx]))
    agree = int((near <= TOL_MS).sum())
    return agree / min(len(si), len(en)), offset


def safe_name(stem: str, used: set) -> str:
    base = re.sub(r"[^A-Za-z0-9]+", ".", stem).strip(".")[:80] or "movie"
    name, i = base, 2
    while name in used:
        name, i = f"{base}.{i}", i + 1
    used.add(name)
    return name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=Path, default=Path("data/matches.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/raw_pairs"))
    ap.add_argument("--min-sync", type=float, default=0.5)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(args.matches.open(encoding="utf-8")))
    report, used, kept = [], set(), 0
    for n, r in enumerate(rows, 1):
        si_path, en_path = Path(r["si_file"]), Path(r["en_file"])
        status, best = "", (0.0, 0, None, "", 1.0)
        try:
            si_raw = load_srt(si_path)
            si_st = starts(clean_subs(load_srt(si_path)))
            for name, data in archive_members(en_path):
                try:
                    en_subs = parse_subs(decode(data), Path(name).suffix)
                except Exception:
                    continue
                en_clean = clean_subs(parse_subs(decode(data), Path(name).suffix))
                if len(en_clean) < MIN_CUES or has_sinhala(" ".join(s.text for s in en_clean[:50])):
                    continue
                en_st = starts(en_clean)
                for ratio in RATIOS:
                    score, offset = sync_score(si_st, np.round(en_st * ratio).astype(np.int64))
                    if score > best[0] + 0.02 or (best[2] is None and score > 0):
                        best = (score, offset, en_subs, name, ratio)
            if best[2] is None:
                status = "no_usable_english"
            elif best[0] < args.min_sync:
                status = "out_of_sync"
            else:
                status = "ok"
        except Exception as e:  # corrupt archive / unreadable file: log and continue
            status = f"error: {type(e).__name__}: {e}"[:120]

        out_name = ""
        if status == "ok":
            score, offset, en_subs, _, ratio = best
            out_name = safe_name(si_path.stem, used)
            if ratio != 1.0:
                en_subs.shift(ratio=ratio)
            en_subs.shift(milliseconds=offset)
            en_subs.save(str(args.out / f"{out_name}_en.srt"), encoding="utf-8")
            si_raw.save(str(args.out / f"{out_name}_si.srt"), encoding="utf-8")
            kept += 1
        report.append([si_path.name, en_path.name, best[3], r["match_type"], round(best[0], 3),
                       best[1], round(best[4], 4), status, out_name])
        if n % 100 == 0:
            print(f"{n}/{len(rows)} processed, {kept} kept", file=sys.stderr)

    rep = args.out.parent / "pairs_report.csv"
    with rep.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["si_file", "en_archive", "en_member", "match_type", "sync", "offset_ms", "fps_ratio", "status", "pair_name"])
        w.writerows(report)
    print(f"Kept {kept}/{len(rows)} pairs -> {args.out}  (report: {rep})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
