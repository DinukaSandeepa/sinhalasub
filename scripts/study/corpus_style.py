"""Per-movie style metrics (pronouns, register, length) for the Sinhala side of data/raw_pairs -> data/study/style.json."""
import json, re, sys, collections, statistics as st
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import load_clean_srt

W = lambda *ws: re.compile(r"(?<![඀-෿‍])(" + "|".join(ws) + r")(?![඀-෿‍])")
FEAT = {
  # pronouns / address
  "umba": W("උඹ", "උඹට", "උඹව", "උඹේ", "උඹගේ", "උඹලා"),
  "oya": W("ඔයා", "ඔයාට", "ඔයාව", "ඔයාගේ", "ඔයාගෙ", "ඔයාලා"),
  "oba": W("ඔබ", "ඔබට", "ඔබව", "ඔබගේ", "ඔබලා", "ඔබතුමා"),
  "thamuse": W("තමුසෙ", "තමුසේ", "තමුන්"),
  "tho": W("තෝ", "තොට", "තොගේ", "තොපි"),
  "mama": W("මම"), "man": W("මං"),
  "eya": W("එයා", "එයාට", "එයාව", "එයාගේ"),
  "ohu_aya": W("ඔහු", "ඇය", "ඔහුට", "ඇයට", "ඔවුන්", "ඔහුගේ", "ඇයගේ"),
  # register: literary vs spoken
  "lit": W("නැත", "ඇත", "නොවේ", "වේ", "යුතුය", "කරමි", "වෙමි", "යමි", "වූයේ", "විය", "හැක", "නොහැක", "සිටී", "ඇතැයි", "මෙන්", "සමඟ"),
  "spk": W("නෑ", "නැහැ", "තියෙනවා", "ඉන්නවා", "කරනවා", "එකක්", "නේ", "ඕනේ", "ඕන", "හරි", "එපා", "බෑ", "පුළුවන්", "මොකද", "කොහෙද", "ගිහින්", "වගේ"),
  # address / slang / loans
  "machan": W("මචං", "මචන්", "බං", "බන්", "මල්ලි", "අයියේ", "අක්කේ"),
  "sir": W("සර්", "මැඩම්", "මහත්තයා", "මහත්මයා", "මහත්මිය", "නෝනා"),
  "loan": W("ඕකේ", "සොරි", "තෑන්ක්ස්", "ප්ලීස්", "හායි", "හලෝ", "බොස්", "ඕකේද", "ෂුවර්"),
}
rows = []
for si in sorted((Path(__file__).resolve().parents[2] / "data" / "raw_pairs").glob("*_si.srt")):
    name = si.name[:-7]
    try:
        subs = load_clean_srt(si); en = load_clean_srt(si.with_name(name + "_en.srt"))
    except Exception: continue
    text = "\n".join(s.text for s in subs)
    if len(subs) < 200: continue
    words = max(1, len(re.findall(r"[඀-෿‍]+", text)))
    r = {"name": name, "cues": len(subs), "en_cues": len(en)}
    for k, rx in FEAT.items(): r[k] = len(rx.findall(text)) / words * 1000  # per 1000 words
    lines = [ln for s in subs for ln in s.text.split("\n")]
    r["chars_line"] = st.mean(len(l) for l in lines)
    r["lines_cue"] = len(lines) / len(subs)
    r["latin_share"] = sum(c.isascii() and c.isalpha() for c in text) / max(1, len(text))
    r["len_ratio"] = sum(len(s.text) for s in subs) / max(1, sum(len(s.text) for s in en))
    r["spoken_ratio"] = r["spk"] / max(1e-9, r["spk"] + r["lit"])
    rows.append(r)
json.dump(rows, open(Path(__file__).resolve().parents[2] / "data" / "study" / "style.json", "w"))
print(len(rows), "movies")
keys = [k for k in rows[0] if k != "name"]
for k in keys:
    v = sorted(r[k] for r in rows)
    print(f"{k:13s} p10={v[len(v)//10]:.3f} median={v[len(v)//2]:.3f} p90={v[9*len(v)//10]:.3f}")
