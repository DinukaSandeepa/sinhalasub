"""Register agreement: per movie, how far each variant's address/register profile is from the human's."""
import json, re, sys
from pathlib import Path
D = Path(__file__).resolve().parents[2] / "data" / "study"
W = lambda *ws: re.compile(r"(?<![඀-෿‍])(" + "|".join(ws) + r")(?![඀-෿‍])")
CLS = {
  "ඔයා": W("ඔයා", "ඔයාට", "ඔයාව", "ඔයාගේ", "ඔයාගෙ", "ඔයාලා", "ඔයාලගේ"),
  "උඹ": W("උඹ", "උඹට", "උඹව", "උඹේ", "උඹගේ", "උඹලා", "උබ", "උබට", "උබව"),
  "තමුසෙ/තෝ": W("තමුසෙ", "තමුසේ", "තමුන්", "තෝ", "තොට", "තොපි", "තොගේ"),
  "ඔබ": W("ඔබ", "ඔබට", "ඔබව", "ඔබගේ"),
  "rough-imp": re.compile(r"[඀-෿‍]+(?:පන්|පං|පල්ලා|වරෙන්|පලයන්)(?![඀-෿])"),
  "written": W("නැත", "ඇත", "නොවේ", "වේ", "යුතුය", "කුමක්", "ඔහු", "ඇය"),
}
ev = json.loads((D / "eval_set.json").read_text())
variants = sys.argv[1:]
prof = lambda texts: {k: len(rx.findall("\n".join(texts))) for k, rx in CLS.items()}
tot = {v: {k: 0 for k in CLS} for v in variants + ["human"]}
dist = {v: 0 for v in variants}
for movie, pairs in ev.items():
    ref = prof([si for _, si in pairs])
    for k in CLS: tot["human"][k] += ref[k]
    for v in variants:
        h = prof(json.loads((D / "results" / f"{v}__{movie}.json").read_text()))
        for k in CLS: tot[v][k] += h[k]
        dist[v] += sum(abs(h[k] - ref[k]) for k in CLS)
print("counts over 320 lines:", " ".join(CLS))
for v, t in tot.items():
    print(f"{v:16s}", " ".join(f"{t[k]:4d}" for k in CLS), f"  register distance to human: {dist.get(v, 0)}" if v != "human" else "")
