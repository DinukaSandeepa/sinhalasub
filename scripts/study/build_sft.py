"""Build MLX LoRA training data (chat format) from data/dataset.jsonl.

Keeps clean, plausibly aligned pairs; holds out the eval films (and other releases of them) and Endgame.
Usage: python scripts/study/build_sft.py [N_TRAIN] -> data/sft/{train,valid}.jsonl
"""
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.study.local_eval import PROMPT  # noqa: E402
from src.utils import validate_translations  # noqa: E402

n_train = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
meta = json.loads((ROOT / "data/tmdb_meta.json").read_text())
held = set(json.loads((ROOT / "data/study/eval_set.json").read_text()))
held_ids = {(meta.get(m) or {}).get("tmdb_id") for m in held} - {None}


def held_out(src: str) -> bool:
    return src in held or (meta.get(src) or {}).get("tmdb_id") in held_ids or "endgame" in src.lower()


rows, seen, stats = [], set(), {"total": 0, "held": 0, "dirty": 0, "ratio": 0, "dup": 0}
for line in (ROOT / "data/dataset.jsonl").open(encoding="utf-8"):
    d = json.loads(line)
    stats["total"] += 1
    en, si = d["text_input"].strip(), re.sub(r"\s+([?.!,])", r"\1", d["output"].strip())
    if held_out(d["source"]):
        stats["held"] += 1
        continue
    if not (2 <= len(en) <= 150) or validate_translations([0], {0: si}) or re.search(r"[A-Za-z]", si):
        stats["dirty"] += 1  # not clean Sinhala, or Latin letters (we want loanwords in Sinhala script)
        continue
    if len(en) >= 12 and not 0.5 <= len(si) / len(en) <= 1.8:
        stats["ratio"] += 1  # likely misaligned
        continue
    key = en.lower()
    if key in seen:
        stats["dup"] += 1
        continue
    seen.add(key)
    rows.append((en, si))

random.seed(0)
random.shuffle(rows)
out = ROOT / "data/sft"
out.mkdir(parents=True, exist_ok=True)
fmt = lambda en, si: json.dumps({"messages": [{"role": "user", "content": PROMPT.format(en=en)},
                                              {"role": "assistant", "content": si}]}, ensure_ascii=False)
(out / "valid.jsonl").write_text("\n".join(fmt(*r) for r in rows[:1000]) + "\n", encoding="utf-8")
(out / "train.jsonl").write_text("\n".join(fmt(*r) for r in rows[1000:1000 + n_train]) + "\n", encoding="utf-8")
print(stats, "kept", len(rows), "-> train", min(n_train, len(rows) - 1000), "valid 1000")
