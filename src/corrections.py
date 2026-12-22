"""Correction memory: human fixes to machine output, shown to Gemini as "past mistakes" on similar lines.

Stored in data/corrections.jsonl as {"text_input": en, "output": fixed si, "wrong": machine si, "source": file}
so the existing TF-IDF Retriever can search it.
"""
import json
from pathlib import Path

import pysrt

from .utils import validate_translations

DEFAULT_STORE = Path("data/corrections.jsonl")


def add(items: list[dict], store: Path = DEFAULT_STORE) -> int:
    """Store corrections; editing the same line again replaces its earlier fix. Returns how many were new."""
    def key(c):
        return c["text_input"], c.get("wrong", ""), c.get("source", "")
    old = [json.loads(line) for line in store.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if store.exists() else []
    stored = {key(c): c["output"] for c in old}
    new = {key(c): c for c in items if stored.get(key(c)) != c["output"]}
    if new:
        store.parent.mkdir(parents=True, exist_ok=True)
        rows = [c for c in old if key(c) not in new] + list(new.values())
        tmp = store.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in rows), encoding="utf-8")
        tmp.replace(store)
    return len(new)


def learn(si_path: Path, store: Path = DEFAULT_STORE) -> int:
    """Diff a hand-edited <name>.si.srt against <name>.si.machine.json (saved by translate) and store the fixes."""
    machine = si_path.with_suffix(".machine.json")
    if not machine.exists():
        raise FileNotFoundError(f"{machine} not found: only files translated by this tool can be learned from")
    rows = json.loads(machine.read_text(encoding="utf-8"))
    edited = [(s.start.ordinal, s.text.strip()) for s in pysrt.open(str(si_path), encoding="utf-8")]
    items = []
    for r in rows:
        # match by start time; editors may nudge timing slightly
        start, text = min(edited, key=lambda e: abs(e[0] - r["start"]), default=(None, ""))
        if start is None or abs(start - r["start"]) > 300 or text == r["si"].strip():
            continue
        if validate_translations([0], {0: text}):
            continue  # not clean Sinhala: not something to teach
        items.append({"text_input": r["en"], "output": text, "wrong": r["si"], "source": si_path.name})
    return add(items, store)
