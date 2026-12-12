"""Scores shared by the eval scripts: corpus chrF and spoken/written style counts."""
import collections
import re

from src.utils import foreign_script


def chrf(hyps, refs, n=6, beta=2.0):
    """Corpus chrF (character n-grams, whitespace removed)."""
    tp = [0] * n; hl = [0] * n; rl = [0] * n
    for h, r in zip(hyps, refs):
        h, r = re.sub(r"\s+", "", h), re.sub(r"\s+", "", r)
        for k in range(1, n + 1):
            hc = collections.Counter(h[i:i + k] for i in range(len(h) - k + 1))
            rc = collections.Counter(r[i:i + k] for i in range(len(r) - k + 1))
            tp[k - 1] += sum((hc & rc).values()); hl[k - 1] += sum(hc.values()); rl[k - 1] += sum(rc.values())
    p = sum(tp[i] / hl[i] for i in range(n) if hl[i]) / n
    r = sum(tp[i] / rl[i] for i in range(n) if rl[i]) / n
    return 0 if p + r == 0 else (1 + beta ** 2) * p * r / (beta ** 2 * p + r) * 100


W = lambda *ws: re.compile(r"(?<![඀-෿‍])(" + "|".join(ws) + r")(?![඀-෿‍])")
LIT = W("නැත", "ඇත", "නොවේ", "වේ", "යුතුය", "කරමි", "වෙමි", "වූයේ", "විය", "හැක", "නොහැක", "කුමක්", "ඔහු", "ඇය", "ඔවුන්")
SPK = W("නෑ", "නැහැ", "තියෙනවා", "ඉන්නවා", "කරනවා", "එකක්", "නේ", "ඕනේ", "ඕන", "හරි", "එපා", "බෑ", "මොකද", "මොනවද", "එයා")


def style(hyps):
    t = "\n".join(hyps)
    lines = [l for h in hyps for l in h.split("\n")]
    return {"lit_per_line": len(LIT.findall(t)) / len(hyps), "spk_per_line": len(SPK.findall(t)) / len(hyps),
            "chars_line": sum(map(len, lines)) / len(lines), "foreign": sum(map(foreign_script, hyps)),
            "latin_chars": sum(c.isascii() and c.isalpha() for c in t) / max(1, len(t))}
