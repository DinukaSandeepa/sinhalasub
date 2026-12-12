"""Score a local MLX model (optionally with a LoRA adapter) on the study eval set (8 films x 40 lines).

Usage: python scripts/study/local_eval.py TAG [--adapter PATH] [--model ID]
Outputs data/study/local/TAG.json and prints chrF + style next to the human reference.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mlx_lm import generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

from scripts.study.metrics import chrf, style  # noqa: E402

PROMPT = ("Translate this English movie subtitle into natural, casual spoken Sri Lankan Sinhala "
          "(කටවහර). Reply with only the Sinhala.\n\n{en}")
MODEL = "mlx-community/gemma-3-4b-it-4bit"


def translate(model, tok, en: str) -> str:
    msgs = [{"role": "user", "content": PROMPT.format(en=en)}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    out = generate(model, tok, prompt, max_tokens=120, sampler=make_sampler(temp=0.0))
    return out.strip().split("<end_of_turn>")[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--adapter")
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    ev = json.loads((ROOT / "data/study/eval_set.json").read_text())
    out = ROOT / "data/study/local" / f"{a.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    model, tok = load(a.model, adapter_path=a.adapter)
    t0 = time.time()
    for movie, pairs in ev.items():
        if movie not in res:
            res[movie] = [translate(model, tok, en) for en, _ in pairs]
            out.write_text(json.dumps(res, ensure_ascii=False, indent=0))
        refs = [si for _, si in pairs]
        print(f"  {movie[:40]:40s} chrF={chrf(res[movie], refs):5.1f}")
    hyps = [h for m in ev for h in res[m]]
    refs = [si for m in ev for _, si in ev[m]]
    print(f"{a.tag}: chrF={chrf(hyps, refs):.1f} ({time.time() - t0:.0f}s)  " +
          " ".join(f"{k}={v:.3f}" for k, v in style(hyps).items()))
    print("human: " + " ".join(f"{k}={v:.3f}" for k, v in style(refs).items()))


if __name__ == "__main__":
    main()
