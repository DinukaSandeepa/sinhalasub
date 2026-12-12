"""CLI: build a dataset from paired SRTs, or translate English SRTs to Sinhala.

  python main.py build-dataset [--raw data/raw_pairs] [--out data/dataset.jsonl]
  python main.py translate [input_srt | file.srt] [--out output_srt] [--model NAME]
  python main.py learn output_srt/<name>.si.srt   (after fixing lines by hand)
"""
import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv


def cmd_build(args) -> int:
    from src.dataset_builder import build_dataset
    n = build_dataset(Path(args.raw), Path(args.out))
    print(f"Wrote {n} pairs to {args.out}")
    return 0


def cmd_translate(args) -> int:
    from src.translator import Translator
    src = Path(args.input)
    files = sorted(src.glob("*.srt")) if src.is_dir() else [src]
    if args.tmdb and len(files) > 1:
        print("--tmdb only makes sense with a single input file", file=sys.stderr)
        return 1
    if not files or not files[0].exists():
        print(f"No .srt files found at {src}", file=sys.stderr)
        return 1
    tr = Translator(model=args.model, dataset_path=Path(args.dataset), batch_size=args.batch_size,
                    review=not args.no_review)
    out_dir = Path(args.out)
    failures = 0
    for f in files:
        out = out_dir / f"{f.stem.removesuffix('_en').removesuffix('.en')}.si.srt"
        if out.exists() and not args.overwrite:
            print(f"Skip {f.name}: {out} exists (use --overwrite)")
            continue
        try:
            print(f"Saved {tr.translate_file(f, out, tmdb_override=args.tmdb, use_brief=not args.no_brief)}")
        except Exception as e:  # keep going with the other files
            logging.exception("Failed %s: %s", f.name, e)
            failures += 1
    return 1 if failures else 0


def cmd_learn(args) -> int:
    from src.corrections import learn
    total = 0
    for f in args.files:
        n = learn(Path(f))
        print(f"{f}: {n} new corrections")
        total += n
    print(f"Saved {total} corrections to data/corrections.jsonl")
    return 0


def main() -> int:
    load_dotenv()
    p = argparse.ArgumentParser(description="English -> spoken Sri Lankan Sinhala SRT translator (Gemini)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-dataset", help="align data/raw_pairs/*_en.srt + *_si.srt into JSONL")
    b.add_argument("--raw", default="data/raw_pairs")
    b.add_argument("--out", default="data/dataset.jsonl")
    b.set_defaults(func=cmd_build)

    t = sub.add_parser("translate", help="translate English SRT file(s)")
    t.add_argument("input", nargs="?", default="input_srt", help="SRT file or folder")
    t.add_argument("--out", default="output_srt")
    t.add_argument("--dataset", default="data/dataset.jsonl")
    t.add_argument("--model", default=None, help="overrides TUNED_MODEL_NAME / GEMINI_MODEL")
    t.add_argument("--batch-size", type=int, default=50)
    t.add_argument("--overwrite", action="store_true")
    t.add_argument("--tmdb", default=None, help="force TMDB match, e.g. movie:603 or tv:1396 (single file)")
    t.add_argument("--no-brief", action="store_true", help="skip TMDB + movie brief pre-pass")
    t.add_argument("--no-review", action="store_true",
                   help="skip the second Gemini pass that fixes wrong meaning/register (halves requests)")
    t.set_defaults(func=cmd_translate)

    lr = sub.add_parser("learn", help="store your hand edits of translated .si.srt files as corrections")
    lr.add_argument("files", nargs="+", help="edited output_srt/<name>.si.srt (needs its .si.machine.json)")
    lr.set_defaults(func=cmd_learn)

    args = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
