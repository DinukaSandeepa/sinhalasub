#!/bin/bash
# Run the 4 context/example variants on 200-line stretches of the 8 held-out films (Flash Lite).
cd "$(dirname "$0")/../.."
for film in $(.venv/bin/python -c "import json;print(' '.join(json.load(open('data/study/eval_set.json'))))"); do
  for v in "base" "spoken --spoken-examples" "ctx15 --context 15" "both --spoken-examples --context 15"; do
    set -- $v
    tag=$1; shift
    .venv/bin/python scripts/study/segment_eval.py "seg_${tag}__${film}" --film "$film" --start 200 --n 200 "$@" 2>&1 \
      | grep -E "aligned|Error|Traceback|PerDay"
  done
done
