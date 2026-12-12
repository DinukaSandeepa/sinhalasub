#!/bin/bash
# Current setup (spoken-spelling examples, 15 lines of context, local tone-down) WITH the review pass, on the 9 films.
cd "$(dirname "$0")/../.."
EN="/Volumes/Lexar620/Users/dinuka/Downloads/Avengers.Endgame.Encore.2026.1080p.WEB-DL.ESub-en.srt"
SI="/Volumes/Lexar620/Users/dinuka/Downloads/Avengers Endgame Encore (2026)/Avengers.Endgame.Encore.2026.IMAX.720p.10bit.WEBRip.6CH.x265.HEVC-PSA-Sinhala.srt"
for film in $(.venv/bin/python -c "import json;print(' '.join(json.load(open('data/study/eval_set.json'))))"); do
  .venv/bin/python scripts/study/segment_eval.py "seg_review__${film}" --film "$film" --start 200 --n 200 \
    --context 15 --review 2>&1 | grep -E "aligned|Review fixed|review id|Error|Traceback|PerDay"
done
.venv/bin/python scripts/study/segment_eval.py eg_review --en "$EN" --si "$SI" \
  --brief output_srt/Avengers.Endgame.Encore.2026.si.brief.json --context 15 --review 2>&1 \
  | grep -E "aligned|Review fixed|review id|Error|Traceback|PerDay"
