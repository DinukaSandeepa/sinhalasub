# Sinhala Sub Translator

Translates English `.srt` subtitles into casual, spoken Sri Lankan Sinhala (කටවහර) with Gemini (`google-genai`), guided by examples retrieved from your own paired EN/SI subtitles.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then set GEMINI_API_KEY
```

## Web UI

```bash
streamlit run app.py
```

Opens http://localhost:8501: upload an English `.srt`/`.ass`/`.ssa` (or pick one from `input_srt/`), choose the TMDB match from the search results (or skip), build and edit the movie brief (name spellings, how characters address each other, fixed terms), then translate with a live progress bar and newest lines shown as they arrive. Finished files are listed in the sidebar for download. An interrupted run shows **Resume**. After translating, **5. Review & teach** shows every line next to its English; fix any Sinhala line and press **Save & learn** to update the .srt and add the fix to the correction memory (same as `main.py learn`). Line breaks are shown as ` / `.

## 1. Build the dataset (optional but recommended)

Put paired files in `data/raw_pairs/`: `movie1_en.srt` + `movie1_si.srt`, `movie2_en.srt` + `movie2_si.srt`, ...

```bash
python main.py build-dataset
```

Cues are cleaned (HTML/ASS tags, `[sighs]`, `(laughs)`, `JOHN:` labels, ♪), then aligned by timecode overlap (handles 1:1, 1:N and N:1 splits). Output `data/dataset.jsonl` lines look like:

```json
{"text_input": "Where are you going?", "output": "කොහෙද යන්නේ?", "source": "movie1"}
```

`text_input` / `output` match the `TuningExample` fields of `google-genai`, so the same file can feed a tuning job.

## 2. Translate

```bash
python main.py translate                     # every .srt in input_srt/
python main.py translate path/to/movie.srt   # one file
python main.py translate --model gemini-3.5-flash --batch-size 40 --overwrite
```

Output goes to `output_srt/<name>.si.srt` (UTF-8).

How it works:
- **Movie brief (once per file):** the title/year (or SxxEyy) is read from the filename and looked up on TMDB (`TMDB_API_KEY`, optional) for genres, plot, original language and character names. Gemini then reads the whole English script plus that info and writes `output_srt/<name>.si.brief.json`: setting, tone, every spoken name with one fixed Sinhala spelling, how main characters address each other (උඹ / ඔයා / ඔබ ...) and fixed terms. The brief goes into every batch's instructions, so names are transliterated, never translated by meaning, and stay consistent. Edit the JSON and rerun with `--overwrite` to correct it; delete it to regenerate. Wrong TMDB match: `--tmdb movie:603` / `--tmdb tv:1396`. Skip all of this: `--no-brief`.
- Cues are cleaned; cues that are only sound effects are dropped and the file is renumbered.
- Lines go to Gemini in batches (default 50) with the previous 5 translated lines and next 3 English lines as context, so tone and pronouns stay consistent across batches.
- For each batch, the TF-IDF retriever pulls the most similar EN→SI pairs from `dataset.jsonl` as few-shot style examples.
- Output is forced to a JSON schema (`[{id, si}]`). Missing or non-Sinhala lines are re-requested; lines that still fail stay in English and are logged.
- Every line is checked: Sinhala present, no letters from other scripts, no stray vowel signs, no English letters glued to a Sinhala word (`හැdle`). For a sentence split across two subtitles, a Sinhala/English length ratio over 1.8× on one cue and under 0.75× on the other (rare in human subtitles) means words were moved to the wrong cue. Failing lines are re-asked, up to 3 times.
- Brief consistency: names the brief spells one way but Gemini wrote with a different vowel sign (තානොස් vs තැනොස්) are respelled locally (no API call; case endings kept, ordinary words untouched). Lines whose English uses a brief term but whose Sinhala lacks the brief's word are re-asked with that term (part of the up-to-3 retries).
- **Review pass** (default on, `--no-review` / UI checkbox to skip): a second Gemini request per batch re-reads English + draft and returns only corrected lines: wrong word sense, wrong pronoun, lost meaning, too-rough `-පන්`/උඹ forms, words moved across split sentences. Fixes that fail the checks or move dialogue dashes are dropped. The movie brief is built on Flash Lite too (`GEMINI_BRIEF_MODEL`): it reads the whole script, which takes minutes on a thinking model like Hydrogen and seconds on Flash Lite. The review runs on Flash Lite (`GEMINI_REVIEW_MODEL`), so Flash's small quota goes only to translating; if the review model's quota runs out, the review is skipped and the run continues. A feature film ≈ 27 translation + ≈ 27 review requests; on the Gallerist opening it fixed about 8 real errors in 150 lines.
- Requests are throttled to `GEMINI_RPM` (default 10/min, under the free-tier limit). 429/5xx errors are retried with backoff (server-suggested delay when given). Progress is saved to `<name>.si.partial.json` after every batch, so a run stopped by the daily quota resumes where it left off.

Model choice: `--model` > `TUNED_MODEL_NAME` > `GEMINI_MODEL` > the default ranked list `gemini-4-hydrogen, gemini-3.7-flash, gemini-3.8-flash, gemini-3.5-flash, gemini-3.6-flash` (8-film test chrF 40.1 / 39.6 / 39.1 / 39.0 / 37.8). Any of these settings may be a comma-separated list, best first; each model has its own free daily quota, so the run moves down the list as they run out. Output uses spoken spelling like popular Sri Lankan subtitlers (තියෙන්නෙ, කියල, ඕනා, තමා, මොනාද; ළ/ණ kept correct). Free-tier `gemini-3.5-flash` allows only about 20 requests a day (a film needs about 55 with the review pass). If that model's daily quota runs out or it isn't available to your key, the run switches to `GEMINI_FALLBACK_MODEL` (default `gemini-3.5-flash-lite`, larger free quota) and carries on. With extra keys in `GEMINI_API_KEYS` (from other Google Cloud projects; free quota is per project), the run first moves to the next key on the same model, and only drops to the fallback model when every key's quota is used up.

## Correction memory (learning from your fixes)

Every translation also writes `output_srt/<name>.si.machine.json` (what the machine produced). Fix lines in the `.si.srt` with any subtitle editor, then:

```bash
python main.py learn output_srt/<name>.si.srt
```

Changed lines (matched by start time) are stored in `data/corrections.jsonl` as English + wrong + right. When a later batch has similar English (TF-IDF similarity >= 0.35), up to 10 of them are shown to Gemini as "PAST MISTAKES ... never repeat", in both the translation and the review request. Garbled other-script text is never echoed back into the prompt. Keep `data/corrections.jsonl` under version control: it is the system's accumulated knowledge.

## Style study

`docs/STYLE_STUDY.md` measures how 1,000+ released Sri Lankan Sinhala subtitles are written (pronouns, register, genre differences, line length, common phrases) and tests prompt variants on held-out films. The translator's prompts follow its findings. Re-run an evaluation with `python scripts/study/evaluate.py <variant>`.

## Tests

```bash
pytest
```
