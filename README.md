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

Opens http://localhost:8501: upload an English `.srt`/`.ass`/`.ssa` (or pick one from `input_srt/`), choose the TMDB match from the search results (or skip), build and edit the movie brief (name spellings, how characters address each other, fixed terms), then translate with a live progress bar and newest lines shown as they arrive. Finished files are listed in the sidebar for download. An interrupted run shows **Resume**.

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
- Requests are throttled to `GEMINI_RPM` (default 10/min, under the free-tier limit). 429/5xx errors are retried with backoff (server-suggested delay when given). Progress is saved to `<name>.si.partial.json` after every batch, so a run stopped by the daily quota resumes where it left off.

Model choice: `--model` > `TUNED_MODEL_NAME` > `GEMINI_MODEL` > `gemini-3.5-flash-lite` (best free-tier quota: 15 req/min, 500/day).

## Style study

`docs/STYLE_STUDY.md` measures how 1,000+ released Sri Lankan Sinhala subtitles are written (pronouns, register, genre differences, line length, common phrases) and tests prompt variants on held-out films. The translator's prompts follow its findings. Re-run an evaluation with `python scripts/study/evaluate.py <variant>`.

## Tests

```bash
pytest
```
