# Sinhala Sub Translator

Translates English `.srt` subtitles into casual, spoken Sri Lankan Sinhala (කටවහර) with Gemini (`google-genai`), guided by examples retrieved from your own paired EN/SI subtitles.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then set GEMINI_API_KEY
```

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
python main.py translate --model gemini-2.5-pro --batch-size 40 --overwrite
```

Output goes to `output_srt/<name>.si.srt` (UTF-8).

How it works:
- Cues are cleaned; cues that are only sound effects are dropped and the file is renumbered.
- Lines go to Gemini in batches (default 30) with the previous 5 translated lines and next 3 English lines as context, so tone and pronouns stay consistent across batches.
- For each batch, the TF-IDF retriever pulls the most similar EN→SI pairs from `dataset.jsonl` as few-shot style examples.
- Output is forced to a JSON schema (`[{id, si}]`). Missing or non-Sinhala lines are re-requested; lines that still fail stay in English and are logged.
- 429/5xx errors are retried with backoff.

Model choice: `--model` > `TUNED_MODEL_NAME` > `GEMINI_MODEL` > `gemini-2.5-flash`.

## Tests

```bash
pytest
```
