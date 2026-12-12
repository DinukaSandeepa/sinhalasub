# How Sri Lankan subtitlers actually write: a corpus study

What 1,051 released Sinhala subtitle files say about natural Sinhala subtitles, and what changed in this translator because of it.

## Data

| Source | Size |
|---|---|
| Sinhala subtitles paired with timing-matched English subtitles (`data/raw_pairs`) | 1,058 pairs, 641 distinct films |
| Aligned line pairs (`data/dataset.jsonl`) | 888,619 |
| TMDB metadata (genre, year, original language) | 1,040 of 1,058 matched |
| Release sites (from credit lines) | baiscope 516, zoom 176, piratelk 48, cineru 46, other/none 270 |

Original language: English 662, Hindi 120, Telugu 73, Tamil 52, Malayalam 37, Korean 21, Japanese 15.
Decades: 2010s 639, 2020s 210, 2000s 137, 1990s 35.

Scripts: `scripts/tmdb_meta.py`, `scripts/study/corpus_style.py`, `scripts/study/evaluate.py`, `scripts/study/register.py`.

## Findings

### 1. Register: spoken, not written

Median spoken share is 99.4% (spoken markers such as නෑ, තියෙනවා, එකක් against written ones such as නැත, ඇත, වේ). Even the 10th percentile film is 94% spoken. Released Sinhala subtitles are කටවහර almost without exception.

### 2. "You", "I", "he/she" (median uses per 1,000 words)

| Form | Median | 90th pct | Reading |
|---|---|---|---|
| ඔයා | 31.3 | 48.4 | The default "you" |
| උඹ | 0.4 | 8.2 | Rare overall, heavy in a minority of films |
| ඔබ | 0.6 | 7.9 | Rare, formal |
| තමුසෙ / තෝ | 0.2 / 0.0 | 2.3 / 0.4 | Anger and insult only |
| මම / මං | 21.6 / 0.8 | 34.1 / 22.4 | Most use මම; some translators use මං throughout |
| එයා / ඔහු+ඇය | 9.3 / 1.4 | 18.9 / 13.7 | එයා is the modern norm |

### 3. Genre, origin and era change the register

Share of films that use උඹ heavily (more than 5 per 1,000 words):

| Animation | Family | Horror | Comedy | Action | Drama | Crime | Romance | War |
|---|---|---|---|---|---|---|---|---|
| 3% | 2% | 15% | 16% | 17% | 21% | 22% | 23% | 8% |

- **History and War** are the formal genres: median ඔබ 6.4 and ඔහු/ඇය 8.9 per 1,000 words, against 0.6 and 1.4 overall. ඔයා drops to 12.
- **Indian films** (Telugu, Tamil, Hindi) use සර් / මැඩම් 5–10 times more than English-language films: median 9.8, 10.5 and 6.3 against 1.1. They also use more මචං / බං (3–4 against 0) and run shorter (Tamil films 0.82 of the English length).
- **Era:** 2000s subtitles used ඔහු/ඇය (median 6.2) and little එයා (4.4). From the 2010s that flips: එයා 9.7, ඔහු/ඇය 1.2, falling to 0.65 in the 2020s. Modern style is එයා.

### 4. Form on screen

- About **23 characters per line** (10th–90th percentile 20–27) and **1.3 lines per cue**. Most cues are a single short line.
- The Sinhala is about the same length as the English (median 0.98 of the English characters).
- English loanwords are written in **Sinhala letters**. Latin letters make up only 0.1% of characters, so it's ෆෝන් එක, not "phone".

### 5. How common lines are rendered (each phrase seen in 60+ films)

| English | Usual Sinhala renderings |
|---|---|
| Come on | එන්න · කමෝන් · අයියෝ (depends on the scene) |
| No | නෑ · එපා · නැහැ |
| Okay | හරි · හොඳයි |
| Please | **අනේ** (pleading) · කරුණාකරලා · ප්ලීස් |
| Oh my God | දෙයියනේ · අනේ දෙයියනේ · අපොයි දෙවියනේ |
| Hey | හේයි · ඒයි |
| I don't know | මම දන්නේ නෑ · අනේ මන්දා |
| Of course | අනිවා · ඇත්ත වශයෙන්ම |
| Shit / Fuck! | මගුල · රෙද්ද · අපොයි (softened, never literal) |
| Son of a bitch | බැල්ලිගෙ පුතා |
| Tell me / Listen | කියන්න · කියපන් / අහන්න · අහපන් (rough form for rough speakers) |
| Thank you / Sorry | ස්තුතියි / සමාවෙන්න · සොරි |

Frequent human misspellings, which the prompt now steers away from: හොදයි for හොඳයි, එ්ක for ඒක. About 0.14% of human lines have a vowel sign with no consonant before it.

## Experiments

**Setup.**
- **Test set:** 8 held-out films, 40 consecutive dialogue lines each (320 lines), each with a human Sinhala reference. The films are 12 Strong, 28 Days Later, Alvin and the Chipmunks: The Road Chip, American Psycho, Avengers: Infinity War, Batman Begins, Baywatch and Before Sunrise.
- **No leakage:** each test film's own lines, and every other release of the same TMDB film, are kept out of the retrieved examples.
- **Brief:** every variant uses the same movie brief for each film.

**Metrics.**
- **chrF** against the single human reference.
- **Register distance:** for each film, how far the counts of ඔයා, උඹ, තමුසෙ/තෝ, ඔබ, rough commands and written forms are from the human's.
- **Defect counts:** foreign script and malformed Sinhala.
- Plus line-by-line reading.

| Variant | Model | chrF | Register distance (lower is better) | උඹ (human 13) | Rough commands (human 2) | Defects |
|---|---|---|---|---|---|---|
| base (old prompt) | 3.5 Flash Lite | 37.0 | 70 | 25 | 10 | 2 foreign |
| style guide v1 | 3.5 Flash Lite | 36.5 | 39 | 11 | 1 | 1 broken |
| + phrase hints | 3.5 Flash Lite | 36.2 | 41 | 12 | 8 | 1 foreign |
| + genre-matched examples | 3.5 Flash Lite | 36.6 | 57 | 7 | 5 | 0 |
| phrase hints only | 3.5 Flash Lite | 36.1 | 52 | 16 | 7 | 2 foreign |
| **style guide v2** | 3.5 Flash Lite | **37.6** | **41** | 12 | 5 | **0** |
| v2 + run-on marking | 3.5 Flash Lite | 37.1 | 55 | 4 | 4 | 1 |
| **v2 + run-on marking** | **3.5 Flash** | **39.0** | 52 | 16 | 13 | 0 |

**What the numbers and the reading say.**
- **The old prompt over-uses rough speech:** about twice the human's උඹ and 5 times the rough commands. For example, Peter Parker calls Tony Stark උඹ, and a soldier says ඉඳපන්. Style guide v2 brings this close to the human and removes the defects.
- **Phrase hints and genre-matched examples made things worse in every run.** Hints push the model toward the stock rendering even where the scene needs another; the human ones vary by context. Neither is used.
- **chrF differences under about 1 point are noise:** one human reference, and many valid translations.
- **Gemini 3.5 Flash is the biggest single gain** (+1.4 chrF over Flash Lite), and the reading backs it up:
  - "I'm broke" becomes අතේ සතේ නෑ;
  - "So long" becomes එහෙනම් ගිහින් එන්නම්;
  - "Oh, shit" becomes just අපොයි;
  - in 12 Strong, the sentence split across two subtitles stays in order.

  Its weakness is too many rough commands.
- **The timing problem.** Sinhala puts the verb last, so when one English sentence runs across two cues, the model tends to swap the two halves. That puts text on screen at the wrong time. Flash Lite ignores both the rule and the run-on marking; 3.5 Flash follows them.

## Changes made to the translator

1. **System prompt rewritten from these measurements:**
   - ඔයා as default, with exact conditions for උඹ, තමුසෙ/තෝ and ඔබ;
   - එයා instead of ඔහු/ඇය;
   - match the register of the English and never raise it;
   - match swearing intensity, never add it;
   - titles stay titles (ජෙනරාල්, not සර්);
   - loanwords in Sinhala letters;
   - about 23 characters per line;
   - a timing rule for sentences split across cues.
2. **Brief prompt:** default ඔයා, plus the per-genre and per-origin norms from finding 3.
3. **Run-on cues are marked** `"continues": true` in the batch the model sees.
4. **Validation now also rejects malformed Sinhala** (a vowel sign with no consonant before it, as in `බයි!ෝ` or `එ්ක`), and those lines are requested again.
5. **Network drops are retried** instead of crashing a run.

## Round 2: comparing with a human subtitle, humanizing, a local model

### Avengers: Endgame Encore vs a human translation
- **Setup:** the full film (2,400 lines) translated with the review pass, with both human Endgame translations in the dataset hidden from the examples. Lines were aligned to a human Sinhala subtitle by timing (2,361 pairs).
- **Score:** chrF 37.0, in line with the 8-film test.
- **Where the human differs** (per 1,000 lines, Gemini vs human): ඔයා 154 vs 80, එයා 63 vs 34, ඌ/මූ 1 vs 11, උඹ 7 vs 13, `-පන්` commands 1 vs 5, 28 vs 22 characters per line. The human drops pronouns Sinhala leaves implicit, calls the villain ඌ, and uses one fixed word for the Infinity Stones (පාෂාණ).
- **The human isn't always better:** three spot-checked lines had wrong or missing meaning in the human version and correct meaning in Gemini's.

### Word-level gaps (Endgame + 8-film test + the 888k-line corpus)
- **Translationese fillers:** Gemini used emphatic නම් 115 times vs 41, හේයි 32 vs 12, and over-used ඇත්තටම / හරියටම / ඔයාට.
- **Spelling is a translator style, not a norm.** Across 694 films, about 30% use spoken endings (තියෙන්නෙ, කියන්නෙ, කියල, තමා, මොනාද); the rest write standard forms. Some colloquial forms are the majority everywhere: නෑ 66% over නැහැ, ඕන 62% over ඕනේ, ඉතින් 82% over ඉතිං. Misspellings such as පුලුවන් (for පුළුවන්) are common but are not copied.

### Prompt experiments (8-film test, 320 lines)
Two runs of the same prompt scored 38.1 and 36.8, so chrF moves about ±1.3 on its own here; variants were also judged by word counts against the human.

| Variant | Model | chrF | ඔයා (human 44) | filler නම් (human 5) | ඕනේ (human 1) | chars/line (human 37.9) |
|---|---|---|---|---|---|---|
| previous prompt | Flash Lite | 37.3 | 65 | | | 36.5 |
| + pronoun, villain, "condense" rules | Flash Lite | 35.8 | 58 | | | 32.0 |
| + pronoun & villain rules (kept) | Flash Lite | 38.1 | 65 | 19 | 17 | 36.3 |
| + humanize rules | Flash Lite | 36.4 | 60 | 15 | 13 | 35.9 |
| + humanize rules | **3.5 Flash** | **39.0** | **46** | **8** | **4** | 36.0 |

- **"Condense" backfired:** the Endgame translator writes unusually short lines; in the test set human lines are as long as Gemini's, so cutting lost content.
- **3.5 Flash with the humanize rules is closest to the human** on every count and scores best; it also fixed meaning errors (e.g. "pillow" had become පිස්තෝලේ "pistol").
- **Spoken spelling** brought the ending mix to `-න්නෙ` 29 / `-න්නේ` 26 (human 22 / 37).

### Local model (paused)
Gemma 3 4B, 4-bit, LoRA-trained with MLX on an M4 (16 GB) on 40k filtered pairs (eval films and Endgame held out): untrained chrF **14.3** (81/320 lines with Korean/Tamil letters, romanised Sinhala in brackets), after 1,000 steps **22.8** (script and register fixed, frequent meaning errors), Gemini **38–39**. Training ran at ~35 tokens/s (~7 hours for 10k steps), so it was paused until better hardware. Scripts: `scripts/study/build_sft.py`, `scripts/study/local_eval.py`.

### Changes from round 2
- Prompt: drop pronouns Sinhala leaves implicit; ඌ/මූ for despised villains; avoid filler words; prefer the majority spoken forms; spoken spelling with correct ළ/ණ; reuse the brief's terms.
- Default model `gemini-3.5-flash`; on daily quota the run moves to the next key in `GEMINI_API_KEYS`, then to Flash Lite.
- Review pass (second request per batch fixing meaning/register/timing), split-sentence spill detector, English-letters-in-word check, `<br>` fix, last try on the other model for lines that keep failing.
- Brief consistency: vowel-sign name respelling (Endgame name misses 15 → 1) and fixed-term re-asks.
- Correction memory: hand fixes (CLI `learn` or the UI's Review & teach) are shown to Gemini as past mistakes on similar lines.

## Recommendations

- **`gemini-3.5-flash` is now the default.** Its free tier is only about 20 requests a day per project, so most of a film may run on Flash Lite after the automatic switch. Extra keys from other projects (`GEMINI_API_KEYS`) or billing keep a whole film on Flash.
- **To test a prompt change,** add a variant to `data/study/variants.json` and run `python scripts/study/evaluate.py <variant>`. It costs about 8 requests and caches its results, then compare with `python scripts/study/register.py <variants...>`.

## Limits

- One human reference per line, so chrF can't separate small differences. The register metric only counts address forms.
- 320 test lines in 8 films. The genre findings come from the corpus, but their effect on translations wasn't tested separately.
- TMDB matching by filename makes mistakes. For example, a Hindi "Alone (2015)" matched *Home Alone*, so a few genre labels are wrong.
- Some aligned pairs are wrong despite matching timing (e.g. "Get started" paired with "දණහිස ළඟින් කපනවා", "cutting at the knee"). This only matters for retrieved examples.
