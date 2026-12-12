"""Gemini SRT translation pipeline: movie brief (TMDB + script analysis), batching, context overlap,
RAG few-shot examples and JSON schema output."""
import json
import logging
import os
import re
import time
from pathlib import Path

from google import genai
from google.genai import errors, types
from pydantic import BaseModel
from tqdm import tqdm

from .movie_context import TMDB
from .corrections import DEFAULT_STORE
from .rag_retriever import Retriever
from .utils import foreign_script, load_clean_srt, validate_translations

log = logging.getLogger(__name__)

# best first; each has its own free daily quota (~20/key), and the run moves down the list as they run out.
# 8-film test chrF: 4-hydrogen 40.1, 3.7-flash 39.6, 3.8-flash 39.1, 3.5-flash 39.0, 3.6-flash 37.8
DEFAULT_MODEL = "gemini-4-hydrogen,gemini-3.7-flash,gemini-3.8-flash,gemini-3.5-flash,gemini-3.6-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"  # bigger free quota; used when the main model's daily quota runs out

SYSTEM_PROMPT = """You translate English movie subtitles into natural, casual, spoken Sri Lankan Sinhala (කටවහර / කතා කරන භාෂාව), the way people actually talk in Sri Lanka.

Rules (measured from ~1,000 released Sri Lankan Sinhala subtitles; see docs/STYLE_STUDY.md):
- Spoken Sinhala only: නෑ, තියෙනවා, ඉන්නවා, පුළුවන්, බෑ, ඕන. Never written forms (නැත, ඇත, වේ, නොවේ, කරමි, වූයේ, යුතුය, කුමක්, කරනු ලැබේ).
- "You": default ඔයා (by far the most common). උඹ only between close friends joking roughly, gangsters, or a hostile confrontation; never from a younger person to an elder or a junior to a boss (use ඔයා / සර් there). තමුසෙ / තෝ only in open anger or insult. ඔබ only for very formal speech (officials, announcements, prayers) and period/royal settings.
- "I": මම. "He/she": එයා, not ඔහු / ඇය (rude: ඌ / එකා).
- Drop pronouns the way Sinhala speakers do: leave out "you", "I", "he", "she" whenever the verb or context makes it clear ("Do you want to know?" -> දැනගන්න ඕනද?, "I saw it coming" -> මේක වෙනවා දැක්කා). Human subtitles use ඔයා / එයා about half as often as a word-for-word translation.
- Villains and enemies the speakers hate or despise (a mass murderer, a monster, a hated rival) are ඌ / මූ / උගේ / ඌව when talked about, not එයා: "Where is he now?" (about the villain) -> කෝ ඌ දැන්?
- Match the register of the English, don't raise it: neutral English -> neutral spoken Sinhala. Rough imperatives (වරෙන්, පලයන්, ඉඳපන්, කියපන්) and slang (සෙට් එක, මචං) ONLY when the English itself is rough/slangy or the brief says that speaker talks that way. Soldiers, police, doctors and officials at work speak plainly.
- Match swearing intensity, never add it: "Oh, shit" -> අපොයි / අයියෝ; "Damn it" -> මොන මගුලක්ද / ජරාව; strong "fuck" -> රෙද්ද / මගුල. Don't translate obscenities literally.
- Translate meaning, not words. Adapt idioms and jokes to natural Sri Lankan equivalents (I'm broke -> අතේ සතේ නෑ). Say it the way a person would, not clause by clause: "I had a vision. I didn't wanna believe it." -> මම දැක්කට විශ්වාස කරන්න හිතුවෙ නෑ.
- Avoid translationese fillers: don't render every "hey" as හේයි, every "actually"/"really" as ඇත්තටම, every "exactly" as හරියටම, or every "just"/"you know" literally, and don't add an emphatic නම් to every sentence. Human subtitles use these about a third as often; drop them unless they carry meaning.
- Most common spoken forms: නෑ (not නැහැ), ඕන (not ඕනේ), ඉතින් (not ඉතිං), නෙවෙයි, විදියට. Use the brief's fixed terms every time instead of a fresh literal word.
- Names of people, places, teams and brands: transliterate by sound, never translate their meaning ("Hope" the person is හෝප්, not බලාපොරොත්තුව). Ranks and titles stay titles: General -> ජෙනරාල්, Captain -> කපිතාන්, Doctor -> ඩොක්ටර්; සර් only where the English says "sir". When a MOVIE BRIEF is given, use its name spellings and address forms exactly.
- English words Sri Lankans use are written in Sinhala letters (ෆෝන් එක, කාර් එක, ඕකේ, සොරි); Latin letters only for codes and acronyms (FBI, 47-B).
- Short and readable: real subtitles average ~23 characters per line and the same total length as the English; most cues are one line, never more than 2 (break with "\\n"). Keep a leading "- " for dialogue lines between two speakers.
- Spell endings the way they are spoken, like popular Sri Lankan subtitlers: short final vowel in තියෙන්නෙ, කියන්නෙ, වෙන්නෙ, යන්නෙ, ඉන්නෙ, කරන්නෙ, දන්නෙ, හිටියෙ, කිව්වෙ; ඕන / ඕනා, තමා (for තමයි), මොනාද (for මොනවද), මොනා (for මොනවා), කියල (for කියලා), නැත්තම් (for නැත්නම්), ඉතින්.
- Otherwise correct spelling: keep ළ / ණ where they belong (පුළුවන්, කළා, වුණා), හොඳයි, ස්තුතියි, සමාවෙන්න; every vowel sign follows a consonant.
- Translate every id exactly once. Never merge, split, skip or reorder ids. Do not add notes.
- Each id is shown on screen at its own time. "continues": true means the English sentence goes on in the next id: translate only this id's own words in it (split the Sinhala sentence at a natural point, e.g. end with "...කලින්," / "...නිසා,") and never move words between ids.
- Lines marked CONTEXT are for understanding only: do not output them.
- "speaker" (when given) is who says the line, taken from the English subtitle file ("Polina / Kiki" = first and second dialogue line, "?" = unknown). Use it with the brief's relationships to choose how they address and talk to others. Never write the speaker name into the translation."""


MISTAKE_MIN_SCORE = 0.35  # TF-IDF similarity for a past correction to be shown

REVIEW_PROMPT = """REVIEW the draft Sinhala ("si") of these subtitle lines like a strict Sri Lankan subtitle editor. Change a line ONLY if it has a real problem:
- wrong meaning: wrong word sense (e.g. "parties" as political parties පක්ෂ instead of පාටි), wrong subject or pronoun ("she" written as "it"), meaning lost or added, an idiom translated word for word
- a dictionary word where Sri Lankans would say something else (e.g. "a serious gallery" as බරපතළ ගැලරියක්)
- rough forms (ඉඳපන්, කියපන්, අහපන් and every other -පන් command, උඹ, තෝ) when the English is not rough or the brief says these speakers use ඔයා: replace them with the plain form (ඉන්න, කියන්න, අහන්න), never with another -පන් form. Someone talking to their boss or an elder never uses them
- words moved into a neighbouring id: each id is shown on screen at its own time; when a sentence runs across ids ("continues": true), each id must carry only its own part
Keep the "-" dialogue dashes exactly as in the draft. Never add meaning that is not in the English. Leave every other line out. Return a JSON array of {id, si} with ONLY the corrected lines, or [] if nothing needs fixing."""

BRIEF_PROMPT = """You prepare a translation brief for translating this movie/show's English subtitles into casual spoken Sri Lankan Sinhala.
Use the TMDB info (if any) and the full dialogue below.

Return:
- setting: 1-2 sentences: era, place, who the main characters are, what happens (English).
- tone: how characters should sound in Sinhala given genre and era (e.g. "street slang between gang members", "gentle and simple for kids", "period drama, slightly formal").
- names: EVERY person, nickname, pet, place, team, organisation and brand name spoken in the dialogue, plus main TMDB characters. si = Sinhala transliteration by sound (never by meaning). One entry per spelling used in dialogue.
- relationships: for the main recurring pairs, how A addresses B and which Sinhala register to use, e.g. {"between": "Walter -> Jesse", "address": "උඹ, rough mentor tone"}. Default is ඔයා. Use උඹ/බං/මචං only for close rough friends, gangsters or hostility, ඔබ or ඔයා + සර්/මැඩම් for formal, තෝ/තමුසේ for open hostility.
  What released Sri Lankan subtitles do by genre: Animation/Family almost never use උඹ (keep it gentle); Crime/Thriller/Romance use උඹ only among close friends or enemies; History/War and period films are more formal (ඔබ for royalty and officers, ඔහු/ඇය acceptable); Indian films (Hindi/Tamil/Telugu/Malayalam) use සර් / මැඩම් a lot and මචං / බං between friends.
- terms: recurring special words that need one fixed translation (ranks, made-up tech, slang), en -> si. Use the Sinhala word Sri Lankan subtitles already use for it (e.g. Infinity Stones -> පාෂාණ), and add a separate entry for each short form the characters actually say ("the stones" -> පාෂාණ) so it stays consistent."""


class Line(BaseModel):
    id: int
    si: str


class Pair(BaseModel):
    en: str
    si: str


class Relation(BaseModel):
    between: str
    address: str


class Brief(BaseModel):
    setting: str
    tone: str
    names: list[Pair]
    relationships: list[Relation]
    terms: list[Pair]


class Translator:
    def __init__(self, api_key: str | None = None, model: str | None = None,
                 dataset_path: Path = Path("data/dataset.jsonl"), batch_size: int = 50,
                 context_before: int = 15, context_after: int = 3, temperature: float = 0.4,
                 max_retries: int = 8, tmdb: TMDB | None = None, review: bool = True,
                 corrections_path: Path = DEFAULT_STORE):
        # GEMINI_API_KEY plus optional extra keys in GEMINI_API_KEYS (comma-separated), used in turn
        keys = [api_key] if api_key else [os.getenv("GEMINI_API_KEY", "")] + os.getenv("GEMINI_API_KEYS", "").split(",")
        keys = list(dict.fromkeys(k.strip() for k in keys if k and k.strip()))
        if not keys:
            raise RuntimeError("GEMINI_API_KEY is not set (see .env.example)")
        self.clients = [genai.Client(api_key=k) for k in keys]
        self.client = self.clients[0]
        self._exhausted: set[tuple[int, str]] = set()  # (key index, model) whose daily quota is used up
        chain = model or os.getenv("TUNED_MODEL_NAME") or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
        self.models = [m.strip() for m in chain.split(",") if m.strip()]  # GEMINI_MODEL may be a ranked list
        self.model = self.models[0]
        self.fallback_model = os.getenv("GEMINI_FALLBACK_MODEL", FALLBACK_MODEL)
        # the review pass reviews well on Flash Lite (6-film test), which keeps Flash's small quota for translating
        self.review_model = os.getenv("GEMINI_REVIEW_MODEL", FALLBACK_MODEL)
        # the brief reads the whole script (~20k tokens); a thinking model like Hydrogen takes minutes for it,
        # Flash Lite seconds, and summarising names/tone/terms doesn't need the strongest model
        self.brief_model = os.getenv("GEMINI_BRIEF_MODEL", FALLBACK_MODEL)
        self.retriever = Retriever(dataset_path)
        self.batch_size = batch_size
        self.context_before = context_before
        self.context_after = context_after
        self.temperature = temperature
        self.max_retries = max_retries
        # free tier allows ~15 requests/min; stay under it unless GEMINI_RPM says otherwise
        self.min_interval = 60 / float(os.getenv("GEMINI_RPM", "10"))
        self._last_call = 0.0
        self.tmdb = tmdb or TMDB()
        self.system = SYSTEM_PROMPT
        self.review = review  # second Gemini pass per batch that fixes wrong meaning / register / timing
        self.brief: dict | None = None
        self.corrections_path = corrections_path
        self.corrections = Retriever(corrections_path)  # reloaded per file, so new fixes count right away
        log.info("Model: %s | RAG examples: %d", self.model, len(self.retriever))

    def spoken_sources(self) -> set[str]:
        """Films in the dataset whose translators write spoken spelling (>= 60% of තියෙන්නෙ / කියල / තමා / මොනාද /
        ඕනා vs their standard forms, with at least 20 such words): about 150 of ~900 films."""
        if not hasattr(self, "_spoken"):
            counts: dict[str, list[int]] = {}
            for p in self.retriever.pairs:
                c = counts.setdefault(p["source"], [0, 0])
                c[0] += len(_SPOKEN.findall(p["output"]))
                c[1] += len(_STANDARD.findall(p["output"]))
            self._spoken = {s for s, (sp, st) in counts.items() if sp + st >= 20 and sp / (sp + st) >= 0.6}
        return self._spoken

    # ---- prompt -----------------------------------------------------------------
    def _build_prompt(self, batch: list[tuple[int, str]], before: list[tuple[str, str]],
                      after: list[str], examples: bool = True) -> str:
        parts = []
        if examples:
            # examples only from films written in spoken spelling, matching the prompt's spelling rule
            # (9-film test: spoken endings 35% -> 49%, human 56%; chrF unchanged)
            spoken = self.spoken_sources()
            examples = [h for h in self.retriever.search([t for _, t in batch], max_total=200)
                        if not spoken or h["source"] in spoken][:30]
        else:
            examples = []
        if examples:
            parts.append("Reference translations from real Sri Lankan subtitles (follow this style):")
            parts += [f"EN: {e['text_input']}\nSI: {e['output']}" for e in examples]
        parts += self._mistakes(batch)
        if before:
            parts.append("\nCONTEXT (previous lines, already translated):")
            parts += [f"EN: {en}\nSI: {si}" for en, si in before]
        parts.append("\nTRANSLATE these lines. Return a JSON array of {id, si}:")
        # mark sentences that run on into the next cue: Sinhala verb-final order tempts the model to swap them
        spk = getattr(self, "speakers", {})
        parts.append(json.dumps([{"id": i, "en": t, **({"speaker": spk[i]} if spk.get(i) else {}),
                                  **({"continues": True} if _runs_on(t) else {})}
                                 for i, t in batch], ensure_ascii=False))
        if after:
            parts.append("\nCONTEXT (next lines, do not translate):")
            parts += [f"EN: {t}" for t in after]
        return "\n".join(parts)

    def _mistakes(self, batch) -> list[str]:
        """Human corrections of earlier output on similar English lines (see src/corrections.py)."""
        hits = self.corrections.search([t for _, t in batch], k_per_query=1, max_total=10, min_score=MISTAKE_MIN_SCORE)
        if not hits:
            return []
        out = ["PAST MISTAKES on similar lines, corrected by a human editor. Never repeat these mistakes:"]
        for h in hits:
            wrong = h.get("wrong", "")
            # don't echo garbled other-script text back into the prompt: it invites the same drift
            show_wrong = wrong and not validate_translations([0], {0: wrong})
            out.append(f"EN: {h['text_input']}" + (f"\nWRONG: {wrong}" if show_wrong else "") + f"\nRIGHT: {h['output']}")
        return out

    # ---- API call -----------------------------------------------------------------
    def _generate(self, prompt: str, schema, system: str, model: str | None = None,
                  temperature: float | None = None):
        """One structured Gemini call with retries; returns the parsed object or None."""
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature if temperature is None else temperature,
            response_mime_type="application/json",
            response_schema=schema,
        )
        for attempt in range(self.max_retries + 1):
            time.sleep(max(0.0, self._last_call + self.min_interval - time.monotonic()))
            self._last_call = time.monotonic()
            try:
                resp = self.client.models.generate_content(model=model or self.model, contents=prompt,
                                                           config=config)
                if resp.parsed is not None:
                    return resp.parsed
                raw = json.loads(resp.text or "null")  # schema parse failed; validate raw JSON
                if schema is Brief:
                    return Brief(**raw)
                return [Line(**x) for x in raw]
            except errors.APIError as e:
                retryable = e.code in (429, 500, 502, 503, 504)
                daily = e.code == 429 and "PerDay" in str(e)
                if daily or e.code == 404:
                    nxt = self._reroute(model or self.model, quota=daily)
                    if nxt:
                        model = nxt
                        continue
                if daily:
                    raise RuntimeError("Gemini daily request quota used up; rerun tomorrow "
                                       "(finished batches are kept) or enable billing") from e
                if not retryable or attempt == self.max_retries:
                    raise
                hint = re.search(r"retryDelay['\"]?:\s*['\"](\d+)", str(e))  # server-suggested wait
                wait = int(hint.group(1)) + 1 if hint else min(120, 2 ** attempt * 10)
                log.warning("API error %s, retry in %ss", e.code, wait)
                time.sleep(wait)
            except (ValueError, TypeError, json.JSONDecodeError) as e:
                if attempt == self.max_retries:
                    log.error("Unparseable response: %s", e)
                    return None
                log.warning("Bad JSON response, retrying")
            except Exception as e:
                # dropped connections / timeouts from the SDK's HTTP layer (httpx, httpcore, sockets)
                transient = isinstance(e, (ConnectionError, TimeoutError)) or \
                    type(e).__module__.split(".")[0] in ("httpx", "httpx2", "httpcore", "requests")
                if not transient or attempt == self.max_retries:
                    raise
                wait = min(120, 2 ** attempt * 10)
                log.warning("Network error (%s), retry in %ss", type(e).__name__, wait)
                time.sleep(wait)
        return None

    def _reroute(self, model: str, quota: bool) -> str | None:
        """After a daily-quota (or unknown-model) error: the same model on the next key with quota left, then the
        next models in the ranked list (any key), then the fallback model. Switches self.client/self.model."""
        k = self.clients.index(self.client)
        self._exhausted.add((k, model))
        if not quota:  # unknown model: no key will have it
            self._exhausted.update((j, model) for j in range(len(self.clients)))
        later = self.models[self.models.index(model) + 1:] if model in self.models else []
        candidates = list(dict.fromkeys(([model] if quota else []) + later +
                                        ([self.fallback_model] if self.fallback_model else [])))
        for m in candidates:
            for j in range(len(self.clients)):
                if (j, m) not in self._exhausted:
                    log.warning("key %d/%d: %s %s; continuing with key %d/%d on %s", k + 1, len(self.clients), model,
                                "daily quota used up" if quota else "not available", j + 1, len(self.clients), m)
                    self.client, self.model = self.clients[j], m
                    return m
        return None

    def _call(self, prompt: str, temperature: float | None = None, model: str | None = None) -> dict[int, str]:
        lines = self._generate(prompt, list[Line], self.system, model=model, temperature=temperature) or []
        # the model sometimes writes an HTML <br> instead of the requested "\\n"
        return {ln.id: re.sub(r"\s*<br\s*/?>\s*", "\n", ln.si.replace("\\n", "\n"), flags=re.I).strip()
                for ln in lines}

    # ---- movie brief --------------------------------------------------------------
    def _make_brief(self, subs, info: dict | None) -> dict | None:
        script = "\n".join(s.text.replace("\n", " ") for s in subs)[:150_000]  # ~40k tokens max
        prompt = (f"TMDB INFO:\n{json.dumps(info, ensure_ascii=False, indent=1) if info else 'not available'}"
                  f"\n\nFULL ENGLISH DIALOGUE:\n{script}")
        model = self.brief_model or (self.model if not self.model.startswith("tunedModels/") else
                                     (os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).split(",")[0].strip())
        saved = self.client, self.model  # a quota switch while building the brief must not change the translator's model
        try:
            brief = self._generate(prompt, Brief, BRIEF_PROMPT, model=model)
        finally:
            self.client, self.model = saved
        if not brief:
            return None
        b = brief.model_dump()
        # drop entries where the model mixed in another script, so they can't spread into every batch
        for key, field in (("names", "si"), ("terms", "si"), ("relationships", "address")):
            bad = [x for x in b[key] if foreign_script(x[field])]
            if bad:
                log.warning("Brief: dropped %d %s with non-Sinhala script: %s", len(bad), key, bad)
                b[key] = [x for x in b[key] if x not in bad]
        return {"tmdb": info, **b}

    def load_brief(self, in_path: Path, brief_path: Path, subs, tmdb_override: str | None) -> dict | None:
        """Reuse an existing (possibly hand-edited) brief, else build one and save it."""
        if brief_path.exists():
            log.info("Using existing brief %s", brief_path)
            return json.loads(brief_path.read_text(encoding="utf-8"))
        info = self.tmdb.lookup(in_path.stem, tmdb_override)
        if info:
            log.info("TMDB: %s (%s) %s", info["title"], info["year"], ", ".join(info["genres"]))
        brief = self._make_brief(subs, info)
        if brief:
            brief_path.parent.mkdir(parents=True, exist_ok=True)
            brief_path.write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8")
            log.info("Brief: %d names, %d relationships -> %s", len(brief["names"]),
                     len(brief["relationships"]), brief_path)
        return brief

    def _translate_batch(self, batch, before, after) -> dict[int, str]:
        ids = [i for i, _ in batch]
        result = {i: s for i, s in self._call(self._build_prompt(batch, before, after)).items() if i in ids}
        # re-ask only for bad ids, showing the model its mistake; temperature 0 makes a repeat less likely
        for _ in range(3):
            missing = validate_translations(ids, result)
            spill = _spilled(batch, result) - set(missing)
            terms = {i: m for i, t in batch if i in result and i not in missing and i not in spill
                     and (m := _missing_terms(t, result[i], (self.brief or {}).get("terms")))}
            if not missing and not spill and not terms:
                break
            log.warning("Re-translating %d lines (%d invalid, %d with words moved across a split sentence, "
                        "%d without the brief's fixed terms)", len(missing) + len(spill) + len(terms),
                        len(missing), len(spill), len(terms))
            sub = [(i, t) for i, t in batch if i in missing or i in spill or i in terms]
            # long example-heavy prompts make flash-lite drift into other Indic scripts; retry without them
            prompt = self._build_prompt(sub, before, after, examples=False)
            bad = [f"id {i}: {result[i]}" for i in missing if result.get(i)]
            if bad:
                prompt += ("\n\nYOUR PREVIOUS ANSWER WAS REJECTED: it mixed in letters from other scripts "
                           "(Tamil, Kannada, Malayalam, Telugu, Korean, ...) or English letters glued to a Sinhala word. "
                           "Write ONLY Sinhala letters "
                           "(plus English for brand names). Rejected:\n" + "\n".join(bad))
            if spill:
                prompt += ("\n\nYOUR PREVIOUS ANSWER MOVED WORDS BETWEEN SUBTITLES: these English sentences run "
                           "across two ids, and your Sinhala put part of one id's meaning into the other. Each id is "
                           "shown on screen at its own time; keep each id's own words in that id. Rejected:\n" +
                           "\n".join(f"id {i}: EN {dict(batch)[i]!r} -> SI {result[i]!r}" for i in sorted(spill)))
            if terms:
                prompt += ("\n\nYOUR PREVIOUS ANSWER DID NOT USE THE MOVIE'S FIXED TERMS. Use exactly these "
                           "Sinhala words:\n" + "\n".join(
                               f"id {i}: " + "; ".join(f"{t['en']} = {t['si']}" for t in ts) + f" (you wrote {result[i]!r})"
                               for i, ts in terms.items()))
            result.update({i: s for i, s in self._call(prompt, temperature=0).items()
                           if i in missing or i in spill or i in terms})
        result.update(self._last_try(batch, before, after, result))
        if self.review:
            result.update(self._review(batch, before, result))
        names, en, spk = (self.brief or {}).get("names"), dict(batch), getattr(self, "speakers", {})
        return {i: _tone_down(en[i], _fix_names(en[i], _drop_speaker_label(s, spk.get(i, "")), names))
                for i, s in result.items()}

    def _last_try(self, batch, before, after, result: dict[int, str]) -> dict[int, str]:
        """Lines one model keeps getting wrong (e.g. Flash Lite slipping into Tamil letters) get one try on the
        other model; only valid answers are kept."""
        missing = validate_translations([i for i, _ in batch], result)
        strong = self.models + [(os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).split(",")[0].strip()]
        alt = self.fallback_model if self.model != self.fallback_model else \
            next((m for m in strong if m != self.model), None)
        if not missing or not alt or alt == self.model:
            return {}
        log.warning("Last try for %d lines on %s", len(missing), alt)
        saved = self.client, self.model  # a quota error here must not switch the whole run
        try:
            out = self._call(self._build_prompt([(i, t) for i, t in batch if i in missing], before, after,
                                                examples=False), temperature=0, model=alt)
        except RuntimeError as e:
            log.warning("Last try failed: %s", e)
            out = {}
        finally:
            self.client, self.model = saved
        return {i: s for i, s in out.items() if i in missing and not validate_translations([i], {i: s})}

    def _review(self, batch, before, result: dict[int, str]) -> dict[int, str]:
        """Second pass: Gemini re-reads EN + draft SI and returns only lines it corrects."""
        spk = getattr(self, "speakers", {})
        items = [{"id": i, "en": t, **({"speaker": spk[i]} if spk.get(i) else {}), "si": result[i],
                  **({"continues": True} if _runs_on(t) else {})}
                 for i, t in batch if i in result]
        if not items:
            return {}
        ctx = "".join(f"EN: {en}\nSI: {si}\n" for en, si in before)
        prompt = "\n".join(self._mistakes(batch)) + "\n" + \
            (f"CONTEXT (previous lines):\n{ctx}\n" if ctx else "") + REVIEW_PROMPT + "\n" + \
            json.dumps(items, ensure_ascii=False)
        saved = self.client, self.model  # running out of review quota must not switch or stop the translation
        try:
            out = self._call(prompt, temperature=0.2, model=self.review_model or None)
        except RuntimeError as e:
            log.warning("Review skipped: %s", e)
            out = {}
        finally:
            self.client, self.model = saved
        fixes = {i: s for i, s in out.items()
                 if i in result and s != result[i] and not validate_translations([i], {i: s})
                 and _dashes(s) == _dashes(result[i])}  # a dash marks a speaker change; the review must not move them
        # a fix must not create a new timing spill
        before_spill = _spilled(batch, result)
        new_spill = _spilled(batch, {**result, **fixes}) - before_spill
        fixes = {i: s for i, s in fixes.items() if i not in new_spill}
        for i, s in fixes.items():
            log.debug("review id %d: %r -> %r", i, result[i], s)
        if fixes:
            log.info("Review fixed %d of %d lines", len(fixes), len(items))
        return fixes

    # ---- public -------------------------------------------------------------------
    def translate_file(self, in_path: Path, out_path: Path, tmdb_override: str | None = None,
                       use_brief: bool = True, on_progress=None) -> Path:
        """on_progress(done, total, [(en, si), ...]) is called after every batch (for UIs)."""
        subs = load_clean_srt(in_path)
        if not subs:
            raise ValueError(f"No dialogue found in {in_path}")
        self.corrections = Retriever(self.corrections_path)
        brief = self.load_brief(in_path, out_path.with_suffix(".brief.json"), subs, tmdb_override) \
            if use_brief else None
        self.brief = brief
        self.system = SYSTEM_PROMPT + ("\n\n" + render_brief(brief) if brief else "")
        lines = [(s.index, s.text) for s in subs]
        self.speakers = {s.index: getattr(s, "speaker", "") for s in subs}  # SDH speaker tags, shown as hints
        # progress file lets an interrupted run (quota, network) resume without re-paying for done batches
        partial = out_path.with_suffix(".partial.json")
        translated: dict[int, str] = {}
        if partial.exists():
            translated = {int(k): v for k, v in json.loads(partial.read_text(encoding="utf-8")).items()}
            log.info("Resuming: %d lines already translated", len(translated))

        for start in tqdm(range(0, len(lines), self.batch_size), desc=in_path.name, unit="batch"):
            todo = set(validate_translations([i for i, _ in lines[start:start + self.batch_size]], translated))
            if not todo:
                continue  # done in an earlier run
            batch = [(i, t) for i, t in lines[start:start + self.batch_size] if i in todo]
            before = [(t, translated[i]) for i, t in lines[max(0, start - self.context_before):start]
                      if i in translated]
            after = [t for _, t in lines[start + self.batch_size:start + self.batch_size + self.context_after]]
            new = self._translate_batch(batch, before, after)
            translated.update(new)
            partial.write_text(json.dumps(translated, ensure_ascii=False), encoding="utf-8")
            if on_progress:
                on_progress(len(translated), len(lines), [(t, new[i]) for i, t in batch if i in new])

        failed = validate_translations([i for i, _ in lines], translated)
        if failed:
            log.warning("%d lines left in English (ids: %s)", len(failed), failed[:20])
        for s in subs:
            if s.index not in failed:
                s.text = translated[s.index]

        out_path.parent.mkdir(parents=True, exist_ok=True)
        subs.save(str(out_path), encoding="utf-8")
        # what the machine wrote, so `main.py learn` can diff a hand-edited copy against it
        en = dict(lines)
        out_path.with_suffix(".machine.json").write_text(json.dumps(
            [{"start": s.start.ordinal, "en": en[s.index], "si": s.text} for s in subs if s.index not in failed],
            ensure_ascii=False), encoding="utf-8")
        partial.unlink(missing_ok=True)
        return out_path


def render_brief(b: dict) -> str:
    info = b.get("tmdb") or {}
    head = " | ".join(x for x in [
        f"{info.get('title')} ({info.get('year')})" if info.get("title") else "",
        info.get("type", ""), ", ".join(info.get("genres", [])),
        f"original language: {info['original_language']}" if info.get("original_language") else "",
        info.get("episode", "")] if x)
    parts = ["MOVIE BRIEF"]
    if head:
        parts.append(head)
    for key in ("overview", "episode_overview"):
        if info.get(key):
            parts.append(f"Plot: {info[key]}")
    parts += [f"Setting: {b.get('setting', '')}", f"Tone: {b.get('tone', '')}"]
    if b.get("names"):
        parts.append("Names (use these Sinhala spellings, never translate them): "
                     + "; ".join(f"{n['en']} = {n['si']}" for n in b["names"]))
    if b.get("relationships"):
        parts.append("How characters address each other:\n"
                     + "\n".join(f"- {r['between']}: {r['address']}" for r in b["relationships"]))
    if b.get("terms"):
        parts.append("Fixed terms: " + "; ".join(f"{t['en']} = {t['si']}" for t in b["terms"]))
    return "\n".join(parts)


def _spilled(batch: list[tuple[int, str]], result: dict[int, str]) -> set[int]:
    """Ids of split-sentence pairs whose Sinhala moved words from one cue into the other.

    In ~780k human cue pairs, Sinhala/English length ratio is 0.57-1.47 (5th-95th pct); one cue over 1.8x while
    its continuation is under 0.75x (or the reverse) is the signature of text shown at the wrong time."""
    out = set()
    for (i, t), (j, u) in zip(batch, batch[1:]):
        if not (_runs_on(t) and i in result and j in result and len(t) >= 15 and len(u) >= 15):
            continue
        ri, rj = len(result[i]) / len(t), len(result[j]) / len(u)
        if (ri > 1.8 and rj < 0.75) or (rj > 1.8 and ri < 0.75):
            out |= {i, j}
    return out


def _norm(text: str) -> str:
    return re.sub(r"[\s\u200d]", "", text)


def _en_has(en: str, term: str) -> bool:
    return bool(re.search(r"\b" + re.escape(term) + r"(?:s|es)?\b", en, re.I))


def _missing_terms(en: str, si: str, terms: list[dict] | None) -> list[dict]:
    """Brief terms whose English appears in the line but whose Sinhala does not."""
    return [t for t in terms or [] if t.get("en") and t.get("si", "").strip()
            and _en_has(en, t["en"]) and _norm(t["si"]) not in _norm(si)]


_W = r"(?<![\u0d80-\u0dff\u200d])(?:{})(?![\u0d80-\u0dff\u200d])"
_SPOKEN = re.compile(_W.format(r"[\u0d80-\u0dff\u200d]+න්නෙ|කියල|තමා|මොනාද|ඕනා"))
_STANDARD = re.compile(_W.format(r"[\u0d80-\u0dff\u200d]+න්නේ|කියලා|තමයි|මොනවද|ඕනේ"))
_VOWEL_SIGN = re.compile(r"[\u0dcf-\u0ddf\u0df2\u0df3]")


def _fix_names(en: str, si: str, names: list[dict] | None) -> str:
    """Respell vowel-sign slips of the brief's Sinhala names (තානොස් -> තැනොස්, ටොනි -> ටෝනි) in lines that mention
    that name. Only words whose start differs from the brief spelling in vowel signs alone (same length) change, so
    case endings are kept (තානොස්ව -> තැනොස්ව) and ordinary words are left alone (සෑම 'every' is not සෑම් 'Sam').
    No API call."""
    for n in names or []:
        target = (n.get("si") or "").strip()
        if not target or " " in target or len(target) < 3 or not _en_has(en, n.get("en", "")):
            continue

        def respell(m: re.Match) -> str:
            w = m.group()
            head = w[:len(target)]
            diff = [(a, b) for a, b in zip(head, target) if a != b]
            if len(head) == len(target) and diff and all(_VOWEL_SIGN.match(a) and _VOWEL_SIGN.match(b) for a, b in diff):
                return target + w[len(target):]
            return w
        si = re.sub(r"[\u0d80-\u0dff\u200d]+", respell, si)
    return si


# "as for X" emphasis (මම නම්, ඒක නම්): Gemini uses it ~3x as often as human subtitles. The conditional "if"
# (කරනවා නම්) follows verbs and is left alone.
_EMPH = re.compile(r"(?<![\u0d80-\u0dff\u200d])(ඒක|මේක|ඕක|අරක|මම|මං|මට|මගේ|අපි|අපිට|ඔයා|ඔයාට|එයා|එයාට|දැන්|මෙතන|එතන|අද|ඒ)"
                   r"\s+නම්(?![\u0d80-\u0dff\u200d])")
_PAN = re.compile(r"(?<![\u0d80-\u0dff\u200d])([\u0d80-\u0dff\u200d]+)පන්(?![\u0d80-\u0dff\u200d])")
_PAN_IRREGULAR = {"ඉඳ": "ඉන්න", "ඇර": "අරින්න", "දී": "දෙන්න", "ඇහැර": "ඇහැරෙන්න", "හිට": "හිටින්න", "වැටි": "වැටෙන්න"}
_ROUGH_EN = re.compile(r"\b(fuck\w*|shit\w*|damn\w*|hell|bastard|bitch\w*|ass(hole)?|shut up|get out|idiot|moron|"
                       r"screw|stupid|piss\w*|dick)\b", re.I)
_ROUGH_SI = re.compile(r"(?<![\u0d80-\u0dff\u200d])(උඹ|උඹට|උඹේ|උඹව|උඹලා|තෝ|තොට|තොගේ|තමුසෙ|තමුසේ)(?![\u0d80-\u0dff\u200d])")


def _tone_down(en: str, si: str) -> str:
    """Drop emphatic 'as for X' නම් after pronouns, and soften rough -පන් commands (ඉඳපන් -> ඉන්න) unless the English is
    rough or the line is deliberately rough (උඹ / තෝ). 9-film test: Gemini used -පන් 14x and emphatic නම් ~3x vs human."""
    si = _EMPH.sub(r"\1", si)
    if not _ROUGH_EN.search(en) and not _ROUGH_SI.search(si):
        si = _PAN.sub(lambda m: _PAN_IRREGULAR.get(m.group(1), m.group(1) + "න්න"), si)
    return si


def _drop_speaker_label(si: str, speaker: str) -> str:
    """Remove a speaker hint the model copied into the line ("Kiki: ...", "- Polina: ...")."""
    for name in {n.strip() for n in speaker.split("/")} - {"", "?"}:
        si = re.sub(r"(?m)^(\s*-?\s*)" + re.escape(name) + r"\s*:\s*", r"\1", si)
    return si


def _dashes(text: str) -> int:
    return sum(line.lstrip().startswith("-") for line in text.split("\n"))


def _runs_on(text: str) -> bool:
    """True if a cue's sentence continues in the next cue (no closing punctuation)."""
    return not text.rstrip().rstrip('"\'”’)]').endswith((".", "?", "!", "…", "♪", ":"))
