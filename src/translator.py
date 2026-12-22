"""Gemini SRT translation pipeline: movie brief (TMDB + script analysis), batching, context overlap,
RAG few-shot examples and JSON schema output."""
import json
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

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
- ඌ / මූ / උගේ / ඌව (contemptuous "he") only when the speaker openly hates or despises that person: the line or the ones just before it insult them, threaten to hurt or kill them, or talk about what a murderer or monster did, or the brief says so ("Let's kill that bastard" -> ඌව මරමු). Everyone else is එයා: friends, family, colleagues, strangers, also when the speaker is annoyed or in a hurry ("Forget about him, let's go" -> එයාව අමතක කරලා යමු). When unsure, එයා. Ordinary animals, zombies and attacking creatures are ඌ / උන් ("They're coming!" -> උන් එනවා!), but an animal that talks or is a character is එයා.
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
        self._quota_day = _quota_day()
        chain = model or os.getenv("TUNED_MODEL_NAME") or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
        self.models = [m.strip() for m in chain.split(",") if m.strip()]  # GEMINI_MODEL may be a ranked list
        self.model = self.models[0]
        self.fallback_model = os.getenv("GEMINI_FALLBACK_MODEL", FALLBACK_MODEL)
        # the review pass reviews well on Flash Lite (6-film test), which keeps Flash's small quota for translating
        self.review_model = os.getenv("GEMINI_REVIEW_MODEL", FALLBACK_MODEL)
        # the brief reads the whole script (~20k tokens); a thinking model like Hydrogen takes minutes for it,
        # Flash Lite seconds, and summarising names/tone/terms doesn't need the strongest model
        self.brief_model = os.getenv("GEMINI_BRIEF_MODEL", FALLBACK_MODEL)
        # examples only from films written in spoken spelling, matching the prompt's spelling rule
        self.retriever = Retriever(dataset_path, spoken_only=True)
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

    # ---- prompt -----------------------------------------------------------------
    def _build_prompt(self, batch: list[tuple[int, str]], before: list[tuple[str, str]],
                      after: list[str], examples: bool = True) -> str:
        parts = []
        examples = self.retriever.search([t for _, t in batch]) if examples else []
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
                  temperature: float | None = None, tries: int | None = None):
        """One structured Gemini call with retries; returns the parsed object, or None for an empty/unusable answer.
        tries: how often to wait and retry (default max_retries); switching key or model doesn't count."""
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature if temperature is None else temperature,
            response_mime_type="application/json",
            response_schema=schema,
        )
        tries = self.max_retries if tries is None else tries
        attempt, bad_json, busy_keys = 0, 0, set()
        while True:
            name, k = model or self.model, self.clients.index(self.client)
            if (k, name) in self._exhausted:
                model = self._reroute(name)
                if not model:
                    raise RuntimeError("Gemini daily request quota used up on every key and model; rerun tomorrow "
                                       "(finished batches are kept), add a key or enable billing")
                continue
            time.sleep(max(0.0, self._last_call + self.min_interval - time.monotonic()))
            self._last_call = time.monotonic()
            try:
                resp = self.client.models.generate_content(model=name, contents=prompt, config=config)
                if resp.parsed is not None:
                    return resp.parsed
                if not resp.text:  # blocked content or an empty answer: the same prompt would fail again
                    log.warning("%s returned an empty answer", name)
                    return None
                raw = json.loads(resp.text)  # schema parse failed; validate raw JSON
                if schema is Brief:
                    return Brief(**raw)
                return [Line(**x) for x in raw]
            except errors.APIError as e:
                if e.code == 404:  # unknown model: no key will have it
                    self._exhausted.update((j, name) for j in range(len(self.clients)))
                    continue
                if e.code == 429 and "PerDay" in str(e):
                    self._exhausted.add((k, name))
                    continue
                if e.code == 429:  # per-minute limit is per key: use another key before waiting
                    busy_keys.add(k)
                    free = next((j for j in range(len(self.clients))
                                 if j not in busy_keys and (j, name) not in self._exhausted), None)
                    if free is not None:
                        self.client = self.clients[free]
                        continue
                    busy_keys.clear()
                if e.code not in (429, 500, 502, 503, 504) or attempt >= tries:
                    raise
                attempt += 1
                if e.code != 429 and attempt > 2 and (nxt := self._next_model(name, k)):
                    log.warning("%s overloaded (%s); trying %s for this request", name, e.code, nxt)
                    model = nxt
                    continue
                hint = re.search(r"retryDelay['\"]?:\s*['\"](\d+)", str(e))  # server-suggested wait
                wait = int(hint.group(1)) + 1 if hint else min(120, 2 ** (attempt - 1) * 10)
                log.warning("API error %s, retry in %ss", e.code, wait)
                time.sleep(wait)
            except (ValueError, TypeError) as e:  # includes JSONDecodeError
                bad_json += 1
                if bad_json > 2:  # every retry costs one of a strong model's ~20 daily requests
                    log.error("Unparseable response: %s", e)
                    return None
                log.warning("Bad JSON response, retrying")
            except Exception as e:
                # dropped connections / timeouts from the SDK's HTTP layer (httpx, httpcore, sockets)
                transient = isinstance(e, (ConnectionError, TimeoutError)) or \
                    type(e).__module__.split(".")[0] in ("httpx", "httpx2", "httpcore", "requests")
                if not transient or attempt >= tries:
                    raise
                attempt += 1
                wait = min(120, 2 ** (attempt - 1) * 10)
                log.warning("Network error (%s), retry in %ss", type(e).__name__, wait)
                time.sleep(wait)

    def _later_models(self, name: str) -> list[str]:
        """Models to use after `name`: the rest of the ranked list, then the fallback model."""
        later = self.models[self.models.index(name) + 1:] if name in self.models else []
        return [m for m in dict.fromkeys(later + [self.fallback_model]) if m and m != name]

    def _next_model(self, name: str, k: int) -> str | None:
        return next((m for m in self._later_models(name) if (k, m) not in self._exhausted), None)

    def _reroute(self, name: str) -> str | None:
        """`name` has no quota on the current key: the same model on the next key with quota left, else the next
        model in the ranked list (any key), else the fallback. Switches self.client/self.model for the run."""
        for m in [name] + self._later_models(name):
            for j in range(len(self.clients)):
                if (j, m) not in self._exhausted:
                    log.warning("%s: daily quota used up or not available on key %d/%d; continuing with key %d/%d on %s",
                                name, self.clients.index(self.client) + 1, len(self.clients), j + 1,
                                len(self.clients), m)
                    self.client, self.model = self.clients[j], m
                    return m
        return None

    def _call(self, prompt: str, temperature: float | None = None, model: str | None = None,
              tries: int | None = None) -> dict[int, str]:
        lines = self._generate(prompt, list[Line], self.system, model=model, temperature=temperature, tries=tries) or []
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
        brief, options = None, list(dict.fromkeys([model, self.model]))
        for m in options:
            saved = self.client, self.model  # a quota switch while building the brief must not change the translator's model
            try:
                brief = self._generate(prompt, Brief, BRIEF_PROMPT, model=m, tries=2 if m != options[-1] else None)
            except Exception as e:
                if m == options[-1]:
                    raise
                log.warning("Brief on %s failed (%s); using %s", m, e, options[-1])
            finally:
                self.client, self.model = saved
            if brief:
                break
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
        if not result and len(batch) > 1:
            # nothing came back (content block, unusable JSON): halve it so one line can't lose the whole batch
            mid = len(batch) // 2
            first = self._translate_batch(batch[:mid], before, [t for _, t in batch[mid:]][:self.context_after])
            done = before + [(t, first[i]) for i, t in batch[:mid] if i in first]
            return {**first, **self._translate_batch(batch[mid:], done[-self.context_before:], after)}
        # re-ask only for bad ids, showing the model its mistake; temperature 0 makes a repeat less likely
        brief_terms = (self.brief or {}).get("terms")
        for attempt in range(3):
            missing = validate_translations(ids, result)
            spill, terms = set(), {}
            if attempt == 0:  # usable lines with a timing/term problem get one retry; unusable ones up to three
                spill = _spilled(batch, result) - set(missing)
                terms = {i: m for i, t in batch if i in result and i not in missing and i not in spill
                         and (m := _missing_terms(t, result[i], brief_terms))}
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
            # a retry must not replace a usable line with an unusable one
            result.update({i: s for i, s in self._call(prompt, temperature=0).items()
                           if i in missing or ((i in spill or i in terms) and not validate_translations([i], {i: s}))})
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
                                                examples=False), temperature=0, model=alt, tries=2)
        except Exception as e:  # optional step: never stop the translation for it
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
            out = self._call(prompt, temperature=0.2, model=self.review_model or None, tries=2)
        except Exception as e:  # optional step: never stop the translation for it
            log.warning("Review skipped: %s", e)
            out = {}
        finally:
            self.client, self.model = saved
        en, terms = dict(batch), (self.brief or {}).get("terms")
        fixes = {i: s for i, s in out.items()
                 if i in result and s != result[i]
                 and len(_missing_terms(en[i], s, terms)) <= len(_missing_terms(en[i], result[i], terms)) and not validate_translations([i], {i: s})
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
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if self._quota_day != _quota_day():  # the UI keeps one translator for days: quotas are back, start at the top
            self._quota_day = _quota_day()
            self._exhausted.clear()
            self.client, self.model = self.clients[0], self.models[0]
        self.corrections = Retriever(self.corrections_path)
        brief = self.load_brief(in_path, out_path.with_suffix(".brief.json"), subs, tmdb_override) \
            if use_brief else None
        self.brief = brief
        self.system = SYSTEM_PROMPT + ("\n\n" + render_brief(brief) if brief else "")
        # cues without letters ("1984.", "3... 2...") stay as they are; they can't come back as Sinhala
        lines = [(s.index, s.text) for s in subs if any(c.isalpha() for c in s.text)]
        en = dict(lines)
        self.speakers = {s.index: getattr(s, "speaker", "") for s in subs}  # SDH speaker tags, shown as hints
        # progress file lets an interrupted run (quota, network) resume without re-paying for done batches
        partial = out_path.with_suffix(".partial.json")
        translated: dict[int, str] = {}
        if partial.exists():
            saved = {int(k): v for k, v in json.loads(partial.read_text(encoding="utf-8")).items()}
            # [en, si]: reuse a line only if its English is unchanged (older files hold just si)
            translated = {i: v if isinstance(v, str) else v[1] for i, v in saved.items()
                          if isinstance(v, str) or v[0] == en.get(i)}
            log.info("Resuming: %d lines already translated", len(translated))

        for start, end in tqdm(_batches(lines, self.batch_size), desc=in_path.name, unit="batch"):
            todo = set(validate_translations([i for i, _ in lines[start:end]], translated))
            if not todo:
                continue  # done in an earlier run
            batch = [(i, t) for i, t in lines[start:end] if i in todo]
            before = [(t, translated[i]) for i, t in lines[max(0, start - self.context_before):start]
                      if not validate_translations([i], translated)]  # garbled context invites more of the same
            after = [t for _, t in lines[end:end + self.context_after]]
            new = self._translate_batch(batch, before, after)
            translated.update(new)
            tmp = partial.with_suffix(".tmp")  # replace in one step: a crash mid-write must not lose the progress
            tmp.write_text(json.dumps({i: [en.get(i), v] for i, v in translated.items()}, ensure_ascii=False),
                           encoding="utf-8")
            tmp.replace(partial)
            if on_progress:
                on_progress(len(translated), len(lines), [(t, new[i]) for i, t in batch if i in new])

        failed = validate_translations([i for i, _ in lines], translated)
        if failed:
            log.warning("%d lines left in English (ids: %s)", len(failed), failed[:20])
        done = en.keys() - set(failed)
        for s in subs:
            if s.index in done:
                s.text = translated[s.index]

        subs.save(str(out_path), encoding="utf-8")
        # what the machine wrote, so `main.py learn` can diff a hand-edited copy against it
        out_path.with_suffix(".machine.json").write_text(json.dumps(
            [{"start": s.start.ordinal, "en": en[s.index], "si": s.text} for s in subs if s.index in done],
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


def _quota_day():
    """Gemini's free daily quotas reset at midnight Pacific time."""
    return datetime.now(ZoneInfo("America/Los_Angeles")).date()


def _batches(lines: list[tuple[int, str]], size: int) -> list[tuple[int, int]]:
    """(start, end) ranges of about `size` lines, extended by up to 10% so a sentence isn't cut between requests."""
    out, start = [], 0
    while start < len(lines):
        end = min(start + size, len(lines))
        end = next((e for e in range(end, min(end + size // 10, len(lines)) + 1) if not _runs_on(lines[e - 1][1])), end)
        out.append((start, end))
        start = end
    return out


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
# only commands seen in human subtitles: other words end in පන් too (ජපන් 'Japanese'), and many verbs are irregular
_PAN_PLAIN = {v: v + "න්න" for v in (
    "කිය කර බල අහ දා නවත්ත ගහ උ වහ තිය කටවහ දුව පෙන්න මර අල්ල උස්ස හිත ගලව හොය කප එව හරව හද කතාකර නට එලව නවත්ව "
    "ලිහ උර යව කියව ගෙනිය ඉල්ල").split()} | {
    "ඉඳ": "ඉන්න", "ඉද": "ඉන්න", "හිට": "ඉන්න", "ඇර": "අරින්න", "දී": "දෙන්න", "දි": "දෙන්න", "ඇහැර": "ඇහැරෙන්න",
    "නැගිට": "නැගිටින්න", "නැග": "නගින්න", "කා": "කන්න", "බී": "බොන්න", "අතෑර": "අතාරින්න", "අතැර": "අතාරින්න",
    "අතඇර": "අතාරින්න", "අතහැර": "අතහරින්න", "ඇද": "අදින්න", "පැන": "පනින්න"}
_ROUGH_EN = re.compile(r"\b(fuck\w*|shit\w*|damn\w*|hell|bastard|bitch\w*|ass(hole)?|shut up|get out|idiot|moron|"
                       r"screw|stupid|piss\w*|dick)\b", re.I)
_ROUGH_SI = re.compile(r"(?<![\u0d80-\u0dff\u200d])(උඹ|උඹට|උඹේ|උඹව|උඹලා|තෝ|තොට|තොගේ|තමුසෙ|තමුසේ)(?![\u0d80-\u0dff\u200d])")


def _tone_down(en: str, si: str) -> str:
    """Drop emphatic 'as for X' නම් after pronouns, and soften rough -පන් commands (ඉඳපන් -> ඉන්න) unless the English is
    rough or the line is deliberately rough (උඹ / තෝ). 9-film test: Gemini used -පන් 14x and emphatic නම් ~3x vs human."""
    if not re.search(r"\bif\b", en, re.I):  # "if I were you" -> මම ඔයා නම්: there නම් is the "if"
        si = _EMPH.sub(r"\1", si)
    if not _ROUGH_EN.search(en) and not _ROUGH_SI.search(si):
        si = _PAN.sub(lambda m: _PAN_PLAIN.get(m.group(1), m.group()), si)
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
    # a closing dash is an interrupted speaker ("we don't have time for--"), not a sentence that goes on
    return not text.rstrip().rstrip('"\'”’)]').endswith((".", "?", "!", "…", "♪", ":", "-", "–", "—"))
