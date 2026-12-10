"""Gemini SRT translation pipeline: batching, context overlap, RAG few-shot, JSON schema output."""
import json
import logging
import os
import time
from pathlib import Path

from google import genai
from google.genai import errors, types
from pydantic import BaseModel
from tqdm import tqdm

from .rag_retriever import Retriever
from .utils import load_clean_srt, validate_translations

log = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-2.5-flash"

SYSTEM_PROMPT = """You translate English movie subtitles into natural, casual, spoken Sri Lankan Sinhala (කටවහර / කතා කරන භාෂාව), the way people actually talk in Sri Lanka.

Rules:
- Spoken Sinhala, NOT formal written Sinhala (ලිඛිත). Use forms like "මොකද කරන්නේ?", "යමු", "එපා", "හරි", "මචං", "අනේ", not "කරනු ලැබේ", "යන්නෙමු".
- Match tone and register: friends talk casually (උඹ/මචං/බං), respectful speech uses ඔයා/ඔබ/සර් where fitting. Keep it consistent per character.
- Translate meaning, not words. Adapt idioms, jokes and slang to natural Sri Lankan equivalents.
- Keep names, brands and places as-is or in common Sinhala transliteration. Keep common English loanwords Sri Lankans use (phone, car, office, okay, sorry, boss).
- Keep it short and readable as a subtitle: at most 2 lines, about 42 characters per line. Use "\\n" to break lines. Keep a leading "- " for dialogue lines between two speakers.
- Translate every id exactly once. Never merge, split, skip or reorder ids. Do not add notes.
- Lines marked CONTEXT are for understanding only: do not output them."""


class Line(BaseModel):
    id: int
    si: str


class Translator:
    def __init__(self, api_key: str | None = None, model: str | None = None,
                 dataset_path: Path = Path("data/dataset.jsonl"), batch_size: int = 30,
                 context_before: int = 5, context_after: int = 3, temperature: float = 0.4,
                 max_retries: int = 4):
        api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set (see .env.example)")
        self.client = genai.Client(api_key=api_key)
        self.model = model or os.getenv("TUNED_MODEL_NAME") or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
        self.retriever = Retriever(dataset_path)
        self.batch_size = batch_size
        self.context_before = context_before
        self.context_after = context_after
        self.temperature = temperature
        self.max_retries = max_retries
        log.info("Model: %s | RAG examples: %d", self.model, len(self.retriever))

    # ---- prompt -----------------------------------------------------------------
    def _build_prompt(self, batch: list[tuple[int, str]], before: list[tuple[str, str]],
                      after: list[str]) -> str:
        parts = []
        examples = self.retriever.search([t for _, t in batch])
        if examples:
            parts.append("Reference translations from real Sri Lankan subtitles (follow this style):")
            parts += [f"EN: {e['text_input']}\nSI: {e['output']}" for e in examples]
        if before:
            parts.append("\nCONTEXT (previous lines, already translated):")
            parts += [f"EN: {en}\nSI: {si}" for en, si in before]
        parts.append("\nTRANSLATE these lines. Return a JSON array of {id, si}:")
        parts.append(json.dumps([{"id": i, "en": t} for i, t in batch], ensure_ascii=False))
        if after:
            parts.append("\nCONTEXT (next lines, do not translate):")
            parts += [f"EN: {t}" for t in after]
        return "\n".join(parts)

    # ---- API call -----------------------------------------------------------------
    def _call(self, prompt: str) -> dict[int, str]:
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=self.temperature,
            response_mime_type="application/json",
            response_schema=list[Line],
        )
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=prompt, config=config)
                lines = resp.parsed
                if lines is None:  # schema parse failed; fall back to raw JSON
                    lines = [Line(**x) for x in json.loads(resp.text or "[]")]
                return {ln.id: ln.si.replace("\\n", "\n").strip() for ln in lines}
            except errors.APIError as e:
                retryable = e.code in (429, 500, 502, 503, 504)
                if not retryable or attempt == self.max_retries:
                    raise
                wait = min(60, 2 ** attempt * 5)
                log.warning("API error %s, retry in %ss", e.code, wait)
                time.sleep(wait)
            except (ValueError, json.JSONDecodeError) as e:
                if attempt == self.max_retries:
                    log.error("Unparseable response: %s", e)
                    return {}
                log.warning("Bad JSON response, retrying")
        return {}

    def _translate_batch(self, batch, before, after) -> dict[int, str]:
        ids = [i for i, _ in batch]
        result = {i: s for i, s in self._call(self._build_prompt(batch, before, after)).items() if i in ids}
        # re-ask only for ids the model skipped or left untranslated
        for _ in range(2):
            missing = validate_translations(ids, result)
            if not missing:
                break
            log.warning("Re-translating %d missing/invalid lines", len(missing))
            sub = [(i, t) for i, t in batch if i in missing]
            result.update({i: s for i, s in self._call(self._build_prompt(sub, before, after)).items()
                           if i in missing})
        return result

    # ---- public -------------------------------------------------------------------
    def translate_file(self, in_path: Path, out_path: Path) -> Path:
        subs = load_clean_srt(in_path)
        if not subs:
            raise ValueError(f"No dialogue found in {in_path}")
        lines = [(s.index, s.text) for s in subs]
        translated: dict[int, str] = {}

        for start in tqdm(range(0, len(lines), self.batch_size), desc=in_path.name, unit="batch"):
            batch = lines[start:start + self.batch_size]
            before = [(t, translated[i]) for i, t in lines[max(0, start - self.context_before):start]
                      if i in translated]
            after = [t for _, t in lines[start + self.batch_size:start + self.batch_size + self.context_after]]
            translated.update(self._translate_batch(batch, before, after))

        failed = validate_translations([i for i, _ in lines], translated)
        if failed:
            log.warning("%d lines left in English (ids: %s)", len(failed), failed[:20])
        for s in subs:
            if s.index not in failed:
                s.text = translated[s.index]

        out_path.parent.mkdir(parents=True, exist_ok=True)
        subs.save(str(out_path), encoding="utf-8")
        return out_path
