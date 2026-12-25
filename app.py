"""Web UI for the translator.  Run:  streamlit run app.py"""
import contextlib
import json
import logging
import os
import re
from pathlib import Path

import pandas as pd
import pysrt
import streamlit as st
from dotenv import load_dotenv

load_dotenv(override=True)  # re-read on every rerun, so keys added to .env are picked up without a restart

from src.corrections import DEFAULT_STORE, learn  # noqa: E402
from src.movie_context import TMDB  # noqa: E402
from src.translator import DEFAULT_MODEL, Translator  # noqa: E402
from src.utils import guess_media, load_clean_srt  # noqa: E402

IN, OUT = Path("input_srt"), Path("output_srt")
IN.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
POSTER = "https://image.tmdb.org/t/p/w154"
WIDE = {c: st.column_config.TextColumn(width="medium") for c in ("EN", "SI")}

st.set_page_config(page_title="Sinhala Sub Translator", layout="wide")


@st.cache_resource(show_spinner="Loading example dataset (about 10 s, first time only)...")
def get_translator(model: str, review: bool, keys: str = "") -> Translator:
    """Cached per model/review/keys: a new key in .env gives a fresh translator that uses it."""
    return Translator(model=model, review=review)


def gemini_keys() -> str:
    return f"{os.getenv('GEMINI_API_KEY', '')},{os.getenv('GEMINI_API_KEYS', '')}"


@contextlib.contextmanager
def gemini_status(box):
    """Show the translator's warnings (retries, overload waits, key/model switches) in `box` while Gemini works."""
    class ToBox(logging.Handler):
        def emit(self, record):
            box.info(f"Gemini: {record.getMessage()}")
    handler, logger = ToBox(level=logging.WARNING), logging.getLogger("src.translator")
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)


@st.cache_data(show_spinner="Searching TMDB...", ttl=3600)
def tmdb_search(kind: str, title: str, year: str) -> list[dict]:
    return TMDB().search(kind, title, year or None)


def out_name(stem: str) -> str:
    return f"{stem.removesuffix('_en').removesuffix('.en')}.si"


def download(path: Path, label: str, key: str):
    st.download_button(label, path.read_bytes(), file_name=path.name, key=key, use_container_width=True)


tmdb = TMDB()

# ---- sidebar: settings + finished files -------------------------------------
with st.sidebar:
    st.header("Settings")
    model = st.text_input("Gemini model", os.getenv("TUNED_MODEL_NAME") or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL)
    review = st.checkbox("Review pass", True, help="Second Gemini request per batch that fixes wrong meaning, "
                         "too-rough speech and text moved between lines. Doubles requests.")
    batch_size = st.slider("Lines per request", 20, 100, 50, 10,
                           help="Bigger = fewer requests (free tier: 500/day) but more lines redone if one fails.")
    st.caption(f"TMDB: {'on' if tmdb.enabled else 'off, set TMDB_API_KEY in .env'}  |  "
               f"limit {os.getenv('GEMINI_RPM', '10')} requests/min")
    n_fixes = sum(1 for line in DEFAULT_STORE.open(encoding="utf-8") if line.strip()) if DEFAULT_STORE.exists() else 0
    st.caption(f"Correction memory: {n_fixes} fixes learned")
    st.divider()
    st.header("Finished")
    done = sorted(OUT.glob("*.si.srt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not done:
        st.caption("Nothing yet.")
    for p in done:
        download(p, p.name, key=f"side-{p.name}")

st.title("Sinhala Subtitle Translator")
st.caption("English subtitles → casual spoken Sri Lankan Sinhala (කටවහර), with Gemini.")

# ---- 1. file -------------------------------------------------------------------
st.subheader("1. Subtitle file")
c1, c2 = st.columns(2)
up = c1.file_uploader("Upload English subtitle", type=["srt", "ass", "ssa"])
if up:
    safe = re.sub(r"[^A-Za-z0-9._-]+", ".", Path(up.name).name).strip(".") or "upload.srt"
    dest = IN / safe
    if not dest.exists() or dest.read_bytes() != up.getvalue():
        dest.write_bytes(up.getvalue())
    st.session_state.file = dest.name
inputs = sorted(p.name for p in IN.iterdir() if p.suffix.lower() in (".srt", ".ass", ".ssa"))
if not inputs:
    st.info("Upload a subtitle to start.")
    st.stop()
current = st.session_state.get("file")
choice = c2.selectbox("…or pick one from input_srt/", inputs,
                      index=inputs.index(current) if current in inputs else 0)
in_path = IN / choice
name = out_name(in_path.stem)
out_path, brief_path = OUT / f"{name}.srt", OUT / f"{name}.brief.json"
partial_path = OUT / f"{name}.partial.json"
try:
    subs = load_clean_srt(in_path)
except Exception as e:
    st.error(f"Can't read {choice}: {e}")
    st.stop()
st.caption(f"{len(subs)} dialogue lines after cleaning")

# ---- 2. TMDB -------------------------------------------------------------------
st.subheader("2. Which movie / show is it?")
override = None
if not tmdb.enabled:
    st.caption("TMDB is off. Translation still works, with less context.")
else:
    g = guess_media(in_path.stem)
    c1, c2, c3 = st.columns([1, 3, 1])
    kind = c1.radio("Type", ["movie", "tv"], index=1 if g["season"] else 0, horizontal=True,
                    key=f"kind-{choice}")
    title = c2.text_input("Title", g["title"].title(), key=f"title-{choice}")
    year = c3.text_input("Year", g["year"] or "", key=f"year-{choice}")
    try:
        hits = tmdb_search(kind, title, year)[:8]
    except Exception as e:
        hits = []
        st.warning(f"TMDB search failed: {e}")
    options = ["skip"] + [f"{kind}:{h['id']}" for h in hits]
    labels = {"skip": "None of these / skip TMDB"}
    for h in hits:
        y = (h.get("release_date") or h.get("first_air_date") or "")[:4]
        labels[f"{kind}:{h['id']}"] = f"{h.get('title') or h.get('name')} ({y or '?'})"
    pick = st.radio("Match", options, index=1 if hits else 0, format_func=labels.get,
                    key=f"pick-{choice}-{kind}-{title}-{year}")
    if pick != "skip":
        override = pick
        h = next(h for h in hits if f"{kind}:{h['id']}" == pick)
        c1, c2 = st.columns([1, 6])
        if h.get("poster_path"):
            c1.image(POSTER + h["poster_path"])
        c2.write(h.get("overview") or "_No overview._")

# ---- 3. brief ------------------------------------------------------------------
st.subheader("3. Movie brief: names, tone, who talks how")
st.caption("Built once from TMDB + the whole script. Fix any Sinhala name spellings here before translating.")
brief = json.loads(brief_path.read_text(encoding="utf-8")) if brief_path.exists() else None
tmdb_id = (brief or {}).get("tmdb") and f"{brief['tmdb']['type']}:{brief['tmdb']['tmdb_id']}"
if brief and override and tmdb_id != override:
    st.warning("This brief was made for a different TMDB match. Rebuild it to use the new one.")

c1, c2 = st.columns(2)
if c1.button("Rebuild brief" if brief else "Build brief", use_container_width=True):
    brief_path.unlink(missing_ok=True)
    status = st.empty()
    with st.spinner("Asking Gemini to read the script..."), gemini_status(status):
        try:
            brief = get_translator(model, review, gemini_keys()).load_brief(in_path, brief_path, subs, override)
        except Exception as e:
            st.session_state.brief_error = f"Brief failed: {e}"  # shown after the rerun
    st.rerun()
if err := st.session_state.pop("brief_error", None):
    st.error(err)

if brief:
    with st.form("brief"):
        setting = st.text_area("Setting", brief.get("setting", ""), height=80)
        tone = st.text_input("Tone", brief.get("tone", ""))
        st.write("Names (English → Sinhala spelling)")
        names = st.data_editor(pd.DataFrame(brief.get("names") or [], columns=["en", "si"]),
                               num_rows="dynamic", use_container_width=True, key=f"names-{name}")
        st.write("How characters address each other")
        rels = st.data_editor(pd.DataFrame(brief.get("relationships") or [], columns=["between", "address"]),
                              num_rows="dynamic", use_container_width=True, key=f"rels-{name}")
        st.write("Fixed terms")
        terms = st.data_editor(pd.DataFrame(brief.get("terms") or [], columns=["en", "si"]),
                               num_rows="dynamic", use_container_width=True, key=f"terms-{name}")
        if st.form_submit_button("Save brief"):
            def rows(df):
                return [r for r in df.fillna("").to_dict("records") if any(str(v).strip() for v in r.values())]
            brief.update(setting=setting, tone=tone, names=rows(names), relationships=rows(rels), terms=rows(terms))
            brief_path.write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8")
            st.success("Saved.")
    download(brief_path, "Download brief JSON", key="brief-dl")
else:
    st.caption("No brief yet. Build one here, or it is built automatically when you translate.")

# ---- 4. translate --------------------------------------------------------------
st.subheader("4. Translate")
if out_path.exists():
    st.success(f"Done: {out_path.name}")
    download(out_path, "Download Sinhala .srt", key="main-dl")
    # ---- review & teach: edit lines, save them, and store the fixes in the correction memory
    st.subheader("5. Review & teach")
    st.caption("Fix any Sinhala line below, then press **Save & learn**. Edits go into the .srt and are "
               "remembered, so similar lines in future translations avoid the same mistake. "
               "Line breaks are shown as ` / `.")
    srt = pysrt.open(str(out_path), encoding="utf-8")
    en_at = {s.start.ordinal: s.text for s in subs}
    BR = " / "
    rows = [{"#": s.index, "EN": en_at.get(s.start.ordinal, "").replace("\n", BR), "SI": s.text.replace("\n", BR)}
            for s in srt]
    with st.form(f"edit-{name}"):
        edited = st.data_editor(pd.DataFrame(rows), disabled=["#", "EN"], hide_index=True, height=450,
                                use_container_width=True, column_config=WIDE, key=f"ed-{name}")
        if st.form_submit_button("Save & learn", type="primary"):
            changed = 0
            for s, new in zip(srt, edited["SI"]):
                new = re.sub(r"\s+/\s+", "\n", str(new).strip())  # " / " back to a line break; "24/7" stays
                if new and new != s.text:
                    s.text, changed = new, changed + 1
            srt.save(str(out_path), encoding="utf-8")
            msg = f"Saved {changed} edited line{'s' * (changed != 1)}."
            if out_path.with_suffix(".machine.json").exists():
                n = learn(out_path)
                msg += f" Learned {n} new correction{'s' * (n != 1)}."
            elif changed:
                msg += " Not learned: this file was translated before correction memory existed."
            st.session_state.learn_msg = msg
            st.rerun()  # redraw so the sidebar count and the table show the saved state
    if msg := st.session_state.pop("learn_msg", None):
        st.success(msg)
    if st.button("Translate again"):
        out_path.unlink()
        st.rerun()
    st.stop()

resume = partial_path.exists()
if st.button("Resume translation" if resume else "Start translation", type="primary", use_container_width=True):
    tr = get_translator(model, review, gemini_keys())
    tr.batch_size = batch_size
    bar = st.progress(0.0, text="Starting... (building the brief first if needed)")
    status = st.empty()
    table = st.empty()
    recent: list[dict] = []

    def on_progress(done_n, total, pairs):
        bar.progress(done_n / total, text=f"{done_n} / {total} lines")
        recent[:0] = [{"EN": en, "SI": si} for en, si in reversed(pairs)]
        table.dataframe(pd.DataFrame(recent[:200]), use_container_width=True, hide_index=True, height=420,
                        column_config=WIDE)

    try:
        with gemini_status(status):
            tr.translate_file(in_path, out_path, tmdb_override=override, on_progress=on_progress)
        st.rerun()
    except Exception as e:
        st.error(f"Stopped: {e}. Finished batches are saved; press Resume to continue.")
elif resume:
    st.caption("A previous run was interrupted. Resume continues from the saved lines.")
