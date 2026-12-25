import json
from types import SimpleNamespace

from src import translator as tr_mod
from src.dataset_builder import build_dataset
from src.rag_retriever import Retriever
from src.utils import clean_text, load_clean_srt

EN = """1
00:00:01,000 --> 00:00:03,000
<i>Where are you going?</i>

2
00:00:03,500 --> 00:00:05,000
[door slams]

3
00:00:05,500 --> 00:00:07,000
JOHN: I'm going home.

4
00:00:07,100 --> 00:00:08,000
Wait.

5
00:00:08,100 --> 00:00:09,000
For me.
"""

SI = """1
00:00:01,100 --> 00:00:02,000
කොහෙද

2
00:00:02,000 --> 00:00:03,000
යන්නේ?

3
00:00:05,400 --> 00:00:07,100
මම ගෙදර යනවා.

4
00:00:07,100 --> 00:00:09,000
මටත් ඉන්න.
"""


def test_clean_text():
    assert clean_text("{\\an8}<i>Hi</i> [sighs]") == "Hi"
    assert clean_text("- JOHN: Hey!\n- MARY: Hi.") == "- Hey!\n- Hi."
    assert clean_text("(laughing)") == ""
    assert clean_text("♪ la la ♪") == "la la"


def test_build_dataset_and_retrieve(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "m_en.srt").write_text(EN, encoding="utf-8")
    (raw / "m_si.srt").write_text(SI, encoding="utf-8")
    out = tmp_path / "ds.jsonl"
    assert build_dataset(raw, out) == 3
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert rows[0] == {"text_input": "Where are you going?", "output": "කොහෙද යන්නේ?", "source": "m"}  # 1:N
    assert rows[1]["text_input"] == "I'm going home."
    assert rows[2] == {"text_input": "Wait. For me.", "output": "මටත් ඉන්න.", "source": "m"}  # N:1

    hits = Retriever(out).search(["where you going"])
    assert hits and hits[0]["output"] == "කොහෙද යන්නේ?"


def test_translate_file_with_fake_gemini(tmp_path, monkeypatch):
    src = tmp_path / "movie_en.srt"
    src.write_text(EN, encoding="utf-8")
    calls = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            if config.response_schema is tr_mod.Brief:
                assert "Where are you going?" in contents and "The Movie" in contents
                return SimpleNamespace(parsed=tr_mod.Brief(
                    setting="s", tone="casual", names=[tr_mod.Pair(en="John", si="ජෝන්")],
                    relationships=[tr_mod.Relation(between="John -> Mary", address="ඔයා")], terms=[]))
            assert "John = ජෝන්" in config.system_instruction
            if "REVIEW the draft" in contents:
                return SimpleNamespace(parsed=[], text=None)
            calls.append(contents)
            items = json.loads(contents.split("Return a JSON array of {id, si}:\n")[1].split("\n")[0])
            # first call skips the last id to exercise the re-ask path
            if len(calls) == 1:
                items = items[:-1]
            lines = [tr_mod.Line(id=x["id"], si=f"සිංහල {x['id']}\\nදෙවන") for x in items]
            return SimpleNamespace(parsed=lines, text=None)

    monkeypatch.setattr(tr_mod.genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()))
    tmdb = SimpleNamespace(lookup=lambda stem, override: {"title": "The Movie", "year": "2020", "genres": ["Drama"]})
    t = tr_mod.Translator(api_key="x", dataset_path=tmp_path / "none.jsonl", batch_size=2, tmdb=tmdb)
    out = t.translate_file(src, tmp_path / "out.si.srt")
    assert json.loads((tmp_path / "out.si.brief.json").read_text())["names"][0]["si"] == "ජෝන්"

    subs = load_clean_srt(out)
    assert len(subs) == 4  # [door slams] cue dropped
    assert [s.text for s in subs] == [f"සිංහල {i}\nදෙවන" for i in range(1, 5)]
    assert "CONTEXT (previous lines" in calls[-1]


def test_parse_ass():
    from src.utils import parse_ass
    ass = ("[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
           "Dialogue: 0,0:00:02.50,0:00:04.00,Default,,0,0,0,,{\\i1}Hi, you\\Nthere\n")
    subs = parse_ass(ass)
    assert len(subs) == 1 and subs[0].start.ordinal == 2500 and subs[0].end.ordinal == 4000
    assert clean_text(subs[0].text) == "Hi, you\nthere"


def test_guess_media_and_tmdb(monkeypatch):
    from src.movie_context import TMDB, clean_characters
    from src.utils import guess_media
    assert guess_media("Breaking.Bad.S02E05.720p.HDTV") == {"title": "breaking bad", "year": None, "season": 2, "episode": 5}
    assert guess_media("Captain_America_The_First_Avenger2011BRRip")["year"] == "2011"
    assert clean_characters(["Tony Stark / Iron Man", "Himself", "JARVIS (voice)", "Thug #2"]) == ["Tony Stark", "Iron Man", "JARVIS"]

    def fake_get(self, path, **params):
        if path == "/search/movie":
            return {"results": [{"id": 1}]} if params.get("year") == "2008" else {"results": []}
        assert path == "/movie/1" and params["append_to_response"] == "credits"
        return {"title": "The Dark Knight", "release_date": "2008-07-16", "genres": [{"name": "Action"}],
                "overview": "Batman...", "original_language": "en",
                "credits": {"cast": [{"character": "Bruce Wayne / Batman"}, {"character": "Joker"}]}}

    monkeypatch.setattr(TMDB, "_get", fake_get)
    info = TMDB("k").lookup("The.Dark.Knight.2008.720p.BluRay")
    assert info["year"] == "2008" and info["characters"] == ["Bruce Wayne", "Batman", "Joker"]
    assert TMDB("").lookup("x") is None  # no key: disabled


def test_foreign_script_and_credits():
    from src.utils import foreign_script, validate_translations
    assert not foreign_script("හයි, වෝල්ට්. WiFi ok")
    assert foreign_script("දැන්ම ප්리즈")          # Korean
    assert foreign_script("ఉපසිරැසි")              # Telugu
    assert validate_translations([1, 2], {1: "හරි", 2: "කොළේ කོළේ"}) == [2]  # Tibetan vowel sign
    assert clean_text("Subtitles by sub.Trader\nsubscene.com") == ""
    assert clean_text("Morning, Mr. Thrombey.") == "Morning, Mr. Thrombey."


def test_broken_sinhala():
    from src.utils import broken_sinhala, validate_translations
    assert broken_sinhala("පරණ යාළුවා, බයි!ෝ") and broken_sinhala("එ්ක")  # vowel sign after independent vowel
    assert not any(map(broken_sinhala, ["ප්‍රශ්නේ", "ශ්‍රී ලංකාව", "ක්‍ෂේත්‍රය", "ත්‍රොම්බි", "මොකක්ද?"]))
    assert validate_translations([1], {1: "ෙඔව්"}) == [1]


def test_mixed_word():
    from src.utils import mixed_word, validate_translations
    assert mixed_word("සල්ලිකාරයෙක්ව හැdle කරන්න") and mixed_word("FBIයට")
    assert not mixed_word("AC එක කැඩුණා") and not mixed_word("ඒසී එක")
    assert validate_translations([1, 2], {1: "හැdle කරන්න", 2: "හරි"}) == [1]


def test_review_applies_fixes_but_keeps_dashes(tmp_path, monkeypatch):
    src = tmp_path / "movie_en.srt"
    src.write_text(EN, encoding="utf-8")

    class FakeModels:
        def generate_content(self, model, contents, config):
            if "REVIEW the draft" in contents:  # fix id 1; id 2's "fix" adds a speaker dash -> must be rejected
                return SimpleNamespace(parsed=[tr_mod.Line(id=1, si="හොඳයි"), tr_mod.Line(id=2, si="- වැරදි")],
                                       text=None)
            items = json.loads(contents.split("Return a JSON array of {id, si}:\n")[1].split("\n")[0])
            return SimpleNamespace(parsed=[tr_mod.Line(id=x["id"], si="කෙටුම්පත") for x in items], text=None)

    monkeypatch.setattr(tr_mod.genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()))
    monkeypatch.setattr(tr_mod.Retriever, "search", lambda self, q, **kw: [])
    t = tr_mod.Translator(api_key="x", dataset_path=tmp_path / "none.jsonl", batch_size=2)
    out = t.translate_file(src, tmp_path / "out.si.srt", use_brief=False)
    assert [s.text for s in load_clean_srt(out)] == ["හොඳයි", "කෙටුම්පත", "කෙටුම්පත", "කෙටුම්පත"]


def test_spilled_detects_words_moved_across_split_sentence():
    from src.translator import _spilled
    batch = [(1, "The cow's gaze is my own,"), (2, "reminding me that we're all just one look, one meal away"),
             (3, "from the abyss.")]
    moved = {1: "ගවයෙක් මාව දිහා බලන් ඉන්නවා වගේ, මතක් කරලා දෙනවා අපි හැමෝම එක බැල්මකින්,",
             2: "එක වේලකින් ඈත් වෙලා ඉන්නේ කියලා", 3: "අගාධයකින්."}
    fine = {1: "ඒ හරකාගේ බැල්ම මගේම තමයි,", 2: "මතක් කරනවා අපි හැමෝම එක බැල්මක්, එක වේලක් දුරින්",
            3: "අගාධයේ ඉඳන්."}
    assert _spilled(batch, moved) == {1, 2} and _spilled(batch, fine) == set()


def test_learn_from_hand_edits_and_show_past_mistakes(tmp_path, monkeypatch):
    import pysrt
    from src.corrections import learn
    src = tmp_path / "movie_en.srt"
    src.write_text(EN, encoding="utf-8")
    store = tmp_path / "corrections.jsonl"
    prompts = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            prompts.append(contents)
            if "REVIEW the draft" in contents:
                return SimpleNamespace(parsed=[], text=None)
            items = json.loads(contents.split("Return a JSON array of {id, si}:\n")[1].split("\n")[0])
            return SimpleNamespace(parsed=[tr_mod.Line(id=x["id"], si="ඔබ කොහෙද යන්නේ") for x in items], text=None)

    monkeypatch.setattr(tr_mod.genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()))
    monkeypatch.setattr(tr_mod.Retriever, "search", tr_mod.Retriever.search)  # real search, empty dataset
    t = tr_mod.Translator(api_key="x", dataset_path=tmp_path / "none.jsonl", batch_size=4, corrections_path=store)
    out = t.translate_file(src, tmp_path / "out.si.srt", use_brief=False)
    assert (tmp_path / "out.si.machine.json").exists()
    assert not any("PAST MISTAKES" in p for p in prompts)  # nothing learned yet

    subs = pysrt.open(str(out), encoding="utf-8")
    subs[0].text = "ඔයා කොහෙද යන්නේ?"  # the human fix
    subs[1].text = "not sinhala"       # ignored: not clean Sinhala
    subs.save(str(out), encoding="utf-8")
    assert learn(out, store) == 1 and learn(out, store) == 0  # deduplicated

    prompts.clear()
    t.translate_file(src, tmp_path / "again.si.srt", use_brief=False)
    first = prompts[0]
    assert "PAST MISTAKES" in first and "WRONG: ඔබ කොහෙද යන්නේ" in first and "RIGHT: ඔයා කොහෙද යන්නේ?" in first
    assert any("PAST MISTAKES" in p and "REVIEW the draft" in p for p in prompts)


def test_call_turns_html_br_into_line_break():
    t = tr_mod.Translator.__new__(tr_mod.Translator)
    t.system = ""
    t._generate = lambda *a, **k: [tr_mod.Line(id=1, si="ඒක වැඩ කරයිද<br>මට අදහසක් නෑ"),
                                   tr_mod.Line(id=2, si="හරි<BR />යමු")]
    assert t._call("x") == {1: "ඒක වැඩ කරයිද\nමට අදහසක් නෑ", 2: "හරි\nයමු"}


def test_daily_quota_switches_to_fallback_model(monkeypatch):
    from google.genai import errors
    used = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            used.append(model)
            if model == "main-model":
                raise errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                                         "message": "GenerateRequestsPerDayPerProjectPerModel"}})
            return SimpleNamespace(parsed=[tr_mod.Line(id=1, si="හරි")], text=None)

    monkeypatch.setattr(tr_mod.genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()))
    t = tr_mod.Translator(api_key="x", model="main-model", dataset_path=tr_mod.Path("/nonexistent"))
    t.fallback_model, t.min_interval = "lite-model", 0
    assert t._call("x") == {1: "හරි"} and used == ["main-model", "lite-model"] and t.model == "lite-model"


def test_daily_quota_rotates_keys_before_fallback_model(monkeypatch):
    from google.genai import errors
    used, dead = [], {("k1", "main-model"), ("k2", "main-model")}
    calls = {"n": 0}

    def client(api_key):
        class FakeModels:
            def generate_content(self, model, contents, config):
                used.append((api_key, model))
                calls["n"] += 1
                # key 2 still has main-model quota for one request
                if (api_key, model) in dead and not (api_key == "k2" and calls["n"] == 2):
                    raise errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                                             "message": "GenerateRequestsPerDayPerProjectPerModel"}})
                return SimpleNamespace(parsed=[tr_mod.Line(id=1, si="හරි")], text=None)
        return SimpleNamespace(models=FakeModels())

    monkeypatch.setattr(tr_mod.genai, "Client", client)
    monkeypatch.setenv("GEMINI_API_KEY", "k1")
    monkeypatch.setenv("GEMINI_API_KEYS", "k2, k1")  # duplicates ignored
    t = tr_mod.Translator(model="main-model", dataset_path=tr_mod.Path("/nonexistent"))
    t.fallback_model, t.min_interval = "lite-model", 0
    assert len(t.clients) == 2
    t._call("a")  # k1 exhausted -> k2 main-model works
    t._call("b")  # k2 now exhausted too -> fallback model, back on k1
    assert used == [("k1", "main-model"), ("k2", "main-model"), ("k2", "main-model"), ("k1", "lite-model")]


def test_last_try_on_other_model_for_lines_that_keep_failing(monkeypatch):
    used = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            used.append(model)
            items = json.loads(contents.split("Return a JSON array of {id, si}:\n")[1].split("\n")[0])
            si = "துப்பாக்கி" if model == "lite-model" else "තුවක්කුව"  # lite keeps writing Tamil
            return SimpleNamespace(parsed=[tr_mod.Line(id=x["id"], si=si) for x in items], text=None)

    monkeypatch.setattr(tr_mod.genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()))
    monkeypatch.setenv("GEMINI_MODEL", "main-model")
    t = tr_mod.Translator(api_key="x", model="lite-model", dataset_path=tr_mod.Path("/nonexistent"), review=False)
    t.fallback_model, t.min_interval = "lite-model", 0
    assert t._translate_batch([(1, "Guns.")], [], []) == {1: "තුවක්කුව"}
    assert used == ["lite-model"] * 4 + ["main-model"] and t.model == "lite-model"


def test_fix_names_only_respells_vowel_sign_slips():
    from src.translator import _fix_names
    names = [{"en": "Thanos", "si": "තැනොස්"}, {"en": "Tony", "si": "ටෝනි"}, {"en": "Sam", "si": "සෑම්"}]
    assert _fix_names("To kill Thanos.", "තානොස්ව මරන්න.", names) == "තැනොස්ව මරන්න."  # ending kept
    assert _fix_names("Tony, Tony!", "ටොනි, ටොනි!", names) == "ටෝනි, ටෝනි!"
    assert _fix_names("Sam, every one.", "සෑම, හැම එකෙක්ම.", names) == "සෑම, හැම එකෙක්ම."  # 'every', not Sam
    assert _fix_names("Where is he?", "තානොස් කෝ?", names) == "තානොස් කෝ?"  # name not in the English


def test_missing_brief_terms_are_reasked(tmp_path, monkeypatch):
    prompts = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            prompts.append(contents)
            items = json.loads(contents.split("Return a JSON array of {id, si}:\n")[1].split("\n")[0])
            si = "පාෂාණ ටික හොයන්න." if "FIXED TERMS" in contents else "ගල් ටික හොයන්න."
            return SimpleNamespace(parsed=[tr_mod.Line(id=x["id"], si=si) for x in items], text=None)

    monkeypatch.setattr(tr_mod.genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()))
    t = tr_mod.Translator(api_key="x", dataset_path=tmp_path / "none.jsonl", review=False)
    t.min_interval, t.brief = 0, {"terms": [{"en": "stone", "si": "පාෂාණ"}], "names": []}
    assert t._translate_batch([(1, "Find the stones.")], [], []) == {1: "පාෂාණ ටික හොයන්න."}
    assert "stone = පාෂාණ" in prompts[1]


def test_tone_down_emphatic_nam_and_rough_commands():
    from src.translator import _tone_down
    assert _tone_down("I was scared.", "මං නම් බය වුණා.") == "මං බය වුණා."
    assert _tone_down("If you do it...", "ඔයා ඒක කරනවා නම්...") == "ඔයා ඒක කරනවා නම්..."  # conditional kept
    assert _tone_down("Wait. Open the door.", "ඉඳපන්. දොර ඇරපන්.") == "ඉන්න. දොර අරින්න."
    assert _tone_down("Close it.", "ඒක වහපන්.") == "ඒක වහන්න."
    assert _tone_down("Shut up and open it!", "කට වහලා ඇරපන්!") == "කට වහලා ඇරපන්!"  # rough English
    assert _tone_down("You, wait here.", "උඹ මෙතන ඉඳපන්.") == "උඹ මෙතන ඉඳපන්."  # deliberately rough line


def test_review_runs_on_review_model_and_quota_loss_does_not_stop_run(monkeypatch):
    from google.genai import errors
    used = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            used.append(model)
            if "REVIEW the draft" in contents:
                raise errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                                         "message": "GenerateRequestsPerDayPerProjectPerModel"}})
            items = json.loads(contents.split("Return a JSON array of {id, si}:\n")[1].split("\n")[0])
            return SimpleNamespace(parsed=[tr_mod.Line(id=x["id"], si="හරි") for x in items], text=None)

    monkeypatch.setattr(tr_mod.genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()))
    t = tr_mod.Translator(api_key="x", model="main-model", dataset_path=tr_mod.Path("/nonexistent"))
    t.fallback_model = t.review_model = "lite-model"
    t.min_interval = 0
    assert t._translate_batch([(1, "Okay.")], [], []) == {1: "හරි"}
    assert used == ["main-model", "lite-model"] and t.model == "main-model"  # review quota gone, run continues


def test_speaker_tags_become_hints_not_text(tmp_path, monkeypatch):
    from src.utils import speakers
    assert speakers("[Kiki] I can explain.") == "Kiki"
    assert speakers("-[woman] That.\n-[Kiki] The AC broke.") == "? / Kiki"
    assert speakers("[Dalton laughs] Yes.") == "Dalton" and speakers("JOHN: Hi.") == "John"
    assert speakers("[door slams]") == "" and speakers("Kiki!") == ""
    src = tmp_path / "m_en.srt"
    src.write_text("1\n00:00:01,000 --> 00:00:02,000\n[Kiki] I can explain.\n\n"
                   "2\n00:00:03,000 --> 00:00:04,000\nWhat is that?\n", encoding="utf-8")
    prompts = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            prompts.append(contents)
            items = json.loads(contents.split("Return a JSON array of {id, si}:\n")[1].split("\n")[0])
            return SimpleNamespace(parsed=[tr_mod.Line(id=x["id"], si="Kiki: මට කියන්න පුළුවන්.") for x in items],
                                   text=None)

    monkeypatch.setattr(tr_mod.genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()))
    t = tr_mod.Translator(api_key="x", dataset_path=tmp_path / "none.jsonl", review=False)
    t.min_interval = 0
    out = t.translate_file(src, tmp_path / "m.si.srt", use_brief=False)
    first = json.loads(prompts[0].split("Return a JSON array of {id, si}:\n")[1].split("\n")[0])
    assert first[0]["speaker"] == "Kiki" and "speaker" not in first[1]
    assert load_clean_srt(out)[0].text == "මට කියන්න පුළුවන්."  # copied label removed


def test_ranked_model_list_moves_down_on_daily_quota(monkeypatch):
    from google.genai import errors
    used, dead = [], {"model-a"}

    class FakeModels:
        def generate_content(self, model, contents, config):
            used.append(model)
            if model in dead:
                raise errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                                         "message": "GenerateRequestsPerDayPerProjectPerModel"}})
            return SimpleNamespace(parsed=[tr_mod.Line(id=1, si="හරි")], text=None)

    monkeypatch.setattr(tr_mod.genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()))
    t = tr_mod.Translator(api_key="x", model="model-a, model-b", dataset_path=tr_mod.Path("/nonexistent"))
    t.fallback_model, t.min_interval = "lite-model", 0
    assert t.models == ["model-a", "model-b"]
    t._call("x")
    dead.add("model-b")
    t._call("y")
    assert used == ["model-a", "model-b", "model-b", "lite-model"] and t.model == "lite-model"


# ---- failure handling: a fake Gemini that answers per (key, model) --------------------------------
def _daily():
    from google.genai import errors
    return errors.ClientError(429, {"error": {"code": 429, "message": "GenerateRequestsPerDayPerProjectPerModel"}})


def _busy(code=503):
    from google.genai import errors
    return errors.APIError(code, {"error": {"code": code, "message": "busy"}})


def _answer(contents, si="හරි"):
    items = json.loads(contents.split("{id, si}:\n")[1].split("\n")[0]) if "{id, si}:\n" in contents else []
    return SimpleNamespace(parsed=[tr_mod.Line(id=x["id"], si=si) for x in items], text=None)


def _translator(monkeypatch, reply, models="m1,m2", keys=("k1", "k2"), **kw):
    """reply(key, model, contents, config) -> response or exception. Returns translator, call log, waits."""
    calls, waits = [], []

    def client(api_key):
        def generate_content(model, contents, config):
            calls.append((api_key, model))
            r = reply(api_key, model, contents, config)
            if isinstance(r, Exception):
                raise r
            return r
        return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

    monkeypatch.setattr(tr_mod.genai, "Client", client)
    monkeypatch.setattr(tr_mod.time, "sleep", lambda s: waits.append(s) if s > 1 else None)
    monkeypatch.setenv("GEMINI_API_KEY", keys[0])
    monkeypatch.setenv("GEMINI_API_KEYS", ",".join(keys[1:]))
    none = tr_mod.Path("/nonexistent")
    t = tr_mod.Translator(model=models, dataset_path=none, corrections_path=none,
                          tmdb=SimpleNamespace(lookup=lambda *a: None), **{"review": False, **kw})
    t.fallback_model = t.review_model = t.brief_model = "lite"
    return t, calls, waits


def _srt(path, *lines):
    path.write_text("\n".join(f"{i}\n00:00:{i:02d},000 --> 00:00:{i:02d},900\n{t}\n" for i, t in enumerate(lines, 1)),
                    encoding="utf-8")
    return path


def test_many_exhausted_models_still_reach_the_fallback(monkeypatch):
    models = ",".join(f"m{i}" for i in range(5))
    t, calls, _ = _translator(monkeypatch, lambda k, m, c, g: _answer(c) if m == "lite" else _daily(), models)
    assert t._translate_batch([(1, "Hi.")], [], []) == {1: "හරි"} and calls[-1] == ("k1", "lite")
    n = len(calls)
    t._translate_batch([(1, "Hi.")], [], [])
    assert len(calls) == n + 1  # known-empty quotas aren't tried again


def test_minute_limit_uses_the_other_key_without_waiting(monkeypatch):
    t, calls, waits = _translator(monkeypatch, lambda k, m, c, g: _busy(429) if k == "k1" else _answer(c))
    assert t._translate_batch([(1, "Hi.")], [], []) == {1: "හරි"}
    assert calls == [("k1", "m1"), ("k2", "m1")] and not waits


def test_overloaded_model_hands_the_request_to_the_next(monkeypatch):
    t, calls, waits = _translator(monkeypatch, lambda k, m, c, g: _busy() if m == "m1" else _answer(c))
    assert t._translate_batch([(1, "Hi.")], [], []) == {1: "හරි"}
    assert calls[-1][1] == "m2" and sum(waits) == 30 and t.model == "m1"  # only this request moved


def test_failing_review_or_brief_does_not_stop_the_film(tmp_path, monkeypatch):
    def reply(k, m, c, g):
        if m == "lite":
            return _busy()
        return SimpleNamespace(parsed=tr_mod.Brief(setting="", tone="", names=[], relationships=[], terms=[]),
                               text=None) if g.response_schema is tr_mod.Brief else _answer(c)
    t, calls, waits = _translator(monkeypatch, reply, review=True)
    out = t.translate_file(_srt(tmp_path / "a.srt", "Hi."), tmp_path / "new" / "a.si.srt")  # new folder too
    assert load_clean_srt(out)[0].text == "හරි" and (tmp_path / "new" / "a.si.brief.json").exists()
    assert t.model == "m1" and sum(waits) <= 60


def test_blocked_line_does_not_lose_its_batch(monkeypatch):
    t, calls, _ = _translator(monkeypatch, lambda k, m, c, g:
                              SimpleNamespace(parsed=None, text=None) if "BLOCKED" in c.split("{id, si}:\n")[1].split("\n")[0]
                              else _answer(c))
    lines = [(i, "BLOCKED" if i == 5 else "Hi.") for i in range(1, 9)]
    assert sorted(t._translate_batch(lines, [], [])) == [1, 2, 3, 4, 6, 7, 8] and len(calls) < 15


def test_new_quota_day_starts_at_the_best_model_again(tmp_path, monkeypatch):
    t, calls, _ = _translator(monkeypatch, lambda k, m, c, g: _answer(c))
    t.model, t._exhausted, t._quota_day = "lite", {(0, "m1"), (1, "m1")}, None
    t.translate_file(_srt(tmp_path / "a.srt", "Hi."), tmp_path / "a.si.srt", use_brief=False)
    assert calls[0] == ("k1", "m1")


def test_resume_reuses_only_lines_whose_english_is_unchanged(tmp_path, monkeypatch):
    t, calls, _ = _translator(monkeypatch, lambda k, m, c, g: _answer(c))
    (tmp_path / "a.si.partial.json").write_text(json.dumps({"1": ["Hi.", "ආයුබෝවන්"], "2": ["Old line.", "පරණ"]}))
    out = t.translate_file(_srt(tmp_path / "a.srt", "Hi.", "New line.", "1984."), tmp_path / "a.si.srt", use_brief=False)
    assert [s.text for s in load_clean_srt(out)] == ["ආයුබෝවන්", "හරි", "1984."] and len(calls) == 1


def test_retry_and_review_never_make_a_line_worse(monkeypatch):
    t, calls, _ = _translator(monkeypatch, lambda k, m, c, g:
                              SimpleNamespace(parsed=[tr_mod.Line(id=1, si="ගල් කෝ?")], text=None) if "REVIEW" in c
                              else _answer(c, "பாறை" if "FIXED TERMS" in c else "මැණික් කෝ?"), review=True)
    t.brief = {"terms": [{"en": "stone", "si": "පාෂාණ"}]}
    assert t._translate_batch([(1, "Where are the stones?")], [], [])[1] in ("මැණික් කෝ?", "ගල් කෝ?")
    assert len(calls) == 3  # draft, one term retry (Tamil answer ignored), review
    t.review, t.brief = True, {"terms": [{"en": "stone", "si": "මැණික්"}]}
    assert t._translate_batch([(1, "Where are the stones?")], [], []) == {1: "මැණික් කෝ?"}  # review may not drop it


def test_batches_end_at_sentence_ends():
    lines = [(i, "and so" if i in (20, 21) else "Yes.") for i in range(1, 51)]
    assert tr_mod._batches(lines, 20) == [(0, 22), (22, 42), (42, 50)]
    assert not tr_mod._runs_on("No, we don't have time for--") and tr_mod._runs_on("If you go")


def test_tone_down_leaves_if_and_other_words_alone():
    assert tr_mod._tone_down("If I were you...", "මම ඔයා නම්...") == "මම ඔයා නම්..."
    assert tr_mod._tone_down("I like Japanese food.", "මම ජපන් කෑමට කැමතියි.") == "මම ජපන් කෑමට කැමතියි."
    assert tr_mod._tone_down("Eat. Drink.", "කාපන්. බීපන්.") == "කන්න. බොන්න."


def test_editing_a_line_again_replaces_its_correction(tmp_path):
    from src.corrections import add
    store, fix = tmp_path / "c.jsonl", {"text_input": "Hi.", "wrong": "x", "source": "a"}
    assert add([{**fix, "output": "හායි"}], store) == 1 and add([{**fix, "output": "හලෝ"}], store) == 1
    assert add([{**fix, "output": "හලෝ"}], store) == 0
    assert [json.loads(x)["output"] for x in store.read_text(encoding="utf-8").splitlines()] == ["හලෝ"]


def test_spoken_only_retriever_indexes_spoken_films(tmp_path):
    rows = [{"text_input": f"line {i}", "output": o, "source": src} for i in range(20)
            for src, o in (("spoken", "ඔයා යන්නෙ"), ("standard", "ඔයා යන්නේ"))]
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    assert {x["source"] for x in Retriever(p, spoken_only=True).pairs} == {"spoken"} and len(Retriever(p)) == 40


def test_tmdb_uses_ipv4_only():
    import socket

    import urllib3.util.connection

    import src.movie_context  # noqa: F401  (sets the flag on import)
    assert urllib3.util.connection.allowed_gai_family() == socket.AF_INET
