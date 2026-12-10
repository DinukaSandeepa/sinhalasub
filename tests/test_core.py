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
            calls.append(contents)
            items = json.loads(contents.split("Return a JSON array of {id, si}:\n")[1].split("\n")[0])
            # first call skips the last id to exercise the re-ask path
            if len(calls) == 1:
                items = items[:-1]
            lines = [tr_mod.Line(id=x["id"], si=f"සිංහල {x['id']}\\nදෙවන") for x in items]
            return SimpleNamespace(parsed=lines, text=None)

    monkeypatch.setattr(tr_mod.genai, "Client", lambda api_key: SimpleNamespace(models=FakeModels()))
    t = tr_mod.Translator(api_key="x", dataset_path=tmp_path / "none.jsonl", batch_size=2)
    out = t.translate_file(src, tmp_path / "out.si.srt")

    subs = load_clean_srt(out)
    assert len(subs) == 4  # [door slams] cue dropped
    assert [s.text for s in subs] == [f"සිංහල {i}\nදෙවන" for i in range(1, 5)]
    assert "CONTEXT (previous lines" in calls[-1]
