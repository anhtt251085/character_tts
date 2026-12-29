import json

import numpy as np
import pytest

from bench import cases, report, run
from bench.adapters.base import Unsupported
from bench.io import load_config, read_jsonl, write_jsonl
from bench.metrics.audio import audio_checks
from bench.metrics.stats import cluster_ci
from bench.metrics.text import best_error, error_rate, expand

PROMPTS = read_jsonl(cases.PROMPTS)


def test_vietnamese_diacritics_count_but_tone_placement_does_not():
    assert error_rate("mà", "má", "vi") == 1
    assert error_rate("Thuỳ hoà", "thùy hòa.", "vi") == 0
    assert error_rate("quý", "qúy", "vi") == 1  # not a placement variant


def test_japanese_uses_characters_and_english_words():
    assert error_rate("箸を買った。", "橋を買った", "ja") == pytest.approx(1 / 5)
    assert error_rate("at seven", "at eleven", "en") == 0.5


def test_best_error_accepts_written_spoken_and_variant_forms():
    p = next(p for p in PROMPTS if p["prompt_id"] == "vi_05")
    for form in (p["text"], p["spoken_text"], *(f for v in p["allowed_variants"] for f in expand(v))):
        assert best_error(p, form) == 0
    assert best_error(p, "Mã đặt chỗ là năm bảy ba, lúc bảy giờ ba mươi.") > 0


def test_mixed_digits_and_words_are_spelling_but_a_wrong_number_is_an_error():
    by_id = {p["prompt_id"]: p for p in PROMPTS}
    assert expand("a {b|{c|d} e}") == ["a b", "a c e", "a d e"]
    for pid, same, wrong in (
        ("vi_05", "Mã đặt chỗ là 572 lúc bảy giờ ba mươi", "Mã đặt chỗ là 573 lúc bảy giờ ba mươi"),
        ("en_05", "The total is 27.50 dollars.", "The total is 27.15 dollars."),
        ("ja_08", "合計は3800円、重さは二点五キロです。", "合計は1800円、重さは2.5キロです。"),
    ):
        assert best_error(by_id[pid], same) == 0
        assert best_error(by_id[pid], wrong) > 0
    for p in PROMPTS:
        for v in p["allowed_variants"]:
            assert not any(c in f for f in expand(v) for c in "{}|")


def test_ci_needs_two_speakers():
    assert cluster_ci([1, 2, 3], ["a"] * 3) == (2.0, None)
    mean, (lo, hi) = cluster_ci([0, 0, 1, 1], ["a", "a", "b", "b"])
    assert mean == 0.5 and lo == 0 and hi == 1


def test_audio_checks_find_silence_and_clipping():
    sr = 1000
    x = np.concatenate([np.zeros(200), np.ones(300), np.zeros(500), np.ones(100)]).astype("float32")
    got = audio_checks(x, sr)
    assert got["lead_silence_s"] == 0.2 and got["longest_silence_s"] == 0.5
    assert got["clipped_fraction"] == pytest.approx(400 / 1100, abs=1e-5)


@pytest.fixture
def references(tmp_path):
    rows = []
    for spk in ("P_DEV_01", "P_DEV_02"):
        for sec, cond in ((3, "clean"), (10, "clean"), (30, "clean"), (10, "noisy")):
            name = f"{spk}_{sec}_{cond}.wav"
            (tmp_path / name).write_bytes(name.encode())
            rows.append(dict(reference_group=name, speaker_id=spk, lang="vi", seconds=sec, condition=cond, path=name,
                             text="x", session_id="s1", rights_id="g1", split="dev"))
    write_jsonl(tmp_path / "references.jsonl", rows)
    return tmp_path / "references.jsonl", rows


def test_e0_and_e1_counts_match_the_spec(references):
    refs = cases.load_references(references[0])
    assert len(cases.build("E0", PROMPTS, refs)) == 10
    e1 = cases.build("E1", PROMPTS, refs)
    assert sum(c["variant"] == "ref10" for c in e1) == 24
    assert len(e1) == 24 + 2 * 4 * 4
    assert len({c["case_id"] for c in e1}) == len(e1)


@pytest.mark.parametrize("change", [{"split": "locked_test"}, {"rights_id": None}])
def test_locked_or_unconsented_references_are_refused(references, change):
    path, rows = references
    write_jsonl(path, [{**rows[0], **change}])
    with pytest.raises(ValueError):
        cases.load_references(path)


class Fake:
    sample_rate, uses_ref_text = 1000, True

    def __init__(self, result):
        self.result, self.calls = result, 0

    def prepare_reference(self, ref):
        return ref

    def style_text(self, req):
        return None

    def synthesize(self, req, ref):
        self.calls += 1
        self.request = req
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.mark.parametrize("result,status", [
    (np.ones(2000, "float32"), "ok"), (np.zeros(2000, "float32"), "malformed"), (np.zeros(0, "float32"), "malformed"),
    (RuntimeError("CUDA out of memory"), "oom"), (Unsupported("x"), "unsupported"), (RuntimeError("x"), "error"),
])
def test_every_case_gives_one_row_and_one_attempt(references, tmp_path, result, status):
    from types import SimpleNamespace

    case = cases.build("E0", PROMPTS, cases.load_references(references[0]))[0]
    (tmp_path / "wav").mkdir()
    fake = Fake(result)
    args = SimpleNamespace(stream=False, spoken_text=False, timeout=5, audio_only=False, device="cpu")
    row = run.run_case(fake, {"id": "X", "locales": ["vi"], "style": False}, case, args, {}, tmp_path)
    assert row["status"] == status and fake.calls == 1
    assert not set(run.NOT_SENT) & set(row)  # answers never leave the case list
    json.dumps(row)


def test_spoken_text_track_sends_the_normalized_form(references, tmp_path):
    from types import SimpleNamespace

    case = next(c for c in cases.build("E0", PROMPTS, cases.load_references(references[0])) if c["prompt_id"] == "vi_05")
    (tmp_path / "wav").mkdir()
    for spoken, key in ((False, "text"), (True, "spoken_text")):
        fake = Fake(np.ones(2000, "float32"))
        args = SimpleNamespace(stream=False, spoken_text=spoken, timeout=5, audio_only=False, device="cpu")
        row = run.run_case(fake, {"id": "X", "locales": ["vi"], "style": False}, case, args, {}, tmp_path)
        assert fake.request.text == case[key] and row["text_track"] == ("spoken" if spoken else "raw")


def test_report_keeps_failures_in_the_denominator(tmp_path):
    base = dict(lang="vi", speaker_id="a")
    write_jsonl(tmp_path / "scores.jsonl", [{**base, "case_id": "1", "status": "ok", "asr_error": 0.1,
                                             "asr2_error": 0.3},
                                            {**base, "case_id": "2", "status": "oom", "error": "x"}])
    text = report.summarise([tmp_path])
    assert "1/2" in text and "`2`: oom" in text
    assert "| 0.100 | 0.300 |" in text  # both recognisers are shown, never averaged
    header, rule, *body = text.splitlines()[:3]
    assert header.count("|") == rule.count("|") == body[0].count("|")


def test_registry_is_pinned_and_hidden_retries_are_off():
    for c in load_config("candidates").values():
        assert len(c["revision"]) == 40 and len(c["code"]["commit"]) == 40
    s = load_config("settings")
    assert s["vcp2"]["retry_badcase"] is False and s["vnt3"]["babble_retries"] == 0


def test_listening_pack_is_blind_and_joins_back(references, tmp_path):
    import csv

    import soundfile as sf
    from bench import listen

    refs = cases.load_references(references[0])
    tone = np.sin(np.arange(48000) / 20).astype("float32")
    for r in refs:
        sf.write(r["path"], 0.01 * tone, 48000)
    case_list = cases.build("E1", PROMPTS, refs)
    write_jsonl(tmp_path / "cases.jsonl", case_list)
    runs = []
    for model in ("E1_VCP2", "E1_VNT3"):
        folder = tmp_path / model
        (folder / "wav").mkdir(parents=True)
        rows = [{**{k: c[k] for k in ("case_id", "lang", "variant", "speaker_id", "style")}, "model": model[3:],
                 "status": "ok", "wav": f"wav/{c['case_id']}.wav"} for c in case_list]
        rows[0]["status"] = "timeout"
        for r in rows:
            sf.write(folder / r["wav"], 0.5 * tone, 48000)
        write_jsonl(folder / "results.jsonl", rows)
        runs.append(folder)
    pack = tmp_path / "pack"
    listen.build(runs, tmp_path / "cases.jsonl", pack, "vi", ["ref10"], 0)
    page = (pack / "index.html").read_text()
    assert not any(s in page for s in ("VCP2", "VNT3", "P_DEV", "__ITEMS__"))
    key = json.loads((tmp_path / "pack.key.json").read_text())
    assert len(key) == 2 * 23 and not list(pack.glob("**/*key*"))
    levels = [np.sqrt((sf.read(f)[0] ** 2).mean()) for f in (pack / "audio").iterdir()]
    assert max(levels) / min(levels) < 1.01
    with open(tmp_path / "r.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "naturalness", "accent", "similarity", "style", "tags"])
        for item, k in key.items():
            w.writerow([item, 4 if k["model"] == "VCP2" else 2, 3, 3, k["style"], ""])
    table = listen.summarise([tmp_path / "r.csv"], tmp_path / "pack.key.json")
    assert "| E1_VCP2 | 23 | 4.00 [4.00, 4.00]" in table and "| E1_VNT3 | 23 | 2.00" in table and "100.00%" in table
