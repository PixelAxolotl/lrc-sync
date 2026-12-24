import sys
import types

import accurate
import aligner
from aligner import LineTimestamp, WordTimestamp

OPTIONS = dict(temperature=0.0, beam_size=None, best_of=None, initial_prompt=None,
               fallback_temperatures=(0.2,), drop_looped=True)
MATCH = dict(similarity_mode="bigram", accept_threshold=0.4, interpolate_fallback=True)


def refine(monkeypatch, mms, backend):
    monkeypatch.setattr(accurate, "mms_line_starts", mms)
    monkeypatch.setattr(aligner, "get_backend", lambda method: backend)
    result = aligner.AlignmentResult()
    lines = [LineTimestamp("hello there", 1.0)]
    words = [WordTimestamp("hello", 1.0, 1.4), WordTimestamp("there", 1.5, 2.0)]
    out = aligner._refine_lines(result, "x.wav", ["hello there"], lines, words,
                                [(0, 1)], "en", "large-v3-turbo", "stable-ts",
                                None, OPTIONS, MATCH)
    return result, out, words


def backend_at(start):
    def backend(*args, **kwargs):
        return [WordTimestamp("hello", start, start + 0.4),
                WordTimestamp("there", start + 0.5, start + 1.0)]
    return backend


def test_line_takes_middle_start_and_words_move_with_it(monkeypatch):
    result, (lines, words), originals = refine(
        monkeypatch, lambda *a: [2.0], backend_at(3.0))
    assert lines[0].start == 2.0
    assert [w.start for w in words] == [2.0, 2.5]
    assert originals[0].start == 1.0  # cached words are not edited
    assert result.warnings == []


def test_failure_keeps_normal_result(monkeypatch):
    def broken(*args):
        raise OSError("no network")
    result, (lines, words), _ = refine(monkeypatch, broken, backend_at(3.0))
    assert lines[0].start == 1.0
    assert "no network" in result.warnings[0]


def test_cancel_passes_through(monkeypatch):
    def cancelled(*args):
        raise RuntimeError("Cancelled")
    try:
        refine(monkeypatch, cancelled, backend_at(3.0))
    except RuntimeError as exc:
        assert str(exc) == "Cancelled"
    else:
        raise AssertionError("cancel was swallowed")


def test_middle_starts_skips_missing():
    assert accurate.middle_starts([1.0, 4.0], [3.0, 6.0], [2.0, None]) == [2.0, 5.0]


def test_second_model_differs_from_chosen():
    assert accurate.second_model("large-v3-turbo") == "base"
    assert accurate.second_model("base") == "small"
    assert accurate.second_model("base.en") == "small"


def test_romanizes_latin_and_hangul_without_extra_packages():
    romanize = accurate._make_romanizer("en")
    assert romanize("Canción, don’t!") == "canciondon't"
    assert romanize("한글") == "hangeul"
    assert accurate.missing_packages("한글 hello", "ko") == []


def test_pair_of_models_stays_loaded(monkeypatch):
    from backends import stablets_backend as sb

    fake = types.SimpleNamespace(load_faster_whisper=lambda *a, **k: object())
    monkeypatch.setitem(sys.modules, "stable_whisper", fake)  # not installed in CI
    monkeypatch.setattr(aligner, "_already_downloaded", lambda name: True)
    monkeypatch.setattr(sb, "_MODEL_CACHE", {})
    monkeypatch.setattr(sb, "_PAIR", set())
    turbo = sb._load_model("large-v3-turbo")
    sb.keep_together("large-v3-turbo", "base")
    sb._load_model("base")
    assert sb._load_model("large-v3-turbo") is turbo
    assert set(sb._MODEL_CACHE) == {"large-v3-turbo", "base"}
    sb._load_model("medium")
    assert set(sb._MODEL_CACHE) == {"medium"}
