import json
import sys
import types

from aligner import (
    LineTimestamp,
    WordTimestamp,
    _contains_cjk,
    _is_looped_segment,
    _normalize,
    format_lrc,
    words_to_json,
)


def test_format_lrc_basic():
    lines = [LineTimestamp(line="Hello", start=61.5)]
    assert format_lrc(lines) == "[01:01.50]Hello\n"


def test_format_lrc_applies_offset():
    lines = [LineTimestamp(line="Hi", start=1.0)]
    assert format_lrc(lines, offset=0.5) == "[00:01.50]Hi\n"


def test_format_lrc_offset_clamps_to_zero():
    lines = [LineTimestamp(line="Hi", start=1.0)]
    assert format_lrc(lines, offset=-5.0) == "[00:00.00]Hi\n"


def test_format_lrc_merges_consecutive():
    lines = [
        LineTimestamp(line="A", start=1.0),
        LineTimestamp(line="B", start=1.005),
    ]
    assert format_lrc(lines, merge_consecutive=True) == "[00:01.00]A / B\n" or format_lrc(lines, merge_consecutive=True) == "[00:01.01]A / B\n"


def test_format_lrc_no_merge_by_default():
    """Rapid-fire lines sharing a timestamp (e.g. a song opening) must
    stay on their own LRC lines, not collapse into "A / B"."""
    lines = [
        LineTimestamp(line="We all lie", start=0.0),
        LineTimestamp(line="Tell you the truth", start=0.0),
        LineTimestamp(line="Sometimes we laugh and easily lie", start=0.0),
    ]
    assert format_lrc(lines) == (
        "[00:00.00]We all lie\n"
        "[00:00.00]Tell you the truth\n"
        "[00:00.00]Sometimes we laugh and easily lie\n"
    )


def test_format_lrc_empty():
    assert format_lrc([]) == ""


def test_words_to_json_roundtrip():
    words = [WordTimestamp(word="hey", start=0.0, end=0.5)]
    data = json.loads(words_to_json(words))
    assert data["words"][0]["word"] == "hey"
    assert data["words"][0]["start"] == 0.0
    assert data["words"][0]["end"] == 0.5


def test_contains_cjk():
    assert _contains_cjk("こんにちは")
    assert _contains_cjk("你好")
    assert not _contains_cjk("hello world")


def test_normalize_lowercases_and_strips_punctuation():
    assert _normalize("Hello,") == "hello"
    assert _normalize("  World! ") == "world"


def _make_local_model(models_dir, name, with_weights=True):
    local = models_dir / name
    local.mkdir(parents=True)
    if with_weights:
        # Real weights are hundreds of MB; the check ignores 0-byte and
        # placeholder files, so write just over the 1 MB threshold.
        (local / "model.bin").write_bytes(b"w" * 1_000_001)
    else:
        (local / "config.json").write_text("{}")  # partial/interrupted download
    return local


def test_model_source_returns_local_folder_when_weights_present(tmp_path, monkeypatch):
    import aligner
    monkeypatch.setattr(aligner, "_LOCAL_MODELS_DIR", tmp_path)
    local = _make_local_model(tmp_path, "small", with_weights=True)
    assert aligner._model_source("small") == str(local)


def test_model_source_returns_id_when_folder_has_no_weights(tmp_path, monkeypatch):
    import aligner
    monkeypatch.setattr(aligner, "_LOCAL_MODELS_DIR", tmp_path)
    _make_local_model(tmp_path, "large-v3", with_weights=False)
    # A folder without model.bin must not shadow the real download.
    assert aligner._model_source("large-v3") == "large-v3"


def test_already_downloaded_true_for_local_weights(tmp_path, monkeypatch):
    import aligner
    monkeypatch.setattr(aligner, "_LOCAL_MODELS_DIR", tmp_path)
    _make_local_model(tmp_path, "small", with_weights=True)
    assert aligner._already_downloaded("small") is True


def test_already_downloaded_ignores_other_models_cache_dir(tmp_path, monkeypatch):
    import aligner
    monkeypatch.setattr(aligner, "_LOCAL_MODELS_DIR", tmp_path)
    # The turbo cache dir contains "large-v3" as a substring — must not satisfy it.
    (tmp_path / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo").mkdir()
    assert aligner._already_downloaded("large-v3") is False


def test_already_downloaded_true_for_matching_hf_cache(tmp_path, monkeypatch):
    import aligner
    # The model table comes from faster-whisper, which CI does not install.
    utils = types.ModuleType("faster_whisper.utils")
    utils._MODELS = {"large-v3": "Systran/faster-whisper-large-v3"}
    monkeypatch.setitem(sys.modules, "faster_whisper", types.ModuleType("faster_whisper"))
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", utils)
    monkeypatch.setattr(aligner, "_LOCAL_MODELS_DIR", tmp_path)
    snap = tmp_path / "models--Systran--faster-whisper-large-v3" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "model.bin").write_bytes(b"w" * 1_000_001)
    assert aligner._already_downloaded("large-v3") is True


def test_already_downloaded_false_for_empty_hf_snapshot(tmp_path, monkeypatch):
    import aligner
    monkeypatch.setattr(aligner, "_LOCAL_MODELS_DIR", tmp_path)
    # An interrupted download leaves the folder but no weights.
    (tmp_path / "models--Systran--faster-whisper-large-v3"
     / "snapshots" / "abc").mkdir(parents=True)
    assert aligner._already_downloaded("large-v3") is False


class _FakeInfo:
    duration = 10.0


class _FakeModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, wav_path, **kwargs):
        self.calls.append(kwargs)
        return iter([]), _FakeInfo()


def test_transcribe_disables_condition_on_previous_text(monkeypatch):
    """Conditioning on prior text lets a hallucination loop for the whole
    track on sung audio, collapsing alignment — it must be disabled."""
    import aligner

    fake = _FakeModel()
    monkeypatch.setattr(aligner, "_load_whisper_model", lambda *a, **k: fake)

    aligner.transcribe_with_whisper("dummy.wav", model_size="medium", language="ja")

    assert fake.calls, "transcribe was never called"
    assert fake.calls[0].get("condition_on_previous_text") is False


def test_is_looped_segment_detects_credits_loop():
    loop = ["作詞", "・", "作曲", "・"] + ["歌", "詞", "・"] * 20
    assert _is_looped_segment(loop) is True


def test_is_looped_segment_keeps_real_lyrics():
    assert _is_looped_segment(["大嫌い", "嘘じゃない", "ああ", "鎧", "愛したい", "誰"]) is False
    # Short legit chorus repeats are below the word-count floor.
    assert _is_looped_segment(["go", "carry", "on", "carry", "on"]) is False


def test_transcribe_uses_temperature_fallback_tuple(monkeypatch):
    """A single temperature=0.0 disables faster-whisper's compression-ratio
    fallback, so repetition loops survive. Must pass a tuple instead."""
    import aligner

    fake = _FakeModel()
    monkeypatch.setattr(aligner, "_load_whisper_model", lambda *a, **k: fake)

    aligner.transcribe_with_whisper("dummy.wav", model_size="medium", language="ja")

    assert fake.calls, "transcribe was never called"
    temps = fake.calls[0].get("temperature")
    assert isinstance(temps, tuple) and temps[0] == 0.0 and len(temps) > 1
    assert fake.calls[0].get("compression_ratio_threshold") == 2.4


class _FakeWord:
    def __init__(self, word, start=0.0, end=0.1, probability=0.9):
        self.word = word
        self.start = start
        self.end = end
        self.probability = probability


class _FakeSeg:
    def __init__(self, words, end=1.0):
        self.words = [_FakeWord(w, i * 0.1, i * 0.1 + 0.1) for i, w in enumerate(words)]
        self.end = end


class _FakeLoopModel(_FakeModel):
    def transcribe(self, wav_path, **kwargs):
        self.calls.append(kwargs)
        loop = ["歌", "詞", "・"] * 10
        real = ["大嫌い", "嘘じゃない", "ああ", "鎧", "愛したい", "誰"]
        return iter([_FakeSeg(loop), _FakeSeg(real)]), _FakeInfo()


def _write_wav(path, channels=1, rate=16000, width=2, frames=1600):
    """Write a minimal WAV matching ffmpeg's output format."""
    import wave

    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * frames * channels)
    return str(path)


class _AudioRecordingModel(_FakeModel):
    """Records the first positional arg handed to transcribe()."""

    def transcribe(self, audio, **kwargs):
        self.audio_arg = audio
        self.calls.append(kwargs)
        return iter([]), _FakeInfo()


def test_transcribe_passes_array_not_path(tmp_path, monkeypatch):
    """faster-whisper decodes a path with PyAV, whose av.open() signature
    changed (it dropped metadata_errors). The pipeline already holds the
    exact 16kHz mono s16 audio decode_audio would return, so it must be
    handed over as an array and PyAV must stay out of the loop."""
    import numpy as np

    import aligner

    wav = _write_wav(tmp_path / "a.wav")
    fake = _AudioRecordingModel()
    monkeypatch.setattr(aligner, "_load_whisper_model", lambda *a, **k: fake)

    aligner.transcribe_with_whisper(wav, model_size="tiny", language="en")

    assert isinstance(fake.audio_arg, np.ndarray), (
        f"expected a numpy array, got {type(fake.audio_arg).__name__}"
    )
    assert fake.audio_arg.dtype == np.float32
    assert fake.audio_arg.shape == (1600,)


def test_detect_language_tiny_passes_array_not_path(tmp_path, monkeypatch):
    import numpy as np

    import aligner

    wav = _write_wav(tmp_path / "b.wav")
    seen = {}

    class _TinyModel:
        def detect_language(self, audio):
            seen["audio"] = audio
            return ("ja", 0.9, None)

    monkeypatch.setitem(aligner._MODEL_CACHE, "tiny", _TinyModel())

    lang, prob = aligner.detect_language_tiny(wav)

    assert (lang, prob) == ("ja", 0.9)
    assert isinstance(seen["audio"], np.ndarray), (
        f"expected a numpy array, got {type(seen['audio']).__name__}"
    )


def test_load_wav_mono16k_rejects_other_formats(tmp_path):
    """Only the exact format decode_audio reproduces can be pre-loaded;
    anything else must fall back to letting faster-whisper decode it."""
    import aligner

    ok = aligner._load_wav_mono16k(_write_wav(tmp_path / "ok.wav"))
    assert ok is not None and ok.shape == (1600,)

    # Wrong sample rate / channels / bit depth must not be silently loaded:
    # the array would not match what faster-whisper expects.
    assert aligner._load_wav_mono16k(_write_wav(tmp_path / "rate.wav", rate=44100)) is None
    assert aligner._load_wav_mono16k(_write_wav(tmp_path / "stereo.wav", channels=2)) is None
    assert aligner._load_wav_mono16k(_write_wav(tmp_path / "wide.wav", width=4)) is None

    # Missing / unreadable file must not raise.
    assert aligner._load_wav_mono16k(str(tmp_path / "nope.wav")) is None


def test_load_wav_mono16k_scales_int16_to_float32(tmp_path):
    import wave

    import aligner
    import numpy as np

    path = tmp_path / "scale.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.array([0, 16384, -32768, 32767], dtype="<i2").tobytes())

    out = aligner._load_wav_mono16k(str(path))

    assert out.dtype == np.float32
    assert out[0] == 0.0
    assert abs(out[1] - 0.5) < 1e-6
    assert out[2] == -1.0


def test_transcribe_skips_looped_segments(monkeypatch):
    import aligner

    fake = _FakeLoopModel()
    monkeypatch.setattr(aligner, "_load_whisper_model", lambda *a, **k: fake)

    words, skipped = aligner.transcribe_with_whisper("dummy.wav", language="ja")

    assert skipped == 1
    assert [w.word for w in words] == ["大嫌い", "嘘じゃない", "ああ", "鎧", "愛したい", "誰"]


def test_download_size_counts_linked_files_once(tmp_path):
    """huggingface_hub links snapshots/ and blobs/ to one file in a shared folder."""
    import os

    import pytest

    import aligner

    real = tmp_path / "blobs" / "hash"
    model = tmp_path / "models--x"
    snapshot = model / "snapshots" / "rev"
    for d in (real.parent, model / "blobs", snapshot):
        d.mkdir(parents=True)
    real.write_bytes(b"x" * 2_000_000)
    try:
        os.symlink(real, model / "blobs" / "etag")
        os.symlink(model / "blobs" / "etag", snapshot / "model.bin")
    except OSError:
        pytest.skip("this system does not allow symlinks")
    (model / "blobs" / "b.incomplete").write_bytes(b"x" * 1_000_000)

    assert aligner._size_mb([tmp_path / "missing", model]) == 3.0
