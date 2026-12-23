"""NPU backend: argument construction, parsing, and the span clamp.

The clamp exists because whisper.cpp reports the first word of a segment
starting at the segment boundary, so a 12 s intro was measured as part of one
word — which would stamp the first LRC line at 0:00.
"""

import json
import os
from pathlib import Path

import pytest

from backends import npu_backend


def test_build_args_keeps_dtw_enabled_and_conditioning_off():
    args = npu_backend.build_args(
        exe="C:/w/whisper-cli.exe",
        weight_path="C:/m/ggml-large-v3-turbo.bin",
        wav_path="C:/t/a.wav",
        output_base="C:/t/out",
        dtw_preset="large.v3.turbo",
        language="ja",
        beam_size=8,
        best_of=5,
        temperature=0.0,
    )
    joined = " ".join(args)
    # flash attention silently disables DTW token timestamps in whisper.cpp
    assert "-nfa" in args
    assert "-dtw" in args and "large.v3.turbo" in args
    # conditioned decoding loops on music
    assert "-mc" in args and args[args.index("-mc") + 1] == "0"
    # one record per word is what the matcher consumes
    assert "-ml" in args and args[args.index("-ml") + 1] == "1"
    assert "-sow" in args
    assert "-l" in args and "ja" in args
    assert "-oj" in args
    assert "auto" not in joined or args[args.index("-l") + 1] == "ja"


def test_build_args_language_defaults_to_auto():
    args = npu_backend.build_args(
        exe="e", weight_path="m", wav_path="a", output_base="o",
        dtw_preset="base", language=None,
    )
    assert args[args.index("-l") + 1] == "auto"


def test_words_from_json_strips_and_skips_empty_segments():
    data = {"transcription": [
        {"text": "[_BEG_]", "offsets": {"from": 0, "to": 0}},
        {"text": " We", "offsets": {"from": 90, "to": 12680}},
        {"text": "are ", "offsets": {"from": 12680, "to": 12960}},
        {"text": "   ", "offsets": {"from": 12960, "to": 13000}},
    ]}
    assert npu_backend.words_from_json(data) == [
        ("We", 0.09, 12.68),
        ("are", 12.68, 12.96),
    ]


def test_clamp_spans_trims_silence_swallowed_by_the_first_word():
    words = [("We", 0.09, 12.68), ("are", 12.68, 12.96), ("on", 12.96, 13.15)]
    clamped = npu_backend.clamp_spans(words)
    assert clamped[0][1] > 10.0            # no longer starts at 0.09 s
    assert clamped[0][2] == pytest.approx(12.68)
    assert clamped[1] == words[1]          # plausible spans are untouched


def test_clamp_spans_keeps_the_sequence_monotonic():
    words = [("a", 0.0, 1.0), ("b", 0.5, 1.2), ("c", 1.19, 1.19)]
    clamped = npu_backend.clamp_spans(words)
    for (_, _, prev_end), (_, start, end) in zip(clamped, clamped[1:]):
        assert start >= prev_end - 1e-9
        assert end > start


def test_clamp_spans_handles_empty_input():
    assert npu_backend.clamp_spans([]) == []


def test_flexmlrt_env_puts_the_runtime_first_on_path(monkeypatch, tmp_path):
    lib = tmp_path / "runtime" / "flexmlrt" / "lib"
    lib.mkdir(parents=True)
    monkeypatch.setattr(npu_backend, "npu_root", lambda: tmp_path)
    env = npu_backend.flexmlrt_env()
    assert env["PATH"].split(os.pathsep)[0] == str(lib)
    assert env["FlexmlRT_DIR"].endswith(os.path.join("share", "cmake", "FlexmlRT"))


def test_flexmlrt_env_leaves_path_alone_without_the_runtime(monkeypatch, tmp_path):
    monkeypatch.setattr(npu_backend, "npu_root", lambda: tmp_path)
    before = os.environ.get("PATH", "")
    assert npu_backend.flexmlrt_env()["PATH"] == before


def test_unsupported_model_names_what_is_supported(monkeypatch, tmp_path):
    monkeypatch.setattr(npu_backend, "npu_root", lambda: tmp_path)
    with pytest.raises(RuntimeError) as err:
        npu_backend._model_spec("medium")
    assert "large-v3-turbo" in str(err.value)
    assert "base" in str(err.value)


def test_missing_build_points_at_setup_script(monkeypatch, tmp_path):
    monkeypatch.setattr(npu_backend, "npu_root", lambda: tmp_path)
    if os.name != "nt":
        pytest.skip("NPU method is Windows-only")
    with pytest.raises(RuntimeError) as err:
        npu_backend.align_audio("a.wav", ["x"], "en", "base")
    assert "setup.ps1" in str(err.value)


def test_missing_model_files_point_at_setup_script(monkeypatch, tmp_path):
    exe = tmp_path / "build" / "bin" / "Release" / "whisper-cli.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    monkeypatch.setattr(npu_backend, "npu_root", lambda: tmp_path)
    with pytest.raises(RuntimeError) as err:
        npu_backend._model_spec("large-v3-turbo")
    assert "setup.ps1" in str(err.value)
    assert "ggml-large-v3-turbo.bin" in str(err.value)


def test_transcribe_records_timings(monkeypatch, tmp_path):
    """The full run path, with the binary faked: builds words and timings.

    Regression guard for a missing ``time`` import, which only shows up on the
    path that actually invokes whisper.cpp.
    """
    if os.name != "nt":
        pytest.skip("NPU method is Windows-only")

    exe = tmp_path / "build" / "bin" / "Release" / "whisper-cli.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    runtime = tmp_path / "runtime" / "flexmlrt" / "lib" / "flexmlrt.dll"
    runtime.parent.mkdir(parents=True)
    runtime.write_bytes(b"")
    models = tmp_path / "models"
    models.mkdir()
    (models / "ggml-large-v3-turbo.bin").write_bytes(b"")
    (models / "ggml-large-v3-turbo-encoder-vitisai.rai").write_bytes(b"")

    monkeypatch.setattr(npu_backend, "npu_root", lambda: tmp_path)
    monkeypatch.setattr(npu_backend, "flexmlrt_env", lambda root: {})

    payload = {"transcription": [{"offsets": {"from": 12500, "to": 13000},
                                  "text": " hello"}]}

    def fake_run(root, args, progress_callback=None):
        out = Path(args[args.index("-of") + 1] + ".json")
        out.write_text(json.dumps(payload), encoding="utf-8")

    monkeypatch.setattr(npu_backend, "_run_command", fake_run)

    timings = {}
    warnings = []
    words = npu_backend.align_audio(
        str(tmp_path / "a.wav"), ["hello"], "en", "large-v3-turbo",
        warnings=warnings, timings=timings,
    )
    assert words and words[0].word == "hello"
    assert timings["transcribe"] >= 0
    assert any("line-level" in w.lower() or "dtw" in w.lower() for w in warnings)
