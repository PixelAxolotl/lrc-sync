"""stable-ts aligns the known lyrics first and transcribes when that fails."""

from types import SimpleNamespace

import pytest

from backends import stablets_backend as backend


def _result(*lengths):
    return SimpleNamespace(segments=[
        SimpleNamespace(
            start=float(i), end=i + length,
            words=[SimpleNamespace(word=f"w{i}", start=float(i), end=i + length,
                                   probability=0.9)])
        for i, length in enumerate(lengths)])


class _Model:
    def __init__(self, aligned):
        self.aligned = aligned
        self.calls = []

    def align(self, audio, text, **kwargs):
        self.calls.append("align")
        if isinstance(self.aligned, Exception):
            raise self.aligned
        return self.aligned

    def transcribe(self, audio, **kwargs):
        self.calls.append("transcribe")
        return _result(1.0)


def _run(monkeypatch, model, lang="en"):
    monkeypatch.setattr(backend, "_load_model", lambda *a, **k: model)
    return backend.align_audio("missing.wav", ["one", "", "two"], lang, "tiny")


def test_good_alignment_is_used(monkeypatch):
    model = _Model(_result(1.0, 1.0))
    words = _run(monkeypatch, model)
    assert model.calls == ["align"]
    assert [w.word for w in words] == ["w0", "w1"]


@pytest.mark.parametrize("aligned", [_result(1.0, 0.0), ValueError("boom")])
def test_failed_alignment_transcribes(monkeypatch, aligned):
    model = _Model(aligned)
    _run(monkeypatch, model)
    assert model.calls == ["align", "transcribe"]


def test_unknown_language_transcribes(monkeypatch):
    model = _Model(_result(1.0))
    _run(monkeypatch, model, lang=None)
    assert model.calls == ["transcribe"]


def test_cancel_is_not_swallowed(monkeypatch):
    model = _Model(RuntimeError("Cancelled"))
    with pytest.raises(RuntimeError, match="Cancelled"):
        _run(monkeypatch, model)
    assert model.calls == ["align"]
