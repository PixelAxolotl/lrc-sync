import os
import sys
import types
from pathlib import Path

import pytest

import aligner
import downloader
import ffmpeg_setup
from backends import stablets_backend


@pytest.fixture
def ydl(monkeypatch, tmp_path):
    """A fake yt-dlp that writes a file where the real one would."""
    state = types.SimpleNamespace(opts=[], info={}, fail=False)

    class YoutubeDL:
        def __init__(self, opts):
            state.opts.append(opts)
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def extract_info(self, url, download):
            path = self.opts["outtmpl"].replace("%(id)s.%(ext)s", "vid.mp3")
            Path(path).write_bytes(b"audio")
            if state.fail:
                raise RuntimeError("Cancelled")
            return {"title": "T" * 300, "requested_downloads": [{"filepath": path}], **state.info}
    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=YoutubeDL))
    monkeypatch.setattr(ffmpeg_setup, "ensure_ffmpeg", lambda: "/x/ffmpeg")
    monkeypatch.setattr(downloader, "AUDIO_CACHE_DIR", tmp_path / "cache")
    state.out = tmp_path / "out"
    state.get = lambda: downloader.download_audio_with_info("https://y/watch?v=a&list=b", str(state.out))
    return state


def test_jobs_for_one_link_do_not_share_a_file(ydl):
    first, second, third = ydl.get(), ydl.get(), ydl.get()
    assert len(ydl.opts) == 1, "later calls come from the cache"
    assert ydl.opts[0]["noplaylist"] is True
    downloader.discard_download(first.path)
    assert Path(second.path).read_bytes() == Path(third.path).read_bytes() == b"audio"
    assert second.title == "T" * 300
    for d in (second, third):
        downloader.discard_download(d.path)
    assert not list(ydl.out.iterdir())


def test_failed_download_leaves_nothing(ydl):
    ydl.fail = True
    with pytest.raises(RuntimeError):
        ydl.get()
    assert not list(ydl.out.iterdir())
    assert not list(downloader.AUDIO_CACHE_DIR.iterdir())


def test_playlist_link_is_refused(ydl):
    ydl.info = {"entries": [{}]}
    with pytest.raises(RuntimeError, match="playlist"):
        ydl.get()


def test_discard_keeps_unrelated_folders(tmp_path):
    (tmp_path / "a.mp3").write_bytes(b"x")
    (tmp_path / "b.mp3").write_bytes(b"x")
    downloader.discard_download(str(tmp_path / "a.mp3"))
    assert [p.name for p in tmp_path.iterdir()] == ["b.mp3"]


def test_windows_ffmpeg_is_not_downloaded_elsewhere(monkeypatch):
    monkeypatch.setattr(ffmpeg_setup, "find_ffmpeg", lambda: None)
    monkeypatch.setattr(ffmpeg_setup, "os", types.SimpleNamespace(name="posix"))
    monkeypatch.setattr(ffmpeg_setup, "_download_ffmpeg", lambda: pytest.fail("downloaded"))
    with pytest.raises(RuntimeError, match="Install it"):
        ffmpeg_setup.ensure_ffmpeg()


def test_cancel_after_conversion_removes_the_wav(monkeypatch, tmp_path):
    wav = tmp_path / "t.wav"
    monkeypatch.setattr(aligner, "convert_to_wav", lambda p: wav.write_bytes(b"x") and str(wav))

    def cancel(stage, pct, msg):
        if (stage, pct) == ("converting", 100):
            raise RuntimeError("Cancelled")
    with pytest.raises(RuntimeError):
        aligner.align("a.mp3", "x", progress_callback=cancel)
    assert not wav.exists()


@pytest.fixture
def stable(monkeypatch):
    seen = types.SimpleNamespace(loads=[], calls=[])

    class Model:
        def transcribe(self, audio, **k):
            seen.calls.append((audio, k))
            return types.SimpleNamespace(segments=[])
    monkeypatch.setitem(sys.modules, "stable_whisper", types.SimpleNamespace(
        load_model=lambda n: seen.loads.append(n) or Model()))
    return seen


def test_stablets_keeps_one_model_loaded(stable):
    for size in ("tiny", "tiny", "base", "base"):
        stablets_backend.align_audio("a.wav", [], "en", size)
    assert stable.loads == ["tiny", "base"]


def test_stablets_passes_only_changed_settings(stable):
    stablets_backend.align_audio("a.wav", [], "en", "tiny")
    stablets_backend.align_audio("a.wav", [], "en", "tiny", temperature=0.5, beam_size=3,
                                 best_of=2, initial_prompt="p")
    names = ("temperature", "beam_size", "best_of", "initial_prompt")
    assert not set(names) & set(stable.calls[0][1])
    assert [stable.calls[1][1][n] for n in names] == [(0.5, 0.6, 0.8, 1.0), 3, 2, "p"]


def test_stablets_gets_decoded_audio(stable, tmp_path):
    import wave
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(b"\0\0" * 100)
    stablets_backend.align_audio(str(path), [], "en", "tiny")
    assert stable.calls[0][0].shape == (100,)


def test_vocals_are_converted_and_cleaned_up(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "demucs", types.ModuleType("demucs"))
    used = {}

    def convert(src, dst=None):
        if dst:
            Path(dst).write_bytes(b"x")
        return dst or str(tmp_path / "mix.wav")

    def demucs(cmd, **k):
        out = Path(cmd[cmd.index("-o") + 1], "htdemucs", "mix")
        out.mkdir(parents=True)
        (out / "vocals.wav").write_bytes(b"x")
        return types.SimpleNamespace(returncode=0, stderr="")

    def backend(path, *a, **k):
        used["path"] = path
        assert os.path.exists(path)
        return []
    monkeypatch.setattr(aligner, "convert_to_wav", convert)
    monkeypatch.setattr(aligner.subprocess, "run", demucs)
    monkeypatch.setattr(aligner, "get_backend", lambda m: backend)
    aligner.align("a.mp3", "x", language="en", separate_vocals=True)
    assert used["path"].endswith("vocals_16k.wav") and not Path(used["path"]).exists()


def test_whisper_model_cache_is_bounded(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(
        WhisperModel=lambda *a, **k: object()))
    monkeypatch.setattr(aligner, "_already_downloaded", lambda n: True)
    for name in ("tiny", "small", "medium"):
        aligner._load_whisper_model(name)
    assert set(aligner._MODEL_CACHE) == {"tiny", "medium"}
