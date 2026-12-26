"""YouTube download options and error reporting.

Regression guard for a crash in yt-dlp 2026.12.06: pinning a `player_client`
list that includes the webpage client ("web") raised

    UnboundLocalError: cannot access local variable 'new_player_ytcfg'

because `_video.py` only binds that name for non-web clients and then uses it
unconditionally. The option builder is checked directly so a future "avoid
blocks" pin cannot quietly bring the crash back.
"""

import sys
import types

import pytest

import downloader


class _FakeYDL:
    def __init__(self, opts):
        self.opts = opts
        _FakeYDL.last_opts = opts
        self.exc = _FakeYDL.next_exc

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def extract_info(self, url, download=True):
        if self.exc is not None:
            raise self.exc
        return {"title": "Song", "requested_downloads": [{"filepath": "x.mp3"}]}

    def prepare_filename(self, info):
        return "x.webm"


def _install_fake_ytdlp(monkeypatch, exc=None):
    fake = types.ModuleType("yt_dlp")
    fake.YoutubeDL = _FakeYDL
    fake.version = types.SimpleNamespace(__version__="2026.12.06")
    fake.utils = types.SimpleNamespace(DownloadError=_DownloadError)
    _FakeYDL.next_exc = exc
    monkeypatch.setitem(sys.modules, "yt_dlp", fake)
    return fake


class _DownloadError(Exception):
    pass


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(downloader, "AUDIO_CACHE_DIR", tmp_path / "cache")
    import ffmpeg_setup

    monkeypatch.setattr(ffmpeg_setup, "ensure_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(ffmpeg_setup, "find_ffmpeg", lambda: None)


def test_no_pinned_player_client(monkeypatch, tmp_path):
    _install_fake_ytdlp(monkeypatch)
    downloader.download_audio_with_info(
        "https://example.test/v", output_dir=str(tmp_path)
    )
    opts = _FakeYDL.last_opts
    assert "extractor_args" not in opts, (
        "pinning player_client crashed yt-dlp 2026.12.06; "
        "let yt-dlp rotate clients itself"
    )


def test_upstream_unbound_local_error_becomes_actionable(monkeypatch, tmp_path):
    exc = UnboundLocalError(
        "cannot access local variable 'new_player_ytcfg' "
        "where it is not associated with a value"
    )
    _install_fake_ytdlp(monkeypatch, exc=exc)

    with pytest.raises(RuntimeError) as err:
        downloader.download_audio_with_info(
            "https://example.test/v", output_dir=str(tmp_path)
        )
    message = str(err.value)
    assert "yt-dlp" in message
    assert "pip install -U yt-dlp" in message
    assert "new_player_ytcfg" not in message, "do not leak library internals"


def test_download_error_is_readable(monkeypatch, tmp_path):
    _install_fake_ytdlp(
        monkeypatch, exc=_DownloadError("ERROR: [youtube] abc: Video unavailable")
    )
    with pytest.raises(RuntimeError) as err:
        downloader.download_audio_with_info(
            "https://example.test/v", output_dir=str(tmp_path)
        )
    assert str(err.value) == "YouTube download failed: [youtube] abc: Video unavailable"


def test_bot_check_gets_advice_for_app_users(monkeypatch, tmp_path):
    _install_fake_ytdlp(monkeypatch, exc=_DownloadError(
        "ERROR: [youtube] abc: Sign in to confirm you\u2019re not a bot. "
        "Use --cookies-from-browser or --cookies for the authentication."
    ))
    with pytest.raises(RuntimeError) as err:
        downloader.download_audio_with_info(
            "https://example.test/v", output_dir=str(tmp_path)
        )
    message = str(err.value)
    assert "VPN" in message
    assert "--cookies" not in message
