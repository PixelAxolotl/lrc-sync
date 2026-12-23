import hashlib
import wave
from pathlib import Path

import pytest

from aligner import wav_duration_seconds
from downloader import (
    AudioDownload,
    _save_cache_title,
    download_audio_with_info,
    sanitize_title,
)


# --- sanitize_title: noise stripping ---------------------------------------

def test_sanitize_title_strips_official_mv_bracket():
    assert sanitize_title("Hanataba (milet) [Official MV]") == "Hanataba (milet)"


def test_sanitize_title_strips_lyrics_bracket():
    assert sanitize_title("Song Name (Lyrics)") == "Song Name"


def test_sanitize_title_strips_cjk_noise_bracket():
    # 【公式MV】 is noise; the surrounding title is not.
    assert sanitize_title("花蔭【公式MV】") == "花蔭"


def test_sanitize_title_keeps_non_noise_bracket():
    # "feat." is not a noise keyword, so the bracket is part of the title.
    assert sanitize_title("Song Name (feat. milet)") == "Song Name (feat. milet)"


def test_sanitize_title_drops_trailing_official_tail():
    assert sanitize_title("Song Name - Official Music Video") == "Song Name"


def test_sanitize_title_strips_multiple_noise_brackets():
    title = "Song Name [Official MV] (Lyric Video) [4K]"
    assert sanitize_title(title) == "Song Name"


def test_sanitize_title_strips_official_video_bracket():
    assert sanitize_title("Song Name (Official Video)") == "Song Name"


def test_sanitize_title_keeps_song_title_after_artist_separator():
    # Only the bracket is noise. The tail regex used to swallow the song name
    # with it because the tail merely *contained* the word "official".
    title = "Artist Name - Song Title (Official Video)"
    assert sanitize_title(title) == "Artist Name - Song Title"


def test_sanitize_title_keeps_japanese_song_title_after_separator():
    # Real-world shape of a Japanese upload: "artist - title（OFFICIAL VIDEO）".
    title = "ルシカ - 嵐を抜け風下へ秘密（OFFICIAL VIDEO）"
    assert sanitize_title(title) == "ルシカ - 嵐を抜け風下へ秘密"


def test_sanitize_title_keeps_tail_that_is_only_partly_noise():
    # "audio" is a noise word, but "Audio Adventure" is not a noise phrase.
    assert sanitize_title("Band - Audio Adventure") == "Band - Audio Adventure"


def test_sanitize_title_drops_only_the_last_noise_tail():
    assert sanitize_title("A - B - Official MV") == "A - B"


def test_sanitize_title_keeps_title_when_last_segment_is_real():
    # Regression guard for the CJK separator case already covered above, but
    # with the noise word sitting in the *first* segment.
    assert sanitize_title("MV - Song Name") == "MV - Song Name"


# --- sanitize_title: filename safety ---------------------------------------

def test_sanitize_title_separates_words_split_by_slash():
    assert sanitize_title("AC/DC Back in Black") == "AC DC Back in Black"


def test_sanitize_title_does_not_weld_words_across_colon():
    # Deleting the colon outright would yield "Refrain", a different word.
    assert sanitize_title("Aimer Ref:rain [Audio]") == "Aimer Ref rain"


def test_sanitize_title_removes_illegal_punctuation():
    assert sanitize_title('Song: "Name" <Deluxe>') == "Song Name Deluxe"


def test_sanitize_title_strips_control_characters():
    assert sanitize_title("Song\nName\tHere") == "Song Name Here"


def test_sanitize_title_keeps_cjk_characters():
    assert sanitize_title("花蔭 - milet") == "花蔭 - milet"


# --- sanitize_title: length and fallbacks ----------------------------------

def test_sanitize_title_truncates_at_word_boundary():
    title = "one two three four five six seven eight nine ten"
    assert sanitize_title(title, max_len=20) == "one two three four"


def test_sanitize_title_truncates_unbroken_run():
    assert sanitize_title("A" * 40, max_len=20) == "A" * 20


def test_sanitize_title_never_exceeds_max_len():
    title = " ".join(["word"] * 50)
    assert len(sanitize_title(title, max_len=30)) <= 30


def test_sanitize_title_falls_back_when_only_noise_remains():
    assert sanitize_title("[Official MV]") == "audio"


def test_sanitize_title_falls_back_on_empty_string():
    assert sanitize_title("") == "audio"


def test_sanitize_title_falls_back_on_none():
    assert sanitize_title(None) == "audio"


def test_sanitize_title_falls_back_on_dots_only():
    assert sanitize_title("...") == "audio"


def test_sanitize_title_keeps_japanese_bracket_quotes():
    # 「」 is part of the title, not a noise delimiter.
    title = "YOASOBI\u300c\u30a2\u30a4\u30c9\u30eb\u300d"
    assert sanitize_title(title) == title


def test_sanitize_title_result_is_usable_as_a_filename():
    got = sanitize_title("Song / Name: *test*? |here<>.mp3")
    assert got
    assert not set(got) & set('<>:"/\\|?*')


# --- wav_duration_seconds --------------------------------------------------

def test_wav_duration_seconds_reads_frame_count(tmp_path):
    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 32000)
    assert wav_duration_seconds(str(path)) == 2.0


def test_wav_duration_seconds_returns_none_for_non_wav(tmp_path):
    path = tmp_path / "broken.wav"
    path.write_bytes(b"not a wav file")
    assert wav_duration_seconds(str(path)) is None


def test_wav_duration_seconds_returns_none_for_missing_file(tmp_path):
    assert wav_duration_seconds(str(tmp_path / "nope.wav")) is None


# --- cached download keeps its title ---------------------------------------

_URL = "https://www.youtube.com/watch?v=abc123"


def _seed_cache(cache_dir, url, title):
    key = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
    cache_file = cache_dir / f"{key}.mp3"
    cache_file.write_bytes(b"fake mp3 bytes")
    _save_cache_title(cache_file, title)
    return key


def test_download_with_info_returns_cached_title(tmp_path, monkeypatch):
    import downloader

    cache_dir = tmp_path / "cache_audio"
    cache_dir.mkdir()
    monkeypatch.setattr(downloader, "AUDIO_CACHE_DIR", cache_dir)
    _seed_cache(cache_dir, _URL, "Hanataba (milet) [Official MV]")

    got = download_audio_with_info(_URL, output_dir=str(tmp_path / "out"))

    assert isinstance(got, AudioDownload)
    assert got.title == "Hanataba (milet) [Official MV]"


def test_download_with_info_copies_cached_audio_to_output_dir(tmp_path, monkeypatch):
    import downloader

    cache_dir = tmp_path / "cache_audio"
    cache_dir.mkdir()
    monkeypatch.setattr(downloader, "AUDIO_CACHE_DIR", cache_dir)
    key = _seed_cache(cache_dir, _URL, "Some Song")

    out_dir = tmp_path / "out"
    got = download_audio_with_info(_URL, output_dir=str(out_dir))

    # Each job gets its own folder, so one job cannot delete another's file.
    assert Path(got.path).name == f"{key}.mp3"
    assert Path(got.path).parent.parent == out_dir
    assert Path(got.path).read_bytes() == b"fake mp3 bytes"


def test_download_with_info_title_is_none_when_cache_has_no_metadata(
    tmp_path, monkeypatch,
):
    import downloader

    cache_dir = tmp_path / "cache_audio"
    cache_dir.mkdir()
    monkeypatch.setattr(downloader, "AUDIO_CACHE_DIR", cache_dir)
    key = hashlib.sha1(_URL.encode("utf-8")).hexdigest()[:16]
    (cache_dir / f"{key}.mp3").write_bytes(b"fake mp3 bytes")

    got = download_audio_with_info(_URL, output_dir=str(tmp_path / "out"))

    assert got.title is None


# --- job payload wiring ----------------------------------------------------
#
# The unit tests above cover sanitize_title and sync_filename in isolation.
# These cover the wiring: that a finished job actually reports them, which is
# what app.js reads to name the download and fill the duration field.

def _fake_align(duration=4.0, lrc="[00:00.00]x\n", sync='{"lines":[]}'):
    from aligner import AlignmentResult

    def _align(**kwargs):
        return AlignmentResult(
            lrc_text=lrc, sync_text=sync, duration=duration, words=[], lines=[],
        )

    return _align


def _run_job_and_poll(monkeypatch, **upload_kwargs):
    import io
    import time

    import server
    from fastapi.testclient import TestClient

    monkeypatch.setattr(server, "CHARACTER_LEVEL", True)
    client = TestClient(server.app)
    resp = client.post(
        "/api/jobs",
        data={"lyrics": "x", "model": "tiny", "language": "en"},
        files={"audio": ("Song.mp3", io.BytesIO(b"fake audio"), "audio/mpeg")},
        **upload_kwargs,
    )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["job_id"]

    deadline = time.time() + 10
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job.get("done"):
            return job
        time.sleep(0.05)
    raise AssertionError("job never finished")


def test_finished_job_reports_duration(monkeypatch):
    import server

    monkeypatch.setattr(server, "align", _fake_align(duration=4.0))
    job = _run_job_and_poll(monkeypatch)
    assert job["duration"] == 4.0


def test_finished_job_names_sync_download_from_uploaded_filename(monkeypatch):
    import server

    monkeypatch.setattr(server, "align", _fake_align())
    job = _run_job_and_poll(monkeypatch)
    assert job["sync_filename"] == "Song_sync.json"


def test_finished_job_names_sync_download_from_youtube_title(monkeypatch, tmp_path):
    import time

    import downloader
    import server
    from fastapi.testclient import TestClient

    # The job deletes whatever path the downloader hands back, so the fake
    # must return a real file, exactly as the real one does.
    fake_audio = tmp_path / "downloaded.mp3"
    fake_audio.write_bytes(b"fake audio bytes")

    def _fake_download(url, output_dir=None, progress_callback=None):
        # Title is noise-laden; the job payload must already be sanitized.
        return downloader.AudioDownload(
            path=str(fake_audio), title="Hanataba (milet) [Official MV]"
        )

    monkeypatch.setattr(server, "download_audio_with_info", _fake_download)
    monkeypatch.setattr(server, "align", _fake_align(duration=215.0))
    client = TestClient(server.app)
    resp = client.post(
        "/api/jobs",
        data={
            "lyrics": "x",
            "url": "https://www.youtube.com/watch?v=abc",
            "model": "tiny",
        },
    )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["job_id"]

    deadline = time.time() + 10
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job.get("done"):
            break
        time.sleep(0.05)
    else:
        raise AssertionError("job never finished")

    assert job["sync_filename"] == "Hanataba (milet)_sync.json"
    assert job["duration"] == 215.0


def test_finished_job_keeps_the_downloaded_file_out_of_the_project(monkeypatch, tmp_path):
    # Guards the fake above from drifting: cleanup_paths must still remove the
    # downloaded file, so the real downloader's contract stays honored.
    import downloader
    import server
    from fastapi.testclient import TestClient

    fake_audio = tmp_path / "downloaded.mp3"
    fake_audio.write_bytes(b"fake audio bytes")
    monkeypatch.setattr(
        server, "download_audio_with_info",
        lambda url, output_dir=None, progress_callback=None:
            downloader.AudioDownload(path=str(fake_audio), title="Some Song"),
    )
    monkeypatch.setattr(server, "align", _fake_align())
    client = TestClient(server.app)
    job_id = client.post(
        "/api/jobs",
        data={"lyrics": "x", "url": "https://www.youtube.com/watch?v=abc",
              "model": "tiny"},
    ).json()["job_id"]

    import time
    deadline = time.time() + 10
    while time.time() < deadline:
        if client.get(f"/api/jobs/{job_id}").json().get("done"):
            break
        time.sleep(0.05)
    assert not fake_audio.exists(), "downloaded file was not cleaned up"


def test_finished_job_falls_back_when_no_title_available(monkeypatch):
    import server

    monkeypatch.setattr(server, "align", _fake_align())
    job = _run_job_and_poll(monkeypatch)
    # Upload was named "Song.mp3", so this must not fall through to "audio".
    assert job["sync_filename"].endswith("_sync.json")
    assert job["sync_filename"] != "audio_sync.json"


# --- sync filename ---------------------------------------------------------

def test_sync_filename_appends_suffix_to_sanitized_title():
    from server import sync_filename

    assert sync_filename("Hanataba (milet) [Official MV]") == "Hanataba (milet)_sync.json"


def test_sync_filename_falls_back_when_no_title():
    from server import sync_filename

    assert sync_filename(None) == "audio_sync.json"


def test_sync_filename_falls_back_to_uploaded_filename_stem(tmp_path):
    from server import sync_filename

    assert sync_filename(None, fallback="Hanataba (milet).mp3") == "Hanataba (milet)_sync.json"


def test_sync_filename_uses_audio_when_fallback_is_unusable():
    from server import sync_filename

    assert sync_filename(None, fallback="[Official MV].mp3") == "audio_sync.json"
