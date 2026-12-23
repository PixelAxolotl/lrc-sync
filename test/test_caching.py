"""Caching and the Fast preset.

Covers three behaviours added for speed:

- the transcription cache key ignores matching-only settings (offset,
  similarity, threshold) but changes with the decoding settings;
- a cache hit skips the backend entirely and a miss saves the words;
- ``fast=true`` / ``--fast`` force beam 1 and best_of 1;
- static assets are served with a cacheable header while API stays no-store.
"""

import io
import time

import pytest

import aligner
import server
from aligner import AlignmentResult, WordTimestamp


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LRC_SYNC_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("LRC_SYNC_NO_CACHE", raising=False)
    return tmp_path


def _key(**overrides):
    base = dict(
        method="stable-ts", model_size="medium", language="en",
        temperature=0.0, beam_size=5, best_of=5, initial_prompt=None,
        drop_looped=True, separate_vocals=False,
    )
    base.update(overrides)
    return aligner._transcript_cache_key("/no/such/file", **base)


def test_cache_key_ignores_matching_settings(cache_dir, tmp_path):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x" * 100)
    common = dict(
        method="stable-ts", model_size="medium", language="en",
        temperature=0.0, beam_size=5, best_of=5, initial_prompt=None,
        drop_looped=True, separate_vocals=False,
    )
    # The function has no offset/similarity/threshold parameters at all, so
    # they cannot change the key; this pins that signature.
    import inspect
    params = set(inspect.signature(aligner._transcript_cache_key).parameters)
    assert not params & {"offset", "similarity_mode", "accept_threshold"}
    assert aligner._transcript_cache_key(str(audio), **common) == \
        aligner._transcript_cache_key(str(audio), **common)


def test_cache_key_changes_with_audio_and_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("LRC_SYNC_CACHE_DIR", str(tmp_path))
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"a" * 50)
    b.write_bytes(b"b" * 50)
    base = dict(
        method="stable-ts", model_size="medium", language="en",
        temperature=0.0, beam_size=5, best_of=5, initial_prompt=None,
        drop_looped=True, separate_vocals=False,
    )
    key_a = aligner._transcript_cache_key(str(a), **base)
    assert key_a != aligner._transcript_cache_key(str(b), **base)
    assert key_a != aligner._transcript_cache_key(str(a), **{**base, "beam_size": 1})
    assert key_a != aligner._transcript_cache_key(str(a), **{**base, "method": "whisper"})
    assert key_a != aligner._transcript_cache_key(str(a), **{**base, "language": "ja"})


def test_cache_round_trip(cache_dir):
    words = [WordTimestamp(word="hi", start=0.5, end=0.9, confidence=0.8)]
    key = "abc123"
    assert aligner._load_transcript_cache(key) is None
    aligner._save_transcript_cache(key, words)
    loaded = aligner._load_transcript_cache(key)
    assert loaded == words


def test_cache_disabled_by_env(cache_dir, monkeypatch):
    words = [WordTimestamp(word="hi", start=0.0, end=1.0)]
    aligner._save_transcript_cache("k", words)
    monkeypatch.setenv("LRC_SYNC_NO_CACHE", "1")
    assert aligner._load_transcript_cache("k") is None


def test_cache_miss_calls_backend_and_hit_skips_it(monkeypatch, cache_dir, tmp_path):
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"\0" * 4000)
    converted = tmp_path / "converted.wav"
    converted.write_bytes(b"\0" * 4000)
    calls = []

    def fake_backend(path, lines, lang, model, progress_callback=None,
                     warnings=None, timings=None, **kwargs):
        calls.append(path)
        if warnings is not None:
            warnings.append("from backend")
        return [WordTimestamp(word="hello", start=1.0, end=1.5)]

    monkeypatch.setattr(aligner, "get_backend", lambda method: fake_backend)
    monkeypatch.setattr(aligner, "convert_to_wav", lambda p: str(converted))
    monkeypatch.setattr(aligner, "wav_duration_seconds", lambda p: 10.0)

    first = aligner.align(str(audio), "hello", model_size="small", language="en")
    assert calls == [str(converted)]
    assert "transcribe" in first.timings
    assert "cache" not in first.timings

    second = aligner.align(str(audio), "hello", model_size="small", language="en")
    assert len(calls) == 1, "second run must reuse the cached words"
    assert second.timings.get("transcribe") == 0.0
    assert "cache" in second.timings
    assert second.lrc_text == first.lrc_text


def test_fast_form_field_forces_greedy_decode(monkeypatch):
    from fastapi.testclient import TestClient

    seen = {}

    def fake_align(**kwargs):
        seen.update(kwargs)
        return AlignmentResult(
            lrc_text="[00:01.00]one\n", sync_text='{"lines":[]}',
            duration=4.0, words=[], lines=[],
        )

    monkeypatch.setattr(server, "align", fake_align)
    client = TestClient(server.app)
    resp = client.post(
        "/api/jobs",
        data={"lyrics": "one", "model": "tiny", "language": "en",
              "fast": "true", "beam_size": "5", "best_of": "5"},
        files={"audio": ("Song.mp3", io.BytesIO(b"fake"), "audio/mpeg")},
    )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["job_id"]
    deadline = time.time() + 10
    while time.time() < deadline and not client.get(f"/api/jobs/{job_id}").json().get("done"):
        time.sleep(0.05)
    assert seen["beam_size"] == 1
    assert seen["best_of"] == 1


def test_static_assets_are_cacheable_but_api_is_not():
    from fastapi.testclient import TestClient

    client = TestClient(server.app)
    index = client.get("/")
    assert index.status_code == 200
    assert index.headers["cache-control"] == "no-cache"
    assert f"app.js?v={server.APP_ASSET_VERSION}" in index.text

    js = client.get(f"/app.js?v={server.APP_ASSET_VERSION}")
    assert js.status_code == 200
    assert "immutable" in js.headers["cache-control"]

    stale = client.get("/app.js?v=old")
    assert stale.status_code == 200
    assert stale.headers["cache-control"] == "no-cache"

    api = client.get("/api/jobs/missing")
    assert api.headers["cache-control"] == "no-store"
