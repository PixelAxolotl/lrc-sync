"""Tests for the Paxsenix (lyrics.paxsenix.org) Apple-Music TTML path.

Line-timed tracks yield LRC only; word-timed tracks additionally yield
per-character sync JSON in the output_sync.json shape.
"""

import json

import pytest

from paxsenix import (
    extract_apple_id,
    extract_ttml_from_envelope,
    parse_ttml,
    to_lrc,
    to_sync_json,
)

LINE_TTML = """<tt xmlns="http://www.w3.org/ns/ttml" \
xmlns:itunes="http://music.apple.com/lyric-ttml-internal" \
itunes:timing="Line" xml:lang="hi">\
<body dur="4:05.188">\
<div begin="31.146" end="44.424" itunes:songPart="Verse">\
<p begin="31.146" end="33.494" itunes:key="L1">खैरियत पूछो</p>\
<p begin="33.848" end="37.351" itunes:key="L2">कभी तोह</p>\
</div></body></tt>"""

WORD_TTML = """<tt xmlns="http://www.w3.org/ns/ttml" \
xmlns:itunes="http://music.apple.com/lyric-ttml-internal" \
itunes:timing="Word" xml:lang="en">\
<body><div begin="1.000" end="5.000">\
<p begin="1.000" end="4.000"><span begin="1.000" end="1.500">Hello </span>\
<span begin="1.500" end="2.500">world</span></p>\
<p begin="3.000" end="5.000"><span begin="3.000" end="4.000">こんにちは</span></p>\
</div></body></tt>"""


def test_extract_apple_id_accepts_raw_id():
    assert extract_apple_id("1478499922") == "1478499922"


def test_extract_apple_id_accepts_full_url():
    url = "https://music.apple.com/in/song/khairiyat-sad/1478499922"
    assert extract_apple_id(url) == "1478499922"


def test_extract_apple_id_rejects_garbage():
    with pytest.raises(ValueError):
        extract_apple_id("not a track")


def test_extract_ttml_from_envelope_ttml_shape():
    body = extract_ttml_from_envelope({"type": "TTML", "content": "<tt/>"})
    assert body == "<tt/>"


def test_extract_ttml_from_envelope_rejects_busy():
    with pytest.raises(RuntimeError):
        extract_ttml_from_envelope({"error": True, "message": "busy"})


def test_parse_line_ttml_timing_and_lines():
    parsed = parse_ttml(LINE_TTML)
    assert parsed["timing"] == "line"
    assert len(parsed["lines"]) == 2
    first = parsed["lines"][0]
    assert first["start"] == pytest.approx(31.146)
    assert first["end"] == pytest.approx(33.494)
    assert first["text"]
    assert first["words"] is None


def test_parse_word_ttml_captures_spans():
    parsed = parse_ttml(WORD_TTML)
    assert parsed["timing"] == "word"
    first = parsed["lines"][0]
    assert [w["text"] for w in first["words"]] == ["Hello ", "world"]
    assert first["words"][0]["start"] == pytest.approx(1.0)
    assert first["words"][1]["end"] == pytest.approx(2.5)


def test_to_lrc_formats_timestamps():
    parsed = parse_ttml(LINE_TTML)
    lrc = to_lrc(parsed)
    lines = lrc.split("\n")
    assert len(lines) == 2
    assert lines[0].startswith("[00:31.15]")


def test_to_sync_json_matches_output_sync_shape():
    parsed = parse_ttml(WORD_TTML)
    sync = json.loads(to_sync_json(parsed, noise=0.0))
    assert len(sync["lines"]) == 2
    entry = sync["lines"][0]
    assert entry["start"] == 0
    text = parsed["lines"][0]["text"]
    assert entry["end"] == len(text) - 1
    assert len(entry["chars"]) == len(text)
    assert entry["chars"][0] == pytest.approx(1.0)
    # Monotonic per-character times.
    assert all(b >= a for a, b in zip(entry["chars"], entry["chars"][1:]))


def test_to_sync_json_cjk_chars_get_one_time_each():
    parsed = parse_ttml(WORD_TTML)
    sync = json.loads(to_sync_json(parsed, noise=0.0))
    entry = sync["lines"][1]
    assert len(entry["chars"]) == 5
    assert entry["chars"][0] == pytest.approx(3.0)


def test_to_sync_json_refuses_line_timed():
    parsed = parse_ttml(LINE_TTML)
    with pytest.raises(ValueError):
        to_sync_json(parsed)


def test_parse_ttml_rejects_garbage():
    with pytest.raises(ValueError):
        parse_ttml("this is not xml <")


def _word_ttml(spans: str) -> str:
    return (
        '<tt xmlns="http://www.w3.org/ns/ttml" '
        'xmlns:itunes="http://music.apple.com/lyric-ttml-internal" '
        'itunes:timing="Word"><body><div begin="1.000" end="4.000">'
        f'<p begin="1.000" end="4.000">{spans}</p>'
        "</div></body></tt>"
    )


def test_parse_word_ttml_inserts_missing_spaces():
    ttml = _word_ttml(
        '<span begin="1.000" end="1.500">Mirror</span>'
        '<span begin="1.500" end="2.000">on</span>'
        '<span begin="2.000" end="2.500">the</span>'
        '<span begin="2.500" end="3.000">wall</span>'
    )
    assert parse_ttml(ttml)["lines"][0]["text"] == "Mirror on the wall"


def test_parse_word_ttml_never_doubles_spaces():
    ttml = _word_ttml(
        '<span begin="1.000" end="1.500">Hello </span>'
        '<span begin="1.500" end="2.500">world</span>'
    )
    assert parse_ttml(ttml)["lines"][0]["text"] == "Hello world"


def test_parse_word_ttml_keeps_cjk_tight():
    ttml = _word_ttml(
        '<span begin="1.000" end="1.500">こん</span>'
        '<span begin="1.500" end="2.500">にちは</span>'
    )
    assert parse_ttml(ttml)["lines"][0]["text"] == "こんにちは"


def test_parse_word_ttml_keeps_punctuation_tight():
    ttml = _word_ttml(
        '<span begin="1.000" end="1.500">I</span>'
        '<span begin="1.500" end="2.000">’m</span>'
        '<span begin="2.000" end="2.500">, </span>'
        '<span begin="2.500" end="3.000">yeah</span>'
    )
    assert parse_ttml(ttml)["lines"][0]["text"] == "I’m, yeah"


def test_sync_json_covers_inserted_spaces():
    ttml = _word_ttml(
        '<span begin="1.000" end="1.500">Hi</span>'
        '<span begin="1.500" end="2.500">there</span>'
    )
    parsed = parse_ttml(ttml)
    sync = json.loads(to_sync_json(parsed, noise=0.0))
    assert sync["lines"][0]["chars"] and len(sync["lines"][0]["chars"]) == len("Hi there")


def test_sync_json_interpolates_separator_space_across_gap():
    ttml = _word_ttml(
        '<span begin="1.000" end="2.000">Hi</span>'
        '<span begin="4.000" end="5.000">there</span>'
    )
    parsed = parse_ttml(ttml)
    sync = json.loads(to_sync_json(parsed, noise=0.0))
    chars = sync["lines"][0]["chars"]
    assert chars[2] == pytest.approx(3.0)


def test_sync_json_matches_whisper_schema():
    from aligner import LineTimestamp, WordTimestamp
    from aligner import sync_json as whisper_sync

    whisper = json.loads(whisper_sync(
        [LineTimestamp(line="Hello world", start=1.0)],
        ["Hello world"],
        [(0, 1)],
        [WordTimestamp(word="Hello", start=1.0, end=1.5, confidence=None),
         WordTimestamp(word="world", start=1.5, end=2.5, confidence=None)],
    ))
    parsed = parse_ttml(WORD_TTML)
    ours = json.loads(to_sync_json(parsed, noise=0.0))
    assert list(ours.keys()) == list(whisper.keys()) == ["lines"]
    for ours_line, ref_line in zip(ours["lines"], whisper["lines"]):
        assert list(ours_line.keys()) == list(ref_line.keys()) == ["start", "end", "chars"]
        assert isinstance(ours_line["start"], int) and isinstance(ours_line["end"], int)
        assert len(ours_line["chars"]) == ours_line["end"] - ours_line["start"] + 1
        assert all(isinstance(c, float) for c in ours_line["chars"])


def test_sync_json_noise_is_bounded_and_monotonic():
    parsed = parse_ttml(WORD_TTML)
    base = json.loads(to_sync_json(parsed, noise=0.0))["lines"][0]["chars"]
    noisy = json.loads(to_sync_json(parsed, seed=1))["lines"][0]["chars"]
    assert len(noisy) == len(base)
    assert any(n != b for n, b in zip(noisy, base))
    assert all(abs(n - b) <= 0.020001 for n, b in zip(noisy, base))
    assert all(b >= a for a, b in zip(noisy, noisy[1:]))


def test_sync_json_noise_is_reproducible_with_seed():
    parsed = parse_ttml(WORD_TTML)
    first = to_sync_json(parsed, seed=7)
    second = to_sync_json(parsed, seed=7)
    assert first == second


def test_parse_ttml_accepts_minute_second_timestamps():
    ttml = (
        '<tt xmlns="http://www.w3.org/ns/ttml" '
        'xmlns:itunes="http://music.apple.com/lyric-ttml-internal" '
        'itunes:timing="Line"><body><div begin="1:00.862" end="1:04.808">'
        '<p begin="1:00.862" end="1:04.808">Late line</p>'
        "</div></body></tt>"
    )
    parsed = parse_ttml(ttml)
    assert parsed["lines"][0]["start"] == pytest.approx(60.862)
    assert parsed["lines"][0]["end"] == pytest.approx(64.808)


# --- /api/paxsenix endpoint ---

from fastapi.testclient import TestClient

import paxsenix as paxsenix_mod
import server


def _client_with_ttml(monkeypatch, ttml):
    monkeypatch.setattr(paxsenix_mod, "fetch_ttml", lambda track_id, timeout=30: ttml)
    return TestClient(server.app)


def test_endpoint_line_track_returns_lrc_only(monkeypatch):
    client = _client_with_ttml(monkeypatch, LINE_TTML)
    resp = client.get("/api/paxsenix", params={"id": "1478499922"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["timing"] == "line"
    assert body["lrc"].startswith("[00:31.15]")
    assert "syncJson" not in body


def test_endpoint_word_track_returns_sync_json(monkeypatch):
    client = _client_with_ttml(monkeypatch, WORD_TTML)
    resp = client.get("/api/paxsenix", params={"id": "1478499922"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["timing"] == "word"
    sync = json.loads(body["syncJson"])
    assert len(sync["lines"]) == 2
    assert len(sync["lines"][0]["chars"]) == len("Hello world")


def test_endpoint_rejects_bad_id():
    client = TestClient(server.app)
    resp = client.get("/api/paxsenix", params={"id": "not a track!!!"})
    assert resp.status_code == 400


def test_endpoint_maps_service_errors(monkeypatch):
    def _busy(track_id, timeout=30):
        raise RuntimeError("Paxsenix lyrics service is busy; retry later")

    monkeypatch.setattr(paxsenix_mod, "fetch_ttml", _busy)
    client = TestClient(server.app)
    resp = client.get("/api/paxsenix", params={"id": "1478499922"})
    assert resp.status_code == 502
    assert "busy" in resp.json()["error"]
