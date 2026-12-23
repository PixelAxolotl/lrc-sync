"""Tests for the lrc.red import path.

lrc.red publishes TTML with word- or line-level timing and identifies
tracks by ISRC.  The module turns that into the same LRC / output_sync.json
pair used by the rest of the app.
"""

import json

import pytest

from lrcred import (
    _user_agent,
    extract_isrc,
    parse_ttml,
    to_lrc,
    to_sync_json,
)

LINE_TTML = """<tt xmlns="http://www.w3.org/ns/ttml" \
xmlns:lrc="http://lrc.red/lyric-ttml-internal" \
xmlns:ttm="http://www.w3.org/ns/ttml#metadata" \
lrc:timing="Line" xml:lang="en">\
<body><div lrc:songPart="Verse">\
<p begin="1.000" end="3.000" lrc:key="L1">First line</p>\
<p begin="4.000" end="6.000" lrc:key="L2">Second line</p>\
</div></body></tt>"""

WORD_TTML = """<tt xmlns="http://www.w3.org/ns/ttml" \
xmlns:lrc="http://lrc.red/lyric-ttml-internal" \
xmlns:ttm="http://www.w3.org/ns/ttml#metadata" \
lrc:timing="Word" xml:lang="en">\
<body><div begin="1.000" end="4.000">\
<p begin="1.000" end="4.000" lrc:key="L1">\
<span begin="1.000" end="1.500">Hello </span>\
<span begin="1.500" end="2.500">world</span>\
</p></div></body></tt>"""

SYLLABLE_TTML = """<tt xmlns="http://www.w3.org/ns/ttml" \
xmlns:lrc="http://lrc.red/lyric-ttml-internal" \
lrc:timing="Word"><body><div>\
<p begin="1.000" end="3.000">\
<span begin="1.000" end="1.500">be</span>\
<span begin="1.500" end="2.000">fore</span>\
</p></div></body></tt>"""

BACKGROUND_TTML = """<tt xmlns="http://www.w3.org/ns/ttml" \
xmlns:lrc="http://lrc.red/lyric-ttml-internal" \
xmlns:ttm="http://www.w3.org/ns/ttml#metadata" \
lrc:timing="Word"><body><div>\
<p begin="1.000" end="4.000">\
<span ttm:role="x-bg"><span begin="1.000" end="1.500">(Yes)</span></span> \
<span begin="1.200" end="1.500">I</span> \
<span begin="1.500" end="2.000">know</span>\
</p></div></body></tt>"""


def test_extract_isrc_accepts_raw_id():
    assert extract_isrc("GBAYE9200070") == "GBAYE9200070"


def test_extract_isrc_normalizes_case_and_hyphens():
    assert extract_isrc("gbaye9200070") == "GBAYE9200070"
    assert extract_isrc("GBAYE-92-00070") == "GBAYE9200070"


def test_extract_isrc_accepts_track_urls():
    assert extract_isrc("https://lrc.red/s/GBAYE9200070") == "GBAYE9200070"
    assert extract_isrc("https://lrc.red/s/GBAYE9200070.ttml?x=1") == "GBAYE9200070"


def test_extract_isrc_rejects_apple_id_and_garbage():
    with pytest.raises(ValueError):
        extract_isrc("1478499922")
    with pytest.raises(ValueError):
        extract_isrc("not a track")


def test_parse_line_ttml_timing_and_lines():
    parsed = parse_ttml(LINE_TTML)
    assert parsed["timing"] == "line"
    assert len(parsed["lines"]) == 2
    first = parsed["lines"][0]
    assert first["start"] == pytest.approx(1.0)
    assert first["end"] == pytest.approx(3.0)
    assert first["text"] == "First line"
    assert first["words"] is None


def test_parse_word_ttml_captures_spans_and_text():
    parsed = parse_ttml(WORD_TTML)
    assert parsed["timing"] == "word"
    first = parsed["lines"][0]
    assert first["text"] == "Hello world"
    assert [w["text"] for w in first["words"]] == ["Hello ", "world"]
    assert [w["bg"] for w in first["words"]] == [False, False]
    assert first["words"][0]["start"] == pytest.approx(1.0)
    assert first["words"][1]["end"] == pytest.approx(2.5)


def test_parse_word_ttml_keeps_syllables_joined():
    parsed = parse_ttml(SYLLABLE_TTML)
    assert parsed["lines"][0]["text"] == "before"


def test_parse_word_ttml_inlines_background_vocals():
    parsed = parse_ttml(BACKGROUND_TTML)
    line = parsed["lines"][0]
    assert line["text"] == "(Yes) I know"
    assert [w["bg"] for w in line["words"]] == [True, False, False]


def test_parse_ttml_accepts_minute_second_timestamps():
    ttml = LINE_TTML.replace("1.000", "1:00.862").replace("3.000", "1:04.808")
    parsed = parse_ttml(ttml)
    assert parsed["lines"][0]["start"] == pytest.approx(60.862)
    assert parsed["lines"][0]["end"] == pytest.approx(64.808)


def test_parse_ttml_rejects_garbage():
    with pytest.raises(ValueError):
        parse_ttml("this is not xml <")


def test_to_lrc_formats_timestamps():
    lrc = to_lrc(parse_ttml(LINE_TTML))
    lines = lrc.split("\n")
    assert len(lines) == 2
    assert lines[0] == "[00:01.00]First line"


def test_to_sync_json_matches_output_sync_shape():
    parsed = parse_ttml(WORD_TTML)
    sync = json.loads(to_sync_json(parsed, noise=0.0))
    assert len(sync["lines"]) == 1
    entry = sync["lines"][0]
    assert list(entry) == ["start", "end", "chars"]
    assert entry["start"] == 0
    assert entry["end"] == len("Hello world") - 1
    assert len(entry["chars"]) == len("Hello world")
    assert entry["chars"][0] == pytest.approx(1.0)
    assert all(b >= a for a, b in zip(entry["chars"], entry["chars"][1:]))


def test_to_sync_json_caps_overlapping_background_vocal_timing():
    parsed = parse_ttml(BACKGROUND_TTML)
    sync = json.loads(to_sync_json(parsed, noise=0.0))
    text = parsed["lines"][0]["text"]
    chars = sync["lines"][0]["chars"]
    assert len(chars) == len(text)
    assert chars[0] == pytest.approx(1.0)
    # The lead vocal starts at 1.2 while "(Yes)" nominally ends at 1.5;
    # its characters must finish before the lead word.
    assert chars[text.index("I")] == pytest.approx(1.2)
    assert all(c <= chars[text.index("I")] for c in chars[:text.index("I")])
    assert all(b >= a for a, b in zip(chars, chars[1:]))


def test_to_sync_json_refuses_line_timed():
    parsed = parse_ttml(LINE_TTML)
    with pytest.raises(ValueError):
        to_sync_json(parsed)


def test_sync_json_noise_is_bounded_and_monotonic():
    parsed = parse_ttml(WORD_TTML)
    base = json.loads(to_sync_json(parsed, noise=0.0))["lines"][0]["chars"]
    noisy = json.loads(to_sync_json(parsed, seed=1))["lines"][0]["chars"]
    assert len(noisy) == len(base)
    assert any(n != b for n, b in zip(noisy, base))
    assert all(abs(n - b) <= 0.020001 for n, b in zip(noisy, base))
    assert all(b >= a for a, b in zip(noisy, noisy[1:]))


def test_user_agent_has_repo_link(monkeypatch):
    monkeypatch.delenv("LRC_RED_CONTACT", raising=False)
    ua = _user_agent()
    assert "lrc-sync/1.0" in ua
    assert "https://github.com/PixelAxolotl/lrc-sync" in ua
    assert "mailto:" not in ua


def test_user_agent_includes_contact_email(monkeypatch):
    monkeypatch.setenv("LRC_RED_CONTACT", "api@example.com")
    assert "mailto:api@example.com" in _user_agent()


# --- /api/lrcred endpoint ---

from fastapi.testclient import TestClient

import lrcred as lrcred_mod
import server


TRACK = {
    "isrc": "GBAYE9200070",
    "title": "Creep",
    "artist": "Radiohead",
    "album": "Pablo Honey",
    "duration": 238.64,
    "sync": "word",
    "page": "https://lrc.red/s/GBAYE9200070",
    "cover": "https://lrc.red/s/GBAYE9200070.webp",
}


def _client(monkeypatch, ttml=WORD_TTML, track=None):
    track = track or TRACK
    monkeypatch.setattr(lrcred_mod, "fetch_track", lambda isrc, timeout=30: track)
    monkeypatch.setattr(lrcred_mod, "fetch_ttml", lambda isrc, timeout=30: ttml)
    return TestClient(server.app)


def test_endpoint_line_track_returns_lrc_only(monkeypatch):
    client = _client(monkeypatch, ttml=LINE_TTML, track=dict(TRACK, sync="line"))
    resp = client.get("/api/lrcred", params={"id": "GBAYE9200070"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["timing"] == "line"
    assert body["lrc"].startswith("[00:01.00]")
    assert body["page"] == TRACK["page"]
    assert "syncJson" not in body


def test_endpoint_word_track_returns_sync_json(monkeypatch):
    client = _client(monkeypatch)
    resp = client.get("/api/lrcred", params={"id": "GBAYE9200070"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["timing"] == "word"
    assert body["title"] == "Creep"
    sync = json.loads(body["syncJson"])
    assert len(sync["lines"][0]["chars"]) == len("Hello world")


def test_endpoint_rejects_bad_id():
    client = TestClient(server.app)
    resp = client.get("/api/lrcred", params={"id": "1478499922"})
    assert resp.status_code == 400


def test_endpoint_returns_404_for_unsynced_track(monkeypatch):
    client = _client(monkeypatch, track=dict(TRACK, sync="none"))
    resp = client.get("/api/lrcred", params={"id": "GBAYE9200070"})
    assert resp.status_code == 404
    assert "no synced lyrics" in resp.json()["error"]


def test_endpoint_maps_service_errors(monkeypatch):
    def _unavailable(isrc, timeout=30):
        raise lrcred_mod.LrcRedError("lrc.red is temporarily unavailable", 502)

    monkeypatch.setattr(lrcred_mod, "fetch_track", _unavailable)
    client = TestClient(server.app)
    resp = client.get("/api/lrcred", params={"id": "GBAYE9200070"})
    assert resp.status_code == 502
    assert "unavailable" in resp.json()["error"]


def test_search_endpoint_returns_hits(monkeypatch):
    monkeypatch.setattr(
        lrcred_mod,
        "search_tracks",
        lambda q, after=None, timeout=30: {
            "hits": [{"isrc": "GBAYE9200070", "title": "Creep"}],
            "next": "p24",
        },
    )
    client = TestClient(server.app)
    resp = client.get("/api/lrcred/search", params={"q": "creep"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["hits"][0]["isrc"] == "GBAYE9200070"
    assert body["next"] == "p24"


def test_search_endpoint_maps_rate_limit(monkeypatch):
    def _limited(q, after=None, timeout=30):
        raise lrcred_mod.LrcRedError("lrc.red rate limit reached", 429)

    monkeypatch.setattr(lrcred_mod, "search_tracks", _limited)
    client = TestClient(server.app)
    resp = client.get("/api/lrcred/search", params={"q": "creep"})
    assert resp.status_code == 429


def test_search_endpoint_rejects_bad_cursor():
    client = TestClient(server.app)
    resp = client.get("/api/lrcred/search", params={"q": "creep", "after": "bad cursor!"})
    assert resp.status_code == 400
