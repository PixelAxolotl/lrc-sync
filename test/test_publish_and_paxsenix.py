import io
import json

import pytest

import lrclib
import paxsenix


@pytest.mark.parametrize("tag, seconds", [
    ("[00:20.5]", 20.5), ("[00:20.50]", 20.5), ("[00:20.500]", 20.5),
    ("[00:20]", 20), ("[100:00.00]", 6000)])
def test_time_tags(tag, seconds):
    assert lrclib._tag_seconds(lrclib._TIME_TAG_RE.search(tag)) == seconds
    assert lrclib.strip_timestamps(f"[ar:X]\n{tag}<00:20.60>hi") == "hi"


def test_section_headers_are_kept():
    assert lrclib.strip_timestamps("[Chorus: Anna]\nhi") == "[Chorus: Anna]\nhi"


def test_three_digit_order_is_checked():
    assert lrclib.validate_lrc("[00:20.000]a\n[00:10.000]b\n[00:10.0]c") == {
        "duplicates": [3], "out_of_order": [2]}


@pytest.fixture
def lrclib_server(monkeypatch):
    calls = {}

    class Response(io.BytesIO):
        status = 201

    def fake(req, timeout=30, action="request", attempts=1):
        calls[action] = req
        return Response({
            "challenge request": json.dumps({"prefix": "a", "target": "F" * 64}).encode(),
            "lookup": b'{"id": 5}', "publish": b""}[action])
    monkeypatch.setattr(lrclib, "_urlopen_with_retries", fake)
    monkeypatch.setattr(lrclib, "search_records", lambda *a: [])
    return calls


def test_untimed_text_is_not_published_as_synced(lrclib_server):
    lrclib.publish_lrc("Track", "Artist", 100, "just\nplain")
    body = json.loads(lrclib_server["publish"].data)
    assert (body["plainLyrics"], body["syncedLyrics"]) == ("just\nplain", "")


def test_synced_publish_and_confirmation(lrclib_server):
    assert lrclib.publish_lrc("Track", "Artist", 100, "[00:01.000]hi")["id"] == 5
    body = json.loads(lrclib_server["publish"].data)
    assert (body["plainLyrics"], body["syncedLyrics"]) == ("hi", "[00:01.000]hi")
    assert "artist_name=Artist&track_name=Track" in lrclib_server["lookup"].full_url


def test_lrc_without_text_is_not_published(lrclib_server):
    with pytest.raises(ValueError):
        lrclib.publish_lrc("Track", "Artist", 100, "[ar:X]\n[00:01.00]")
    assert not lrclib_server


@pytest.mark.parametrize("raw, want", [
    ("https://music.apple.com/us/album/abbey-road/1441164426?i=1441164589", "1441164589"),
    ("https://music.apple.com/us/album/x/111?i=222&l=en", "222"),
    ("https://music.apple.com/us/song/x/1478499922", "1478499922"),
    ("1478499922", "1478499922")])
def test_apple_id(raw, want):
    assert paxsenix.extract_apple_id(raw) == want


def ttml(body):
    return ('<tt xmlns="http://www.w3.org/ns/ttml" xmlns:ttm="http://www.w3.org/ns/ttml#metadata" '
            'xmlns:itunes="http://music.apple.com/lyric-ttml-internal" itunes:timing="Word">'
            f'<body><div>{body}</div></body></tt>')


def span(text, begin):
    return f'<span begin="{begin}" end="{begin + 0.5}">{text}</span>'


@pytest.mark.parametrize("body, want", [
    (span("beau", 1) + span("ti", 2) + span("ful", 3) + " " + span("day", 4), "beautiful day"),
    (span("Hello ", 1) + span("world", 2), "Hello world"),
    (span("Mirror", 1) + span("on", 2), "Mirror on"),
    (span("oh", 1) + " " + span("day", 2) + '<span ttm:role="x-bg">' + span("(ooh", 3)
     + " " + span("ooh)", 4) + "</span>", "oh day (ooh ooh)"),
    ("no word times", "no word times")])
def test_word_spacing(body, want):
    parsed = paxsenix.parse_ttml(ttml(f'<p begin="1" end="5">{body}</p>'))
    assert parsed["lines"][0]["text"] == want
    line = json.loads(paxsenix.to_sync_json(parsed, noise=0))["lines"][0]
    assert len(line["chars"]) == len(want)
    assert line["chars"] == sorted(line["chars"])
