"""Open Lyrics sources. The response shapes follow ivLyrics' provider."""

import json

import pytest

import openlyrics

LRCMUX = {
    "meta": {"level": "word"},
    "track": {"isrc": "GBAYE9200070"},
    "lines": [
        {"text": "Hello world", "start": 1000, "end": 3000, "words": [
            {"text": "Hello", "start": 1000, "end": 1800},
            {"text": "world", "start": 2000, "end": 3000}]},
        {"text": "No words here", "start": 4000, "end": 6000},
    ],
}
LIRIQO = {"primary": {"syncLevel": "line", "timed": [
    {"text": "Liriqo line", "start": 500, "end": 2000}]}}
ITUNES = {"results": [
    {"trackId": 1, "trackName": "Other Song", "artistName": "Band"},
    {"trackId": 2, "trackName": "My Song (Remastered)", "artistName": "Band"},
]}
TTML = ('<tt xmlns="http://www.w3.org/ns/ttml"><body><div>'
        '<p begin="7.5" end="9">From Apple</p></div></body></tt>')


def _fake(monkeypatch, responses):
    """Serve `responses` by host; a missing host fails like a dead server."""
    seen = []

    def get_json(url):
        seen.append(url)
        for host, body in responses.items():
            if host in url:
                return body
        raise OSError("unreachable")

    monkeypatch.setattr(openlyrics, "_get_json", get_json)
    monkeypatch.setattr(openlyrics, "fetch_ttml", lambda track_id: TTML)
    return seen


def test_word_timed_beats_line_timed(monkeypatch):
    _fake(monkeypatch, {"lrcmux": LRCMUX, "liriqo": LIRIQO})
    found = openlyrics.find_lyrics(isrc="gb-aye-92-00070")
    assert found["source"] == "lrcmux" and found["timing"] == "word"
    assert found["lrc"] == "[00:01.00]Hello world\n[00:04.00]No words here"
    chars = json.loads(found["syncJson"])["lines"]
    assert [(c["start"], c["end"]) for c in chars] == [(0, 10), (11, 23)]


def test_one_server_down_does_not_hide_the_others(monkeypatch):
    _fake(monkeypatch, {"liriqo": LIRIQO})
    found = openlyrics.find_lyrics(isrc="GBAYE9200070")
    assert (found["source"], found["timing"]) == ("liriqo", "line")
    assert found["lrc"] == "[00:00.50]Liriqo line"
    assert "syncJson" not in found


def test_title_and_artist_go_through_the_apple_catalogue(monkeypatch):
    seen = _fake(monkeypatch, {"itunes": ITUNES})
    found = openlyrics.find_lyrics(title="My Song", artist="Band")
    assert found["source"] == "apple-music"
    assert found["lrc"] == "[00:07.50]From Apple"
    assert len(seen) == 1  # no ISRC, so the ISRC servers are not asked


def test_a_plain_title_beats_a_live_one(monkeypatch):
    _fake(monkeypatch, {"itunes": {"results": [
        {"trackId": 1, "trackName": "My Song (Live)", "artistName": "Band"},
        {"trackId": 2, "trackName": "My Song", "artistName": "Band"}]}})
    picked = []
    monkeypatch.setattr(openlyrics, "fetch_ttml",
                        lambda track_id: picked.append(track_id) or TTML)
    openlyrics.find_lyrics(title="My Song", artist="Band")
    assert picked == ["2"]


def test_japanese_titles_are_searched_in_the_japanese_store(monkeypatch):
    seen = _fake(monkeypatch, {"itunes": {"results": []}})
    for title, japanese in (("アイドル", True), ("Idol", False)):
        with pytest.raises(openlyrics.NotFound):
            openlyrics.find_lyrics(title=title, artist="YOASOBI")
        assert ("country=JP" in seen[-1]) is japanese


def test_a_different_song_is_not_accepted(monkeypatch):
    _fake(monkeypatch, {"itunes": ITUNES})
    with pytest.raises(openlyrics.NotFound):
        openlyrics.find_lyrics(title="Missing Song", artist="Band")


def test_another_recording_is_ignored(monkeypatch):
    _fake(monkeypatch, {"lrcmux": LRCMUX})
    with pytest.raises(openlyrics.NotFound):
        openlyrics.find_lyrics(isrc="JPU901800227")


def test_untimed_lines_are_not_returned(monkeypatch):
    _fake(monkeypatch, {"lrcmux": {"meta": {"level": "none"},
                                   "lines": [{"text": "Plain", "start": 0}]}})
    with pytest.raises(openlyrics.NotFound):
        openlyrics.find_lyrics(isrc="GBAYE9200070")


def test_all_servers_down_is_reported_as_unreachable(monkeypatch):
    _fake(monkeypatch, {})
    with pytest.raises(openlyrics.Unreachable):
        openlyrics.find_lyrics(isrc="GBAYE9200070", title="a", artist="b")


@pytest.mark.parametrize("kwargs", [{}, {"title": "x"}, {"isrc": "nonsense"}])
def test_bad_queries(kwargs):
    with pytest.raises(ValueError):
        openlyrics.find_lyrics(**kwargs)


def test_cli_writes_the_lrc_and_sync_file(monkeypatch, tmp_path):
    _fake(monkeypatch, {"lrcmux": LRCMUX})
    out = tmp_path / "song.lrc"
    openlyrics.main(["--isrc", "GBAYE9200070", "-o", str(out)])
    assert out.read_text(encoding="utf-8").startswith("[00:01.00]Hello world")
    assert (tmp_path / "song_sync.json").exists()


@pytest.mark.parametrize("error, status", [
    (ValueError("bad"), 400), (openlyrics.NotFound("none"), 404),
    (openlyrics.Unreachable("down"), 502)])
def test_endpoint_errors(monkeypatch, error, status):
    import server
    from fastapi.testclient import TestClient

    def fail(**kwargs):
        raise error

    monkeypatch.setattr(openlyrics, "find_lyrics", fail)
    client = TestClient(server.app, base_url="http://127.0.0.1")
    assert client.get("/api/openlyrics?isrc=x").status_code == status
