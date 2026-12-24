import json

import pytest

from lrclib import (ExistingLyrics, _comparable, publish_lrc, solve_challenge,
                    strip_timestamps, validate_lrc)


def test_strip_timestamps_removes_tags():
    lrc = "[00:01.00]Hello\n[00:02.50]World\n"
    assert strip_timestamps(lrc) == "Hello\nWorld"


def test_strip_timestamps_skips_empty_lines():
    lrc = "[00:01.00]Hello\n[00:02.00]   \n[00:03.00]World\n"
    assert strip_timestamps(lrc) == "Hello\nWorld"


def test_solve_challenge_trivial_target():
    # Target of all F's is the maximum: nonce 0 always satisfies it.
    nonce = solve_challenge("prefix", "FF" * 32)
    assert nonce == "0"


def test_publish_lrc_requires_track_name():
    with pytest.raises(ValueError):
        publish_lrc("  ", "artist", 100, "[00:01.00]x")


def test_publish_lrc_requires_artist_name():
    with pytest.raises(ValueError):
        publish_lrc("track", " ", 100, "[00:01.00]x")


def test_publish_lrc_requires_positive_duration():
    with pytest.raises(ValueError):
        publish_lrc("track", "artist", 0, "[00:01.00]x")


def test_publish_lrc_requires_lrc_text():
    with pytest.raises(ValueError):
        publish_lrc("track", "artist", 100, "  ")


def test_validate_lrc_detects_duplicates():
    lrc = "[00:01.00]A\n[00:01.00]B\n[00:02.00]C\n"
    assert validate_lrc(lrc)["duplicates"] == [2]


def test_validate_lrc_detects_out_of_order():
    bad = "[00:02.00]A\n[00:01.00]B\n"
    assert validate_lrc(bad)["out_of_order"] == [2]
    good = "[00:01.00]A\n[00:02.00]B\n"
    assert validate_lrc(good) == {"duplicates": [], "out_of_order": []}


@pytest.fixture
def lrclib_server(monkeypatch):
    """Stand in for every LRCLIB call; no test may reach the real database."""
    import io
    import urllib.request

    import lrclib

    state = {"search": [], "get": None, "sent": [], "error": None}

    class Response(io.BytesIO):
        status = 201

        def __exit__(self, *args):
            return False

    def urlopen(req, timeout=None):
        state["sent"].append(json.loads(req.data))
        if state["error"]:
            raise state["error"]
        return Response(b'{"id": 1}')

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(lrclib, "request_challenge",
                        lambda: {"prefix": "p", "target": "FF" * 32})
    monkeypatch.setattr(lrclib, "search_records", lambda *a: state["search"])
    monkeypatch.setattr(lrclib, "lookup_record", lambda *a: state["get"])
    return state


def _record(**changes):
    return {"id": 7, "trackName": "Don't Stop!", "artistName": "Beyoncé",
            "albumName": "", "duration": 101, "syncedLyrics": "[00:01.00]old",
            "plainLyrics": "old", "hasWordSync": True, **changes}


def test_publish_asks_before_replacing(lrclib_server):
    lrclib_server["search"] = [_record()]
    with pytest.raises(ExistingLyrics, match="word-synced"):
        publish_lrc("dont stop", "Beyonce", 100, "[00:01.00]new")
    assert lrclib_server["sent"] == []
    publish_lrc("dont stop", "Beyonce", 100, "[00:01.00]new", replace=True)
    assert len(lrclib_server["sent"]) == 1


@pytest.mark.parametrize("other", [
    {"duration": 110}, {"albumName": "Live"}, {"artistName": "Someone"},
    {"syncedLyrics": "[00:01.00]new", "plainLyrics": "new"},
])
def test_publish_does_not_ask_when_nothing_is_replaced(lrclib_server, other):
    lrclib_server["search"] = [_record(**other)]
    publish_lrc("Don't Stop!", "Beyoncé", 100, "[00:01.00]new")
    assert len(lrclib_server["sent"]) == 1


def test_publish_checks_the_album_entry_search_missed(lrclib_server):
    lrclib_server["get"] = _record(albumName="Four")
    with pytest.raises(ExistingLyrics):
        publish_lrc("Don't Stop!", "Beyoncé", 100, "[00:01.00]new", album_name="Four")


def test_voicing_marks_keep_japanese_titles_apart():
    assert _comparable("がき") != _comparable("かき")


@pytest.mark.parametrize("text", [
    "[00:01.00]a\nb", "a\n[00:02.00]b", "[00:01.00]a\n[Chorus]\n[00:03.00]b"])
def test_publish_refuses_half_timed_text(lrclib_server, text):
    with pytest.raises(ValueError, match="no timestamp"):
        publish_lrc("t", "a", 100, text)
    assert lrclib_server["sent"] == []


def test_publish_strips_word_tags_and_bom(lrclib_server):
    publish_lrc("t", "a", 100,
                "\ufeff[ar:x]\n[00:01.00] <00:01.00> Hi <00:01.50> there <00:02.00>\n"
                "[00:03.00]<00:03.00>こ<00:03.20>ん\n[00:04.00]")
    sent = lrclib_server["sent"][0]
    assert sent["syncedLyrics"] == "[ar:x]\n[00:01.00] Hi there\n[00:03.00]こん\n[00:04.00]"
    assert sent["plainLyrics"] == "Hi there\nこん"


def test_publish_treats_a_time_inside_a_line_as_plain(lrclib_server):
    publish_lrc("t", "a", 100, "meet at [12:30] tonight\nok")
    assert lrclib_server["sent"][0]["syncedLyrics"] == ""


@pytest.mark.parametrize("duration", [0.5, 3601, 215000])
def test_publish_refuses_a_duration_lookups_reject(duration):
    with pytest.raises(ValueError, match="Duration"):
        publish_lrc("t", "a", duration, "[00:01.00]x")


def test_lost_reply_is_not_resent_or_called_failed(lrclib_server):
    lrclib_server["error"] = TimeoutError("timed out")
    with pytest.raises(RuntimeError, match="may or may not"):
        publish_lrc("t", "a", 100, "[00:01.00]x")
    assert len(lrclib_server["sent"]) == 1
