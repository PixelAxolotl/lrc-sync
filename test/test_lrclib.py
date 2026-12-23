import pytest

from lrclib import strip_timestamps, solve_challenge, publish_lrc, validate_lrc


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
