"""Run the command line tool end to end with a fake speech model."""
import json
import os
import subprocess
import sys

import pytest

import aligner
import cli
import lrclib

LRC = "[00:01.00]hello world\n[00:05.00]foo bar\n"


@pytest.fixture
def run(monkeypatch, tmp_path):
    words = [aligner.WordTimestamp(w, s, s + 0.5, 0.9) for w, s in
             [("hello", 1.0), ("world", 1.5), ("foo", 5.0), ("bar", 5.5)]]
    monkeypatch.setattr(aligner, "get_backend", lambda m: lambda *a, **k: list(words))
    monkeypatch.setattr(aligner, "convert_to_wav", lambda p: str(tmp_path / "missing.wav"))
    (tmp_path / "a.mp3").write_bytes(b"x")
    # utf-8-sig: Windows Notepad starts files with a BOM.
    (tmp_path / "l.txt").write_text("hello world\nfoo bar\n", encoding="utf-8-sig")
    monkeypatch.chdir(tmp_path)

    def _run(*args):
        monkeypatch.setattr(sys, "argv", [
            "cli.py", "-a", "a.mp3", "-l", "l.txt", "--language", "en", *args])
        cli.main()
    return _run


def test_stdout_is_only_the_lrc(run, capsys, tmp_path):
    run()
    assert capsys.readouterr().out == LRC
    assert [p.name for p in tmp_path.glob("*.json")] == ["output_sync.json"]


def test_line_level_writes_no_json(run, capsys, tmp_path):
    run("--line-level")
    assert capsys.readouterr().out == LRC
    assert not list(tmp_path.glob("*.json"))


def test_output_file_and_character_level(run, tmp_path):
    run("-o", "out.lrc", "--characterlevel")
    assert (tmp_path / "out.lrc").read_text(encoding="utf-8") == LRC
    assert len(json.loads((tmp_path / "words.json").read_text())["words"]) == 4
    assert len(json.loads((tmp_path / "output_sync.json").read_text())["lines"]) == 2


@pytest.mark.parametrize("flag, expected", [((), True), (("--no-interpolate",), False)])
def test_no_interpolate_reaches_the_matcher(run, monkeypatch, flag, expected):
    seen = {}
    real = aligner.match_lyrics_to_words

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)
    monkeypatch.setattr(aligner, "match_lyrics_to_words", spy)
    # The fake words spell the lyrics, which would skip the matcher.
    monkeypatch.setattr(aligner, "_lines_from_aligned_words", lambda *a: None)
    run(*flag)
    assert seen["interpolate_fallback"] is expected


def test_publish_fields_are_checked_before_aligning(run, monkeypatch):
    monkeypatch.setattr(cli, "align", lambda **k: pytest.fail("aligned first"))
    with pytest.raises(SystemExit):
        run("--publish", "--track", "T")


def test_publish(run, monkeypatch):
    sent = {}
    monkeypatch.setattr(lrclib, "publish_lrc", lambda **k: sent.update(k) or {})
    run("--publish", "--track", "T", "--artist", "A", "--duration", "10")
    assert sent["lrc_text"] == LRC


@pytest.mark.parametrize("endpoint, blocked", [
    (None, False),
    ("https://hf-mirror.com", True),
    ("https://huggingface.co.evil.example", True),
])
def test_hf_token_is_never_sent_to_a_mirror(endpoint, blocked):
    env = {k: v for k, v in os.environ.items() if not k.startswith("HF_")}
    if endpoint:
        env["HF_ENDPOINT"] = endpoint
    code = ("import aligner, os; print(os.environ['HF_ENDPOINT'], "
            "os.environ.get('HF_HUB_DISABLE_IMPLICIT_TOKEN'))")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                         text=True, check=True, cwd=os.path.dirname(aligner.__file__)).stdout.split()
    assert out == [endpoint or "https://huggingface.co", "1" if blocked else "None"]


def test_publish_stops_before_replacing(run, monkeypatch, capsys):
    def exists(**kwargs):
        assert kwargs["replace"] is False
        raise lrclib.ExistingLyrics({"id": 7, "syncedLyrics": "x"})

    monkeypatch.setattr(lrclib, "publish_lrc", exists)
    with pytest.raises(SystemExit) as stop:
        run("--publish", "--track", "T", "--artist", "A", "--duration", "10")
    assert stop.value.code == 1
    assert "--replace" in capsys.readouterr().err
