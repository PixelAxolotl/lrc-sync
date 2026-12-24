"""Regression tests for the lyric matcher.

Covers the invariants that a hand-written golden LRC could not check, and which
the LRCLIB benchmark surfaced as real bugs:

* a punctuation-only line ("♪") must still get an output entry, otherwise the
  result has fewer lines than the input and every later line is shifted
  relative to its source (Rokudenashi - アルビレオ: 52 in, 49 out)
* output must be monotonic and preserve input order
* bigram similarity must beat the legacy bag-of-characters score on CJK
* the interpolated fallback must not stack into a 1s-per-line ramp
"""
import re
import sys
import os


import pytest

import aligner


def W(word, start, end, conf=0.9):
    return aligner.WordTimestamp(word=word, start=start, end=end, confidence=conf)


def test_punctuation_only_line_is_preserved():
    lyrics = ["real line one", "♪", "another real line", "♪♪", "final line"]
    words = [W("real", 1, 2), W("line", 2, 3), W("one", 3, 4),
             W("another", 10, 11), W("real", 11, 12), W("line", 12, 13),
             W("final", 20, 21), W("line", 21, 22)]

    lines, _, _ = aligner.match_lyrics_to_words(lyrics, words, return_spans=True)

    assert len(lines) == len(lyrics), \
        f"line count must match input: got {len(lines)}, want {len(lyrics)}"
    assert [l.line for l in lines] == lyrics, "input order must be preserved"


def test_blank_line_is_still_dropped():
    lyrics = ["a real line", "   ", "another real line"]
    words = [W("a", 1, 2), W("real", 2, 3), W("line", 3, 4),
             W("another", 10, 11), W("real", 11, 12), W("line", 12, 13)]
    lines, _, _ = aligner.match_lyrics_to_words(lyrics, words, return_spans=True)
    assert len(lines) == 2, f"whitespace-only line should be dropped, got {len(lines)}"


def test_output_is_monotonic():
    lyrics = ["first line here", "second line here", "third line here"]
    words = [W("first", 5, 6), W("line", 6, 7), W("here", 7, 8),
             W("second", 30, 31), W("line", 31, 32), W("here", 32, 33),
             W("third", 60, 61), W("line", 61, 62), W("here", 62, 63)]
    lines, _, _ = aligner.match_lyrics_to_words(lyrics, words, return_spans=True)
    starts = [l.start for l in lines]
    assert starts == sorted(starts), f"timestamps not monotonic: {starts}"


def test_bigram_beats_bag_of_chars_on_cjk():
    # Both lines are common kana; only order distinguishes them.
    a = "ほっといて"          # ほっといて
    b_unrelated = "いてほっと"  # same chars, reversed
    truth = "ほっといて"
    wrong = "いてほっと"
    assert aligner._similarity(truth, truth, mode="bigram") > \
        aligner._similarity(truth, wrong, mode="bigram"), \
        "bigram must prefer the correctly ordered text"
    assert aligner._similarity(truth, wrong, mode="sets") == \
        aligner._similarity(truth, truth, mode="sets"), \
        "the legacy score is order-blind by design; this is the known weakness"


def test_consecutive_unmatched_lines_do_not_stack_into_a_ramp():
    """Unmatched lines must be interpolated, not prev+1s each."""
    # The transcript covers only the first and last lines; the middle ones are
    # absent, which is the shape that previously produced a 1s-per-line ramp.
    lyrics = [f"matched line {i}" for i in range(1, 9)]
    words = [W("matched", 1, 2), W("line", 2, 3), W("1", 3, 4)]
    for i in range(8, 12):
        words += [W("matched", 10 * i, 10 * i + 1),
                  W("line", 10 * i + 1, 10 * i + 2),
                  W(str(i), 10 * i + 2, 10 * i + 3)]

    lines, _, _ = aligner.match_lyrics_to_words(lyrics, words, return_spans=True)
    assert len(lines) == len(lyrics)
    starts = [l.start for l in lines]
    gaps = [round(b - a, 2) for a, b in zip(starts, starts[1:])]
    # with interpolation the spacing tracks the real 10s gaps, not a fixed 1.0
    assert max(gaps) > 2.0, \
        f"unmatched lines look like a fixed ramp, gaps={gaps}"
    assert starts == sorted(starts)


def test_normalize_folds_fullwidth_forms():
    assert aligner._normalize("ＴＯＫＩＯ") == aligner._normalize("TOKIO")
    assert aligner._normalize("ＡＢＣ　ＤＥＦ") == aligner._normalize("ABC DEF")

def test_pasted_lrc_tags_are_dropped(monkeypatch):
    monkeypatch.setattr(aligner, "get_backend", lambda m: lambda *a, **k: [W("foo", 3, 4)])
    monkeypatch.setattr(aligner, "convert_to_wav", lambda p: "missing.wav")
    res = aligner.align("x", "[ar:X]\r\n[00:12.00]foo\r\n", language="en")
    assert res.lrc_text == "[00:03.00]foo\n"


def starts(lyrics, words, **k):
    lines, warnings, _ = aligner.match_lyrics_to_words(lyrics, words, return_spans=True, **k)
    return [round(l.start, 2) for l in lines], warnings


def sung(text, at, step=0.5):
    return [W(w, at + i * step, at + i * step + 0.4) for i, w in enumerate(text.split())]


@pytest.mark.parametrize("line", ["la", "hello world", "you and me now", "君が好き だよ",
                                  "i want to hold your hand tonight"])
def test_repeated_lines_get_their_own_times(line):
    words = sung(line, 1) + sung(line, 10) + sung(line, 20)
    assert starts([line] * 3, words) == ([1, 10, 20], [])


SONG = ["bright morning sun", "silver river flows", "golden autumn leaves",
        "quiet winter snow", "gentle summer rain", "burning desert sand"]


@pytest.mark.parametrize("mode", aligner.SIMILARITY_MODES)
@pytest.mark.parametrize("extra", [0, 60, 200])
def test_long_intro_does_not_lose_the_song(extra, mode):
    words = [W("mmm", i * 0.2, i * 0.2 + 0.1) for i in range(extra)]
    for i, line in enumerate(SONG):
        words += sung(line, 60 + 8 * i)
    assert starts(SONG, words, similarity_mode=mode) == ([60, 68, 76, 84, 92, 100], [])


def test_guesses_never_move_matched_lines():
    lyrics = [SONG[0], SONG[1], "aaa", "bbb", "ccc", "ddd", SONG[2], SONG[3], SONG[4]]
    words = sung(SONG[0], 0) + sung(SONG[1], 10, .1) + sung(SONG[2], 12) \
        + sung(SONG[3], 20) + sung(SONG[4], 30)
    got, warnings = starts(lyrics, words)
    assert got == [0, 10, 10.4, 10.8, 11.2, 11.6, 12, 20, 30]
    assert warnings[0].startswith("4 of 9 lines") and "line 3, 4, 5, 6" in warnings[0]


def test_guesses_before_the_first_match_stay_distinct():
    got, _ = starts(["aaa", "bbb", "ccc", SONG[0], SONG[1]],
                    sung(SONG[0], 4) + sung(SONG[1], 30))
    assert got == [0, 1.33, 2.67, 4, 30]


def test_long_transcript_keeps_single_characters_and_word_boundaries():
    words = ["君", "と", "ab", "c" * 17000]
    assert aligner._line_candidates("君", words, 1, 1, "bigram", 0.4) == [(0, 0, 1.0)]
    assert aligner._line_candidates("君とab", words, 3, 0, "bigram", 0.7) == [
        (0, 2, 1.0), (1, 2, 0.8),
    ]


def test_fast_candidate_scores_equal_the_plain_ones():
    import random
    rng = random.Random(1)
    for _ in range(200):
        words = ["".join(rng.choices("ab君 ", k=rng.randint(1, 4))).strip() or "a"
                 for _ in range(12)]
        line = "".join(rng.choices("ab君", k=rng.randint(1, 9)))
        fast = aligner._line_candidates(line, words, 3, 4, "bigram", 0.1)
        expected = []
        target = aligner._char_ngrams(line)
        for i in range(len(words)):
            scores = []
            for end in range(i + 1, min(i + 7, len(words)) + 1):
                grams = aligner._char_ngrams("".join(words[i:end]))
                scores.append(2.0 * len(target & grams) / (len(target) + len(grams)))
            best = max(scores)
            if best > 0.1:
                expected.append((i, i + scores.index(best), best))
        assert fast == expected
        for i, j, score in fast:
            assert score == pytest.approx(aligner._bigram_f1(line, " ".join(words[i:j + 1])))
            assert score == pytest.approx(max(
                aligner._bigram_f1(line, " ".join(words[i:e + 1]))
                for e in range(i, min(i + 7, len(words)))))


def test_negative_offset_keeps_timestamps_publishable(monkeypatch):
    import lrclib
    words = sung(SONG[0], 1) + sung(SONG[1], 3) + sung(SONG[2], 9)
    monkeypatch.setattr(aligner, "get_backend", lambda m: lambda *a, **k: words)
    monkeypatch.setattr(aligner, "convert_to_wav", lambda p: "missing.wav")
    lrc = aligner.align("x", "\n".join(SONG[:3]), language="en", offset=-5).lrc_text
    assert re.findall(r"\[(.*?)\]", lrc) == ["00:00.00", "00:00.01", "00:04.00"]
    assert not any(lrclib.validate_lrc(lrc).values())


def _sung(text, start):
    return [W(c, start + 0.3 * k, start + 0.3 * k + 0.3)
            for k, c in enumerate(text)]


def test_later_line_that_resembles_the_opening_does_not_take_its_place():
    """The opening is misheard as something close to the last line. Matching
    that line there would leave no words for all the lines before it."""
    lyrics = ["abcde", "fghij", "klmno", "pqrst", "uvwxy", "ZZabZZ"]
    heard = (_sung("ZZxbZZ", 28) + _sung("9" * 24, 31) + _sung("klmno", 45)
             + _sung("pqrst", 50) + _sung("8" * 8, 60) + _sung("ZZabZZ", 120))
    lines, _, spans = aligner.match_lyrics_to_words(lyrics, heard, return_spans=True)
    assert [round(ln.start) for ln, s in zip(lines, spans) if s] == [45, 50, 120]
    assert [s is not None for s in spans] == [False, False, True, True, False, True]


def test_lines_can_share_one_transcribed_word():
    heard = [W(w, float(k), k + 0.9)
             for k, w in enumerate(["hello", "worldfoo", "bar"])]
    _, _, spans = aligner.match_lyrics_to_words(["hello world", "foo bar"], heard, return_spans=True)
    assert spans == [(0, 1), (1, 2)]
