from aligner import WordTimestamp, _lines_from_aligned_words


def words(*items):
    return [WordTimestamp(w, t, t + 0.5, c) for w, t, c in items]


def test_repeated_lines_keep_their_own_times():
    lines, warnings, spans = _lines_from_aligned_words(
        ["na na", "♪", "", "na na"],
        words(("na", 1.0, 0.9), (" na", 2.0, 0.9), (" na", 9.0, 0.01), (" na", 10.0, 0.9)))
    assert [(l.line, l.start) for l in lines] == [("na na", 1.0), ("♪", 1.0), ("na na", 9.0)]
    assert spans == [(0, 1), None, (2, 2)]  # the 0.01 word is not counted
    assert warnings == []


def test_transcribed_words_are_left_to_the_matcher():
    assert _lines_from_aligned_words(["hello there"], words(("hallo", 1.0, 0.9))) is None


def test_word_crossing_lines_is_left_to_the_matcher():
    assert _lines_from_aligned_words(["ab", "cd"], words(("abc", 1.0, 0.9), ("d", 2.0, 0.9))) is None
