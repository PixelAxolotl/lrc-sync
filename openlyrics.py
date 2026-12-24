"""Find synced lyrics on the public servers behind "Open Lyrics".

Open Lyrics is a lyrics provider in ivLyrics
(https://github.com/ivLis-Studio/ivLyrics). This asks the same public servers:

- lrcmux and liriqo, by ISRC;
- Apple's catalogue for a title and artist, then Paxsenix for that track.

ivLyrics also asks Paxsenix's Kugou search, which is left out here because
Paxsenix refuses search requests (see paxsenix.py).

Usage:
    python openlyrics.py --artist "Artist" --title "Song" -o song.lrc
    python openlyrics.py --isrc GBAYE9200070
"""

import argparse
import json
import re
import sys
import unicodedata
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from paxsenix import fetch_ttml, parse_ttml, to_lrc, to_sync_json

ITUNES_URL = "https://itunes.apple.com/search"
LRCMUX_URL = "https://api.lrcmux.dev/get"
LIRIQO_URL = "https://api.liriqo-alfarrizi.my.id/v1/lyrics"
USER_AGENT = "lrc-sync/1.0"
_MAX_BYTES = 4 * 1024 * 1024
_WORD_LEVELS = ("word", "syllable", "character")


class NotFound(Exception):
    """The servers answered, but none had synced lyrics for this song."""


class Unreachable(Exception):
    """No server could be asked."""


def _get_json(url: str):
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read(_MAX_BYTES).decode("utf-8"))


def _normalize_isrc(value) -> str:
    isrc = re.sub(r"[\s-]", "", str(value or "")).upper()
    return isrc if re.fullmatch(r"[A-Z]{2}[A-Z0-9]{3}\d{7}", isrc) else ""


def _seconds(value):
    """The servers give milliseconds; None means the time is missing."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number / 1000 if 0 <= number <= 86_400_000 else None


def _split_text(text: str, words) -> list[dict] | None:
    """Time `words` against `text`, keeping the spacing of `text`.

    Returns None when the words are untimed or do not spell out the line.
    """
    out, pos = [], 0
    for word in words or []:
        if not isinstance(word, dict):
            return None
        start, end = _seconds(word.get("start")), _seconds(word.get("end"))
        body = "".join(str(word.get("text") or "").split())
        if start is None or end is None or end < start or not body:
            return None
        first = pos
        for char in body:
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos >= len(text) or text[pos] != char:
                return None
            pos += 1
        while pos < len(text) and text[pos].isspace():
            pos += 1
        out.append({"start": start, "end": end, "text": text[first:pos]})
    return out if out and pos == len(text) else None


def _parse_track(rows, level, words_by_id) -> dict | None:
    """Turn a server's rows into paxsenix's parsed shape."""
    level = str(level or "").lower()
    if level in ("none", "plain") or not isinstance(rows, list):
        return None
    lines = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("isInstrumental"):
            continue
        text = str(row.get("text") or "").strip()
        if not text:
            continue
        words = None
        if level in _WORD_LEVELS:
            words = _split_text(
                text, row.get("words") or words_by_id.get(str(row.get("id", index))))
        start = _seconds(row.get("start"))
        if start is None and words:
            start = words[0]["start"]
        if start is None:
            continue
        end = _seconds(row.get("end")) or (words[-1]["end"] if words else start)
        lines.append({"start": start, "end": end, "text": text, "words": words})
    # All-zero times mean the server had no timing to give.
    if not any(line["start"] or line["end"] for line in lines):
        return None
    lines.sort(key=lambda line: line["start"])
    word_timed = any(line["words"] for line in lines)
    if word_timed:
        for line in lines:
            line["words"] = line["words"] or [
                {k: line[k] for k in ("start", "end", "text")}]
    return {"timing": "word" if word_timed else "line", "lines": lines}


def _from_lrcmux(isrc: str) -> list[dict]:
    body = _get_json(f"{LRCMUX_URL}?{urllib.parse.urlencode({'isrc': isrc})}")
    if not isinstance(body, dict) or body.get("error") or _other_recording(body, isrc):
        return []
    meta = body.get("meta") or {}
    return [_parse_track(body.get("lines"), meta.get("level"), {})]


def _from_liriqo(isrc: str) -> list[dict]:
    body = _get_json(f"{LIRIQO_URL}?{urllib.parse.urlencode({'isrc': isrc})}")
    if not isinstance(body, dict) or body.get("error") or _other_recording(body, isrc):
        return []
    tracks = [body.get("primary"), *(body.get("tracks") or [])]
    return [_parse_track(t.get("timed"), t.get("syncLevel"), t.get("words") or {})
            for t in tracks if isinstance(t, dict)]


def _other_recording(body: dict, isrc: str) -> bool:
    for key in ("metadata", "track"):
        found = _normalize_isrc((body.get(key) or {}).get("isrc"))
        if found:
            return found != isrc
    return False


def _comparable(value) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", text)
    return " ".join(re.sub(r"[^\w]+", " ", text).split())


def _same_song(item: dict, title: str, artist: str) -> bool:
    if _comparable(item.get("trackName")) != _comparable(title):
        return False
    wanted = _comparable(artist)
    found = _comparable(item.get("artistName"))
    return bool(wanted and found) and (wanted in found or found in wanted)


def _from_apple(title: str, artist: str) -> list[dict]:
    params = {"term": f"{title} {artist}", "entity": "song", "limit": 25}
    # The US store renames many Japanese songs ("アイドル" is listed as "Idol").
    if re.search(r"[\u3040-\u30ff\u3400-\u9fff]", title + artist):
        params["country"] = "JP"
    body = _get_json(f"{ITUNES_URL}?{urllib.parse.urlencode(params)}")
    matches = [item for item in body.get("results") or []
               if _same_song(item, title, artist) and item.get("trackId")]
    if not matches:
        return []
    # "(Live)" or "(music box)" only wins when no title matches in full.
    wanted = title.casefold()
    best = min(matches, key=lambda m: str(m.get("trackName")).casefold() != wanted)
    parsed = parse_ttml(fetch_ttml(str(best["trackId"])))
    return [parsed] if parsed["lines"] else []


def find_lyrics(title: str = "", artist: str = "", isrc: str = "") -> dict:
    """Best synced lyrics for the song: word-timed first, then most lines.

    Returns {"source", "timing", "lrc"} and, when word-timed, "syncJson".
    """
    title, artist = (title or "").strip(), (artist or "").strip()
    code = _normalize_isrc(isrc)
    if (isrc or "").strip() and not code:
        raise ValueError("That is not an ISRC (like GBAYE9200070)")
    if not code and not (title and artist):
        raise ValueError("Give an ISRC, or both a title and an artist")

    jobs = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        if code:
            jobs["lrcmux"] = pool.submit(_from_lrcmux, code)
            jobs["liriqo"] = pool.submit(_from_liriqo, code)
        if title and artist:
            jobs["apple-music"] = pool.submit(_from_apple, title, artist)

    found, errors = [], []
    for source, job in jobs.items():
        try:
            found += [(source, parsed) for parsed in job.result() if parsed]
        except Exception as e:  # a public server failing must not sink the rest
            errors.append(f"{source}: {e}")
    if not found:
        if len(errors) == len(jobs):
            raise Unreachable("Open Lyrics servers failed: " + "; ".join(errors))
        raise NotFound("No synced lyrics found for this song")

    source, parsed = max(
        found, key=lambda f: (f[1]["timing"] == "word", len(f[1]["lines"])))
    result = {"source": source, "timing": parsed["timing"], "lrc": to_lrc(parsed)}
    if parsed["timing"] == "word":
        result["syncJson"] = to_sync_json(parsed)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Fetch synced lyrics from the Open Lyrics servers.")
    parser.add_argument("--title", default="")
    parser.add_argument("--artist", default="")
    parser.add_argument("--isrc", default="")
    parser.add_argument("--output", "-o", help="LRC file (default: stdout)")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        result = find_lyrics(args.title, args.artist, args.isrc)
    except (ValueError, NotFound, Unreachable) as e:
        sys.exit(str(e))
    print(f"Found {result['timing']}-timed lyrics on {result['source']}",
          file=sys.stderr)
    if not args.output:
        print(result["lrc"])
        return
    out = Path(args.output)
    out.write_text(result["lrc"] + "\n", encoding="utf-8")
    if "syncJson" in result:
        out.with_name(out.stem + "_sync.json").write_text(
            result["syncJson"], encoding="utf-8")


if __name__ == "__main__":
    main()
