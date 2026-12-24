"""
LRCLIB upload: publish synced lyrics to https://lrclib.net.

API: POST https://lrclib.net/api/publish (no auth required)
"""

import re
from typing import Optional

PUBLISH_URL = "https://lrclib.net/api/publish"
CHALLENGE_URL = "https://lrclib.net/api/request-challenge"
SEARCH_URL = "https://lrclib.net/api/search"
GET_URL = "https://lrclib.net/api/get"
# LRCLIB asks clients to name themselves and link to their project.
USER_AGENT = "lrc-sync/1.0 (https://github.com/PixelAxolotl/lrc-sync)"
# LRCLIB's lookup rejects a duration outside this range.
MIN_DURATION, MAX_DURATION = 1, 3600

_MAX_ATTEMPTS = 5
_BACKOFF_BASE = 1.0


def _urlopen_with_retries(req, timeout=30, action="request", attempts=_MAX_ATTEMPTS):
    """Open a URL, retrying transient network failures with exponential backoff."""
    import time
    import urllib.error
    import urllib.request

    last_err = None
    for attempt in range(attempts):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError:
            # HTTP error responses (4xx/5xx) are not transient connection issues
            raise
        except Exception as e:
            last_err = e
            if attempt < attempts - 1:
                time.sleep(_BACKOFF_BASE * (2 ** attempt))
    raise RuntimeError(
        f"LRCLIB {action} failed after {attempts} attempts: {last_err}"
    )


# [mm:ss], [mm:ss.x], [mm:ss.xx] or [mm:ss.xxx]; some files write [mm:ss:xx].
_TIME_TAG_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
# Per-word tags of "enhanced" LRC: <mm:ss.xx>
_WORD_TAG_RE = re.compile(r"<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>")
# Known ID tags only, so a section header like [Chorus: Anna] is kept.
_ID_TAG_RE = re.compile(
    r"^\s*\[(?:ar|ti|al|au|by|la|re|ve|lr|tool|offset|length|#)\s*:.*\]\s*$", re.I)


def _tag_seconds(match) -> float:
    fraction = match.group(3) or "0"
    return (int(match.group(1)) * 60 + int(match.group(2))
            + int(fraction) / 10 ** len(fraction))


def has_timestamps(lrc_text: str) -> bool:
    """True when the text holds at least one line timestamp."""
    return _TIME_TAG_RE.search(lrc_text) is not None


def strip_timestamps(lrc_text: str) -> str:
    """Remove time tags and ID tags ([ar:...]) to produce plain lyrics."""
    lines = []
    for line in lrc_text.splitlines():
        if _ID_TAG_RE.match(line):
            continue
        plain = _WORD_TAG_RE.sub("", _TIME_TAG_RE.sub("", line)).strip()
        if plain:
            lines.append(plain)
    return "\n".join(lines)


def strip_word_tags(lrc_text: str) -> str:
    """Remove per-word <mm:ss.xx> tags, which players would show as text."""
    lines = []
    for line in lrc_text.split("\n"):
        plain = _WORD_TAG_RE.sub("", line)
        if plain != line:
            line = re.sub(r" {2,}", " ", plain).rstrip()
        lines.append(line)
    return "\n".join(lines)


def is_synced(lrc_text: str) -> bool:
    """True when at least one line starts with a time tag."""
    return any(_TIME_TAG_RE.match(line.strip()) for line in lrc_text.splitlines())


def untimed_lines(lrc_text: str) -> list:
    """Numbers of the lyric lines without a time tag in otherwise synced text."""
    if not is_synced(lrc_text):
        return []
    return [i for i, line in enumerate(lrc_text.split("\n"), 1)
            if line.strip() and not _ID_TAG_RE.match(line)
            and not _TIME_TAG_RE.match(line.strip())]


class ExistingLyrics(Exception):
    """LRCLIB already shows other lyrics for this song; publishing replaces them."""

    def __init__(self, record: dict):
        self.record = record
        if record.get("hasWordSync"):
            kind = "word-synced lyrics"
        elif record.get("syncedLyrics"):
            kind = "synced lyrics"
        elif record.get("plainLyrics"):
            kind = "plain lyrics"
        else:
            kind = "an instrumental entry"
        super().__init__(
            f"LRCLIB already has {kind} for this song (id {record.get('id')})")


def _comparable(value) -> str:
    """Compare names roughly as LRCLIB does: case, accents, punctuation."""
    import unicodedata

    text = unicodedata.normalize("NFD", str(value or "").casefold())
    # Latin accents only: Japanese voicing marks must stay.
    text = re.sub(r"[\u0300-\u036f'\u2019]", "", text)
    text = unicodedata.normalize("NFC", text)
    spaced = re.sub(r"[`~!@#$%^&*()_|+\-=?;:\",.<>{}\[\]\\/]", " ", text)
    return " ".join(spaced.split()) or text.strip()


def find_existing(artist_name: str, track_name: str, duration: float,
                  album_name: str = "") -> Optional[dict]:
    """
    The record a publish would replace: same track, artist and album, with a
    duration within 2 seconds. Returns None when there is none.

    Uses search, because /api/get caches its answer for a day, so asking it
    first would hide the new record from the lookup after publishing. With an
    album, /api/get is asked too: search returns only 20 results.
    """
    def matches(record):
        return (
            all(_comparable(record.get(key)) == _comparable(value) for key, value in (
                ("trackName", track_name), ("artistName", artist_name),
                ("albumName", album_name)))
            and abs((record.get("duration") or 0) - round(duration)) <= 2)

    for record in search_records(artist_name, track_name, album_name):
        if matches(record):
            return record
    if album_name.strip():
        record = lookup_record(artist_name, track_name, duration, album_name)
        if record and matches(record):
            return record
    return None


def validate_lrc(lrc_text: str) -> dict:
    """Check each line's first time tag for duplicates and time-order."""
    duplicates, out_of_order = [], []
    prev, max_so_far = None, None
    for i, line in enumerate(lrc_text.split("\n"), 1):
        m = _TIME_TAG_RE.search(line)
        if not m:
            continue
        t = _tag_seconds(m)
        if prev is not None and t == prev:
            duplicates.append(i)
        elif max_so_far is not None and t < max_so_far:
            out_of_order.append(i)
        prev = t
        max_so_far = t if max_so_far is None else max(max_so_far, t)
    return {"duplicates": duplicates, "out_of_order": out_of_order}


def request_challenge() -> dict:
    """Request a proof-of-work challenge. Returns {"prefix": ..., "target": ...}."""
    import urllib.request
    import json

    req = urllib.request.Request(
        CHALLENGE_URL,
        data=b"{}",
        headers={
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    try:
        with _urlopen_with_retries(req, action="challenge request") as resp:
            return json.loads(resp.read().decode("utf-8"))
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"LRCLIB challenge request failed: {e}")


def solve_challenge(prefix: str, target_hex: str, progress_callback=None) -> str:
    """
    Solve the proof-of-work challenge: find a nonce (decimal string) such that
    SHA256(f"{prefix}{nonce}") <= target (compared as big integers).
    Returns the nonce.
    """
    import hashlib
    import time

    target = int(target_hex, 16)
    start = time.monotonic()
    nonce = 0
    while True:
        digest = hashlib.sha256(f"{prefix}{nonce}".encode("utf-8")).digest()
        if int.from_bytes(digest, "big") <= target:
            return str(nonce)
        nonce += 1
        if progress_callback and nonce % 50000 == 0:
            elapsed = time.monotonic() - start
            hps = nonce / elapsed if elapsed > 0 else 0
            try:
                progress_callback(nonce, hps)
            except TypeError:
                progress_callback(nonce)


def publish_lrc(
    track_name: str,
    artist_name: str,
    duration: float,
    lrc_text: str,
    album_name: Optional[str] = None,
    progress_callback=None,
    replace: bool = False,
) -> dict:
    """
    Publish lyrics to LRCLIB: synced when they carry timestamps, else plain.

    Args:
        track_name: Title of the track
        artist_name: Track's artist name
        duration: Track duration in seconds
        lrc_text: Synced LRC text, or plain lyrics
        album_name: Optional album name
        replace: Publish even if LRCLIB already has other lyrics for the song

    Returns:
        Response JSON from LRCLIB

    Raises:
        ValueError: If required fields are missing or the lyrics are half timed
        ExistingLyrics: If lyrics would be replaced and `replace` is False
        RuntimeError: If the publish request fails
    """
    import urllib.request
    import json

    if not track_name.strip():
        raise ValueError("Track name is required")
    if not artist_name.strip():
        raise ValueError("Artist name is required")
    if not MIN_DURATION <= duration <= MAX_DURATION:
        raise ValueError(
            f"Duration must be {MIN_DURATION} to {MAX_DURATION} seconds")
    if not lrc_text.strip():
        raise ValueError("LRC text is empty")

    lrc_text = strip_word_tags(lrc_text.lstrip("\ufeff"))
    untimed = untimed_lines(lrc_text)
    if untimed:
        shown = ", ".join(map(str, untimed[:5])) + (", ..." if len(untimed) > 5 else "")
        raise ValueError(
            f"Some lines have no timestamp (line {shown}). Time every line, "
            "or remove all timestamps to publish plain lyrics")
    plain_lyrics = strip_timestamps(lrc_text)
    if not plain_lyrics:
        # LRCLIB stores a track without any lyrics as instrumental.
        raise ValueError("The LRC has no lyric text")

    payload = {
        "trackName": track_name.strip(),
        "artistName": artist_name.strip(),
        "duration": duration,
        "plainLyrics": plain_lyrics,
        # Untimed text must not be stored as synced lyrics.
        "syncedLyrics": lrc_text if is_synced(lrc_text) else "",
    }
    # NOTE: albumName is required by the server despite docs marking it
    # optional — always include it (empty string when unknown).
    payload["albumName"] = album_name.strip() if album_name and album_name.strip() else ""

    if not replace:
        existing = find_existing(artist_name, track_name, duration,
                                 payload["albumName"])
        # Sending the same lyrics again replaces nothing.
        if existing and (
                (existing.get("syncedLyrics") or "").strip(),
                (existing.get("plainLyrics") or "").strip(),
        ) != (payload["syncedLyrics"].strip(), plain_lyrics):
            raise ExistingLyrics(existing)

    # LRCLIB requires a proof-of-work publish token (single use, 5-min expiry)
    challenge = request_challenge()
    nonce = solve_challenge(challenge["prefix"], challenge["target"],
                            progress_callback=progress_callback)
    token = f"{challenge['prefix']}:{nonce}"

    req = urllib.request.Request(
        PUBLISH_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            "X-Publish-Token": token,
        },
        method="POST",
    )

    try:
        # Sent once: the token is single use, so a resend after a lost reply
        # would report failure for an upload that went through.
        with _urlopen_with_retries(req, action="publish", attempts=1) as resp:
            body = resp.read().decode("utf-8").strip()
            if not body:
                # LRCLIB returns 2xx with an empty body on success, but that
                # only means accepted — verify the record is actually visible.
                try:
                    record = lookup_record(artist_name, track_name, duration)
                except RuntimeError:
                    record = None
                if record and record.get("id") is not None:
                    return {"status": "published", "id": record.get("id"), "code": resp.status}
                return {"status": "submitted", "id": None,
                        "reason": "not-yet-visible", "code": resp.status}
            return json.loads(body)
    except urllib.error.HTTPError as e:
        try:
            detail = e.read().decode("utf-8")
        except Exception:
            detail = ""
        raise RuntimeError(f"LRCLIB publish failed: HTTP {e.code} {detail}")
    except Exception as e:
        raise RuntimeError(
            f"No reply from LRCLIB ({e}). The upload may or may not have gone "
            "through, so search LRCLIB before trying again")


def search_records(artist_name: str, track_name: str, album_name: str = "") -> list:
    """
    Search LRCLIB for matching tracks. Returns the raw result list as-is.
    """
    import urllib.request
    import urllib.parse
    import json

    query = {
        "artist_name": artist_name.strip(),
        "track_name": track_name.strip(),
    }
    if album_name.strip():
        query["album_name"] = album_name.strip()
    params = urllib.parse.urlencode(query)
    req = urllib.request.Request(
        f"{SEARCH_URL}?{params}",
        headers={"User-Agent": USER_AGENT},
    )
    try:
        with _urlopen_with_retries(req, action="search") as resp:
            return json.loads(resp.read().decode("utf-8"))
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"LRCLIB search failed: {e}")


def lookup_record(artist_name: str, track_name: str, duration: float,
                  album_name: str = "") -> Optional[dict]:
    """
    Fetch a track's LRCLIB record (used to resolve the id after publishing).
    Returns the record dict, or None if not found.
    """
    import urllib.request
    import urllib.parse
    import json

    query = {
        "artist_name": artist_name.strip(),
        "track_name": track_name.strip(),
        "duration": duration,
    }
    if album_name.strip():
        query["album_name"] = album_name.strip()
    params = urllib.parse.urlencode(query)
    req = urllib.request.Request(
        f"{GET_URL}?{params}",
        headers={"User-Agent": USER_AGENT},
    )
    try:
        with _urlopen_with_retries(req, action="lookup") as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise RuntimeError(f"LRCLIB lookup failed: HTTP {e.code}")
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"LRCLIB lookup failed: {e}")


def get_by_id(record_id) -> Optional[dict]:
    """
    Fetch a track's LRCLIB record by id. Returns the record, or None if not found.
    """
    import urllib.request
    import urllib.parse
    import json

    urls = (
        f"{GET_URL}/{record_id}",
        f"{GET_URL}?{urllib.parse.urlencode({'id': record_id})}",
    )
    for url in urls:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with _urlopen_with_retries(req, action="lookup") as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                continue
            raise RuntimeError(f"LRCLIB lookup failed: HTTP {e.code}")
        except RuntimeError:
            raise
        except Exception as e:
            raise RuntimeError(f"LRCLIB lookup failed: {e}")
    return None
