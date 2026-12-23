"""Import synced lyrics from lrc.red.

lrc.red is a free, ISRC-addressed lyric catalogue.  Its TTML carries either
line-level or word-level timing, plus inline background-vocal spans.  This
module converts that TTML into the same LRC text and output_sync.json shape
used by the rest of the app.

The public API asks clients to identify themselves with a User-Agent that
includes a link and a contact address.  Set ``LRC_RED_CONTACT`` to add a
mailto contact; the repository link is always included.
"""

import itertools
import json
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from logger import log

BASE_URL = "https://lrc.red"
REPO_URL = "https://github.com/PixelAxolotl/lrc-sync"

_TTML_NS = "http://www.w3.org/ns/ttml"
_LRC_NS = "http://lrc.red/lyric-ttml-internal"
_TTM_NS = "http://www.w3.org/ns/ttml#metadata"

_ISRC_RE = re.compile(r"[A-Za-z]{2}[A-Za-z0-9]{3}\d{7}")
_URL_ISRC_RE = re.compile(r"/s/([^/?#]+)", re.IGNORECASE)


class LrcRedError(RuntimeError):
    """An lrc.red request failed with an HTTP status worth preserving."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def _user_agent() -> str:
    """Return the lrc.red User-Agent, adding a contact address when configured."""
    contact = (os.environ.get("LRC_RED_CONTACT") or "").strip()
    if contact.lower().startswith("mailto:"):
        contact = contact[7:].strip()
    suffix = f"; mailto:{contact}" if contact else ""
    return f"lrc-sync/1.0 (+{REPO_URL}{suffix})"


def extract_isrc(raw: str) -> str:
    """Return the uppercase ISRC from a raw ID or lrc.red track URL."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("Expected an ISRC or lrc.red track URL")

    if "://" in text or text.lower().startswith("lrc.red/"):
        match = _URL_ISRC_RE.search(text)
        if not match:
            raise ValueError("Expected an ISRC or lrc.red track URL")
        text = match.group(1)
        text = re.sub(r"\.(?:ttml|lrc|json|lyricsfile\.yaml)$", "", text, flags=re.IGNORECASE)

    normalized = re.sub(r"[\s-]+", "", text)
    if _ISRC_RE.fullmatch(normalized):
        return normalized.upper()
    raise ValueError("Expected an ISRC or lrc.red track URL")


def _parse_time(value, default: float = 0.0) -> float:
    """Parse a TTML time: seconds ("31.146") or clock ("1:00.862")."""
    if value is None:
        return default
    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        pass
    parts = text.split(":")
    try:
        total = float(parts[-1])
        multiplier = 60.0
        for part in reversed(parts[:-1]):
            total += float(part) * multiplier
            multiplier *= 60.0
        return total
    except ValueError:
        return default


def _node_text(node) -> str:
    """Reconstruct text in document order, including tails between spans."""
    parts = [node.text or ""]
    for child in node:
        parts.append(_node_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def _flatten_words(node, inherited_bg: bool = False) -> list[dict]:
    """Collect timed spans, descending into x-bg wrappers."""
    role = node.get(f"{{{_TTM_NS}}}role")
    is_bg = inherited_bg or role == "x-bg"
    words: list[dict] = []

    begin = node.get("begin")
    text = node.text or ""
    if begin is not None and text.strip():
        start = _parse_time(begin)
        words.append({
            "start": start,
            "end": _parse_time(node.get("end"), start),
            "text": text,
            "bg": is_bg,
        })

    for child in node:
        words.extend(_flatten_words(child, is_bg))
    return words


def parse_ttml(xml_text: str, sync_hint: str | None = None) -> dict:
    """Parse lrc.red TTML into ``{"timing": "line"|"word", "lines": [...]}``.

    Each line is ``{"start", "end", "text", "words"}`` where ``words`` is
    ``None`` for line-timed tracks or a list of
    ``{"start", "end", "text", "bg"}`` for word-timed ones.  Background
    vocals keep their document position and are marked ``bg`` so their
    overlapping timing can be capped before character timing is spread.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        raise ValueError(f"Invalid TTML: {e}")
    if not root.tag.endswith("tt"):
        raise ValueError("Invalid TTML: root element is not <tt>")

    timing = root.get(f"{{{_LRC_NS}}}timing") or sync_hint or "Line"
    word_timed = str(timing).strip().lower() == "word"

    lines = []
    for p in root.iter(f"{{{_TTML_NS}}}p"):
        start = _parse_time(p.get("begin"))
        end = _parse_time(p.get("end"), start)
        text = " ".join(_node_text(p).split())
        if not text:
            continue
        words = _flatten_words(p) if word_timed else None
        lines.append({"start": start, "end": end, "text": text, "words": words})

    return {"timing": "word" if word_timed else "line", "lines": lines}


def to_lrc(parsed: dict) -> str:
    """Render parsed lines as LRC text."""
    out = []
    for line in parsed["lines"]:
        cs = int(round(max(0.0, line["start"]) * 100))
        m, rem = divmod(cs, 6000)
        s = rem / 100.0
        out.append(f"[{m:02d}:{s:05.2f}]{line['text']}")
    return "\n".join(out)


def _word_windows(text: str, words: list[dict]) -> list[tuple[int, int, dict]]:
    """Locate each word span inside the reconstructed line text."""
    windows = []
    cursor = 0
    for word in words:
        body = " ".join((word.get("text") or "").split())
        if not body:
            continue
        idx = text.find(body, cursor)
        if idx < 0:
            continue
        windows.append((idx, idx + len(body), word))
        cursor = idx + len(body)
    return windows


def _fill_gaps(chars: list[float | None], line_start: float, line_end: float) -> None:
    """Interpolate separator/leading/trailing characters without a word time."""
    i = 0
    while i < len(chars):
        if chars[i] is not None:
            i += 1
            continue
        j = i
        while j < len(chars) and chars[j] is None:
            j += 1
        prev_value = chars[i - 1] if i > 0 else None
        prev = prev_value if prev_value is not None else line_start
        next_value = chars[j] if j < len(chars) else None
        nxt = next_value if next_value is not None else max(prev, line_end)
        if nxt < prev:
            nxt = prev
        count = j - i
        for k in range(count):
            chars[i + k] = prev + (nxt - prev) * (k + 1) / (count + 1)
        i = j


def to_sync_json(parsed: dict, noise: float = 0.02, seed=None) -> str:
    """Render word-timed lines as output_sync.json-compatible JSON.

    ``{"lines": [{"start", "end", "chars"}]}`` with one start time per
    character.  Word durations are spread across their non-space characters;
    gaps between spans are interpolated.  Background-vocal spans that overlap
    the next lead vocal are capped at that lead's start so the inline
    ``(Yes)`` text cannot push character timings past the lead word.
    """
    if parsed["timing"] != "word":
        raise ValueError("Character sync requires a word-timed track")

    rng = random.Random(seed)
    out_lines = []
    pos = 0
    for line in parsed["lines"]:
        text = line["text"]
        windows = _word_windows(text, line.get("words") or [])
        chars: list[float | None] = [None] * len(text)
        cursor = line["start"]

        for i, (start_idx, end_idx, word) in enumerate(windows):
            start = max(float(word["start"]), cursor)
            end = max(float(word["end"]), start)
            if word.get("bg"):
                next_lead = next(
                    (w["start"] for _, _, w in windows[i + 1:] if not w.get("bg")),
                    None,
                )
                if next_lead is not None and next_lead > start:
                    end = min(end, next_lead)
            end = max(end, start)

            body_text = " ".join((word.get("text") or "").split())
            body = [k for k, c in enumerate(body_text) if not c.isspace()]
            n = max(1, len(body))
            for k, offset in enumerate(body):
                t = start + (end - start) * (k / n)
                idx = start_idx + offset
                if idx < len(chars):
                    chars[idx] = t
            cursor = max(cursor, end)

        _fill_gaps(chars, line["start"], line["end"])
        filled = [c if c is not None else line["start"] for c in chars]
        if noise > 0:
            filled = [c + rng.uniform(-noise, noise) for c in filled]
        monotonic = list(itertools.accumulate(filled, max))
        out_lines.append({
            "start": pos,
            "end": pos + len(text) - 1,
            "chars": [round(c, 3) for c in monotonic],
        })
        pos += len(text)

    return json.dumps({"lines": out_lines})


def _retry_delay(header, attempt: int) -> float:
    try:
        return min(5.0, max(0.5, float(header)))
    except (TypeError, ValueError):
        return 0.5 * (2 ** (attempt - 1))


def _request(url: str, timeout: int = 30, accept: str = "application/json") -> bytes:
    """GET a URL with lrc.red's required User-Agent and polite retries."""
    attempts = 3
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": _user_agent(), "Accept": accept},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            try:
                detail = e.read().decode("utf-8", "replace").strip()
            except Exception:
                detail = ""
            if e.code in (429, 503) and attempt < attempts:
                delay = _retry_delay(e.headers.get("Retry-After"), attempt)
                log("WARN", f"lrc.red busy (HTTP {e.code}), retry {attempt}/{attempts}...")
                time.sleep(delay)
                continue
            if e.code == 404:
                raise LrcRedError("Track not found on lrc.red", 404)
            if e.code == 429:
                raise LrcRedError("lrc.red rate limit reached; try again shortly", 429)
            if e.code == 503:
                raise LrcRedError("lrc.red is temporarily unavailable; retry later", 502)
            message = f"lrc.red request failed: HTTP {e.code}"
            if detail:
                message += f" {detail[:200]}"
            raise LrcRedError(message, 502)
        except urllib.error.URLError as e:
            if attempt < attempts:
                time.sleep(0.5 * attempt)
                continue
            raise LrcRedError(f"lrc.red request failed: {e.reason}", 502)
        except Exception as e:
            raise LrcRedError(f"lrc.red request failed: {e}", 502)
    raise LrcRedError("lrc.red request failed", 502)


def _get_json(url: str, timeout: int = 30) -> dict:
    raw = _request(url, timeout=timeout, accept="application/json")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise LrcRedError(f"lrc.red returned invalid JSON: {e}", 502)
    if not isinstance(data, dict):
        raise LrcRedError("lrc.red returned an invalid response", 502)
    return data


def search_tracks(query: str, after: str | None = None, timeout: int = 30) -> dict:
    """Search lrc.red, returning ``{"hits": [...], "next": cursor}``."""
    params = {"q": query or ""}
    if after:
        params["after"] = after
    data = _get_json(f"{BASE_URL}/search.json?{urllib.parse.urlencode(params)}", timeout)
    if not isinstance(data.get("hits"), list):
        raise LrcRedError("lrc.red returned an invalid search response", 502)
    return {"hits": data["hits"], "next": data.get("next")}


def fetch_track(isrc: str, timeout: int = 30) -> dict:
    """Fetch a track's metadata from lrc.red by ISRC."""
    return _get_json(f"{BASE_URL}/s/{isrc}.json", timeout)


def fetch_ttml(isrc: str, timeout: int = 30) -> str:
    """Fetch a track's TTML document from lrc.red by ISRC."""
    raw = _request(f"{BASE_URL}/s/{isrc}.ttml", timeout=timeout, accept="application/xml,text/xml")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise LrcRedError(f"lrc.red returned invalid TTML: {e}", 502)
    if not text.strip():
        raise LrcRedError("lrc.red returned an empty TTML document", 502)
    return text
