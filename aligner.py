"""
Core alignment pipeline: audio + lyrics → synced LRC file.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter

os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"


def _protect_hf_token() -> None:
    """Stop huggingface_hub sending the user's token to a third-party mirror.

    huggingface_hub attaches HF_TOKEN (or the saved login) to every request,
    whatever HF_ENDPOINT points at. The models used here are all public, so a
    mirror never needs the token. Must run before huggingface_hub is imported.
    """
    from urllib.parse import urlsplit

    host = urlsplit(os.environ.get("HF_ENDPOINT", "")).hostname or ""
    if host != "huggingface.co" and not host.endswith(".huggingface.co"):
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"


_protect_hf_token()
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from logger import log


def _hidden_process_kwargs() -> dict:
    """Prevent console windows when GUI mode launches command-line tools."""
    if os.name != "nt":
        return {}
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return {
        "creationflags": subprocess.CREATE_NO_WINDOW,
        "startupinfo": startupinfo,
    }


@dataclass
class WordTimestamp:
    """A single word with its start and end time."""
    word: str
    start: float
    end: float
    confidence: Optional[float] = None


@dataclass
class LineTimestamp:
    """A lyric line with its start time."""
    line: str
    start: float


@dataclass
class AlignmentResult:
    """Result of the alignment pipeline."""
    lines: list[LineTimestamp] = field(default_factory=list)
    lrc_text: str = ""
    warnings: list[str] = field(default_factory=list)
    words: list[WordTimestamp] = field(default_factory=list)
    spans: list = field(default_factory=list)
    sync_text: str = ""
    detected_language: Optional[str] = None
    duration: Optional[float] = None
    # Per-stage wall-clock seconds, filled by align() / the backend.
    # e.g. {"convert": 1.3, "model_load": 6.1, "transcribe": 14.2, ...}
    timings: dict = field(default_factory=dict)


MODEL_SIZES = ("tiny", "base", "small", "medium", "large-v3", "large-v3-turbo",
               "tiny.en", "base.en", "small.en", "medium.en")
METHODS = ("stable-ts", "whisper")
SIMILARITY_MODES = ("bigram", "sets", "both")

# One alignment at a time: the loaded models are shared between jobs and
# stable-ts patches its model while it runs, so parallel use is not safe. Two
# at once would also be slower and need twice the memory on a CPU.
_ALIGN_LOCK = threading.Lock()

_BACKEND_REGISTRY = None


def _load_backend_registry():
    global _BACKEND_REGISTRY
    if _BACKEND_REGISTRY is not None:
        return _BACKEND_REGISTRY
    from backends import whisper_backend, stablets_backend
    _BACKEND_REGISTRY = {
        "whisper": whisper_backend.align_audio,
        "stable-ts": stablets_backend.align_audio,
    }
    return _BACKEND_REGISTRY


def _backend_registry():
    return _load_backend_registry()


def get_backend(method):
    reg = _backend_registry()
    key = (method or "stable-ts").strip().lower()
    if key not in reg:
        raise ValueError(
            f"Unknown alignment method '{method}'. "
            f"Available: {', '.join(sorted(reg))}"
        )
    return reg[key]


def wav_duration_seconds(wav_path: str) -> Optional[float]:
    """Read a WAV's duration from its header. Returns None if unreadable.

    Uses the stdlib wave module rather than ffprobe: the pipeline already
    converts to 16kHz mono WAV, so the header gives the exact length the LRC
    timestamps are measured against, with no extra process spawn.
    """
    import wave

    try:
        with wave.open(wav_path, "rb") as w:
            rate = w.getframerate()
            if rate <= 0:
                return None
            return w.getnframes() / float(rate)
    except (wave.Error, OSError, EOFError):
        return None


def convert_to_wav(audio_path: str, output_path: Optional[str] = None) -> str:
    """Convert any audio format to 16kHz mono WAV using ffmpeg."""
    from ffmpeg_setup import ensure_ffmpeg
    ffmpeg = ensure_ffmpeg()

    own_file = output_path is None
    if own_file:
        fd, output_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

    cmd = [
        ffmpeg, "-y", "-i", audio_path,
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        output_path
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        **_hidden_process_kwargs(),
    )
    if result.returncode != 0:
        if own_file:
            os.remove(output_path)
        raise RuntimeError(f"ffmpeg conversion failed: {result.stderr}")
    return output_path


def _dir_has_models(root: Path) -> bool:
    """True when an HF-cache root holds at least one real model snapshot."""
    for snap in root.glob("models--*/snapshots/*"):
        blob = snap / "model.bin"
        try:
            if blob.is_file() and blob.stat().st_size > 1_000_000:
                return True
        except OSError:
            continue
    return False


def _pick_models_dir() -> Path:
    """Where faster-whisper weights live.

    ``LRC_SYNC_MODELS_DIR`` wins. Otherwise prefer ``%LOCALAPPDATA%\\lrc-sync\\
    whisper_models`` (outside OneDrive/sync folders); fall back to a legacy
    in-repo ``whisper_models/`` that already holds downloaded models so
    existing installs do not re-download several GB.
    """
    override = os.environ.get("LRC_SYNC_MODELS_DIR")
    if override:
        return Path(override)
    local = (
        Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        / "lrc-sync" / "whisper_models"
    )
    legacy = Path(__file__).parent / "whisper_models"
    if local.exists() and _dir_has_models(local):
        return local
    if legacy.exists() and _dir_has_models(legacy):
        return legacy
    return local


_LOCAL_MODELS_DIR = _pick_models_dir()


# Approximate download sizes for progress reporting (MB). Values are the
# faster-whisper fp16 weights; the int8 conversion happens locally.
_MODEL_DOWNLOAD_MB = {
    "tiny": 75, "tiny.en": 75,
    "base": 145, "base.en": 145,
    "small": 484, "small.en": 484,
    "medium": 1530, "medium.en": 1530,
    "large-v3": 3090,
    "large-v3-turbo": 1620,
}

# English-only Whisper variants. Faster to load and slightly more accurate
# on English, but they cannot transcribe other languages — Whisper will
# output garbage/empty timestamps for e.g. Japanese. Callers should warn.
EN_ONLY_MODELS = frozenset({"tiny.en", "base.en", "small.en", "medium.en"})


def is_english_only_model(model_size: str) -> bool:
    """True if the model is an English-only (.en) Whisper variant."""
    return model_size in EN_ONLY_MODELS


def _model_source(model_size: str) -> str:
    """Prefer a local model folder, but only when it actually holds weights.

    A folder that exists without ``model.bin`` is a partial/interrupted
    download; returning it would shadow the real download and fail to load.
    In that case fall back to the model id so faster-whisper fetches it.
    """
    local = _LOCAL_MODELS_DIR / model_size
    if _has_weights(local):
        return str(local)
    return model_size


def _expected_cache_dir(model_size: str) -> Optional[str]:
    """Return the Hugging Face cache dir name for a model id, or None.

    e.g. ``large-v3`` -> ``models--Systran--faster-whisper-large-v3``.
    """
    try:
        from faster_whisper.utils import _MODELS
    except Exception:
        return None
    repo = _MODELS.get(model_size)
    if not repo:
        return None
    return "models--" + repo.replace("/", "--")

def detect_language_from_text(text: str) -> Optional[str]:
    """Fast Unicode-script heuristic. Returns a language code only when the
    script maps uniquely (e.g. kana ⇒ ja, hangul ⇒ ko, thai ⇒ th).
    Returns None for scripts shared by several languages (latin, cyrillic,
    hanzi-only, arabic, devanagari) so the caller can fall back to the
    tiny audio model."""
    has_kana = False
    has_hangul = False
    has_thai = False
    has_ar = False
    has_dev = False
    has_hanzi = False
    has_cyrillic = False
    has_latin = False

    for ch in text:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF:
            has_kana = True
        elif 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF:
            has_hangul = True
        elif 0x0E00 <= o <= 0x0E7F:
            has_thai = True
        elif 0x0600 <= o <= 0x06FF:
            has_ar = True
        elif 0x0900 <= o <= 0x097F:
            has_dev = True
        elif 0x4E00 <= o <= 0x9FFF:
            has_hanzi = True
        elif 0x0400 <= o <= 0x04FF:
            has_cyrillic = True
        elif ch.isascii() and ch.isalpha():
            has_latin = True

    # Unique scripts first
    if has_kana:
        return "ja"
    if has_hangul:
        return "ko"
    if has_thai:
        return "th"
    # Shared scripts: ambiguous, defer to the audio model
    return None


_MODEL_CACHE: dict = {}  # model name -> WhisperModel (reloading costs seconds/GB)
_MODEL_CACHE_SIZE = 2  # the working model plus "tiny" for language detection


def download_model(name: str, method: str = "stable-ts") -> None:
    """Fetch a model's files for one alignment method, without keeping it loaded."""
    get_backend(method)  # both methods share the same faster-whisper files
    if not _already_downloaded(name):
        from faster_whisper import download_model as fetch
        fetch(name, cache_dir=str(_LOCAL_MODELS_DIR))


def default_cpu_threads() -> int:
    """Threads for CTranslate2 (faster-whisper).

    CTranslate2's built-in default is 4, which leaves most of a modern laptop
    idle and makes the first ``medium`` load re-serialise the int8 weights for
    minutes. Use one thread per physical core: half the logical count on SMT
    CPUs, clamped to [4, 16]. Override with ``LRC_SYNC_CPU_THREADS``.
    """
    override = os.environ.get("LRC_SYNC_CPU_THREADS")
    if override:
        try:
            return max(1, int(override))
        except ValueError:
            pass
    logical = os.cpu_count() or 4
    return max(1, min(16, max(4, logical // 2)))


def _has_weights(directory: Path) -> bool:
    """True when a model directory holds real ``model.bin`` weights.

    A folder that exists without weights is a partial/interrupted download; a
    0-byte or tiny placeholder must not count as downloaded.
    """
    blob = directory / "model.bin"
    try:
        return blob.is_file() and blob.stat().st_size > 1_000_000
    except OSError:
        return False


def _hf_snapshot_dir(name: str) -> Optional[Path]:
    """The HF-cache snapshot holding this model's weights, if present."""
    expected = _expected_cache_dir(name)
    if not expected:
        return None
    snapshots = _LOCAL_MODELS_DIR / expected / "snapshots"
    if not snapshots.is_dir():
        return None
    for snap in snapshots.iterdir():
        if _has_weights(snap):
            return snap
    return None


def _size_mb(folders: list[Path]) -> float:
    """Size of the files in these folders, counting each real file once.

    The Hugging Face cache reaches one file through several symlinks.
    """
    sizes = {}
    for folder in folders:
        for f in folder.rglob("*"):
            try:
                if f.is_file():
                    sizes[os.path.realpath(f)] = f.stat().st_size
            except OSError:  # finished downloads are renamed while we look
                continue
    return sum(sizes.values()) / 1e6


def _watch_download(name: str, progress_callback=None):
    """Report download growth/percentage in the background.

    Returns a threading.Event; call ``set()`` when the load finishes. The
    percentage uses the known weight size per model, so the UI gets a real
    progress bar instead of a static "downloading" message.
    """
    stop = threading.Event()
    if progress_callback is None:
        return stop

    expected_mb = _MODEL_DOWNLOAD_MB.get(name) or 0
    watch = [_LOCAL_MODELS_DIR / name]
    cache_dir = _expected_cache_dir(name)
    if cache_dir:
        watch.append(_LOCAL_MODELS_DIR / cache_dir)
    prev_mb = -1.0

    def _report_size():
        nonlocal prev_mb
        while not stop.wait(2.0):
            try:
                mb = _size_mb(watch)
                if mb > prev_mb + 0.5:  # only report when it actually grows
                    pct = 0
                    if expected_mb:
                        pct = max(0, min(99, int(mb / expected_mb * 100)))
                    log("INFO", f"downloaded {mb:.1f} MB of '{name}' "
                                f"({pct}% of ~{expected_mb or '?'} MB)...")
                    progress_callback(
                        "downloading", pct,
                        f"Downloading '{name}'… {mb:.0f} MB"
                        + (f" ({pct}%)" if expected_mb else ""),
                    )
                    prev_mb = mb
            except Exception:
                pass

    threading.Thread(target=_report_size, daemon=True).start()
    return stop


def _load_whisper_model(name: str, progress_callback=None):
    """Load a faster-whisper model; fall back to ModelScope if HF fails.

    Results are memoized per process: loading re-reads the full weight set
    from disk, which dominates runtime when sweeping several configurations
    over the same track.
    """
    cached = _MODEL_CACHE.get(name)
    if cached is not None:
        log("INFO", f"Reusing loaded faster-whisper model '{name}'.")
        return cached

    from faster_whisper import WhisperModel
    common = dict(device="cpu", compute_type="int8",
                  cpu_threads=default_cpu_threads(),
                  download_root=str(_LOCAL_MODELS_DIR))
    log("INFO", f"Loading faster-whisper model '{name}' (CPU/int8)...")
    download_needed = not Path(_model_source(name)).exists() and not _already_downloaded(name)
    stop = None
    if download_needed:
        stop = _watch_download(name, progress_callback)
        if progress_callback:
            progress_callback("downloading", 0, f"Downloading '{name}' from Hugging Face...")
        log("INFO", f"Model '{name}' not found locally — downloading from Hugging Face...")

    try:
        model = WhisperModel(_model_source(name), **common)
        log("INFO", f"Model '{name}' ready.")
        while len(_MODEL_CACHE) >= _MODEL_CACHE_SIZE:
            _MODEL_CACHE.pop(next((n for n in _MODEL_CACHE if n != "tiny"),
                                  next(iter(_MODEL_CACHE))))
        _MODEL_CACHE[name] = model
        return model
    except Exception as e:
        log("ERROR", f"HF download/load failed for '{name}' ({e}).")
    finally:
        if stop is not None:
            stop.set()
    raise RuntimeError(
        f"Could not load faster-whisper model '{name}'. Check your internet "
        f"connection, or put the model in {_LOCAL_MODELS_DIR}. If Hugging Face "
        "asks for a login, set the HF_TOKEN environment variable.")


def _already_downloaded(name: str) -> bool:
    """True only when this model's weights are actually on disk.

    Checks ``model.bin`` size instead of folder existence: an interrupted
    download leaves an empty model directory, and treating that as complete
    makes every later run fail to load instead of resuming the download.
    Substring matching is deliberately avoided, since e.g. the large-v3-turbo
    cache would otherwise satisfy a request for large-v3.
    """
    try:
        if not _LOCAL_MODELS_DIR.exists():
            _LOCAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
            return False
        if _has_weights(_LOCAL_MODELS_DIR / name):
            return True
        return _hf_snapshot_dir(name) is not None
    except Exception:
        return False


def _load_wav_mono16k(wav_path: str) -> Optional["np.ndarray"]:
    """Load a 16kHz mono 16-bit WAV into the float32 array faster-whisper wants.

    faster-whisper decodes a path with ``faster_whisper.audio.decode_audio``,
    which calls ``av.open(..., metadata_errors="ignore")``. Newer PyAV dropped
    that keyword (verified on av 19.0.1), so passing a path crashes — and
    requirements.txt's old ``av==14.2.0`` pin has no wheel for Python 3.14,
    so it cannot be installed there anyway.

    We do not need PyAV: ``convert_to_wav`` already wrote this file as exactly
    what ``decode_audio`` would produce (16kHz, mono, s16le), so read it with
    the stdlib and hand Whisper the array. ``transcribe()`` and
    ``detect_language()`` skip their decoder entirely when given an ndarray.

    Returns None when the file is missing, unreadable, or not in that exact
    format, so callers fall back to letting faster-whisper decode it.
    """
    import wave

    import numpy as np

    try:
        with wave.open(wav_path, "rb") as w:
            if (w.getnchannels() != 1 or w.getsampwidth() != 2
                    or w.getframerate() != 16000):
                return None
            raw = w.readframes(w.getnframes())
    except (wave.Error, OSError, EOFError):
        return None
    if not raw:
        return None
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def _whisper_audio_input(wav_path: str):
    """The audio to hand faster-whisper: our array when we can build it,
    otherwise the path so faster-whisper decodes it itself."""
    audio = _load_wav_mono16k(wav_path)
    return wav_path if audio is None else audio


def detect_language_tiny(wav_path: str) -> tuple[str, float]:
    """Detect audio language with a tiny CPU model (fast), for auto mode."""
    model = _load_whisper_model("tiny")
    audio = _whisper_audio_input(wav_path)
    language, probability, _ = model.detect_language(audio)
    return language, probability


def _extract_vocals(wav_path: str, out_dir: str, cache_path: str) -> str:
    """Separate vocals from the mix with Demucs; returns a 16kHz mono WAV.

    Demucs writes below out_dir, which the caller deletes. The result is kept
    at cache_path and reused when the same song is run again.
    """
    if Path(cache_path).exists():
        return cache_path
    try:
        import demucs  # type: ignore  # noqa: F401
    except ImportError:
        raise RuntimeError(
            "Vocal separation requires demucs (pip install demucs). "
            "Install it or disable separate_vocals."
        )
    cmd = [
        sys.executable, "-m", "demucs.separate",
        "--two-stems", "vocals",
        "-o", out_dir, wav_path,
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        **_hidden_process_kwargs(),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"demucs failed: {proc.stderr[-500:]}")
    matches = list(Path(out_dir).rglob("vocals.wav"))
    if not matches:
        raise RuntimeError("demucs produced no vocals.wav output")
    # Demucs writes 44.1kHz stereo, which _load_wav_mono16k cannot take. Move
    # the result into place whole, so an interrupted run is never reused.
    vocals = convert_to_wav(str(matches[0]), str(Path(out_dir) / "vocals_16k.wav"))
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    partial = f"{cache_path}.part"
    shutil.copyfile(vocals, partial)
    os.replace(partial, cache_path)
    return cache_path


def _build_initial_prompt(lyrics_text: str, max_chars: int = 200) -> Optional[str]:
    """Lyrics as a Whisper decoder prompt: biases toward the song's vocabulary."""
    text = " ".join(l.strip() for l in lyrics_text.splitlines() if l.strip())
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return None
    return text[:max_chars]


def _is_looped_segment(text_words: list[str]) -> bool:
    """Detect within-segment repetition loops (e.g. 歌詞・歌詞・歌詞…).

    Legit choruses repeat short phrases, so only flag segments with at
    least 6 words where uniqueness collapses or one token dominates.
    """
    toks = [_normalize(w) for w in text_words]
    toks = [t for t in toks if t]
    if len(toks) < 6:
        return False
    if len(set(toks)) / len(toks) < 0.3:
        return True
    top = Counter(toks).most_common(1)[0][1]
    return top / len(toks) >= 0.6


def transcribe_with_whisper(
    wav_path: str,
    model_size: str = "small",
    language: Optional[str] = None,
    progress_callback=None,
    temperature: float = 0.0,
    beam_size: int = 8,
    best_of: int = 5,
    initial_prompt: Optional[str] = None,
    fallback_temperatures: tuple = (0.2, 0.4),
    drop_looped: bool = True,
    timings: Optional[dict] = None,
) -> tuple:
    """Run faster-whisper with word-level timestamps.

    Returns (words, skipped_looped_segments).

    drop_looped: discard segments that look like repetition hallucinations.
        Off by default being risky: fast rap sections and legitimate repeated
        choruses can trip the detector, and a discarded segment removes the
        words for every lyric line it covered, which no amount of matching can
        recover. Set False to keep everything.
    """

    if progress_callback:
        progress_callback("loading_model", 0, "Loading Whisper model (downloads on first run)...")

    _t = time.perf_counter()
    model = _load_whisper_model(model_size, progress_callback=progress_callback)
    if timings is not None:
        timings["model_load"] = round(time.perf_counter() - _t, 3)

    if progress_callback:
        progress_callback("transcribing", 0, "Transcribing...")

    # Temperature fallback: when the first temperature decodes a segment
    # with a high compression ratio (repetition loop), low logprob, or high
    # no-speech probability, faster-whisper retries it at the next
    # temperature instead of keeping the hallucination. A single float
    # disables this, so always pass a tuple starting at the requested temp.
    if isinstance(temperature, (list, tuple)):
        temperature_param = tuple(temperature)
    elif fallback_temperatures:
        temperature_param = (temperature,) + tuple(fallback_temperatures)
    else:
        temperature_param = temperature

    _t = time.perf_counter()
    segments, info = model.transcribe(
        _whisper_audio_input(wav_path),
        word_timestamps=True,
        language=language,
        temperature=temperature_param,
        beam_size=beam_size,
        best_of=best_of,
        initial_prompt=initial_prompt,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
        # NOTE: vad_filter must stay OFF for sung music. Silero VAD
        # classifies sung vocals over instruments as non-speech and
        # discards ~90% of the song (verified: 14 words with VAD vs
        # 236 words without, on the same track).
        vad_filter=False,
        # NOTE: condition_on_previous_text MUST stay OFF for sung music.
        # With it on, Whisper feeds its own output back as context; a single
        # hallucination (e.g. a "作詞・作曲・歌詞" credits block) then loops for
        # the entire track. Verified on Hanataba (milet): medium + beam5
        # produced 1359 words that were 0% unique and contained none of the
        # real lyrics, versus 247 words with the real lyrics once disabled.
        condition_on_previous_text=False,
    )

    words: list[WordTimestamp] = []
    skipped_looped = 0
    total_duration = info.duration if hasattr(info, 'duration') else 0

    for segment in segments:
        seg_words = [w.word.strip() for w in (segment.words or [])]
        if drop_looped and seg_words and _is_looped_segment(seg_words):
            skipped_looped += 1
            continue
        if segment.words:
            for w in segment.words:
                words.append(WordTimestamp(
                    word=w.word.strip(),
                    start=w.start,
                    end=w.end,
                    confidence=getattr(w, "probability", None),
                ))
        if progress_callback and total_duration > 0:
            pct = min(100, int((segment.end / total_duration) * 100))
            progress_callback("transcribing", pct, f"Transcribing... {pct}%")

    if timings is not None:
        timings["transcribe"] = round(time.perf_counter() - _t, 3)

    if progress_callback:
        progress_callback("transcribing", 100, "Transcription complete")

    return words, skipped_looped


def _normalize(text: str) -> str:
    """Normalize text for fuzzy matching: NFKC-fold, lowercase, strip punctuation.

    NFKC matters for CJK: lyric sources (LRCLIB, uta-net, ...) are full of
    full-width kana, full-width latin and ideographic spaces, while Whisper
    transcribes the half-width forms. Without folding, visually identical
    characters never compare equal and similarity is depressed across the board.
    """
    import unicodedata
    folded = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"[^\w\s]", "", folded.lower()).strip()


def _contains_cjk(text: str) -> bool:
    """Check if text contains CJK characters (Chinese, Japanese, Korean)."""
    for ch in text:
        o = ord(ch)
        if (0x3040 <= o <= 0x30FF or  # hiragana + katakana
                0x31F0 <= o <= 0x31FF or  # katakana phonetic extensions
                0x3400 <= o <= 0x4DBF or  # CJK extension A
                0x4E00 <= o <= 0x9FFF or  # CJK unified ideographs
                0xAC00 <= o <= 0xD7AF):  # hangul syllables
            return True
    return False


def match_lyrics_to_words(
    lyrics: list[str],
    words: list[WordTimestamp],
    return_spans: bool = False,
    accept_threshold: float = 0.4,
    similarity_mode: str = "bigram",
    conf_floor: float = 0.15,
    est_cjk_divisor: int = 2,
    window_pad: int = 12,
    interpolate_fallback: bool = True,
    fallback_gap: float = 1.0,
    anchor_shift: float = 0.0,
):
    """
    Fuzzy-match lyric lines against Whisper word timestamps.
    Returns line-level timestamps and any warnings. With return_spans=True,
    also returns a per-line span (start_idx, end_idx) into `words` or None.

    The whole song is matched at once: of all ways to place the lines in
    order, the one with the best total score wins. Placing them one by one
    let a single wrong match (a later line that resembles a misheard opening)
    take away the words of every line before it.

    Defaults are the tuned values. They were selected on a 15-track ja/en
    tuning batch (73.1% of lines within 1s) and scored 64.9% on a held-out
    15-track ja/en comparison batch against LRCLIB. The earlier Japanese-only
    19-track corpus scored 82.7% with the previous defaults. Pass
    similarity_mode="sets" plus interpolate_fallback=False to restore the
    previous matcher behaviour.

    similarity_mode
        "sets"  legacy bag-of-characters / bag-of-words overlap. Order
                insensitive, so common kana (と/い/て/は) make short lines
                match almost any window.
        "bigram" (default) character-bigram F1. Still segmentation-agnostic
                (works however Whisper chunked the words) but order sensitive
                and far more discriminative on CJK.
        "both"  max of the two.
    interpolate_fallback
        Place unmatched lines by linear interpolation between their nearest
        matched neighbours instead of "previous line + 1s". The legacy step
        makes consecutive misses ramp 1s apart, which is arbitrary; monotonic
        song order is a far better prior.
    """
    warnings: list[str] = []
    result: list[LineTimestamp] = []
    spans: list = []

    # Normalize whisper words; drop near-zero confidence words entirely
    norm_words = [(w, _normalize(w.word)) for w in words]
    norm_words = [
        (w, nw) for w, nw in norm_words
        if nw and (w.confidence is None or w.confidence >= conf_floor)
    ]

    # Lines that normalize to nothing - a bare "♪", or pure punctuation - keep
    # an entry, or every later line would shift relative to its source.
    kept = [line.strip() for line in lyrics if line.strip()]
    picks = _match_in_order(kept, norm_words, similarity_mode, accept_threshold,
                            est_cjk_divisor, window_pad, anchor_shift)

    if interpolate_fallback:
        _interpolate_gaps(picks, kept, fallback_gap)

    # Materialise, enforcing monotonicity even after interpolation.
    prev_start = None
    for text, pick in zip(kept, picks):
        if pick is None:
            start = (prev_start + fallback_gap) if prev_start is not None else 0.0
            span = None
        else:
            start = pick["start"]
            span = pick["span"]
            if prev_start is not None and start < prev_start:
                start = prev_start
        result.append(LineTimestamp(line=text, start=max(0.0, start)))
        spans.append(span)
        prev_start = result[-1].start

    guessed = [n for n, s in enumerate(spans, 1) if s is None]
    if guessed:
        shown = ", ".join(map(str, guessed[:20])) + (", ..." if len(guessed) > 20 else "")
        warnings.append(
            f"{len(guessed)} of {len(result)} lines were not found in the "
            f"transcription, so their times are estimates: line {shown}")
        if len(guessed) / len(result) > 0.25:
            warnings.append("That is more than a quarter of the lyrics. "
                            "Check the language and model settings.")
    if return_spans:
        return result, warnings, spans
    return result, warnings


def _estimate_words(norm_line: str, est_cjk_divisor: int) -> int:
    """How many transcribed words a line spans. CJK has no spaces to count."""
    if _contains_cjk(norm_line):
        return max(2, len(norm_line.replace(" ", "")) // est_cjk_divisor)
    return len(norm_line.split())


class _WordBigrams:
    """Reuse each word's pairs, including the pair across a word boundary."""

    def __init__(self, words):
        self.words = [word.replace(" ", "") for word in words]
        self.ids = {}
        # Bound the size of dense masks for unusually long, diverse transcripts.
        self.dense = sum(map(len, self.words)) <= 16384
        self.count = int.bit_count if self.dense else len
        self.first = []
        self.extend = []
        previous = ""
        for word in self.words:
            pairs = _char_ngrams(word) if len(word) > 1 else set()
            self.first.append(self.encode(pairs))
            if previous:
                pairs.add(previous[-1] + word[0])
            self.extend.append(self.encode(pairs))
            previous = word

    def encode(self, pairs):
        if not self.dense:
            return frozenset(pairs)
        mask = 0
        for pair in pairs:
            mask |= 1 << self.ids.setdefault(pair, len(self.ids))
        return mask

    def intersection_mask(self, pairs):
        if not self.dense:
            return pairs
        return sum(1 << self.ids[pair] for pair in pairs if pair in self.ids)


def _line_candidates(norm_line: str, words: list[str], est_words: int,
                     window_pad: int, mode: str, accept_threshold: float,
                     index=None) -> list:
    """Best acceptable window per start word: [(start, end, score), ...]."""
    out = []
    if mode == "bigram":
        index = index or _WordBigrams(words)
        line_grams = _char_ngrams(norm_line)
        target = index.intersection_mask(line_grams)
        size = len(line_grams)
        count = index.count
        extend = index.extend
    for i in range(len(words)):
        best_score, best_j = 0.0, None
        for j in range(i, min(i + est_words + window_pad, len(words))):
            if mode == "bigram":
                if j == i:
                    grams = index.first[i]
                    if not grams:
                        if index.words[i] in line_grams:
                            best_score, best_j = 1.0, i
                            break
                        continue
                else:
                    grams |= extend[j]
                inter = count(target & grams)
                if not inter:
                    continue
                score = 2.0 * inter / (size + count(grams))
            else:
                score = _similarity(norm_line, " ".join(words[i:j + 1]), mode=mode)
            if score > best_score:
                best_score, best_j = score, j
                if score == 1.0:
                    break
        if best_j is not None and best_score > accept_threshold:
            out.append((i, best_j, best_score))
    return out


def _match_in_order(kept: list[str], norm_words: list, mode: str,
                    accept_threshold: float, est_cjk_divisor: int,
                    window_pad: int, anchor_shift: float = 0.0) -> list:
    """Place the lines in order so that their total score is the highest.

    Returns {"start", "span"} per line, or None for a line without a match.
    """
    words = [nw for _, nw in norm_words]
    index = _WordBigrams(words) if mode == "bigram" else None
    size = len(words) + 1
    seen: dict = {}  # repeated lines score the same everywhere
    total = [0.0] * size  # best score of the lines so far, using words[:p]
    prev = [None] * size  # the previous line's match behind each total
    choice = []
    for line in kept:
        norm = _normalize(line)
        if norm not in seen:
            seen[norm] = _line_candidates(
                norm, words, _estimate_words(norm, est_cjk_divisor),
                window_pad, mode, accept_threshold, index) if norm else []
        new, chosen = list(total), [None] * size
        for i, j, score in seen[norm]:
            # Whisper sometimes writes the end of one line and the start of the
            # next as one word, so a line may share its first word with the
            # end of the line before it.
            used = i
            last = prev[i + 1]
            if j > i and last is not None and last[0] < i == last[1]:
                used = i + 1
            # Scored above the threshold, so several barely acceptable
            # matches cannot outweigh one clear match.
            value = total[used] + score - accept_threshold
            if value > new[j + 1]:
                new[j + 1], chosen[j + 1] = value, (i, j, used)
        for p in range(1, size):  # on a tie, the earlier place wins
            if new[p - 1] >= new[p]:
                new[p], chosen[p] = new[p - 1], chosen[p - 1]
        choice.append(chosen)
        total, prev = new, chosen

    picks: list = [None] * len(kept)
    p = size - 1
    for k in range(len(kept) - 1, -1, -1):
        hit = choice[k][p]
        if hit is not None:
            i, j, p = hit
            picks[k] = {"start": norm_words[i][0].start + anchor_shift, "span": (i, j)}
    return picks


def _interpolate_gaps(picks: list, kept: list[str], fallback_gap: float) -> None:
    """Fill unmatched lines by linear interpolation between matched neighbours."""
    n = len(picks)
    matched_idx = [i for i, p in enumerate(picks) if p is not None]
    if not matched_idx:
        return
    # Typical line spacing, used when a run touches the start/end of the song.
    gaps = [
        picks[b]["start"] - picks[a]["start"]
        for a, b in zip(matched_idx, matched_idx[1:])
        if b - a > 0 and picks[b]["start"] > picks[a]["start"]
    ]
    typical = sorted(gaps)[len(gaps) // 2] if gaps else fallback_gap

    # Guesses always stay between the matched lines around them: pushing one
    # past the next match would drag that correct line along with it.
    for a, b in zip([None] + matched_idx, matched_idx + [None]):
        first = 0 if a is None else a + 1
        last = n if b is None else b
        count = last - first
        if a is None:
            step = min(typical, picks[b]["start"] / count) if count else 0.0
        elif b is None:
            step = typical
        else:
            step = (picks[b]["start"] - picks[a]["start"]) / (count + 1)
        for i in range(first, last):
            t = (picks[b]["start"] - step * (last - i) if a is None
                 else picks[a]["start"] + step * (i - a))
            picks[i] = {"start": max(0.0, t), "span": None}


def _char_ngrams(text: str, n: int = 2) -> set:
    """Character n-grams with spaces removed (CJK has no word delimiters)."""
    s = text.replace(" ", "")
    if not s:
        return set()
    if len(s) < n:
        return {s}
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def _bigram_f1(a: str, b: str) -> float:
    """Order-sensitive character-bigram F1 score in [0, 1].

    Segmentation-agnostic (a line split into different words by Whisper still
    yields the same bigrams) yet still requires the characters to appear in the
    right order, unlike the legacy set-overlap score.
    """
    ga, gb = _char_ngrams(a), _char_ngrams(b)
    inter = len(ga & gb)
    if not inter:
        return 0.0
    precision = inter / len(gb)
    recall = inter / len(ga)
    return 2.0 * precision * recall / (precision + recall)


def _similarity(a: str, b: str, mode: str = "sets") -> float:
    """Overlap similarity, falling back to character-level for CJK text.

    mode="sets"   legacy behaviour (bag of chars / bag of words)
    mode="bigram" character-bigram F1
    mode="both"   best of the two
    """
    if mode == "bigram":
        return _bigram_f1(a, b)

    if _contains_cjk(a) or _contains_cjk(b):
        a_chars = set(a.replace(" ", ""))
        b_chars = set(b.replace(" ", ""))
        if not a_chars or not b_chars:
            legacy = 0.0
        else:
            overlap = a_chars & b_chars
            legacy = len(overlap) / max(len(a_chars), len(b_chars))
    else:
        a_words = set(a.split())
        b_words = set(b.split())
        if not a_words or not b_words:
            legacy = 0.0
        else:
            overlap = a_words & b_words
            legacy = len(overlap) / max(len(a_words), len(b_words))

    if mode == "both":
        return max(legacy, _bigram_f1(a, b))
    return legacy


def words_to_json(words: list[WordTimestamp], offset: float = 0.0) -> str:
    """Serialize word timestamps as JSON: {"words": [{word, start, end}]}."""
    import json

    return json.dumps({"words": [
        {
            "word": w.word,
            "start": round(max(0.0, w.start + offset), 3),
            "end": round(max(0.0, w.end + offset), 3),
            **({"confidence": round(w.confidence, 3)} if w.confidence is not None else {}),
        }
        for w in words
    ]})


def _norm_words_for_spans(words: list[WordTimestamp]) -> list[WordTimestamp]:
    return [
        w for w in words
        if _normalize(w.word) and (w.confidence is None or w.confidence >= 0.15)
    ]


def sync_json(
    lines: list[LineTimestamp],
    lyric_lines: list[str],
    spans: list,
    words: list[WordTimestamp],
) -> str:
    """Per-character sync JSON: {"lines": [{"start", "end", "chars": [...]}]}.

    start/end are inclusive char indices of the line within the lyrics with
    newlines removed; chars holds one start time per character.
    """
    import json

    norm_words = _norm_words_for_spans(words)

    out_lines = []
    pos = 0
    for idx, line in enumerate(lyric_lines):
        text = line.strip()
        lt = lines[idx] if idx < len(lines) else LineTimestamp(line=text, start=0.0)

        span = spans[idx] if idx < len(spans) else None
        span_words = norm_words[span[0]:span[1] + 1] if span is not None else []

        char_times = _char_times_for_line(text, lt.start, span_words,
                                          _next_start(lines, idx))
        out_lines.append({
            "start": pos,
            "end": pos + len(text) - 1,
            "chars": char_times,
        })
        pos += len(text)

    return json.dumps({"lines": out_lines})


def _next_start(lines: list[LineTimestamp], idx: int) -> Optional[float]:
    if idx + 1 < len(lines):
        return lines[idx + 1].start
    return None


def _char_times_for_line(
    text: str,
    line_start: float,
    span_words: list[WordTimestamp],
    next_start: Optional[float],
) -> list[float]:
    """One timestamp per character, interpolated across the matched words."""
    chars = list(text)
    if not chars:
        return []

    if not span_words:
        end = next_start if next_start is not None and next_start > line_start else line_start + 2.0
        n = len(chars)
        return [round(line_start + (end - line_start) * (i / n), 3) for i in range(n)]

    counts = [max(1, len(_normalize(w.word))) for w in span_words]
    total = sum(counts)
    body = [c for c in chars if not c.isspace()]
    assigned = []
    start_at = 0
    for wi, cnt in enumerate(counts):
        take = round(len(body) * cnt / total)
        if wi == len(counts) - 1:
            take = len(body) - start_at
        assigned.append(body[start_at:start_at + take])
        start_at += take
    times = []
    for wrepo, w in zip(assigned, span_words):
        n = max(1, len(wrepo))
        for k in range(len(wrepo)):
            t = w.start + (w.end - w.start) * (k / n)
            times.append(round(t, 3))
    out = []
    ti = 0
    for c in chars:
        if c.isspace():
            out.append(out[-1] if out else round(line_start, 3))
        else:
            out.append(times[ti] if ti < len(times) else round(times[-1], 3))
            ti += 1
    return out


def _strictly_increasing(lines: list[LineTimestamp]) -> list[LineTimestamp]:
    """Move lines that would share a printed timestamp 0.01s apart.

    A negative offset clamps several lines to 0, and LRCLIB uploads are
    refused when two lines have the same time.
    """
    out: list[LineTimestamp] = []
    prev = -1
    for lt in lines:
        cs = int(round(lt.start * 100))
        out.append(lt if cs > prev else LineTimestamp(line=lt.line, start=(prev + 1) / 100))
        prev = max(cs, prev + 1)
    return out


def _refine_lines(result, wav_path, lyrics_lines, line_timestamps, words, spans,
                  language, model_size, method, progress_callback,
                  decode_options, match_options):
    """Accurate mode: move each line to the middle of three start times.

    Returns the new lines, and the words shifted along with their line so the
    character sync still starts where the line does. If the extra timings
    cannot be made, the originals come back with a warning.
    """
    import accurate

    missing = accurate.missing_packages("".join(lyrics_lines), language)
    if missing:
        result.warnings.append(
            f"Accurate mode skipped. Install: pip install {' '.join(missing)}")
        return line_timestamps, words
    second = accurate.second_model(model_size)
    if method == "stable-ts":
        from backends import stablets_backend
        stablets_backend.keep_together(model_size, second)
    try:
        mms = accurate.mms_line_starts(
            wav_path, [lt.line for lt in line_timestamps], language, progress_callback)
        other_words = get_backend(method)(
            wav_path, lyrics_lines, language, second,
            progress_callback=progress_callback, warnings=[], **decode_options)
        other = (_lines_from_aligned_words(lyrics_lines, other_words)
                 or match_lyrics_to_words(lyrics_lines, other_words,
                                          return_spans=True, **match_options))[0]
    except Exception as exc:
        if str(exc) == "Cancelled":  # the web UI cancels through the callback
            raise
        log("WARN", f"Accurate mode failed: {exc}")
        result.warnings.append(f"Accurate mode skipped: {exc}")
        return line_timestamps, words

    starts = accurate.middle_starts(
        [lt.start for lt in line_timestamps], [lt.start for lt in other], mms)
    words = [WordTimestamp(w.word, w.start, w.end, w.confidence) for w in words]
    spoken = _norm_words_for_spans(words)
    for old, start, span in zip(line_timestamps, starts, spans):
        if span is not None:
            for word in spoken[span[0]:span[1] + 1]:
                word.start = max(0.0, word.start + start - old.start)
                word.end = max(0.0, word.end + start - old.start)
    lines = [LineTimestamp(line=old.line, start=start)
             for old, start in zip(line_timestamps, starts)]
    return lines, words


def _lines_from_aligned_words(lyrics_lines, words):
    """Line times read straight off align()'s words, or None if not possible.

    align() returns the lyrics themselves, timed, in order. Matching them back
    to the lines by resemblance can pick the wrong copy of a repeated line.
    Transcribed words don't spell out the lyrics, so they give None here.
    Returns the same (lines, warnings, spans) as match_lyrics_to_words().
    """
    def squash(text):
        return "".join(text.split())

    kept = [line.strip() for line in lyrics_lines if line.strip()]
    spoken = [any(c.isalnum() for c in line) for line in kept]
    if (not any(spoken) or "".join(squash(w.word) for w in words)
            != "".join(squash(t) for t, said in zip(kept, spoken) if said)):
        return None
    usable = {id(w) for w in _norm_words_for_spans(words)}
    lines, spans = [], []
    i = index = 0  # position in words, and in the words the spans count
    previous = 0.0
    for text, said in zip(kept, spoken):
        start, count = previous, 0
        if said:
            need = len(squash(text))
            start = max(previous, words[i].start)
            while need > 0:
                need -= len(squash(words[i].word))
                count += id(words[i]) in usable
                i += 1
            if need:  # a word runs across two lines
                return None
        lines.append(LineTimestamp(line=text, start=start))
        spans.append((index, index + count - 1) if count else None)
        index += count
        previous = start
    return lines, [], spans


def format_lrc(
    lines: list[LineTimestamp],
    offset: float = 0.0,
    merge_consecutive: bool = False,
) -> str:
    """Format line-level timestamps as LRC text.

    Merging is OFF by default: consecutive lines that share a timestamp
    (e.g. rapid-fire opening lines all stamped 00:00) are emitted on their
    own lines. Duplicate timestamps are valid LRC and most players simply
    advance to the later line. Pass merge_consecutive=True for the old
    "A / B" collapsing behavior.
    """
    if not lines:
        return ""

    adjusted = [LineTimestamp(line=lt.line, start=max(0.0, lt.start + offset)) for lt in lines]

    if merge_consecutive:
        merged: list[LineTimestamp] = []
        for lt in adjusted:
            if merged and abs(merged[-1].start - lt.start) < 0.01:
                merged[-1] = LineTimestamp(
                    line=merged[-1].line + " / " + lt.line,
                    start=lt.start
                )
            else:
                merged.append(lt)
        adjusted = merged

    lrc_lines = []
    for lt in adjusted:
        cs = int(round(lt.start * 100))
        m, rem = divmod(cs, 6000)
        s = rem / 100.0
        lrc_lines.append(f"[{m:02d}:{s:05.2f}]{lt.line}")

    return "\n".join(lrc_lines) + "\n"


def _cache_root() -> Path:
    override = os.environ.get("LRC_SYNC_CACHE_DIR")
    return Path(override) if override else Path(__file__).parent / "cache_audio"


def _audio_digest(audio_path: str) -> Optional[str]:
    """SHA-256 of the audio bytes, used as the cache identity."""
    try:
        with open(audio_path, "rb") as fh:
            digest = hashlib.sha256()  # hashlib.file_digest needs Python 3.11
            while chunk := fh.read(1024 * 1024):
                digest.update(chunk)
            return digest.hexdigest()
    except OSError:
        return None


def _transcript_cache_key(
    audio_path: str,
    method: str,
    model_size: str,
    language: Optional[str],
    temperature: float,
    beam_size: Optional[int],
    best_of: Optional[int],
    initial_prompt: Optional[str],
    drop_looped: bool,
    separate_vocals: bool,
    audio_digest: Optional[str] = None,
    lyrics: str = "",
) -> Optional[str]:
    """Stable key for a transcription: audio bytes + every decode setting.

    Offset, similarity mode and accept threshold are deliberately absent: they
    only affect matching, which runs on the cached words. ``lyrics`` is for a
    backend that reads them while timing the words (stable-ts aligns them). The method is part of
    the key because word boundaries differ between backends.
    """
    digest = audio_digest or _audio_digest(audio_path)
    if digest is None:
        return None
    payload = "\x1f".join([
        "v1", digest, (method or "").strip().lower(), model_size,
        language or "", f"{float(temperature):.4f}", str(beam_size),
        str(best_of), initial_prompt or "", str(bool(drop_looped)),
        str(bool(separate_vocals)), lyrics,
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_transcript_cache(key: Optional[str]) -> Optional[list[WordTimestamp]]:
    if not key or os.environ.get("LRC_SYNC_NO_CACHE"):
        return None
    path = _cache_root() / "transcripts" / f"{key}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        words = [
            WordTimestamp(
                word=str(item["word"]),
                start=float(item["start"]),
                end=float(item["end"]),
                confidence=(None if item.get("confidence") is None
                            else float(item["confidence"])),
            )
            for item in data["words"]
        ]
        return words or None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_transcript_cache(key: Optional[str], words: list[WordTimestamp]) -> None:
    if not key or os.environ.get("LRC_SYNC_NO_CACHE") or not words:
        return
    path = _cache_root() / "transcripts" / f"{key}.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "words": [
                {"word": w.word, "start": w.start, "end": w.end,
                 "confidence": w.confidence}
                for w in words
            ],
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def align(
    audio_path: str,
    lyrics_text: str,
    model_size: str = "large-v3-turbo",
    language: Optional[str] = None,
    offset: float = 0.0,
    progress_callback=None,
    temperature: float = 0.0,
    beam_size: Optional[int] = None,
    best_of: Optional[int] = None,
    separate_vocals: bool = False,
    initial_prompt: Optional[str] = None,
    fallback_temperatures: tuple = (0.2, 0.4),
    drop_looped: bool = True,
    similarity_mode: str = "bigram",
    accept_threshold: float = 0.4,
    interpolate_fallback: bool = True,
    method: str = "stable-ts",
    accurate: bool = False,
) -> AlignmentResult:
    """
    Full alignment pipeline: audio + lyrics → LRC.

    Args:
        audio_path: Path to audio file (mp3, wav, flac, m4a, etc.)
        lyrics_text: Lyrics as plain text (one line per lyric line)
        model_size: Whisper model size (tiny, base, small, medium, large-v3)
        language: Language code (e.g., 'en', 'zh') or None for auto-detect
        offset: Time offset in seconds (positive = lyrics appear later)
        beam_size, best_of: None keeps the backend's own default
        progress_callback: Optional callback(stage, percent, message).
            Stages: converting → loading_model → transcribing → matching → done
        separate_vocals: Strip instrumentals with Demucs before transcribing
        interpolate_fallback: Place unmatched lines between their matched
            neighbours; False places them at the previous line + 1s
        accurate: Also time the lines with a second model and the MMS aligner
            and use the middle start time (see accurate.py). Slower.

    Returns:
        AlignmentResult with lines, LRC text, and warnings
    """
    result = AlignmentResult()
    timings: dict = {}
    started = time.perf_counter()

    # Parse lyrics. Pasted LRC keeps its old tags, which would end up next to
    # the new ones ("[00:03.00][00:12.00]text"), so drop them.
    from lrclib import strip_timestamps
    lyrics_lines = strip_timestamps(lyrics_text).splitlines()
    if not lyrics_lines:
        result.warnings.append("No lyrics provided")
        return result

    # Disclaimer for English-only models: they only work on English audio.
    if is_english_only_model(model_size) and (language is None or language != "en"):
        # language=None means auto-detect, which an .en model can't do
        # reliably either — flag it unless the user explicitly forced en.
        if language is None:
            result.warnings.append(
                f"Model '{model_size}' is English-only: non-English lyrics/audio "
                f"will transcribe poorly. Use a multilingual model (tiny/base/small/"
                f"medium/large-v3) for other languages."
            )
        else:
            result.warnings.append(
                f"Model '{model_size}' is English-only but language='{language}' "
                f"was requested: transcription will be poor. Use a multilingual "
                f"model instead."
            )

    # Convert audio to WAV
    if progress_callback:
        progress_callback("converting", 0, "Converting audio...")
    _t = time.perf_counter()
    wav_path = convert_to_wav(audio_path)
    timings["convert"] = round(time.perf_counter() - _t, 3)
    try:
        _align_wav(result, audio_path, wav_path, lyrics_text, lyrics_lines,
                   model_size, language, offset, progress_callback, temperature,
                   beam_size, best_of, separate_vocals, initial_prompt,
                   fallback_temperatures, drop_looped, similarity_mode,
                   accept_threshold, interpolate_fallback, method, timings,
                   accurate)
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)
        timings["total"] = round(time.perf_counter() - started, 3)
        result.timings = timings
    return result


def _align_wav(result, audio_path, wav_path, lyrics_text, lyrics_lines,
               model_size, language, offset, progress_callback, temperature,
               beam_size, best_of, separate_vocals, initial_prompt,
               fallback_temperatures, drop_looped, similarity_mode,
               accept_threshold, interpolate_fallback, method, timings,
               accurate=False) -> None:
    """Transcribe the converted audio, match the lyrics and fill in `result`."""
    # Read length from the WAV we just made — it is the same clock the LRC
    # timestamps use, so the UI's LRCLIB duration matches the sync output.
    result.duration = wav_duration_seconds(wav_path)
    if progress_callback:
        progress_callback("converting", 100, "Audio converted")

    while not _ALIGN_LOCK.acquire(timeout=0.5):
        if progress_callback:  # also lets a waiting job be cancelled
            progress_callback("queued", 0, "Waiting for another job to finish...")
    vocals_dir = None
    try:
        # Transcribe with Whisper
        _t = time.perf_counter()
        if language is None:
            script_lang = detect_language_from_text(lyrics_text)
            if script_lang:
                language = script_lang
                result.detected_language = language
                log("INFO", f"Detected language from lyrics script: {language}")
                if progress_callback:
                    progress_callback("detecting_language", 100, f"Detected from text: {language}")
            else:
                if progress_callback:
                    progress_callback("detecting_language", 0, "Detecting language (tiny model)...")
                try:
                    language, prob = detect_language_tiny(wav_path)
                    log("INFO", f"Detected language: {language} ({prob:.0%})")
                    if progress_callback:
                        progress_callback("detecting_language", 100, f"Detected: {language} ({prob:.0%})")
                except Exception:
                    language = None  # fall back to whisper's own detection
                else:
                    result.detected_language = language
        timings["detect_language"] = round(time.perf_counter() - _t, 3)

        # Key on the source audio, not the temp WAV: the WAV is deleted at the
        # end of the run, and hashing the original bytes means the cache also
        # survives an ffmpeg upgrade that changes the WAV padding.
        audio_digest = _audio_digest(audio_path)
        cache_key = _transcript_cache_key(
            audio_path, method, model_size, language, temperature,
            beam_size, best_of, initial_prompt, drop_looped, separate_vocals,
            audio_digest=audio_digest,
            lyrics="\n".join(lyrics_lines) if method == "stable-ts" else "",
        )

        _t = time.perf_counter()
        words = _load_transcript_cache(cache_key)
        if words is not None:
            timings["cache"] = round(time.perf_counter() - _t, 3)
            timings["transcribe"] = 0.0
            log("INFO", f"Transcription cache hit ({cache_key[:12]}); skipping decode.")
        else:
            separation_failed = False
            if separate_vocals:
                _t = time.perf_counter()
                try:
                    if progress_callback:
                        progress_callback("separating_vocals", 0, "Separating vocals (demucs)...")
                    # Key the vocals cache by the audio bytes, not the upload
                    # temp path: uploads get a fresh temp name per request, so
                    # keying on it meant the cache never hit and left files in
                    # the temp directory.
                    vocals_dir = tempfile.mkdtemp(prefix="lrc_vocals_")
                    voc_root = _cache_root() / "vocals" if audio_digest else Path(vocals_dir)
                    voc_cache = voc_root / f"{audio_digest}_vocals.wav"
                    vocals_path = _extract_vocals(wav_path, vocals_dir, str(voc_cache))
                    if progress_callback:
                        progress_callback("separating_vocals", 100, "Vocals separated")
                except Exception as e:
                    result.warnings.append(f"Vocal separation failed, using full mix: {e}")
                    vocals_path = wav_path
                    separation_failed = True
                timings["separate_vocals"] = round(time.perf_counter() - _t, 3)
            else:
                vocals_path = wav_path

            backend = get_backend(method)
            backend_warnings = []
            _t = time.perf_counter()
            words = backend(
                vocals_path, lyrics_lines, language, model_size,
                progress_callback=progress_callback,
                temperature=temperature, beam_size=beam_size, best_of=best_of,
                initial_prompt=initial_prompt,
                fallback_temperatures=fallback_temperatures,
                drop_looped=drop_looped,
                warnings=backend_warnings,
                timings=timings,
            )
            timings.setdefault("transcribe", round(time.perf_counter() - _t, 3))
            result.warnings.extend(backend_warnings)
            if not separation_failed:  # or a retry would reuse the full mix
                _save_transcript_cache(cache_key, words)

        if not words:
            result.warnings.append("Whisper returned no word timestamps")
            return

        # Match lyrics to words
        if progress_callback:
            progress_callback("matching", 0, "Matching lyrics...")
        _t = time.perf_counter()
        line_timestamps, warnings, spans = (
            _lines_from_aligned_words(lyrics_lines, words)
            or match_lyrics_to_words(
                lyrics_lines, words, return_spans=True,
                similarity_mode=similarity_mode,
                accept_threshold=accept_threshold,
                interpolate_fallback=interpolate_fallback))
        timings["match"] = round(time.perf_counter() - _t, 3)
        result.warnings.extend(warnings)
        if accurate:
            _t = time.perf_counter()
            line_timestamps, words = _refine_lines(
                result, wav_path, lyrics_lines, line_timestamps, words, spans,
                language, model_size, method, progress_callback,
                dict(temperature=temperature, beam_size=beam_size, best_of=best_of,
                     initial_prompt=initial_prompt,
                     fallback_temperatures=fallback_temperatures,
                     drop_looped=drop_looped),
                dict(similarity_mode=similarity_mode,
                     accept_threshold=accept_threshold,
                     interpolate_fallback=interpolate_fallback))
            timings["accurate"] = round(time.perf_counter() - _t, 3)
        result.lines = line_timestamps
        result.spans = spans
        # Keep raw transcription words with the same offset applied as the LRC.
        # Preserve `confidence`: sync_json() filters words by it against the
        # SAME list match_lyrics_to_words indexed, so dropping it here would
        # silently shift every span index.
        result.words = [
            WordTimestamp(
                word=w.word,
                start=max(0.0, w.start + offset),
                end=max(0.0, w.end + offset),
                confidence=w.confidence,
            )
            for w in words
        ]
        offset_lines = _strictly_increasing([
            LineTimestamp(line=lt.line, start=max(0.0, lt.start + offset))
            for lt in line_timestamps])
        result.sync_text = sync_json(offset_lines, lyrics_lines, spans, result.words)

        # Format as LRC
        result.lrc_text = format_lrc(offset_lines)

        if progress_callback:
            progress_callback("done", 100, "Done!")

    finally:
        _ALIGN_LOCK.release()
        if vocals_dir:
            shutil.rmtree(vocals_dir, ignore_errors=True)

