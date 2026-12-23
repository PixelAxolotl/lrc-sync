"""whisper.cpp backend, optionally with the AMD VitisAI (NPU) encoder.

Runs ``whisper-cli.exe`` from ``tools/npu_whisper/setup.ps1`` and converts its
JSON word timestamps into :class:`aligner.WordTimestamp`. On Ryzen AI hardware
the encoder runs on the XDNA 2 NPU; the decoder always stays on the CPU.

Two settings are load-bearing:

``-nfa`` (no flash attention)
    whisper.cpp disables DTW token timestamps when flash attention is on and
    only logs a warning, so ``-dtw`` silently produces ``t_dtw = -1``. Verified
    on whisper.cpp 45acbbae.
``-mc 0``
    Never condition on previous text; conditioned decoding loops on music
    (the faster-whisper path disables it for the same reason).
"""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

# model_size -> (ggml weights, DTW attention-head preset). Only these sizes have
# a precompiled VitisAI encoder cache, and whisper.cpp needs the preset that
# matches the weights it loaded.
MODEL_SPECS = {
    "base": ("ggml-base.bin", "base"),
    "large-v3-turbo": ("ggml-large-v3-turbo.bin", "large.v3.turbo"),
}
MODEL_ALIASES = {"turbo": "large-v3-turbo"}

# Line-level accuracy is what the NPU path was measured for. See
# docs/npu-whisper.md: word starts differ from faster-whisper by 0.17 s median
# and 0.69 s at p90, which is fine for line stamps and visible as karaoke drift.
TIMING_WARNING = (
    "NPU (whisper.cpp) timings are line-level: character-level sync can drift "
    "by ~0.2 s (median) and ~0.7 s (p90). Use the faster-whisper method for "
    "character-level output."
)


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


def npu_root() -> Path:
    """Install dir created by tools/npu_whisper/setup.ps1."""
    override = os.environ.get("NPU_WHISPER_ROOT")
    if override:
        return Path(override)
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "lrc-sync" / "npu-whisper"


def find_cli(root: Optional[Path] = None) -> Optional[Path]:
    root = Path(root or npu_root())
    exe = root / "build" / "bin" / "Release" / "whisper-cli.exe"
    return exe if exe.exists() else None


def find_setup_bat(root: Optional[Path] = None) -> Optional[Path]:
    """flexmlrt's setup.bat, kept for diagnostics only.

    It sets PATH with a nested expansion (``%PATH_CHECK:;%LIB_DIR%;=%``) that
    cmd resolves as an undefined variable, so whether the lib dir actually ends
    up on PATH depends on the parent environment. Verified failure mode:
    ``Cannot open library flexmlrt.dll``. ``flexmlrt_env`` sets the same
    variables directly instead of relying on it.
    """
    root = Path(root or npu_root())
    for rel in (
        Path("runtime") / "flexmlrt" / "setup.bat",
        Path("runtime") / "flexmlrt" / "flexmlrt" / "setup.bat",
    ):
        candidate = root / rel
        if candidate.exists():
            return candidate
    return None


def flexmlrt_env(root: Optional[Path] = None) -> dict:
    """Child env with the flexmlrt runtime on PATH (what setup.bat intends)."""
    root = Path(root or npu_root())
    env = dict(os.environ)
    runtime = root / "runtime" / "flexmlrt"
    lib = runtime / "lib"
    if lib.is_dir():
        env["PATH"] = str(lib) + os.pathsep + env.get("PATH", "")
        env["FlexmlRT_DIR"] = str(runtime / "share" / "cmake" / "FlexmlRT")
    return env


def _model_spec(model_size: str):
    """(weights, encoder cache, dtw preset) or a RuntimeError with guidance."""
    name = MODEL_ALIASES.get(model_size, model_size)
    spec = MODEL_SPECS.get(name)
    if spec is None:
        raise RuntimeError(
            f"NPU method supports 'base' and 'large-v3-turbo' only "
            f"(requested '{model_size}'): those are the sizes with a precompiled "
            f"VitisAI encoder cache. Pick one of those, or use method 'whisper'."
        )
    weights, dtw = spec
    root = npu_root()
    weight_path = root / "models" / weights
    encoder_path = root / "models" / weights.replace(".bin", "-encoder-vitisai.rai")
    missing = [p.name for p in (weight_path, encoder_path) if not p.exists()]
    if missing:
        raise RuntimeError(
            f"NPU model files missing ({', '.join(missing)}) in {root / 'models'}. "
            f"Run tools/npu_whisper/setup.ps1 first."
        )
    return weight_path, dtw


def build_args(
    exe: Path,
    weight_path: Path,
    wav_path: str,
    output_base: Path,
    dtw_preset: str,
    language: Optional[str] = None,
    beam_size: int = 8,
    best_of: int = 5,
    temperature: float = 0.0,
    threads: Optional[int] = None,
) -> list:
    """whisper-cli arguments for per-word timestamps.

    ``-ml 1 -sow`` emits one record per word, which is what the matcher
    consumes; without it whisper.cpp returns sentence-level segments.
    """
    return [
        str(exe),
        "-m", str(weight_path),
        "-f", str(wav_path),
        "-t", str(threads or min(8, os.cpu_count() or 4)),
        "-bs", str(max(1, int(beam_size))),
        "-bo", str(max(1, int(best_of))),
        "-tp", f"{float(temperature):.2f}",
        "-tpi", "0.2",
        "-et", "2.4",
        "-l", language or "auto",
        "-mc", "0",
        "-ml", "1",
        "-sow",
        "-nfa",
        "-dtw", dtw_preset,
        "-pp",
        "-oj",
        "-of", str(output_base),
    ]


def words_from_json(data: dict) -> list:
    """Convert whisper.cpp ``-oj`` output into (text, start, end) tuples."""
    words = []
    for segment in data.get("transcription") or []:
        text = (segment.get("text") or "").strip()
        if not text or (text.startswith("[_") and text.endswith("]")):
            continue  # control tokens such as [_BEG_]
        offsets = segment.get("offsets") or {}
        start = float(offsets.get("from", 0)) / 1000.0
        end = float(offsets.get("to", start * 1000.0)) / 1000.0
        words.append((text, start, max(start, end)))
    return words


def clamp_spans(words: list) -> list:
    """Trim word spans that swallowed leading or trailing silence.

    whisper.cpp starts the first word of a segment at the segment boundary, so
    a 12 s intro was reported as part of one word (measured on a 120 s clip).
    Trim spans far longer than this clip's own character rate allows, and keep
    the sequence monotonic so no word starts before the previous one ends.

    The rate is the median seconds-per-character rather than the mean: one
    inflated span would otherwise skew the estimate that is supposed to detect
    it.
    """
    if not words:
        return words
    per_word = [
        (end - start) / len(text)
        for text, start, end in words
        if text and end > start
    ]
    if not per_word:
        return words
    per_word.sort()
    per_char = per_word[len(per_word) // 2]

    clamped = []
    prev_end = 0.0
    for text, start, end in words:
        expected = max(0.05, len(text) * per_char)
        if end - start > 2.5 * expected:
            start = end - 1.5 * expected
        start = max(start, prev_end)
        if end <= start:
            end = start + 0.05
        clamped.append((text, start, end))
        prev_end = end
    return clamped


def _run_command(
    root: Path,
    args: list,
    progress_callback=None,
) -> None:
    """Run whisper-cli, forwarding its ``-pp`` percentages to the callback."""
    import re

    command = subprocess.list2cmdline([str(a) for a in args])
    proc = subprocess.Popen(
        command,
        cwd=str(root),
        env=flexmlrt_env(root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        **_hidden_process_kwargs(),
    )
    tail = []
    try:
        for line in proc.stdout or []:
            line = line.rstrip()
            if not line:
                continue
            tail.append(line)
            if len(tail) > 40:
                tail.pop(0)
            match = re.search(r"progress\s*=\s*(\d+)%", line)
            if match and progress_callback:
                pct = max(0, min(99, int(match.group(1))))
                progress_callback("transcribing", pct, f"Transcribing (NPU)... {pct}%")
        code = proc.wait()
    finally:
        # Cancellation arrives as an exception from the progress callback; the
        # child must not keep burning the NPU after the job is gone.
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    if code != 0:
        detail = " | ".join(tail[-3:]) or f"exit code {code}"
        raise RuntimeError(f"whisper.cpp (NPU) failed: {detail}")


def align_audio(
    audio_path,
    lines,
    lang,
    model_size,
    progress_callback=None,
    temperature=0.0,
    beam_size=8,
    best_of=5,
    initial_prompt=None,
    fallback_temperatures=(0.2, 0.4),
    drop_looped=True,
    warnings=None,
    timings=None,
    **kwargs,
):
    """Transcribe on the NPU encoder and return word timestamps."""
    from aligner import WordTimestamp

    if os.name != "nt":
        raise RuntimeError(
            "The NPU method needs Windows: the VitisAI whisper.cpp build and "
            "the AMD NPU driver are Windows-only. Use method 'whisper' here."
        )

    root = npu_root()
    exe = find_cli(root)
    if exe is None:
        raise RuntimeError(
            f"whisper.cpp NPU build not found under {root}. "
            f"Run tools/npu_whisper/setup.ps1, or set NPU_WHISPER_ROOT."
        )
    weight_path, dtw_preset = _model_spec(model_size)
    runtime_dll = root / "runtime" / "flexmlrt" / "lib" / "flexmlrt.dll"
    if not runtime_dll.exists():
        raise RuntimeError(
            f"flexmlrt runtime missing at {runtime_dll}. "
            f"Run tools/npu_whisper/setup.ps1 to install it."
        )

    if initial_prompt:
        # whisper.cpp accepts --prompt, but the app's prompt is built for
        # Whisper's 448-token decoder context; leave it out rather than risk
        # a truncated prompt changing the decode.
        if warnings is not None:
            warnings.append("NPU method ignores --initial-prompt.")
    if warnings is not None:
        warnings.append(TIMING_WARNING)

    if progress_callback:
        progress_callback("loading_model", 0, "Loading whisper.cpp NPU model...")

    scratch = Path(tempfile.mkdtemp(prefix="lrc_npu_"))
    output_base = scratch / "out"
    args = build_args(
        exe=exe,
        weight_path=weight_path,
        wav_path=str(audio_path),
        output_base=output_base,
        dtw_preset=dtw_preset,
        language=lang,
        beam_size=beam_size,
        best_of=best_of,
        temperature=temperature,
    )
    _t = time.perf_counter()
    try:
        _run_command(root, args, progress_callback=progress_callback)
        result_path = Path(str(output_base) + ".json")
        if not result_path.exists():
            raise RuntimeError("whisper.cpp (NPU) produced no JSON output")
        data = json.loads(result_path.read_text(encoding="utf-8"))
    finally:
        for leftover in scratch.glob("*"):
            try:
                leftover.unlink()
            except OSError:
                pass
        try:
            scratch.rmdir()
        except OSError:
            pass
    if timings is not None:
        timings["transcribe"] = round(time.perf_counter() - _t, 3)

    rows = clamp_spans(words_from_json(data))
    words = [
        WordTimestamp(word=text, start=start, end=end, confidence=None)
        # confidence stays None on purpose: whisper.cpp's token probability is
        # not faster-whisper's word probability (a correct word measured p=0.09),
        # and the matcher drops anything under conf_floor=0.15.
        for text, start, end in rows
    ]

    if progress_callback:
        progress_callback("transcribing", 100, "Transcription complete")
    return words
