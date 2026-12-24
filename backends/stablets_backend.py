"""stable-ts backend, running on faster-whisper (CTranslate2) instead of PyTorch.

stable-ts' value is its silence-boundary refinement and regrouping, not its
engine. ``load_faster_whisper`` keeps that refinement but swaps the PyTorch
decoder for CTranslate2 int8, which is several times faster on CPU and loads in
seconds instead of re-reading a 1.5 GB torch checkpoint per job.

The model instance is cached here, not in ``aligner._MODEL_CACHE``:
``load_faster_whisper`` patches the *instance's* ``transcribe`` method, so
sharing it with the plain faster-whisper path would leak stable-ts options into
that path (and vice versa).
"""

import threading
import time

_MODEL_CACHE: dict = {}  # only the last model: they are large
_PAIR: set = set()  # accurate mode's two models, which stay loaded together


def keep_together(*model_sizes: str) -> None:
    """Keep these models loaded side by side, so jobs don't keep reloading them.

    Freeing and reloading them on every song made the memory use climb by
    gigabytes. Loading any other model drops the pair again.
    """
    _PAIR.clear()
    _PAIR.update(model_sizes)

_LOAD_LOCK = threading.Lock()  # the start-up warm-up and a job can overlap


def _load_model(model_size: str, progress_callback=None):
    with _LOAD_LOCK:
        return _load_model_locked(model_size, progress_callback)


def _load_model_locked(model_size: str, progress_callback=None):
    cached = _MODEL_CACHE.get(model_size)
    if cached is not None:
        return cached

    try:
        import stable_whisper
    except ImportError as e:
        raise RuntimeError(
            "stable-ts is not installed. Install with: pip install stable-ts"
        ) from e

    import aligner

    if progress_callback:
        progress_callback("loading_model", 0, "Loading stable-ts model...")
    stop = None
    if not aligner._already_downloaded(model_size):
        stop = aligner._watch_download(model_size, progress_callback)
        if progress_callback:
            progress_callback(
                "downloading", 0,
                f"Downloading '{model_size}' from Hugging Face...",
            )

    if model_size not in _PAIR:
        _PAIR.clear()
    for other in list(_MODEL_CACHE):  # free the old model before loading the new one
        if other not in _PAIR:
            del _MODEL_CACHE[other]
    try:
        model = stable_whisper.load_faster_whisper(
            aligner._model_source(model_size),
            device="cpu",
            compute_type="int8",
            cpu_threads=aligner.default_cpu_threads(),
            download_root=str(aligner._LOCAL_MODELS_DIR),
        )
    finally:
        if stop is not None:
            stop.set()
    _MODEL_CACHE[model_size] = model
    aligner.log("INFO", f"stable-ts model '{model_size}' ready (faster-whisper int8).")
    return model


def warm_up(model_size: str = "large-v3-turbo") -> bool:
    """Load the default model in the background so the first job skips it.

    Only warms models that are already on disk: a warm-up must never trigger a
    multi-GB download the user did not ask for. Returns True when loaded.
    """
    try:
        import aligner

        if not aligner._already_downloaded(model_size):
            return False
        _load_model(model_size)
        return True
    except Exception as exc:  # warm-up is best-effort, never fatal
        try:
            import aligner

            aligner.log("WARN", f"Model warm-up for '{model_size}' failed: {exc}")
        except Exception:
            pass
        return False


# Share of lyric lines align() may squeeze into (almost) no time before its
# result is thrown away. That is how it shows it lost its place in the song.
_MAX_ZERO_LENGTH_LINES = 0.06


def _force_align(model, audio, lines, lang, progress_callback=None):
    """Time the known lyrics against the audio with stable-ts' align().

    Returns None when the result cannot be trusted or align() fails, so the
    caller can transcribe instead.
    """
    import aligner

    text = [line.strip() for line in lines if any(c.isalnum() for c in line)]
    if not text or not lang:
        return None
    try:
        res = model.align(audio, "\n".join(text), language=lang,
                          original_split=True,
                          progress_callback=progress_callback)
        segments = list(res.segments) if res is not None else []
        if not segments:
            return None
        lost = sum(seg.end - seg.start <= 0.05 for seg in segments)
    except Exception as exc:
        if str(exc) == "Cancelled":  # the web UI cancels through the callback
            raise
        aligner.log("WARN", f"align() failed, transcribing instead: {exc}")
        return None
    if lost > len(segments) * _MAX_ZERO_LENGTH_LINES:
        aligner.log("INFO", f"align() lost its place ({lost}/{len(segments)} lines "
                            f"have no length), transcribing instead.")
        return None
    return res


def align_audio(
    audio_path,
    lines,
    lang,
    model_size,
    progress_callback=None,
    timings=None,
    temperature=0.0,
    beam_size=None,
    best_of=None,
    initial_prompt=None,
    fallback_temperatures=(0.2, 0.4),
    drop_looped=True,
    warnings=None,
    **kwargs,
):
    """Word timings from stable-ts on the faster-whisper engine.

    The known lyrics are aligned to the audio first, which is faster and
    usually closer. A song where that goes wrong is transcribed instead.
    """
    from aligner import WordTimestamp

    import aligner

    _t = time.perf_counter()
    model = _load_model(model_size, progress_callback=progress_callback)
    if timings is not None:
        timings["model_load"] = round(time.perf_counter() - _t, 3)

    if progress_callback:
        progress_callback("transcribing", 0, "Transcribing...")

    def _st_cb(seek, total=None, *rest):
        if isinstance(seek, (tuple, list)):
            total = seek[1] if len(seek) >= 2 and seek[1] else None
            seek = seek[0] if seek else 0
        pct = max(0, min(100, int(seek / total * 100) if total else int(seek)))
        if progress_callback:
            progress_callback("transcribing", min(99, pct), f"Transcribing... {pct}%")

    # A tuple starting at the requested temperature enables faster-whisper's
    # hallucination fallback; a single float disables it.
    if isinstance(temperature, (list, tuple)):
        temperature_param = tuple(temperature)
    elif fallback_temperatures:
        temperature_param = (temperature,) + tuple(fallback_temperatures)
    else:
        temperature_param = temperature

    _t = time.perf_counter()
    audio = aligner._whisper_audio_input(audio_path)
    res = _force_align(model, audio, lines, lang, _st_cb)
    if res is None:
        res = model.transcribe(
            audio,
            language=lang,
            word_timestamps=True,
            progress_callback=_st_cb,
            temperature=temperature_param,
            beam_size=beam_size or 5,
            best_of=best_of or 5,
            initial_prompt=initial_prompt,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
            vad_filter=False,
            condition_on_previous_text=False,
        )
    if timings is not None:
        timings["transcribe"] = round(time.perf_counter() - _t, 3)

    words = []
    for seg in getattr(res, "segments", []) or []:
        for w in getattr(seg, "words", []) or []:
            text = str(getattr(w, "word", "")).strip()
            if not text:
                continue
            words.append(WordTimestamp(
                word=text,
                start=float(getattr(w, "start", 0.0)),
                end=float(getattr(w, "end", 0.0)),
                confidence=getattr(w, "probability", None),
            ))
    if progress_callback:
        progress_callback("transcribing", 100, "Transcription complete")
    return words
