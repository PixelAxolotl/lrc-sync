"""stable-ts backend: Whisper with stabilised word timestamps."""

_loaded = (None, None)  # (model size, model): only the last one, they are large


def _stable_whisper():
    try:
        import stable_whisper
    except ImportError as e:
        raise RuntimeError("stable-ts is not installed. Install with: pip install stable-ts") from e
    return stable_whisper


def download_model(model_size):
    """Fetch a model's files without keeping the model in memory."""
    _stable_whisper().load_model(model_size)


def _get_model(model_size):
    global _loaded
    stable_whisper = _stable_whisper()
    if _loaded[0] != model_size:
        _loaded = (None, None)  # free the old model before loading the new one
        _loaded = (model_size, stable_whisper.load_model(model_size))
    return _loaded[1]


def _decode_options(temperature, beam_size, best_of, initial_prompt):
    """Only what the user changed, so the benchmarked defaults stay in place."""
    options = {}
    if temperature:
        # Keep the retries at higher temperatures for segments that fail.
        options["temperature"] = (temperature,) + tuple(
            t for t in (0.2, 0.4, 0.6, 0.8, 1.0) if t > temperature)
    if beam_size:
        options["beam_size"] = beam_size
    if best_of:
        options["best_of"] = best_of
    if initial_prompt:
        options["initial_prompt"] = initial_prompt
    return options


def align_audio(audio_path, lines, lang, model_size, progress_callback=None,
                temperature=0.0, beam_size=None, best_of=None,
                initial_prompt=None, **kwargs):
    from aligner import WordTimestamp, _whisper_audio_input

    if progress_callback:
        progress_callback("loading_model", 0, "Loading stable-ts model...")
    model = _get_model(model_size)
    if progress_callback:
        progress_callback("transcribing", 0, "Transcribing...")

    def _st_cb(seek, total=None, *rest):
        if isinstance(seek, (tuple, list)):
            total = seek[1] if len(seek) >= 2 and seek[1] else None
            seek = seek[0] if seek else 0
        pct = max(0, min(100, int(seek / total * 100) if total else int(seek)))
        if progress_callback:
            progress_callback("transcribing", min(99, pct), f"Transcribing... {pct}%")

    # Decoded audio rather than the path: given a path, stable-ts runs an
    # ffmpeg from PATH and misses the copy in the project folder.
    res = model.transcribe(
        _whisper_audio_input(audio_path), language=lang, word_timestamps=True,
        progress_callback=_st_cb,
        # Same reason as in transcribe_with_whisper: on sung music one
        # hallucination fed back as context can loop for the whole track.
        condition_on_previous_text=False,
        **_decode_options(temperature, beam_size, best_of, initial_prompt))
    words = []
    for seg in getattr(res, "segments", []) or []:
        for w in getattr(seg, "words", []) or []:
            words.append(WordTimestamp(
                word=str(getattr(w, "word", "")).strip(),
                start=float(getattr(w, "start", 0.0)),
                end=float(getattr(w, "end", 0.0)),
                confidence=getattr(w, "probability", None),
            ))
    if progress_callback:
        progress_callback("transcribing", 100, "Transcription complete")
    return words
