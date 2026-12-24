"""Extra line timings for the optional accurate mode.

Each line gets the middle of three start times: the chosen Whisper model, a
second small Whisper model, and Meta's MMS forced aligner. They tend to fail on
different lines, so the middle one is rarely the wrong one.

The MMS weights are licensed CC-BY-NC 4.0 (non-commercial use only). They are
downloaded on first use, as the int8 ONNX export made for PotLyrics.
"""

import importlib.util
import re
import statistics
import unicodedata

MMS_REPO = "Mes51/potlyrics-align"
MMS_REVISION = "c30e0817def29f3689809105a268ead3450a17d9"

_LABELS = ["-", "a", "i", "e", "n", "o", "u", "t", "s", "r", "m", "k", "l", "d",
           "g", "h", "y", "b", "p", "w", "c", "v", "j", "z", "f", "'", "q", "x"]
_INDEX = {c: i for i, c in enumerate(_LABELS) if c != "-"}

_SAMPLE_RATE = 16000
_HOP = 320  # audio samples per model frame
_WINDOW = 30 * _SAMPLE_RATE
_CONTEXT = 2 * _SAMPLE_RATE

_CHO = "g kk n d tt r m b pp s ss _ j jj ch k t p h".split()
_JUNG = "a ae ya yae eo e yeo ye o wa wae oe yo u wo we wi yu eu ui i".split()
_JONG = "_ k k k n n n t l k m p l l p l m p p t t ng t t k t p t".split()
_JA_ZH = re.compile("[\u3040-\u30ff\u4e00-\u9fff]")


def second_model(model_size: str) -> str:
    """The extra Whisper model to run beside ``model_size``."""
    return "small" if model_size.startswith("base") else "base"


def missing_packages(text: str, language) -> list:
    """Packages still to install before these lyrics can be romanized."""
    if not _JA_ZH.search(text):
        return []
    needed = ({"pypinyin": "pypinyin"} if language == "zh" else
              {"MeCab": "mecab-python3", "ipadic": "ipadic", "pykakasi": "pykakasi"})
    return [pkg for module, pkg in needed.items()
            if importlib.util.find_spec(module) is None]


def _latin(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower().replace("\u2019", "'"))
    return "".join(c for c in text if c in _INDEX)


def _hangul(match) -> str:
    i = ord(match.group()) - 0xAC00
    parts = (_CHO[i // 588], _JUNG[i % 588 // 28], _JONG[i % 28])
    return "".join(p for p in parts if p != "_")


def _make_romanizer(language):
    """A function turning one lyric line into the letters MMS knows."""
    tagger = kakasi = None

    def romanize(line: str) -> str:
        nonlocal tagger, kakasi
        line = unicodedata.normalize("NFKC", line)
        line = re.sub("[\uac00-\ud7a3]", _hangul, line)
        if not _JA_ZH.search(line):
            return _latin(line)
        if language == "zh":
            from pypinyin import lazy_pinyin
            return _latin("".join(lazy_pinyin(line)))
        if tagger is None:
            import ipadic
            import MeCab
            import pykakasi
            tagger = MeCab.Tagger(ipadic.MECAB_ARGS)
            kakasi = pykakasi.kakasi()
        out = []
        node = tagger.parseToNode(line)
        while node:
            if node.surface:
                fields = node.feature.split(",")
                # Field 8 is the pronunciation: "wa" for the particle written "ha".
                reading = fields[8] if len(fields) > 8 and fields[8] != "*" else node.surface
                if _JA_ZH.search(reading):
                    reading = "".join(p["hepburn"] for p in kakasi.convert(reading))
                out.append(_latin(reading))
            node = node.next
        return "".join(out)

    return romanize


def _download(filename: str) -> str:
    import aligner
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MMS_REPO, filename, revision=MMS_REVISION,
                           cache_dir=str(aligner._LOCAL_MODELS_DIR))


def _emissions(session, wav, progress_callback):
    """Log-probabilities for the whole song, computed in overlapping windows."""
    import numpy as np
    import torch

    parts = []
    for start in range(0, len(wav), _WINDOW):
        if progress_callback:
            pct = int(100 * start / len(wav))
            progress_callback("transcribing", pct, f"Accurate mode: MMS aligner {pct}%")
        lo = max(0, start - _CONTEXT)
        chunk = wav[lo:start + _WINDOW + _CONTEXT]
        if len(chunk) < 400:
            break
        logits = session.run(None, {"audio": chunk[None].astype(np.float32)})[0][0]
        first = (start - lo) // _HOP
        keep = min(_WINDOW, len(wav) - start) // _HOP
        parts.append(logits[first:first + keep, :len(_LABELS)])
    return torch.log_softmax(torch.from_numpy(np.concatenate(parts)), dim=-1)


def mms_line_starts(wav_path: str, lines: list, language, progress_callback=None) -> list:
    """Start time of each lyric line by MMS; None where a line cannot be read."""
    import aligner

    romanize = _make_romanizer(language)
    tokens, firsts = [], []
    for line in lines:
        letters = romanize(line)
        firsts.append(len(tokens) if letters else None)
        tokens += [_INDEX[c] for c in letters]
    if sum(f is None for f in firsts) * 2 > len(lines):
        raise RuntimeError("MMS cannot read the script of these lyrics")

    wav = aligner._load_wav_mono16k(wav_path)
    if wav is None:
        raise RuntimeError("could not read the converted audio")

    import onnxruntime
    import torch
    import torchaudio

    if progress_callback:
        progress_callback("loading_model", 0, "Accurate mode: loading the MMS aligner...")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = aligner.default_cpu_threads()
    session = onnxruntime.InferenceSession(
        _download("mms.onnx"), options, providers=["CPUExecutionProvider"])
    log_probs = _emissions(session, wav, progress_callback)
    alignment, scores = torchaudio.functional.forced_align(
        log_probs[None], torch.tensor([tokens]), blank=0)
    spans = torchaudio.functional.merge_tokens(alignment[0], scores[0].exp(), blank=0)
    if len(spans) != len(tokens):
        raise RuntimeError("MMS did not place every letter")
    return [None if i is None else spans[i].start * _HOP / _SAMPLE_RATE for i in firsts]


def middle_starts(*timings: list) -> list:
    """Per line, the median of the start times that exist (None entries skipped)."""
    return [statistics.median(t for t in line if t is not None)
            for line in zip(*timings)]
