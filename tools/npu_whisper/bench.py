"""Time faster-whisper and whisper.cpp (CPU or VitisAI NPU) on one audio file.

Uses the transcription settings from aligner.transcribe_with_whisper so the
numbers match what the app actually pays: beam 8, best_of 5, temperature
0/0.2/0.4, condition_on_previous_text off, no VAD, auto language.

Setup for the whisper.cpp rows: run setup.ps1 (Windows, Ryzen AI NPU).

    python tools/npu_whisper/bench.py --audio track.mp3
    python tools/npu_whisper/bench.py --audio track.mp3 --reps 3 --root D:\npu-whisper
"""

import argparse
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CPP_ARGS = ["-t", "8", "-bs", "8", "-bo", "5", "-l", "auto", "-mc", "0", "-nt"]


def find_ffmpeg():
    for p in sorted(REPO.glob("ffmpeg-*/bin/ffmpeg.exe")):
        return p
    return shutil.which("ffmpeg")


def to_16k_mono(audio, workdir):
    out = workdir / "bench16k.wav"
    if audio.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio), "rb") as w:
                if w.getframerate() == 16000 and w.getnchannels() == 1:
                    return audio
        except wave.Error:
            pass
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        sys.exit("16 kHz mono wav needed; ffmpeg not found in the repo or on PATH")
    subprocess.run(
        [str(ffmpeg), "-y", "-loglevel", "error", "-i", str(audio),
         "-ar", "16000", "-ac", "1", str(out)],
        check=True,
    )
    return out


def read_wav(path):
    import numpy as np

    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        raw = w.readframes(w.getnframes())
        dur = w.getnframes() / float(rate)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0, dur


def run_faster_whisper(model_path, audio, dur, language=None):
    from faster_whisper import WhisperModel

    t0 = time.perf_counter()
    model = WhisperModel(str(model_path), device="cpu", compute_type="int8")
    load = time.perf_counter() - t0
    t0 = time.perf_counter()
    segments, _ = model.transcribe(
        audio,
        language=language,
        word_timestamps=True,
        temperature=(0.0, 0.2, 0.4),
        beam_size=8,
        best_of=5,
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    text = " ".join(s.text.strip() for s in segments)
    return load + time.perf_counter() - t0, text


def run_whisper_cpp(exe, model, audio, setup_bat=None, cwd=None):
    args = [str(exe), "-m", str(model), "-f", str(audio)] + CPP_ARGS
    if setup_bat:
        inner = " ".join(f'"{a}"' for a in args)
        call = f'cmd /c call "{setup_bat}" >nul && {inner}'
        t0 = time.perf_counter()
        out = subprocess.run(call, capture_output=True, text=True,
                             errors="replace", cwd=cwd)
    else:
        t0 = time.perf_counter()
        out = subprocess.run(args, capture_output=True, text=True,
                             errors="replace", cwd=cwd)
    wall = time.perf_counter() - t0
    text = ""
    m = re.search(r"total time =\s*([\d.]+) ms", out.stderr + out.stdout)
    if m:
        wall = float(m.group(1)) / 1000.0
    lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    if out.returncode != 0:
        err = [ln.strip() for ln in (out.stderr + out.stdout).splitlines() if ln.strip()]
        return wall, " | ".join(err[-3:]), out.returncode
    if lines:
        text = lines[-1]
    return wall, text, out.returncode


def snapshot_path(repo_models, name):
    root = Path(repo_models) / f"models--{name}" / "snapshots"
    snaps = sorted(p for p in root.glob("*") if any(p.glob("*.bin")))
    return snaps[-1] if snaps else None


def bench(label, fn, reps, pause):
    times = []
    text = ""
    for i in range(reps):
        t, text, code = fn()
        if code != 0:
            return None, text or f"{label}: exit {code}", times
        times.append(t)
        if i + 1 < reps:
            time.sleep(pause)
    return statistics.median(times), text, times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--root", default=os.environ.get("NPU_WHISPER_ROOT",
                    Path(os.environ["LOCALAPPDATA"]) / "lrc-sync" / "npu-whisper"),
                    help="setup.ps1 output directory")
    ap.add_argument("--models", default=str(REPO / "whisper_models"),
                    help="faster-whisper cache from the app")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--pause", type=float, default=5.0,
                    help="seconds between reps, lets the package cool")
    ap.add_argument("--configs", default="",
                    help="comma list: fw-small,fw-turbo,cpu-base,cpu-turbo,npu-base,npu-turbo")
    args = ap.parse_args()

    root = Path(args.root)
    workdir = Path(tempfile.mkdtemp(prefix="npu-bench-"))
    wav = to_16k_mono(Path(args.audio), workdir)
    audio, dur = read_wav(wav)

    cpp_exe = root / "build" / "bin" / "Release" / "whisper-cli.exe"
    cpp_cpu_exe = root / "cpu-dist" / "Release" / "whisper-cli.exe"
    setup_bat = root / "runtime" / "flexmlrt" / "setup.bat"
    if not setup_bat.exists():
        setup_bat = root / "runtime" / "flexmlrt" / "flexmlrt" / "setup.bat"
    models = root / "models"

    rows = []

    fw_small = snapshot_path(args.models, "Systran--faster-whisper-small")
    fw_turbo = snapshot_path(args.models, "mobiuslabsgmbh--faster-whisper-large-v3-turbo")

    def add(label, fn, note=""):
        print(f"  {label} ...", flush=True)
        t, text, times = bench(label, fn, args.reps, args.pause)
        if t is None:
            print(f"    skipped: {text}")
            return
        rows.append((label, t, dur, note))
        print(f"    {t:.1f}s  RTF {t/dur:.3f}  reps {', '.join(f'{x:.1f}' for x in times)}")
        print(f"    {text[:100]}")

    print(f"audio {dur:.1f}s, {args.reps} reps, settings match aligner.py")
    only = {s.strip() for s in args.configs.split(",")} if args.configs else None

    def want(name):
        return only is None or name in only

    if fw_small and want("fw-small"):
        add("faster-whisper small (int8)", lambda: run_faster_whisper(fw_small, audio, dur) + (0,),
            "current default")
    if fw_turbo and want("fw-turbo"):
        add("faster-whisper large-v3-turbo (int8)",
            lambda: run_faster_whisper(fw_turbo, audio, dur) + (0,), "current turbo")

    if cpp_cpu_exe.exists():
        for size, name in (("base", "cpu-base"), ("large-v3-turbo", "cpu-turbo")):
            model = models / f"ggml-{size}.bin"
            if model.exists() and want(name):
                add(f"whisper.cpp CPU {size}",
                    lambda m=model: run_whisper_cpp(cpp_cpu_exe, m, wav), "8 threads")

    if cpp_exe.exists() and setup_bat.exists():
        # flexmlrt's setup.bat resolves its DLLs from the working directory
        for size, name in (("base", "npu-base"), ("large-v3-turbo", "npu-turbo")):
            model = models / f"ggml-{size}.bin"
            if model.exists() and want(name):
                add(f"whisper.cpp NPU {size}",
                    lambda m=model: run_whisper_cpp(
                        Path(os.path.relpath(cpp_exe, root)),
                        Path(os.path.relpath(m, root)),
                        Path(os.path.relpath(wav, root)),
                        setup_bat=Path(os.path.relpath(setup_bat, root)),
                        cwd=root,
                    ), "VitisAI encoder")
    elif want("npu-base") or want("npu-turbo"):
        print(f"  no whisper.cpp NPU build at {cpp_exe}; run setup.ps1")

    print("\n| stack | wall | RTF | note |")
    print("|---|---|---|---|")
    for label, t, d, note in rows:
        print(f"| {label} | {t:.1f} s | {t/d:.3f} | {note} |")


if __name__ == "__main__":
    main()
