# whisper.cpp on the AMD NPU (Windows)

Measurements and setup notes for running Whisper on the XDNA 2 NPU that ships
in Ryzen AI 300-series laptops (tested: Ryzen AI 7 350, Radeon 860M, 32 GB,
Windows 11). Whisper stays CPU-only in the app today; this is the investigation
that produced the numbers below.

## What works

`whisper.cpp` has an AMD Vitis AI backend (`-DWHISPER_VITISAI=ON`) that runs the
**encoder** on the NPU and keeps the **decoder** on the CPU. AMD publishes the
encoder as a precompiled `.rai` cache, so no AMD SDK, account, or 15-minute
model compile is involved: the cache loads in under 3 seconds and the build is a
plain CMake build against the `flexmlrt` runtime.

The encoder is what dominates Whisper's cost on long files, and it gets ~12x
faster. Decoder time is unchanged.

Route 2, ONNX Runtime's `VitisAIExecutionProvider` with the decoder on the NPU,
does not work without the gated AMD Ryzen AI SDK: the EP loads but session
creation fails with `Cannot load vaiml.dll: The specified module could not be
found`, and the public wheels do not ship that DLL. AMD's own docs also say KV
cache is unsupported on the NPU, so decoding would fall back to the CPU anyway.

## Results

`cache_audio` recording, 223.6 s, English. Settings match
`aligner.transcribe_with_whisper`: beam 8, best_of 5, temperature 0/0.2/0.4,
`condition_on_previous_text` off, no VAD, auto language, 8 CPU threads,
whisper.cpp `large-v3-turbo` where stated. Wall time includes model load, two
runs each, median. Repeated runs on this 28 W laptop vary by ~10-15%, so treat
small gaps as noise; the NPU turbo encoder drifts from ~1.2 s to ~1.7 s per
window as the package heat-soaks.

| stack | wall | RTF |
|---|---|---|
| faster-whisper `small`, int8 (current default) | 88.4 s | 0.395 |
| faster-whisper `large-v3-turbo`, int8 | 153.7 s | 0.688 |
| whisper.cpp CPU `base` | 20.4 s | 0.091 |
| whisper.cpp CPU `large-v3-turbo` | 165.4 s | 0.740 |
| whisper.cpp NPU `base` | 14.3 s | 0.064 |
| whisper.cpp NPU `large-v3-turbo` | 37.1 s | 0.166 |

NPU turbo is 4.1x faster than the current faster-whisper turbo path and 4.5x
faster than the same whisper.cpp build on 8 CPU threads. NPU base is 6.2x
faster than faster-whisper small. The transcripts matched on this audio;
per-window encoder time is ~130 ms (`base`) and 1.2-1.7 s (`large-v3-turbo`)
versus ~700 ms and ~14 s on 8 CPU threads.

Reproduce with the scripts in `tools/npu_whisper/`:

```powershell
.\tools\npu_whisper\setup.ps1            # clone, download, build (Windows only)
python tools\npu_whisper\bench.py --audio track.mp3 --reps 2
```

`setup.ps1` installs to `%LOCALAPPDATA%\lrc-sync\npu-whisper` by default and
needs Visual Studio Build Tools (C++), CMake 4.x, git, and the AMD NPU driver.

## Using it for alignment

Wired in as `method="npu"` (`--method npu`, or the **Alignment method** dropdown
in the web UI). `backends/npu_backend.py` runs `whisper-cli.exe` with
`-ml 1 -sow -nfa -dtw <preset> -mc 0 -oj` and converts the JSON into the app's
`WordTimestamp` list.

Three things this integration works around, all measured:

- **Always pass `-nfa`.** Flash attention is on by default, and whisper.cpp then
  disables DTW token timestamps with only a log warning, so `t_dtw` comes back
  as `-1` for every token. `-dtw` alone silently does nothing. DTW is the same
  cross-attention alignment faster-whisper uses, so keeping it on makes the two
  paths comparable; with it on, word starts still differ from faster-whisper by
  0.17 s median / 0.69 s p90.
- **Leading silence is assigned to the first word.** whisper.cpp starts a
  segment's first word at the segment boundary, so a 12 s intro was reported as
  part of one word and stamped the first LRC line at 0:00. `clamp_spans()`
  trims spans longer than 2.5x what the clip's own median character rate
  allows.
- **Do not pass token `p` as `confidence`.** whisper.cpp's probability is not
  faster-whisper's word probability (a correctly decoded word measured
  p=0.09), and the matcher drops anything under `conf_floor=0.15`, which would
  silently remove words and shift every later span index.

Also: `-mc 0` is mandatory (conditioned decoding loops on music), and
`-wt`/`--word-thold` above the default makes boundaries much worse (p90 2.4 s
off), so leave it alone.

Do not rely on `runtime/flexmlrt/setup.bat` to find the runtime. Its PATH update
uses a nested expansion (`%PATH_CHECK:;%LIB_DIR%;=%`) that cmd resolves as an
undefined variable, so whether `flexmlrt.dll` is found depends on the caller's
environment; the failure mode is
`Cannot open library flexmlrt.dll: The specified module could not be found`.
`npu_backend.flexmlrt_env()` sets `PATH` and `FlexmlRT_DIR` directly.

### Character-level output

Measured on the same 120 s clip, pushing both timestamp sets through the real
matcher and `sync_json`: 36% of characters land within 100 ms of the
faster-whisper result, 57% within 250 ms, 82% within 500 ms. That is good
enough for line stamps (all 46 lines within 1 s, median 0.11 s) and visible as
karaoke drift for character timing. The web UI unchecks character-level sync
when `npu` is selected; the server adds a warning either way.

Encoder-only offload means the speedup shrinks when chunks are short: decoder
time is fixed per token, so 30 s chunks pay proportionally more of the
unchanged part of the cost.

## Caveats

- Windows only. The VitisAI path is not built on macOS or Linux in this setup.
- Pin the `flexmlrt` version and the whisper.cpp commit together; the NPU
  runtime and the backend are version-coupled. The measured build is
  whisper.cpp `45acbbae` + `flexmlrt` 1.7.0.
- Thermal drift is measurable on a 28 W chassis. Benchmark with pauses between
  runs or expect the last run to look slow.
- The precompiled `.rai` caches are ungated on Hugging Face today
  (`amd/whisper-base-onnx-npu`, `amd/whisper-large-turbo-onnx-npu`), but the
  newer `_rai_1.9.0` collections are gated.
