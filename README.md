# LRC Sync

Sync lyrics with audio to create LRC files using forced alignment (stable-ts
or Whisper).

## Features

- **Audio file or YouTube URL** as input (auto-download via yt-dlp)
- **Whisper transcription** (faster-whisper) with word-level timestamps
- **Multiple alignment backends** — stable-ts (default) and Whisper
- **Fuzzy lyric alignment**, including character-level matching for Japanese/Chinese/Korean
- **Web UI** with live progress bar (download → transcribe → match)
- **Publish to [LRCLIB](https://lrclib.net)** (handles its proof-of-work challenge automatically)
- **CLI** for scripting

## Requirements

- Python 3.10+
- ffmpeg (for audio conversion). On Windows it is downloaded automatically
  when missing; on Mac and Linux install it with your package manager

## Installation

```bash
pip install -r requirements.txt
```

`stable-ts` is a required dependency and is installed by
`requirements.txt`; no extra step is needed.

## Usage

### Desktop window

Install the dependencies, then run:

```bash
python desktop.py
```

This opens the existing interface in one native application window instead of
an external browser. On Windows, `run_desktop.bat` shows a startup notice while
the window opens. Running it again brings the existing window forward. A custom
host or a nonzero `--port` starts a separate instance.

If the window does not appear, the launcher runs under `pythonw`, which has no
console to print errors to — a startup failure is written to
`%LOCALAPPDATA%\lrc-sync\desktop-error.log` and shown in a message box. Run
`python desktop.py` from a terminal to see the traceback directly.

To build a Windows application, install PyInstaller and run
`build_desktop.bat`. This creates the faster-starting application folder
`dist\LrcSync\LrcSync.exe`; keep the `_internal` folder beside the executable.
For a single portable file, run `build_portable.bat` instead. It creates
`dist\LrcSync.exe`, but takes longer to start because it extracts its bundled
runtime on every launch. Whisper models are downloaded on first use and stored
in `%LOCALAPPDATA%\lrc-sync\whisper_models`.

### Web UI

```bash
python server.py
```

Opens http://127.0.0.1:8000 in your browser automatically
(`--no-browser` to skip).

The server only answers requests made to `localhost` or an IP address, and only
from its own page. To reach it by another name, start it with
`--allow-host NAME`.

1. Upload an audio file **or** paste a YouTube URL
2. Enter lyrics, pick a model, click Generate LRC (progress bar included)
3. Download the `.lrc`, or fill in song/artist/duration and Upload to LRCLIB

YouTube downloads use `yt-dlp`, which YouTube changes often. If a download
fails, update it first:

```bash
pip install -U "yt-dlp[default]"
```

If YouTube asks to confirm you're not a bot, switch VPN server (or turn the
VPN off) or wait a while, then retry. Uploading the audio file also works.

### Import from lrc.red

The **lrc.red** tab fetches already-synced lyrics from
[lrc.red](https://lrc.red) by search or by ISRC / track URL. Word-timed tracks
also provide character-level `output_sync.json`; line-timed tracks provide the
LRC only. Lyrics are shown with a credit link back to lrc.red.

lrc.red asks API clients to identify themselves. Set `LRC_RED_CONTACT` to your
contact email to add it to the request User-Agent:

```bash
# Windows PowerShell
$env:LRC_RED_CONTACT = "you@example.com"
python server.py

# macOS / Linux
LRC_RED_CONTACT=you@example.com python server.py
```

### Open Lyrics

Fetches already-synced lyrics from the public servers behind the Open Lyrics
provider in [ivLyrics](https://github.com/ivLis-Studio/ivLyrics): the **Open
Lyrics** tab, or from the command line:

```bash
python openlyrics.py --artist "Artist" --title "Song" -o song.lrc
python openlyrics.py --isrc GBAYE9200070
```

A title and artist are looked up in Apple's catalogue and fetched through
Paxsenix. An ISRC also asks lrcmux and liriqo. Word-timed results are saved
with a `_sync.json` file beside the `.lrc`. These are third-party servers that
can change or go away, and your search is sent to them.

### CLI

```bash
# From a local file
python cli.py --audio song.mp3 --lyrics lyrics.txt --output song.lrc

# From YouTube
python cli.py --youtube "https://www.youtube.com/watch?v=..." --lyrics lyrics.txt

# Publish the result to LRCLIB
python cli.py --audio song.mp3 --lyrics lyrics.txt \
    --publish --track "Song" --artist "Artist" --duration 215
```

Publishing stops if LRCLIB already has other lyrics for the same song, artist
and album. Add `--replace` to replace them.

Options:
- `--model` / `-m`: Whisper model size (`tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo`, plus English-only `tiny.en`, `base.en`, `small.en`, `medium.en`). Default: `large-v3-turbo`
  - Disclaimer: `.en` models are English-only — they transcribe non-English lyrics/audio poorly. Use a multilingual model for ja/zh/ko/etc.
  - `large-v3-turbo` is the default (see [Alignment methods](#alignment-methods)).
    It is a ~1.6 GB download the first time.
- `--language`: Language code (e.g., `en`, `ja`). Auto-detect if omitted
- `--offset`: Time offset in seconds (positive = lyrics appear later)
- `--beam-size`: Whisper beam size. Default: `5`
- `--best-of`: candidates to sample when temperature is above 0. Default: `5`
- `--fast`: speed preset — beam size 1 and best_of 1 (greedy decode). About
  20% faster on a 2-minute clip with a small accuracy cost; overrides
  `--beam-size` / `--best-of`
- `--accurate`: see [Accurate mode](#accurate-mode)
- `--characterlevel`: also write `words.json`
- `--similarity`: line matching score, `bigram` (default) | `sets` | `both`
- `--method`: alignment backend, `stable-ts` (default) | `whisper`
- `--accept-threshold`: minimum score to accept a line. Default: `0.4`
- `--line-level`: write only the `.lrc`; skip `output_sync.json`, which is
  written by default
- `--no-interpolate`: place unmatched lines at previous+1s instead of
  interpolating between matched neighbours

Matching notes: the default `bigram` score is order-sensitive, which matters a
lot for CJK — the older `sets` score is a bag of characters, so a short line of
common kana matches almost anything. Lines scoring below `--accept-threshold`
are placed by interpolating between their nearest matched neighbours, which
avoids the old compounding "previous line + 1s" ramp. Pass `--similarity sets
--no-interpolate` to restore the previous behaviour.

### Alignment methods

`stable-ts` is the default. The expanded 30-track ja/en benchmark below
compares `stable-ts` and `whisper` at `medium`; `stable-ts` wins on the held-out
batch (64.9% vs 60.9% within 1s) and is clearly better on English.

- `stable-ts` (default): aligns your lyrics to the audio with stable-ts'
  `align()` on the faster-whisper (CTranslate2 int8) engine. When more than 6%
  of the lines come out with no length, it has lost its place, and the song is
  transcribed and matched instead. `--beam-size`, `--best-of`, `--temperature`
  and the initial prompt only affect that second pass.
- `whisper`: faster-whisper transcription + the fuzzy matcher above. Works
  offline from the local model cache.

Select with `--method` (CLI) or the **Alignment method** dropdown (web UI).

Models are downloaded from huggingface.co. To use a mirror, set `HF_ENDPOINT`;
your Hugging Face token is never sent to one.

### Speed and caching

The pipeline reports per-stage timings (`convert`, `model_load`, `transcribe`,
`match`, `cache`, `total`) in the job payload and in the log line
`/api/jobs <id> timings ...`.

On by default:

- **Warm-up**: the models that are already on disk are loaded in a background
  thread at startup, so the first job does not pay the load. Never downloads.
- **Transcription cache**: a repeat of the same audio with the same method,
  model, language and decoding settings reuses the stored words (a 2-minute
  job drops from ~25 s to under 1 s). Matching still runs, so changing
  `--offset`, `--similarity` or `--accept-threshold` reuses the cache too.

Environment variables:

| Variable | Effect |
| --- | --- |
| `LRC_SYNC_MODELS_DIR` | where Whisper weights live (default `%LOCALAPPDATA%\lrc-sync\whisper_models`, or a legacy in-repo `whisper_models/` that already has downloads) |
| `LRC_SYNC_CACHE_DIR` | transcription and vocals cache directory (default `cache_audio/` next to the code) |
| `LRC_SYNC_NO_CACHE` | set to any value to disable the transcription cache |
| `LRC_SYNC_CPU_THREADS` | CTranslate2 threads (default: physical-core estimate, clamped to 4–16) |
| `LRC_SYNC_NO_WARMUP` | skip the startup model warm-up |
| `LRC_SYNC_WARMUP_MODEL` | model to warm up (default `large-v3-turbo`) |

### Character-level vs line-level output

Character-level sync (`words.json` + `output_sync.json`) is on by default. Turn
it off when you only need the `.lrc`:

- Web UI: **Character-level sync** checkbox
- API: `character_level=false` on `POST /api/jobs` (the job then answers 404 on
  `/api/jobs/{id}/words` and `/sync`)
- CLI: `--line-level`

The web UI also has a **Fast preset** checkbox (API: `fast=true`) that sends
`beam_size=1, best_of=1` for a quicker, slightly less accurate run.

### Check an LRCLIB entry

```bash
python check_publish.py --artist "Artist" --track "Song" --duration 215
```

## API

- `POST /api/jobs` — start an alignment job (file or YouTube URL), returns `{"job_id"}`; accepts optional `method` (`stable-ts`/`whisper`) and `character_level` (`true`/`false`) fields
- `GET /api/jobs/{id}` — poll `{stage, percent, message, lrc, error}`
- `POST /api/publish` — publish LRC to LRCLIB
- `GET /api/lrcred` — fetch synced lyrics by ISRC or lrc.red URL
- `GET /api/lrcred/search?q=...&after=...` — search lrc.red; `after` is the previous response's `next` cursor
- `GET /api/openlyrics?title=...&artist=...&isrc=...` — fetch synced lyrics from the Open Lyrics servers
- `GET /api/paxsenix?id=...` — fetch synced lyrics from Paxsenix by Apple Music ID
- Legacy: `POST /api/align`, `POST /api/youtube`

## Accurate mode

`--accurate` (web UI: **Accurate mode** under Advanced) times every line three
ways and uses the middle start time: your chosen model, `base` (`small` if you
chose `base`), and Meta's MMS forced aligner. On the 10 songs below it raised
the lines within 1s from 90% to 92% of all 456 lines, for about 40 extra
seconds per song on 4 CPU cores. The combination was picked on those songs, so
expect a bit less on others.

The first use downloads the MMS model (about 360 MB,
[Mes51/potlyrics-align](https://huggingface.co/Mes51/potlyrics-align)). **Its
license is CC-BY-NC 4.0: non-commercial use only.** Japanese and Chinese lyrics
also need `pip install -r requirements-accurate.txt`.

Line times come from the combined result. Character times move with their line;
`words.json` shows the moved words too.

## Accuracy benchmark

The default setup (`large-v3-turbo`, align first) was picked in December 2026 on
10 songs (Japanese, English and one Spanish) against LRCLIB, on 4 CPU cores,
one run each. A line counts as correct within 1s after one constant offset per
song.

| setup | mean | median | worst song | seconds per song |
|---|---|---|---|---|
| `medium`, transcribe (old default) | 80.8% | 82.5% | 56.7% | 139 |
| `large-v3-turbo`, transcribe | 84.1% | 87.5% | 67.3% | 74 |
| `medium`, align first | 85.8% | 86.2% | 68.9% | 78 |
| **`large-v3-turbo`, align first** | **87.7%** | **88.3%** | **77.4%** | 92 |

The setup was chosen on these songs, so expect somewhat less on others.

### Earlier 30-track benchmark

The matcher defaults below come from October 2026, before `align()` was used.
It mixes Japanese and English: 15 tuning tracks (752 lines) and 15 held-out
tracks (726 lines, all different songs). Audio is the official YouTube video;
input lyrics are LRCLIB's own `plainLyrics`; ground truth is LRCLIB
`syncedLyrics`.

The selected global matcher config is `similarity_mode=bigram`,
`interpolate_fallback=True`, `accept_threshold=0.4`, `window_pad=12`.
Stable-ts medium scores 73.1% on the tuning batch and 64.9% on the held-out
batch; whisper medium scores 70.2% and 60.9%. Full per-track results:
[docs/benchmark-v2.md](docs/benchmark-v2.md).

### Matching parameters (`medium`, expanded 30-track corpus)

Defaults were retuned in October 2026 on a 15-track ja/en tuning batch
(10 Japanese + 5 English, 752 lines) and validated on a disjoint 15-track
ja/en batch (726 lines). With stable-ts medium the selected config scored
**73.1%** on the tuning batch and **64.9%** on the held-out batch.

| parameter | best | worst | spread |
|---|---|---|---|
| `similarity_mode` | **`bigram` 73.1%** | `sets` 56.1% | **17.0** |
| `accept_threshold` | **0.4 → 73.1%** | 0.1 → 64.9% | 8.3 |
| `window_pad` (internal) | 12 → 73.1% | 5/8 → 68.6% | 4.5 |
| `interpolate_fallback` | on → 73.1% | off → 72.7% | 0.4 |

These numbers predate the December 2026 matcher fixes (repeated lines, long
intros, estimated lines) and have not been re-measured since.

Character-bigram F1 still dominates everything else combined. On the mixed
corpus a higher threshold helps: low-confidence English matches are worse than
interpolating between neighbours, so 0.4 wins by preventing weak matches from
being accepted.

### Expanded ja/en tuning (30 tracks)

Tuning batch: 752 lines (10 ja + 5 en). Held-out comparison batch: 726 lines
(10 ja + 5 en, all different tracks).

| method | tuning ≤1s | held-out ≤1s | held-out ja | held-out en |
|---|---|---|---|---|
| **`stable-ts`** | **73.14%** | **64.88%** | **69.89%** | **57.39%** |
| `whisper` | 70.21% | 60.88% | 68.97% | 48.80% |

`stable-ts` wins on the held-out batch and is clearly better on English
(+8.6 points). The tuning gain generalizes: +9.2 points on the tuning batch,
+7.4 on the held-out batch. The held-out set was not curated after scoring;
three tracks (FantasticYouth English version, Bruno Mars' *Uptown Funk*, Adele's
*Rolling in the Deep*) remain reference/version mismatches and pull the English
average down. Full per-track breakdown: [docs/benchmark-v2.md](docs/benchmark-v2.md).

### Caveats

- **LRCLIB is machine-generated, not human-verified.** Scoring against it partly
  means reproducing another model's errors. Some lines sit where our transcript
  says while LRCLIB says otherwise — a reference-side error no aligner can fix.
- **Music-video audio vs the studio master.** Offset removal absorbs a constant
  shift but not a different edit. Expect problems on short versions, live
  recordings, or creditless openings; a few English tracks in this corpus are
  known version mismatches.
- **English is harder than Japanese.** Held-out accuracy is 57.4% for English
  vs 69.9% for Japanese with stable-ts medium. English transcripts and LRCLIB
  references diverge more, especially on live/lyric-video uploads.
- Roughly 24% of lines in a wider run had their text absent from the Whisper
  transcript entirely, which no matching change can recover.
- `test/test_match_invariants.py` covers line-count parity, monotonicity, order
  preservation and the ramp regression without needing a golden LRC file.
- `--separate-vocals` (Demucs) is **not** recommended as a default: it can
  delete words it mistakes for instruments, at ~200s of CPU per track.

## How it works

1. YouTube URL? Download audio-only via yt-dlp
2. Audio converted to 16kHz mono WAV via ffmpeg
3. faster-whisper transcribes with word-level timestamps (VAD off — it deletes sung vocals)
4. Fuzzy matcher aligns lyric lines to word timestamps (CJK-aware)
5. Post-processing: offset adjustment + merging + monotonic timestamps
6. Output as standard LRC format

## Tests

```bash
pip install pytest httpx
pytest
```

## Supported Audio Formats

MP3, WAV, FLAC, M4A, OGG, and anything ffmpeg supports.

## License

MIT
