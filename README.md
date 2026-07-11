# Transcripterize

A professional CLI tool for video transcription and subtitle generation. Runs on **mlx-whisper** (Apple Silicon GPU — fast, default) or **WhisperX** (CPU on Mac; adds word-level alignment + speaker diarization).

## Features

- Process single video/audio files or entire directories
- Multiple output formats: SRT, TXT, or enhanced "final" SRT with sentence-length timing
- Beautiful progress bars and status indicators
- Support for multiple video formats (.mp4, .mov, .avi, .mkv, .webm, .m4v)
- Support for audio formats (.mp3, .wav, .aac, .m4a, .flac)

## Installation

### Requirements
- ffmpeg: `brew install ffmpeg`
- At least one transcription engine:
  - **mlx-whisper** (default; runs on the Apple Silicon GPU):
    `pipx install mlx-whisper --python python3.12`
  - **whisperx** (alternative; CPU on Mac; word-align + diarization):
    `pipx install whisperx --python python3.12`
    ⚠️ whisperx supports **Python 3.10–3.13 only — never 3.14**. Pin it to 3.12 or 3.13.

The transcripterize wrapper itself is just `rich` + stdlib (any Python 3.8+); it calls the
engines as separate CLIs, so each engine can live in its own pinned-Python pipx venv.

### Install from source
```bash
cd transcripterize
pipx install .
```

## Usage

Process a single file:
```bash
transcripterize video.mp4
```

Process a directory:
```bash
transcripterize ~/Videos/ -f final
```

Multiple output formats:
```bash
transcripterize video.mp4 -f srt,txt,final -o ~/Desktop
```

Choose the engine / model:
```bash
transcripterize video.mp4               # default: mlx-whisper, large-v3, on the GPU
transcripterize video.mp4 -m medium     # smaller/faster model
transcripterize video.mp4 -e whisperx   # use whisperx instead (CPU; diarization/word-align)
```

## Options

```
positional arguments:
  input                 Input video/audio file or directory

optional arguments:
  -h, --help            show this help message and exit
  -f, --format FORMAT   Output format(s): final, srt, txt (comma-separated, default: final)
  -o, --output-dir DIR  Output directory (default: current directory)
  -n, --output-name NAME  Output name: a stem (`-n lecture01` -> lecture01.srt) or, with a
                        single format, an exact filename. Single-file input only.
  -m, --model MODEL     Model size: tiny, base, small, medium, large (default: large = large-v3 on mlx)
  -e, --engine ENGINE   Transcription engine: mlx (default, Apple Silicon GPU) or whisperx (CPU)
  -r, --recursive       Process directories recursively
  -v, --verbose         Show detailed output and errors
```

## Output Formats & Naming (v1.1)

The old `_final` suffix is gone — the polished SRT gets the clean name:

- **final** → `<stem>.srt` — enhanced SRT with sentence-length timing chunks (the default)
- **srt** → `<stem>.raw.srt` — raw engine output, explicitly marked
- **txt** → `<stem>.txt` — plain text in paragraphs

Use `-n` to rename: `transcripterize video.mp4 -n lecture01` → `lecture01.srt`.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.