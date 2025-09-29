# Transcripterize

A professional CLI tool for video transcription and subtitle generation using WhisperX.

## Features

- Process single video/audio files or entire directories
- Multiple output formats: SRT, TXT, or enhanced "final" SRT with sentence-length timing
- Beautiful progress bars and status indicators
- Support for multiple video formats (.mp4, .mov, .avi, .mkv, .webm, .m4v)
- Support for audio formats (.mp3, .wav, .aac, .m4a, .flac)

## Installation

### Requirements
- Python 3.8+
- ffmpeg: `brew install ffmpeg`
- whisperx: `pip install whisperx`

### Install with pipx (recommended)
```bash
pipx install git+https://github.com/timricchuiti/transcripterize.git
```

### Install from source
```bash
git clone https://github.com/timricchuiti/transcripterize.git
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

Use different model size:
```bash
transcripterize video.mp4 -m large -v
```

## Options

```
positional arguments:
  input                 Input video/audio file or directory

optional arguments:
  -h, --help            show this help message and exit
  -f, --format FORMAT   Output format(s): srt, txt, final (comma-separated, default: final)
  -o, --output-dir DIR  Output directory (default: current directory)
  -m, --model MODEL     WhisperX model size: tiny, base, small, medium, large (default: medium)
  -r, --recursive       Process directories recursively
  -v, --verbose         Show detailed output and errors
```

## Output Formats

- **srt**: Raw subtitle file from WhisperX with default timing
- **txt**: Plain text formatted in paragraphs
- **final**: Enhanced SRT with sentence-length timing chunks (ideal for precise subtitle work)

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.