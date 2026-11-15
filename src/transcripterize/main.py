"""Transcripterize — transcribe video/audio into subtitles.

v1.1 layout: plain module-level functions (the old SubtitleProcessor class held no
state), one output-naming resolver all formats flow through, raw engine SRT treated
as a true intermediate, and temp cleanup in a single `finally`.

Output naming (v1.1 — the `_final` suffix is GONE):
    final  ->  <stem>.srt        (the polished SRT gets the clean name)
    srt    ->  <stem>.raw.srt    (raw engine output, explicitly marked)
    txt    ->  <stem>.txt
    -n/--output-name overrides the stem (or, with a single format and a matching
    extension, names the output file exactly).
"""

import argparse
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from rich.console import Console
    from rich.panel import Panel
except ImportError:
    print("Error: 'rich' library not found. Please install it with: pip install rich")
    sys.exit(1)

console = Console()

VIDEO_FORMATS = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v'}
AUDIO_FORMATS = {'.mp3', '.wav', '.aac', '.m4a', '.flac'}
MEDIA_FORMATS = VIDEO_FORMATS | AUDIO_FORMATS

# output format -> file extension. THE naming policy lives here and in
# resolve_outputs() — nowhere else.
FORMAT_EXT = {'final': '.srt', 'srt': '.raw.srt', 'txt': '.txt'}

# transcription engine -> (CLI command, install hint)
ENGINE_CLI = {
    'mlx': ('mlx_whisper',
            'pipx install mlx-whisper --python python3.12   (Apple Silicon GPU)'),
    'whisperx': ('whisperx',
                 'pipx install whisperx --python python3.12   (Python 3.10-3.13 ONLY, never 3.14)'),
}

# whisper model size -> MLX community repo (mlx engine). 'large' -> large-v3.
MLX_MODELS = {
    'tiny': 'mlx-community/whisper-tiny-mlx',
    'base': 'mlx-community/whisper-base-mlx',
    'small': 'mlx-community/whisper-small-mlx',
    'medium': 'mlx-community/whisper-medium-mlx',
    'large': 'mlx-community/whisper-large-v3-mlx',
}

# characters allowed to survive stem sanitization; everything else becomes '_'.
# NOTE: '.' is deliberately excluded - mlx_whisper builds its output filename
# with Path.with_suffix(), so any dot in the stem makes it truncate the name
# (e.g. 'calc..._716_temp' -> 'calc...srt') and the wrapper then can't find it.
_SAFE_STEM_RE = re.compile(r'[^A-Za-z0-9_-]')
_TIMESTAMP_RE = re.compile(r'(\d{2}:\d{2}:\d{2}),(\d{3}) --> (\d{2}:\d{2}:\d{2}),(\d{3})')


def command_exists(command: str) -> bool:
    return shutil.which(command) is not None


def check_dependencies(engine: str) -> bool:
    """Check that ffmpeg and the chosen engine CLI are on PATH."""
    engine_cmd, engine_hint = ENGINE_CLI[engine]
    missing = [dep for dep in ('ffmpeg', engine_cmd) if not command_exists(dep)]
    if missing:
        console.print(f"[red]Error: Missing dependencies: {', '.join(missing)}[/red]")
        if 'ffmpeg' in missing:
            console.print("[yellow]Install ffmpeg: brew install ffmpeg[/yellow]")
        if engine_cmd in missing:
            console.print(f"[yellow]Install the {engine} engine: {engine_hint}[/yellow]")
        return False
    return True


def sanitize_stem(stem: str) -> str:
    """Return an ASCII-safe, dot-free version of a filename stem for temp files.

    The engine CLIs choke on stems containing emoji, fullwidth punctuation
    (？ ：), curly quotes, '#', and especially '.' (see note above). We
    transcribe from a sanitized temp name and write the outputs back under
    the original stem, so callers never need to pre-rename files themselves.
    """
    ascii_stem = unicodedata.normalize('NFKD', stem).encode('ascii', 'ignore').decode('ascii')
    ascii_stem = _SAFE_STEM_RE.sub('_', ascii_stem)
    ascii_stem = re.sub(r'_+', '_', ascii_stem).strip('_-')
    return ascii_stem or 'transcribe_temp'


def iter_srt_text_lines(lines) -> "list[str]":
    """The caption TEXT lines of an SRT — indices, timestamps, and blanks skipped.
    (The one shared definition of 'what is a subtitle text line'.)"""
    return [s for s in (raw.strip() for raw in lines)
            if s and not s.isdigit() and '-->' not in s]


def detect_hallucination_loop(srt_path: Path) -> Optional[str]:
    """Detect a Whisper hallucination loop in an SRT (one phrase repeated en masse).

    mlx-whisper has no VAD, so long music/silence stretches can make it repeat
    the last phrase indefinitely ("I think that's a big part of it." x400).
    Returns a short human-readable description if the file looks looped,
    otherwise None. Thresholds are deliberately conservative: a handful of
    genuine repeated phrases in normal speech will NOT trigger this.
    """
    try:
        with open(srt_path, 'r', encoding='utf-8') as f:
            raw_lines = iter_srt_text_lines(f)
    except OSError:
        return None
    lines = []          # substantive lines (>= 12 chars) — the original heuristic
    all_lines = []      # every non-empty line, incl. short interjections
    for s in raw_lines:
        norm = re.sub(r'[^a-z0-9 ]', '', s.lower())
        norm = ' '.join(norm.split())
        if not norm:
            continue
        all_lines.append(norm)
        if len(norm) >= 12:  # ignore short interjections ("yeah", "mhm")
            lines.append(norm)

    # Short-line loop check FIRST: a hallucination loop can itself be a short
    # interjection ("Yeah. Yeah." x1400), which the >=12-char filter would hide.
    # Genuine speech never repeats one short line hundreds of times, so a high
    # absolute count + dominant share of ALL lines is safe to flag.
    if len(all_lines) >= 30:
        top_any, top_any_n = Counter(all_lines).most_common(1)[0]
        if top_any_n >= 50 and top_any_n / len(all_lines) >= 0.30:
            return (f'"{top_any[:60]}" repeats {top_any_n}x '
                    f'({top_any_n / len(all_lines):.0%} of all lines)')

    if len(lines) < 30:
        return None  # too little text to judge reliably

    counts = Counter(lines)
    top_line, top_n = counts.most_common(1)[0]
    share = top_n / len(lines)
    unique_ratio = len(counts) / len(lines)

    # Either one line dominates, or the file is mostly duplicate lines
    if (top_n >= 10 and share >= 0.15) or (len(lines) >= 40 and unique_ratio <= 0.5):
        return f'"{top_line[:60]}" repeats {top_n}x ({share:.0%} of substantive lines)'
    return None


def discover_files(input_path: str, recursive: bool = False) -> List[Path]:
    """Discover video/audio files from input path (ONE tree walk, filtered by suffix)."""
    path = Path(input_path)
    if path.is_file():
        if path.suffix.lower() in MEDIA_FORMATS:
            return [path]
        console.print(f"[red]Error: Unsupported file format: {path.suffix}[/red]")
        return []
    if path.is_dir():
        walk = path.rglob('*') if recursive else path.glob('*')
        return sorted(p for p in walk
                      if p.is_file() and p.suffix.lower() in MEDIA_FORMATS)
    console.print(f"[red]Error: Path does not exist: {input_path}[/red]")
    return []


def extract_audio(video_path: Path, output_path: Path) -> bool:
    """Extract the audio stream from a video (stream copy, no re-encode)."""
    result = subprocess.run(
        ['ffmpeg', '-i', str(video_path), '-vn', '-acodec', 'copy', '-y',
         '-loglevel', 'error', str(output_path)],
        capture_output=True, text=True)
    return result.returncode == 0


def prepare_input(file_path: Path, output_dir: Path) -> Tuple[Optional[Path], List[Path]]:
    """Resolve the audio file the engine will read + any temp files created.

    Video -> extract audio to a sanitized temp name. Audio with an unsafe stem ->
    sanitized temp copy. Clean audio -> used as-is. Returns (audio_path, temps);
    audio_path is None when extraction fails. Callers clean `temps` in a finally.
    """
    safe_stem = sanitize_stem(file_path.stem)
    if file_path.suffix.lower() in VIDEO_FORMATS:
        console.print("  🎬 Extracting audio...")
        temp_audio = output_dir / f"{safe_stem}_temp.aac"
        if not extract_audio(file_path, temp_audio):
            return None, [temp_audio]
        return temp_audio, [temp_audio]
    if safe_stem != file_path.stem:
        console.print(f"  🔤 Filename needs sanitizing; using temp name '{safe_stem}'")
        temp_copy = output_dir / f"{safe_stem}_temp{file_path.suffix.lower()}"
        shutil.copy2(file_path, temp_copy)
        return temp_copy, [temp_copy]
    return file_path, []


def transcribe_audio(audio_path: Path, output_dir: Path, model: str,
                     engine: str = 'mlx') -> Optional[Path]:
    """Transcribe audio with the selected engine, producing a raw .srt.

    engine='mlx'      -> mlx-whisper (runs on the Apple Silicon GPU via MLX; fast)
    engine='whisperx' -> whisperx CLI (CPU-only on Mac; adds word-align + diarization)

    Either way the raw .srt is handed to the same downstream formatter, so the
    'final'/'txt' output is identical in structure regardless of engine.
    """
    srt_path = output_dir / f"{audio_path.stem}.srt"
    if engine == 'mlx':
        cmd = [
            'mlx_whisper', str(audio_path),
            '--model', MLX_MODELS.get(model, MLX_MODELS['medium']),
            '--output-dir', str(output_dir),
            '--output-name', audio_path.stem,
            '--output-format', 'srt',
            # word timestamps give whisperx-like fine caption segmentation
            '--word-timestamps', 'True',
            '--max-line-width', '42',
        ]
    else:  # whisperx (CPU on Apple Silicon)
        cmd = [
            'whisperx', str(audio_path),
            '--model', model,
            '--output_dir', str(output_dir),
            '--output_format', 'srt',
            '--max_line_width', '42',
            '--compute_type', 'float32',
        ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0 and srt_path.exists():
        return srt_path
    # Surface the real engine error instead of failing silently
    for line in (result.stderr or result.stdout or '').strip().split('\n')[-3:]:
        if line.strip():
            console.print(f"  [red]{engine}: {line.strip()[:200]}[/red]")
    if result.returncode == 0 and not srt_path.exists():
        console.print(f"  [red]{engine} exited OK but expected output missing: {srt_path.name}[/red]")
    return None


def transcribe_with_fallback(audio_path: Path, output_dir: Path, model: str,
                             engine: str, fallback: bool) -> Optional[Path]:
    """Transcribe; if mlx output looks like a hallucination loop, retry on whisperx."""
    raw_srt = transcribe_audio(audio_path, output_dir, model, engine)
    if not raw_srt or engine != 'mlx' or not fallback:
        return raw_srt
    loop_info = detect_hallucination_loop(raw_srt)
    if not loop_info:
        return raw_srt
    if not command_exists('whisperx'):
        console.print(f"  ⚠️  mlx output looks looped ({loop_info}) "
                      "but whisperx isn't installed - keeping mlx output")
        return raw_srt
    console.print(f"  ⚠️  mlx output looks looped: {loop_info}")
    console.print("  🔁 Re-running with whisperx (VAD)...")
    raw_srt.unlink()
    raw_srt = transcribe_audio(audio_path, output_dir, model, 'whisperx')
    if not raw_srt:
        return None
    still_looped = detect_hallucination_loop(raw_srt)
    if still_looped:
        console.print(f"  ⚠️  whisperx output still repetitive ({still_looped}) "
                      "- keeping it; review manually")
    else:
        console.print("  ✅ whisperx fallback produced a clean transcript")
    return raw_srt


def resolve_outputs(formats: List[str], stem: str, output_dir: Path,
                    output_name: Optional[str] = None) -> Dict[str, Path]:
    """THE output-naming policy: every format's path is decided here, nowhere else.

    Default: <stem> + FORMAT_EXT[fmt]  (final -> .srt, srt -> .raw.srt, txt -> .txt).
    -n/--output-name NAME:
      - single format requested AND NAME already ends with that format's extension
        -> the output is exactly NAME;
      - otherwise NAME (minus any .srt/.txt it carries) replaces the stem.
    """
    if output_name:
        name = output_name
        if len(formats) == 1 and name.lower().endswith(FORMAT_EXT[formats[0]]):
            return {formats[0]: output_dir / name}
        for ext in ('.raw.srt', '.srt', '.txt'):
            if name.lower().endswith(ext):
                name = name[:-len(ext)]
                break
        stem = name
    return {fmt: output_dir / f"{stem}{FORMAT_EXT[fmt]}" for fmt in formats}


def convert_srt_to_txt(srt_lines: List[str], txt_path: Path) -> bool:
    """Write the SRT's text as paragraphs (new paragraph after sentence-enders)."""
    try:
        paragraphs, current = [], []
        for line in iter_srt_text_lines(srt_lines):
            current.append(line)
            if line.endswith(('.', '!', '?')) and len(current) >= 2:
                paragraphs.append(' '.join(current))
                current = []
        if current:
            paragraphs.append(' '.join(current))
        txt_path.write_text('\n\n'.join(paragraphs), encoding='utf-8')
        return True
    except OSError as e:
        console.print(f"[red]TXT conversion failed: {e}[/red]")
        return False


def create_final_srt(srt_lines: List[str], output_srt: Path) -> bool:
    """Re-chunk an SRT into sentence-length timing blocks (the polished format)."""

    def parse_time(timestamp):
        return datetime.strptime(timestamp, "%H:%M:%S.%f")

    def format_time(time_obj):
        return time_obj.strftime("%H:%M:%S.%f")[:-3]

    entries: List[str] = []
    index = 1

    def flush(buffered: List[str], start: str, end: str):
        """Emit the buffered text lines, splitting the block's time evenly."""
        nonlocal index
        if not (buffered and start and end):
            return
        if len(buffered) > 1:
            start_dt, end_dt = parse_time(start), parse_time(end)
            per_line = (end_dt - start_dt) / len(buffered)
            for i, text in enumerate(buffered):
                sub_start = start_dt + per_line * i
                entries.append(f"{index}\n{format_time(sub_start)} --> "
                               f"{format_time(sub_start + per_line)}\n{text}\n")
                index += 1
        else:
            entries.append(f"{index}\n{start} --> {end}\n{buffered[0]}\n")
            index += 1

    try:
        buffered: List[str] = []
        start_time = end_time = None
        for raw in srt_lines:
            line = raw.strip()
            m = _TIMESTAMP_RE.match(line)
            if m:
                flush(buffered, start_time, end_time)
                buffered = []
                start_time = f"{m.group(1)}.{m.group(2)}"
                end_time = f"{m.group(3)}.{m.group(4)}"
            elif line and not line.isdigit():
                buffered.append(line)
        flush(buffered, start_time, end_time)

        output_srt.write_text('\n'.join(entries), encoding='utf-8')
        return True
    except (OSError, ValueError) as e:
        console.print(f"[red]Final SRT creation failed: {e}[/red]")
        return False


def process_file(file_path: Path, output_dir: Path, outputs: Dict[str, Path],
                 model: str, engine: str = 'mlx', fallback: bool = True) -> dict:
    """Transcribe one file and write every requested output format."""
    results = {'success': False, 'outputs': [], 'errors': []}
    start_time = time.time()
    temps: List[Path] = []

    try:
        audio_file, temps = prepare_input(file_path, output_dir)
        if audio_file is None:
            results['errors'].append("Audio extraction failed")
            console.print("  ❌ Failed: Audio extraction")
            return results

        console.print("  🎤 Transcribing...")
        raw_srt = transcribe_with_fallback(audio_file, output_dir, model, engine, fallback)
        if not raw_srt:
            results['errors'].append("Transcription failed")
            console.print("  ❌ Failed: Transcription")
            return results
        # the raw engine SRT is a private intermediate: every requested format
        # (including 'srt') is a copy/transform to its resolved path, and the
        # intermediate is always cleaned in the finally below.
        if raw_srt not in temps and raw_srt not in outputs.values():
            temps.append(raw_srt)

        console.print("  📝 Generating output formats...")
        srt_lines = raw_srt.read_text(encoding='utf-8').splitlines()  # read ONCE
        for fmt, out_path in outputs.items():
            if fmt == 'srt':
                shutil.copy2(raw_srt, out_path)
                results['outputs'].append(str(out_path))
            elif fmt == 'txt':
                if convert_srt_to_txt(srt_lines, out_path):
                    results['outputs'].append(str(out_path))
                else:
                    results['errors'].append("TXT conversion failed")
            elif fmt == 'final':
                if create_final_srt(srt_lines, out_path):
                    results['outputs'].append(str(out_path))
                else:
                    results['errors'].append("Final SRT creation failed")

        results['success'] = len(results['outputs']) > 0
        elapsed = int(time.time() - start_time)
        minutes, seconds = divmod(elapsed, 60)
        console.print(f"  ✅ Completed in "
                      f"{f'{minutes}m {seconds}s' if minutes else f'{seconds}s'}")

    except Exception as e:  # top-level guard: report, never crash the batch
        results['errors'].append(f"Unexpected error: {e}")
        console.print(f"  ❌ Failed: {e}")
    finally:
        for t in temps:
            t.unlink(missing_ok=True)

    return results


def run(args) -> bool:
    """Orchestrate: validate -> discover -> per-file process -> summarize."""
    if not check_dependencies(args.engine):
        return False

    formats = [f for f in (s.strip() for s in args.format.split(',')) if f in FORMAT_EXT]
    if not formats:
        console.print("[red]No valid output formats specified![/red]")
        return False

    files = discover_files(args.input, args.recursive)
    if not files:
        console.print("[red]No supported files found![/red]")
        return False

    if args.output_name and len(files) > 1:
        console.print("[red]-n/--output-name only makes sense with a single input file "
                      f"(found {len(files)})[/red]")
        return False

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(Panel.fit(
        f"[bold cyan]Transcripterize[/bold cyan]\n\n"
        f"Files to process: {len(files)}\n"
        f"Output formats: {', '.join(formats)}\n"
        f"Engine: {args.engine}\n"
        f"Model: {args.model}\n"
        f"Output directory: {output_dir}"))

    successful = failed = 0
    all_outputs = []
    for idx, file_path in enumerate(files, 1):
        if idx > 1:
            console.print()
        console.print(f"[cyan]File {idx}/{len(files)}: {file_path.name}[/cyan]")

        outputs = resolve_outputs(formats, file_path.stem, output_dir, args.output_name)
        result = process_file(file_path, output_dir, outputs, args.model,
                              engine=args.engine, fallback=not args.no_fallback)
        if result['success']:
            successful += 1
            all_outputs.extend(result['outputs'])
        else:
            failed += 1
            if args.verbose:
                for error in result['errors']:
                    console.print(f"  [red]Error: {error}[/red]")

    console.print(Panel.fit(
        f"[bold green]Processing Complete![/bold green]\n\n"
        f"Successfully processed: {successful}\n"
        f"Failed: {failed}\n"
        f"Output files created: {len(all_outputs)}\n"
        f"Location: {output_dir}"))
    if args.verbose and all_outputs:
        console.print("\n[cyan]Generated files:[/cyan]")
        for output in all_outputs:
            console.print(f"  • {output}")

    return successful > 0


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe video/audio into subtitles. With no flags it uses the "
                    "recommended setup on Apple Silicon: the mlx engine running large-v3 "
                    "on the GPU, writing a polished SRT.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Recommended usage:
  Just run `transcripterize FILE` (or a DIRECTORY; add -r to recurse). That defaults to the
  mlx engine + large-v3 on the Apple Silicon GPU and emits a polished SRT named
  <input-stem>.srt, which is what you want for captions.

Output naming (v1.1 — the old '_final' suffix is gone):
  final   <stem>.srt       polished, sentence-chunked SRT (default format)
  srt     <stem>.raw.srt   raw engine output, explicitly marked
  txt     <stem>.txt       plain text paragraphs
  -n NAME renames: `-n mycaptions` -> mycaptions.srt; with a single format you can give
  the exact filename (`-f final -n episode1.srt` -> episode1.srt). Single-file input only.

Engine guidance (-e):
  mlx       (default) GPU-accelerated via Apple MLX; fast. Use it for everything normally.
  whisperx  CPU-only on Mac (much slower). Choose it ONLY when you need speaker diarization
            or word-level alignment.

Built-in safeguards (no flags needed):
  - Unsafe filenames (emoji, ？：, curly quotes, #, etc.) are handled automatically via a
    sanitized temp copy; outputs still use the original name. No need to pre-rename files.
  - Loop guard: mlx has no VAD, so music/quiet stretches can collapse into a hallucination
    loop ("I think that's a big part of it." x400). Output is checked automatically and,
    if looped, transcription re-runs on whisperx. Disable with --no-fallback.

Examples:
  %(prog)s video.mp4                     # recommended: mlx + large-v3 -> video.srt
  %(prog)s ~/Videos/ -r                  # transcribe a whole folder, recursively
  %(prog)s video.mp4 -m medium           # smaller/faster model
  %(prog)s video.mp4 -n lecture01        # -> lecture01.srt
  %(prog)s video.mp4 -f srt,txt          # raw SRT (video.raw.srt) + paragraphs (video.txt)
  %(prog)s video.mp4 -e whisperx         # use whisperx (for diarization / word-align)

Supported input:
  video  .mp4 .mov .avi .mkv .webm .m4v      audio  .mp3 .wav .aac .m4a .flac
        """)

    parser.add_argument('input',
                        help='Input video/audio file or directory')
    parser.add_argument('-f', '--format',
                        default='final',
                        help='Output format(s): final, srt, txt (comma-separated, default: final)')
    parser.add_argument('-o', '--output-dir',
                        default='.',
                        help='Output directory (default: current directory)')
    parser.add_argument('-n', '--output-name',
                        default=None,
                        help='Output name: a stem (`-n lecture01` -> lecture01.srt) or, with a '
                             'single format, an exact filename. Single-file input only.')
    parser.add_argument('-m', '--model',
                        default='large',
                        choices=['tiny', 'base', 'small', 'medium', 'large'],
                        help='Model size (default: large = large-v3 on mlx). Use -m medium for max speed.')
    parser.add_argument('-e', '--engine',
                        default='mlx',
                        choices=['mlx', 'whisperx'],
                        help='Transcription engine: mlx (Apple Silicon GPU, fast, default) '
                             'or whisperx (CPU on Mac; adds word-align/diarization)')
    parser.add_argument('--no-fallback',
                        action='store_true',
                        help="Don't auto-rerun with whisperx when mlx output looks like a hallucination loop")
    parser.add_argument('-r', '--recursive',
                        action='store_true',
                        help='Process directories recursively')
    parser.add_argument('-v', '--verbose',
                        action='store_true',
                        help='Show detailed output and errors')

    args = parser.parse_args()
    sys.exit(0 if run(args) else 1)


if __name__ == '__main__':
    main()
