"""
Transcripterize - A professional tool for video transcription and subtitle generation
"""

import argparse
import os
import shutil
import sys
import subprocess
import json
import re
import time
import unicodedata
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

try:
    from rich.console import Console
    from rich.progress import Progress, TaskID, SpinnerColumn, TextColumn, BarColumn, TimeRemainingColumn
    from rich.panel import Panel
    from rich.text import Text
    from rich.live import Live
    from rich.table import Table
    from rich import print as rprint
except ImportError:
    print("Error: 'rich' library not found. Please install it with: pip install rich")
    sys.exit(1)

console = Console()

class SubtitleProcessor:
    """Main class for processing video files and generating subtitles"""
    
    SUPPORTED_VIDEO_FORMATS = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v'}
    SUPPORTED_AUDIO_FORMATS = {'.mp3', '.wav', '.aac', '.m4a', '.flac'}
    
    def __init__(self):
        self.console = Console()
        
    # transcription engine -> (CLI command, install hint)
    ENGINE_CLI = {
        'mlx': ('mlx_whisper',
                'pipx install mlx-whisper --python python3.12   (Apple Silicon GPU)'),
        'whisperx': ('whisperx',
                     'pipx install whisperx --python python3.12   (Python 3.10-3.13 ONLY, never 3.14)'),
    }

    def check_dependencies(self, engine: str = 'mlx') -> bool:
        """Check if required external tools are available for the chosen engine"""
        engine_cmd, engine_hint = self.ENGINE_CLI[engine]
        dependencies = ['ffmpeg', 'ffprobe', engine_cmd]
        missing = [dep for dep in dependencies if not self._command_exists(dep)]

        if missing:
            self.console.print(f"[red]Error: Missing dependencies: {', '.join(missing)}[/red]")
            if 'ffmpeg' in missing or 'ffprobe' in missing:
                self.console.print("[yellow]Install ffmpeg: brew install ffmpeg[/yellow]")
            if engine_cmd in missing:
                self.console.print(f"[yellow]Install the {engine} engine: {engine_hint}[/yellow]")
            return False

        return True
    
    def _command_exists(self, command: str) -> bool:
        """Check if a command exists in PATH"""
        try:
            subprocess.run(['which', command], capture_output=True, check=True)
            return True
        except subprocess.CalledProcessError:
            return False
    
    def get_media_duration(self, file_path: Path) -> Optional[float]:
        """Get duration of media file in seconds using ffprobe"""
        try:
            cmd = [
                'ffprobe', '-v', 'error',
                '-show_entries', 'format=duration',
                '-of', 'json',
                str(file_path)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                data = json.loads(result.stdout)
                duration = float(data.get('format', {}).get('duration', 0))
                return duration if duration > 0 else None
            return None
        except Exception:
            return None
    
    # characters allowed to survive stem sanitization; everything else becomes '_'.
    # NOTE: '.' is deliberately excluded - mlx_whisper builds its output filename
    # with Path.with_suffix(), so any dot in the stem makes it truncate the name
    # (e.g. 'calc..._716_temp' -> 'calc...srt') and the wrapper then can't find it.
    _SAFE_STEM_RE = re.compile(r'[^A-Za-z0-9_-]')

    def sanitize_stem(self, stem: str) -> str:
        """Return an ASCII-safe, dot-free version of a filename stem for temp files.

        The engine CLIs choke on stems containing emoji, fullwidth punctuation
        (？ ：), curly quotes, '#', and especially '.' (see note above). We
        transcribe from a sanitized temp name and write the outputs back under
        the original stem, so callers never need to pre-rename files themselves.
        """
        ascii_stem = unicodedata.normalize('NFKD', stem).encode('ascii', 'ignore').decode('ascii')
        ascii_stem = self._SAFE_STEM_RE.sub('_', ascii_stem)
        ascii_stem = re.sub(r'_+', '_', ascii_stem).strip('_-')
        return ascii_stem or 'transcribe_temp'

    def detect_hallucination_loop(self, srt_path: Path) -> Optional[str]:
        """Detect a Whisper hallucination loop in an SRT (one phrase repeated en masse).

        mlx-whisper has no VAD, so long music/silence stretches can make it repeat
        the last phrase indefinitely ("I think that's a big part of it." x400).
        Returns a short human-readable description if the file looks looped,
        otherwise None. Thresholds are deliberately conservative: a handful of
        genuine repeated phrases in normal speech will NOT trigger this.
        """
        try:
            lines = []
            with open(srt_path, 'r', encoding='utf-8') as f:
                for raw in f:
                    s = raw.strip()
                    if not s or s.isdigit() or '-->' in s:
                        continue
                    # normalize: lowercase, strip punctuation, collapse spaces
                    norm = re.sub(r'[^a-z0-9 ]', '', s.lower())
                    norm = re.sub(r' +', ' ', norm).strip()
                    # ignore short interjections ("yeah", "mhm") - they repeat naturally
                    if len(norm) >= 12:
                        lines.append(norm)

            if len(lines) < 30:
                return None  # too little text to judge reliably

            counts = {}
            for l in lines:
                counts[l] = counts.get(l, 0) + 1
            top_line, top_n = max(counts.items(), key=lambda kv: kv[1])
            share = top_n / len(lines)
            unique_ratio = len(counts) / len(lines)

            # Either one line dominates, or the file is mostly duplicate lines
            if (top_n >= 10 and share >= 0.15) or (len(lines) >= 40 and unique_ratio <= 0.5):
                return f'"{top_line[:60]}" repeats {top_n}x ({share:.0%} of substantive lines)'
            return None
        except Exception:
            return None

    def discover_files(self, input_path: str, recursive: bool = False) -> List[Path]:
        """Discover video/audio files from input path"""
        path = Path(input_path)
        files = []
        
        if path.is_file():
            if path.suffix.lower() in self.SUPPORTED_VIDEO_FORMATS or path.suffix.lower() in self.SUPPORTED_AUDIO_FORMATS:
                files.append(path)
            else:
                self.console.print(f"[red]Error: Unsupported file format: {path.suffix}[/red]")
        elif path.is_dir():
            pattern = "**/*" if recursive else "*"
            for ext in list(self.SUPPORTED_VIDEO_FORMATS) + list(self.SUPPORTED_AUDIO_FORMATS):
                files.extend(path.glob(f"{pattern}*{ext}"))
        else:
            self.console.print(f"[red]Error: Path does not exist: {input_path}[/red]")
        
        return sorted(files)
    
    def extract_audio(self, video_path: Path, output_path: Path) -> bool:
        """Extract audio from video file using ffmpeg"""
        try:
            cmd = [
                'ffmpeg', '-i', str(video_path),
                '-vn', '-acodec', 'copy', '-y',
                '-loglevel', 'error',
                str(output_path)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            return result.returncode == 0
                
        except Exception as e:
            self.console.print(f"[red]Audio extraction failed: {e}[/red]")
            return False
    
    # whisper model size -> MLX community repo (mlx engine). 'large' -> large-v3.
    MLX_MODELS = {
        'tiny': 'mlx-community/whisper-tiny-mlx',
        'base': 'mlx-community/whisper-base-mlx',
        'small': 'mlx-community/whisper-small-mlx',
        'medium': 'mlx-community/whisper-medium-mlx',
        'large': 'mlx-community/whisper-large-v3-mlx',
    }

    def transcribe_audio(self, audio_path: Path, output_dir: Path, model: str,
                         engine: str = 'mlx') -> Optional[Path]:
        """Transcribe audio with the selected engine, producing a raw .srt.

        engine='mlx'      -> mlx-whisper (runs on the Apple Silicon GPU via MLX; fast)
        engine='whisperx' -> whisperx CLI (CPU-only on Mac; adds word-align + diarization)

        Either way the raw .srt is handed to the same downstream formatter, so the
        'final'/'txt' output is identical in structure regardless of engine.
        """
        srt_path = output_dir / f"{audio_path.stem}.srt"
        try:
            if engine == 'mlx':
                cmd = [
                    'mlx_whisper', str(audio_path),
                    '--model', self.MLX_MODELS.get(model, self.MLX_MODELS['medium']),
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
            err_tail = (result.stderr or result.stdout or '').strip().split('\n')[-3:]
            for line in err_tail:
                if line.strip():
                    self.console.print(f"  [red]{engine}: {line.strip()[:200]}[/red]")
            if result.returncode == 0 and not srt_path.exists():
                self.console.print(f"  [red]{engine} exited OK but expected output missing: {srt_path.name}[/red]")
            return None

        except Exception as e:
            self.console.print(f"[red]Transcription failed: {e}[/red]")
            return None
    
    def convert_srt_to_txt(self, srt_path: Path, txt_path: Path) -> bool:
        """Convert SRT file to formatted text paragraphs"""
        try:
            with open(srt_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Remove SRT formatting (numbers and timestamps)
            lines = content.split('\n')
            text_lines = []
            
            for line in lines:
                line = line.strip()
                # Skip empty lines, numbers, and timestamp lines
                if line and not line.isdigit() and '-->' not in line:
                    text_lines.append(line)
            
            # Join lines into paragraphs (every few sentences)
            paragraphs = []
            current_paragraph = []
            
            for line in text_lines:
                current_paragraph.append(line)
                # Start new paragraph after sentences ending with period, exclamation, or question mark
                if line.endswith(('.', '!', '?')) and len(current_paragraph) >= 2:
                    paragraphs.append(' '.join(current_paragraph))
                    current_paragraph = []
            
            # Add any remaining text as final paragraph
            if current_paragraph:
                paragraphs.append(' '.join(current_paragraph))
            
            # Write formatted text
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write('\n\n'.join(paragraphs))
            
            return True
            
        except Exception as e:
            self.console.print(f"[red]TXT conversion failed: {e}[/red]")
            return False
    
    def create_final_srt(self, input_srt: Path, output_srt: Path) -> bool:
        """Convert SRT to final format with sentence-length chunks (from your fix_srt.py logic)"""
        try:
            timestamp_pattern = re.compile(r'(\d{2}:\d{2}:\d{2}),(\d{3}) --> (\d{2}:\d{2}:\d{2}),(\d{3})')
            
            def parse_time(timestamp):
                return datetime.strptime(timestamp, "%H:%M:%S.%f")
            
            def format_time(time_obj):
                return time_obj.strftime("%H:%M:%S.%f")[:-3]
            
            with open(input_srt, 'r', encoding='utf-8') as file:
                lines = file.readlines()
            
            new_srt_entries = []
            current_index = 1  # Start from 1 for SRT format
            buffered_lines = []
            start_time = None
            end_time = None
            
            for line in lines:
                line = line.strip()
                
                if timestamp_pattern.match(line):
                    # Process buffered lines if they exist
                    if buffered_lines and start_time and end_time:
                        num_lines = len(buffered_lines)
                        if num_lines > 1:
                            # Split time evenly among the lines
                            start_dt = parse_time(start_time)
                            end_dt = parse_time(end_time)
                            total_duration = (end_dt - start_dt) / num_lines
                            
                            for i, text in enumerate(buffered_lines):
                                sub_start = start_dt + (total_duration * i)
                                sub_end = sub_start + total_duration
                                new_srt_entries.append(f"{current_index}\n{format_time(sub_start)} --> {format_time(sub_end)}\n{text}\n")
                                current_index += 1
                        else:
                            new_srt_entries.append(f"{current_index}\n{start_time} --> {end_time}\n{buffered_lines[0]}\n")
                            current_index += 1
                    
                    buffered_lines = []
                    
                    # Extract timestamp and replace commas with periods
                    match = timestamp_pattern.match(line)
                    if match:
                        start_time = f"{match.group(1)}.{match.group(2)}"
                        end_time = f"{match.group(3)}.{match.group(4)}"
                
                elif line.isdigit():
                    continue  # Skip original subtitle index lines
                
                elif line:
                    buffered_lines.append(line)
            
            # Process any remaining lines
            if buffered_lines and start_time and end_time:
                num_lines = len(buffered_lines)
                if num_lines > 1:
                    start_dt = parse_time(start_time)
                    end_dt = parse_time(end_time)
                    total_duration = (end_dt - start_dt) / num_lines
                    
                    for i, text in enumerate(buffered_lines):
                        sub_start = start_dt + (total_duration * i)
                        sub_end = sub_start + total_duration
                        new_srt_entries.append(f"{current_index}\n{format_time(sub_start)} --> {format_time(sub_end)}\n{text}\n")
                        current_index += 1
                else:
                    new_srt_entries.append(f"{current_index}\n{start_time} --> {end_time}\n{buffered_lines[0]}\n")
            
            # Write final SRT file
            with open(output_srt, 'w', encoding='utf-8') as file:
                file.write('\n'.join(new_srt_entries))
            
            return True
            
        except Exception as e:
            self.console.print(f"[red]Final SRT creation failed: {e}[/red]")
            return False
    
    def process_file(self, file_path: Path, output_dir: Path, formats: List[str], model: str, file_num: int, total_files: int, engine: str = 'mlx', fallback: bool = True) -> dict:
        """Process a single file"""
        results = {'success': False, 'outputs': [], 'errors': []}
        start_time = time.time()
        temp_copy = None  # sanitized working copy of an audio input, if one was needed

        try:
            base_name = file_path.stem
            # Engine subprocesses fail on stems with emoji/fullwidth/etc. chars, so
            # all temp/intermediate files use an ASCII-safe stem; final outputs are
            # still written under the original base_name.
            safe_stem = self.sanitize_stem(base_name)
            needs_sanitize = safe_stem != base_name
            temp_audio = output_dir / f"{safe_stem}_temp.aac"

            # Determine if it's video or audio
            is_video = file_path.suffix.lower() in self.SUPPORTED_VIDEO_FORMATS

            # Step 1: Extract audio (if it's a video file)
            if is_video:
                self.console.print(f"  🎬 Extracting audio...")

                if not self.extract_audio(file_path, temp_audio):
                    results['errors'].append("Audio extraction failed")
                    self.console.print(f"  ❌ Failed: Audio extraction")
                    return results
                audio_file = temp_audio
            elif needs_sanitize:
                # Audio input with an unsafe name: transcribe from a sanitized copy
                self.console.print(f"  🔤 Filename needs sanitizing; using temp name '{safe_stem}'")
                temp_copy = output_dir / f"{safe_stem}_temp{file_path.suffix.lower()}"
                shutil.copy2(file_path, temp_copy)
                audio_file = temp_copy
            else:
                audio_file = file_path  # Already an audio file with a safe name
            
            # Step 2: Transcribe
            self.console.print(f"  🎤 Transcribing...")
            
            raw_srt = self.transcribe_audio(audio_file, output_dir, model, engine)

            if not raw_srt:
                results['errors'].append("Transcription failed")
                self.console.print(f"  ❌ Failed: Transcription")
                # Clean up temp files if we created them
                if temp_audio.exists():
                    temp_audio.unlink()
                if temp_copy and temp_copy.exists():
                    temp_copy.unlink()
                return results

            # Step 2.5: loop guard - mlx has no VAD, so music/quiet stretches can
            # collapse into a hallucination loop. Detect it and re-run on whisperx.
            if engine == 'mlx' and fallback:
                loop_info = self.detect_hallucination_loop(raw_srt)
                if loop_info:
                    if self._command_exists('whisperx'):
                        self.console.print(f"  ⚠️  mlx output looks looped: {loop_info}")
                        self.console.print(f"  🔁 Re-running with whisperx (VAD)...")
                        raw_srt.unlink()
                        raw_srt = self.transcribe_audio(audio_file, output_dir, model, 'whisperx')
                        if not raw_srt:
                            results['errors'].append("whisperx fallback transcription failed")
                            self.console.print(f"  ❌ Failed: whisperx fallback")
                            if temp_audio.exists():
                                temp_audio.unlink()
                            if temp_copy and temp_copy.exists():
                                temp_copy.unlink()
                            return results
                        still_looped = self.detect_hallucination_loop(raw_srt)
                        if still_looped:
                            self.console.print(f"  ⚠️  whisperx output still repetitive ({still_looped}) - keeping it; review manually")
                        else:
                            self.console.print(f"  ✅ whisperx fallback produced a clean transcript")
                    else:
                        self.console.print(f"  ⚠️  mlx output looks looped ({loop_info}) but whisperx isn't installed - keeping mlx output")

            # Step 3: Generate requested formats
            self.console.print(f"  📝 Generating output formats...")
            
            for fmt in formats:
                if fmt == 'srt':
                    # Copy raw SRT to final location
                    srt_output = output_dir / f"{base_name}.srt"
                    raw_srt.replace(srt_output)
                    results['outputs'].append(str(srt_output))
                
                elif fmt == 'txt':
                    txt_output = output_dir / f"{base_name}.txt"
                    if self.convert_srt_to_txt(raw_srt, txt_output):
                        results['outputs'].append(str(txt_output))
                    else:
                        results['errors'].append("TXT conversion failed")
                
                elif fmt == 'final':
                    final_output = output_dir / f"{base_name}_final.srt"
                    if self.create_final_srt(raw_srt, final_output):
                        results['outputs'].append(str(final_output))
                    else:
                        results['errors'].append("Final SRT creation failed")
            
            # Clean up temporary files
            if temp_audio.exists():
                temp_audio.unlink()
            if temp_copy and temp_copy.exists():
                temp_copy.unlink()
            if raw_srt.exists() and 'srt' not in formats:
                raw_srt.unlink()  # Remove raw SRT if not requested
            
            results['success'] = len(results['outputs']) > 0
            
            # Calculate elapsed time
            elapsed = time.time() - start_time
            minutes = int(elapsed // 60)
            seconds = int(elapsed % 60)
            time_str = f"{minutes}m {seconds}s" if minutes > 0 else f"{seconds}s"
            
            self.console.print(f"  ✅ Completed in {time_str}")
            
        except Exception as e:
            results['errors'].append(f"Unexpected error: {str(e)}")
            self.console.print(f"  ❌ Failed: {str(e)}")
        
        return results
    
    def run(self, args):
        """Main processing function"""
        
        # Check dependencies
        if not self.check_dependencies(args.engine):
            return False
        
        # Discover files
        files = self.discover_files(args.input, args.recursive)
        
        if not files:
            self.console.print("[red]No supported files found![/red]")
            return False
        
        # Setup output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Parse output formats
        formats = [f.strip() for f in args.format.split(',')]
        valid_formats = {'srt', 'txt', 'final'}
        formats = [f for f in formats if f in valid_formats]
        
        if not formats:
            self.console.print("[red]No valid output formats specified![/red]")
            return False
        
        # Display processing plan
        self.console.print(Panel.fit(
            f"[bold cyan]Transcripterize[/bold cyan]\n\n"
            f"Files to process: {len(files)}\n"
            f"Output formats: {', '.join(formats)}\n"
            f"Engine: {args.engine}\n"
            f"Model: {args.model}\n"
            f"Output directory: {output_dir}"
        ))
        
        successful = 0
        failed = 0
        all_outputs = []
        
        # Process files and display status
        for idx, file_path in enumerate(files, 1):
            # Show current file status
            if idx > 1:
                self.console.print()  # Blank line between files
            
            self.console.print(f"[cyan]File {idx}/{len(files)}: {file_path.name}[/cyan]")
            
            result = self.process_file(file_path, output_dir, formats, args.model, idx, len(files), engine=args.engine, fallback=not args.no_fallback)
            
            if result['success']:
                successful += 1
                all_outputs.extend(result['outputs'])
            else:
                failed += 1
                if args.verbose:
                    for error in result['errors']:
                        self.console.print(f"  [red]Error: {error}[/red]")
        
        # Final summary
        self.console.print(Panel.fit(
            f"[bold green]Processing Complete![/bold green]\n\n"
            f"Successfully processed: {successful}\n"
            f"Failed: {failed}\n"
            f"Output files created: {len(all_outputs)}\n"
            f"Location: {output_dir}"
        ))
        
        if args.verbose and all_outputs:
            self.console.print("\n[cyan]Generated files:[/cyan]")
            for output in all_outputs:
                self.console.print(f"  • {output}")
        
        return successful > 0


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe video/audio into subtitles. With no flags it uses the "
                    "recommended setup on Apple Silicon: the mlx engine running large-v3 "
                    "on the GPU, writing a polished 'final' SRT.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Recommended usage:
  Just run `transcripterize FILE` (or a DIRECTORY; add -r to recurse). That defaults to the
  mlx engine + large-v3 on the Apple Silicon GPU and emits a 'final' SRT, which is what you
  want for captions. Override only when you have a specific reason.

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
  %(prog)s video.mp4                     # recommended: mlx + large-v3 -> final SRT
  %(prog)s ~/Videos/ -r                  # transcribe a whole folder, recursively
  %(prog)s video.mp4 -m medium           # smaller/faster model
  %(prog)s video.mp4 -f srt,txt          # also emit a raw SRT and a paragraph TXT
  %(prog)s video.mp4 -e whisperx         # use whisperx (for diarization / word-align)

Output formats (-f, comma-separated; default 'final'):
  final   Enhanced SRT re-chunked into sentence-length timing blocks (best for captions)
  srt     Raw subtitle file straight from the transcription engine
  txt     Plain text formatted into paragraphs

Supported input:
  video  .mp4 .mov .avi .mkv .webm .m4v      audio  .mp3 .wav .aac .m4a .flac
        """)
    
    parser.add_argument('input', 
                       help='Input video/audio file or directory')
    
    parser.add_argument('-f', '--format', 
                       default='final',
                       help='Output format(s): srt, txt, final (comma-separated, default: final)')
    
    parser.add_argument('-o', '--output-dir',
                       default='.',
                       help='Output directory (default: current directory)')
    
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
    
    processor = SubtitleProcessor()
    success = processor.run(args)
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()