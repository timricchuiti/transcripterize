"""
Transcripterize - A professional tool for video transcription and subtitle generation
"""

import argparse
import os
import sys
import subprocess
import json
import re
import time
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
        
    def check_dependencies(self) -> bool:
        """Check if required external tools are available"""
        dependencies = ['ffmpeg', 'ffprobe', 'whisperx']
        missing = []
        
        for dep in dependencies:
            if not self._command_exists(dep):
                missing.append(dep)
        
        if missing:
            self.console.print(f"[red]Error: Missing dependencies: {', '.join(missing)}[/red]")
            if 'ffmpeg' in missing or 'ffprobe' in missing:
                self.console.print("[yellow]Install ffmpeg: brew install ffmpeg[/yellow]")
            if 'whisperx' in missing:
                self.console.print("[yellow]Install whisperx: pip install whisperx[/yellow]")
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
    
    def transcribe_audio(self, audio_path: Path, output_dir: Path, model: str) -> Optional[Path]:
        """Transcribe audio using WhisperX"""
        try:
            cmd = [
                'whisperx', str(audio_path),
                '--model', model,
                '--output_dir', str(output_dir),
                '--output_format', 'srt',
                '--max_line_width', '42',
                '--compute_type', 'float32'
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                srt_path = output_dir / f"{audio_path.stem}.srt"
                return srt_path if srt_path.exists() else None
            else:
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
    
    def process_file(self, file_path: Path, output_dir: Path, formats: List[str], model: str, file_num: int, total_files: int) -> dict:
        """Process a single file"""
        results = {'success': False, 'outputs': [], 'errors': []}
        start_time = time.time()
        
        try:
            base_name = file_path.stem
            temp_audio = output_dir / f"{base_name}_temp.aac"
            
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
            else:
                audio_file = file_path  # Already an audio file
            
            # Step 2: Transcribe
            self.console.print(f"  🎤 Transcribing...")
            
            raw_srt = self.transcribe_audio(audio_file, output_dir, model)
            
            if not raw_srt:
                results['errors'].append("Transcription failed")
                self.console.print(f"  ❌ Failed: Transcription")
                # Clean up temp audio file if we created it
                if temp_audio.exists():
                    temp_audio.unlink()
                return results
            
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
        if not self.check_dependencies():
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
            
            result = self.process_file(file_path, output_dir, formats, args.model, idx, len(files))
            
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
        description="Process video/audio files to generate subtitles in various formats",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s video.mp4                          # Generate final SRT for single file
  %(prog)s ~/Videos/ -f srt,txt               # Process directory, generate SRT and TXT
  %(prog)s video.mp4 -f final -o ~/Desktop    # Generate final SRT to Desktop
  %(prog)s ~/Videos/ -r -f srt,txt,final      # Recursive processing, all formats
  %(prog)s audio.mp3 -m large -v              # Process audio with large model, verbose output

Output Formats:
  srt     Raw subtitle file from WhisperX (default timing)
  txt     Plain text formatted in paragraphs
  final   Enhanced SRT with sentence-length timing chunks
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
                       default='medium',
                       choices=['tiny', 'base', 'small', 'medium', 'large'],
                       help='WhisperX model size (default: medium)')
    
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