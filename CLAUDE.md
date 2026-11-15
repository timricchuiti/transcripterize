# transcripterize

Video/audio transcription CLI. Run `transcripterize --help` — it is self-documenting (recommended usage, engine guidance, formats).

**Dual-engine:**
- `mlx-whisper` (Apple Silicon GPU, large-v3) is the **default** (~4-7x faster than the old CPU path).
- `whisperx` is a CPU fallback (`-e whisperx`) for diarization / word-alignment.

> ⚠️ The whisperx engine is **Python 3.10–3.13 ONLY (never 3.14)** — it lives in its own pinned pipx venv (currently 3.12): `pipx reinstall whisperx --python /opt/homebrew/bin/python3.12`. See memory `reference_transcripterize_engines`.
