#!/usr/bin/env python3
"""
Norsk undertekst-generator for videofiler.
Bruker NB-Whisper (NbAiLab) via faster-whisper for transkribering.
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def extract_audio(video_path: str, audio_path: str) -> None:
    """Trekk ut lyd fra video med ffmpeg."""
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        "-y", audio_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Feil ved lydekstraksjon: {result.stderr}", file=sys.stderr)
        sys.exit(1)


def format_timestamp(seconds: float) -> str:
    """Konverter sekunder til SRT-tidsstempel (HH:MM:SS,mmm)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def transcribe(audio_path: str, model_size: str, device: str) -> list:
    """Transkriber lydfil med NB-Whisper."""
    from faster_whisper import WhisperModel

    # NB-Whisper CTranslate2-modeller fra NbAiLab
    model_map = {
        "tiny":   "NbAiLab/nb-whisper-tiny",
        "small":  "NbAiLab/nb-whisper-small",
        "medium": "NbAiLab/nb-whisper-medium",
        "large":  "NbAiLab/nb-whisper-large",
    }

    model_id = model_map.get(model_size, model_size)
    print(f"Laster modell: {model_id} (enhet: {device})...")

    compute_type = "float32"
    if device == "cuda":
        compute_type = "float16"
    elif device == "auto":
        import torch
        if torch.backends.mps.is_available():
            # MPS støttes ikke av CTranslate2, bruker CPU
            device = "cpu"
        elif torch.cuda.is_available():
            device = "cuda"
            compute_type = "float16"
        else:
            device = "cpu"

    model = WhisperModel(model_id, device=device, compute_type=compute_type)

    print("Transkriberer...")
    segments, info = model.transcribe(
        audio_path,
        language="no",
        task="transcribe",
        beam_size=5,
        vad_filter=True,
    )

    results = []
    for segment in segments:
        results.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text.strip(),
        })
        print(f"  [{format_timestamp(segment.start)} -> {format_timestamp(segment.end)}] {segment.text.strip()}")

    print(f"\nFerdig! {len(results)} segmenter funnet.")
    return results


def write_srt(segments: list, output_path: str) -> None:
    """Skriv SRT-undertekstfil."""
    with open(output_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            f.write(f"{i}\n")
            f.write(f"{format_timestamp(seg['start'])} --> {format_timestamp(seg['end'])}\n")
            f.write(f"{seg['text']}\n\n")


def write_vtt(segments: list, output_path: str) -> None:
    """Skriv WebVTT-undertekstfil."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for i, seg in enumerate(segments, 1):
            ts_start = format_timestamp(seg["start"]).replace(",", ".")
            ts_end = format_timestamp(seg["end"]).replace(",", ".")
            f.write(f"{i}\n")
            f.write(f"{ts_start} --> {ts_end}\n")
            f.write(f"{seg['text']}\n\n")


def main():
    parser = argparse.ArgumentParser(
        description="Lag norske undertekster fra videofiler med NB-Whisper"
    )
    parser.add_argument("video", help="Sti til videofil")
    parser.add_argument(
        "-m", "--model",
        default="large",
        choices=["tiny", "small", "medium", "large"],
        help="NB-Whisper modellstørrelse (standard: medium)"
    )
    parser.add_argument(
        "-f", "--format",
        default="srt",
        choices=["srt", "vtt"],
        help="Undertekstformat (standard: srt)"
    )
    parser.add_argument(
        "-o", "--output",
        help="Sti til utdatafil (standard: samme som video med .srt/.vtt)"
    )
    parser.add_argument(
        "-d", "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Beregningsenhet (standard: auto)"
    )

    args = parser.parse_args()

    video_path = os.path.abspath(args.video)
    if not os.path.isfile(video_path):
        print(f"Finner ikke filen: {video_path}", file=sys.stderr)
        sys.exit(1)

    # Bestem utdatafil
    if args.output:
        output_path = args.output
    else:
        output_path = str(Path(video_path).with_suffix(f".{args.format}"))

    # Trekk ut lyd til midlertidig fil
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        audio_path = tmp.name

    try:
        print(f"Trekker ut lyd fra: {os.path.basename(video_path)}")
        extract_audio(video_path, audio_path)

        # Transkriber
        segments = transcribe(audio_path, args.model, args.device)

        if not segments:
            print("Ingen tale funnet i videoen.", file=sys.stderr)
            sys.exit(1)

        # Skriv undertekster
        if args.format == "vtt":
            write_vtt(segments, output_path)
        else:
            write_srt(segments, output_path)

        print(f"\nUndertekster lagret: {output_path}")

    finally:
        os.unlink(audio_path)


if __name__ == "__main__":
    main()
