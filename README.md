# tekst-filmer

Lag norske undertekster fra videofiler med [NB-Whisper](https://huggingface.co/NbAiLab) (Nasjonalbibliotekets Whisper-modeller).

## Forutsetninger

- Python 3.9+
- [ffmpeg](https://ffmpeg.org/)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)

### Installasjon

```bash
brew install ffmpeg
pip3 install faster-whisper
```

## Bruk

```bash
# Standard (large-modellen)
python3 undertekst.py video.mp4

# Raskere med mindre modell
python3 undertekst.py -m medium video.mp4

# WebVTT-format
python3 undertekst.py -f vtt video.mp4

# Spesifiser utdatafil
python3 undertekst.py -o undertekster.srt video.mp4
```

### Alternativer

| Flag | Beskrivelse | Standard |
|------|-------------|----------|
| `-m` | Modellstørrelse: `tiny`, `small`, `medium`, `large` | `large` |
| `-f` | Format: `srt`, `vtt` | `srt` |
| `-o` | Sti til utdatafil | Samme som videofil |
| `-d` | Enhet: `auto`, `cpu`, `cuda` | `auto` |

### Modellstørrelser

| Modell | RAM | Kvalitet |
|--------|-----|----------|
| tiny | ~400 MB | Rask, lavere nøyaktighet |
| small | ~800 MB | Grei for enkle opptak |
| medium | ~1.5 GB | God balanse |
| large | ~3 GB | Best kvalitet, anbefalt |

## Hvordan det fungerer

1. Lyd trekkes ut fra videofilen med ffmpeg
2. NB-Whisper transkriberer lyden til norsk tekst
3. Undertekster lagres som SRT- eller VTT-fil

SRT-filer kan åpnes direkte i de fleste videospillere (VLC, IINA, etc.) ved å legge filen i samme mappe som videoen.

## Takk til

- [NbAiLab](https://huggingface.co/NbAiLab) for NB-Whisper-modellene
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for effektiv inferens med CTranslate2
