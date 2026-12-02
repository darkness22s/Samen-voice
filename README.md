# Samen-voice (Tiny Voca)

Tiny Voca is a small text-to-speech model trained from scratch on one speaker's recording, using only free GitHub Actions runners (CPU).

- **Acoustic model (~4.5M parameters):** characters → log-mel spectrogram. Non-autoregressive transformer (FastSpeech-style) with a duration predictor.
- **Vocoder (~0.63M parameters):** log-mel → 22.05 kHz waveform. Trained on the recording with a multi-resolution STFT loss.

## Data

`data/voice.webm` is the recording (about 4 min 27 s, one speaker). `prepare.py` converts it to 22.05 kHz mono, transcribes it with Whisper (`small.en`) to get word timings, and cuts it into chunks of up to 10 s at pauses. Each chunk gets its mel spectrogram and the number of mel frames for each character, taken from the word timings.

Because there is very little speech, expect the output to be rough: it will learn the voice and rough timing, but intelligibility will be limited.

## Run training on GitHub Actions

1. Go to **Actions → Train Tiny Voca → Run workflow**.
2. Set the minutes for the acoustic model and vocoder (default 120 each). Each job has a 6-hour limit, so keep the total under about 4.5 hours.
3. When it finishes, the checkpoints (`acoustic.pt`, `vocoder.pt`) and a sample (`hello.wav`) are on the **latest-model** release.

Each run resumes from the checkpoints in that release, so you can run it again to keep training.

## Run locally

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python models.py                       # prints parameter counts
python prepare.py                      # needs ffmpeg on PATH
python train_acoustic.py --minutes 60
python train_vocoder.py --minutes 60
python synthesize.py --text "Hello, this is Tiny Voca." --out samples/hello.wav
```

## Files

| File | Purpose |
| --- | --- |
| `models.py` | Acoustic model, vocoder, parameter counts |
| `audio.py` | Mel-spectrogram settings |
| `text.py` | Character set and normalization |
| `prepare.py` | Data preparation |
| `train_acoustic.py` | Acoustic model training |
| `train_vocoder.py` | Vocoder training |
| `synthesize.py` | Text to WAV |
| `.github/workflows/train.yml` | Training workflow |

## License

No license chosen yet.
