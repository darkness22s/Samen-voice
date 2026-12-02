"""Turn data/voice.webm into training data for Tiny Voca.

1. Convert the recording to mono 22.05 kHz WAV (peak-normalized).
2. Transcribe it with Whisper to get the words and their timings.
3. Cut it into chunks of up to ~10 s, split at natural pauses.
4. For each chunk, store the log-mel spectrogram, the text, and how many mel frames
   each character lasts (taken from the Whisper word timings).
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from audio import HOP, SR, mel_spectrogram
from text import normalize, SYMBOL_TO_ID

MAX_CHUNK_SEC = 10.0   # longest chunk the acoustic model sees
PAUSE_SEC = 0.6        # a silence this long starts a new chunk
PAD_SEC = 0.05         # context kept before and after each chunk
FRAMES_PER_SEC = SR / HOP


def to_wav(src: Path, dst: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
         "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(dst)],
        check=True,
    )


def transcribe(wav_path: Path):
    from faster_whisper import WhisperModel

    # Whisper expects 16 kHz audio. Resample with ffmpeg and pass the array directly,
    # which avoids faster-whisper's own decoder.
    wav16 = wav_path.with_name(wav_path.stem + "_16k.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path),
         "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav16)],
        check=True,
    )
    audio16, _ = sf.read(wav16, dtype="float32")
    model = WhisperModel("small.en", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(audio16, language="en", word_timestamps=True)
    words = []
    for seg in segments:
        for w in seg.words or []:
            text = normalize(w.word)
            if text:
                words.append((float(w.start), float(w.end), text))
    return words


def chunk_words(words):
    chunks, cur = [], []
    for w in words:
        if cur:
            gap = w[0] - cur[-1][1]
            too_long = (w[1] - cur[0][0]) > MAX_CHUNK_SEC
            if gap > PAUSE_SEC or too_long:
                chunks.append(cur)
                cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    return chunks


def char_durations(chunk, t0, t1):
    """Float duration (in mel frames) for every character of the chunk text, in order."""
    durs = []
    for i, (start, end, word) in enumerate(chunk):
        s = (start - t0) * FRAMES_PER_SEC
        e = (end - t0) * FRAMES_PER_SEC
        per_char = max(e - s, 0.0) / len(word)
        if i == 0:
            s = 0.0  # leading silence goes to the first word
        durs.extend([per_char] * len(word))
        if i + 1 < len(chunk):
            gap = (chunk[i + 1][0] - end) * FRAMES_PER_SEC
            durs.append(max(gap, 1.0))  # the space character
    durs[-1] += max((t1 - chunk[-1][1]) * FRAMES_PER_SEC, 0.0)  # trailing silence
    durs[0] += (chunk[0][0] - t0) * FRAMES_PER_SEC  # leading silence
    return np.asarray(durs, dtype=np.float64)


def integer_durations(d, total):
    """Scale float durations to integers (each >= 1) that sum to exactly `total` frames."""
    n = len(d)
    if total < n:
        return None
    d = d * (total / d.sum())
    dur = np.maximum(np.floor(d).astype(np.int64), 1)
    diff = int(total - dur.sum())
    order = np.argsort(-(d - np.floor(d)))
    while diff > 0:
        for i in order:
            if diff == 0:
                break
            dur[i] += 1
            diff -= 1
    while diff < 0:
        for i in np.argsort(-dur):
            if diff == 0:
                break
            if dur[i] > 1:
                dur[i] -= 1
                diff += 1
    return dur


def build_items(words, wav):
    items, skipped = [], 0
    total_sec = len(wav) / SR
    for chunk in chunk_words(words):
        t0 = max(0.0, chunk[0][0] - PAD_SEC)
        t1 = min(total_sec, chunk[-1][1] + PAD_SEC)
        clip = torch.from_numpy(wav[int(t0 * SR): int(t1 * SR)]).float()
        mel = mel_spectrogram(clip)
        text = " ".join(w[2] for w in chunk)
        durs = integer_durations(char_durations(chunk, t0, t1), mel.shape[1])
        if durs is None:
            skipped += 1
            continue
        items.append({
            "text": text,
            "ids": torch.tensor([SYMBOL_TO_ID[c] for c in text], dtype=torch.long),
            "durs": torch.from_numpy(durs),
            "mel": mel,
            "seconds": t1 - t0,
        })
    return items, skipped


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="data/voice.webm")
    p.add_argument("--wav", default="data/voice_22k.wav")
    p.add_argument("--out", default="data/dataset.pt")
    args = p.parse_args()

    wav_path = Path(args.wav)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    to_wav(Path(args.source), wav_path)
    wav, sr = sf.read(wav_path, dtype="float32")
    assert sr == SR, f"expected {SR} Hz, got {sr}"
    peak = float(np.max(np.abs(wav)))
    if peak > 0:
        wav = wav * (0.95 / peak)
    sf.write(wav_path, wav, SR, subtype="PCM_16")

    words = transcribe(wav_path)
    print(f"Transcribed {len(words)} words over {len(wav) / SR:.1f} s of audio")

    items, skipped = build_items(words, wav)
    seconds = sum(i["seconds"] for i in items)
    print(f"Built {len(items)} chunks ({seconds:.1f} s of speech); skipped {skipped}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"items": items, "sample_rate": SR, "hop": HOP}, args.out)
    with open(Path(args.out).parent / "transcript.txt", "w", encoding="utf-8") as f:
        for item in items:
            f.write(item["text"] + "\n")


if __name__ == "__main__":
    main()
