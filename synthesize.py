"""Speak text with Tiny Voca: characters -> mel (acoustic model) -> waveform (vocoder)."""
import argparse
import os

import soundfile as sf
import torch

from audio import SR
from models import TinyVocaAcoustic, TinyVocoder
from text import normalize, text_to_ids


def load(model, path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text", required=True)
    p.add_argument("--acoustic", default="checkpoints/acoustic.pt")
    p.add_argument("--vocoder", default="checkpoints/vocoder.pt")
    p.add_argument("--out", default="samples/out.wav")
    args = p.parse_args()

    acoustic = load(TinyVocaAcoustic(), args.acoustic)
    vocoder = load(TinyVocoder(), args.vocoder)

    ids = torch.tensor([text_to_ids(args.text)], dtype=torch.long)
    with torch.no_grad():
        mel = acoustic.infer(ids)                 # (1, T, 80)
        wav = vocoder(mel.transpose(1, 2))        # (1, T * 256)
    audio = wav.squeeze(0).numpy()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    sf.write(args.out, audio, SR, subtype="PCM_16")
    print(f"Wrote {args.out} ({len(audio) / SR:.2f} s) for: {normalize(args.text)}")


if __name__ == "__main__":
    main()
