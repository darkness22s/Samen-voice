"""Train the Tiny Voca vocoder (mel spectrogram -> waveform) on the recording itself.

The vocoder needs no transcript: it learns to rebuild audio from mel frames. Training uses
multi-resolution STFT loss, which needs no discriminator, so it stays fast on CPU.
Resumes automatically from checkpoints/vocoder.pt if it exists.
"""
import argparse
import os
import random
import time

import soundfile as sf
import torch
import torch.nn.functional as F

from audio import HOP, mel_spectrogram
from models import TinyVocoder, count_params

SEG_FRAMES = 64  # mel frames per training crop (~0.75 s)


def stft_loss(pred, target):
    total = 0.0
    for n_fft in (512, 1024, 2048):
        hop = n_fft // 4
        win = torch.hann_window(n_fft)
        p = torch.stft(pred, n_fft, hop, n_fft, window=win, return_complex=True).abs().clamp_min(1e-7)
        t = torch.stft(target, n_fft, hop, n_fft, window=win, return_complex=True).abs().clamp_min(1e-7)
        spectral_convergence = torch.linalg.norm(t - p) / torch.linalg.norm(t)
        log_mag = F.l1_loss(torch.log(p), torch.log(t))
        total = total + spectral_convergence + log_mag
    return total / 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", default="data/voice_22k.wav")
    ap.add_argument("--ckpt", default="checkpoints/vocoder.pt")
    ap.add_argument("--minutes", type=float, default=120.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(os.cpu_count() or 4)

    wav, sr = sf.read(args.wav, dtype="float32")
    wav = torch.from_numpy(wav)
    max_f0 = wav.numel() // HOP - SEG_FRAMES
    full_mel = mel_spectrogram(wav)

    model = TinyVocoder()
    print(f"Vocoder parameters: {count_params(model):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=0.0)

    step = 0
    os.makedirs(os.path.dirname(args.ckpt) or ".", exist_ok=True)
    if os.path.exists(args.ckpt):
        state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optim"])
        step = state["step"]
        print(f"Resumed from {args.ckpt} at step {step}")

    def save():
        torch.save({"model": model.state_dict(), "optim": opt.state_dict(), "step": step}, args.ckpt)

    start = time.time()
    model.train()
    running = []
    while time.time() - start < args.minutes * 60:
        f0 = [random.randint(0, max_f0) for _ in range(args.batch)]
        mel = torch.stack([full_mel[:, f: f + SEG_FRAMES] for f in f0])
        audio = torch.stack([wav[f * HOP: (f + SEG_FRAMES) * HOP] for f in f0])
        pred = model(mel)
        loss = stft_loss(pred, audio)
        lr = args.lr * min(1.0, (step + 1) / args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        running.append(loss.item())

        if step % args.log_every == 0:
            print(f"step {step} | stft loss {sum(running) / len(running):.4f} | "
                  f"{(time.time() - start) / 60:.1f} min", flush=True)
            running = []
        if step % args.save_every == 0:
            save()

    save()
    model.eval()
    with torch.no_grad():
        full_pred = model(full_mel.unsqueeze(0)).squeeze(0)
    n = min(full_pred.numel(), wav.numel())
    print(f"Full-clip stft loss: {stft_loss(full_pred[:n].unsqueeze(0), wav[:n].unsqueeze(0)).item():.4f}")
    print(f"Saved {args.ckpt} at step {step}")


if __name__ == "__main__":
    main()
