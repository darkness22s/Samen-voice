"""Tiny Voca models.

TinyVocaAcoustic (~4.5M parameters): characters -> log-mel spectrogram (non-autoregressive,
FastSpeech-style: transformer encoder, duration predictor, length regulator, transformer decoder).

TinyVocoder (~0.5M parameters): log-mel spectrogram -> 22.05 kHz waveform (conv upsampler).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from audio import HOP, N_MELS
from text import SYMBOLS


class SinusoidalPE(nn.Module):
    def __init__(self, d, max_len=4000):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        return x + self.pe[: x.size(1)]


class TransformerBlock(nn.Module):
    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, key_padding_mask=pad_mask, need_weights=False)
        x = x + self.drop(a)
        return x + self.drop(self.ff(self.ln2(x)))


class DurationPredictor(nn.Module):
    """Predicts log(duration + 1) in mel frames for every input character."""

    def __init__(self, d, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(d, d, 3, padding=1)
        self.ln1 = nn.LayerNorm(d)
        self.conv2 = nn.Conv1d(d, d, 3, padding=1)
        self.ln2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d, 1)

    def forward(self, x, pad_mask):
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        h = self.conv1(x.transpose(1, 2)).transpose(1, 2)
        h = self.drop(self.ln1(F.relu(h)))
        h = self.conv2(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(self.ln2(F.relu(h)))
        return self.out(h).squeeze(-1)


def length_regulate(x, durs):
    """Repeat each encoder state by its duration. x: (B, N, d), durs: (B, N) ints."""
    rows = [torch.repeat_interleave(x[b], durs[b], dim=0) for b in range(x.size(0))]
    length = max(r.size(0) for r in rows)
    out = x.new_zeros(x.size(0), length, x.size(-1))
    pad = torch.ones(x.size(0), length, dtype=torch.bool, device=x.device)
    for b, r in enumerate(rows):
        out[b, : r.size(0)] = r
        pad[b, : r.size(0)] = False
    return out, pad


class TinyVocaAcoustic(nn.Module):
    def __init__(self, d=208, heads=4, layers=4, ff=848, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(len(SYMBOLS), d, padding_idx=0)
        self.pos = SinusoidalPE(d)
        self.encoder = nn.ModuleList(TransformerBlock(d, heads, ff, dropout) for _ in range(layers))
        self.enc_ln = nn.LayerNorm(d)
        self.duration = DurationPredictor(d, dropout)
        self.decoder = nn.ModuleList(TransformerBlock(d, heads, ff, dropout) for _ in range(layers))
        self.dec_ln = nn.LayerNorm(d)
        self.to_mel = nn.Linear(d, N_MELS)

    def encode(self, ids, text_pad):
        x = self.pos(self.embed(ids))
        for block in self.encoder:
            x = block(x, text_pad)
        return self.enc_ln(x)

    def decode(self, x, mel_pad):
        x = self.pos(x)
        for block in self.decoder:
            x = block(x, mel_pad)
        return self.to_mel(self.dec_ln(x))

    def forward(self, ids, text_pad, durs):
        """Training: durations come from the dataset (teacher forcing)."""
        h = self.encode(ids, text_pad)
        log_dur = self.duration(h, text_pad)
        expanded, mel_pad = length_regulate(h, durs)
        mel = self.decode(expanded, mel_pad)
        return mel, log_dur

    @torch.no_grad()
    def infer(self, ids):
        """ids: (1, N) -> mel (1, T, N_MELS) using predicted durations."""
        text_pad = torch.zeros_like(ids, dtype=torch.bool)
        h = self.encode(ids, text_pad)
        log_dur = self.duration(h, None)
        durs = torch.clamp(torch.round(torch.exp(log_dur) - 1.0), min=1).long()
        expanded, mel_pad = length_regulate(h, durs)
        return self.decode(expanded, mel_pad)


class ResBlock(nn.Module):
    def __init__(self, ch, k=3, dilations=(1, 3)):
        super().__init__()
        self.convs1 = nn.ModuleList(
            nn.Conv1d(ch, ch, k, dilation=dl, padding=(k * dl - dl) // 2) for dl in dilations
        )
        self.convs2 = nn.ModuleList(nn.Conv1d(ch, ch, k, padding=(k - 1) // 2) for _ in dilations)

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            h = c1(F.leaky_relu(x, 0.1))
            h = c2(F.leaky_relu(h, 0.1))
            x = x + h
        return x


class TinyVocoder(nn.Module):
    """Mel -> waveform. Upsampling strides 8*8*2*2 = 256 = HOP."""

    def __init__(self, ch=192, ups=(8, 8, 2, 2)):
        super().__init__()
        assert math.prod(ups) == HOP
        self.pre = nn.Conv1d(N_MELS, ch, 7, padding=3)
        self.ups = nn.ModuleList()
        self.res = nn.ModuleList()
        c = ch
        for u in ups:
            self.ups.append(nn.ConvTranspose1d(c, c // 2, 2 * u, stride=u, padding=u // 2))
            c //= 2
            self.res.append(ResBlock(c))
        self.post = nn.Conv1d(c, 1, 7, padding=3)

    def forward(self, mel):
        """mel: (B, N_MELS, T) -> waveform (B, T * HOP)."""
        x = self.pre(mel)
        for up, res in zip(self.ups, self.res):
            x = res(up(F.leaky_relu(x, 0.1)))
        return torch.tanh(self.post(F.leaky_relu(x, 0.1))).squeeze(1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    acoustic = TinyVocaAcoustic()
    vocoder = TinyVocoder()
    print(f"Tiny Voca acoustic model: {count_params(acoustic):,} parameters")
    print(f"Tiny Voca vocoder:        {count_params(vocoder):,} parameters")
