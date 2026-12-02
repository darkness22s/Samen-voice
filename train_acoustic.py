"""Train the Tiny Voca acoustic model (characters -> mel spectrogram).

Resumes automatically from checkpoints/acoustic.pt if it exists, so long training can be
split across several runs.
"""
import argparse
import os
import random
import time

import torch
import torch.nn.functional as F

from audio import N_MELS
from models import TinyVocaAcoustic, count_params


def collate(batch):
    b_n = len(batch)
    t_txt = max(len(b["ids"]) for b in batch)
    t_mel = max(b["mel"].shape[1] for b in batch)
    ids = torch.zeros(b_n, t_txt, dtype=torch.long)
    durs = torch.zeros(b_n, t_txt, dtype=torch.long)
    text_pad = torch.ones(b_n, t_txt, dtype=torch.bool)
    mel = torch.zeros(b_n, t_mel, N_MELS)
    mel_pad = torch.ones(b_n, t_mel, dtype=torch.bool)
    for i, b in enumerate(batch):
        n = len(b["ids"])
        ids[i, :n] = b["ids"]
        durs[i, :n] = b["durs"]
        text_pad[i, :n] = False
        m = b["mel"].shape[1]
        mel[i, :m] = b["mel"].T
        mel_pad[i, :m] = False
    return ids, text_pad, durs, mel, mel_pad


def losses(model, batch):
    ids, text_pad, durs, mel, mel_pad = batch
    pred_mel, log_dur = model(ids, text_pad, durs)
    keep = ~mel_pad
    mel_loss = F.l1_loss(pred_mel[keep], mel[keep])
    keep_txt = ~text_pad
    target = torch.log(durs.float() + 1.0)
    dur_loss = F.mse_loss(log_dur[keep_txt], target[keep_txt])
    return mel_loss, dur_loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/dataset.pt")
    p.add_argument("--ckpt", default="checkpoints/acoustic.pt")
    p.add_argument("--minutes", type=float, default=120.0, help="wall-clock budget for this run")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(os.cpu_count() or 4)

    items = torch.load(args.data, weights_only=False)["items"]
    # Hold out every 15th chunk to watch for overfitting. With very little speech, this is a
    # rough signal, not a proper test set.
    val = items[::15] if len(items) >= 15 else []
    train = [it for i, it in enumerate(items) if i % 15 != 0] if val else items
    print(f"Chunks: {len(train)} train, {len(val)} validation")

    model = TinyVocaAcoustic()
    print(f"Acoustic model parameters: {count_params(model):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-6)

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

    def validate():
        if not val:
            return None
        model.eval()
        with torch.no_grad():
            m_l, d_l = losses(model, collate(val))
        model.train()
        return m_l.item(), d_l.item()

    start = time.time()
    model.train()
    running = []
    while time.time() - start < args.minutes * 60:
        batch = collate(random.sample(train, min(args.batch, len(train))))
        lr = args.lr * min(1.0, (step + 1) / args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        mel_l, dur_l = losses(model, batch)
        loss = mel_l + dur_l
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        running.append((mel_l.item(), dur_l.item()))

        if step % args.log_every == 0:
            m = sum(r[0] for r in running) / len(running)
            d = sum(r[1] for r in running) / len(running)
            running = []
            print(f"step {step} | mel L1 {m:.3f} | dur MSE {d:.3f} | "
                  f"{(time.time() - start) / 60:.1f} min", flush=True)
        if step % args.save_every == 0:
            save()
            v = validate()
            if v:
                print(f"step {step} | validation mel L1 {v[0]:.3f} | dur MSE {v[1]:.3f}", flush=True)

    save()
    v = validate()
    if v:
        print(f"final step {step} | validation mel L1 {v[0]:.3f} | dur MSE {v[1]:.3f}")
    print(f"Saved {args.ckpt} at step {step}")


if __name__ == "__main__":
    main()
