"""Train the dialect head on a manifest with ``dialect`` labels (RESPIN D1..D4).

    python -m telugu_asr.dialect.train --train data/manifests/respin_te_train.jsonl \
        --dev data/manifests/respin_te_dev.jsonl --out checkpoints/dialect_head.pt

Reports balanced accuracy (macro recall) and the confusion matrix: plain accuracy hides a
collapsed minority dialect. Labels absent from the train manifest are an error.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from telugu_asr.audio.io import load_audio
from telugu_asr.data.manifest import Utterance, read_manifest
from telugu_asr.dialect.model import DialectHead, DialectHeadConfig


class DialectDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(self, utts: list[Utterance], labels: list[str], crop_s: float | None, sr: int = 16000) -> None:
        self.utts = [u for u in utts if u.dialect in labels]
        dropped = len(utts) - len(self.utts)
        if dropped:
            print(f"[dialect] dropped {dropped} utterances with missing/unknown dialect")
        self.lab = {lab: i for i, lab in enumerate(labels)}
        self.crop = int(crop_s * sr) if crop_s else None
        self.sr = sr

    def __len__(self) -> int:
        return len(self.utts)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        u = self.utts[i]
        wav = load_audio(u.audio_filepath, self.sr)
        if self.crop and len(wav) > self.crop:
            s = random.randint(0, len(wav) - self.crop)
            wav = wav[s : s + self.crop]
        return torch.from_numpy(wav), self.lab[str(u.dialect)]


def collate(batch: list[tuple[torch.Tensor, int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lens = torch.tensor([len(w) for w, _ in batch])
    wav = torch.zeros(len(batch), int(lens.max()))
    for i, (w, _) in enumerate(batch):
        wav[i, : len(w)] = w
    return wav, lens, torch.tensor([y for _, y in batch])


def frame_mask(lens: torch.Tensor, n_frames: int, hop: int = 160) -> torch.Tensor:
    f = torch.clamp(lens // hop + 1, max=n_frames)
    return torch.arange(n_frames)[None, :] < f[:, None]


def evaluate(model: DialectHead, loader: DataLoader, n_classes: int, device: str) -> tuple[float, list[list[int]]]:
    model.eval()
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    with torch.inference_mode():
        for wav, lens, y in loader:
            feats = model.features(wav.to(device))
            mask = frame_mask(lens, feats.shape[-1]).to(device)
            pred = model(feats, mask)[0].argmax(-1).cpu()
            for t, p in zip(y.tolist(), pred.tolist(), strict=True):
                cm[t, p] += 1
    recall = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    return float(recall.mean()), cm.tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", nargs="+", default=["D1", "D2", "D3", "D4"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--crop-s", type=float, default=4.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_utts, dev_utts = read_manifest(args.train), read_manifest(args.dev)
    present = {u.dialect for u in train_utts}
    absent = [lab for lab in args.labels if lab not in present]
    if absent:
        raise SystemExit(f"labels {absent} have no training data")
    spk_overlap = {u.speaker for u in train_utts} & {u.speaker for u in dev_utts}
    if spk_overlap:
        print(f"[dialect] WARNING: {len(spk_overlap)} speakers overlap train/dev; DID accuracy will be inflated")

    cfg = DialectHeadConfig(n_classes=len(args.labels))
    model = DialectHead(cfg).to(args.device)
    print(f"[dialect] params: {model.num_parameters():,}")
    train_ds = DialectDataset(train_utts, args.labels, args.crop_s)
    tr = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=4,
    )
    dv = DataLoader(DialectDataset(dev_utts, args.labels, None), batch_size=8, collate_fn=collate, num_workers=2)

    # Class-balanced loss: RESPIN clean hours are 348.78/333.28/331.65/290.27 (D1..D4).
    counts = np.bincount([train_ds.lab[str(u.dialect)] for u in train_ds.utts], minlength=len(args.labels))
    weights = torch.tensor(counts.sum() / np.maximum(counts, 1) / len(counts), dtype=torch.float32, device=args.device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(tr))

    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        for wav, lens, y in tr:
            feats = model.features(wav.to(args.device))
            mask = frame_mask(lens, feats.shape[-1]).to(args.device)
            loss = loss_fn(model(feats, mask)[0], y.to(args.device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
        bacc, cm = evaluate(model, dv, len(args.labels), args.device)
        print(json.dumps({"epoch": epoch, "dev_balanced_acc": round(bacc, 4), "confusion": cm}))
        if bacc > best:
            best = bacc
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            state = {k: v for k, v in model.state_dict().items() if not k.startswith("frontend.")}
            torch.save(
                {
                    "model": state,
                    "config": asdict(cfg),
                    "labels": args.labels,
                    "dev_balanced_acc": bacc,
                    "confusion": cm,
                },
                args.out,
            )
    print(f"[dialect] best dev balanced accuracy {best:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
