"""Lightweight dialect-ID head: log-mel -> dilated TDNN -> attentive statistics pooling.

Design choice: a *separate* small classifier instead of prepending dialect tokens to the ASR
target. Kumar et al. (Interspeech 2025) report that text-prefix DID methods degrade ASR when the
dialect guess is wrong; a decoupled head cannot corrupt the transcript, costs 729,796 params, and
its output can later condition ASR (adapters / codebooks) once that is shown to help.

Known risk: with only ~2k RESPIN speakers the head can learn speaker/channel identity instead of
dialect. Train and test on speaker-disjoint splits and report a speaker-shuffled control.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy.typing as npt
import torch
from torch import Tensor, nn


@dataclass(slots=True)
class DialectHeadConfig:
    n_mels: int = 80
    channels: int = 256
    embed_dim: int = 192
    n_classes: int = 4
    sample_rate: int = 16000
    dropout: float = 0.1


class _TDNNBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation, padding=dilation * (kernel - 1) // 2)
        self.bn = nn.BatchNorm1d(c_out)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.drop(self.act(self.bn(self.conv(x))))


class AttentiveStatsPool(nn.Module):
    """Mask-aware attentive mean+std pooling over time."""

    def __init__(self, channels: int, hidden: int = 128) -> None:
        super().__init__()
        self.attn = nn.Sequential(nn.Conv1d(channels, hidden, 1), nn.Tanh(), nn.Conv1d(hidden, channels, 1))

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        # x: (B, C, T); mask: (B, T) bool, True = valid frame
        logits = self.attn(x)
        if mask is not None:
            logits = logits.masked_fill(~mask[:, None, :], float("-inf"))
        w = torch.softmax(logits, dim=-1)
        mu = torch.sum(w * x, dim=-1)
        var = torch.sum(w * x * x, dim=-1) - mu * mu
        return torch.cat([mu, torch.sqrt(var.clamp(min=1e-6))], dim=-1)


class DialectHead(nn.Module):
    def __init__(self, cfg: DialectHeadConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or DialectHeadConfig()
        c = self.cfg.channels
        self.frontend: nn.Module | None = None  # built lazily so the module imports without torchaudio
        self.blocks = nn.Sequential(
            _TDNNBlock(self.cfg.n_mels, c, 5, 1, self.cfg.dropout),
            _TDNNBlock(c, c, 3, 2, self.cfg.dropout),
            _TDNNBlock(c, c, 3, 3, self.cfg.dropout),
            _TDNNBlock(c, c, 1, 1, self.cfg.dropout),
        )
        self.pool = AttentiveStatsPool(c)
        self.embed = nn.Sequential(nn.Linear(2 * c, self.cfg.embed_dim), nn.BatchNorm1d(self.cfg.embed_dim))
        self.classifier = nn.Linear(self.cfg.embed_dim, self.cfg.n_classes)

    def features(self, wav: Tensor) -> Tensor:
        """(B, samples) -> per-utterance mean-normalised log-mel (B, n_mels, frames)."""
        if self.frontend is None:
            import torchaudio

            self.frontend = torchaudio.transforms.MelSpectrogram(
                sample_rate=self.cfg.sample_rate, n_fft=400, hop_length=160, n_mels=self.cfg.n_mels
            ).to(wav.device)
        mel = torch.log(self.frontend(wav) + 1e-6)
        return mel - mel.mean(dim=-1, keepdim=True)

    def forward(self, feats: Tensor, mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """feats: (B, n_mels, T). Returns (logits, embedding)."""
        h = self.blocks(feats)
        emb = self.embed(self.pool(h, mask))
        return self.classifier(emb), emb

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class DialectClassifier:
    """Inference wrapper used by the pipeline."""

    def __init__(self, checkpoint: str, labels: list[str], device: str = "cpu") -> None:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        cfg = DialectHeadConfig(**state.get("config", {}))
        if cfg.n_classes != len(labels):
            raise ValueError(f"checkpoint has {cfg.n_classes} classes but config lists {len(labels)} labels")
        self.model = DialectHead(cfg).to(device).eval()
        self.model.load_state_dict(state["model"], strict=False)  # frontend buffers are rebuilt
        self.labels = labels
        self.device = device

    @torch.inference_mode()
    def predict(self, wav_np: npt.ArrayLike) -> tuple[str, float, dict[str, float]]:
        wav = torch.as_tensor(wav_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits, _ = self.model(self.model.features(wav))
        probs = torch.softmax(logits, dim=-1).squeeze(0).tolist()
        k = int(max(range(len(probs)), key=probs.__getitem__))
        return self.labels[k], float(probs[k]), dict(zip(self.labels, map(float, probs), strict=True))
