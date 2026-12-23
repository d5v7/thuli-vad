"""Compact waveform classifier. No pretrained weights are included."""
import torch
from torch import nn


class ThuliVAD(nn.Module):
    """Classify one 32 ms, 16 kHz frame; output a speech logit."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 9, stride=4, padding=4), nn.ReLU(),
            nn.Conv1d(16, 24, 7, stride=4, padding=3), nn.ReLU(),
            nn.Conv1d(24, 32, 5, stride=4, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, 1),
        )

    def forward(self, audio):
        return self.net(audio.unsqueeze(1)).squeeze(1)
