# src/audio/audio_model.py
import torch
import torch.nn as nn

class SimpleAudioNet(nn.Module):
    def __init__(self, in_dim=80, hidden=128, out_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, hidden//2),
            nn.ReLU(),
            nn.Linear(hidden//2, out_dim)
        )

    def forward(self, x):
        return self.net(x)
