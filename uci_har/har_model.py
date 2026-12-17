# rung a - the small conv1d edge baseline 
import torch
from torch import nn

import har_config as C


class RungA(nn.Module):
    def __init__(self, in_ch: int = 9, c1: int = 8, c2: int = 16,
                 n_classes: int = C.N_CLASSES, length: int = C.WINDOW_LEN):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_ch, c1, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(c1, c2, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.flat_dim = c2 * (length // 4)
        self.classifier = nn.Linear(self.flat_dim, n_classes)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(torch.flatten(x, 1))


class WideCNN(nn.Module):
    """Shared architecture for Rungs B and C."""

    def __init__(self, widths=(32, 64, 96)):
        super().__init__()
        layers = []
        inputs = len(C.CHANNELS)
        for index, width in enumerate(widths):
            if index:
                layers.append(nn.MaxPool1d(2))
            layers.extend([nn.Conv1d(inputs, width, 5, padding=2),
                           nn.BatchNorm1d(width), nn.ReLU()])
            inputs = width
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(inputs * (C.WINDOW_LEN // 4), C.N_CLASSES)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def param_report(model: nn.Module) -> dict:
    # counts params total, in the classifier, and per layer
    total = sum(p.numel() for p in model.parameters())
    clf = sum(p.numel() for p in model.classifier.parameters())
    per_layer = {name: sum(p.numel() for p in mod.parameters())
                 for name, mod in model.named_modules()
                 if isinstance(mod, (nn.Conv1d, nn.BatchNorm1d, nn.Linear))}
    return {
        "total_params": total,
        "classifier_params": clf,
        "classifier_share": clf / total,
        "per_layer_params": per_layer,
    }
