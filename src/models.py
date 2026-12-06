"""Target/shadow architectures (owner: Hadiya). Areej adds CNN details, Roohi adds MLP details."""
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Fully connected net for tabular data. Returns LOGITS (softmax is applied in get_predictions)."""
    def __init__(self, in_dim, n_classes, hidden=(512, 256)):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class SmallCNN(nn.Module):
    """Layer names and sizes inferred from Areej's cifar10_target.pth state_dict.
    ASSUMPTIONS (cannot be read from weights): ReLU activations, MaxPool2d(2), 3x3 convs with padding=1.
    Areej must confirm against her training notebook."""
    def __init__(self, n_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, n_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.flatten(1)
        return self.fc2(F.relu(self.fc1(x)))


def build_model(cfg):
    """cfg is a plain dict (JSON-friendly): {'arch': 'mlp'|'cnn', ...}"""
    if cfg["arch"] == "mlp":
        return MLP(cfg["in_dim"], cfg["n_classes"], tuple(cfg.get("hidden", (512, 256))))
    if cfg["arch"] == "cnn":
        return SmallCNN(cfg["n_classes"])
    raise ValueError(f"unknown arch {cfg['arch']}")