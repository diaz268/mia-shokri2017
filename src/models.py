import torch.nn as nn

class SmallCNN(nn.Module):
    """For CIFAR images (3 x 32 x 32)."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(),
            nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))   # raw scores (logits)

class MLP(nn.Module):
    """For tabular data like Purchase-100 (a row of numbers)."""
    def __init__(self, in_dim, num_classes, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, num_classes))

    def forward(self, x):
        return self.net(x)

def make_model(cfg):
    """cfg is a dict, e.g. {'arch': 'cnn', 'num_classes': 10}
    or {'arch': 'mlp', 'in_dim': 600, 'num_classes': 100}"""
    if cfg["arch"] == "cnn":
        return SmallCNN(cfg["num_classes"])
    return MLP(cfg["in_dim"], cfg["num_classes"], cfg.get("hidden", 128))