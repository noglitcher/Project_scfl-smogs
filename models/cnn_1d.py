"""
models/cnn_1d.py
FIX: Removed inplace=True from ReLU (MPS safety).
FIX: Removed FocalLoss — dataset is balanced (20% each class after preprocessing).
     Focal loss provides zero benefit on balanced data and interacted badly
     with small LR + weight decay in FL context.
FIX: Dropout reduced 0.4 → 0.3 (less aggressive for 5-epoch FL rounds).
"""
import torch
import torch.nn as nn
import copy


class _ResBlock(nn.Module):
    def __init__(self, ch, k):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k // 2, bias=False),
            nn.BatchNorm1d(ch),
            nn.ReLU(inplace=False),          # FIX: inplace=False for MPS safety
            nn.Conv1d(ch, ch, k, padding=k // 2, bias=False),
            nn.BatchNorm1d(ch),
        )
        self.relu = nn.ReLU(inplace=False)   # FIX: inplace=False

    def forward(self, x):
        return self.relu(self.net(x) + x)


class ECG_CNN1D(nn.Module):
    """
    1D-CNN with residual blocks for 5-class PTB-XL ECG classification.
    Input : (B, 1, 187)
    Output: (B, 5)
    ~75k parameters
    """
    def __init__(self, n_classes=5, dropout=0.3):   # FIX: dropout 0.4 → 0.3
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, 7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=False),
            nn.MaxPool1d(2),
        )
        self.block1 = nn.Sequential(_ResBlock(32, 5), nn.MaxPool1d(2))
        self.expand = nn.Sequential(
            nn.Conv1d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=False),
        )
        self.block2 = nn.Sequential(_ResBlock(64, 3), nn.MaxPool1d(2))
        self.block3 = nn.Sequential(
            nn.Conv1d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.stem(x)
        x = self.block1(x)
        x = self.expand(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.head(x)

    def get_flat(self):
        return torch.cat([p.data.view(-1) for p in self.parameters()])

    def set_flat(self, v):
        i = 0
        for p in self.parameters():
            n = p.numel()
            p.data.copy_(v[i:i + n].view_as(p))
            i += n

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def clone(self, device="cpu"):
        return copy.deepcopy(self).to(device)


@torch.no_grad()
def accuracy(model, X, y, device="cpu", bs=512):
    model.eval()
    ok = tot = 0
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(device)
        yb = y[i:i + bs].to(device)
        ok  += (model(xb).argmax(1) == yb).sum().item()
        tot += len(yb)
    return ok / tot if tot else 0.0


@torch.no_grad()
def per_class_accuracy(model, X, y, n_classes=5, device="cpu", bs=512):
    model.eval()
    correct = [0] * n_classes
    total   = [0] * n_classes
    for i in range(0, len(X), bs):
        xb    = X[i:i + bs].to(device)
        yb    = y[i:i + bs].to(device)
        preds = model(xb).argmax(1)
        for c in range(n_classes):
            mask = yb == c
            correct[c] += (preds[mask] == c).sum().item()
            total[c]   += mask.sum().item()
    return [correct[c] / max(total[c], 1) for c in range(n_classes)]
