"""
federated/client_node.py

ROOT CAUSE FIXES:
  1. FocalLoss REMOVED → standard CrossEntropyLoss with inverse-freq weights.
     Dataset is balanced (20% each class). Focal loss on balanced data =
     standard CE with extra instability. No benefit, only harm.

  2. CosineAnnealingLR REMOVED → no scheduler.
     In FL, each round starts from the global model (new state).
     CosineAnnealing decays LR to near-zero by epoch 3/5 every round.
     With LOCAL_LR=5e-4 and decay to 5e-5, weight_decay (1e-4) exceeded
     effective gradient magnitude → weights collapsed toward zero →
     model predicted one class (MTA=0.2) forever.

  3. weight_decay REMOVED → 0.
     Was 1e-4 which dominated gradients at low LR. Removed entirely.
     Regularisation is provided by Dropout(0.3) in the model.

These three changes are the complete fix. No other modifications needed.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.cnn_1d import ECG_CNN1D
from data.poison_injector import attack as do_attack
from config import LOCAL_EPOCHS, LOCAL_LR, BATCH_SIZE, DEVICE, N_CLASSES


def _class_weights(y):
    """Inverse-frequency weights for CrossEntropyLoss."""
    counts = y.bincount(minlength=N_CLASSES).float().clamp(min=1)
    w = 1.0 / counts
    return (w / w.sum()) * N_CLASSES


class ClientNode:
    def __init__(self, cid, X, y,
                 attacker=False, attack_type=None, device=DEVICE):
        self.cid         = cid
        self.X           = X
        self.y           = y
        self.attacker    = attacker
        self.attack_type = attack_type
        self.device      = device
        self.n           = len(y)

    def train(self, global_flat, benign_norm=1.0):
        if self.n == 0:
            return {
                "cid":      self.cid,
                "delta":    torch.zeros_like(global_flat),
                "n":        0,
                "acc":      0.0,
                "cls_acc":  [0.0] * N_CLASSES,
                "attacker": self.attacker,
            }

        model = ECG_CNN1D(N_CLASSES).to(self.device)
        model.set_flat(global_flat.clone())
        theta0 = global_flat.clone()

        Xt = self.X.to(self.device)
        yt = self.y.to(self.device)

        # Data-level poisoning
        if self.attacker and self.attack_type in (
                "label_flipping", "backdoor", "stealth"):
            r  = do_attack(self.attack_type, Xt.cpu(), yt.cpu(),
                           seed=self.cid)
            Xt = r["X"].to(self.device)
            yt = r["y"].to(self.device)

        # FIX 1: Standard CrossEntropyLoss (no FocalLoss)
        # FIX 3: No weight_decay (was 1e-4, dominated gradients)
        weights = _class_weights(yt).to(self.device)
        crit    = nn.CrossEntropyLoss(weight=weights)
        opt     = optim.Adam(model.parameters(),
                             lr=LOCAL_LR,
                             weight_decay=0)     # FIX 3: 0 weight decay

        # FIX 2: No scheduler — constant LR throughout all epochs
        bs = min(BATCH_SIZE, self.n)
        dl = DataLoader(TensorDataset(Xt, yt),
                        batch_size=bs, shuffle=True, drop_last=False)

        model.train()
        for _ in range(LOCAL_EPOCHS):
            for xb, yb in dl:
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                opt.step()
        # FIX 2: No sched.step()

        delta = model.get_flat().cpu() - theta0

        # Gradient-level poisoning (after training)
        if self.attacker:
            r     = do_attack(self.attack_type, Xt.cpu(), yt.cpu(),
                              delta=delta, benign_norm=benign_norm,
                              seed=self.cid)
            delta = r["delta"]

        model.eval()
        with torch.no_grad():
            preds = model(self.X.to(self.device)).argmax(1)
            ydev  = self.y.to(self.device)
            acc   = (preds == ydev).float().mean().item()
            cls_acc = [
                ((preds == ydev) * (ydev == c)).sum().item() /
                max((ydev == c).sum().item(), 1)
                for c in range(N_CLASSES)
            ]

        return {
            "cid":      self.cid,
            "delta":    delta,
            "n":        self.n,
            "acc":      acc,
            "cls_acc":  cls_acc,
            "attacker": self.attacker,
        }
