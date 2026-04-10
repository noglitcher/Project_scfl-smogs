"""
federated/server.py
KEY FIX: SERVER_LR applied to aggregated delta before updating global model.

Without SERVER_LR=1.0 (previous):
  new_params = old_params + avg(all_deltas)
  → avg(10 clients × 120 gradient steps × LR=2e-3) = enormous delta
  → pre-trained model destroyed at round 1 → MTA=0.20 forever

With SERVER_LR=0.3 (fixed):
  new_params = old_params + 0.3 × avg(all_deltas)
  → conservative update, preserves pre-trained knowledge
  → model improves round-by-round from val_acc=0.46 upward
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.cnn_1d import ECG_CNN1D, accuracy
from config import (N_CLASSES, DEVICE, SHAPLEY_WARMUP, SHAPLEY_INTERVAL,
                    PRETRAIN_EPOCHS, PRETRAIN_LR, BATCH_SIZE, SERVER_LR)

PRETRAIN_CACHE = None   # set externally by main.py


class FederatedServer:
    def __init__(self, X_val, y_val, gatekeeper=None, device=DEVICE):
        self.model            = ECG_CNN1D(N_CLASSES).to(device)
        self.X_val            = X_val
        self.y_val            = y_val
        self.gk               = gatekeeper
        self.device           = device
        self.logs             = []
        self.quarantine_store = []
        self._last_q          = set()
        self._last_phi        = {}

    def pretrain(self, epochs=PRETRAIN_EPOCHS, lr=PRETRAIN_LR,
                 save_path=None, load_path=None):
        """Pre-train on D_val. Load from cache if available."""
        if load_path and os.path.exists(load_path):
            state = torch.load(load_path, map_location=self.device,
                               weights_only=True)
            self.model.load_state_dict(state)
            vacc = accuracy(self.model, self.X_val, self.y_val,
                            device=self.device)
            print(f"  [Pre-train] Loaded cache → val_acc={vacc:.4f}")
            return vacc

        print(f"  [Pre-train] {epochs} epochs on D_val "
              f"({len(self.y_val)} samples)...")
        torch.manual_seed(42)
        self.model = ECG_CNN1D(N_CLASSES).to(self.device)

        crit = nn.CrossEntropyLoss()
        opt  = optim.Adam(self.model.parameters(), lr=lr, weight_decay=0)
        dl   = DataLoader(
            TensorDataset(self.X_val.to(self.device),
                          self.y_val.to(self.device)),
            batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

        self.model.train()
        for epoch in range(epochs):
            for xb, yb in dl:
                opt.zero_grad()
                crit(self.model(xb), yb).backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()

        vacc = accuracy(self.model, self.X_val, self.y_val,
                        device=self.device)
        print(f"  [Pre-train] Done → val_acc={vacc:.4f}")

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(self.model.state_dict(), save_path)
            print(f"  [Pre-train] Saved → {save_path}")

        return vacc

    def flat(self):
        return self.model.get_flat().cpu()

    def aggregate(self, updates, rnd, use_gk=True):
        updates = [u for u in updates if u["n"] > 0]
        phi = {}; quarantined = set(); run_gk = False

        if use_gk and self.gk is not None:
            run_gk = (rnd > SHAPLEY_WARMUP) and (rnd % SHAPLEY_INTERVAL == 0)
            if run_gk:
                trusted, quarantined, phi = self.gk.evaluate(
                    self.flat(), updates)
                self._last_q   = quarantined
                self._last_phi = phi
            else:
                quarantined = self._last_q
                phi         = self._last_phi
                trusted     = [u for u in updates
                               if u["cid"] not in quarantined]
            for u in updates:
                if u["cid"] in quarantined:
                    self.quarantine_store.append({
                        "cid":   u["cid"],
                        "delta": u["delta"],
                        "rnd":   rnd,
                    })
        else:
            trusted = updates

        if not trusted:
            print(f"  [WARN] all quarantined at round {rnd}")
            return phi, quarantined

        total = sum(u["n"] for u in trusted)
        agg   = sum(u["delta"] * (u["n"] / total) for u in trusted)

        # KEY FIX: apply server-side learning rate to prevent client drift
        # SERVER_LR=0.3 means only 30% of avg delta applied per round
        new_params = self.flat() + SERVER_LR * agg
        self.model.set_flat(new_params.to(self.device))

        vacc = accuracy(self.model, self.X_val, self.y_val,
                        device=self.device)
        self.logs.append({
            "round":         rnd,
            "val_acc":       vacc,
            "n_trusted":     len(trusted),
            "n_quarantined": len(quarantined),
            "gk_ran":        run_gk,
        })
        return phi, quarantined
