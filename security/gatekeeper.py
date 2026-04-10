"""
security/gatekeeper.py
FIX 5: Adaptive τ using median - 2.5*MAD per round.
Robust to outliers, calibrated to actual score distribution.
"""
import torch,numpy as np,sys,os
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.cnn_1d import ECG_CNN1D,accuracy
from config import SHAPLEY_TAU,TAU_LIST,N_CLASSES,DEVICE

class LOOShapleyGatekeeper:
    def __init__(self,X_val,y_val,tau=SHAPLEY_TAU,device=DEVICE):
        self.X_val=X_val; self.y_val=y_val; self.tau=tau; self.device=device

    def _acc(self,flat):
        m=ECG_CNN1D(N_CLASSES).to(self.device)
        m.set_flat(flat.to(self.device))
        return accuracy(m,self.X_val,self.y_val,device=self.device)

    def _adaptive_tau(self,scores):
        vals=np.array(list(scores.values()))
        if len(vals)<4: return self.tau
        med=np.median(vals)
        mad=np.median(np.abs(vals-med))
        return float(np.clip(med-2.5*mad,-0.10,0.0))

    def evaluate(self,global_flat,updates):
        if not updates: return [],[],{}
        deltas=[u["delta"] for u in updates]
        grand =torch.stack(deltas).mean(0)
        acc_g =self._acc(global_flat.cpu()+grand)
        scores={}
        for u in updates:
            others=[d for j,d in enumerate(deltas) if updates[j]["cid"]!=u["cid"]]
            if others:
                loo=torch.stack(others).mean(0)
                phi=acc_g-self._acc(global_flat.cpu()+loo)
            else: phi=0.0
            scores[u["cid"]]=phi
        eff_tau=self._adaptive_tau(scores)
        quarantined=set(); trusted=[]
        for u in updates:
            if scores[u["cid"]]<eff_tau: quarantined.add(u["cid"])
            else: trusted.append(u)
        return trusted,quarantined,scores

def multi_krum(updates,n_att=3):
    if len(updates)<=n_att+2: return updates
    D=torch.stack([u["delta"] for u in updates]); n=len(D)
    sc=[sum(sorted([(D[i]-D[j]).norm().item()**2
                    for j in range(n) if j!=i])[:max(1,n-n_att-2)])
        for i in range(n)]
    best=sorted(range(n),key=lambda i:sc[i])[:max(1,n-n_att)]
    return [updates[i] for i in best]

def tau_sweep(global_flat,updates,X_val,y_val,device=DEVICE):
    out={}
    for tau in TAU_LIST:
        gk=LOOShapleyGatekeeper(X_val,y_val,tau=tau,device=device)
        tr,q,sc=gk.evaluate(global_flat,updates)
        out[tau]={"n_quarantined":len(q),"n_trusted":len(tr),"scores":sc}
    return out
