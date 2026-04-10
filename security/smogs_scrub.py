"""security/smogs_scrub.py"""
import torch,torch.nn as nn,time,copy,sys,os
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.cnn_1d import ECG_CNN1D,accuracy
from config import SMOGS_LR,SMOGS_STEPS,SMOGS_LAMBDA,N_CLASSES,DEVICE,BATCH_SIZE

def _grad_val(model,X_val,y_val,device):
    model.train(); model.zero_grad(); crit=nn.CrossEntropyLoss()
    nb=max(1,len(X_val)//BATCH_SIZE)
    for i in range(0,len(X_val),BATCH_SIZE):
        xb=X_val[i:i+BATCH_SIZE].to(device); yb=y_val[i:i+BATCH_SIZE].to(device)
        (crit(model(xb),yb)/nb).backward()
    g=[p.grad.view(-1).detach().cpu() if p.grad is not None
       else torch.zeros(p.numel()) for p in model.parameters()]
    model.zero_grad(); return torch.cat(g)

class SMOGSScrubber:
    def __init__(self,X_val,y_val,device=DEVICE):
        self.X_val=X_val; self.y_val=y_val; self.device=device

    def scrub(self,model,poison_entries,phi_scores):
        t0=time.perf_counter()
        m=copy.deepcopy(model).to(self.device)
        g=_grad_val(m,self.X_val,self.y_val,self.device)
        gn=(g@g).item()+1e-12
        for e in poison_entries:
            delta=e["delta"].float(); phi=abs(phi_scores.get(e["cid"],0.0))
            proj=(delta@g).item()/gn*g
            orth=delta-proj
            mu=SMOGS_LAMBDA*(1+phi)
            th=m.get_flat().cpu()
            for s in range(SMOGS_STEPS):
                th=th-mu*(SMOGS_LR/(1+0.1*s))*orth
            m.set_flat(th.to(self.device))
        lat=(time.perf_counter()-t0)*1000
        return m,lat,{"latency_ms":lat,
                      "val_acc":accuracy(m,self.X_val,self.y_val,device=self.device),
                      "n_scrubbed":len(poison_entries)}

def fedEraser(model,X_train,y_train,edr=0.2,epochs=5,device=DEVICE):
    t0=time.perf_counter()
    g=torch.Generator(); g.manual_seed(0)
    n=len(X_train); idx=torch.randperm(n,generator=g)[:int(n*(1-edr))]
    Xr,yr=X_train[idx].to(device),y_train[idx].to(device)
    m=copy.deepcopy(model).to(device)
    opt=torch.optim.Adam(m.parameters(),lr=1e-3); crit=nn.CrossEntropyLoss()
    m.train()
    for _ in range(epochs):
        for i in range(0,len(Xr),BATCH_SIZE):
            opt.zero_grad()
            crit(m(Xr[i:i+BATCH_SIZE]),yr[i:i+BATCH_SIZE]).backward()
            opt.step()
    return (time.perf_counter()-t0)*1000

def retrain(X_train,y_train,n_rounds=10,device=DEVICE):
    t0=time.perf_counter()
    m=ECG_CNN1D(N_CLASSES).to(device)
    opt=torch.optim.Adam(m.parameters(),lr=1e-3); crit=nn.CrossEntropyLoss()
    Xd=X_train[:1000].to(device); yd=y_train[:1000].to(device); m.train()
    for _ in range(n_rounds*5):
        for i in range(0,len(Xd),BATCH_SIZE):
            opt.zero_grad()
            crit(m(Xd[i:i+BATCH_SIZE]),yd[i:i+BATCH_SIZE]).backward()
            opt.step()
    return (time.perf_counter()-t0)*1000
