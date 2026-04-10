"""
data/poison_injector.py — 5-class version
FLIP_SRC=1 (MI) → FLIP_TGT=0 (NORM): missed heart attack — clinically critical.
BACKDOOR_TARGET=0 (NORM): trigger causes dangerous misclassification.
"""
import torch,sys,os
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (GRADIENT_SCALE,FLIP_SRC,FLIP_TGT,BACKDOOR_TARGET,
                    BACKDOOR_FREQ,BACKDOOR_AMP,BACKDOOR_RATE,STEALTH_SCALE,N_FEATURES)

def _trigger():
    t=torch.linspace(0,1,N_FEATURES)
    return BACKDOOR_AMP*torch.sin(2*torch.pi*BACKDOOR_FREQ*t)

def grad_scale(delta): return delta*GRADIENT_SCALE

def label_flip(y):
    yp=y.clone(); yp[yp==FLIP_SRC]=FLIP_TGT; return yp

def backdoor(X,y,seed=0):
    g=torch.Generator(); g.manual_seed(seed)
    Xp,yp=X.clone(),y.clone(); trig=_trigger()
    src=(y!=BACKDOOR_TARGET).nonzero(as_tuple=True)[0]
    if len(src)==0: src=torch.arange(len(y))
    n=max(1,int(len(src)*BACKDOOR_RATE))
    sel=src[torch.randperm(len(src),generator=g)[:n]]
    Xp[sel,0,:]=(Xp[sel,0,:]+trig).clamp(-3,3)
    yp[sel]=BACKDOOR_TARGET
    return Xp,yp

def add_trigger(X):
    Xp=X.clone(); Xp[:,0,:]=(Xp[:,0,:]+_trigger()).clamp(-3,3); return Xp

def stealth(delta,bn):
    return delta*(bn*STEALTH_SCALE/(delta.norm()+1e-12))

def attack(kind,X,y,delta=None,benign_norm=None,seed=0):
    res={"X":X.clone(),"y":y.clone(),
         "delta":delta.clone() if delta is not None else None}
    if kind=="gradient_scaling":
        if delta is not None: res["delta"]=grad_scale(delta)
    elif kind=="label_flipping": res["y"]=label_flip(y)
    elif kind=="backdoor":
        Xp,yp=backdoor(X,y,seed); res["X"]=Xp; res["y"]=yp
    elif kind=="stealth":
        res["y"]=label_flip(y)
        if delta is not None and benign_norm is not None:
            res["delta"]=stealth(delta,benign_norm)
    return res
