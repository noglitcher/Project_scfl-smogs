"""
evaluation/metrics.py
FIX 4: measure_smogs_efficacy does before/after on the SAME model.
Added per-class accuracy for 5-class reporting.
"""
import torch,numpy as np,sys,os
from sklearn.metrics import f1_score,confusion_matrix,classification_report
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.poison_injector import add_trigger
from config import BACKDOOR_TARGET,CLASS_NAMES,DEVICE,BATCH_SIZE

@torch.no_grad()
def _pred(model,X,device=DEVICE,bs=512):
    model.eval(); out=[]
    for i in range(0,len(X),bs):
        out.append(model(X[i:i+bs].to(device)).argmax(1).cpu())
    return torch.cat(out)

def mta(model,X,y,device=DEVICE):
    return (_pred(model,X,device)==y).float().mean().item()

def bsr(model,X,y,target=BACKDOOR_TARGET,device=DEVICE):
    mask=y!=target
    if mask.sum()==0: return 0.0
    return (_pred(model,add_trigger(X[mask]),device)==target).float().mean().item()

def asr(model,X,y,src=1,tgt=0,device=DEVICE):
    mask=y==src
    if mask.sum()==0: return 0.0
    return (_pred(model,X[mask],device)==tgt).float().mean().item()

def report(model,X,y,attack_type=None,device=DEVICE,verbose=True):
    from config import N_CLASSES
    yn=y.numpy(); pn=_pred(model,X,device).numpy()
    acc  =float((pn==yn).mean())
    f1m  =f1_score(yn,pn,average="macro",    zero_division=0)
    f1w  =f1_score(yn,pn,average="weighted", zero_division=0)
    cm   =confusion_matrix(yn,pn,labels=list(range(N_CLASSES)))
    cls_acc=[]
    for c in range(N_CLASSES):
        mask=yn==c
        cls_acc.append(float((pn[mask]==c).mean()) if mask.sum()>0 else 0.0)
    b=bsr(model,X,y,device=device) if attack_type=="backdoor" else None
    a=asr(model,X,y,device=device) if attack_type in("label_flipping","stealth") else None
    if verbose:
        print(f"    MTA={acc:.4f}  Macro-F1={f1m:.4f}")
        for c,cn in enumerate(CLASS_NAMES):
            print(f"      {cn}: {cls_acc[c]:.4f}",end="  ")
        print()
        if b is not None: print(f"    BSR={b:.4f}")
        if a is not None: print(f"    ASR={a:.4f}")
    return {"mta":acc,"f1_macro":f1m,"f1_weighted":f1w,
            "cls_acc":cls_acc,"bsr":b,"asr":a,"cm":cm}

def measure_smogs_efficacy(scrubber,model,poison_entries,phi_scores,
                            X_test,y_test,attack_type,device=DEVICE):
    """FIX 4: Correct before/after on the SAME model."""
    b_before=bsr(model,X_test,y_test,device=device) if attack_type=="backdoor" else None
    a_before=asr(model,X_test,y_test,device=device) if attack_type in("label_flipping","stealth") else None
    mta_before=mta(model,X_test,y_test,device=device)

    scrubbed,lat,log=scrubber.scrub(model,poison_entries,phi_scores)

    b_after=bsr(scrubbed,X_test,y_test,device=device) if attack_type=="backdoor" else None
    a_after=asr(scrubbed,X_test,y_test,device=device) if attack_type in("label_flipping","stealth") else None
    mta_after=mta(scrubbed,X_test,y_test,device=device)

    return scrubbed,{
        "latency_ms":lat,
        "BSR_before":b_before or 0.0,"BSR_after":b_after or 0.0,
        "ASR_before":a_before or 0.0,"ASR_after":a_after or 0.0,
        "MTA_before":mta_before,     "MTA_after":mta_after,
    }
