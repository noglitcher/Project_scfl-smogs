"""
data/dataset_loader.py
Loads processed_ptbxl.pt — same {X,y} dict format as before.
FIX 2: Val set is stratified to match training class distribution.
FIX 3: Hard min/max per client.
"""
import os,sys,torch,numpy as np
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (DATA_DIR,FILENAME,N_VAL,N_CLASSES,RANDOM_SEED,
                    N_CLIENTS,MIN_SAMPLES_PER_CLIENT,MAX_SAMPLES_PER_CLIENT)

def load_ptbxl():
    fp = os.path.join(DATA_DIR, FILENAME)
    if not os.path.exists(fp):
        raise FileNotFoundError(
            f"\nFile not found: {fp}\n"
            f"Run the preprocessor first:\n"
            f"  python preprocess_ptbxl.py "
            f"--ptbxl_dir {DATA_DIR.replace('ptbxl_processed','ptbxl_raw')} "
            f"--out_dir {DATA_DIR}")

    d = torch.load(fp, map_location="cpu")
    X = d["X"].float()   # (N, 1, 187)
    y = d["y"].long()    # (N,)
    meta = d.get("meta", {})
    print(f"  Loaded  X={X.shape}  y={y.shape}")
    print(f"  Dataset: {meta.get('dataset','PTB-XL')}  "
          f"classes={meta.get('n_classes',N_CLASSES)}")

    # Per-sample z-score (signal already normalised per-beat in preprocessing
    # but we re-normalise globally to remove any preprocessing inconsistencies)
    mu  = X.mean(dim=-1, keepdim=True)
    std = X.std( dim=-1, keepdim=True).clamp(1e-8)
    X   = (X - mu) / std

    # Stratified 70/15/15 split
    rng = np.random.default_rng(RANDOM_SEED)
    tr_idx,va_idx,te_idx = [],[],[]
    for cls in range(N_CLASSES):
        idx = np.where(y.numpy()==cls)[0]; rng.shuffle(idx)
        n   = len(idx)
        if n == 0:
            print(f"  WARNING: class {cls} has 0 samples!"); continue
        nte = max(1,int(n*0.15)); nva = max(1,int(n*0.15))
        te_idx.extend(idx[:nte])
        va_idx.extend(idx[nte:nte+nva])
        tr_idx.extend(idx[nte+nva:])

    def _take(idx):
        t=torch.tensor(idx,dtype=torch.long); return X[t],y[t]

    Xtr,ytr = _take(tr_idx)
    Xva,yva = _take(va_idx)
    Xte,yte = _take(te_idx)

    # FIX 2: Golden val set — stratified to MATCH training distribution
    # Count class proportions in training set
    tr_counts = np.array([(ytr==c).sum().item() for c in range(N_CLASSES)],dtype=float)
    tr_props  = tr_counts / tr_counts.sum()
    n_per_cls = np.maximum(1,(tr_props*N_VAL).astype(int))
    # Fix rounding
    n_per_cls[-1] = N_VAL - n_per_cls[:-1].sum()
    n_per_cls = np.maximum(1, n_per_cls)

    gold=[]
    for cls in range(N_CLASSES):
        idx=(yva==cls).nonzero(as_tuple=True)[0]
        n_take=min(int(n_per_cls[cls]),len(idx))
        gold.append(idx[:n_take])
    gold   = torch.cat(gold)
    Xval,yval = Xva[gold],yva[gold]

    print(f"  Train={Xtr.shape}  Val={Xval.shape}  Test={Xte.shape}")
    bc = ytr.bincount(minlength=N_CLASSES).tolist()
    from config import CLASS_NAMES
    print(f"  Train class dist: { {CLASS_NAMES[i]:bc[i] for i in range(N_CLASSES)} }")
    bc_val = yval.bincount(minlength=N_CLASSES).tolist()
    print(f"  Val class dist  : { {CLASS_NAMES[i]:bc_val[i] for i in range(N_CLASSES)} }")
    return dict(X_train=Xtr,y_train=ytr,X_val=Xval,y_val=yval,X_test=Xte,y_test=yte)


def dirichlet_partition(X,y,n_clients=N_CLIENTS,alpha=0.5,seed=RANDOM_SEED):
    """
    FIX 3: Strict min/max per client.
    Prevents 6-sample clients that learn nothing.
    """
    rng   = np.random.default_rng(seed)
    y_np  = y.numpy()
    parts = [[] for _ in range(n_clients)]

    for cls in range(N_CLASSES):
        idx    = np.where(y_np==cls)[0]; rng.shuffle(idx)
        if len(idx)==0: continue
        props  = rng.dirichlet(alpha*np.ones(n_clients))
        splits = (props*len(idx)).astype(int)
        splits[-1]=len(idx)-splits[:-1].sum()
        cur=0
        for c,s in enumerate(splits):
            parts[c].extend(idx[cur:cur+s].tolist()); cur+=s

    # Enforce minimum
    pool=[]
    for c in range(n_clients):
        if len(parts[c])<MIN_SAMPLES_PER_CLIENT:
            pool.extend(parts[c]); parts[c]=[]
    if pool:
        rng.shuffle(pool)
        short=[c for c in range(n_clients) if len(parts[c])<MIN_SAMPLES_PER_CLIENT]
        if short:
            for i,s in enumerate(pool): parts[short[i%len(short)]].append(s)

    # Enforce maximum
    for c in range(n_clients):
        if len(parts[c])>MAX_SAMPLES_PER_CLIENT:
            rng.shuffle(parts[c]); parts[c]=parts[c][:MAX_SAMPLES_PER_CLIENT]

    result=[]
    for c in range(n_clients):
        idx=np.array(parts[c]); rng.shuffle(idx)
        t=torch.tensor(idx,dtype=torch.long)
        result.append((X[t],y[t]))

    sizes=[len(r[1]) for r in result]
    print(f"  Partition α={alpha}: sizes={sizes}  min={min(sizes)}  max={max(sizes)}")
    return result
