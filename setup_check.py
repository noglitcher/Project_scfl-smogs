"""setup_check.py — Run this before main.py"""
import sys,os,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="1"
torch.set_default_dtype(torch.float32)

print("="*60); print("  SCFL-SMOGS Final — Setup Check"); print("="*60)

# Packages
import numpy,pandas,sklearn,matplotlib,seaborn,scipy
print(f"[✓] torch={torch.__version__}  numpy={numpy.__version__}")
print(f"[✓] sklearn={sklearn.__version__}  scipy={scipy.__version__}")
print(f"[✓] MPS={torch.backends.mps.is_available()}")

try:
    import wfdb; print(f"[✓] wfdb={wfdb.__version__}  (for preprocessing)")
except ImportError:
    print("[!] wfdb not installed — needed for preprocessing only")
    print("    pip install wfdb")

# Dataset
from config import DATA_DIR,FILENAME,N_CLASSES,CLASS_NAMES
fp=os.path.join(DATA_DIR,FILENAME)
if not os.path.exists(fp):
    print(f"\n[✗] Dataset not found: {fp}")
    print(f"\n  You need to run the preprocessor first:")
    print(f"  python preprocess_ptbxl.py \\")
    print(f"    --ptbxl_dir /path/to/your/kaggle/ptbxl \\")
    print(f"    --out_dir   {DATA_DIR}")
    print(f"\n  To find your Kaggle folder structure first:")
    print(f"  python inspect_ptbxl.py /path/to/ptbxl")
    sys.exit(1)

d=torch.load(fp,map_location="cpu")
X,y=d["X"].float(),d["y"].long()
print(f"\n[✓] {FILENAME}  X={X.shape}  y={y.shape}")
print(f"[✓] Classes: {y.unique().tolist()}  (should be 0-4 for 5-class)")
bc=y.bincount(minlength=N_CLASSES)
for c,cn in enumerate(CLASS_NAMES):
    print(f"    {cn}: {int(bc[c]):5d} ({int(bc[c])/len(y)*100:.1f}%)")

# Loader
from data.dataset_loader import load_ptbxl,dirichlet_partition
data=load_ptbxl()
cd=dirichlet_partition(data["X_train"],data["y_train"],10,0.5)
sizes=[len(r[1]) for r in cd]
assert min(sizes)>=500, f"Client too small: {min(sizes)} — check MIN_SAMPLES_PER_CLIENT"
assert max(sizes)<=3000, f"Client too large: {max(sizes)}"
print(f"[✓] Partition sizes: min={min(sizes)}  max={max(sizes)}")

# Model
from models.cnn_1d import ECG_CNN1D
m=ECG_CNN1D(N_CLASSES)
o=m(torch.randn(4,1,187))
assert o.shape==(4,N_CLASSES)
print(f"[✓] ECG_CNN1D  params={m.n_params():,}  out={o.shape}")

print("\n"+"="*60)
print("  ALL PASSED")
print("  Quick test: python main.py --quick --verbose")
print("  Full run  : python main.py")
print("="*60)
