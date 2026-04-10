"""
inspect_ptbxl.py
Run this FIRST to see your exact Kaggle PTB-XL folder structure.
Usage: python inspect_ptbxl.py /path/to/your/ptbxl/folder
"""
import os, sys

if len(sys.argv) < 2:
    print("Usage: python inspect_ptbxl.py /path/to/ptbxl")
    sys.exit(1)

root = sys.argv[1]
print(f"\nInspecting: {root}")
print(f"Exists: {os.path.exists(root)}")
print(f"\nTop-level contents:")
for item in sorted(os.listdir(root)):
    fp = os.path.join(root, item)
    if os.path.isdir(fp):
        sub = os.listdir(fp)
        print(f"  [DIR]  {item}/  ({len(sub)} items)")
        for s in sorted(sub)[:5]:
            print(f"           {s}")
        if len(sub) > 5: print(f"           ... {len(sub)-5} more")
    else:
        sz = os.path.getsize(fp)/1e6
        print(f"  [FILE] {item}  ({sz:.1f} MB)")

# Look for key files
print("\nSearching for key PTB-XL files...")
for root_dir, dirs, files in os.walk(root):
    for f in files:
        if f in ("ptbxl_database.csv","scp_statements.csv","12sl_statements.csv"):
            print(f"  FOUND: {os.path.join(root_dir, f)}")
        if f.endswith(".hea"):
            fp = os.path.join(root_dir, f)
            rel = os.path.relpath(fp, root)
            print(f"  SAMPLE .hea: {rel}")
            break   # just show one
    # stop after finding records
    if any(f.endswith(".hea") for f in files):
        break
