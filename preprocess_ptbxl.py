"""
preprocess_ptbxl.py
Converts raw Kaggle PTB-XL dataset into processed_ptbxl.pt
Output format: {'X': Tensor[N,1,187], 'y': Tensor[N], 'meta': dict}

Superclass mapping (5 classes):
  0 = NORM  (Normal)
  1 = MI    (Myocardial Infarction)
  2 = STTC  (ST/T Change)
  3 = CD    (Conduction Disturbance)
  4 = HYP   (Hypertrophy)

Usage:
  python preprocess_ptbxl.py --ptbxl_dir /path/to/ptbxl --out_dir /path/to/output
"""
import os, sys, argparse, ast
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, filtfilt, find_peaks
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")


# ── Superclass mapping ────────────────────────────────────────────
SUPERCLASS_MAP = {
    "NORM": 0, "MI": 1, "STTC": 2, "CD": 3, "HYP": 4
}
CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]


# ── Signal processing ─────────────────────────────────────────────
def bandpass_filter(signal, fs=500, low=0.5, high=40.0):
    """Bandpass filter: removes baseline wander and high-freq noise."""
    nyq = fs / 2.0
    b, a = butter(3, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, signal)


def detect_r_peaks(lead_ii, fs=500):
    """
    Pan-Tompkins inspired R-peak detection on Lead II.
    Returns indices of R-peaks.
    """
    # Derivative + square
    diff  = np.diff(lead_ii)
    sq    = diff ** 2
    # Moving window integration (150ms window)
    win   = int(0.15 * fs)
    kernel= np.ones(win) / win
    mwi   = np.convolve(sq, kernel, mode='same')
    # Find peaks with minimum distance 200ms (300bpm max)
    min_dist = int(0.20 * fs)
    height   = np.percentile(mwi, 60)
    peaks, _ = find_peaks(mwi, distance=min_dist, height=height)
    return peaks


def extract_beats(signal, r_peaks, fs=500, before_ms=90, after_ms=97):
    """
    Extracts fixed-length beat segments centred on R-peaks.
    before_ms=90ms + after_ms=97ms = 187 samples at 500Hz.
    Returns array of shape (n_beats, 187).
    """
    before = int(before_ms * fs / 1000)   # 45 samples at 500Hz
    after  = int(after_ms  * fs / 1000)   # 48 samples → total ~93 but we target 187
    # Recalculate to hit exactly 187
    total  = 187
    before = total // 2
    after  = total - before

    beats = []
    for r in r_peaks:
        start = r - before
        end   = r + after
        if start < 0 or end > len(signal):
            continue
        beat = signal[start:end]
        if len(beat) != total:
            continue
        # Normalise beat (z-score)
        mu  = beat.mean()
        std = beat.std()
        if std < 1e-8:   # flat signal — skip
            continue
        beat = (beat - mu) / std
        beats.append(beat)
    return np.array(beats, dtype=np.float32)


# ── Label extraction ──────────────────────────────────────────────
def load_ptbxl_labels(ptbxl_dir):
    """
    Reads ptbxl_database.csv and scp_statements.csv.
    Returns DataFrame with columns: filename_lr, filename_hr, superclass.
    """
    db_path  = os.path.join(ptbxl_dir, "ptbxl_database.csv")
    scp_path = os.path.join(ptbxl_dir, "scp_statements.csv")

    if not os.path.exists(db_path):
        # Try one level down (some Kaggle zips have extra folder)
        for sub in os.listdir(ptbxl_dir):
            candidate = os.path.join(ptbxl_dir, sub, "ptbxl_database.csv")
            if os.path.exists(candidate):
                ptbxl_dir = os.path.join(ptbxl_dir, sub)
                db_path   = candidate
                scp_path  = os.path.join(ptbxl_dir, "scp_statements.csv")
                print(f"  Found database in subfolder: {ptbxl_dir}")
                break
        else:
            raise FileNotFoundError(
                f"ptbxl_database.csv not found in {ptbxl_dir}\n"
                "Make sure you extracted the Kaggle zip correctly.\n"
                "Run: python inspect_ptbxl.py /your/ptbxl/path")

    db  = pd.read_csv(db_path, index_col="ecg_id")
    scp = pd.read_csv(scp_path, index_col=0)

    # Only keep rows with diagnostic class
    scp = scp[scp["diagnostic"] == 1.0]

    def get_superclass(scp_codes_str):
        """Parse SCP code dict string and return dominant superclass."""
        try:
            codes = ast.literal_eval(scp_codes_str)
        except Exception:
            return None
        best_sc = None; best_conf = -1
        for code, conf in codes.items():
            if code in scp.index:
                sc = scp.loc[code, "diagnostic_class"]
                if pd.notna(sc) and conf > best_conf:
                    best_sc = sc; best_conf = conf
        return best_sc

    db["superclass"] = db["scp_codes"].apply(get_superclass)
    db = db[db["superclass"].isin(SUPERCLASS_MAP.keys())]
    db["label"] = db["superclass"].map(SUPERCLASS_MAP)
    return db, ptbxl_dir


# ── Main loader ───────────────────────────────────────────────────
def load_wfdb_signal(record_path):
    """
    Loads PTB-XL record using wfdb OR numpy fallback.
    PTB-XL records are WFDB format (.hea + .dat).
    Returns signal array of shape (n_samples, n_leads).
    """
    try:
        import wfdb
        record = wfdb.rdrecord(record_path)
        return record.p_signal   # (5000, 12) at 500Hz
    except ImportError:
        pass

    # Fallback: read .dat binary file manually (16-bit integers)
    hea_path = record_path + ".hea"
    dat_path = record_path + ".dat"
    if not os.path.exists(hea_path):
        return None

    # Parse header
    n_leads = 12; n_samples = 5000; gain = 1000.0; offset = 0
    with open(hea_path) as f:
        lines = f.readlines()
        parts = lines[0].strip().split()
        n_leads   = int(parts[1])
        n_samples = int(parts[3])
        for line in lines[1:n_leads+1]:
            p = line.strip().split()
            if len(p) > 2:
                try:
                    g, o = float(p[2].split('/')[0]), int(p[4]) if len(p)>4 else 0
                    gain = g; offset = o
                    break
                except Exception:
                    pass

    try:
        raw  = np.fromfile(dat_path, dtype=np.int16)
        sig  = raw.reshape(-1, n_leads)
        sig  = (sig.astype(np.float32) - offset) / gain
        return sig
    except Exception:
        return None


def process_record(record_path, label, fs=500):
    """Process one PTB-XL record into beat segments."""
    sig = load_wfdb_signal(record_path)
    if sig is None or sig.shape[0] < fs*5:
        return None, None

    # Use Lead II (index 1) for R-peak detection
    # Use Lead I  (index 0) as the classification signal
    # Both are standard clinical practice
    lead_for_detection = sig[:, 1]  # Lead II
    lead_for_classif   = sig[:, 0]  # Lead I

    # Filter both
    try:
        lead_det = bandpass_filter(lead_for_detection, fs)
        lead_cls = bandpass_filter(lead_for_classif,   fs)
    except Exception:
        return None, None

    # Detect R-peaks on Lead II
    r_peaks = detect_r_peaks(lead_det, fs)
    if len(r_peaks) < 3:
        return None, None

    # Extract beats from Lead I using R-peak positions from Lead II
    beats = extract_beats(lead_cls, r_peaks, fs)
    if len(beats) == 0:
        return None, None

    labels = np.full(len(beats), label, dtype=np.int64)
    return beats, labels


# ── Main preprocessing pipeline ───────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ptbxl_dir", required=True,
                        help="Path to extracted Kaggle PTB-XL folder")
    parser.add_argument("--out_dir",   required=True,
                        help="Where to save processed_ptbxl.pt")
    parser.add_argument("--fs",        type=int, default=500,
                        help="Sampling frequency (default 500Hz for PTB-XL)")
    parser.add_argument("--max_per_class", type=int, default=20000,
                        help="Max beats per class (prevents class imbalance)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "processed_ptbxl.pt")

    print("="*60)
    print("  PTB-XL Preprocessor for SCFL-SMOGS")
    print("="*60)

    # Step 1: Load labels
    print("\n[1/4] Loading PTB-XL database and labels...")
    db, ptbxl_dir = load_ptbxl_labels(args.ptbxl_dir)
    print(f"  Records with valid superclass: {len(db)}")
    print(f"  Class distribution:")
    for sc, label in SUPERCLASS_MAP.items():
        count = (db["label"]==label).sum()
        print(f"    {label} {sc:6s}: {count:5d} records")

    # Step 2: Find record files
    print("\n[2/4] Locating WFDB record files...")
    # PTB-XL records are in records100/ (100Hz) or records500/ (500Hz)
    if args.fs == 500:
        rec_subdir = "records500"
    else:
        rec_subdir = "records100"

    rec_base = os.path.join(ptbxl_dir, rec_subdir)
    if not os.path.exists(rec_base):
        # Try to find it
        for item in os.listdir(ptbxl_dir):
            if "record" in item.lower() and "500" in item:
                rec_base = os.path.join(ptbxl_dir, item)
                break
            elif "record" in item.lower() and os.path.isdir(os.path.join(ptbxl_dir, item)):
                rec_base = os.path.join(ptbxl_dir, item)

    print(f"  Record base: {rec_base}")
    if not os.path.exists(rec_base):
        print(f"  WARNING: {rec_base} not found.")
        print("  Run: python inspect_ptbxl.py to see your folder structure")
        sys.exit(1)

    # Step 3: Extract beats record by record
    print("\n[3/4] Extracting beat segments from all records...")
    all_X  = {c: [] for c in range(5)}
    all_y  = {c: [] for c in range(5)}
    errors = 0

    for ecg_id, row in tqdm(db.iterrows(), total=len(db), desc="Processing"):
        label = int(row["label"])

        # Build record path from filename_hr (500Hz) or filename_lr (100Hz)
        fname_col = "filename_hr" if args.fs==500 else "filename_lr"
        fname     = str(row.get(fname_col, "")).strip()
        if not fname:
            errors += 1; continue

        record_path = os.path.join(ptbxl_dir, fname)
        # Remove extension if present
        record_path = record_path.replace(".hea","").replace(".dat","")

        beats, labels = process_record(record_path, label, fs=args.fs)
        if beats is None:
            errors += 1; continue

        all_X[label].extend(beats)
        all_y[label].extend(labels)

    print(f"\n  Extraction complete. Errors: {errors}")
    print(f"  Beats per class (before capping):")
    for c in range(5):
        print(f"    {c} {CLASS_NAMES[c]:6s}: {len(all_X[c]):6d} beats")

    # Step 4: Balance and save
    print(f"\n[4/4] Balancing classes (max {args.max_per_class} per class) and saving...")
    rng = np.random.default_rng(42)
    X_list, y_list = [], []
    for c in range(5):
        arr = np.array(all_X[c], dtype=np.float32)
        lab = np.array(all_y[c], dtype=np.int64)
        if len(arr) == 0:
            print(f"  WARNING: class {c} ({CLASS_NAMES[c]}) has 0 beats — check data")
            continue
        if len(arr) > args.max_per_class:
            idx = rng.choice(len(arr), args.max_per_class, replace=False)
            arr = arr[idx]; lab = lab[idx]
        X_list.append(arr); y_list.append(lab)
        print(f"    {c} {CLASS_NAMES[c]:6s}: {len(arr):6d} beats saved")

    X_all = np.concatenate(X_list, axis=0)  # (N, 187)
    y_all = np.concatenate(y_list, axis=0)  # (N,)

    # Shuffle
    idx   = rng.permutation(len(X_all))
    X_all = X_all[idx]; y_all = y_all[idx]

    # Add channel dimension → (N, 1, 187)  same as your existing processed_data.pt
    X_tensor = torch.from_numpy(X_all).unsqueeze(1)   # (N, 1, 187)
    y_tensor = torch.from_numpy(y_all)                 # (N,)

    meta = {
        "dataset":      "PTB-XL",
        "n_classes":    5,
        "class_names":  CLASS_NAMES,
        "n_samples":    len(y_tensor),
        "class_counts": {CLASS_NAMES[c]: int((y_tensor==c).sum()) for c in range(5)},
        "fs":           args.fs,
        "segment_len":  187,
        "source":       "PhysioNet PTB-XL v1.0.3",
    }

    torch.save({"X": X_tensor, "y": y_tensor, "meta": meta}, out_path)
    print(f"\n  Saved: {out_path}")
    print(f"  X shape: {X_tensor.shape}")
    print(f"  y shape: {y_tensor.shape}")
    print(f"  Total beats: {len(y_tensor):,}")
    print(f"\n  Class distribution:")
    for c in range(5):
        n = int((y_tensor==c).sum())
        pct = n/len(y_tensor)*100
        print(f"    {c} {CLASS_NAMES[c]:6s}: {n:6d} ({pct:.1f}%)")
    print("\n  Done. Now update config.py:")
    print(f"    DATA_DIR    = '{args.out_dir}'")
    print(f"    N_CLASSES   = 5")
    print(f"    CLASS_NAMES = {CLASS_NAMES}")
    print(f"    FILENAME    = 'processed_ptbxl.pt'")
    print("="*60)

if __name__ == "__main__":
    main()
