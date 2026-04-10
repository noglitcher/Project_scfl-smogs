"""
config.py — SCFL-SMOGS Final (PTB-XL 5-class)
FIX: Added SERVER_LR to prevent client drift destroying pre-trained model.
FIX: LOCAL_LR reduced 2e-3 → 1e-3, LOCAL_EPOCHS 5 → 3 (less drift per round).
"""
import os

DATA_DIR    = "/Users/marshal/Downloads/scfl_ptbxl/ptbxl_processed"
PTBXL_RAW  = "/Users/marshal/Downloads/scfl_ptbxl/ptbxl_raw"
FILENAME   = "processed_ptbxl.pt"
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

N_CLASSES   = 5
N_FEATURES  = 187
CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]
RANDOM_SEED = 42
N_VAL       = 2000

N_CLIENTS    = 10
N_ROUNDS     = 20

# FIX: Reduce local LR and epochs to limit client drift magnitude
LOCAL_EPOCHS = 3        # was 5  — fewer steps = smaller deltas
LOCAL_LR     = 1e-3     # was 2e-3 — smaller steps = smaller deltas
BATCH_SIZE   = 128

# FIX: Server-side learning rate — dampens aggregated delta before applying
# Prevents pre-trained model from being overwhelmed by conflicting client updates
# Standard practice in FL with pre-trained initialisation (FedDF, FedBE, etc.)
# Value 0.3: conservative. Expected behaviour: val_acc rises round-by-round.
SERVER_LR    = 0.3

MIN_SAMPLES_PER_CLIENT = 500
MAX_SAMPLES_PER_CLIENT = 3000

DIRICHLET_ALPHA      = 0.5
DIRICHLET_ALPHA_LIST = [0.1, 0.3, 0.5, 1.0, 5.0]

ATTACK_TYPES    = ["gradient_scaling", "label_flipping", "backdoor", "stealth"]
N_ATTACKERS     = 3
GRADIENT_SCALE  = 100.0
FLIP_SRC        = 1
FLIP_TGT        = 0
BACKDOOR_TARGET = 0
BACKDOOR_FREQ   = 10.0
BACKDOOR_AMP    = 0.3
BACKDOOR_RATE   = 0.30
STEALTH_SCALE   = 1.0

SHAPLEY_TAU      = -0.015
TAU_LIST         = [-0.005, -0.010, -0.015, -0.020, -0.025]
SHAPLEY_WARMUP   = 3
SHAPLEY_INTERVAL = 2

SMOGS_LR     = 0.05
SMOGS_STEPS  = 20
SMOGS_LAMBDA = 0.7
EDR_VALUES   = [0.1, 0.2, 0.3, 0.4, 0.5]

PRETRAIN_EPOCHS = 80     # more pre-training → better starting point
PRETRAIN_LR     = 3e-3

DEVICE = "mps"
