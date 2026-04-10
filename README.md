# SCFL-SMOGS 🛡️

**Secure Contribution-Aware Federated Learning with Shapley-Modulated Orthogonal Gradient Scrubbing**

> Byzantine-resilient federated learning for Internet of Medical Things (IoMT) networks — combining proactive Shapley-based poisoning detection with millisecond-latency machine unlearning.

---

## Overview

SCFL-SMOGS is a two-tier cybersecurity framework for federated learning in clinical IoMT environments. It addresses a gap that existing defences leave open: sophisticated **stealth poisoning attacks** that match the L2 norm of benign updates pass every geometric anomaly filter, yet still corrupt a diagnostic model. SCFL-SMOGS detects such attacks through **causal marginal utility scoring** (LOO-Shapley Gatekeeper) and surgically removes their influence through **orthogonal gradient scrubbing** (SM-OGS) — in under 150 ms.

Evaluated on the **PTB-XL 12-lead ECG** benchmark (5-class arrhythmia classification) under four Byzantine attack scenarios with Dirichlet Non-IID data partitioning across 10 simulated hospital fog nodes.

---

## Key Results

| Metric | Value |
|---|---|
| Stealth attack ASR reduction | **100%** (0.240 → 0.000) |
| Label-flipping ASR reduction | **82%** (0.224 → 0.040) |
| Backdoor BSR reduction | **26%** (0.817 → 0.602) |
| SM-OGS unlearning latency | **95–146 ms** |
| Speedup over FedEraser | **43–78×** |
| Gatekeeper F1 (stealth) | **1.000** (precision = recall = 1.0) |

---

## Framework Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                   SCFL-SMOGS Framework                       │
│                                                              │
│  Phase I          Phase II                   Phase III       │
│  ──────────       ─────────────────          ──────────────  │
│  Pre-train   →    LOO-Shapley         →      SM-OGS          │
│  on D_val         Gatekeeper                 Unlearning      │
│                   (proactive)                (reactive)      │
│                                                              │
│  Initialise       Detect Byzantine           Remove attacker │
│  global model     via causal Shapley         influence via   │
│  at 77.1% acc     scoring on D_val           orthogonal      │
│                   → quarantine Q             projection      │
└──────────────────────────────────────────────────────────────┘
```

### Three-Tier IoMT Topology
```
[Hospital Edge Devices]  →  [Fog Aggregation Layer]  →  [Cloud Server]
 C₁, C₂, …, C₁₀               Phase II + Phase III       D_val (sealed)
 (some Byzantine)              Gatekeeper + SM-OGS        θ pre-trained
```

---

## Four Attack Scenarios

| Attack | Strategy | Why it is dangerous |
|---|---|---|
| Gradient Scaling | Amplify delta by γ = 100 | Destroys model convergence |
| Label Flipping | MI → NORM relabelling | Missed heart attack diagnosis |
| Backdoor | Sinusoidal trigger δ(t) | Covert misclassification at inference |
| Stealth | Norm-matched poisoning | **Invisible to all norm-based filters** |

---

## Repository Structure

```
scfl_ptbxl/
│
├── config.py                   # All hyperparameters — update paths here
├── main.py                     # Entry point: full experiment grid
├── preprocess_ptbxl.py         # PTB-XL → processed_ptbxl.pt pipeline
├── inspect_ptbxl.py            # Folder structure inspector utility
├── setup_check.py              # Pre-run environment validation
├── generate_figures.py         # Standalone figure regeneration (no retraining)
├── requirements.txt            # Python dependencies
│
├── data/
│   ├── dataset_loader.py       # Load, stratified split, Dirichlet partition
│   └── poison_injector.py      # Four Byzantine attack implementations
│
├── models/
│   └── cnn_1d.py               # 1D-CNN with residual blocks (75,173 params)
│
├── federated/
│   ├── client_node.py          # Local training + delta computation
│   └── server.py               # FedAvg, warm-start pre-training, aggregation
│
├── security/
│   ├── gatekeeper.py           # LOO-Shapley Gatekeeper (Phase II)
│   └── smogs_scrub.py          # SM-OGS machine unlearning (Phase III)
│
├── evaluation/
│   └── metrics.py              # MTA, BSR, ASR, F1, before/after efficacy
│
├── visualization/
│   └── visualizer.py           # Nine publication-quality figures
│
└── results/
    ├── figures/                # Generated PDF figures
    └── tables/                 # Generated CSV tables
```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/scfl-smogs.git
cd scfl-smogs

# 2. Create and activate environment
conda create -n scfl python=3.10
conda activate scfl

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Dataset Setup

This project uses the **PTB-XL 12-lead ECG** dataset (PhysioNet v1.0.3).

**Option A — Download from Kaggle (faster in most regions):**
```
https://www.kaggle.com/datasets/khyeh0719/ptb-xl-dataset
```

**Option B — Download from PhysioNet directly:**
```bash
wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/ \
  -P ~/Downloads/ptbxl_raw/
```

**Inspect your downloaded folder structure first:**
```bash
python inspect_ptbxl.py ~/Downloads/ptbxl_raw
```

**Run the preprocessing pipeline (~20–40 min):**
```bash
mkdir -p ~/Downloads/ptbxl_processed

python preprocess_ptbxl.py \
  --ptbxl_dir ~/Downloads/ptbxl_raw \
  --out_dir   ~/Downloads/ptbxl_processed \
  --fs 500
```

This produces `processed_ptbxl.pt` of shape `[100000, 1, 187]` with 20,000 balanced beats per class across five PTB-XL diagnostic superclasses.

**Update `config.py` with your paths:**
```python
DATA_DIR  = "/path/to/ptbxl_processed"
FILENAME  = "processed_ptbxl.pt"
```

---

## Running Experiments

```bash
# Always run this first to verify setup
python setup_check.py

# Quick smoke test — 5 rounds, backdoor attack only (~5 min)
python main.py --attack backdoor --quick

# Single attack — 20 rounds (~30 min on Apple MPS / NVIDIA GPU)
python main.py --attack stealth

# Full experiment grid — 4 attacks × 4 methods × 20 rounds (~2 hrs)
python main.py

# Full run with per-round progress output
python main.py --verbose 2>&1 | tee run_log.txt

# Regenerate all figures without retraining
python generate_figures.py

# Reset pre-trained weight cache and rerun from scratch
python main.py --reset_cache
```

---

## Configuration Reference

All hyperparameters are centralised in `config.py`:

```python
# Federation
N_CLIENTS    = 10        # Fog nodes (hospitals)
N_ATTACKERS  = 3         # Byzantine clients (30%)
N_ROUNDS     = 20        # Communication rounds
LOCAL_EPOCHS = 3         # Local training epochs per round
LOCAL_LR     = 1e-3      # Client Adam learning rate
SERVER_LR    = 0.3       # Server-side aggregation dampening factor

# Data
DIRICHLET_ALPHA = 0.5    # Non-IID heterogeneity (lower = more heterogeneous)
MIN_SAMPLES_PER_CLIENT = 500
MAX_SAMPLES_PER_CLIENT = 3000

# Phase I — Pre-training
PRETRAIN_EPOCHS = 80
PRETRAIN_LR     = 3e-3

# Phase II — LOO-Shapley Gatekeeper
SHAPLEY_WARMUP   = 3     # Rounds before gating activates
SHAPLEY_INTERVAL = 2     # Evaluate every K rounds
SHAPLEY_TAU      = -0.015  # Fallback threshold (adaptive at runtime)

# Phase III — SM-OGS
SMOGS_STEPS  = 20        # Scrubbing iterations per quarantined entry
SMOGS_LAMBDA = 0.7       # Shapley modulation base
SMOGS_LR     = 0.05      # Base step size (decays per step)

# Device
DEVICE = "mps"           # "cuda" for NVIDIA, "cpu" for no accelerator
```

---

## Hardware Requirements

| Component | Minimum | Recommended |
|---|---|---|
| Accelerator | CPU only | NVIDIA CUDA GPU or Apple MPS |
| RAM | 8 GB | 16 GB |
| Disk | 5 GB | 10 GB |
| Python | 3.9+ | 3.10 |

Set `DEVICE = "cuda"` for NVIDIA GPU, `DEVICE = "mps"` for Apple Silicon, or `DEVICE = "cpu"` for CPU-only in `config.py`.

---

## Expected Output

After a full run, `results/` contains:

```
results/
├── pretrained_global.pt           # Cached pre-trained weights (reused across experiments)
├── tables/
│   ├── table1_results.csv         # MTA and F1 for all 16 method-attack combinations
│   ├── table1_pivot.csv           # MTA pivot table
│   ├── table2_latency.csv         # Unlearning latency vs EDR
│   └── table3_efficacy.csv        # SM-OGS before/after threat metrics
└── figures/
    ├── fig1_convergence.pdf       # Validation accuracy convergence curves
    ├── fig2_mta.pdf               # Main Task Accuracy bar chart
    ├── fig3_unlearning_efficacy.pdf   # SM-OGS 3-panel efficacy figure
    ├── fig4_latency.pdf           # Latency and speedup comparison
    ├── fig5_gatekeeper_performance.pdf  # Gatekeeper detection metrics
    ├── fig6_noniid.pdf            # Non-IID sensitivity analysis
    ├── fig7_cm.pdf                # Post-scrubbing confusion matrix
    ├── fig8_attack_mitigation.pdf # Attack mitigation summary
    └── fig9_per_class_accuracy.pdf  # Per-class accuracy heatmap
```

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{scfl_smogs_2025,
  title   = {{SCFL-SMOGS}: Secure Contribution-Aware Federated Learning
             with Shapley-Modulated Orthogonal Gradient Scrubbing
             for Byzantine-Resilient {IoMT} Cybersecurity},
  author  = {[Author Name(s)]},
  journal = {[Journal Name]},
  year    = {2025},
  note    = {Under review}
}
```

---

## License

This project is released under the **MIT License**. See [LICENSE](LICENSE) for details.

---

## Acknowledgements

The PTB-XL dataset is provided by the Physikalisch-Technische Bundesanstalt under a Creative Commons Attribution 4.0 International License (PhysioNet v1.0.3). We thank the PhysioNet community for maintaining open access to clinical benchmark datasets.
