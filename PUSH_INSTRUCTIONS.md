# GitHub Push Instructions — Step by Step

## What to push and what NOT to push

### Push these (source code + config):
```
config.py
main.py
preprocess_ptbxl.py
inspect_ptbxl.py
setup_check.py
generate_figures.py
requirements.txt
README.md
LICENSE
.gitignore
data/
models/
federated/
security/
evaluation/
visualization/
```

### Do NOT push (too large / generated at runtime):
```
processed_ptbxl.pt         (~400 MB)
results/pretrained_global.pt
ptbxl_raw/                 (~2 GB)
ptbxl_processed/
results/figures/*.pdf
results/tables/*.csv
__pycache__/
```

The `.gitignore` file already handles all exclusions automatically.

---

## Step 1 — Create GitHub Repository

1. Go to https://github.com/new
2. Repository name: `scfl-smogs`
3. Description (copy exactly):
```
Byzantine-resilient federated learning for IoMT cybersecurity — LOO-Shapley Gatekeeper + SM-OGS machine unlearning on PTB-XL 5-class ECG | PyTorch | Apple MPS
```
4. Set to **Public**
5. Do NOT initialise with README (you already have one)
6. Click **Create repository**

---

## Step 2 — Set Up Local Repository

Open Terminal and navigate to your project folder:

```bash
cd ~/Downloads/scfl_ptbxl
```

Copy the GitHub files into your project root:
```bash
# These files come from the github_files/ package
cp README.md        .
cp .gitignore       .
cp requirements.txt .
cp LICENSE          .
```

Initialise git and make the first commit:
```bash
git init
git add .
git status           # verify what is staged — check no .pt files appear
git commit -m "Initial commit: SCFL-SMOGS framework"
```

---

## Step 3 — Connect to GitHub and Push

```bash
# Replace <your-username> with your GitHub username
git remote add origin https://github.com/<your-username>/scfl-smogs.git

git branch -M main

git push -u origin main
```

If prompted, enter your GitHub credentials.
For password, use a **Personal Access Token** (not your account password):
- Go to GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)
- Generate new token with `repo` scope
- Use that token as the password

---

## Step 4 — Verify the Push

```bash
git log --oneline
git remote -v
```

Visit `https://github.com/<your-username>/scfl-smogs` to confirm the repository is live.

---

## Step 5 — Add Repository Topics (GitHub UI)

On your repository page, click the gear icon next to "About" and add these topics:

```
federated-learning
machine-unlearning
byzantine-robustness
iomt-security
ecg-classification
shapley-values
data-poisoning
healthcare-ai
pytorch
ptb-xl
```

---

## Step 6 — Future Updates

Every time you make changes:
```bash
git add .
git commit -m "describe what changed"
git push
```

For a specific file change:
```bash
git add config.py
git commit -m "Update SERVER_LR and PRETRAIN_EPOCHS"
git push
```

---

## Useful Git Commands

```bash
# See what has changed
git status
git diff

# See commit history
git log --oneline

# Undo uncommitted changes to a file
git checkout -- config.py

# Create a new branch (e.g. for experiments)
git checkout -b experiment/higher-lr

# Merge branch back to main
git checkout main
git merge experiment/higher-lr
```
