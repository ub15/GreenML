#!/bin/bash
set -e

echo "============================================"
echo "  GreenML - WSL Environment Setup"
echo "============================================"

echo ""
echo "[1/5] Updating apt packages..."
sudo apt-get update -qq

echo "[2/5] Installing system dependencies..."
sudo apt-get install -y -qq \
    python3 python3-pip python3-venv \
    python3-dev build-essential \
    git curl wget \
    linux-tools-common \
    2>/dev/null || true

echo "[3/5] Creating Python virtual environment..."
python3 -m venv .venv
source .venv/bin/activate

echo "[4/5] Installing Python packages..."
pip install --quiet --upgrade pip
pip install --quiet \
    codecarbon==2.4.2 \
    scikit-learn==1.4.2 \
    xgboost==2.0.3 \
    pandas==2.2.2 \
    numpy==1.26.4 \
    matplotlib==3.8.4 \
    seaborn==0.13.2 \
    joblib==1.4.2 \
    psutil==5.9.8 \
    py-cpuinfo==9.0.0 \
    rich==13.7.1 \
    tqdm==4.66.4

echo "[5/5] Verifying installation..."
python3 -c "
import codecarbon, sklearn, xgboost, pandas, numpy, matplotlib
print('  codecarbon:', codecarbon.__version__)
print('  scikit-learn:', sklearn.__version__)
print('  xgboost:', xgboost.__version__)
print('  pandas:', pandas.__version__)
"

echo ""
echo "============================================"
echo "  Setup complete!"
echo "  Run: source .venv/bin/activate"
echo "  Then: python3 00_check_system.py"
echo "============================================"
