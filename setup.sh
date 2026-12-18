#!/usr/bin/env bash
# One-command setup (Linux / macOS / Git-Bash / WSL):  bash setup.sh
# Creates .venv, installs the CPU-only dependencies and downloads the three small models (about 1 GB total).
set -euo pipefail
python3 -m venv .venv
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; else source .venv/Scripts/activate; fi   # Linux/macOS vs Windows layout
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # small CPU build instead of the 2 GB CUDA build
python -m pip install -r requirements.txt
python scripts/download_models.py
echo
echo "Ready. Run:  python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports"
