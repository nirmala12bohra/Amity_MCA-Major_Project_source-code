#!/usr/bin/env bash
# One-time setup for Ubuntu 24.04 LTS (comes with Python 3.12, so nothing extra to install).
# Run:  bash setup.sh
set -euo pipefail
sudo apt update
sudo apt install -y python3 python3-venv python3-pip espeak-ng libespeak1 libgl1 libportaudio2 v4l-utils
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python download_model.py
python env_info.py
echo "Setup done. Activate later with:  source venv/bin/activate"
