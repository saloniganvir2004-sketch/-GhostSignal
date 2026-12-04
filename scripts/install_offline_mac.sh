#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

command -v python3.12 >/dev/null || {
    echo "Python 3.12 is required."
    exit 1
}

[[ -d venv ]] || python3.12 -m venv venv

source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo "Installation complete. GhostSignal is ready for offline use."
echo "Launch with: ./start_ghostsignal.sh"
