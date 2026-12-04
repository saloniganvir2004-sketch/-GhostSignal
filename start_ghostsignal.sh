#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if [[ ! -x "venv/bin/streamlit" ]]; then
    echo "Run ./scripts/install_offline_mac.sh first."
    exit 1
fi

source venv/bin/activate
exec streamlit run frontend/app.py --server.port 8501
