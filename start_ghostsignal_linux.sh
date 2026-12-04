#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -x venv/bin/streamlit ]]; then
    echo "Run ./scripts/install_offline_linux.sh first."
    exit 1
fi

source venv/bin/activate
exec streamlit run frontend/app.py --server.port 8501
