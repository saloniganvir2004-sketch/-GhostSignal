#!/bin/zsh

cd "$(dirname "$0")"
source venv/bin/activate
mkdir -p logs

if ! curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    nohup uvicorn backend.api:app --host 127.0.0.1 --port 8000 \
        > logs/backend.log 2>&1 &
    echo "Starting FastAPI..."
    for i in {1..30}; do
        if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
            break
        fi
        sleep 1
    done
fi

if ! lsof -iTCP:8501 -sTCP:LISTEN >/dev/null 2>&1; then
    nohup streamlit run frontend/app.py --server.headless true \
        > logs/frontend.log 2>&1 &
    echo "Starting Streamlit..."
fi

echo ""
echo "GHOSTSIGNAL STATUS"
curl -s http://127.0.0.1:8000/health
echo ""
echo "Dashboard: http://localhost:8501"
echo "API Docs:  http://localhost:8000/docs"
