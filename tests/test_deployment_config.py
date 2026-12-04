from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_frontend_has_no_localhost_api_dependency():
    source = (ROOT / "frontend" / "app.py").read_text(encoding="utf-8")
    assert "127.0.0.1:8000" not in source
    assert "requests.get" not in source
    assert "requests.post" not in source
    assert "get_fd001_benchmark" in source


def test_streamlit_deployment_configuration():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    config = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "torch==2.5.1+cpu" in requirements
    assert "scikit-learn==1.6.1" in requirements
    assert "maxUploadSize = 25" in config
