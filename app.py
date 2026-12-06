"""Standalone CLI launcher for the Disaster Triage & Advisory Command Center."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys

_REQUIRED_MODULES = ("fastapi", "uvicorn", "sklearn", "joblib", "pandas", "dotenv")
_VENV_DELEGATED_ENV = "_NLP_VENV_DELEGATED"


def _find_local_venv_python(project_root: Path) -> Path | None:
    candidates = (
        # venv\ first: it is the documented env for this project (pinned requirements.txt).
        # A stray .venv with newer scikit-learn cannot unpickle the saved model.
        project_root / "venv" / "Scripts" / "python.exe",
        project_root / ".venv" / "Scripts" / "python.exe",
        project_root / "venv" / "bin" / "python",
        project_root / ".venv" / "bin" / "python",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _ensure_runtime_dependencies() -> None:
    missing = [name for name in _REQUIRED_MODULES if importlib.util.find_spec(name) is None]
    if not missing:
        return

    project_root = Path(__file__).resolve().parent
    venv_py = _find_local_venv_python(project_root)
    already_delegated = os.environ.get(_VENV_DELEGATED_ENV) == "1"

    if venv_py is not None and not already_delegated:
        try:
            if Path(sys.executable).resolve() != venv_py.resolve():
                env = {**os.environ, _VENV_DELEGATED_ENV: "1"}
                try:
                    rc = subprocess.call(
                        [str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]],
                        env=env,
                    )
                except KeyboardInterrupt:
                    print("\nServer stopped cleanly.")
                    sys.exit(0)
                sys.exit(rc)
        except OSError:
            pass

    missing_str = ", ".join(missing)
    print(
        f"[ERROR] Missing required packages ({missing_str}) in Python interpreter: {sys.executable}\n"
        "Please launch via .\\run.bat (Windows) / .\\run.ps1, or activate your virtual environment and run:\n"
        "  pip install -r requirements.txt",
        file=sys.stderr,
    )
    sys.exit(1)


_ensure_runtime_dependencies()

import argparse
import threading
import time
import urllib.request
import webbrowser
import uvicorn

from src.config import DEFAULT_HOST, DEFAULT_PORT, configure_logging

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _open_browser_when_ready(url: str, health_url: str, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with _NO_PROXY_OPENER.open(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.25)
    webbrowser.open(url)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Launch the Disaster Triage & Advisory Command Center (FastAPI + Uvicorn)."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    parser.add_argument("--reload", action="store_true", help="Enable Uvicorn auto-reload")
    args = parser.parse_args()

    browser_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    app_url = f"http://{browser_host}:{args.port}"

    print("=" * 68)
    print("  Disaster Triage & Advisory Command Center (SVM + FAISS + Gemini)")
    print(f"  Web UI   : {app_url}")
    print(f"  API Docs : {app_url}/docs")
    print("  Press Ctrl+C to stop the server.")
    print("=" * 68)

    if not args.no_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(app_url, f"{app_url}/api/health"),
            daemon=True,
        ).start()

    try:
        uvicorn.run(
            "src.server:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
    except KeyboardInterrupt:
        print("\nServer stopped cleanly.")


if __name__ == "__main__":
    main()
