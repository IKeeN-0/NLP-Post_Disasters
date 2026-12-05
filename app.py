"""Standalone CLI launcher for the Disaster Triage & Advisory Command Center."""

import argparse
import threading
import time
import urllib.request
import webbrowser
import uvicorn

from src.config import DEFAULT_HOST, DEFAULT_PORT, configure_logging


def _open_browser_when_ready(url: str, health_url: str, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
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
