"""Start the complete AgroVision AI application: FastAPI backend + Streamlit frontend.

Usage:
    python run.py                 # start backend (127.0.0.1:8000) and frontend (127.0.0.1:8501)
    python run.py --no-browser    # do not open the browser automatically
    python run.py --backend-only  # only the FastAPI API
    python run.py --frontend-only # only the Streamlit dashboard (backend must already run)
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config as cfg  # noqa: E402


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _wait_http(url: str, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:  # noqa: S310 - local URL only
                if resp.status < 500:
                    return True
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            pass
        time.sleep(0.5)
    return False


def _stop(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def main() -> int:
    api_cfg = cfg.CONFIG["api"]
    fe_cfg = cfg.CONFIG["frontend"]
    parser = argparse.ArgumentParser(description="Run AgroVision AI (backend + frontend)")
    parser.add_argument("--backend-only", action="store_true")
    parser.add_argument("--frontend-only", action="store_true")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the dashboard in a browser")
    parser.add_argument("--host", default=str(api_cfg.get("host", "127.0.0.1")))
    parser.add_argument("--port", type=int, default=int(os.environ.get("AGROVISION_API_PORT", api_cfg.get("port", 8000))))
    parser.add_argument("--frontend-port", type=int, default=int(fe_cfg.get("port", 8501)))
    args = parser.parse_args()

    cfg.ensure_dirs()
    backend_proc: subprocess.Popen | None = None
    frontend_proc: subprocess.Popen | None = None
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    api_url = f"http://{args.host}:{args.port}"
    frontend_url = f"http://127.0.0.1:{args.frontend_port}"

    try:
        if not args.frontend_only:
            if _port_open(args.host, args.port):
                print(f"[AgroVision] Port {args.port} is already in use. Stop the process using it or pass --port.")
                return 1
            backend_cmd = [sys.executable, "-m", "uvicorn", "backend.api.main:app", "--host", args.host,
                           "--port", str(args.port)]
            print(f"[AgroVision] Starting FastAPI backend on {api_url} ...")
            backend_proc = subprocess.Popen(backend_cmd, cwd=str(ROOT), env=env)
            if not _wait_http(f"{api_url}/api/health", timeout=90):
                print("[AgroVision] Backend did not become healthy in time. See logs above / logs/agrovision.log.")
                return 1
            print(f"[AgroVision] Backend ready: {api_url}  (interactive API docs: {api_url}/docs)")

        if not args.backend_only:
            if _port_open("127.0.0.1", args.frontend_port):
                print(f"[AgroVision] Port {args.frontend_port} is already in use. Stop the process using it or pass --frontend-port.")
                return 1
            fe_env = env.copy()
            fe_env["AGROVISION_API_URL"] = api_url
            frontend_cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "frontend" / "app.py"),
                            "--server.address", "127.0.0.1", "--server.port", str(args.frontend_port),
                            "--server.headless", "true", "--browser.gatherUsageStats", "false"]
            print(f"[AgroVision] Starting Streamlit dashboard on {frontend_url} ...")
            frontend_proc = subprocess.Popen(frontend_cmd, cwd=str(ROOT), env=fe_env)
            if not _wait_http(frontend_url, timeout=90):
                print("[AgroVision] Frontend did not start in time. See logs above.")
                return 1
            print(f"[AgroVision] Dashboard ready: {frontend_url}")
            if not args.no_browser:
                try:
                    webbrowser.open(frontend_url)
                except Exception:  # noqa: BLE001
                    pass

        if args.backend_only:
            print("[AgroVision] Backend only mode. Press Ctrl+C to stop.")
        elif args.frontend_only:
            print("[AgroVision] Frontend only mode. Press Ctrl+C to stop.")
        else:
            print("[AgroVision] Both services are running. Press Ctrl+C to stop.")

        while True:
            time.sleep(1.0)
            for name, proc in (("Backend", backend_proc), ("Frontend", frontend_proc)):
                if proc is not None and proc.poll() is not None:
                    print(f"[AgroVision] {name} process exited with code {proc.returncode}.")
                    return proc.returncode or 0
    except KeyboardInterrupt:
        print("\n[AgroVision] Shutting down...")
        return 0
    finally:
        _stop(frontend_proc)
        _stop(backend_proc)


if __name__ == "__main__":
    raise SystemExit(main())
