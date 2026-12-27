"""Verify the local Streamlit server starts and responds, then stop it."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

def main():
    root = Path(__file__).resolve().parents[1]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run",
                             str(root / "food_delivery_rl/visualization/dashboard.py"),
                             "--server.headless", "true", "--server.address", "127.0.0.1",
                             "--server.port", str(port), "--browser.gatherUsageStats", "false"],
                            cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            if proc.poll() is not None:
                raise RuntimeError(f"Dashboard launcher exited with {proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1) as response:
                    if response.read().decode().strip() == "ok":
                        print("Dashboard server health check passed")
                        return
            except (OSError, urllib.error.URLError):
                time.sleep(0.5)
        raise TimeoutError("Dashboard server did not become healthy")
    finally:
        # Stop only the server process created by this check.
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)

if __name__ == "__main__":
    main()
