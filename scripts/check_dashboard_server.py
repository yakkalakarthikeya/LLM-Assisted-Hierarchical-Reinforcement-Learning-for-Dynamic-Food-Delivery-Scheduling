"""Verify the React build and the local Python API over HTTP."""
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
    proc = subprocess.Popen([sys.executable, "scripts/launch_dashboard.py", "--no-browser",
                             "--port", str(port)],
                            cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(360):
            if proc.poll() is not None:
                raise RuntimeError(f"Dashboard launcher exited with {proc.returncode}")
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(base+"/api/health", timeout=1) as response:
                    if b'"ok"' not in response.read():
                        raise RuntimeError("API health check failed")
                with urllib.request.urlopen(base, timeout=2) as response:
                    if b"/assets/" not in response.read():
                        raise RuntimeError("Dashboard build not served")
                print("React dashboard and API health check passed")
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
