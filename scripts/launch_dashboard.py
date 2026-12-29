"""Build (when needed) and serve Dispatch Lab on this PC."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
sys.path.insert(0, str(ROOT))


def build(force=False):
    index = FRONTEND / "dist/index.html"
    sources = [*FRONTEND.glob("src/**/*"), FRONTEND/"index.html", FRONTEND/"package-lock.json",
               FRONTEND/"package.json", FRONTEND/"vite.config.js"]
    if not force and index.exists() and all(p.stat().st_mtime <= index.stat().st_mtime for p in sources if p.is_file()):
        return
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not npm:
        raise SystemExit("Install Node.js 22.12+ to build the React dashboard.")
    installed = FRONTEND / "node_modules/.package-lock.json"
    if not installed.exists() or installed.stat().st_mtime < (FRONTEND/"package-lock.json").stat().st_mtime:
        subprocess.run([npm, "ci"], cwd=FRONTEND, check=True)
    subprocess.run([npm, "run", "build"], cwd=FRONTEND, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port","--server.port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--build", action="store_true", help="Force a rebuild before starting")
    args = parser.parse_args()
    os.chdir(ROOT)
    build(args.build)
    from food_delivery_rl.visualization.dashboard import app
    from werkzeug.serving import make_server
    server = make_server("127.0.0.1", args.port, app, threaded=True)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Dispatch Lab - {url}", flush=True)
    if not args.no_browser:
        threading.Timer(.5, webbrowser.open, args=(url,)).start()
    server.serve_forever()
