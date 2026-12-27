"""Launch the Streamlit dashboard using the current Python."""
import subprocess
import sys
import os
from pathlib import Path
if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    result = subprocess.run([sys.executable, "-m", "streamlit", "run",
                             str(root / "food_delivery_rl/visualization/dashboard.py"), *sys.argv[1:]],
                            cwd=root, env=env)
    sys.exit(result.returncode)
