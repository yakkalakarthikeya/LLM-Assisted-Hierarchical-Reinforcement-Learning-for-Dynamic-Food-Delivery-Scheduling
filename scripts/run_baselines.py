"""Forward arguments to the baseline CLI."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from food_delivery_rl.cli import main
if __name__ == "__main__":
    sys.argv.insert(1, "baselines")
    main()
