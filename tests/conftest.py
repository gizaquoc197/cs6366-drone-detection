import sys
from pathlib import Path

# The scripts in src/ import each other as top-level modules, as they do when run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
