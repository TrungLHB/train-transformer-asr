"""Load the pinned upstream implementation from the checkout."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "external/stt-from-scratch"))
import train_stt as recipe
import transcribe as inference
