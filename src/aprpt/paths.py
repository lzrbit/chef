"""All large inputs, generated data and run outputs live below DATA_ROOT."""
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "./data")).expanduser().resolve()
PRETRAINED = DATA_ROOT / "checkpoints" / "pretrained"
DATASETS = DATA_ROOT / "datasets"
OUTPUTS = DATA_ROOT / "outputs"
THIRD_PARTY = DATA_ROOT / "third_party"
