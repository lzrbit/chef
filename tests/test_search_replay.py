"""Regression tests exercise the exact schema, recorded prompts and rule in each study."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("study", ["0", "1"])
def test_recorded_search(study):
    script = Path(__file__).resolve().parents[1] / "scripts" / "replay_search.py"
    out = subprocess.run([sys.executable, "-B", script, "--study"], env={**os.environ, "JL2": study},
                         check=True, capture_output=True, text=True)
    assert "27 calls | 108 proposals | 18 rule choices" in out.stdout
