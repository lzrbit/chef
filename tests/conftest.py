"""CUDA tests require explicit device selection."""
import os
import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return
    skip = pytest.mark.skip(reason="select a GPU with CUDA_VISIBLE_DEVICES")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
