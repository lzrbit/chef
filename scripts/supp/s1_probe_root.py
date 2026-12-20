"""Expose the measured S1 adapter/task pairs to the unchanged twelve-task FM script.

The archived Object-2 probe contains Object-0 as the extra original-scene task.
The S1 evaluation and selection config remains intact. The score uses only (b,c).
"""
import json
import sys
from pathlib import Path


def prepare(root: Path) -> Path:
    root = root.resolve()
    cfg = json.loads((root / "config.json").read_text())
    tasks = cfg["tasks"]
    assert tasks["libero_object_swap_2"]["tiers"]["a"] == [["libero_object", 2]]
    tasks["libero_object_swap_2"]["tiers"]["a"] = [["libero_object", 0]]
    # A task with no adapters fills out the union required for the fixed probe set.
    ref = json.loads((root.parent / "round3" / "config.json").read_text())
    tasks["libero_spatial_swap_0"] = ref["tasks"]["libero_spatial_swap_0"]
    mirror = root.with_name("s1probe_inputs")
    mirror.mkdir(exist_ok=True)
    for src, dst in ((root / "done", mirror / "done"), (root / "train", mirror / "train"),
                     (root.with_name("s1probe_fm"), mirror.with_name("s1probe_inputs_fm"))):
        if not src.is_dir():
            raise SystemExit(f"Missing {src}")
        if not dst.is_symlink():
            dst.symlink_to(src, target_is_directory=True)
        if dst.resolve() != src.resolve():
            raise SystemExit(f"Unexpected symlink {dst}")
    (mirror / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return mirror


if __name__ == "__main__":
    print(prepare(Path(sys.argv[1])))
