"""Re-save fully opaque RGBA / palette PNG textures of the LIBERO assets as plain RGB.

MuJoCo 3.8.1 renders 4-channel PNG textures darker and browner than the MuJoCo LIBERO's demonstrations were
rendered with. The libero_object floor ("light-gray-floor-tile.png", alpha 255 everywhere) comes out dark brown,
so its scenes differ from the training data (mean pixel difference 39 vs 7 for the other suites); saved as RGB, the
render matches the data again (6.5). Only textures whose alpha is 255 everywhere are converted, so nothing that is
really transparent changes. Originals are kept under <assets>/../assets_rgba_backup/. Safe to re-run.

    python scripts/setup/fix_rgba_textures.py [ASSETS_DIR]   (default $DATA_ROOT/cache/libero/assets)
"""

import os
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(os.environ.get("DATA_ROOT", "./data")) / "cache/libero/assets")
    backup = root.parent / "assets_rgba_backup"
    converted, kept = [], []
    for f in sorted(root.rglob("*.png")):
        with Image.open(f) as im:
            if im.mode not in ("RGBA", "LA", "P"):
                continue
            alpha = np.asarray(im.convert("RGBA"))[..., 3]
            if alpha.min() < 255:
                kept.append(f)
                continue
            rgb = im.convert("RGB")
        dst = backup / f.relative_to(root)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
        rgb.save(f)
        converted.append(f)
    for f in converted:
        print(f"converted to RGB: {f.relative_to(root)}")
    print(f"{len(converted)} converted, {len(kept)} left as they are (real transparency); originals in {backup}")


if __name__ == "__main__":
    main()
