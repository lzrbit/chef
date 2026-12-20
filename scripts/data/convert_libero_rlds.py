"""Convert the LIBERO RLDS datasets (OpenVLA's *_no_noops) into one LeRobot v3 dataset.

Same source data and field mapping as openpi's examples/libero/convert_libero_data_to_lerobot.py (which
produced physical-intelligence/libero), without TensorFlow: TFRecords and tf.train.Example are parsed
directly. Keys follow LeRobot's LIBERO convention, i.e. what lerobot's LIBERO env emits at evaluation.

    python scripts/data/convert_libero_rlds.py --src $DATA_ROOT/datasets/rlds \
        --out $DATA_ROOT/datasets/libero_lerobot [--suites libero_spatial] [--max-episodes 3]
"""

import argparse
import io
import struct
from pathlib import Path

import numpy as np
from PIL import Image

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
FPS = 10  # as in openpi's conversion
FEATURES = {
    "observation.images.image": {"dtype": "video", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
    "observation.images.image2": {"dtype": "video", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
    "observation.state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
    "action": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
}


def read_tfrecord(path: Path):
    """Yield the records of a TFRecord file: uint64 length, uint32 crc, data, uint32 crc (crcs unchecked)."""
    with open(path, "rb") as f:
        while header := f.read(12):
            (length,) = struct.unpack("<Q", header[:8])
            yield memoryview(f.read(length))
            f.read(4)


def _varint(buf: memoryview, i: int) -> tuple[int, int]:
    shift = result = 0
    while True:
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, i
        shift += 7


def _fields(buf: memoryview):
    """Yield (field number, wire type, value) of a protobuf message; length-delimited values as memoryview."""
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        field, wire = key >> 3, key & 7
        if wire == 2:
            n, i = _varint(buf, i)
            yield field, wire, buf[i : i + n]
            i += n
        elif wire == 0:
            v, i = _varint(buf, i)
            yield field, wire, v
        elif wire == 5:
            yield field, wire, buf[i : i + 4]
            i += 4
        elif wire == 1:
            yield field, wire, buf[i : i + 8]
            i += 8
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")


def _feature(buf: memoryview) -> list[bytes] | np.ndarray:
    """tf.train.Feature: oneof bytes_list = 1, float_list = 2, int64_list = 3 (each a repeated field 1)."""
    for kind, _, values in _fields(buf):
        if kind == 1:
            return [bytes(v) for _, _, v in _fields(values)]
        if kind == 2:
            parts = [np.frombuffer(v, "<f4") for _, _, v in _fields(values)]  # packed block or single fixed32s
            return np.concatenate(parts) if parts else np.zeros(0, np.float32)
        if kind == 3:
            out = []
            for _, wire, v in _fields(values):
                if wire == 0:
                    out.append(v)
                else:  # packed varints
                    i = 0
                    while i < len(v):
                        x, i = _varint(v, i)
                        out.append(x)
            return np.asarray(out, np.int64)
    return []


def parse_example(buf: memoryview) -> dict:
    """tf.train.Example -> {feature name: list[bytes] | float32 array | int64 array}."""
    out = {}
    for _, _, features in _fields(buf):  # Example.features = 1
        for _, _, entry in _fields(features):  # Features.feature = 1: map entries (key = 1, value = 2)
            key = value = None
            for f, _, v in _fields(entry):
                if f == 1:
                    key = bytes(v).decode()
                else:
                    value = v
            out[key] = _feature(value)
    return out


def episodes(suite_dir: Path):
    for shard in sorted(suite_dir.glob("*.tfrecord-*")):
        for raw in read_tfrecord(shard):
            ex = parse_example(raw)
            yield (
                ex["steps/language_instruction"][0].decode(),
                ex["steps/observation/image"],
                ex["steps/observation/wrist_image"],
                ex["steps/observation/state"].reshape(-1, 8),
                ex["steps/action"].reshape(-1, 7),
            )


def decode(jpeg: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))


def main() -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--suites", nargs="+", default=SUITES)
    p.add_argument("--max-episodes", type=int, default=None, help="per suite; for quick checks")
    args = p.parse_args()

    ds = LeRobotDataset.create(
        repo_id="local/libero",
        root=args.out,
        fps=FPS,
        features=FEATURES,
        robot_type="panda",
        use_videos=True,
        image_writer_threads=8,
    )
    for suite in args.suites:
        n = 0
        for task, images, wrists, states, actions in episodes(args.src / f"{suite}_no_noops" / "1.0.0"):
            for t in range(len(actions)):
                ds.add_frame(
                    {
                        "observation.images.image": decode(images[t]),
                        "observation.images.image2": decode(wrists[t]),
                        "observation.state": states[t],
                        "action": actions[t],
                        "task": task,
                    }
                )
            ds.save_episode()
            n += 1
            if n % 50 == 0:
                print(f"{suite}: {n} episodes", flush=True)
            if args.max_episodes and n >= args.max_episodes:
                break
        print(f"{suite}: done, {n} episodes", flush=True)
    ds.finalize()
    print(f"wrote {ds.meta.total_episodes} episodes / {ds.meta.total_frames} frames to {args.out}")


if __name__ == "__main__":
    main()
