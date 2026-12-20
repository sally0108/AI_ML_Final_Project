
from pathlib import Path
import json
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_raw_keypoints(path):
    with np.load(path) as z:
        return z["data"].reshape(-1,33,6)[:,:,2:5]


def create_sequences(motion):
    """
    motion: (T, 33, 3)
    return: (N, SEQ_LENGTH, 99)
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    return sequences


def build_dataset():
    """Rebuild both versions using the saved video split and order (seed 42)."""
    labels = json.loads((OUTPUT_DIR / "labels.json").read_text(encoding="utf-8"))
    names = {v:k for k,v in labels.items()}
    with (ROOT / "sources.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["url"] for r in rows}) == len({r["file"] for r in rows}) == 30
    baseline = OUTPUT_DIR / "baseline"
    baseline.mkdir(exist_ok=True)
    for part, count in (("train",8), ("val",2)):
        raw, repaired, y = [], [], []
        group = [r for r in rows if r["split"] == part]
        assert len(group)==3*count
        for k in names:
            assert sum(int(r["label"]) == k for r in group) == count
        for row in group:
            label = int(row["label"])
            path = INPUT_DIR / names[label] / row["file"]
            assert row["url"].endswith(path.stem.split("_",1)[1])
            with np.load(path) as z:
                assert z["raw"].shape == (150,33,4)
                assert z["repaired"].sum() == int(row["repaired_points"])
                raw.extend(create_sequences(z["raw"][:,:,:3]))
                repaired.extend(create_sequences(z["data"].reshape(150,33,6)[:,:,2:5]))
                y.extend([label]*9)
        for folder, x in ((baseline,raw),(OUTPUT_DIR,repaired)):
            assert len(x) == len(y)
            np.save(folder/f"X_{part}.npy", np.asarray(x,np.float32))
            np.save(folder/f"y_{part}.npy", np.asarray(y,np.int64))
        print(part,len(group),"videos,",len(y),"windows")
    return rows


if __name__ == "__main__":
    build_dataset()
