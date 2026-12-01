"""Generate VAD JSONL manifests in Spyder (Run/F5, no terminal commands).

Edit the PATH SETTINGS below. Your input should be extracted image frames,
arranged with one subfolder per chronological video.
The training videos must be verified normal-only.
"""
from pathlib import Path
import sys

# ==================== EDIT THESE SETTINGS ====================
# Put this file in the same folder as prepare_vad_manifests.py, or change PROJECT_DIR.
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_NAME = "Avenue"
TRAIN_FRAMES_DIR = PROJECT_DIR / "datasets" / DATASET_NAME / "train_frames"
TEST_FRAMES_DIR = PROJECT_DIR / "datasets" / DATASET_NAME / "test_frames"

# Either supply a directory of matching per-video test labels, or use None.
# Test annotations are NOT used during training.
TEST_LABELS_DIR = None  # e.g. Path(r"D:\Datasets\Avenue\test_labels")

# Optional separate normal-validation videos; if None, split training videos.
VALIDATION_FRAMES_DIR = None
VALIDATION_FRACTION = 0.125
RANDOM_SEED = 42

MANIFEST_DIR = PROJECT_DIR / "data" / DATASET_NAME
OVERWRITE_MANIFESTS = False  # Set True only if intentional.
# ============================================================


def main():
    sys.path.insert(0, str(PROJECT_DIR))
    from prepare_vad_manifests import main as build_manifests

    for title, path in (("train", TRAIN_FRAMES_DIR), ("test", TEST_FRAMES_DIR)):
        if not path.is_dir():
            raise FileNotFoundError(f"{title} frame directory not found: {path}")
    if TEST_LABELS_DIR is not None and not TEST_LABELS_DIR.is_dir():
        raise FileNotFoundError(f"Test label directory not found: {TEST_LABELS_DIR}")
    if VALIDATION_FRAMES_DIR is not None and not VALIDATION_FRAMES_DIR.is_dir():
        raise FileNotFoundError(f"Validation frame directory not found: {VALIDATION_FRAMES_DIR}")

    args = [
        "--dataset", DATASET_NAME,
        "--train-root", str(TRAIN_FRAMES_DIR),
        "--test-root", str(TEST_FRAMES_DIR),
        "--output-dir", str(MANIFEST_DIR),
        "--val-fraction", str(VALIDATION_FRACTION),
        "--seed", str(RANDOM_SEED),
    ]
    if VALIDATION_FRAMES_DIR is not None:
        args += ["--val-root", str(VALIDATION_FRAMES_DIR)]
    if TEST_LABELS_DIR is not None:
        args += ["--test-labels-root", str(TEST_LABELS_DIR)]
    else:
        args.append("--allow-unlabeled-test")
    if OVERWRITE_MANIFESTS:
        args.append("--overwrite")

    print("Preparing dataset manifests in:", MANIFEST_DIR)
    build_manifests(args)
    print("\nTraining manifest:", MANIFEST_DIR / "train_normal.jsonl")
    print("Validation manifest:", MANIFEST_DIR / "val_normal.jsonl")
    print("\nManifest generation complete. Review the train/val video split before training.")


if __name__ == "__main__":
    main()
