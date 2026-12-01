"""Attach existing per-video .npy ground truth to the CS-3D-EMU test manifest.

Run in Spyder with F5 after modifying the CONFIGURATION block below.
Does not modify original manifests, annotation files, or model weights.

Expected source JSONL example:
    {"video_id":"Avenue_test_01_0015", "frames":[".../frame_00000.jpg", ...]}
Expected .npy: LABEL_ROOT / "01_0015.npy" (exact video-stem match)
Creates:
    {"video_id":"Avenue_test_01_0015", "frames":[...], "labels":[0,1,...]}

For AUC, ALL test videos need real ground-truth labels. This script will not
substitute one video's labels for another or create fictitious annotations.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from collections import Counter
import numpy as np

# ====================== EDIT IN SPYDER ==========================
PROJECT_DIR = Path(__file__).resolve().parent

# Use the manifest whose RGB frame paths are already corrected.
SOURCE_MANIFEST = PROJECT_DIR / "data" / "Avenue" / "test_labeled.jsonl"
# If you used the earlier frame repair, select instead:
# SOURCE_MANIFEST = PROJECT_DIR / "data" / "Avenue" / "test_fixed_paths_and_labels.jsonl"

# Enter your actual folder, INCLUDING its current spelling (e.g. test_lables).
LABEL_ROOT = PROJECT_DIR / "datasets" / "Avenue" / "test_labels"

OUTPUT_MANIFEST = PROJECT_DIR / "data" / "Avenue" / "test_ready_for_auc.jsonl"
VERIFY_RGB_FRAMES = True
OVERWRITE_OUTPUT = False  # writes only OUTPUT_MANIFEST, never source or .npy
# ================================================================


def video_stem(record: dict) -> str:
    """Use the part after '_test_' in the manifest's video_id."""
    name = record.get("video_id")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Every JSONL row needs a nonempty video_id")
    suffix = name.split("_test_", 1)[1] if "_test_" in name else name
    if (not suffix or not re.fullmatch(r"[A-Za-z0-9_-]+", suffix)
            or suffix.startswith(".")):
        raise ValueError(f"Unsafe/unrecognized video_id {name!r}")
    return suffix


def load_framewise_labels(label_file: Path, n_frames: int) -> list[int]:
    array = np.load(label_file, allow_pickle=False)
    if array.ndim == 1:
        labels = array
    elif array.ndim == 2 and 1 in array.shape:
        labels = array.reshape(-1)
    elif array.ndim >= 3 and array.shape[0] == n_frames:
        # Frame-first pixel masks: [T,H,W] or [T,H,W,C].
        labels = np.any(array != 0, axis=tuple(range(1, array.ndim))).astype(np.uint8)
    else:
        raise ValueError(f"Unexpected annotation shape {array.shape} in {label_file}. "
                         "Expected [T], [T,1], [1,T], or frame-first masks [T,H,W].")
    if len(labels) != n_frames:
        raise ValueError(
            f"Video label file {label_file.name} has {len(labels)} values, but "
            f"the manifest contains {n_frames} image frames. Check exact video pairing "
            "and extraction stride; do not truncate or pad labels."
        )
    if not np.isfinite(labels).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError(f"{label_file}: annotations must be binary 0/1")
    return [int(v) for v in labels]


def attach_annotations(source: Path, labels_dir: Path, output: Path,
                       *, verify_rgb: bool = True, overwrite: bool = True) -> Path:
    source = Path(source).expanduser().resolve()
    labels_dir = Path(labels_dir).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Source test manifest not found: {source}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Label directory does not exist: {labels_dir}")
    if source == output:
        raise ValueError("OUTPUT_MANIFEST must differ from SOURCE_MANIFEST")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output}")

    records = []
    errors = []
    seen = set()
    for line_num, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        if not isinstance(rec, dict):
            errors.append(f"Line {line_num}: Expected object")
            continue
        try:
            stem = video_stem(rec)
            name = rec["video_id"]
            if name in seen:
                raise ValueError(f"Duplicate video_id {name}")
            seen.add(name)
            frames = rec.get("frames")
            if not isinstance(frames, list) or len(frames) < 2:
                raise ValueError("'frames' must contain at least two image paths")
            if verify_rgb:
                missing = [p for p in frames if not (
                    (Path(p) if Path(p).is_absolute() else source.parent / p).is_file()
                )]
                if missing:
                    raise FileNotFoundError(
                        f"{len(missing)} frame path(s) missing, first: {missing[0]}. "
                        "Correct paths in the source manifest or regenerate it with 01_prepare_dataset_in_spyder.py."
                    )
            label_file = labels_dir / f"{stem}.npy"
            if not label_file.is_file():
                raise FileNotFoundError(f"Missing exact-match annotation: {label_file}. "
                                        f"Do NOT use a different video's .npy file for {name}.")
            labels = load_framewise_labels(label_file, len(frames))
            old = rec.get("labels")
            if old is not None and list(old) != labels:
                raise ValueError("Existing embedded labels disagree with the annotation .npy. "
                                 "Verify the correct video rather than silently overwriting.")
            rec["frames"] = [os.path.relpath((source.parent / p).resolve(), output.parent) if not Path(p).is_absolute() else p for p in frames]
            rec["labels"] = labels  # Required key in vad_dataset.read_video_manifest
            records.append(rec)
            cnt = Counter(labels)
            print(f"OK {name}: {len(frames)} frames, {cnt[0]} normal, {cnt[1]} abnormal "
                  f"| {label_file.name}")
        except (ValueError, OSError, TypeError) as error:
            errors.append(f"Line {line_num}: {rec.get('video_id', '<no ID>')}: {error}")

    if errors:
        print("\nCannot create an AUC-ready manifest. Fix these entries first:")
        for err in errors:
            print("  -", err)
        raise RuntimeError(f"Found {len(errors)} issue(s). No manifest has been written.")
    if not records:
        raise ValueError("The source manifest contains no video records")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                      encoding="utf-8")
    print(f"\nSUCCESS: wrote {len(records)} fully labeled videos to:\n{output}")
    # Crucial: verify with THE SAME LOADER that will be used for evaluation.
    from vad_dataset import read_video_manifest
    checked = read_video_manifest(output, split="test", check_files=verify_rgb,
                                  require_test_labels=True)
    print(f"Verified by vad_dataset.read_video_manifest: {len(checked)} videos")
    return output


if __name__ == "__main__":
    print("Source JSONL :", SOURCE_MANIFEST)
    print("Labels folder:", LABEL_ROOT)
    print("Output JSONL :", OUTPUT_MANIFEST)
    attach_annotations(SOURCE_MANIFEST, LABEL_ROOT, OUTPUT_MANIFEST,
                       verify_rgb=VERIFY_RGB_FRAMES,
                       overwrite=OVERWRITE_OUTPUT)
    print("\nIn 03_test_model_in_spyder.py set:\nTEST_MANIFEST = "
          "PROJECT_DIR / 'data' / 'Avenue' / 'test_ready_for_auc.jsonl'")
