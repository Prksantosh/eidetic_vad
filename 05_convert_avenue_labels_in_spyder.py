"""Spyder F5 launcher: generate true Avenue frame-level .npy labels + test manifest.

Requires original ground-truth annotations (.mat or per-frame pixel masks).
Never fill missing annotation labels with zeros. Edit the settings below.
"""
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parent
DATASET = 'Avenue'

# The EXISTING unlabeled test manifest produced by 01_prepare_dataset_in_spyder.py
SOURCE_TEST_MANIFEST = PROJECT_DIR / 'data' / DATASET / 'test_labeled.jsonl'

# Directory containing official vol01.mat/vol02.mat/... or 1_label.mat/... files.
# Alternatively this may contain 01/, 02/, ... folders of pixel-mask PNGs.
GROUND_TRUTH_DIR = PROJECT_DIR / 'datasets' / DATASET / 'ground_truth_demo'

OUTPUT_NPY_DIR = PROJECT_DIR / 'datasets' / DATASET / 'test_labels'
OUTPUT_LABELED_MANIFEST = PROJECT_DIR / 'data' / DATASET / 'test_with_labels.jsonl'

MAT_KEY = 'volLabel'
MAT_TIME_AXIS = 0  # Set the actual temporal axis for dense masks; do not guess.
OVERWRITE = False

# Define an explicit mapping when extracted VIDEO names do not match ground truth.
# Keys may be the full manifest video_id or the suffix after 'Avenue_test_'.
# Examples: {'01_0015': r'D:\Datasets\Avenue\ground_truth_demo\01_0015.mat'}
# Do NOT map e.g. 01_0015 to vol01.mat without verifying it is really the same video.
SOURCE_MAP = {}


def main():
    sys.path.insert(0, str(PROJECT_DIR))
    from convert_avenue_labels import convert_manifest_annotations
    report = convert_manifest_annotations(
        SOURCE_TEST_MANIFEST, GROUND_TRUTH_DIR,
        OUTPUT_NPY_DIR, OUTPUT_LABELED_MANIFEST,
        dataset=DATASET, mat_key=MAT_KEY, mat_time_axis=MAT_TIME_AXIS,
        source_map=SOURCE_MAP, overwrite=OVERWRITE,
    )
    print('\nAll test videos labeled:', len(report))
    print('Labels saved to:', OUTPUT_NPY_DIR)
    print('Labeled test manifest:', OUTPUT_LABELED_MANIFEST)
    print('\nNext: in 03_test_model_in_spyder.py set TEST_MANIFEST =',
          repr(str(OUTPUT_LABELED_MANIFEST)))


if __name__ == '__main__':
    main()
