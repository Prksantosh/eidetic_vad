"""Build chronology-preserving VAD JSONL manifests from already-extracted frames.

Example:
 python prepare_vad_manifests.py --dataset Avenue \
   --train-root /data/Avenue/train_frames --test-root /data/Avenue/test_frames \
   --test-labels-root /data/Avenue/test_labels --output-dir ./data/avenue \
   --val-fraction 0.125 --seed 42

The tool NEVER creates anomaly labels. Test labels are loaded from matching
per-video files (npy/npz/json/txt/csv/mat). When datasets ship pixel masks,
nonzero pixels are reduced to frame-level anomaly labels (not localization).
Only point --train-root at verified NORMAL-only videos.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
LABEL_EXTENSIONS = ('.npy', '.npz', '.json', '.csv', '.txt', '.mat')


def natural_key(s: str):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', s)]


def video_directories(root: Path) -> List[Tuple[Path, List[Path], str]]:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Frame root directory not found: {root}')
    videos = []
    for folder in sorted([root, *(p for p in root.rglob('*') if p.is_dir())]):
        frames = sorted([p.resolve() for p in folder.iterdir()
                         if p.is_file() and p.suffix.lower() in EXTENSIONS],
                        key=lambda p: natural_key(p.name))
        if not frames:
            continue
        relative = folder.relative_to(root).as_posix()
        if relative == '.':
            relative = root.name
        videos.append((folder.resolve(), frames, relative))
    if not videos:
        raise ValueError(f'No image sequences found below {root}')
    return videos


def _as_frame_labels(data: Any, count: int, source: Path, temporal_axis: int = 0) -> List[int]:
    x = np.asarray(data)
    if x.dtype == object:
        # e.g. MATLAB cell array containing one pixel-level mask per frame.
        cells = x.ravel(order='F')
        if len(cells) != count:
            raise ValueError(f'{source}: object/cell-array entries {len(cells)} != frames {count}')
        return [int(bool(np.any(np.asarray(cell)))) for cell in cells]
    if x.ndim == 0:
        raise ValueError(f'{source}: a scalar cannot represent per-frame labels')
    if x.ndim == 1:
        if x.shape[0] != count:
            raise ValueError(f'{source}: {x.shape[0]} labels != {count} frames')
        seq = x
    elif x.ndim == 2 and x.size == count and 1 in x.shape:
        seq = x.reshape(-1)
    else:
        # Never guess the temporal axis: a spatial dimension could equal the
        # expected frame count, making automatic inference silently wrong.
        axis = temporal_axis % x.ndim
        if x.shape[axis] != count:
            raise ValueError(f'{source}: temporal axis {axis} of mask shape {x.shape} '
                             f'contains {x.shape[axis]} frames; expected {count}. '
                             'Specify --mask-time-axis explicitly if needed.')
        seq = np.moveaxis(x, axis, 0)
        seq = np.any(seq != 0, axis=tuple(range(1, seq.ndim))).astype(int)
    if not np.all(np.isfinite(np.asarray(seq, dtype=float))):
        raise ValueError(f'{source}: nonfinite labels')
    # Scalar labels should already be binary, rather than arbitrary scores.
    vals = np.asarray(seq).ravel()
    if np.any((vals != 0) & (vals != 1)):
        raise ValueError(f'{source}: expected binary 0/1 frame labels or pixel masks')
    return [int(v) for v in vals]


def read_label_file(file: Path, n_frames: int, *, mat_key: str = 'volLabel', temporal_axis: int = 0) -> List[int]:
    suffix = file.suffix.lower()
    if suffix == '.npy':
        x = np.load(file, allow_pickle=True)
    elif suffix == '.npz':
        with np.load(file, allow_pickle=True) as arr:
            key = 'labels' if 'labels' in arr else (arr.files[0] if len(arr.files) == 1 else None)
            if key is None:
                raise ValueError(f'{file}: NPZ has multiple keys; expected a labels key')
            x = arr[key]
    elif suffix == '.json':
        obj = json.loads(file.read_text(encoding='utf-8'))
        x = obj.get('labels', obj.get('anomaly_labels')) if isinstance(obj, dict) else obj
        if x is None:
            raise ValueError(f'{file}: JSON must be a list or contain labels')
    elif suffix in ('.txt', '.csv'):
        with file.open('r', encoding='utf-8') as f:
            raw = f.read().strip()
        tokens = [v for v in re.split(r'[\s,;]+', raw) if v]
        x = np.asarray([float(t) for t in tokens])
    elif suffix == '.mat':
        try:
            from scipy.io import loadmat
        except ImportError as e:
            raise ImportError('Reading .mat annotations requires scipy. pip install scipy') from e
        values = loadmat(file)
        if mat_key not in values:
            keys = [k for k in values if not k.startswith('__')]
            raise KeyError(f'{file}: missing MAT key {mat_key!r}. Available: {keys}')
        x = values[mat_key]
    else:
        raise ValueError(f'Unsupported label extension: {suffix}')
    return _as_frame_labels(x, n_frames, file, temporal_axis=temporal_axis)


def find_label_file(labels_root: Path, rel: str) -> Path:
    relpath = Path(rel)
    # Prefer matching relative folder path to avoid same-name video collisions.
    candidates = [labels_root / relpath.with_suffix(ext) for ext in LABEL_EXTENSIONS]
    candidates += [labels_root / (relpath.name + ext) for ext in LABEL_EXTENSIONS]
    found = list(dict.fromkeys(p.resolve() for p in candidates if p.is_file()))
    if len(found) != 1:
        raise FileNotFoundError(f'Expected exactly one label file for {rel}: found {found}')
    return found[0]


def manifest_record(
    video_dir: Path, frames: List[Path], rel: str, *, split: str,
    dataset: str, output_dir: Path, labels_root: Optional[Path],
    mat_key: str, mask_time_axis: int, allow_unlabeled_test: bool,
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        'video_id': f'{dataset}_{split}_{rel.replace("/", "__")}',
        'scene_id': '',  # set actual camera/scene metadata manually if available
        'dataset': dataset,
        'frames': [os.path.relpath(p, output_dir) for p in frames],
    }
    if split != 'test':
        record['normal_only'] = True
    elif labels_root is None:
        if not allow_unlabeled_test:
            raise ValueError('Test labels required. Set --test-labels-root, or explicitly --allow-unlabeled-test')
    else:
        label_path = find_label_file(labels_root, rel)
        record['labels'] = read_label_file(label_path, len(frames), mat_key=mat_key, temporal_axis=mask_time_axis)
    return record


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f'{path} exists; add --overwrite to replace')
    path.write_text(''.join(json.dumps(obj) + '\n' for obj in rows), encoding='utf-8')


def main(argv=None):
    p = argparse.ArgumentParser(description='Build normal-train, normal-validation and labeled-test JSONL manifests')
    p.add_argument('--dataset', required=True, help='e.g. Avenue, ShanghaiTech or UBnormal')
    p.add_argument('--train-root', required=True, type=Path, help='Directory containing verified normal training videos')
    p.add_argument('--val-root', type=Path, help='Optional separate verified normal validation videos')
    p.add_argument('--test-root', required=True, type=Path)
    p.add_argument('--test-labels-root', type=Path, default=None)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--val-fraction', type=float, default=0.10,
                   help='Held-out fraction of entire training videos if --val-root absent')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--mat-key', default='volLabel', help='MATLAB pixel annotation variable')
    p.add_argument('--mask-time-axis', type=int, default=0,
                   help='Temporal axis in dense pixel masks (default 0: [T,H,W]; use 2 for [H,W,T])')
    p.add_argument('--allow-unlabeled-test', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args(argv)
    train = video_directories(a.train_root)
    test = video_directories(a.test_root)
    if a.val_root:
        val = video_directories(a.val_root)
    else:
        if not 0 < a.val_fraction < 1 or len(train) < 2:
            raise ValueError('Video-level validation split requires >=2 normal training videos and 0<val-fraction<1')
        import random
        ids = list(range(len(train)))
        random.Random(a.seed).shuffle(ids)
        n_val = max(1, min(len(train)-1, round(len(train) * a.val_fraction)))
        val_ids = set(ids[:n_val])
        val = [v for i, v in enumerate(train) if i in val_ids]
        train = [v for i, v in enumerate(train) if i not in val_ids]
    # A video cannot be assigned to two partitions.
    groups = {s: {v[0] for v in vs} for s, vs in [('train',train),('val',val),('test',test)]}
    for left, right in [('train','val'), ('train','test'), ('val','test')]:
        if groups[left] & groups[right]:
            raise ValueError(f'Overlapping video folders in {left}/{right}')
    out = a.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    labels_root = a.test_labels_root.expanduser().resolve() if a.test_labels_root else None
    targets = {'train':'train_normal.jsonl','val':'val_normal.jsonl','test':'test_labeled.jsonl'}
    if not a.overwrite:
        for target in targets.values():
            if (out / target).exists():
                raise FileExistsError(f'{out / target} exists; use --overwrite')
    for split, records in [('train',train), ('val',val), ('test',test)]:
        data = [manifest_record(*record, split=split, dataset=a.dataset,
                                output_dir=out, labels_root=labels_root,
                                mat_key=a.mat_key, mask_time_axis=a.mask_time_axis,
                                allow_unlabeled_test=a.allow_unlabeled_test)
                for record in records]
        dest = out / targets[split]
        write_jsonl(dest, data, overwrite=a.overwrite)
        print(f'{split:>5}: {len(data):>4} videos, {sum(len(v["frames"]) for v in data):>7} frames -> {dest}')
    print('IMPORTANT: verify original dataset frame order and label alignment before training/evaluation.')


if __name__ == '__main__':
    main()
