"""Convert verified, per-video annotations to binary labels without guessing video IDs.
New integration utility for the supplied Spyder launcher; no model changes.
"""
from pathlib import Path
import json
import os
import re

import numpy as np
from PIL import Image
from prepare_vad_manifests import read_label_file, natural_key, LABEL_EXTENSIONS


def convert_manifest_annotations(source_manifest, ground_truth_dir, output_npy_dir,
                                 output_manifest, *, dataset='Avenue', mat_key='volLabel',
                                 mat_time_axis=0, source_map=None, overwrite=False):
    source = Path(source_manifest).resolve()
    ground = Path(ground_truth_dir).resolve()
    output = Path(output_manifest).resolve()
    npy_dir = Path(output_npy_dir).resolve()
    if source == output:
        raise ValueError('Output manifest must differ from source')
    if not ground.is_dir():
        raise FileNotFoundError(ground)
    if mat_time_axis is None:
        raise ValueError('Set the actual mask temporal axis explicitly')
    rows, pending, report, seen = [], [], [], set()
    mapping = source_map or {}
    for line in source.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        name = row['video_id']
        stem = name.split('_test_', 1)[-1]
        if not re.fullmatch(r'[A-Za-z0-9_-]+', stem) or stem in seen:
            raise ValueError(f'Unsafe or duplicate video stem: {stem}')
        seen.add(stem)
        if row.get('dataset', dataset) != dataset:
            raise ValueError(f'{name}: unexpected dataset')
        frames = row['frames']
        if len(frames) < 2:
            raise ValueError(f'{name}: too few frames')
        resolved = [(source.parent / p).resolve() for p in frames]
        if not all(p.is_file() for p in resolved):
            raise FileNotFoundError(f'{name}: missing frame files; repair manifest first')
        explicit = mapping.get(name, mapping.get(stem))
        if explicit is not None:
            p = (ground / explicit).resolve()
        else:
            # No automatic mapping from vol01 to a clip named 01_0015.
            options = [ground / stem] + [ground / (stem + ext) for ext in LABEL_EXTENSIONS]
            found = [p for p in options if p.exists()]
            if len(found) != 1:
                raise ValueError(f'{name}: expected one exact annotation match, found {found}; set SOURCE_MAP')
            p = found[0]
        if p.is_dir():
            masks = sorted((x for x in p.iterdir() if x.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}), key=lambda x: natural_key(x.name))
            if len(masks) != len(frames):
                raise ValueError(f'{name}: mask count differs from frame count')
            labels = []
            for mask in masks:
                with Image.open(mask) as im:
                    labels.append(int(np.any(np.asarray(im) != 0)))
        else:
            if p.suffix.lower() in {'.npy','.npz'}:
                # Disallow pickled arrays in the new converter.
                arr = np.load(p, allow_pickle=False)
                if isinstance(arr, np.lib.npyio.NpzFile):
                    with arr as z:
                        for key in z.files:
                            _ = z[key]
            labels = read_label_file(p, len(frames), mat_key=mat_key, temporal_axis=mat_time_axis)
        if row.get('labels') is not None and row['labels'] != labels:
            raise ValueError(f'{name}: existing labels disagree with annotation')
        row['labels'] = labels
        row['frames'] = [os.path.relpath(p, output.parent) for p in resolved]
        dest = npy_dir / (stem + '.npy')
        rows.append(row)
        pending.append((dest, np.asarray(labels, dtype=np.uint8)))
        report.append({'video_id':name, 'frames':len(labels), 'anomaly_frames':sum(labels)})
    if not rows:
        raise ValueError('Empty manifest')
    if not overwrite:
        for path in [output, *(p for p, _ in pending)]:
            if path.exists():
                raise FileExistsError(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    npy_dir.mkdir(parents=True, exist_ok=True)
    for path, labels in pending:
        np.save(path, labels, allow_pickle=False)
    output.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    return report
