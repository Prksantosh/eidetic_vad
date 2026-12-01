"""Video datasets for RHCNet-SE -> CS-3D-EMU -> RHCNet prediction-based VAD.

Normal-only training and validation: a sequence x[t:t+T] predicts x[t+T].
Window samples NEVER cross video boundaries. At test, target labels belong to the
predicted frame, not the last input frame.

The file format matches Experiment 2's per-video JSONL manifests:
    {"video_id":"train_001", "normal_only":true,
     "frames":["frames/train_001/0000.png", "frames/train_001/0001.png", ...]}
    {"video_id":"test_001", "scene_id":"camera_a",
     "frames":[...], "labels":[0,0,1,0,...]}

Paths are relative to the containing JSONL file, unless absolute. All frames
must be listed in chronological order; each entry represents one actual frame.
Training/validation labels must be all 0 or `normal_only: true`. Test labels
must be frame-wise 0/1 for supervised assessment (optional for inference).

Dependencies: torch, numpy, pillow. No torchvision required for data loading.
"""
from __future__ import annotations

import json
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info


@dataclass(frozen=True)
class VideoRecord:
    video_id: str
    frames: Tuple[Path, ...]
    labels: Optional[Tuple[int, ...]] = None
    scene_id: str = ""
    dataset: str = ""

    def __len__(self) -> int:
        return len(self.frames)


def read_video_manifest(
    manifest_path: Union[str, Path],
    *,
    split: str,
    root_override: Optional[Union[str, Path]] = None,
    check_files: bool = True,
    require_test_labels: bool = True,
    require_normal_train: bool = True,
    allow_mixed_labeled_train: bool = False,
) -> List[VideoRecord]:
    """Load one-video-per-line JSONL, enforcing normal-only train/val splits.

    root_override: optional base directory for relative `frames` paths; absent
    means relative to the manifest file itself (compatible with Experiment 2).
    """
    split = split.lower()
    if split not in {"train", "val", "test", "inference"}:
        raise ValueError("split must be train, val, test, or inference")
    manifest = Path(manifest_path).expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    base = Path(root_override).expanduser().resolve() if root_override else manifest.parent
    videos: List[VideoRecord] = []
    seen_ids = set()
    seen_paths: Dict[Path, str] = {}
    with manifest.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{manifest}:{line_no} invalid JSON: {e}") from e
            if not isinstance(item, dict):
                raise ValueError(f"{manifest}:{line_no}: expected JSON object")
            name = item.get("video_id")
            if not isinstance(name, str) or not name.strip() or name in seen_ids:
                raise ValueError(f"{manifest}:{line_no}: empty/duplicate video_id {name!r}")
            seen_ids.add(name)
            paths = item.get("frames")
            if not isinstance(paths, list) or len(paths) < 2 or any(not isinstance(x, str) for x in paths):
                raise ValueError(f"{name}: frames must be a list of >=2 paths")
            full_paths = tuple((base / p).resolve() for p in paths)
            if len(set(full_paths)) != len(full_paths):
                raise ValueError(f"{name}: duplicate frames")
            for p in full_paths:
                if p in seen_paths:
                    raise ValueError(f"Frame {p} belongs to both {seen_paths[p]} and {name}")
                seen_paths[p] = name
                if check_files and not p.is_file():
                    raise FileNotFoundError(f"Video {name}: missing frame {p}")
            labels = item.get("labels")
            if labels is not None:
                if (not isinstance(labels, list) or len(labels) != len(full_paths)
                        or any(type(value) is not int or value not in (0, 1) for value in labels)):
                    raise ValueError(f"{name}: labels must be 0/1 integers for EVERY frame")
                labels = tuple(labels)
            if split in ("train", "val") and require_normal_train:
                if labels is not None and any(labels):
                    if split != "train" or not allow_mixed_labeled_train or item.get("normal_only") is True:
                        raise ValueError(f"{name}: {split} video contains abnormal labels. "
                                         "For mixed labeled training videos, set allow_mixed_train=True "
                                         "and use only fully normal training windows.")
                if labels is None and item.get("normal_only") is not True:
                    raise ValueError(f"{name}: {split} video requires normal_only:true or all-zero labels")
            if split == "test" and require_test_labels and labels is None:
                raise ValueError(f"{name}: frame-level test labels required for AUC")
            videos.append(VideoRecord(name, full_paths, labels,
                                      str(item.get("scene_id", "")),
                                      str(item.get("dataset", ""))))
    if not videos:
        raise ValueError(f"No videos in {manifest}")
    return videos


def guard_video_split_leakage(
    train: Sequence[VideoRecord],
    val: Sequence[VideoRecord],
    test: Sequence[VideoRecord],
) -> None:
    """Raise on repeated video ID or shared frame path across separate splits."""
    splits = {"train": train, "val": val, "test": test}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        a, b = splits[left], splits[right]
        repeated_ids = {v.video_id for v in a} & {v.video_id for v in b}
        if repeated_ids:
            raise ValueError(f"Overlapping video IDs in {left} and {right}: {sorted(repeated_ids)[:5]}")
        apaths = {p for v in a for p in v.frames}
        bpaths = {p for v in b for p in v.frames}
        overlap = apaths & bpaths
        if overlap:
            raise ValueError(f"Frame leakage between {left} and {right}: {next(iter(overlap))}")


def _normalize_image_size(size: Union[int, Tuple[int, int]], multiple: int) -> Tuple[int, int]:
    dims = (size, size) if isinstance(size, int) else tuple(size)
    if len(dims) != 2 or any(type(v) is not int or v < 1 for v in dims):
        raise ValueError("image_size must be positive int or (height, width)")
    if multiple > 0 and any(v % multiple for v in dims):
        raise ValueError(f"Image dimensions {dims} must be divisible by {multiple} (encoder stride)")
    return dims


def load_rgb_frame(path: Path, image_size: Tuple[int, int]) -> Tensor:
    """RGB image as contiguous float32 [3,H,W] in [0,1]."""
    h, w = image_size
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
        if image.size != (w, h):
            image = image.resize((w, h), Image.Resampling.BILINEAR)
        arr = np.asarray(image, dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous().float().div_(255.0)


class VADNextFrameDataset(Dataset):
    """Map-style independent clips for normal training/validation or test AUC.

    `sample['input_frames']`:  [T,3,H,W]
    `sample['target_frame']`:  [3,H,W]
    `sample['previous_frame']`:[3,H,W] = last observed frame (MRSP-Loss)
    `sample['target_label']`:  int64 scalar 0/1, -1 when genuinely unlabeled
    `sample['input_indices']`: int64 [T], absolute indices within the video
    `sample['target_index']`:  int64 scalar

    A DataLoader with batch_size=B gives [B,T,3,H,W] and [B,3,H,W].

    IMPORTANT: these are *independent* windows. Use state=None for each batch,
    even if adjacent windows overlap. For stateful inference use VADFrameStream.
    """
    def __init__(
        self,
        manifest: Union[str, Path, Sequence[VideoRecord]],
        *,
        split: str,
        clip_length: int = 10,
        image_size: Union[int, Tuple[int, int]] = 256,
        stride: int = 1,
        hflip_probability: float = 0.0,
        strict_video_length: bool = False,
        allow_mixed_train: bool = False,
        require_test_labels: bool = True,
        check_files: bool = True,
        encoder_stride: int = 16,
        root_override: Optional[Union[str, Path]] = None,
    ):
        if clip_length < 1 or stride < 1:
            raise ValueError("clip_length and stride must be >= 1")
        if not 0 <= hflip_probability <= 1:
            raise ValueError("hflip_probability must be between 0 and 1")
        self.split = split.lower()
        if self.split not in {"train", "val", "test", "inference"}:
            raise ValueError("split must be train, val, test, or inference")
        if hflip_probability and self.split != "train":
            raise ValueError("Random augmentation is allowed only for training")
        self.clip_length = int(clip_length)
        self.image_size = _normalize_image_size(image_size, encoder_stride)
        self.stride = stride
        if allow_mixed_train and self.split != 'train':
            raise ValueError('allow_mixed_train is for train split only')
        self.hflip_probability = float(hflip_probability)
        self.allow_mixed_train = allow_mixed_train
        self.videos = (read_video_manifest(manifest, split=self.split, check_files=check_files,
                                           require_test_labels=require_test_labels,
                                           allow_mixed_labeled_train=allow_mixed_train,
                                           root_override=root_override)
                       if isinstance(manifest, (str, Path)) else list(manifest))
        self.samples: List[Tuple[int, int]] = []
        self.skipped_videos: List[str] = []
        for vi, video in enumerate(self.videos):
            if len(video) <= self.clip_length:
                if strict_video_length:
                    raise ValueError(f"Video {video.video_id} has {len(video)} frames; needs >{self.clip_length}")
                self.skipped_videos.append(video.video_id)
                continue
            for s in range(0, len(video)-self.clip_length, stride):
                # For explicitly labeled mixed training videos (e.g. a supervised
                # benchmark), NEVER train on windows containing any abnormal frame.
                # This filtering consumes training labels; declare the supervision
                # level explicitly in the manuscript.
                if self.split == 'train' and video.labels is not None:
                    if any(video.labels[s:s+self.clip_length+1]):
                        continue
                self.samples.append((vi, s))
        if self.skipped_videos:
            warnings.warn(f"Skipped {len(self.skipped_videos)} short videos: {self.skipped_videos[:6]}",
                          stacklevel=2)
        if not self.samples:
            raise ValueError(f"No {self.split} windows with clip_length={clip_length}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Union[str, Tensor]]:
        vi, start = self.samples[index]
        video = self.videos[vi]
        stop = start + self.clip_length
        frames = torch.stack([load_rgb_frame(p, self.image_size)
                              for p in video.frames[start:stop+1]], dim=0)
        if self.hflip_probability and torch.rand(()) < self.hflip_probability:
            # Apply same transform to every frame, including the target.
            frames = torch.flip(frames, dims=(-1,))
        label = video.labels[stop] if video.labels is not None else (-1 if self.split in ('test', 'inference') else 0)
        return {
            "input_frames": frames[:-1].contiguous(),
            "target_frame": frames[-1].contiguous(),
            "previous_frame": frames[-2].contiguous(),
            "input_indices": torch.arange(start, stop, dtype=torch.long),
            "target_index": torch.tensor(stop, dtype=torch.long),
            "target_label": torch.tensor(label, dtype=torch.long),
            "video_id": video.video_id,
            "scene_id": video.scene_id,
            "dataset": video.dataset,
        }


class VADFrameStream(IterableDataset):
    """Video-ordered frame stream for continuous CS-3D-EMU inference.

    Pass to DataLoader(..., batch_size=None, num_workers=0); each item includes:
       frame [3,H,W], frame_index, label (or -1), is_video_start, is_video_end.
    During streaming, retain model state within a video and reset on
    is_video_start. Never feed a frame twice just because clips overlap.
    Model prediction after consuming frame t is for frame t+1, so evaluate
    against the NEXT stream item once it arrives. Do not use test labels to
    decide memory writes. Requires chronological, contiguous frame lists.
    """
    def __init__(
        self,
        manifest: Union[str, Path, Sequence[VideoRecord]],
        *,
        split: str = "test",
        image_size: Union[int, Tuple[int, int]] = 256,
        check_files: bool = True,
        require_test_labels: bool = True,
        encoder_stride: int = 16,
    ):
        self.split = split
        self.image_size = _normalize_image_size(image_size, encoder_stride)
        self.videos = (read_video_manifest(manifest, split=split, check_files=check_files,
                                           require_test_labels=require_test_labels)
                       if isinstance(manifest, (str, Path)) else list(manifest))

    def __iter__(self) -> Iterator[Dict[str, Union[str, Tensor, bool]]]:
        if get_worker_info() is not None:
            raise RuntimeError("VADFrameStream requires num_workers=0 to ensure ordered stateful evaluation")
        for video in self.videos:
            for index, path in enumerate(video.frames):
                yield {
                    "frame": load_rgb_frame(path, self.image_size),
                    "frame_index": torch.tensor(index, dtype=torch.long),
                    "label": torch.tensor(video.labels[index] if video.labels is not None else -1,
                                          dtype=torch.long),
                    "video_id": video.video_id,
                    "scene_id": video.scene_id,
                    "dataset": video.dataset,
                    "is_video_start": index == 0,
                    "is_video_end": index == len(video.frames)-1,
                }


def _worker_seed(worker_id: int) -> None:
    # Torch's DataLoader assigns each worker a unique torch.initial_seed().
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def make_window_loader(
    dataset: VADNextFrameDataset,
    *,
    batch_size: int = 3,
    num_workers: int = 0,
    seed: int = 42,
    drop_last: bool = False,
    pin_memory: Optional[bool] = None,
) -> DataLoader:
    """Shuffle only normal training windows, never validation/test windows."""
    generator = torch.Generator().manual_seed(seed)
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=dataset.split == 'train',
        num_workers=num_workers, pin_memory=pin_memory,
        drop_last=drop_last if dataset.split == 'train' else False,
        worker_init_fn=_worker_seed, generator=generator,
        persistent_workers=num_workers > 0,
    )


def make_stream_loader(dataset: VADFrameStream) -> DataLoader:
    return DataLoader(dataset, batch_size=None, num_workers=0, pin_memory=torch.cuda.is_available())


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Inspect aligned VAD dataset windows")
    p.add_argument("--manifest", required=True)
    p.add_argument("--split", choices=["train", "val", "test", "inference"], default="train")
    p.add_argument("--clip-length", type=int, default=10)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=3)
    a = p.parse_args()
    d = VADNextFrameDataset(a.manifest, split=a.split, clip_length=a.clip_length, image_size=a.image_size)
    batch = next(iter(make_window_loader(d, batch_size=a.batch_size)))
    print('videos=', len(d.videos), 'samples=', len(d), 'skipped=', len(d.skipped_videos))
    for k, v in batch.items():
        print(k, tuple(v.shape) if torch.is_tensor(v) else v[:2])
