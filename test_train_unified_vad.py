"""Synthetic integration tests for train_unified_vad.py. These are not VAD results.

Run: python test_train_unified_vad.py
"""
from __future__ import annotations
import csv
import json
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from train_unified_vad import Config, build_dataloaders, build_model, train


def make_manifests(root: Path):
    paths = []
    for split, video_ids in (("train", ("tr1", "tr2")), ("val", ("va1",))):
        manifest = root / f"{split}.jsonl"
        with manifest.open("w", encoding="utf-8") as f:
            for video in video_ids:
                folder = root / "frames" / video
                folder.mkdir(parents=True)
                images = []
                for i in range(7):
                    # Smooth, moving patch to exercise next-frame prediction.
                    arr = np.full((64,64,3), 35+7*i, dtype=np.uint8)
                    arr[12:24, 4+2*i:16+2*i, 1] = 180
                    filename = folder / f"{i:03d}.png"
                    Image.fromarray(arr).save(filename)
                    images.append(str(filename))
                f.write(json.dumps({"video_id":video,"normal_only":True,"frames":images})+"\n")
        paths.append(str(manifest))
    return paths


def run_tests():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="cs3demu_train_smoke_") as tmp:
        root = Path(tmp)
        train_manifest, val_manifest = make_manifests(root)
        config = Config(
            train_manifest=train_manifest, val_manifest=val_manifest,
            output_dir=str(root / "run"), image_size=64,
            clip_length=2, train_stride=2, val_stride=2,
            encoder_channels="8,16,24,32", decoder_channels="24,16,8,8",
            encoder_deformable=False, decoder_deformable=False,
            memory_dim=16, memory_capacity=4, top_k=2,
            epochs=2, batch_size=2, num_workers=0, seed=92,
            scheduler="plateau", early_stopping_patience=10,
            grad_accum_steps=2, amp=False, log_every=0,
        )
        loader, val_loader, info = build_dataloaders(config)
        assert len(loader.dataset) == 6 and len(val_loader.dataset) == 3, info
        net = build_model(config)
        batch = next(iter(loader))
        predicted, state = net(batch["input_frames"], state=None,
                               frame_indices=batch["input_indices"],
                               video_ids=batch["video_id"])
        assert predicted.shape == batch["target_frame"].shape == (2,3,64,64)
        summary1 = train(config)
        run_dir = Path(config.output_dir)
        assert summary1["last_epoch"] == 2
        assert (run_dir/"best_model.pth").is_file()
        assert (run_dir/"last_model.pth").is_file()
        with (run_dir/"metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        assert {int(r["epoch"]) for r in rows} == {1,2}
        assert all(float(r["train_total"]) > 0 and float(r["val_total"]) > 0 for r in rows)
        assert all(float(r["val_psnr"]) > 0 for r in rows)
        ckpt = torch.load(run_dir/"last_model.pth", map_location="cpu",weights_only=False)
        assert ckpt["epoch"] == 2
        assert "scaler_state_dict" in ckpt and "rng_state" in ckpt
        assert ckpt["optimizer_state_dict"]["state"]

        resumed = replace(config, epochs=4, resume=str(run_dir/"last_model.pth"))
        summary2 = train(resumed)
        with (run_dir/"metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [int(r["epoch"]) for r in rows] == [1,2,3,4]
        assert summary2["last_epoch"] == 4
        assert summary2["best_epoch"] >= 1
        assert (run_dir/"run_config.json").is_file()
        assert (run_dir/"summary.json").is_file()
        print("PASS: data alignment, shapes, MRSP loss, gradient accumulation, logs, checkpoints, resume.")

        # Guard against changing architecture when resuming.
        try:
            train(replace(resumed, memory_dim=24))
        except ValueError as e:
            assert "Cannot resume" in str(e)
        else:
            raise AssertionError("architecture mismatch should be rejected")

        # Guard against train/validation video leakage.
        try:
            build_dataloaders(replace(config, val_manifest=train_manifest))
        except ValueError as e:
            assert "Overlapping video IDs" in str(e) or "Frame leakage" in str(e)
        else:
            raise AssertionError("Split leakage should be rejected")
        print("PASS: checkpoint configuration guard and split-leakage guard.")


if __name__ == "__main__":
    run_tests()
