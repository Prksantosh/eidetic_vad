"""Evaluate MRSP loss and PSNR on NORMAL validation videos using a saved checkpoint.

This intentionally does NOT compute AUC or select/check thresholds on test data.
Example:
  python validate_vad_checkpoint.py \\
    --checkpoint runs/Avenue/best_model.pth --device cuda
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import fields
from pathlib import Path

import torch

from train_unified_vad import (
    Config, build_model, resolve_device, run_epoch, seed_all,
)
from mrsp_loss import MRSPLoss
from vad_dataset import VADNextFrameDataset, make_window_loader


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--val-manifest", help="Optional alternate normal-only validation manifest")
    p.add_argument("--root-override", help="Override frame path root if moved")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--output-json")
    args = p.parse_args(argv)
    path = Path(args.checkpoint).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    # Trusted script-created checkpoint only: includes Python/NumPy RNG states.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    allowed = {field.name for field in fields(Config)}
    cfg = Config(**{k:v for k,v in checkpoint["config"].items() if k in allowed})
    cfg.device = args.device
    cfg.num_workers = cfg.num_workers if args.num_workers is None else args.num_workers
    cfg.batch_size = cfg.batch_size if args.batch_size is None else args.batch_size
    cfg.val_manifest = args.val_manifest or cfg.val_manifest
    cfg.root_override = args.root_override or cfg.root_override
    cfg.max_val_batches = None
    cfg.log_every = 0
    device = resolve_device(cfg.device)
    seed_all(cfg.seed, cfg.deterministic)
    dataset = VADNextFrameDataset(
        cfg.val_manifest, split="val", clip_length=cfg.clip_length,
        image_size=cfg.image_size, stride=cfg.val_stride,
        root_override=cfg.root_override,
    )
    loader = make_window_loader(dataset,batch_size=cfg.batch_size,
                                num_workers=cfg.num_workers,seed=cfg.seed + 100_000)
    model = build_model(cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    criterion = MRSPLoss(
        lambda_char=cfg.lambda_char,
        lambda_ms_ssim=cfg.lambda_ms_ssim,
        lambda_motion_grad=cfg.lambda_motion_grad,
        motion_beta=cfg.motion_beta,
        charbonnier_eps=cfg.charbonnier_eps,
    ).to(device)
    log = logging.getLogger("validate_vad_checkpoint")
    summary = run_epoch(
        model=model,criterion=criterion,loader=loader,device=device,
        epoch=int(checkpoint["epoch"]),training=False,
        optimizer=None,scaler=None,cfg=cfg,log=log,
    )
    report = {
        "checkpoint":str(path),
        "checkpoint_epoch":int(checkpoint["epoch"]),
        "validation_manifest":str(Path(cfg.val_manifest).resolve()),
        "validation_videos":len(dataset.videos),
        "validation_windows":len(dataset),
        **summary,
    }
    print(json.dumps(report,indent=2))
    if args.output_json:
        result = Path(args.output_json)
        result.parent.mkdir(parents=True,exist_ok=True)
        result.write_text(json.dumps(report,indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
