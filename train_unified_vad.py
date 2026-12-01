"""Train/validate the RHCNet-SE -> CS-3D-EMU -> RHCNet future-frame VAD model.

Inputs: two disjoint NORMAL-video JSONL manifests created with prepare_vad_manifests.py.
All overlapping training/validation windows are independent (state=None). The
next-frame target is NOT included in the input sequence. No test labels or
anomaly thresholds are used in training or checkpoint selection.

Artifacts: best_model.pth, last_model.pth, metrics.csv, metrics.jsonl,
run_config.json, summary.json, train.log. Checkpoints include model, optimizer,
scheduler, GradScaler, early-stop state, and RNG states for safe resume.

Example:
 python train_unified_vad.py --train-manifest data/Avenue/train_normal.jsonl \\
   --val-manifest data/Avenue/val_normal.jsonl --output-dir runs/Avenue \\
   --clip-length 10 --image-size 256 --batch-size 3 --epochs 100 --device cuda

Dependencies: torch, torchvision (for DeformConv2d), numpy, pillow.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from unified_vad import UnifiedPredictiveVAD
from mrsp_loss import MRSPLoss
from vad_dataset import VADNextFrameDataset, guard_video_split_leakage, make_window_loader


TRACKED = (
    "total", "charbonnier", "ms_ssim", "motion_gradient",
    "weighted_charbonnier", "weighted_ms_ssim", "weighted_motion_gradient",
)


@dataclass
class Config:
    train_manifest: str
    val_manifest: str
    output_dir: str = "runs/cs3demu"
    root_override: Optional[str] = None
    image_size: int = 256
    clip_length: int = 10
    train_stride: int = 1
    val_stride: int = 1
    batch_size: int = 3
    num_workers: int = 4
    hflip_probability: float = 0.0
    allow_mixed_train: bool = False
    epochs: int = 100
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    min_lr: float = 1e-6
    warmup_epochs: int = 0
    scheduler_patience: int = 4
    scheduler_factor: float = 0.5
    early_stopping_patience: int = 15
    early_stopping_min_delta: float = 1e-4
    grad_clip_norm: float = 1.0
    grad_accum_steps: int = 1
    amp: bool = True
    device: str = "auto"
    seed: int = 42
    deterministic: bool = False
    spatial_stride: int = 16
    encoder_channels: str = "32,64,128,192"
    decoder_channels: str = "128,64,32,32"
    encoder_deformable: bool = True
    decoder_deformable: bool = True
    memory_dim: int = 64
    memory_capacity: int = 16
    top_k: int = 4
    temporal_kernel: int = 3
    spatial_kernel: int = 3
    temperature: float = 0.1
    lambda_char: float = 0.60
    lambda_ms_ssim: float = 0.25
    lambda_motion_grad: float = 0.15
    motion_beta: float = 1.0
    charbonnier_eps: float = 1e-3
    resume: Optional[str] = None
    max_train_batches: Optional[int] = None  # smoke-test only
    max_val_batches: Optional[int] = None    # smoke-test only
    log_every: int = 25


def parse_csv_ints(spec: str, name: str) -> Tuple[int, ...]:
    try:
        values = tuple(int(part.strip()) for part in spec.split(","))
    except ValueError as e:
        raise ValueError(f"{name} must contain comma-separated integers") from e
    if len(values) != 4 or any(x < 1 for x in values):
        raise ValueError(f"{name} must contain four positive integers")
    return values


def validate_config(cfg: Config) -> None:
    if cfg.clip_length < 1 or cfg.batch_size < 1 or cfg.epochs < 1:
        raise ValueError("clip_length, batch_size, epochs must be positive")
    if cfg.image_size < 16 or cfg.image_size % 16:
        raise ValueError("image_size must be >=16 and divisible by 16")
    if cfg.train_stride < 1 or cfg.val_stride < 1 or cfg.num_workers < 0:
        raise ValueError("strides must be positive; num_workers must be >=0")
    if cfg.learning_rate <= 0 or cfg.min_lr < 0 or cfg.min_lr >= cfg.learning_rate:
        raise ValueError("require 0 <= min_lr < learning_rate")
    if cfg.warmup_epochs < 0 or cfg.warmup_epochs >= cfg.epochs:
        raise ValueError("warmup_epochs must be in [0, epochs)")
    if cfg.scheduler not in {"cosine", "plateau", "none"}:
        raise ValueError("scheduler must be cosine/plateau/none")
    if cfg.scheduler == "plateau" and cfg.warmup_epochs:
        raise ValueError("warmup_epochs currently supported only with cosine scheduling")
    if cfg.scheduler == "none" and cfg.warmup_epochs:
        raise ValueError("warmup_epochs requires scheduler=cosine")
    if cfg.early_stopping_patience < 1 or cfg.grad_accum_steps < 1:
        raise ValueError("patience and grad_accum_steps must be >=1")
    if not (0 <= cfg.hflip_probability <= 1):
        raise ValueError("hflip_probability must be between 0 and 1")
    if not (cfg.memory_dim > 0 and cfg.memory_capacity > 0 and 0 < cfg.top_k <= cfg.memory_capacity):
        raise ValueError("invalid memory_dim/memory_capacity/top_k")
    if cfg.lambda_char < 0 or cfg.lambda_ms_ssim < 0 or cfg.lambda_motion_grad < 0:
        raise ValueError("loss coefficients must be nonnegative")
    if cfg.lambda_char + cfg.lambda_ms_ssim + cfg.lambda_motion_grad <= 0:
        raise ValueError("at least one MRSP loss coefficient must be positive")
    parse_csv_ints(cfg.encoder_channels, "encoder_channels")
    parse_csv_ints(cfg.decoder_channels, "decoder_channels")
    if cfg.max_train_batches is not None and cfg.max_train_batches < 1:
        raise ValueError("max_train_batches must be >=1")
    if cfg.max_val_batches is not None and cfg.max_val_batches < 1:
        raise ValueError("max_val_batches must be >=1")


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    return device


def seed_all(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        # Deformable convolution may not implement deterministic CUDA backward
        # on every hardware/build. Let PyTorch warn rather than silently fail.
        torch.use_deterministic_algorithms(True, warn_only=True)


def logger_for(directory: Path) -> logging.Logger:
    log = logging.getLogger("vad_train")
    log.setLevel(logging.INFO)
    log.propagate = False
    for handler in list(log.handlers):
        log.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for h in (logging.StreamHandler(), logging.FileHandler(directory / "train.log", encoding="utf-8")):
        h.setFormatter(formatter)
        log.addHandler(h)
    return log


def build_model(cfg: Config) -> UnifiedPredictiveVAD:
    enc = parse_csv_ints(cfg.encoder_channels, "encoder_channels")
    dec = parse_csv_ints(cfg.decoder_channels, "decoder_channels")
    return UnifiedPredictiveVAD.build_default(
        encoder_channels=enc, decoder_channels=dec, spatial_stride=cfg.spatial_stride,
        encoder_deformable_stages=(cfg.encoder_deformable,) * 4,
        decoder_deformable_stages=(cfg.decoder_deformable,) * 4,
        memory_dim=cfg.memory_dim, memory_capacity=cfg.memory_capacity,
        top_k=cfg.top_k, temporal_kernel=cfg.temporal_kernel,
        spatial_kernel=cfg.spatial_kernel, temperature=cfg.temperature,
        output_activation="sigmoid", strict_temporal_order=True, verify_shapes=True,
    )


def build_dataloaders(cfg: Config) -> Tuple[DataLoader, DataLoader, Dict[str, int]]:
    kwargs = {"clip_length":cfg.clip_length, "image_size":cfg.image_size,
              "root_override":cfg.root_override}
    train_set = VADNextFrameDataset(
        cfg.train_manifest, split="train", stride=cfg.train_stride,
        hflip_probability=cfg.hflip_probability,
        allow_mixed_train=cfg.allow_mixed_train, **kwargs,
    )
    val_set = VADNextFrameDataset(
        cfg.val_manifest, split="val", stride=cfg.val_stride, **kwargs,
    )
    guard_video_split_leakage(train_set.videos, val_set.videos, [])
    train_loader = make_window_loader(
        train_set, batch_size=cfg.batch_size,
        num_workers=cfg.num_workers, seed=cfg.seed,
    )
    val_loader = make_window_loader(
        val_set, batch_size=cfg.batch_size,
        num_workers=cfg.num_workers, seed=cfg.seed + 10_000,
    )
    return train_loader, val_loader, {
        "train_videos":len(train_set.videos), "val_videos":len(val_set.videos),
        "train_windows":len(train_set), "val_windows":len(val_set),
    }


def build_scheduler(cfg: Config, optimizer: torch.optim.Optimizer):
    if cfg.scheduler == "none":
        return None
    if cfg.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=cfg.scheduler_factor,
            patience=cfg.scheduler_patience, min_lr=cfg.min_lr,
        )
    cosine_epochs = cfg.epochs - cfg.warmup_epochs
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cosine_epochs, eta_min=cfg.min_lr,
    )
    if cfg.warmup_epochs == 0:
        return cosine
    warm = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0,
        total_iters=cfg.warmup_epochs,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warm, cosine], milestones=[cfg.warmup_epochs],
    )


def rng_snapshot() -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(payload: Dict[str, Any], destination: Path) -> None:
    staging = destination.with_suffix(destination.suffix + ".tmp")
    try:
        torch.save(payload, staging)
        os.replace(staging, destination)
    finally:
        if staging.exists():
            staging.unlink()


def atomic_json(obj: Any, path: Path) -> None:
    staging = path.with_suffix(path.suffix + ".tmp")
    staging.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(staging, path)


def checkpoint_payload(
    *, epoch: int, cfg: Config, model: nn.Module, optimizer,
    scheduler, scaler, best_loss: float, best_epoch: int,
    epochs_without_improvement: int,
) -> Dict[str, Any]:
    return {
        "format_version":1,
        "epoch":epoch,
        "config":asdict(cfg),
        "model_state_dict":model.state_dict(),
        "optimizer_state_dict":optimizer.state_dict(),
        "scheduler_state_dict":scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict":scaler.state_dict(),
        "best_val_loss":best_loss,
        "best_epoch":best_epoch,
        "epochs_without_improvement":epochs_without_improvement,
        "rng_state":rng_snapshot(),
    }


RESUME_LOCKED = (
    "train_manifest", "val_manifest", "root_override", "clip_length", "image_size",
    "spatial_stride", "encoder_channels", "decoder_channels", "encoder_deformable", "decoder_deformable",
    "memory_dim", "memory_capacity", "top_k", "temporal_kernel", "spatial_kernel",
    "temperature", "lambda_char", "lambda_ms_ssim", "lambda_motion_grad",
    "motion_beta", "charbonnier_eps", "learning_rate", "weight_decay",
    "optimizer", "scheduler", "min_lr", "warmup_epochs", "scheduler_patience",
    "scheduler_factor", "batch_size", "grad_accum_steps", "train_stride",
    "val_stride", "allow_mixed_train", "hflip_probability", "seed",
    "max_train_batches", "max_val_batches", "deterministic", "num_workers", "amp",
)


def resume_checkpoint(
    path: str, *, cfg: Config, model: nn.Module, optimizer,
    scheduler, scaler, device: torch.device,
) -> Tuple[int, float, int, int]:
    # This file stores Python RNG tuples and NumPy state; only load checkpoints
    # generated by this script and from a trusted source.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format_version") != 1:
        raise RuntimeError("Unrecognized checkpoint format_version")
    previous = payload["config"]
    changed = [key for key in RESUME_LOCKED if previous.get(key) != getattr(cfg, key)]
    if changed:
        raise ValueError(f"Cannot resume with changed settings: {changed}. "
                         "Start a new experiment instead.")
    if previous.get("epochs") != cfg.epochs and cfg.scheduler == "cosine":
        raise ValueError("Cosine scheduler resume requires the original --epochs value")
    if (payload.get("scheduler_state_dict") is None) != (scheduler is None):
        raise ValueError("Scheduler mode differs from checkpoint")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    # Move optimizer states to model's device (avoid CPU optimizer tensors).
    for group in optimizer.state.values():
        for k, val in group.items():
            if isinstance(val, torch.Tensor):
                group[k] = val.to(device)
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    scaler.load_state_dict(payload["scaler_state_dict"])
    restore_rng(payload["rng_state"])
    return (int(payload["epoch"]) + 1, float(payload["best_val_loss"]),
            int(payload["best_epoch"]), int(payload["epochs_without_improvement"]))


class MetricAccumulator:
    def __init__(self) -> None:
        self.sums = {key:0.0 for key in (*TRACKED,"psnr","mse","mae")}
        self.n = 0
        self.batches = 0

    def add(self, terms: Dict[str, torch.Tensor], predicted: torch.Tensor,
            target: torch.Tensor) -> None:
        b = int(predicted.shape[0])
        with torch.no_grad():
            err = predicted.float() - target.float()
            mse_per_image = err.square().mean(dim=(1,2,3)).clamp_min(1e-12)
            psnr = (-10.0 * torch.log10(mse_per_image)).mean().item()
            mse = mse_per_image.mean().item()
            mae = err.abs().mean().item()
            for key in TRACKED:
                self.sums[key] += float(terms[key].detach().item()) * b
            self.sums["psnr"] += float(psnr) * b
            self.sums["mse"] += float(mse) * b
            self.sums["mae"] += float(mae) * b
        self.n += b
        self.batches += 1

    def averaged(self) -> Dict[str,float]:
        if self.n == 0:
            raise RuntimeError("Metric accumulator received no samples")
        return {key: total / self.n for key,total in self.sums.items()}


def transfer_batch(batch: Dict[str,Any], device: torch.device):
    kwargs = {"non_blocking":device.type == "cuda"}
    inputs = batch["input_frames"].to(device, **kwargs)
    targets = batch["target_frame"].to(device, **kwargs)
    previous = batch["previous_frame"].to(device, **kwargs)
    indices = batch["input_indices"].to(device, **kwargs)
    if inputs.ndim != 5 or targets.ndim != 4 or inputs.shape[0] != targets.shape[0]:
        raise RuntimeError("Invalid batched dataset tensor shapes")
    if inputs.shape[2:] != targets.shape[1:] or previous.shape != targets.shape:
        raise RuntimeError("Input/target/previous channel or spatial mismatch")
    if not torch.equal(previous, inputs[:, -1]):
        raise RuntimeError("previous_frame must be the last observed input")
    if not torch.all(indices[:, 1:] == indices[:, :-1] + 1):
        raise RuntimeError("Non-contiguous input frame indices")
    if not torch.all(batch["target_index"].to(device) == indices[:, -1] + 1):
        raise RuntimeError("Next-frame target misaligned with input")
    return inputs, targets, previous, indices


def run_epoch(
    *, model: nn.Module, criterion: MRSPLoss, loader: DataLoader,
    device: torch.device, epoch: int, training: bool,
    optimizer, scaler, cfg: Config, log: logging.Logger,
) -> Dict[str,float]:
    model.train(training)
    criterion.train(training)
    if training:
        optimizer.zero_grad(set_to_none=True)
        # Reproducible order and worker seeds for EACH epoch, including resume.
        if getattr(loader, "generator", None) is not None:
            loader.generator.manual_seed(cfg.seed + epoch)
    else:
        if getattr(loader, "generator", None) is not None:
            loader.generator.manual_seed(cfg.seed + 100_000 + epoch)
    metrics = MetricAccumulator()
    max_batches = cfg.max_train_batches if training else cfg.max_val_batches
    actual_batches = min(len(loader), max_batches) if max_batches else len(loader)
    num_steps = 0
    gradnorm_total = 0.0
    start = time.perf_counter()
    amp_cuda = bool(cfg.amp and device.type == "cuda")
    grad_enabled = torch.enable_grad() if training else torch.inference_mode()
    with grad_enabled:
        for i, batch in enumerate(loader):
            if i >= actual_batches:
                break
            inputs, targets, previous, indices = transfer_batch(batch, device)
            # Do not carry state across shuffled or overlapping independent windows.
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_cuda):
                prediction, _ = model(
                    inputs, state=None, frame_indices=indices,
                    video_ids=batch["video_id"], write_policy="all",
                )
                total, terms = criterion(
                    prediction, targets, previous, return_components=True,
                )
            if not torch.isfinite(total):
                raise FloatingPointError(f"Nonfinite MRSP-Loss at epoch={epoch}, batch={i}")
            metrics.add(terms, prediction.detach(), targets)
            if training:
                # Weight each microbatch by its position in its accumulation group;
                # groups are length grad_accum_steps, except the final group.
                group_start = (i // cfg.grad_accum_steps) * cfg.grad_accum_steps
                group_end = min(group_start + cfg.grad_accum_steps, actual_batches)
                # Weight by the actual number of EXAMPLES in this optimizer
                # update, not just the number of (potentially partial) batches.
                # make_window_loader uses drop_last=False by default.
                group_examples = min(
                    (group_end - group_start) * cfg.batch_size,
                    len(loader.dataset) - group_start * cfg.batch_size,
                )
                if group_examples <= 0:
                    raise RuntimeError("Empty gradient accumulation group")
                scaler.scale(total * inputs.shape[0] / group_examples).backward()
                should_step = (i + 1) == group_end
                if should_step:
                    scaler.unscale_(optimizer)
                    gradnorm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), cfg.grad_clip_norm,
                    ) if cfg.grad_clip_norm > 0 else torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float("inf"),
                    )
                    if not torch.isfinite(gradnorm):
                        if not amp_cuda:
                            raise FloatingPointError("Nonfinite gradient norm")
                        # When using AMP, let GradScaler detect the overflow,
                        # skip the update and lower its scale automatically.
                        log.warning("AMP overflow at epoch=%d batch=%d; "
                                    "optimizer step skipped", epoch, i)
                    else:
                        gradnorm_total += float(gradnorm.item())
                    # scaler.step skips an update on inf/NaN gradients in AMP.
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if torch.isfinite(gradnorm):
                        num_steps += 1
            if cfg.log_every > 0 and ((i + 1) % cfg.log_every == 0):
                log.info("%s epoch=%d batch=%d/%d loss=%.5f",
                         "train" if training else "val", epoch,
                         i + 1, actual_batches, metrics.averaged()["total"])
    summary = metrics.averaged()
    summary["time_sec"] = time.perf_counter() - start
    summary["batches"] = float(metrics.batches)
    summary["examples"] = float(metrics.n)
    if training:
        summary["optimizer_steps"] = float(num_steps)
        summary["mean_grad_norm_preclip"] = gradnorm_total / max(num_steps, 1)
    return summary


def write_epoch_metrics(output: Path, row: Dict[str,Any]) -> None:
    csv_path = output / "metrics.csv"
    header = list(row.keys())
    create = not csv_path.exists() or csv_path.stat().st_size == 0
    if not create:
        with csv_path.open("r", encoding="utf-8") as reader:
            existing = next(csv.reader(reader))
        if existing != header:
            raise RuntimeError("metrics.csv header does not match current config")
    with csv_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=header)
        if create:
            writer.writeheader()
        writer.writerow(row)
    with (output / "metrics.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(row) + "\n")


def train(cfg: Config) -> Dict[str,Any]:
    validate_config(cfg)
    out = Path(cfg.output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    log = logger_for(out)
    device = resolve_device(cfg.device)
    seed_all(cfg.seed, cfg.deterministic)
    log.info("Device: %s, PyTorch: %s, AMP: %s", device, torch.__version__, cfg.amp)
    if cfg.max_train_batches or cfg.max_val_batches:
        log.warning("DEVELOPMENT MODE: max_*_batches limits the data. Not scientific results.")
    if cfg.allow_mixed_train:
        log.warning("Mixed labeled training windows are filtered with anomaly labels: this "
                    "is NOT strictly unsupervised training; disclose the supervision level.")
    if cfg.resume and Path(cfg.resume).expanduser().resolve().parent != out:
        raise ValueError("Resume checkpoint must be located in --output-dir "
                         "so metric history and best_model.pth remain consistent.")
    if cfg.resume is None and any((out / name).exists() for name in
                                  ("last_model.pth","best_model.pth","metrics.csv")):
        raise FileExistsError("Output directory has old training artifacts. "
                              "Use --resume or choose a new --output-dir.")

    train_loader, val_loader, data_info = build_dataloaders(cfg)
    log.info("Dataset: %s", data_info)
    model = build_model(cfg).to(device)
    criterion = MRSPLoss(
        lambda_char=cfg.lambda_char,
        lambda_ms_ssim=cfg.lambda_ms_ssim,
        lambda_motion_grad=cfg.lambda_motion_grad,
        motion_beta=cfg.motion_beta,
        charbonnier_eps=cfg.charbonnier_eps,
        data_range=1.0,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
    )
    scheduler = build_scheduler(cfg, optimizer)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg.amp and device.type == "cuda"))
    except TypeError:  # compatibility with older torch 2.x
        scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg.amp and device.type == "cuda"))
    start_epoch, best_loss, best_epoch, no_improve = 1, math.inf, 0, 0
    if cfg.resume:
        start_epoch, best_loss, best_epoch, no_improve = resume_checkpoint(
            cfg.resume, cfg=cfg, model=model, optimizer=optimizer,
            scheduler=scheduler, scaler=scaler, device=device,
        )
        log.info("Resumed from %s at epoch %d; best val loss=%.6f at epoch %d",
                 cfg.resume, start_epoch, best_loss, best_epoch)
        if not (out / "metrics.csv").exists() and start_epoch > 1:
            log.warning("metrics.csv missing; creating continuation-only log")
        elif (out / "metrics.csv").exists():
            with (out / "metrics.csv").open("r", encoding="utf-8") as f:
                existing_epochs = [int(r["epoch"]) for r in csv.DictReader(f)]
            if existing_epochs and existing_epochs[-1] != start_epoch - 1:
                raise RuntimeError("metrics.csv does not end at saved checkpoint epoch; "
                                   "use a matching run directory or reconcile metrics.")
    atomic_json({"config":asdict(cfg), "dataset":data_info,
                 "torch_version":str(torch.__version__), "device":str(device),
                 "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad)},
                out / "run_config.json")
    log.info("Total trainable params: %s", f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    if start_epoch > cfg.epochs:
        log.warning("Resume checkpoint already reached epochs=%d", cfg.epochs)
    start_time = time.perf_counter()
    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, cfg.epochs + 1):
        last_epoch = epoch
        lr_used = float(optimizer.param_groups[0]["lr"])
        train_m = run_epoch(model=model, criterion=criterion, loader=train_loader,
                            device=device, epoch=epoch, training=True,
                            optimizer=optimizer, scaler=scaler, cfg=cfg, log=log)
        val_m = run_epoch(model=model, criterion=criterion, loader=val_loader,
                          device=device, epoch=epoch, training=False,
                          optimizer=optimizer, scaler=scaler, cfg=cfg, log=log)
        val_loss = val_m["total"]
        if scheduler is not None:
            if cfg.scheduler == "plateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()
        improved = (best_epoch == 0) or (val_loss < best_loss - cfg.early_stopping_min_delta)
        if improved:
            best_loss, best_epoch, no_improve = val_loss, epoch, 0
        else:
            no_improve += 1
        row: Dict[str,Any] = {"epoch":epoch, "lr_used":lr_used,
                               "lr_next":float(optimizer.param_groups[0]["lr"]),
                               "improved":int(improved), "patience_used":no_improve}
        for split, values in (("train",train_m),("val",val_m)):
            for key in TRACKED + ("psnr", "mse", "mae", "time_sec", "batches", "examples"):
                row[f"{split}_{key}"] = values[key]
        row["train_optimizer_steps"] = train_m["optimizer_steps"]
        row["train_mean_grad_norm_preclip"] = train_m["mean_grad_norm_preclip"]
        write_epoch_metrics(out, row)
        checkpoint = checkpoint_payload(
            epoch=epoch, cfg=cfg, model=model, optimizer=optimizer, scheduler=scheduler,
            scaler=scaler, best_loss=best_loss, best_epoch=best_epoch,
            epochs_without_improvement=no_improve,
        )
        atomic_save(checkpoint, out / "last_model.pth")
        if improved:
            atomic_save(checkpoint, out / "best_model.pth")
        log.info("Epoch %d/%d | train=%.6f | val=%.6f | "
                 "train PSNR=%.3f | val PSNR=%.3f | lr=%.3g | best=%d | no_improve=%d",
                 epoch, cfg.epochs, train_m["total"], val_m["total"],
                 train_m["psnr"], val_m["psnr"], lr_used, best_epoch, no_improve)
        if no_improve >= cfg.early_stopping_patience:
            log.info("Early stopping at epoch %d; best validation epoch %d", epoch, best_epoch)
            break
    summary = {
        "last_epoch":last_epoch, "best_epoch":best_epoch,
        "best_val_mrsp":best_loss, "epochs_without_improvement":no_improve,
        "stopped_early":bool(no_improve >= cfg.early_stopping_patience),
        "elapsed_sec":time.perf_counter() - start_time,
        "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
        "checkpoint_best":str(out / "best_model.pth"),
        "checkpoint_last":str(out / "last_model.pth"),
        "dataset":data_info,
        "warning":"Development-only result (limited batches)" if
            (cfg.max_train_batches or cfg.max_val_batches) else None,
    }
    atomic_json(summary, out / "summary.json")
    log.info("Finished: %s", summary)
    return summary


def parse_args(argv: Optional[List[str]] = None) -> Config:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--train-manifest", required=True)
    p.add_argument("--val-manifest", required=True)
    p.add_argument("--output-dir", default="runs/cs3demu")
    p.add_argument("--root-override")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--clip-length", type=int, default=10)
    p.add_argument("--train-stride", type=int, default=1)
    p.add_argument("--val-stride", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=3)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--hflip-probability", type=float, default=0.0)
    p.add_argument("--allow-mixed-train", action="store_true")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--scheduler", choices=("cosine","plateau","none"), default="cosine")
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--warmup-epochs", type=int, default=0)
    p.add_argument("--scheduler-patience", type=int, default=4)
    p.add_argument("--scheduler-factor", type=float, default=0.5)
    p.add_argument("--early-stopping-patience", type=int, default=15)
    p.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--device", choices=("auto","cpu","cuda","mps"), default="auto")
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--spatial-stride", type=int, choices=(8,16), default=16)
    p.add_argument("--encoder-channels", default="32,64,128,192")
    p.add_argument("--decoder-channels", default="128,64,32,32")
    p.add_argument("--no-encoder-deformable", dest="encoder_deformable", action="store_false")
    p.add_argument("--no-decoder-deformable", dest="decoder_deformable", action="store_false")
    p.add_argument("--memory-dim", type=int, default=64)
    p.add_argument("--memory-capacity", type=int, default=16)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--temporal-kernel", type=int, default=3)
    p.add_argument("--spatial-kernel", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--lambda-char", type=float, default=0.60)
    p.add_argument("--lambda-ms-ssim", type=float, default=0.25)
    p.add_argument("--lambda-motion-grad", type=float, default=0.15)
    p.add_argument("--motion-beta", type=float, default=1.0)
    p.add_argument("--charbonnier-eps", type=float, default=1e-3)
    p.add_argument("--resume")
    p.add_argument("--max-train-batches", type=int)
    p.add_argument("--max-val-batches", type=int)
    p.add_argument("--log-every", type=int, default=25)
    args = vars(p.parse_args(argv))
    return Config(**args)


if __name__ == "__main__":
    train(parse_args())
