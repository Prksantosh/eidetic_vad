"""Test a trained RHCNet-SE -> CS-3D-EMU -> RHCNet next-frame VAD model.

Outputs: frame_scores.csv, summary_metrics.json, per_video_metrics.csv,
per_scene_metrics.csv, evaluation_protocol.json, pooled_roc.png,
video timelines, prediction/error-map figures, and optional per-frame PNGs.

Protocol:
- Load the original training model config and weights from a trusted checkpoint.
- Fixed peak intensity MAX_I=1.0 on RGB images in [0,1].
- Frame anomaly score = -PSNR, PSNR=10*log10(1/max(MSE,1e-12)).
- The target at zero-based frame index j uses ONLY observations <=j-1.
- Scores for indices < clip_length are marked ineligible and excluded.
- One target frame = one score (no duplicate overlapping-window scores).
- Reset all temporal state for each video; never use test labels for inference.
- Report micro frame ROC-AUC, interpolated EER, empirical TPR at FPR <= targets,
  and whole-video cluster bootstrap CI. Undefined AUC is reported as null.
- Pixelwise prediction-error maps are visualizations, NOT segmentation claims.

Examples:
 python evaluate_cs3demu_vad.py --checkpoint runs/Avenue/best_model.pth \\
   --test-manifest data/Avenue/test_labeled.jsonl --output-dir results/Avenue \\
   --mode independent --device cuda

 python evaluate_cs3demu_vad.py --checkpoint runs/Avenue/best_model.pth \\
   --test-manifest data/Avenue/test_labeled.jsonl --output-dir results/Avenue_stream \\
   --mode continuous --device cuda

Use the companion 03_test_model_in_spyder.py for Spyder F5 execution.
"""
from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from train_unified_vad import Config as TrainConfig, build_model
from vad_dataset import VADFrameStream, load_rgb_frame


@dataclass
class EvaluationConfig:
    checkpoint: str
    test_manifest: str
    output_dir: str
    dataset: str = ""           # descriptive only; can infer from manifest metadata
    mode: str = "independent"    # independent (training-aligned) or continuous
    device: str = "auto"
    image_size: Optional[int] = None
    clip_length: Optional[int] = None
    fpr_targets: str = "0.01,0.05,0.10"
    bootstrap: int = 1000
    seed: int = 2026
    visualize_per_video: int = 6
    save_all_prediction_images: bool = False
    allow_unlabeled: bool = False
    check_files: bool = True
    max_videos: Optional[int] = None  # debugging only; excluded from publishable scores
    error_map_max: float = 0.30       # fixed display range for sqrt(pixelwise MSE)
    output_roc: bool = True
    output_timelines: bool = True


def resolve_device(s: str) -> torch.device:
    if s == 'auto':
        s = 'cuda' if torch.cuda.is_available() else 'cpu'
    d = torch.device(s)
    if d.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but is unavailable in this Python environment')
    return d


def validate_config(cfg: EvaluationConfig) -> None:
    if cfg.mode not in {'independent', 'continuous'}:
        raise ValueError('mode must be independent or continuous')
    if cfg.bootstrap < 0:
        raise ValueError('bootstrap must be >=0')
    if cfg.visualize_per_video < 0:
        raise ValueError('visualize_per_video must be >=0')
    if cfg.error_map_max <= 0:
        raise ValueError('error_map_max must be >0')
    if cfg.max_videos is not None and cfg.max_videos < 1:
        raise ValueError('max_videos must be >=1')
    parse_fpr_targets(cfg.fpr_targets)


def parse_fpr_targets(value: str) -> Tuple[float, ...]:
    nums = tuple(float(v.strip()) for v in value.split(',') if v.strip())
    if not nums or any(not 0 < v < 1 for v in nums) or len(set(nums)) != len(nums):
        raise ValueError('fpr_targets must contain distinct rates in (0,1)')
    return nums


def load_trained_model(checkpoint_path: str, device: torch.device):
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Trained checkpoint not found: {path}')
    # The training checkpoint embeds RNG and NumPy state, so weights_only=False
    # is necessary. ONLY open trusted checkpoints made by your own training run.
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(payload, dict) or payload.get('format_version') != 1:
        raise ValueError('Not a compatible train_unified_vad.py checkpoint (format_version=1)')
    if 'config' not in payload or 'model_state_dict' not in payload:
        raise ValueError('Checkpoint missing training config or model_state_dict')
    saved_config = payload['config']
    names = {f.name for f in fields(TrainConfig)}
    cfg = TrainConfig(**{k: v for k, v in saved_config.items() if k in names})
    model = build_model(cfg)
    model.load_state_dict(payload['model_state_dict'], strict=True)
    model.to(device).eval()
    return model, cfg, {
        'path': str(path),
        'sha256': file_sha256(path),
        'epoch_0_based': int(payload['epoch']),
        'best_epoch_0_based': int(payload.get('best_epoch', payload['epoch'])),
        'best_normal_validation_loss': float(payload.get('best_val_loss', float('nan'))),
    }


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open('rb') as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def calculate_psnr(predicted: torch.Tensor, target: torch.Tensor, mse_floor: float = 1e-12):
    """Batch PSNR, normalized to MAX_I=1, finite for identical images.

    Inputs [B,3,H,W] float in [0,1]. Returns (psnr[B],mse[B]).
    No min-max rescaling across videos or test frames.
    """
    if predicted.shape != target.shape or predicted.ndim != 4 or predicted.shape[1] != 3:
        raise ValueError(f'Expected matching [B,3,H,W], got {predicted.shape}, {target.shape}')
    if not torch.isfinite(predicted).all() or not torch.isfinite(target).all():
        raise ValueError('Prediction or target includes NaN/inf')
    if not (bool((predicted >= -1e-5).all()) and bool((predicted <= 1+1e-5).all())
            and bool((target >= -1e-5).all()) and bool((target <= 1+1e-5).all())):
        raise ValueError('PSNR requires images normalized to [0,1]. Check decoder activation.')
    mse = (predicted.float() - target.float()).square().flatten(1).mean(1)
    psnr = -10.0 * torch.log10(mse.clamp_min(mse_floor))
    return psnr, mse


def select_visualization_indices(labels: Optional[Tuple[int, ...]], start: int, stop: int,
                                 count: int) -> set[int]:
    """Pick normal and abnormal examples for plots; labels are NOT used in scoring."""
    if count <= 0 or start >= stop:
        return set()
    candidates = list(range(start, stop))
    if labels is None:
        return set(_evenly_spaced(candidates, count))
    anomaly = [i for i in candidates if labels[i] == 1]
    normal = [i for i in candidates if labels[i] == 0]
    if anomaly and normal:
        n_anomaly = min(len(anomaly), max(1, count // 2))
        n_normal = min(len(normal), count - n_anomaly)
        selected = _evenly_spaced(anomaly, n_anomaly) + _evenly_spaced(normal, n_normal)
        if len(selected) < count:
            remaining = [i for i in candidates if i not in selected]
            selected.extend(_evenly_spaced(remaining, count-len(selected)))
        return set(selected)
    return set(_evenly_spaced(candidates, count))


def _evenly_spaced(values: Sequence[int], count: int) -> List[int]:
    if not values or count <= 0:
        return []
    count = min(count, len(values))
    return [values[i] for i in np.linspace(0, len(values)-1, count).round().astype(int)]


def clean_filename(s: str) -> str:
    result = re.sub(r'[^A-Za-z0-9_.-]+', '_', s)
    return result.strip('._')[:120] or 'video'


def save_visualization(previous: torch.Tensor, target: torch.Tensor, predicted: torch.Tensor,
                       *, video_id: str, frame_index: int, label: int, psnr: float,
                       out_dir: Path, error_max: float) -> None:
    """Save an interpretable 5-panel image with fixed error-map display scale."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prev = previous.detach().float().cpu().clamp(0, 1).numpy().transpose(1,2,0)
    gt = target.detach().float().cpu().clamp(0, 1).numpy().transpose(1,2,0)
    pred = predicted.detach().float().cpu().clamp(0, 1).numpy().transpose(1,2,0)
    rmse_map = np.sqrt(((pred-gt) ** 2).mean(axis=-1))
    im = plt.get_cmap('inferno')(np.clip(rmse_map / error_max, 0, 1))[..., :3]
    overlay = np.clip(0.65 * gt + 0.35 * im, 0, 1)
    fig, axs = plt.subplots(1, 5, figsize=(15, 3.8), layout='constrained')
    for ax, img, ttl in zip(axs[:3], (prev, gt, pred),
                             ('Last observed', 'Ground truth (target)', 'Predicted next frame')):
        ax.imshow(img); ax.set_title(ttl, fontsize=9); ax.axis('off')
    axs[3].imshow(rmse_map, cmap='inferno', vmin=0, vmax=error_max)
    axs[3].set_title(f'Error map (RMSE; max={error_max:g})', fontsize=9); axs[3].axis('off')
    axs[4].imshow(overlay); axs[4].set_title('Error overlay (illustrative)', fontsize=9); axs[4].axis('off')
    suffix = f'label={label}' if label >= 0 else 'unlabeled'
    fig.suptitle(f'{video_id} | target frame {frame_index} | {suffix} | PSNR {psnr:.2f} dB', fontsize=10)
    fig.savefig(out_dir / f'frame_{frame_index:06d}.png', dpi=120)
    plt.close(fig)


def save_prediction_pngs(predicted: torch.Tensor, target: torch.Tensor, *, frame_index: int,
                         directory: Path, error_max: float) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    pred = predicted.detach().float().cpu().clamp(0,1).numpy().transpose(1,2,0)
    gt = target.detach().float().cpu().clamp(0,1).numpy().transpose(1,2,0)
    arr = (pred * 255).round().astype(np.uint8)
    Image.fromarray(arr, 'RGB').save(directory / f'pred_{frame_index:06d}.png')
    # Display-scaled heat map; use the raw scores CSV for quantitative metrics.
    err = np.sqrt(((pred - gt)**2).mean(axis=-1))
    rgb = (plt.get_cmap('inferno')(np.clip(err/error_max,0,1))[..., :3] * 255).round().astype(np.uint8)
    Image.fromarray(rgb, 'RGB').save(directory / f'error_{frame_index:06d}.png')


def _sync(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def evaluate_predictions(cfg: EvaluationConfig, model: torch.nn.Module, *, device: torch.device,
                         image_size: int, clip_length: int, out: Path):
    stream = VADFrameStream(
        cfg.test_manifest, split='inference' if cfg.allow_unlabeled else 'test',
        image_size=image_size, require_test_labels=not cfg.allow_unlabeled,
        check_files=cfg.check_files,
    )
    videos = stream.videos
    if cfg.max_videos is not None:
        videos = videos[:cfg.max_videos]
        warnings.warn('max_videos limits evaluation; results cannot be published as benchmark AUC.', stacklevel=2)
    if not videos:
        raise ValueError('No videos available for evaluation')
    ids = [v.video_id for v in videos]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate video_id in test manifest')
    rows: List[Dict[str, Any]] = []
    total_forward_time = 0.0
    n_forward = 0
    for v_num, video in enumerate(videos, start=1):
        vid = video.video_id
        n = len(video.frames)
        if n <= clip_length:
            warnings.warn(f'{vid}: only {n} frames <= clip_length={clip_length}; no scored targets', stacklevel=2)
        selected = select_visualization_indices(video.labels, clip_length, n, cfg.visualize_per_video)
        name = clean_filename(vid) + '_' + sha256(vid.encode('utf-8')).hexdigest()[:8]
        viz_dir = out / 'visualizations' / name
        all_png_dir = out / 'predictions_all' / name
        state = None
        pending_prediction = None
        prev_observed = None
        recent_observations = deque(maxlen=clip_length)
        # For independent windows, frame loading repeats by design. Continuous
        # mode retains recurrent state while processing each observed frame once.
        for i in range(n):
            target = load_rgb_frame(video.frames[i], (image_size, image_size))
            label = video.labels[i] if video.labels is not None else -1
            record: Dict[str, Any] = {
                'dataset': video.dataset or cfg.dataset,
                'scene_id': video.scene_id,
                'video_id': vid,
                'frame_index': i,
                'label': label,
                'eligible': i >= clip_length,
                'psnr': None,
                'mse': None,
                'anomaly_score': None,
            }
            if i >= clip_length:
                if cfg.mode == 'independent':
                    # Cache the previous T frames: same independent-window
                    # predictions without rereading files T times per target.
                    if len(recent_observations) != clip_length:
                        raise RuntimeError("Insufficient independent-window history")
                    observed_cpu = torch.stack(list(recent_observations))
                    batch = observed_cpu.unsqueeze(0).to(device)
                    frame_indices = torch.arange(i-clip_length,i,device=device).view(1,-1)
                    _sync(device); start = time.perf_counter()
                    prediction, _ = model(batch, state=None, frame_indices=frame_indices,
                                          video_ids=(vid,), write_policy='all')
                    _sync(device); total_forward_time += time.perf_counter() - start
                    n_forward += 1
                    prediction = prediction[0]
                    prev_observed = observed_cpu[-1]
                else:
                    if pending_prediction is None:
                        raise RuntimeError('Streaming prediction missing for eligible frame')
                    prediction = pending_prediction[0]
                # Keep score computation in FP32, on the original [0,1] scale.
                psnr_tensor, mse_tensor = calculate_psnr(prediction.unsqueeze(0),
                                                         target.unsqueeze(0).to(device))
                psnr = float(psnr_tensor.item())
                mse = float(mse_tensor.item())
                record.update({'psnr': psnr, 'mse': mse, 'anomaly_score': -psnr})
                if i in selected:
                    save_visualization(prev_observed, target, prediction, video_id=vid,
                                       frame_index=i, label=label, psnr=psnr,
                                       out_dir=viz_dir, error_max=cfg.error_map_max)
                if cfg.save_all_prediction_images:
                    save_prediction_pngs(prediction, target, frame_index=i,
                                         directory=all_png_dir, error_max=cfg.error_map_max)
            rows.append(record)
            if cfg.mode == "independent":
                recent_observations.append(target)
            # Stream: observation x_i creates prediction for x_(i+1). Do not
            # evaluate with future frame x_(i+1) until it arrives at next loop.
            if cfg.mode == 'continuous' and i < n-1:
                input_frame = target.unsqueeze(0).to(device)
                idx = torch.tensor([i],dtype=torch.long,device=device)
                _sync(device); start = time.perf_counter()
                pending_prediction, state = model.forward_step(
                    input_frame, state=state, frame_index=idx,
                    video_ids=(vid,), write_policy='all', detach_state=True,
                )
                _sync(device); total_forward_time += time.perf_counter() - start
                n_forward += 1
                prev_observed = target
        print(f'[{v_num}/{len(videos)}] {vid} | targets {max(0,n-clip_length)} '
              f'| mode {cfg.mode} | anomaly GT {sum(video.labels) if video.labels else "unlabeled"}')
    return rows, {
        'model_forward_seconds': float(total_forward_time),
        'model_forward_calls': int(n_forward),
        'forward_calls_per_second': float(n_forward / total_forward_time) if total_forward_time > 0 else None,
        'model_forward_time_excludes': 'image loading, plotting, PSNR scoring, CSV IO',
    }


def _valid_labeled_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = [r for r in rows if r['eligible'] and r['label'] in (0,1)]
    for r in out:
        if r['psnr'] is None or not math.isfinite(float(r['anomaly_score'])):
            raise ValueError('Missing or non-finite PSNR for an eligible target frame')
    return out


def calculate_detection_metrics(rows: Sequence[Dict[str, Any]],
                                fpr_targets: Sequence[float]) -> Dict[str, Any]:
    use = _valid_labeled_rows(rows)
    y = np.asarray([r['label'] for r in use],dtype=int)
    s = np.asarray([r['anomaly_score'] for r in use],dtype=float)
    result: Dict[str, Any] = {
        'n_labeled_scored_frames': len(use),
        'n_anomaly_frames': int(y.sum()) if len(y) else 0,
        'n_normal_frames': int((y == 0).sum()) if len(y) else 0,
        'frame_auc': None, 'eer_interpolated': None,
        'undefined_reason': None,
    }
    for target in fpr_targets:
        result[f'tpr_at_fpr_le_{target:g}'] = None
    if len(y) == 0:
        result['undefined_reason'] = 'no eligible frames with 0/1 labels'
        return result
    if len(np.unique(y)) < 2:
        result['undefined_reason'] = 'frame-level ROC requires both normal and anomalous labels'
        return result
    fpr, tpr, _ = roc_curve(y,s,drop_intermediate=False)
    fnr = 1.0-tpr
    diff = fpr-fnr
    # Linear interpolation where FPR = FNR, rather than nearest-point approximation.
    eer = float(np.interp(0.0,diff,fpr))
    result.update({'frame_auc':float(roc_auc_score(y,s)), 'eer_interpolated':eer})
    for target in fpr_targets:
        mask = fpr <= target + 1e-12
        result[f'tpr_at_fpr_le_{target:g}'] = float(tpr[mask].max()) if mask.any() else 0.0
    return result


def cluster_bootstrap_auc(rows: Sequence[Dict[str, Any]], repetitions: int, seed: int):
    eligible = _valid_labeled_rows(rows)
    by_video: Dict[str, List[Dict[str, Any]]] = {}
    for r in eligible:
        by_video.setdefault(r['video_id'], []).append(r)
    arrays = [
        (np.asarray([r['label'] for r in group],dtype=int),
         np.asarray([r['anomaly_score'] for r in group],dtype=float))
        for group in by_video.values()
    ]
    if len(arrays) < 2 or repetitions <= 0:
        return {'auc_95pct_video_cluster_ci': None, 'bootstrap_valid':0,
                'bootstrap_requested':repetitions}
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(repetitions):
        ids = rng.integers(0,len(arrays),size=len(arrays))
        y = np.concatenate([arrays[i][0] for i in ids])
        s = np.concatenate([arrays[i][1] for i in ids])
        if len(np.unique(y)) < 2:
            continue
        aucs.append(float(roc_auc_score(y,s)))
    return {
        'auc_95pct_video_cluster_ci':
        [float(v) for v in np.quantile(aucs,[0.025,0.975])] if aucs else None,
        'bootstrap_valid':len(aucs),
        'bootstrap_requested':repetitions,
    }


def metrics_by_group(rows: Sequence[Dict[str, Any]], group_key: str,
                     fpr_targets: Sequence[float]) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(str(r[group_key]),[]).append(r)
    out: List[Dict[str, Any]] = []
    for group_id, subset in groups.items():
        m = calculate_detection_metrics(subset,fpr_targets)
        scored = [r for r in subset if r['eligible']]
        m.update({
            group_key:group_id,
            'n_total_frames':len(subset),
            'n_scored_frames':len(scored),
            'mean_psnr': float(np.mean([r['psnr'] for r in scored])) if scored else None,
            'mean_mse': float(np.mean([r['mse'] for r in scored])) if scored else None,
        })
        out.append(m)
    return out


def plot_pooled_roc(rows: Sequence[Dict[str, Any]], destination: Path, auc: Optional[float]):
    use = _valid_labeled_rows(rows)
    if auc is None:
        return
    y = np.asarray([r['label'] for r in use],dtype=int)
    s = np.asarray([r['anomaly_score'] for r in use],dtype=float)
    fpr,tpr,_ = roc_curve(y,s,drop_intermediate=False)
    fig,ax=plt.subplots(figsize=(5.5,5),layout='constrained')
    ax.plot(fpr,tpr,label=f'PSNR anomaly score; AUC {auc:.4f}',lw=1.7)
    ax.plot([0,1],[0,1],ls='--',lw=1,color='gray')
    ax.set(xlabel='False-positive rate',ylabel='True-positive rate',title='Pooled frame-level ROC',xlim=(0,1),ylim=(0,1))
    ax.legend(loc='lower right')
    fig.savefig(destination,dpi=150)
    plt.close(fig)


def plot_timelines(rows: Sequence[Dict[str, Any]], directory: Path):
    by_video: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_video.setdefault(r['video_id'],[]).append(r)
    directory.mkdir(parents=True,exist_ok=True)
    for vid,group in by_video.items():
        x = np.asarray([r['frame_index'] for r in group],dtype=int)
        psnr=np.asarray([np.nan if r['psnr'] is None else r['psnr'] for r in group],dtype=float)
        labels=np.asarray([r['label'] for r in group],dtype=int)
        fig,ax=plt.subplots(figsize=(11,3.2),layout='constrained')
        ax.plot(x,psnr,label='Frame prediction PSNR (dB)',lw=1.4)
        if np.any(labels==1):
            # Shade GT anomaly intervals in TESTING PLOTS ONLY, never for scoring.
            transitions = np.diff(np.r_[False,labels == 1,False].astype(int))
            starts=np.flatnonzero(transitions == 1)
            ends=np.flatnonzero(transitions == -1)
            for j,(s,e) in enumerate(zip(starts,ends)):
                ax.axvspan(s-0.5,e-0.5,color='tomato',alpha=0.15,
                           label='Ground-truth anomaly' if j==0 else None)
        ax.set(xlabel='Frame index (zero-based)',ylabel='PSNR (dB)',
               title=f'{vid}: prediction quality (first frames are unscored)')
        ax.legend(loc='best')
        fig.savefig(directory/(clean_filename(vid)+'_'+sha256(vid.encode()).hexdigest()[:8]+'.png'),dpi=135)
        plt.close(fig)


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], columns: Sequence[str]):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=columns,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def safe_json(obj: Any):
    if isinstance(obj,dict):
        return {str(k):safe_json(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):
        return [safe_json(v) for v in obj]
    if isinstance(obj,np.generic):
        return safe_json(obj.item())
    if isinstance(obj,float) and not math.isfinite(obj):
        return None
    return obj


def save_json(path: Path, data: Dict[str, Any]):
    path.write_text(json.dumps(safe_json(data),indent=2),encoding='utf-8')


def run_evaluation(cfg: EvaluationConfig) -> Dict[str, Any]:
    validate_config(cfg)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    device = resolve_device(cfg.device)
    output = Path(cfg.output_dir).expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    model, train_config, ckpt_info = load_trained_model(cfg.checkpoint,device)
    image_size = int(cfg.image_size or train_config.image_size)
    clip_length = int(cfg.clip_length or train_config.clip_length)
    if image_size % 16 or image_size < 16:
        raise ValueError('image_size must be >=16 and a multiple of 16')
    if clip_length < 1:
        raise ValueError('clip_length must be >=1')
    if cfg.clip_length is not None and cfg.clip_length != train_config.clip_length:
        warnings.warn('Testing clip length differs from training. Disclose this protocol change.',stacklevel=2)
    if cfg.image_size is not None and cfg.image_size != train_config.image_size:
        warnings.warn('Testing image size differs from training. Disclose this protocol change.',stacklevel=2)
    targets = parse_fpr_targets(cfg.fpr_targets)
    eval_protocol = {
        'checkpoint':ckpt_info,
        'train_config':asdict(train_config),
        'evaluation_config':asdict(cfg),
        'runtime':{'torch_version':torch.__version__,'device':str(device)},
        'input_video_manifest':str(Path(cfg.test_manifest).expanduser().resolve()),
        'image_size':image_size,'clip_length':clip_length,
        'score_formula':'psnr=-10*log10(max(MSE_RGB_normalized,1e-12)); anomaly_score=-psnr',
        'peak_pixel_intensity':1.0,'mse_floor':1e-12,
        'input_range':'[0,1]',
        'evaluation_mode':cfg.mode,
        'memory_writes':'all (no labels used to control memory)',
        'state_reset':'at every video boundary; independent windows additionally reset for every target',
        'scored_targets':'frame_index>=clip_length, zero based; first clip_length frames excluded',
        'test_video_normalization':'none; no test-label calibration or per-video min-max scaling',
        'confidence_intervals':'bootstrap whole videos, not individual frames',
        'labels_role':'evaluate ROC and select qualitative examples only; never influence model',
    }
    save_json(output/'evaluation_protocol.json',eval_protocol)
    print('Checkpoint:',ckpt_info['path'])
    print('Device:',device,'| Mode:',cfg.mode,'| T:',clip_length,'| resolution:',image_size)
    with torch.inference_mode():
        rows, timing = evaluate_predictions(cfg,model,device=device,image_size=image_size,
                                           clip_length=clip_length,out=output)
    cols = ['dataset','scene_id','video_id','frame_index','label','eligible',
            'psnr','mse','anomaly_score']
    write_csv(output/'frame_scores.csv',rows,cols)
    metrics = calculate_detection_metrics(rows,targets)
    metrics.update(cluster_bootstrap_auc(rows,cfg.bootstrap,cfg.seed))
    metrics.update({
        'dataset':cfg.dataset or sorted({r['dataset'] for r in rows})[0],
        'mode':cfg.mode,
        'n_videos':len({r['video_id'] for r in rows}),
        'n_total_frames':len(rows),
        'n_scored_frames':sum(r['eligible'] for r in rows),
        'n_unlabeled_scored_frames':sum(r['eligible'] and r['label'] not in (0,1) for r in rows),
        'n_excluded_warmup_frames':sum(not r['eligible'] for r in rows),
        'inference_timing':timing,
    })
    per_video = metrics_by_group(rows,'video_id',targets)
    per_scene = metrics_by_group(rows,'scene_id',targets)
    video_columns=['video_id','n_total_frames','n_scored_frames','n_labeled_scored_frames',
                   'n_anomaly_frames','n_normal_frames','mean_psnr','mean_mse',
                   'frame_auc','eer_interpolated','undefined_reason',
                   *[f'tpr_at_fpr_le_{f:g}' for f in targets]]
    scene_columns=[ 'scene_id', *[c for c in video_columns if c != 'video_id'] ]
    write_csv(output/'per_video_metrics.csv',per_video,video_columns)
    write_csv(output/'per_scene_metrics.csv',per_scene,scene_columns)
    eligible_auc=[r['frame_auc'] for r in per_video if r['frame_auc'] is not None]
    metrics['macro_video_auc_for_mixed_label_videos'] = (
        float(np.mean(eligible_auc)) if eligible_auc else None
    )
    metrics['n_videos_with_defined_auc'] = len(eligible_auc)
    save_json(output/'summary_metrics.json',metrics)
    if cfg.output_roc:
        plot_pooled_roc(rows,output/'pooled_roc.png',metrics['frame_auc'])
    if cfg.output_timelines:
        plot_timelines(rows,output/'timelines')
    print('\nEvaluation complete')
    print('Pooled frame ROC-AUC:',metrics['frame_auc'])
    print('Interpolated EER:',metrics['eer_interpolated'])
    for fpr in targets:
        print(f'  Sensitivity @ FPR <= {fpr*100:g}%:',metrics[f'tpr_at_fpr_le_{fpr:g}'])
    print('Video-bootstrap 95% CI:',metrics['auc_95pct_video_cluster_ci'])
    print('Saved results:',output)
    return metrics


def parse_args(argv=None) -> EvaluationConfig:
    p=argparse.ArgumentParser(description='CS-3D-EMU VAD testing, PSNR scoring and plots')
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--test-manifest',required=True)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--dataset',default='')
    p.add_argument('--mode',choices=['independent','continuous'],default='independent')
    p.add_argument('--device',default='auto')
    p.add_argument('--image-size',type=int,default=None)
    p.add_argument('--clip-length',type=int,default=None)
    p.add_argument('--fpr-targets',default='0.01,0.05,0.10')
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--visualize-per-video',type=int,default=6)
    p.add_argument('--save-all-prediction-images',action='store_true')
    p.add_argument('--allow-unlabeled',action='store_true')
    p.add_argument('--no-check-files',action='store_true')
    p.add_argument('--max-videos',type=int,default=None)
    p.add_argument('--error-map-max',type=float,default=0.30)
    p.add_argument('--no-roc',action='store_true')
    p.add_argument('--no-timelines',action='store_true')
    a=p.parse_args(argv)
    return EvaluationConfig(
        checkpoint=a.checkpoint,test_manifest=a.test_manifest,output_dir=a.output_dir,
        dataset=a.dataset,mode=a.mode,device=a.device,image_size=a.image_size,
        clip_length=a.clip_length,fpr_targets=a.fpr_targets,bootstrap=a.bootstrap,
        seed=a.seed,visualize_per_video=a.visualize_per_video,
        save_all_prediction_images=a.save_all_prediction_images,
        allow_unlabeled=a.allow_unlabeled,check_files=not a.no_check_files,
        max_videos=a.max_videos,error_map_max=a.error_map_max,
        output_roc=not a.no_roc,output_timelines=not a.no_timelines,
    )


if __name__ == '__main__':
    run_evaluation(parse_args())
