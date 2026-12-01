# CS-3D-EMU for Video Anomaly Detection

**Compact Selective 3D Eidetic Memory Unit (CS-3D-EMU)** integrated with a residual hybrid-convolution encoder (RHCNet-SE), a predictive RHC decoder, and MRSP-Loss. This research implementation detects anomalous video frames using next-frame prediction error after training on verified normal videos.

## Overview

```mermaid
flowchart LR
  A[Observed RGB clip] --> B[RHCNet-SE encoder]
  B --> C[CS-3D-EMU temporal bottleneck]
  C --> D[RHC decoder]
  D --> E[Predicted next RGB frame]
  F[Actual next RGB frame] --> G[MRSP loss / PSNR score]
  E --> G
```

- Spatial representation: residual regular/deformable convolution branches and squeeze-and-excitation.
- Temporal representation: causal factorized 3D filtering, recurrent hidden/cell states, bounded compact memory and top-k recall.
- Prediction: one RGB frame from a chronological context of T observed frames; no future frame enters the predictor.
- Objective: Charbonnier, multiscale SSIM and motion-aware gradient loss (MRSP).
- Evaluation: pooled frame ROC-AUC, EER, sensitivity at fixed FPR, video-bootstrap confidence intervals, optional visualizations.
- Profiling: analytical FLOPs/parameters, GPU latency, peak allocation and optional power telemetry.

## Repository layout

```text
CS3DEMU-VAD/
├── README.md
├── requirements.txt
├── requirements-optional.txt
├── CITATION.cff
├── .gitignore
├── .github/                 # CPU smoke-test workflow and issue template
├── cs_3d_emu.py             # causal filtering, recurrence, selective memory
├── rhc_encoder.py          # RHCNet-SE spatial encoder
├── rhc_decoder.py          # RHC prediction decoder
├── unified_vad.py          # integrated prediction model and temporal state
├── mrsp_loss.py            # training objective
├── vad_dataset.py          # frame-window and streaming data loaders
├── prepare_vad_manifests.py # train/val/test JSONL generator
├── convert_avenue_labels.py # strict annotation converter
├── train_unified_vad.py    # training, resume and checkpointing
├── validate_vad_checkpoint.py
├── evaluate_cs3demu_vad.py # anomaly scoring and metrics
├── profile_cs3demu_stride8.py
├── *_in_spyder.py          # editable F5 launchers
├── test_*.py               # synthetic checks
├── datasets/               # local extracted frames / annotations (not tracked)
├── data/                   # generated JSONL manifests (not tracked)
├── examples/               # illustrative JSONL schema samples
├── runs/                   # training artifacts
├── checkpoints/            # optional local copies of trained weights
├── test_results/           # generated evaluation outputs
├── reports/                # archived numeric results from supplied sources
└── docs/                   # detailed protocol and provenance
```

The Python modules deliberately remain at repository root to preserve the supplied import paths, checkpoint compatibility and Spyder workflow.

## 1. Installation

Use Python 3.10 or 3.11 in a clean virtual environment. Run commands from the repository root. For Windows PowerShell use `.venv\Scripts\Activate.ps1`; for Bash use `source .venv/bin/activate` after creating the environment.

```bash
python -m venv .venv
# Activate the environment using the appropriate command above.
python -m pip install --upgrade pip
# CPU example (matched pair used in the packaging smoke tests):
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For GPU training, install a compatible CUDA-enabled PyTorch/torchvision pair using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/), rather than the CPU command. The supplied run recorded PyTorch 2.9.0+cu128; exact original torchvision and other package versions were not recorded. `requirements.txt` lists dependency floors, not a fully locked environment. Optional NVML support: `python -m pip install -r requirements-optional.txt`.

Verify the environment:

```bash
python -c "import torch, torchvision; from torchvision.ops import DeformConv2d; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
python test_train_unified_vad.py
python test_evaluate_cs3demu_vad.py
python test_annotation_tools.py
```

The smoke tests use synthetic frames and do not establish benchmark performance. The supplied training/evaluation tests use small models with deformable convolution disabled. Test GPU kernels and AMP on the actual machine before a long run.

## 2. Datasets

The repository supports manifest-based training/testing for Avenue, ShanghaiTech and UBnormal; the original archives contain only Avenue experiment artifacts. Obtain the datasets and annotations under their respective terms; no raw datasets, images or ground-truth arrays are distributed here.

Expected local layout (repeat for each dataset):

```text
datasets/Avenue/
  train_frames/
    video001/000000.jpg
    video001/000001.jpg
    video002/000000.jpg
  val_frames/                 # optional separate normal validation videos
    video003/000000.jpg
  test_frames/
    video101/000000.jpg
    video101/000001.jpg
  test_labels/
    video101.npy              # one binary label per frame, exact video match
```

Use the original frame rate and order; extract every frame unless labels are explicitly realigned. For nested scene folders mirror that hierarchy in `test_labels`. See [dataset preparation](docs/DATASETS.md) for exact label formats, manifest schema, split handling, and UBnormal supervision caveats.

```bash
python prepare_vad_manifests.py --dataset Avenue --train-root datasets/Avenue/train_frames --test-root datasets/Avenue/test_frames --test-labels-root datasets/Avenue/test_labels --output-dir data/Avenue --val-fraction 0.125 --seed 42
```

For training without test labels, omit `--test-labels-root` and add `--allow-unlabeled-test`; the generated `test_labeled.jsonl` will then actually be unlabeled. Regenerate or attach real labels before AUC evaluation. Add `--val-root datasets/Avenue/val_frames` if using separate normal validation videos. Repeat with dataset-specific directories for ShanghaiTech and UBnormal.

## 3. Model configurations

The archives supplied two configurations. The compact defaults used by the CLI and Spyder launcher are **not** the configuration of the supplied trained Avenue checkpoint.

| Setting | Compact default / original profile | Original trained Avenue run |
|---|---|---|
| Image size | 256 × 256 | 256 × 256 |
| Context length | 10 | 10 |
| Spatial stride | 8 (explicit in launch command) | 8 |
| Encoder channels | 32,64,128,192 | 32,64,128,192 |
| Decoder channels | 128,64,32,32 | 192,128,64,32 |
| Memory embedding dimension | 64 | 64 |
| Memory capacity | 16 | 64 |
| Top-k | 4 | 4 |
| Parameters (archived reports) | 2,188,612 | 3,216,452 |

The underlying `Config` and CLI default spatial stride is 16; always specify `--spatial-stride 8` for the 32×32 experiment. At stride 8 the encoder outputs `[B,192,T,32,32]`, temporal features `[B,192,32,32]`, and prediction `[B,3,256,256]` for 256×256 input. Stride 16 produces a 16×16 bottleneck and requires a distinct experiment. See [architecture notes](docs/ARCHITECTURE.md).

## 4. Training

Compact stride-8 configuration (normal-only training and validation):

```bash
python train_unified_vad.py --train-manifest data/Avenue/train_normal.jsonl --val-manifest data/Avenue/val_normal.jsonl --output-dir runs/Avenue_CS3DEMU_MRSP_stride8 --image-size 256 --spatial-stride 8 --clip-length 10 --train-stride 1 --val-stride 1 --batch-size 3 --num-workers 0 --encoder-channels 32,64,128,192 --decoder-channels 128,64,32,32 --memory-dim 64 --memory-capacity 16 --top-k 4 --epochs 100 --learning-rate 0.0002 --weight-decay 0.0001 --scheduler cosine --warmup-epochs 5 --early-stopping-patience 15 --seed 42 --device auto --no-amp
```

To match the architecture of the original trained checkpoint, change `--decoder-channels` to `192,128,64,32`, `--memory-capacity` to `64`, and choose a separate output directory. Exact reproduction also requires the original dataset split, frames, annotations and training environment. The supplied checkpoints are not included in this source ZIP; the original uploads retain them.

MRSP default weights: Charbonnier 0.60, MS-SSIM 0.25, motion-aware gradient 0.15; `motion_beta=1.0`. Expose `--lambda-char`, `--lambda-ms-ssim`, `--lambda-motion-grad` and `--motion-beta` for controlled ablations. Validation loss determines the best checkpoint; test labels are not used for checkpoint selection. Use `--device cpu --no-amp` for CPU experimentation; reduce channels/image size only for smoke tests, not matched benchmark comparisons.

Resume the same configuration and output directory by appending `--resume runs/Avenue_CS3DEMU_MRSP_stride8/last_model.pth` to the original command. Do not mix architectures or different run directories. For cosine scheduling preserve the original total epochs and warmup. Only load trusted checkpoints: checkpoint deserialization uses `weights_only=False` and can execute code from untrusted files.

## 5. Independent normal validation

```bash
python validate_vad_checkpoint.py --checkpoint runs/Avenue_CS3DEMU_MRSP_stride8/best_model.pth --val-manifest data/Avenue/val_normal.jsonl --device auto --num-workers 0 --output-json runs/Avenue_CS3DEMU_MRSP_stride8/best_validation.json
```

The report contains MRSP component losses, MSE, MAE and PSNR; it is not a test AUC report.

## 6. Test and anomaly detection

```bash
python evaluate_cs3demu_vad.py --checkpoint runs/Avenue_CS3DEMU_MRSP_stride8/best_model.pth --test-manifest data/Avenue/test_labeled.jsonl --output-dir test_results/Avenue_independent --dataset Avenue --device auto --mode independent --bootstrap 1000 --visualize-per-video 6
```

If label attachment creates `test_ready_for_auc.jsonl`, pass that file instead. `--allow-unlabeled` permits prediction without labels (AUC and other supervised metrics may be undefined). The evaluator reads architecture and clip length from the checkpoint. Independent mode resets memory per prediction window and matches training. Continuous mode carries state across frames and resets at video boundaries; report it separately.

For target frame j ≥ T, score `MSE = mean((prediction-target)^2)` over RGB pixels and `PSNR = -10 log10(max(MSE, 1e-12))`, with a fixed RGB peak of 1.0. The anomaly score is negative PSNR. The first T frames of each video are excluded. No per-video min-max normalization or test-label threshold calibration is used. Details: [evaluation protocol](docs/REPRODUCIBILITY.md).

## 7. Computational profiling

```bash
python profile_cs3demu_stride8.py --device auto --image-size 256 --clip-length 10 --batch-size 1 --stride 8 --decoder-channels 128,64,32,32 --memory-capacity 16 --warmup 5 --repeats 30 --output-dir profile_results_stride8
```

To profile the trained architecture use the larger decoder/capacity explicitly and a separate output directory. Optionally add `--checkpoint` pointing to a matching trusted checkpoint. `--no-benchmark` reports analytical complexity only. `--train-memory` additionally measures training memory. The profiler reports approximate FLOPs (2 operations per MAC, several operators excluded); peak GPU allocation, reserved memory and board power are different quantities. CPU profiling cannot report CUDA memory/power.

## 8. Spyder workflow

Select the installed environment in Spyder and run the following files with F5 after editing settings:

| Launcher | Purpose |
|---|---|
| `01_prepare_dataset_in_spyder.py` | Build manifests; set `TEST_LABELS_DIR` if available |
| `02_train_model_in_spyder.py` | Train or resume (fresh training by default) |
| `03_test_model_in_spyder.py` | Evaluate one dataset |
| `04_test_all_datasets_in_spyder.py` | Evaluate three separately trained datasets |
| `05_convert_avenue_labels_in_spyder.py` | Convert verified per-video annotations when needed |
| `07_attach_npy_labels_to_manifest_in_spyder.py` | Attach existing exact-match NPY annotations |
| `08_profile_model_in_spyder.py` | Architecture profiling |

Launcher 06 was not present in either archive; correct frame paths or regenerate the manifest instead. Keep `NUM_WORKERS=0` for initial Spyder runs on Windows and AMP disabled until verified. No launcher needs machine-specific absolute paths when the documented tree is used.

## 9. Archived results and limitations

The `reports/` folder contains numeric snapshots from the original uploads, with machine-local paths redacted in JSON. These are **historical supplied results, not new measurements**. The original test report covers only four Avenue test videos (1,372 frames, 1,332 eligible), not an established full official benchmark split. The recorded pooled AUC is 0.54046; do not report it as full-benchmark performance. The compact profile is a different architecture from the larger trained checkpoint. No ShanghaiTech or UBnormal trained results were present. See [provenance and limitations](docs/REPRODUCIBILITY.md).

## 10. Citation, contribution and release

Use [CITATION.cff](CITATION.cff) as a metadata template and supply verified author names, publication details and the real repository URL before release. No DOI, paper acceptance, license or author list has been inferred. See [CONTRIBUTING.md](CONTRIBUTING.md). The source owner should select a license before public distribution; absence of a license is not permission for unrestricted reuse.
