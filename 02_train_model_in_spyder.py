"""Train the CS-3D-EMU VAD model directly in Spyder using F5.

Put this file beside train_unified_vad.py and all its companion modules.
First run 01_prepare_dataset_in_spyder.py (or use existing JSONL manifests).
No command-line arguments are required: edit the settings below.
"""
from pathlib import Path
import sys

# ==================== EDIT THESE SETTINGS ====================
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_NAME = "Avenue"

# Adjust these if your manifest files are saved elsewhere.
TRAIN_MANIFEST = PROJECT_DIR / "data" / DATASET_NAME / "train_normal.jsonl"
VAL_MANIFEST = PROJECT_DIR / "data" / DATASET_NAME / "val_normal.jsonl"
OUTPUT_DIR = PROJECT_DIR / "runs" / f"{DATASET_NAME}_CS3DEMU_MRSP_stride8"

# Resume only when the OUTPUT_DIR already contains last_model.pth.
RESUME_TRAINING = False

# Model input and training settings
IMAGE_SIZE = 256
SPATIAL_STRIDE = 8  # 8 => 32x32 bottleneck; 16 => 16x16 bottleneck
CLIP_LENGTH = 10
BATCH_SIZE = 3           # Reduce to 1 if GPU memory is insufficient
NUM_WORKERS = 0          # Safest choice inside Spyder on Windows
EPOCHS = 100
DEVICE = "auto"         # "auto", "cuda", or "cpu"
USE_AMP = False          # Start False; enable True after confirming CUDA compatibility

LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
SCHEDULER = "cosine"
WARMUP_EPOCHS = 5
EARLY_STOPPING_PATIENCE = 15
SEED = 42

ENCODER_CHANNELS = "32,64,128,192"
DECODER_CHANNELS = "128,64,32,32"
MEMORY_DIM = 64
MEMORY_CAPACITY = 16
TOP_K = 4

LAMBDA_CHAR = 0.60
LAMBDA_MS_SSIM = 0.25
LAMBDA_MOTION_GRAD = 0.15
MOTION_BETA = 1.0
# ============================================================


def main():
    sys.path.insert(0, str(PROJECT_DIR))
    import torch
    from train_unified_vad import Config, train

    for name, path in (("Training", TRAIN_MANIFEST), ("Validation", VAL_MANIFEST)):
        if not path.is_file():
            raise FileNotFoundError(
                f"{name} manifest not found: {path}\n"
                "Generate manifests first with 01_prepare_dataset_in_spyder.py."
            )

    print("Project:", PROJECT_DIR)
    print("Train manifest:", TRAIN_MANIFEST)
    print("Validation manifest:", VAL_MANIFEST)
    print("Output directory:", OUTPUT_DIR)
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA not available in Spyder's Python environment. "
            "Select the CUDA-enabled interpreter or set DEVICE='cpu'."
        )

    checkpoint = OUTPUT_DIR / "last_model.pth"
    if RESUME_TRAINING and not checkpoint.is_file():
        raise FileNotFoundError(f"Cannot resume: {checkpoint} not found")

    cfg = Config(
        train_manifest=str(TRAIN_MANIFEST),
        val_manifest=str(VAL_MANIFEST),
        output_dir=str(OUTPUT_DIR),
        image_size=IMAGE_SIZE,
        spatial_stride=SPATIAL_STRIDE,
        clip_length=CLIP_LENGTH,
        train_stride=1,
        val_stride=1,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        scheduler=SCHEDULER,
        warmup_epochs=WARMUP_EPOCHS,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        grad_clip_norm=1.0,
        device=DEVICE,
        amp=USE_AMP,
        seed=SEED,
        encoder_channels=ENCODER_CHANNELS,
        decoder_channels=DECODER_CHANNELS,
        memory_dim=MEMORY_DIM,
        memory_capacity=MEMORY_CAPACITY,
        top_k=TOP_K,
        lambda_char=LAMBDA_CHAR,
        lambda_ms_ssim=LAMBDA_MS_SSIM,
        lambda_motion_grad=LAMBDA_MOTION_GRAD,
        motion_beta=MOTION_BETA,
        resume=str(checkpoint) if RESUME_TRAINING else None,
    )

    summary = train(cfg)
    print("\nTraining finished. Summary:", summary)
    print("Best checkpoint:", OUTPUT_DIR / "best_model.pth")
    print("Latest checkpoint:", OUTPUT_DIR / "last_model.pth")


if __name__ == "__main__":
    main()
