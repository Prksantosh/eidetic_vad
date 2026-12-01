"""Spyder F5 launcher for stagewise CS3DEMU model complexity, timing and power.
Place alongside patched rhc_encoder.py/rhc_decoder.py/unified_vad.py/cs_3d_emu.py
and profile_cs3demu_stride8.py. Edit settings and press F5.
"""
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

# ===== Architecture: 32x32 bottleneck (stride 8), 256x256 images =====
SPATIAL_STRIDE = 8
IMAGE_SIZE = 256
CLIP_LENGTH = 10
BATCH_SIZE = 1
ENCODER_CHANNELS = (32, 64, 128, 192)
DECODER_CHANNELS = (128, 64, 32, 32)
MEMORY_DIM = 64
MEMORY_CAPACITY = 16
TOP_K = 4

# ===== Profiling configuration =====
DEVICE = 'auto'                 # CUDA if available; CPU otherwise
RUN_BENCHMARK = True           # False for fast params/GFLOPs only
WARMUP = 5
REPEATS = 30                  # >=20 for robust latency
USE_AMP = False               # True for FP16 CUDA benchmark (run separately)
NVML_DEVICE_INDEX = 0          # Match actual GPU index shown by nvidia-smi
NVML_SAMPLE_MS = 50
STAGE_TIMING_RUNS = 3
PROFILE_STAGE_GPU_MEMORY = True
PROFILE_TRAIN_MEMORY = False   # Optional extra backward memory test; more GPU RAM

# Optional: set to a trained stride-8 best_model.pth for weight-specific timing;
# leave None to profile architecture at random initial weights.
CHECKPOINT = None
# Example:
# CHECKPOINT = PROJECT_DIR / 'runs' / 'Avenue_CS3DEMU_MRSP_stride8' / 'best_model.pth'

OUTPUT_DIR = PROJECT_DIR / 'profile_results_stride8' 


def main():
    from profile_cs3demu_stride8 import profile_model
    profile_model(
        device_name=DEVICE,image_size=IMAGE_SIZE,clip_length=CLIP_LENGTH,
        batch_size=BATCH_SIZE,stride=SPATIAL_STRIDE,
        encoder_channels=ENCODER_CHANNELS,decoder_channels=DECODER_CHANNELS,
        memory_dim=MEMORY_DIM,memory_capacity=MEMORY_CAPACITY,top_k=TOP_K,
        warmup=WARMUP,repeats=REPEATS,use_amp=USE_AMP,
        nvml_index=NVML_DEVICE_INDEX,nvml_sample_ms=NVML_SAMPLE_MS,
        output_dir=str(OUTPUT_DIR),run_benchmark=RUN_BENCHMARK,
        profile_training_memory=PROFILE_TRAIN_MEMORY,
        stage_timing_runs=STAGE_TIMING_RUNS,
        checkpoint_path=None if CHECKPOINT is None else str(CHECKPOINT),
        stage_gpu_memory=PROFILE_STAGE_GPU_MEMORY,
    )

if __name__ == '__main__':
    main()
