"""Spyder launcher for CS-3D-EMU testing with verified labeled JSONL manifest."""
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parent
DATASET = 'Avenue'  # 'Avenue', 'ShanghaiTech', 'UBnormal'
CHECKPOINT = PROJECT_DIR / 'runs' / f'{DATASET}_CS3DEMU_MRSP_stride8' / 'best_model.pth'
# Use test_ready_for_auc.jsonl instead if labels were attached using launcher 07.
TEST_MANIFEST = PROJECT_DIR / 'data' / DATASET / 'test_labeled.jsonl'
OUTPUT_DIR = PROJECT_DIR / 'test_results' / f'{DATASET}_independent'
MODE = 'independent'
DEVICE = 'auto'
IMAGE_SIZE = None
CLIP_LENGTH = None
FPR_TARGETS = '0.01,0.05,0.10'
BOOTSTRAP = 1000
VISUALIZATIONS_PER_VIDEO = 6
SAVE_ALL_PREDICTIONS = False
ALLOW_UNLABELED_TEST = False
MAX_VIDEOS = None
CHECK_FRAME_FILES = True


def verify_test_dataset():
    """Check labeled test videos, label/frame alignment, and file existence."""
    from vad_dataset import read_video_manifest

    print('\n=== TEST DATASET VERIFICATION ===')
    print('Test manifest:', TEST_MANIFEST)
    if not TEST_MANIFEST.is_file():
        raise FileNotFoundError(f'Test manifest not found: {TEST_MANIFEST}')
    split = 'inference' if ALLOW_UNLABELED_TEST else 'test'
    videos = read_video_manifest(
        TEST_MANIFEST,
        split=split,
        check_files=CHECK_FRAME_FILES,
        require_test_labels=not ALLOW_UNLABELED_TEST,
    )
    normal_count = abnormal_count = total_frames = 0
    for video in videos:
        n = len(video.frames)
        labels = video.labels
        if labels is None:
            if not ALLOW_UNLABELED_TEST:
                raise ValueError(f'{video.video_id}: missing test labels')
            print(f'OK {video.video_id}: {n} unlabeled frames')
        else:
            if len(labels) != n:
                raise ValueError(f'{video.video_id}: {n} frames != {len(labels)} labels')
            if any(int(label) not in (0, 1) for label in labels):
                raise ValueError(f'{video.video_id}: labels must be binary')
            normal = sum(int(label) == 0 for label in labels)
            abnormal = sum(int(label) == 1 for label in labels)
            normal_count += normal
            abnormal_count += abnormal
            print(f'OK {video.video_id}: {n} frames, {normal} normal, {abnormal} abnormal')
        total_frames += n
    print(f'Videos: {len(videos)} | Frames: {total_frames} | Normal: {normal_count} | Abnormal: {abnormal_count}')
    return videos


def main():
    sys.path.insert(0, str(PROJECT_DIR))
    from evaluate_cs3demu_vad import EvaluationConfig, run_evaluation

    print('Checkpoint:', CHECKPOINT)
    print('Manifest:', TEST_MANIFEST)
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {CHECKPOINT}')
    videos = verify_test_dataset()
    if not videos:
        raise ValueError('No test videos found')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = EvaluationConfig(
        checkpoint=str(CHECKPOINT), test_manifest=str(TEST_MANIFEST),
        output_dir=str(OUTPUT_DIR), dataset=DATASET, mode=MODE, device=DEVICE,
        image_size=IMAGE_SIZE, clip_length=CLIP_LENGTH,
        fpr_targets=FPR_TARGETS, bootstrap=BOOTSTRAP,
        visualize_per_video=VISUALIZATIONS_PER_VIDEO,
        save_all_prediction_images=SAVE_ALL_PREDICTIONS,
        allow_unlabeled=ALLOW_UNLABELED_TEST, max_videos=MAX_VIDEOS,
    )
    print('Evaluation manifest:', cfg.test_manifest)
    if Path(cfg.test_manifest).resolve() != TEST_MANIFEST.resolve():
        raise ValueError('Incorrect EvaluationConfig manifest')
    summary = run_evaluation(cfg)
    print('\nFrame-level AUC:', summary.get('frame_auc', 'Not available'))
    print('EER:', summary.get('eer_interpolated', 'Not available'))
    print('Metrics:', OUTPUT_DIR / 'summary_metrics.json')
    print('Frame scores:', OUTPUT_DIR / 'frame_scores.csv')
    print('Per-video metrics:', OUTPUT_DIR / 'per_video_metrics.csv')
    print('ROC curve:', OUTPUT_DIR / 'pooled_roc.png')
    print('Visualizations:', OUTPUT_DIR / 'visualizations')
    return summary


if __name__ == '__main__':
    main()
