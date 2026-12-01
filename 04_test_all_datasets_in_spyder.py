"""Evaluate Avenue, ShanghaiTech, and UBnormal sequentially from Spyder (F5).

Each dataset requires its OWN trained normal-only checkpoint and annotated test
JSONL manifest. Never select checkpoints using test-set AUC.
"""
from pathlib import Path
import csv
import sys

PROJECT_DIR = Path(__file__).resolve().parent
DEVICE = 'auto'
MODE = 'independent'       # 'independent' matches clip-based training protocol
BOOTSTRAP = 1000
VIS_PER_VIDEO = 6

# EDIT the paths below; you can point them anywhere on your computer.
DATASETS = {
    'Avenue': {
        'checkpoint': PROJECT_DIR / 'runs' / 'Avenue_CS3DEMU_MRSP_stride8' / 'best_model.pth',
        'test_manifest': PROJECT_DIR / 'data' / 'Avenue' / 'test_labeled.jsonl',
    },
    'ShanghaiTech': {
        'checkpoint': PROJECT_DIR / 'runs' / 'ShanghaiTech_CS3DEMU_MRSP_stride8' / 'best_model.pth',
        'test_manifest': PROJECT_DIR / 'data' / 'ShanghaiTech' / 'test_labeled.jsonl',
    },
    'UBnormal': {
        'checkpoint': PROJECT_DIR / 'runs' / 'UBnormal_CS3DEMU_MRSP_stride8' / 'best_model.pth',
        'test_manifest': PROJECT_DIR / 'data' / 'UBnormal' / 'test_labeled.jsonl',
    },
}


def main():
    sys.path.insert(0,str(PROJECT_DIR))
    from evaluate_cs3demu_vad import EvaluationConfig, run_evaluation
    comparison=[]
    for dataset,files in DATASETS.items():
        ckpt=Path(files['checkpoint'])
        test=Path(files['test_manifest'])
        if not ckpt.is_file():
            raise FileNotFoundError(f'{dataset}: missing trained checkpoint {ckpt}')
        if not test.is_file():
            raise FileNotFoundError(f'{dataset}: missing test JSONL manifest {test}')
        output=PROJECT_DIR/'test_results'/f'{dataset}_{MODE}'
        result=run_evaluation(EvaluationConfig(
            checkpoint=str(ckpt),test_manifest=str(test),output_dir=str(output),
            dataset=dataset,mode=MODE,device=DEVICE,bootstrap=BOOTSTRAP,
            visualize_per_video=VIS_PER_VIDEO,
        ))
        comparison.append({
            'dataset':dataset,'mode':MODE,'auc':result['frame_auc'],
            'eer':result['eer_interpolated'],
            'tpr_at_fpr_0.01':result['tpr_at_fpr_le_0.01'],
            'tpr_at_fpr_0.05':result['tpr_at_fpr_le_0.05'],
            'tpr_at_fpr_0.10':result['tpr_at_fpr_le_0.1'],
            'auc_ci_95':str(result['auc_95pct_video_cluster_ci']),
            'n_videos':result['n_videos'],
            'n_scored_frames':result['n_scored_frames'],
            'results_dir':str(output),
        })
    destination=PROJECT_DIR/'test_results'/'comparison_three_datasets.csv'
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    print('\nCombined comparison:',destination)
    for row in comparison:
        print(row)


if __name__=='__main__':
    main()
