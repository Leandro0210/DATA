"""Extend the validated train/val-only bundle with F03-T02 orchestration."""
import package_training_colab as base
from train_full_gpu import check_sources

if __name__=='__main__':
    check_sources()
    base.FILES = base.FILES + [
        'scripts/train_full_gpu.py', 'scripts/package_training_full_colab.py',
        'tests/training/test_full_training.py',
        'notebooks/04_transformer_full_training.ipynb', 'docs/F03_T02_FULL_TRAINING.md',
    ]
    base.main()
