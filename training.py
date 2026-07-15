"""Backward-compatible training entry point.

Prefer ``python -m training.train_detector``.
"""

from training.train_detector import run_training_pipeline


if __name__ == "__main__":
    run_training_pipeline()
