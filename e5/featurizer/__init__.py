"""
E5 Featurizer Package

Provides n-gram extraction, analysis, and cleanup utilities for the dual-signal
classifier. Outputs are stored under full_dataset/features/.
"""

from pathlib import Path

FEATURIZER_DIR = Path(__file__).parent
# Point to full_dataset/features for e5_main.py integration
FEATURES_DIR = Path(__file__).parent.parent.parent / "full_dataset" / "features"

FEATURES_DIR.mkdir(parents=True, exist_ok=True)

__all__ = ["FEATURIZER_DIR", "FEATURES_DIR"]
