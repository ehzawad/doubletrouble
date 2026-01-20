"""
Shared fingerprint computation utilities for artifact validation and caching.

This module provides consistent fingerprint computation across the training pipeline
to enable smart caching and dependency tracking.
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import pandas as pd


def compute_file_fingerprint(file_path: Path) -> str:
    """
    Compute fingerprint of a single file based on size and modification time.

    Args:
        file_path: Path to file

    Returns:
        16-character hex fingerprint
    """
    if not file_path.exists():
        return "missing"

    stat = file_path.stat()
    data = {
        'path': str(file_path),
        'size': stat.st_size,
        'mtime': stat.st_mtime
    }

    data_str = json.dumps(data, sort_keys=True)
    return hashlib.sha256(data_str.encode()).hexdigest()[:16]


def compute_dataset_fingerprint(csv_path: Path) -> Dict[str, Any]:
    """
    Compute fingerprint of training dataset based on CONTENT, not file metadata.
    
    IMPORTANT: Only considers 'question' and 'tag' columns.
    The 'answer' column is IGNORED because:
    - N-gram featurizer only uses question+tag
    - Tag classifier only uses question+tag
    - Editing answers should NOT trigger retraining

    Args:
        csv_path: Path to question_tag.csv

    Returns:
        Dict with fingerprint, num_questions, num_tags, etc.
    """
    if not csv_path.exists():
        return {
            "fingerprint": "missing",
            "exists": False
        }

    df = pd.read_csv(csv_path, encoding='utf-8')

    # Clean data
    df = df.dropna(subset=['tag', 'question'])

    # Compute stats
    num_questions = len(df)
    num_tags = df['tag'].nunique()

    # CONTENT-BASED fingerprint - ONLY question + tag columns
    # This ensures editing answers doesn't trigger unnecessary retraining
    tags_sorted = sorted(df['tag'].unique())
    
    # Hash the actual question+tag content (sampled for performance)
    # Take first 1000, middle 1000, last 1000 rows for representative sample
    sample_size = min(1000, len(df))
    indices = list(range(sample_size)) + \
              list(range(len(df)//2, min(len(df)//2 + sample_size, len(df)))) + \
              list(range(max(0, len(df) - sample_size), len(df)))
    indices = sorted(set(indices))
    
    sample_df = df.iloc[indices][['question', 'tag']]
    content_hash_input = sample_df.to_json(orient='records', force_ascii=False)
    
    content_data = {
        'num_questions': num_questions,
        'num_tags': num_tags,
        'tags_hash': hashlib.sha256('|'.join(tags_sorted).encode()).hexdigest()[:8],
        'content_sample_hash': hashlib.sha256(content_hash_input.encode()).hexdigest()[:8]
    }
    content_str = json.dumps(content_data, sort_keys=True)
    fingerprint = hashlib.sha256(content_str.encode()).hexdigest()[:16]

    return {
        "fingerprint": fingerprint,
        "num_questions": num_questions,
        "num_tags": num_tags,
        "path": str(csv_path),
        "exists": True
    }


def compute_ngram_fingerprint(ngrams_path: Path) -> Dict[str, Any]:
    """
    Compute fingerprint of n-gram features file.

    Args:
        ngrams_path: Path to manual_ngrams.json

    Returns:
        Dict with fingerprint, num_tags, pattern_dim, etc.
    """
    if not ngrams_path.exists():
        return {
            "fingerprint": "missing",
            "exists": False
        }

    with open(ngrams_path, encoding='utf-8') as f:
        data = json.load(f)

    # Extract metadata if exists
    metadata = data.get("metadata", {})
    tags = data.get("tags", {})

    num_tags = len(tags)
    pattern_dim = num_tags * 5

    # File-based fingerprint
    file_fp = compute_file_fingerprint(ngrams_path)

    # Dependency fingerprints
    dataset_fp = metadata.get("dataset", {}).get("fingerprint", "unknown")

    return {
        "fingerprint": file_fp,
        "num_tags": num_tags,
        "pattern_dim": pattern_dim,
        "dataset_fingerprint": dataset_fp,
        "path": str(ngrams_path),
        "exists": True
    }


def compute_classifier_fingerprint(classifier_metadata_path: Path) -> Dict[str, Any]:
    """
    Compute fingerprint of trained classifier model.

    Args:
        classifier_metadata_path: Path to unified_tag_classifier_metadata.json

    Returns:
        Dict with fingerprint, num_tags, dependency fingerprints, etc.
    """
    if not classifier_metadata_path.exists():
        return {
            "fingerprint": "missing",
            "exists": False
        }

    with open(classifier_metadata_path, encoding='utf-8') as f:
        metadata = json.load(f)

    # Extract key fields
    num_tags = metadata.get("num_tags", 0)
    pattern_dim = metadata.get("pattern_dim", num_tags * 5)
    fingerprint = metadata.get("fingerprint", "unknown")

    # Dependency fingerprints
    dependencies = metadata.get("dependencies", {})
    dataset_fp = dependencies.get("dataset", {}).get("fingerprint_when_trained", "unknown")
    ngrams_fp = dependencies.get("ngrams", {}).get("fingerprint_when_trained", "unknown")

    return {
        "fingerprint": fingerprint,
        "num_tags": num_tags,
        "pattern_dim": pattern_dim,
        "dataset_fingerprint_when_trained": dataset_fp,
        "ngrams_fingerprint_when_trained": ngrams_fp,
        "best_val_acc": metadata.get("best_val_acc", 0.0),
        "created_at": metadata.get("created_at", "unknown"),
        "path": str(classifier_metadata_path),
        "exists": True
    }


def validate_artifact_consistency(
    dataset_info: Dict[str, Any],
    ngrams_info: Dict[str, Any],
    classifier_info: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Validate that all artifacts are consistent with each other.

    Args:
        dataset_info: Dataset fingerprint info
        ngrams_info: N-grams fingerprint info
        classifier_info: Classifier fingerprint info

    Returns:
        Dict with validation status and issues
    """
    issues = []

    # Check if all exist
    if not dataset_info.get("exists"):
        issues.append({
            "component": "dataset",
            "severity": "critical",
            "message": "Dataset file missing",
            "fix": "Restore dataset file: full_dataset/question_tag.csv"
        })

    if not ngrams_info.get("exists"):
        issues.append({
            "component": "ngrams",
            "severity": "warning",
            "message": "N-gram features missing",
            "fix": "Will auto-regenerate on preflight check"
        })

    if not classifier_info.get("exists"):
        issues.append({
            "component": "classifier",
            "severity": "critical",
            "message": "Classifier model missing",
            "fix": "python e5/training/train_tag_classifier.py --models full_dataset/models/tag_classifier --ngram-mode manual --force"
        })

    # If any critical missing, return early
    if any(i["severity"] == "critical" for i in issues):
        return {
            "valid": False,
            "issues": issues
        }

    # Check tag count consistency
    if ngrams_info.get("exists") and classifier_info.get("exists"):
        if ngrams_info["num_tags"] != classifier_info["num_tags"]:
            issues.append({
                "component": "classifier",
                "severity": "critical",
                "message": f"Tag count mismatch: N-grams={ngrams_info['num_tags']}, Classifier={classifier_info['num_tags']}",
                "fix": "python e5/training/train_tag_classifier.py --models full_dataset/models/tag_classifier --ngram-mode manual --force"
            })

    # Check dimension consistency
    if ngrams_info.get("exists") and classifier_info.get("exists"):
        if ngrams_info["pattern_dim"] != classifier_info["pattern_dim"]:
            issues.append({
                "component": "classifier",
                "severity": "critical",
                "message": f"Pattern dimension mismatch: N-grams={ngrams_info['pattern_dim']}, Classifier={classifier_info['pattern_dim']}",
                "fix": "python e5/training/train_tag_classifier.py --models full_dataset/models/tag_classifier --ngram-mode manual --force"
            })

    # Check dependency fingerprints
    if dataset_info.get("exists") and classifier_info.get("exists"):
        current_dataset_fp = dataset_info["fingerprint"]
        trained_dataset_fp = classifier_info.get("dataset_fingerprint_when_trained", "unknown")

        if current_dataset_fp != trained_dataset_fp and trained_dataset_fp != "unknown":
            issues.append({
                "component": "classifier",
                "severity": "warning",
                "message": "Classifier was trained on different dataset version",
                "fix": "python e5/training/train_tag_classifier.py --models full_dataset/models/tag_classifier --ngram-mode manual --force",
                "note": "Dataset fingerprints: current={}, trained={}".format(current_dataset_fp, trained_dataset_fp)
            })

    if ngrams_info.get("exists") and classifier_info.get("exists"):
        current_ngrams_fp = ngrams_info["fingerprint"]
        trained_ngrams_fp = classifier_info.get("ngrams_fingerprint_when_trained", "unknown")

        if current_ngrams_fp != trained_ngrams_fp and trained_ngrams_fp != "unknown":
            issues.append({
                "component": "classifier",
                "severity": "warning",
                "message": "Classifier was trained on different n-gram features",
                "fix": "python e5/training/train_tag_classifier.py --models full_dataset/models/tag_classifier --ngram-mode manual --force",
                "note": "N-gram fingerprints: current={}, trained={}".format(current_ngrams_fp, trained_ngrams_fp)
            })

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "dataset": dataset_info,
        "ngrams": ngrams_info,
        "classifier": classifier_info
    }
