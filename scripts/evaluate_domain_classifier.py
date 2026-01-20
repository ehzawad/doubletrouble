# -*- coding: utf-8 -*-
"""
Domain Classifier Evaluation Script

Evaluates the binary domain classifier on held-out data with breakdown by category:
- In-domain: NID questions (should be accepted)
- Subtle OOD: Similar-looking but non-NID questions (the hard test)
- Obvious OOD: Clearly unrelated questions (should be easy to reject)

Metrics:
- Overall: Accuracy, Precision, Recall, F1, AUC-ROC
- Breakdown by category: Accuracy for each type

Output: evaluation_logs/domain_eval_*.{csv,json,log}
"""

import argparse
import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from bnunicodenormalizer import Normalizer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Text preprocessing (MUST match e5_main.py exactly)
bnorm = Normalizer(allow_english=True)
cleaning_pattern = re.compile(r"[-=+,#/\:^.@*\"※~ㆍ!』'|\(\)\[\]`'…》\"\"\'·।?]")


def normalized_text(sentence: str) -> str:
    """Normalize Bengali text"""
    normalized_txt = []
    words = sentence.split(" ")
    for word in words:
        result = bnorm(word)
        normalized_word = result["normalized"] if result["normalized"] is not None else word
        normalized_txt.append(normalized_word)
    return " ".join(normalized_txt)


def clean_text(sentence: str) -> str:
    """Remove punctuation and lowercase"""
    sentence = cleaning_pattern.sub("", sentence)
    return " ".join(sentence.split()).lower()


def preprocess_for_eval(question: str) -> str:
    """
    Preprocess question EXACTLY as e5_main.py does before domain classifier.
    
    See e5_main.py lines 953-959:
        user_input = clean_text(user_actual_input)
        user_input = normalized_text(user_input)
    """
    return normalized_text(clean_text(str(question)))


def load_domain_classifier():
    """Load the domain classifier for inference."""
    from e5.inference.domain_classifier import DomainClassifierMatcher
    
    classifier = DomainClassifierMatcher()
    classifier._lazy_load()
    
    logger.info(f"Domain classifier loaded: threshold={classifier.threshold:.3f}")
    return classifier


def evaluate_domain_classifier(
    eval_csv: Path,
    output_dir: Path,
    batch_size: int = 64,
    category_filter: str = 'all'
) -> Dict:
    """
    Run evaluation on the domain classifier with category breakdown.
    
    Args:
        category_filter: Filter by category - 'in_domain', 'subtle_ood', 'obvious_ood', 
                        'ood' (both OOD types), or 'all'
    """
    # Load evaluation data
    logger.info(f"Loading evaluation data from {eval_csv}")
    df = pd.read_csv(eval_csv, encoding='utf-8')
    
    # Validate columns
    required_cols = {'question', 'label', 'category'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Eval CSV must have columns: {required_cols}")
    
    # Filter by category if specified
    if category_filter != 'all':
        if category_filter == 'ood':
            # Both OOD types
            df = df[df['category'].isin(['subtle_ood', 'obvious_ood'])]
            logger.info(f"Filtered to OOD only (subtle + obvious)")
        else:
            df = df[df['category'] == category_filter]
            logger.info(f"Filtered to category: {category_filter}")
    
    questions = df['question'].tolist()
    labels = df['label'].tolist()
    categories = df['category'].tolist()
    
    # Summary
    logger.info(f"Loaded {len(questions)} samples")
    for cat in df['category'].unique():
        count = (df['category'] == cat).sum()
        logger.info(f"  {cat}: {count}")
    
    # Load classifier
    classifier = load_domain_classifier()
    threshold = classifier.threshold
    
    # Run predictions
    logger.info(f"\nRunning predictions (batch_size={batch_size})...")
    
    # Preprocess questions (matching e5_main.py)
    preprocessed = [preprocess_for_eval(q) for q in tqdm(questions, desc="Preprocessing")]
    
    # Batch prediction
    results = classifier.predict_batch(preprocessed, batch_size=batch_size)
    
    predictions = []
    probabilities = []
    for is_in_domain, prob in results:
        predictions.append(1 if is_in_domain else 0)
        probabilities.append(prob)
    
    # Convert to numpy
    y_true = np.array(labels)
    y_pred = np.array(predictions)
    y_prob = np.array(probabilities)
    categories_arr = np.array(categories)
    
    # ═══════════════════════════════════════════════════════════════════════
    # Compute Metrics
    # ═══════════════════════════════════════════════════════════════════════
    logger.info("\nComputing metrics...")
    
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        confusion_matrix,
        classification_report
    )
    
    # Overall metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # AUC-ROC
    if len(set(y_true)) > 1:
        auc_roc = roc_auc_score(y_true, y_prob)
    else:
        auc_roc = None
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # ═══════════════════════════════════════════════════════════════════════
    # Category Breakdown
    # ═══════════════════════════════════════════════════════════════════════
    category_metrics = {}
    
    # In-domain: should be ACCEPTED (predicted=1)
    in_domain_mask = categories_arr == 'in_domain'
    if in_domain_mask.any():
        in_domain_correct = (y_pred[in_domain_mask] == 1).sum()
        in_domain_total = in_domain_mask.sum()
        in_domain_acc = in_domain_correct / in_domain_total
        category_metrics['in_domain'] = {
            'total': int(in_domain_total),
            'correct': int(in_domain_correct),
            'accuracy': float(in_domain_acc),
            'description': 'correctly ACCEPTED as in-domain'
        }
    
    # Subtle OOD: should be REJECTED (predicted=0)
    subtle_mask = categories_arr == 'subtle_ood'
    if subtle_mask.any():
        subtle_correct = (y_pred[subtle_mask] == 0).sum()
        subtle_total = subtle_mask.sum()
        subtle_acc = subtle_correct / subtle_total
        category_metrics['subtle_ood'] = {
            'total': int(subtle_total),
            'correct': int(subtle_correct),
            'accuracy': float(subtle_acc),
            'description': 'correctly REJECTED as out-of-domain'
        }
    
    # Obvious OOD: should be REJECTED (predicted=0)
    obvious_mask = categories_arr == 'obvious_ood'
    if obvious_mask.any():
        obvious_correct = (y_pred[obvious_mask] == 0).sum()
        obvious_total = obvious_mask.sum()
        obvious_acc = obvious_correct / obvious_total
        category_metrics['obvious_ood'] = {
            'total': int(obvious_total),
            'correct': int(obvious_correct),
            'accuracy': float(obvious_acc),
            'description': 'correctly REJECTED as out-of-domain'
        }
    
    # ═══════════════════════════════════════════════════════════════════════
    # Print Results
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("DOMAIN CLASSIFIER EVALUATION RESULTS")
    print("=" * 70)
    
    print(f"\nThreshold: {threshold:.3f}")
    print(f"Total Samples: {len(y_true)}")
    
    print(f"\n{'─' * 70}")
    print("OVERALL METRICS")
    print(f"{'─' * 70}")
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    if auc_roc is not None:
        print(f"AUC-ROC:   {auc_roc:.4f}")
    
    print(f"\n{'─' * 70}")
    print("CONFUSION MATRIX")
    print(f"{'─' * 70}")
    print(f"                    Predicted")
    print(f"                    OOD     In-Domain")
    print(f"Actual OOD          {tn:5d}   {fp:5d}")
    print(f"Actual In-Domain    {fn:5d}   {tp:5d}")
    
    print(f"\n{'─' * 70}")
    print("BREAKDOWN BY CATEGORY")
    print(f"{'─' * 70}")
    
    for cat_name, cat_data in category_metrics.items():
        acc_pct = cat_data['accuracy'] * 100
        print(f"\n{cat_name.upper()}:")
        print(f"  {cat_data['correct']}/{cat_data['total']} {cat_data['description']}")
        print(f"  Accuracy: {acc_pct:.1f}%")
    
    # Highlight the key metric
    if 'subtle_ood' in category_metrics:
        subtle_acc = category_metrics['subtle_ood']['accuracy'] * 100
        print(f"\n{'─' * 70}")
        print(f"KEY METRIC: Subtle OOD Detection Rate = {subtle_acc:.1f}%")
        print(f"{'─' * 70}")
        print("(This is the 'hard test' - can we reject questions that LOOK like NID but aren't?)")
    
    # ═══════════════════════════════════════════════════════════════════════
    # Error Analysis
    # ═══════════════════════════════════════════════════════════════════════
    print(f"\n{'─' * 70}")
    print("ERROR ANALYSIS")
    print(f"{'─' * 70}")
    
    # False Negatives: In-domain questions wrongly rejected
    fn_mask = (y_true == 1) & (y_pred == 0)
    fn_examples = df[fn_mask].head(10)
    print(f"\nFalse Negatives (NID questions wrongly REJECTED): {fn_mask.sum()}")
    if len(fn_examples) > 0:
        print("Examples:")
        for _, row in fn_examples.iterrows():
            print(f"  - {row['question'][:60]}...")
    
    # False Positives: OOD questions wrongly accepted
    fp_mask = (y_true == 0) & (y_pred == 1)
    fp_examples = df[fp_mask].head(10)
    print(f"\nFalse Positives (OOD questions wrongly ACCEPTED): {fp_mask.sum()}")
    if len(fp_examples) > 0:
        print("Examples:")
        for _, row in fp_examples.iterrows():
            cat = row['category']
            print(f"  - [{cat}] {row['question'][:50]}...")
    
    # ═══════════════════════════════════════════════════════════════════════
    # Save Results
    # ═══════════════════════════════════════════════════════════════════════
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Save detailed predictions
    df_results = df.copy()
    df_results['predicted'] = y_pred
    df_results['probability'] = y_prob
    df_results['correct'] = (y_true == y_pred)
    
    results_csv = output_dir / f"domain_eval_predictions_{timestamp}.csv"
    df_results.to_csv(results_csv, index=False, encoding='utf-8')
    logger.info(f"Saved predictions to {results_csv}")
    
    # 2. Save errors only
    df_errors = df_results[~df_results['correct']]
    if len(df_errors) > 0:
        errors_csv = output_dir / f"domain_eval_errors_{timestamp}.csv"
        df_errors.to_csv(errors_csv, index=False, encoding='utf-8')
        logger.info(f"Saved {len(df_errors)} errors to {errors_csv}")
    
    # 3. Save metrics JSON
    metrics = {
        'timestamp': timestamp,
        'eval_file': str(eval_csv),
        'threshold': threshold,
        'total_samples': len(y_true),
        'overall': {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc_roc': auc_roc
        },
        'confusion_matrix': {
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'tp': int(tp)
        },
        'category_breakdown': category_metrics
    }
    
    metrics_json = output_dir / f"domain_eval_metrics_{timestamp}.json"
    with open(metrics_json, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved metrics to {metrics_json}")
    
    print("\n" + "=" * 70)
    print(f"Results saved to: {output_dir}")
    print("=" * 70)
    
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate domain classifier on held-out data"
    )
    parser.add_argument(
        '--eval-csv',
        type=Path,
        default=Path(__file__).parent.parent / "full_dataset" / "evaluation" / "domain_eval.csv",
        help="Path to domain_eval.csv"
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(__file__).parent.parent / "evaluation_logs",
        help="Output directory for results"
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=64,
        help="Batch size for inference"
    )
    parser.add_argument(
        '--category',
        type=str,
        choices=['in_domain', 'subtle_ood', 'obvious_ood', 'ood', 'all'],
        default='all',
        help="Filter by category: in_domain, subtle_ood, obvious_ood, ood (both OOD types), or all"
    )
    
    args = parser.parse_args()
    
    if not args.eval_csv.exists():
        logger.error(f"Evaluation file not found: {args.eval_csv}")
        logger.error("Run: python scripts/prepare_domain_eval.py first")
        sys.exit(1)
    
    evaluate_domain_classifier(
        eval_csv=args.eval_csv,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        category_filter=args.category
    )


if __name__ == '__main__':
    main()
