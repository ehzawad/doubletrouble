#!/usr/bin/env python3
"""
Train binary classifier for consulate address query detection

Uses E5 embeddings with classification-specific instruction prompt
Model: Logistic Regression (fast, interpretable, efficient)
Task: Classify if user is asking for consulate ADDRESS/LOCATION vs other intents
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, precision_recall_curve, confusion_matrix
import pickle
import json
from pathlib import Path
import sys

# Setup paths
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from e5.utils.model_cache import get_shared_embedding_model
from e5.dual_signal_config import DEFAULT_EMBEDDING_MODEL

# === CLASSIFICATION-SPECIFIC INSTRUCTION (Option 2 - Recommended) ===
# This is DIFFERENT from RAG instruction - primes E5 for classification task
CLASSIFICATION_INSTRUCTION = (
    "Determine if the user wants to know the PHYSICAL LOCATION "
    "(address/ঠিকানা) of a Bangladesh diplomatic mission "
    "(consulate/কনস্যুলেট, embassy/দূতাবাস, mission/মিশন) "
    "in a FOREIGN COUNTRY for obtaining overseas NID or voter services. "
    "Focus: Is this asking 'WHERE is the consulate?' "
    "NOT 'HOW to register?' or 'WHAT documents needed?'"
)


def print_header(text):
    """Print formatted header"""
    print()
    print("="*70)
    print(text.center(70))
    print("="*70)
    print()


def generate_classification_embeddings(model, questions):
    """
    Generate embeddings using classification-specific instruction

    This uses the SAME E5 model as RAG but with DIFFERENT instruction
    to prime it for binary classification instead of retrieval
    """
    print(f"Generating embeddings for {len(questions)} questions...")
    print(f"Using E5 model with classification instruction")

    prefix = f"Instruct: {CLASSIFICATION_INSTRUCTION}\nQuery: "
    formatted_questions = [f"{prefix}{q}" for q in questions]

    embeddings = model.encode(
        formatted_questions,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
        batch_size=32
    )

    print(f"[+] Generated embeddings: shape={embeddings.shape}")
    return embeddings


def train_classifier():
    """Main training function"""

    print_header("CONSULATE ADDRESS QUERY BINARY CLASSIFIER")
    print("Task: Classify if query asks for consulate ADDRESS/LOCATION")
    print("Model: Logistic Regression + E5 Embeddings")
    print()

    # ============================================================
    # STEP 1: Load E5 Model (GPU with CPU fallback)
    # ============================================================
    print("STEP 1: Loading E5 model...")
    import torch
    from sentence_transformers import SentenceTransformer
    
    # Select device: CUDA -> MPS -> CPU
    if torch.cuda.is_available():
        device = 'cuda'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    
    print(f"   Device: {device}")
    
    try:
        model = SentenceTransformer(DEFAULT_EMBEDDING_MODEL, device=device)
        print(f"[+] Model loaded successfully on {device.upper()}")
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if device == 'cuda' and 'out of memory' in str(e).lower():
            print(f"[!] CUDA OOM, falling back to CPU...")
            torch.cuda.empty_cache()
            model = SentenceTransformer(DEFAULT_EMBEDDING_MODEL, device='cpu')
            print("[+] Model loaded successfully on CPU (fallback)")
        else:
            print(f"[-] ERROR loading model: {e}")
            sys.exit(1)
    except Exception as e:
        print(f"[-] ERROR loading model: {e}")
        sys.exit(1)

    # ============================================================
    # STEP 2: Load Training Data
    # ============================================================
    print()
    print("STEP 2: Loading training data...")
    training_data_path = ROOT_DIR / "full_dataset" / "training_data" / "consulate_address_query_train.csv"

    try:
        df = pd.read_csv(training_data_path, encoding='utf-8')
        print(f"[+] Loaded {len(df)} training examples")
    except FileNotFoundError:
        print(f"[-] ERROR: Training data not found at {training_data_path}")
        print(f"Please run: python generate_consulate_training_data.py")
        sys.exit(1)

    # Check data
    label_counts = df['label'].value_counts()
    print(f"  - Label 1 (address queries): {label_counts.get(1, 0)}")
    print(f"  - Label 0 (other queries): {label_counts.get(0, 0)}")

    if len(df) < 20:
        print("[-] ERROR: Not enough training data (need at least 20 examples)")
        sys.exit(1)

    # ============================================================
    # STEP 3: Generate Embeddings
    # ============================================================
    print()
    print("STEP 3: Generating embeddings...")
    embeddings = generate_classification_embeddings(model, df['question'].tolist())
    labels = df['label'].values

    # ============================================================
    # STEP 4: Train Classifier with Cross-Validation
    # ============================================================
    print()
    print("STEP 4: Training logistic regression classifier...")

    clf = LogisticRegression(
        max_iter=1000,
        class_weight='balanced',  # Handle any class imbalance
        random_state=42,
        solver='lbfgs'
    )

    # 5-Fold Cross-Validation
    print("Running 5-fold cross-validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Get F1 scores
    f1_scores = cross_val_score(clf, embeddings, labels, cv=cv, scoring='f1')
    precision_scores = cross_val_score(clf, embeddings, labels, cv=cv, scoring='precision')
    recall_scores = cross_val_score(clf, embeddings, labels, cv=cv, scoring='recall')

    print()
    print("Cross-Validation Results:")
    print(f"  F1 Scores:        {[f'{s:.3f}' for s in f1_scores]}")
    print(f"  Mean F1:          {f1_scores.mean():.3f} (+/- {f1_scores.std():.3f})")
    print(f"  Mean Precision:   {precision_scores.mean():.3f} (+/- {precision_scores.std():.3f})")
    print(f"  Mean Recall:      {recall_scores.mean():.3f} (+/- {recall_scores.std():.3f})")

    if f1_scores.mean() < 0.7:
        print()
        print("[!] WARNING: F1 score below 0.7 - consider adding more training data")

    # ============================================================
    # STEP 5: Train on Full Dataset
    # ============================================================
    print()
    print("STEP 5: Training on full dataset...")
    clf.fit(embeddings, labels)
    print("[+] Training complete")

    # ============================================================
    # STEP 6: Find Optimal Threshold
    # ============================================================
    print()
    print("STEP 6: Finding optimal classification threshold...")

    # Get probability predictions
    probs = clf.predict_proba(embeddings)[:, 1]

    # Precision-Recall curve
    precision, recall, thresholds = precision_recall_curve(labels, probs)

    # Calculate F1 scores for all thresholds
    f1_scores_threshold = 2 * (precision * recall) / (precision + recall + 1e-10)

    # Find optimal threshold (max F1)
    optimal_idx = np.argmax(f1_scores_threshold)
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5

    print(f"[+] Optimal threshold: {optimal_threshold:.3f}")
    print(f"  Precision: {precision[optimal_idx]:.3f}")
    print(f"  Recall:    {recall[optimal_idx]:.3f}")
    print(f"  F1 Score:  {f1_scores_threshold[optimal_idx]:.3f}")

    # ============================================================
    # STEP 7: Evaluation on Training Set
    # ============================================================
    print()
    print("STEP 7: Evaluation on training set...")

    preds = (probs >= optimal_threshold).astype(int)

    print()
    print("Classification Report:")
    print(classification_report(
        labels,
        preds,
        target_names=['Not Address Query (0)', 'Address Query (1)'],
        digits=3
    ))

    print("Confusion Matrix:")
    cm = confusion_matrix(labels, preds)
    print(f"                 Predicted 0  Predicted 1")
    print(f"Actual 0 (other)     {cm[0][0]:5d}        {cm[0][1]:5d}")
    print(f"Actual 1 (address)   {cm[1][0]:5d}        {cm[1][1]:5d}")

    # ============================================================
    # STEP 8: Save Model and Config
    # ============================================================
    print()
    print("STEP 8: Saving model and configuration...")

    # Save trained classifier
    model_dir = ROOT_DIR / "full_dataset" / "models" / "consulate"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = model_dir / "consulate_classifier.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(clf, f)
    print(f"[+] Model saved: {model_path}")

    # Save threshold and metadata
    threshold_config = {
        "threshold": float(optimal_threshold),
        "precision": float(precision[optimal_idx]),
        "recall": float(recall[optimal_idx]),
        "f1": float(f1_scores_threshold[optimal_idx]),
        "mean_cv_f1": float(f1_scores.mean()),
        "std_cv_f1": float(f1_scores.std()),
        "mean_cv_precision": float(precision_scores.mean()),
        "mean_cv_recall": float(recall_scores.mean()),
        "training_samples": len(df),
        "instruction": CLASSIFICATION_INSTRUCTION
    }

    config_path = model_dir / "consulate_classifier_threshold.json"
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(threshold_config, f, indent=2, ensure_ascii=False)
    print(f"[+] Config saved: {config_path}")

    # ============================================================
    # FINAL SUMMARY
    # ============================================================
    print_header("TRAINING COMPLETE!")

    print("Model Summary:")
    print(f"  Training samples: {len(df)}")
    print(f"  Cross-val F1:     {f1_scores.mean():.3f} (+/- {f1_scores.std():.3f})")
    print(f"  Optimal threshold: {optimal_threshold:.3f}")
    print(f"  Final F1 score:   {f1_scores_threshold[optimal_idx]:.3f}")
    print()
    print("Files created:")
    print(f"  - {model_path}")
    print(f"  - {config_path}")
    print()
    print("Next steps:")
    print("  1. Integrate into e5_main.py")
    print("  2. Test with: 'আমি কাতার থাকি। ভোটার নিবন্ধনের জন্য ঠিকানা প্রয়োজন'")
    print()


if __name__ == "__main__":
    try:
        train_classifier()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n[-] FATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
