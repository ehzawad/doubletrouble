# -*- coding: utf-8 -*-
"""
Domain Classifier Training Script

Trains the binary domain classifier (in-domain vs out-of-domain)
using two-branch architecture (E5 embedding + domain keywords).

Usage:
    python e5/training/train_domain_classifier.py [--epochs 50] [--batch-size 64] [--force]
"""

import argparse
import json
import logging
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from bnunicodenormalizer import Normalizer

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from e5.inference.domain_classifier import DomainClassifier, DomainPatternExtractor
from e5.utils.model_cache import get_shared_embedding_model
from e5.dual_signal_config import E5PrefixConfig, DEFAULT_EMBEDDING_MODEL

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Text preprocessing (matches e5_main.py)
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


def preprocess_question(question: str) -> str:
    """Full preprocessing pipeline matching e5_main.py"""
    return normalized_text(clean_text(str(question)))


def compute_fingerprint(cache_inputs, cache_extra=None) -> str:
    """Compute SHA256 fingerprint for cache validation"""
    import hashlib

    file_stats = {}
    for file_path in cache_inputs:
        if isinstance(file_path, (str, Path)):
            p = Path(file_path)
            if p.exists():
                file_stats[str(p)] = {
                    'size': p.stat().st_size,
                    'mtime': p.stat().st_mtime
                }

    data_dict = {
        'files': file_stats,
        'extra': cache_extra or {}
    }

    data_str = json.dumps(data_dict, sort_keys=True)
    return hashlib.sha256(data_str.encode()).hexdigest()[:16]


class DomainDataset(Dataset):
    """Dataset for domain classification"""

    def __init__(self, embeddings: np.ndarray, patterns: np.ndarray, labels: np.ndarray):
        self.embeddings = embeddings
        self.patterns = patterns
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.embeddings[idx]),
            torch.FloatTensor(self.patterns[idx]),
            torch.FloatTensor([self.labels[idx]])
        )


class DomainClassifierTrainer:
    """Trainer for the binary domain classifier"""

    def __init__(
        self,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        learning_rate: float = 0.001,
        weight_decay: float = 0.01,
        dropout: float = 0.3,
    ):
        self.embedding_model_name = embedding_model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.dropout = dropout

        self.embedding_model = None
        self.pattern_extractor = None
        self.device = None

    def load_data(self, train_csv: Path) -> pd.DataFrame:
        """Load and preprocess training data"""
        logger.info(f"Loading training data from {train_csv}")

        if not train_csv.exists():
            raise FileNotFoundError(
                f"Training data not found: {train_csv}\n"
                "Run: python scripts/prepare_domain_dataset.py"
            )

        df = pd.read_csv(train_csv, encoding='utf-8')

        if not {'question', 'label'}.issubset(df.columns):
            raise ValueError("Training CSV must have 'question' and 'label' columns")

        # Preprocess questions
        logger.info("  Preprocessing questions...")
        df['question'] = df['question'].apply(preprocess_question)

        # Remove empty questions
        df = df[df['question'].str.len() > 0].reset_index(drop=True)

        # Summary
        in_domain = (df['label'] == 1).sum()
        out_domain = (df['label'] == 0).sum()
        logger.info(f"  Total samples: {len(df)}")
        logger.info(f"    In-domain (1): {in_domain} ({100*in_domain/len(df):.1f}%)")
        logger.info(f"    Out-of-domain (0): {out_domain} ({100*out_domain/len(df):.1f}%)")

        return df

    def generate_embeddings(
        self,
        questions: List[str],
        batch_size: int = 128
    ) -> np.ndarray:
        """Generate E5 embeddings for questions"""
        logger.info("Generating embeddings...")

        # Device selection
        if torch.cuda.is_available():
            self.device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = 'mps'
        else:
            self.device = 'cpu'

        logger.info(f"  Device: {self.device}")

        # Load model
        from sentence_transformers import SentenceTransformer
        self.embedding_model = SentenceTransformer(
            self.embedding_model_name,
            device=self.device
        )

        # Generate embeddings
        embeddings = self.embedding_model.encode(
            questions,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=batch_size
        )

        logger.info(f"  Embeddings shape: {embeddings.shape}")
        return embeddings

    def generate_patterns(self, questions: List[str]) -> np.ndarray:
        """Generate domain keyword pattern features"""
        logger.info("Generating pattern features...")

        if self.pattern_extractor is None:
            self.pattern_extractor = DomainPatternExtractor()

        patterns = self.pattern_extractor.extract_batch(questions)
        logger.info(f"  Patterns shape: {patterns.shape}")
        return patterns

    def train(
        self,
        df: pd.DataFrame,
        epochs: int = 50,
        batch_size: int = 64,
        patience: int = 10,
        val_split: float = 0.1,
    ) -> Tuple[DomainClassifier, Dict]:
        """
        Train the domain classifier

        Args:
            df: DataFrame with 'question' and 'label' columns
            epochs: Maximum training epochs
            batch_size: Batch size
            patience: Early stopping patience
            val_split: Validation split ratio

        Returns:
            Tuple of (trained model, training metrics)
        """
        questions = df['question'].tolist()
        labels = df['label'].values

        # Generate features
        embeddings = self.generate_embeddings(questions)
        patterns = self.generate_patterns(questions)

        # Split data
        logger.info(f"Splitting data (val_split={val_split})...")
        (
            train_emb, val_emb,
            train_pat, val_pat,
            train_labels, val_labels
        ) = train_test_split(
            embeddings, patterns, labels,
            test_size=val_split,
            random_state=42,
            stratify=labels
        )

        logger.info(f"  Train: {len(train_labels)} samples")
        logger.info(f"  Val: {len(val_labels)} samples")

        # Create datasets
        train_dataset = DomainDataset(train_emb, train_pat, train_labels)
        val_dataset = DomainDataset(val_emb, val_pat, val_labels)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # Initialize model
        embedding_dim = embeddings.shape[1]
        pattern_dim = patterns.shape[1]

        model = DomainClassifier(
            embedding_dim=embedding_dim,
            pattern_dim=pattern_dim,
            dropout=self.dropout
        )
        model.to(self.device)

        # Loss and optimizer
        # Use pos_weight to handle class imbalance
        pos_count = (labels == 1).sum()
        neg_count = (labels == 0).sum()
        pos_weight = torch.tensor([neg_count / pos_count]).to(self.device)
        logger.info(f"  Class weight (pos_weight): {pos_weight.item():.3f}")

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5
        )

        # Training loop
        best_val_acc = 0.0
        best_model_state = None
        patience_counter = 0
        history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}

        logger.info("\n" + "=" * 60)
        logger.info("TRAINING")
        logger.info("=" * 60)

        for epoch in range(epochs):
            # Train
            model.train()
            train_loss = 0.0

            for emb, pat, labels_batch in train_loader:
                emb = emb.to(self.device)
                pat = pat.to(self.device)
                labels_batch = labels_batch.to(self.device)

                optimizer.zero_grad()
                outputs = model(emb, pat)
                loss = criterion(outputs, labels_batch)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            train_loss /= len(train_loader)

            # Validate
            model.eval()
            val_loss = 0.0
            all_preds = []
            all_labels = []
            all_probs = []

            with torch.no_grad():
                for emb, pat, labels_batch in val_loader:
                    emb = emb.to(self.device)
                    pat = pat.to(self.device)
                    labels_batch = labels_batch.to(self.device)

                    outputs = model(emb, pat)
                    loss = criterion(outputs, labels_batch)
                    val_loss += loss.item()

                    probs = torch.sigmoid(outputs).squeeze(-1)
                    preds = (probs >= 0.5).float()

                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels_batch.squeeze(-1).cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())

            val_loss /= len(val_loader)

            # Metrics
            val_acc = accuracy_score(all_labels, all_preds)
            val_f1 = f1_score(all_labels, all_preds)
            val_precision = precision_score(all_labels, all_preds)
            val_recall = recall_score(all_labels, all_preds)

            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            history['val_f1'].append(val_f1)

            # Update scheduler
            scheduler.step(val_acc)

            # Logging
            logger.info(
                f"Epoch {epoch+1:3d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f} | "
                f"Val F1: {val_f1:.4f}"
            )

            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = model.state_dict().copy()
                patience_counter = 0
                logger.info(f"  [NEW BEST] Val Acc: {best_val_acc:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"\nEarly stopping at epoch {epoch+1}")
                    break

        # Load best model
        model.load_state_dict(best_model_state)

        # Final evaluation
        logger.info("\n" + "=" * 60)
        logger.info("FINAL EVALUATION")
        logger.info("=" * 60)

        model.eval()
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for emb, pat, labels_batch in val_loader:
                emb = emb.to(self.device)
                pat = pat.to(self.device)

                outputs = model(emb, pat)
                probs = torch.sigmoid(outputs).squeeze(-1)
                preds = (probs >= 0.5).float()

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels_batch.squeeze(-1).numpy())
                all_probs.extend(probs.cpu().numpy())

        # Final metrics
        final_acc = accuracy_score(all_labels, all_preds)
        final_precision = precision_score(all_labels, all_preds)
        final_recall = recall_score(all_labels, all_preds)
        final_f1 = f1_score(all_labels, all_preds)
        final_auc = roc_auc_score(all_labels, all_probs)

        logger.info(f"Accuracy:  {final_acc:.4f}")
        logger.info(f"Precision: {final_precision:.4f}")
        logger.info(f"Recall:    {final_recall:.4f}")
        logger.info(f"F1 Score:  {final_f1:.4f}")
        logger.info(f"AUC-ROC:   {final_auc:.4f}")

        logger.info("\nClassification Report:")
        logger.info(classification_report(
            all_labels, all_preds,
            target_names=['Out-of-Domain', 'In-Domain']
        ))

        # Find optimal threshold
        logger.info("\nFinding optimal threshold...")
        best_threshold = 0.5
        best_threshold_f1 = final_f1

        for thresh in np.arange(0.3, 0.8, 0.05):
            preds_at_thresh = [1 if p >= thresh else 0 for p in all_probs]
            f1_at_thresh = f1_score(all_labels, preds_at_thresh)
            precision_at_thresh = precision_score(all_labels, preds_at_thresh)

            if f1_at_thresh > best_threshold_f1:
                best_threshold = thresh
                best_threshold_f1 = f1_at_thresh

            logger.info(f"  Threshold {thresh:.2f}: F1={f1_at_thresh:.4f}, Precision={precision_at_thresh:.4f}")

        logger.info(f"\nOptimal threshold: {best_threshold:.2f} (F1={best_threshold_f1:.4f})")

        metrics = {
            'best_val_acc': best_val_acc,
            'final_acc': final_acc,
            'final_precision': final_precision,
            'final_recall': final_recall,
            'final_f1': final_f1,
            'final_auc': final_auc,
            'optimal_threshold': best_threshold,
            'epochs_trained': epoch + 1,
            'embedding_dim': embedding_dim,
            'pattern_dim': pattern_dim,
        }

        return model, metrics

    def save_model(
        self,
        model: DomainClassifier,
        metrics: Dict,
        output_dir: Path,
        fingerprint: Optional[str] = None
    ):
        """Save trained model and metadata"""
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save model
        model_path = output_dir / "domain_classifier.pth"
        torch.save(model.state_dict(), model_path)
        logger.info(f"Model saved to: {model_path}")

        # Save metadata
        metadata = {
            'model': self.embedding_model_name,
            'embedding_dim': metrics['embedding_dim'],
            'pattern_dim': metrics['pattern_dim'],
            'dropout': self.dropout,
            'threshold': metrics['optimal_threshold'],
            'metrics': {
                'accuracy': metrics['final_acc'],
                'precision': metrics['final_precision'],
                'recall': metrics['final_recall'],
                'f1': metrics['final_f1'],
                'auc_roc': metrics['final_auc'],
            },
            'epochs_trained': metrics['epochs_trained'],
            'created_at': datetime.now().isoformat(),
            'fingerprint': fingerprint,
            **E5PrefixConfig.get_metadata()
        }

        metadata_path = output_dir / "domain_classifier_metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        logger.info(f"Metadata saved to: {metadata_path}")


def train_domain_classifier(
    epochs: int = 50,
    batch_size: int = 64,
    patience: int = 10,
    force: bool = False
) -> Dict:
    """
    Main training function

    Args:
        epochs: Maximum training epochs
        batch_size: Batch size
        patience: Early stopping patience
        force: Force retrain even if cache is valid

    Returns:
        Training metrics
    """
    print("=" * 70)
    print("DOMAIN CLASSIFIER TRAINING")
    print("=" * 70)

    project_root = Path(__file__).parent.parent.parent
    train_csv = project_root / "full_dataset" / "training_data" / "domain_classifier_train.csv"
    keywords_json = project_root / "full_dataset" / "features" / "domain_keywords.json"
    output_dir = project_root / "full_dataset" / "models" / "domain"

    # Check cache
    metadata_path = output_dir / "domain_classifier_metadata.json"
    cache_inputs = [train_csv, keywords_json]
    fingerprint = compute_fingerprint(cache_inputs)

    if not force and metadata_path.exists():
        try:
            with metadata_path.open('r', encoding='utf-8') as f:
                existing = json.load(f)

            model_path = output_dir / "domain_classifier.pth"
            if existing.get('fingerprint') == fingerprint and model_path.exists():
                print("No changes detected; reusing cached model. Use --force to retrain.")
                return existing.get('metrics', {})
        except (json.JSONDecodeError, KeyError):
            pass

    # Train
    trainer = DomainClassifierTrainer()
    df = trainer.load_data(train_csv)
    model, metrics = trainer.train(
        df,
        epochs=epochs,
        batch_size=batch_size,
        patience=patience
    )

    # Save
    trainer.save_model(model, metrics, output_dir, fingerprint=fingerprint)

    print("\n" + "=" * 70)
    print("[OK] DOMAIN CLASSIFIER TRAINING COMPLETE")
    print("=" * 70)
    print(f"\nModel saved to: {output_dir}")
    print(f"\nMetrics:")
    print(f"  Accuracy:  {metrics['final_acc']:.4f}")
    print(f"  Precision: {metrics['final_precision']:.4f}")
    print(f"  Recall:    {metrics['final_recall']:.4f}")
    print(f"  F1 Score:  {metrics['final_f1']:.4f}")
    print(f"  Threshold: {metrics['optimal_threshold']:.2f}")

    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train the binary domain classifier'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Maximum training epochs (default: 50)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=64,
        help='Batch size (default: 64)'
    )
    parser.add_argument(
        '--patience',
        type=int,
        default=10,
        help='Early stopping patience (default: 10)'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force retrain even if cache is valid'
    )

    args = parser.parse_args()

    train_domain_classifier(
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        force=args.force
    )
