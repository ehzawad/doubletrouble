# -*- coding: utf-8 -*-
"""
Unified Tag Classifier Training for E5 Integration

Trains one model that takes question embeddings plus per-tag n-gram features
to predict across all 408 tags in full_dataset.
"""

import argparse
import json
import os
import logging
import time
import re
from pathlib import Path
from datetime import datetime
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from bnunicodenormalizer import Normalizer

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from e5.dataset_validation import (
    DatasetValidationError,
    validate_question_tag_csv,
)
from e5.utils.model_cache import get_shared_embedding_model
from e5.dual_signal_config import E5PrefixConfig, DEFAULT_EMBEDDING_MODEL
from e5.inference import UnifiedTagClassifier

# E5 RAG System preprocessing (from e5_main.py)
bnorm = Normalizer(allow_english=True)
cleaning_pattern = re.compile(r"[-=+,#/\:^.@*\"※~ㆍ!』'|\(\)\[\]`'…》\"\"\'·।?]")

def normalized_text(sentence):
    """Normalize Bengali text"""
    normalized_txt = []
    words = sentence.split(" ")
    for word in words:
        result = bnorm(word)
        # Handle None values by using original word
        normalized_word = result["normalized"] if result["normalized"] is not None else word
        normalized_txt.append(normalized_word)
    return " ".join(normalized_txt)

def clean_text(sentence: str) -> str:
    """Remove punctuation and lowercase"""
    sentence = cleaning_pattern.sub("", sentence)
    return " ".join(sentence.split()).lower()

# Fingerprint function - uses CONTENT-BASED hashing for consistency with preflight_check.py
# NOTE: mtime-based hashing is unreliable because git operations change mtime without changing content
def compute_fingerprint(cache_inputs, cache_extra=None):
    """Compute SHA256 fingerprint based on file CONTENT and metadata"""
    import hashlib
    
    hasher = hashlib.sha256()
    
    # Hash file contents (not mtime - git changes mtime on checkout/revert)
    for file_path in cache_inputs:
        if isinstance(file_path, (str, Path)):
            p = Path(file_path)
            if p.exists():
                # Hash content in chunks for memory efficiency
                with open(p, 'rb') as f:
                    for chunk in iter(lambda: f.read(65536), b''):
                        hasher.update(chunk)
    
    # Include extra metadata
    if cache_extra:
        hasher.update(str(cache_extra).encode('utf-8'))
    
    return hasher.hexdigest()[:16]

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TagDataset(Dataset):
    """Dataset for unified tag classification"""

    def __init__(self, embeddings, patterns, labels):
        self.embeddings = embeddings
        self.patterns = patterns
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.embeddings[idx]),
            torch.FloatTensor(self.patterns[idx]),
            torch.LongTensor([self.labels[idx]])[0]
        )


class UnifiedTagClassifierTrainer:
    """Trainer for the unified classifier (no eval split)"""

    def __init__(self, embedding_model=DEFAULT_EMBEDDING_MODEL, ngram_mode='manual'):
        self.embedding_model_name = embedding_model
        self.ngram_mode = ngram_mode
        self.embedding_model = None
        self.device = None
        self.tag_encoder = LabelEncoder()  # For all unique tags in dataset

    @staticmethod
    def _preview_ngrams(ngrams, limit=5):
        """Return a compact, human-readable snapshot of a set of n-grams"""
        if not ngrams:
            return "none"

        sorted_items = sorted(ngrams)
        if len(sorted_items) <= limit:
            return '; '.join(sorted_items)

        remaining = len(sorted_items) - limit
        return '; '.join(sorted_items[:limit]) + f"; ... (+{remaining} more)"

    def load_data(self):
        """Load training data (no eval split for full_dataset)"""
        logger.info("Loading training data...")

        # Paths - ONE file, no symlinks
        project_root = Path(__file__).parent.parent.parent
        
        # Load training data from THE ONE FILE
        train_file = project_root / "full_dataset" / "question_tag.csv"
        try:
            validation, df_train = validate_question_tag_csv(
                train_file, return_df=True
            )
        except DatasetValidationError as exc:
            raise RuntimeError(
                f"Training CSV failed validation: {exc}\n"
                "Fix malformed rows (typically missing quotes in the answer column) before training."
            ) from exc

        logger.info(f"  Train: {validation.num_rows} questions (tags: {validation.num_tags})")

        # Apply e5_main.py preprocessing: normalized_text(clean_text(question))
        logger.info("  Applying e5_main.py preprocessing (clean_text + normalized_text)...")
        df_train['question'] = df_train['question'].apply(
            lambda q: normalized_text(clean_text(str(q)))
        )
        logger.info("  [OK] Preprocessing complete")

        # Show tag distribution (top tags)
        logger.info(f"\n  Top 10 tags (train):")
        tag_counts = df_train['tag'].value_counts()
        for tag, count in tag_counts.head(10).items():
            logger.info(f"    {tag:50s}: {count:4d}")

        return df_train

    def load_ngram_features(self, active_ngram_file=None):
        """
        Load n-gram features from JSON file

        Args:
            active_ngram_file: 'manual' or 'auto' (default: uses self.ngram_mode)

        Returns:
            Tuple of (tag_patterns, tags_sorted)
        """
        if active_ngram_file is None:
            active_ngram_file = self.ngram_mode

        project_root = Path(__file__).parent.parent.parent
        features_dir = project_root / "full_dataset" / "features"
        if not features_dir.exists():
            raise FileNotFoundError(f"Features directory missing: {features_dir}")

        ngram_file = f"{active_ngram_file}_ngrams.json"
        features_path = features_dir / ngram_file

        logger.info(f"Loading n-gram features from: {features_path}")

        if not features_path.exists():
            raise FileNotFoundError(
                f"\nN-gram features file not found: {features_path}\n"
                f"Please run: python e5/featurizer/generate_features.py --top-k 20 [--auto-clean]\n"
                f"and ensure the JSON files exist under full_dataset/features/."
            )

        with open(features_path, 'r', encoding='utf-8') as f:
            features = json.load(f)

        # Convert to tag_patterns dict for fast lookup
        tag_patterns = {}
        for tag_name, tag_data in features["tags"].items():
            tag_patterns[tag_name] = {
                "unigrams": set(item["ngram"] for item in tag_data.get("unigrams", [])),
                "bigrams": set(item["ngram"] for item in tag_data.get("bigrams", [])),
                "trigrams": set(item["ngram"] for item in tag_data["trigrams"]),
                "fourgrams": set(item["ngram"] for item in tag_data["fourgrams"]),
                "fivegrams": set(item["ngram"] for item in tag_data.get("fivegrams", []))
            }

        tags_sorted = sorted(tag_patterns.keys())

        logger.info(f"  Loaded features for {len(tags_sorted)} tags")
        logger.info(f"  Pattern dimension: {len(tags_sorted) * 5} (5 types × {len(tags_sorted)} tags)")

        # Show sample unique n-grams per tag
        for tag in tags_sorted[:3]:
            unigram_set = tag_patterns[tag]['unigrams']
            bigram_set = tag_patterns[tag]['bigrams']
            trigram_set = tag_patterns[tag]['trigrams']
            fourgram_set = tag_patterns[tag]['fourgrams']
            fivegram_set = tag_patterns[tag]['fivegrams']
            logger.info(
                f"    {tag}: {len(unigram_set)} unique unigrams "
                f"| sample: {self._preview_ngrams(unigram_set)}"
            )
            logger.info(
                f"           {len(bigram_set)} unique bigrams "
                f"| sample: {self._preview_ngrams(bigram_set)}"
            )
            logger.info(
                f"           {len(trigram_set)} unique trigrams "
                f"| sample: {self._preview_ngrams(trigram_set)}"
            )
            logger.info(
                f"           {len(fourgram_set)} unique 4-grams "
                f"| sample: {self._preview_ngrams(fourgram_set)}"
            )
            logger.info(
                f"           {len(fivegram_set)} unique 5-grams "
                f"| sample: {self._preview_ngrams(fivegram_set)}"
            )

        return tag_patterns, tags_sorted

    def extract_ngram_words(self, text, n):
        """
        Extract word-based n-grams (not character n-grams)

        Args:
            text: Input text
            n: N-gram size

        Returns:
            Set of n-grams
        """
        words = text.split()
        if len(words) < n:
            return set()
        return {' '.join(words[i:i+n]) for i in range(len(words) - n + 1)}

    def compute_pattern_features(self, questions, tag_patterns, tags_sorted):
        """
        Compute per-tag n-gram matching features

        Args:
            questions: List of question strings
            tag_patterns: Dict mapping tag -> {unigrams: set, bigrams: set, trigrams: set, fourgrams: set, fivegrams: set}
            tags_sorted: Sorted list of tag names

        Returns:
            features_array of shape (n_questions, 5 * num_tags) where num_tags = len(tags_sorted)
        """
        logger.info(f"Computing per-tag n-gram matching features ({len(tags_sorted) * 5}-dim)...")

        features = []
        for idx, question in enumerate(tqdm(questions, desc="Extracting patterns", disable=False)):
            # Extract n-grams from question
            q_unigrams = self.extract_ngram_words(question, 1)
            q_bigrams = self.extract_ngram_words(question, 2)
            q_trigrams = self.extract_ngram_words(question, 3)
            q_fourgrams = self.extract_ngram_words(question, 4)
            q_fivegrams = self.extract_ngram_words(question, 5)

            # Match against each tag's n-grams
            feature_vec = []
            sample_unigram_matches = set()
            sample_bigram_matches = set()
            sample_trigram_matches = set()
            sample_fourgram_matches = set()
            sample_fivegram_matches = set()

            for tag in tags_sorted:
                # Count matches
                unigram_overlap = q_unigrams & tag_patterns[tag]["unigrams"]
                bigram_overlap = q_bigrams & tag_patterns[tag]["bigrams"]
                trigram_overlap = q_trigrams & tag_patterns[tag]["trigrams"]
                fourgram_overlap = q_fourgrams & tag_patterns[tag]["fourgrams"]
                fivegram_overlap = q_fivegrams & tag_patterns[tag]["fivegrams"]

                unigram_matches = len(unigram_overlap)
                bigram_matches = len(bigram_overlap)
                trigram_matches = len(trigram_overlap)
                fourgram_matches = len(fourgram_overlap)
                fivegram_matches = len(fivegram_overlap)
                feature_vec.extend([unigram_matches, bigram_matches, trigram_matches, fourgram_matches, fivegram_matches])

                if idx < 3:
                    sample_unigram_matches |= unigram_overlap
                    sample_bigram_matches |= bigram_overlap
                    sample_trigram_matches |= trigram_overlap
                    sample_fourgram_matches |= fourgram_overlap
                    sample_fivegram_matches |= fivegram_overlap

            features.append(feature_vec)

            if idx < 3:
                logger.info(f"\n  Sample [{idx}] Question: {question[:70]}...")
                logger.info(
                    f"           Unique question unigrams ({len(q_unigrams)}): "
                    f"{self._preview_ngrams(q_unigrams)}"
                )
                logger.info(
                    f"           Unique question bigrams ({len(q_bigrams)}): "
                    f"{self._preview_ngrams(q_bigrams)}"
                )
                logger.info(
                    f"           Unique question trigrams ({len(q_trigrams)}): "
                    f"{self._preview_ngrams(q_trigrams)}"
                )
                logger.info(
                    f"           Unique question 4-grams ({len(q_fourgrams)}): "
                    f"{self._preview_ngrams(q_fourgrams)}"
                )
                logger.info(
                    f"           Unique question 5-grams ({len(q_fivegrams)}): "
                    f"{self._preview_ngrams(q_fivegrams)}"
                )
                logger.info(
                    f"           Matched feature unigrams ({len(sample_unigram_matches)}): "
                    f"{self._preview_ngrams(sample_unigram_matches)}"
                )
                logger.info(
                    f"           Matched feature bigrams ({len(sample_bigram_matches)}): "
                    f"{self._preview_ngrams(sample_bigram_matches)}"
                )
                logger.info(
                    f"           Matched feature trigrams ({len(sample_trigram_matches)}): "
                    f"{self._preview_ngrams(sample_trigram_matches)}"
                )
                logger.info(
                    f"           Matched feature 4-grams ({len(sample_fourgram_matches)}): "
                    f"{self._preview_ngrams(sample_fourgram_matches)}"
                )
                logger.info(
                    f"           Matched feature 5-grams ({len(sample_fivegram_matches)}): "
                    f"{self._preview_ngrams(sample_fivegram_matches)}"
                )

        features_array = np.array(features, dtype=np.float32)

        # Normalize
        mean = features_array.mean(axis=0, keepdims=True)
        std = features_array.std(axis=0, keepdims=True) + 1e-7
        features_array = (features_array - mean) / std

        logger.info(f"  Pattern features shape: {features_array.shape}")
        logger.info(f"  Expected shape: (n_questions, {len(tags_sorted) * 5})")

        return features_array, mean, std

    def generate_embeddings(self, questions):
        """Generate sentence embeddings using shared model cache with E5-instruct prefixes"""
        logger.info("Generating embeddings using shared model cache...")
        logger.info(f"  E5 prefixes enabled: {E5PrefixConfig.USE_PREFIXES}")
        if E5PrefixConfig.USE_PREFIXES:
            logger.info(f"  Classifier query prefix: '{E5PrefixConfig.CLASSIFIER_QUERY_PREFIX}'")

        # Device selection: CUDA -> MPS -> CPU
        if torch.cuda.is_available():
            self.device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = 'mps'
        else:
            self.device = 'cpu'
        logger.info(f"  Device: {self.device}")

        # Load model from shared cache (avoids duplicate 1.2GB model)
        logger.info(f"  Loading shared embedding model: {self.embedding_model_name}")
        self.embedding_model = get_shared_embedding_model(self.embedding_model_name)

        # Apply E5-instruct prefix to questions
        questions_to_encode = E5PrefixConfig.format_classifier_queries_batch(questions)

        # Generate embeddings
        batch_size = 128 if self.device == 'cuda' else 32
        embeddings = self.embedding_model.encode(
            questions_to_encode,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=batch_size
        )

        logger.info(f"  Embeddings shape: {embeddings.shape}")
        return embeddings

    def generate_embeddings_incremental(self, df, cache_dir: Path):
        """
        Generate embeddings with caching - only embeds new/changed questions.
        
        Args:
            df: DataFrame with 'question' and 'tag' columns
            cache_dir: Directory to store cached embeddings
            
        Returns:
            Tuple of (embeddings array, CacheStats)
        """
        from e5.training.embedding_cache import (
            EmbeddingCache, EmbeddingCacheConfig, IncrementalEmbeddingUpdater, CacheStats
        )
        
        logger.info("Generating embeddings with caching (incremental mode)...")
        logger.info(f"  E5 prefixes enabled: {E5PrefixConfig.USE_PREFIXES}")
        if E5PrefixConfig.USE_PREFIXES:
            logger.info(f"  Classifier query prefix: '{E5PrefixConfig.CLASSIFIER_QUERY_PREFIX}'")
        
        # Device selection: CUDA -> MPS -> CPU
        if torch.cuda.is_available():
            self.device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = 'mps'
        else:
            self.device = 'cpu'
        logger.info(f"  Device: {self.device}")
        
        # Load model from shared cache
        logger.info(f"  Loading shared embedding model: {self.embedding_model_name}")
        self.embedding_model = get_shared_embedding_model(self.embedding_model_name)
        
        # Configure cache for classifier (separate from STS cache)
        cache_config = EmbeddingCacheConfig(
            cache_dir=cache_dir,
            embedding_model=self.embedding_model_name,
            embedding_dim=self.embedding_model.get_sentence_embedding_dimension(),
            normalize_embeddings=True,
        )
        cache = EmbeddingCache(cache_config)
        
        # Use classifier query prefix instead of STS passage prefix
        batch_size = 128 if self.device == 'cuda' else 32
        updater = IncrementalEmbeddingUpdater(
            cache=cache,
            embedding_model=self.embedding_model,
            batch_size=batch_size,
            prefix_fn=E5PrefixConfig.format_classifier_queries_batch,  # KEY: classifier uses query prefix
        )
        
        # Update cache (only embeds new/changed questions)
        stats = updater.update(df, question_col='question', tag_col='tag')
        
        logger.info(f"  Cache stats: {stats.cached_questions} cached, {stats.new_questions} new, {stats.deleted_questions} deleted")
        if stats.embedding_time_saved_estimate > 0:
            logger.info(f"  Estimated time saved: {stats.embedding_time_saved_estimate:.1f}s")
        
        # Get all embeddings in dataframe order
        embeddings = updater.get_final_embeddings(df)
        
        logger.info(f"  Embeddings shape: {embeddings.shape}")
        return embeddings, stats

    def train(self, df_train, epochs=100, batch_size=64, lr=0.001, patience=15, embedding_cache_dir=None):
        """
        Train unified tag classifier with early stopping

        Args:
            df_train: Training DataFrame
            epochs: Maximum number of epochs (default: 100)
            batch_size: Batch size (default: 64)
            lr: Learning rate (default: 0.001)
            patience: Early stopping patience - stop if no improvement for this many epochs (default: 15)
            embedding_cache_dir: Optional path for embedding cache (enables incremental embedding generation)
        """
        logger.info("\nTraining unified tag classifier...")
        logger.info(f"  Max epochs: {epochs}, Patience: {patience}")

        # Identify tags that cannot be stratified (fewer than 2 samples)
        tag_counts = df_train['tag'].value_counts()
        rare_tags = tag_counts[tag_counts < 2]
        if not rare_tags.empty:
            formatted = "; ".join(f"{tag} ({count})" for tag, count in rare_tags.items())
            logger.warning(
                "  Found %d tags with <2 samples; keeping them train-only to avoid stratified split failure: %s",
                len(rare_tags),
                formatted
            )

        # Encode tag labels
        tag_labels = self.tag_encoder.fit_transform(df_train['tag'].values)
        num_tags = len(self.tag_encoder.classes_)
        logger.info(f"  Number of tag classes: {num_tags}")

        # Load n-gram features
        tag_patterns, tags_sorted = self.load_ngram_features()

        # Store as instance variables for reuse
        self.tag_patterns = tag_patterns
        self.tags_sorted = tags_sorted

        # Validate that loaded tags match training data
        training_tags = set(df_train['tag'].unique())
        loaded_tags = set(tags_sorted)
        missing_in_json = training_tags - loaded_tags
        if missing_in_json:
            raise ValueError(
                f"\n{len(missing_in_json)} tags in training data not found in n-gram features JSON:\n"
                f"{sorted(missing_in_json)}\n"
                f"Please regenerate features (e.g., python e5/featurizer/generate_features.py) and ensure they're stored in full_dataset/features/."
            )

        # Generate embeddings (with caching if cache_dir provided)
        if embedding_cache_dir is not None:
            embeddings, cache_stats = self.generate_embeddings_incremental(df_train, Path(embedding_cache_dir))
            logger.info(f"  Embedding cache: {cache_stats.cached_questions} reused, {cache_stats.new_questions} new")
        else:
            embeddings = self.generate_embeddings(df_train['question'].tolist())
        patterns, self.pattern_mean, self.pattern_std = self.compute_pattern_features(
            df_train['question'].tolist(), tag_patterns, tags_sorted
        )

        # Split data, ensuring singleton classes remain in the training fold
        rare_mask = df_train['tag'].isin(rare_tags.index) if not rare_tags.empty else None
        # Train/val split (stratified by tag to ensure balanced representation)
        if rare_mask is not None and rare_mask.any():
            rare_mask = rare_mask.to_numpy()
            keep_mask = ~rare_mask

            X_emb_core = embeddings[keep_mask]
            X_pat_core = patterns[keep_mask]
            y_core = tag_labels[keep_mask]

            X_emb_train, X_emb_val, X_pat_train, X_pat_val, y_train, y_val = train_test_split(
                X_emb_core, X_pat_core, y_core,
                test_size=0.2,
                random_state=42,
                stratify=y_core
            )

            # Add singleton-tag rows back into the training fold
            X_emb_train = np.concatenate([X_emb_train, embeddings[rare_mask]])
            X_pat_train = np.concatenate([X_pat_train, patterns[rare_mask]])
            y_train = np.concatenate([y_train, tag_labels[rare_mask]])
            logger.info(f"  Added {rare_mask.sum()} singleton samples across {len(rare_tags)} tags to training set only")
        else:
            X_emb_train, X_emb_val, X_pat_train, X_pat_val, y_train, y_val = train_test_split(
                embeddings, patterns, tag_labels,
                test_size=0.2,
                random_state=42,
                stratify=tag_labels
            )

        logger.info(f"  Train: {len(y_train)}, Val: {len(y_val)}")

        # Create datasets
        train_dataset = TagDataset(X_emb_train, X_pat_train, y_train)
        val_dataset = TagDataset(X_emb_val, X_pat_val, y_val)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # Model
        embedding_dim = embeddings.shape[1]
        pattern_dim = len(tags_sorted) * 5  # 5 features per tag (uni, bi, tri, four, five grams)
        logger.info(f"  Embedding dimension: {embedding_dim}")
        logger.info(f"  Pattern dimension: {pattern_dim}")

        model = UnifiedTagClassifier(
            embedding_dim=embedding_dim,
            pattern_dim=pattern_dim,
            num_tags=num_tags,
            dropout=0.5
        )
        model = model.to(self.device)

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"  Model parameters: {total_params:,} (trainable: {trainable_params:,})")

        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3
        )

        logger.info("\nTraining...")
        best_val_acc = 0.0
        best_val_loss = float('inf')
        patience_counter = 0
        best_epoch = 0

        for epoch in range(epochs):
            # Train
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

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
                _, predicted = outputs.max(1)
                train_total += labels_batch.size(0)
                train_correct += predicted.eq(labels_batch).sum().item()

            train_acc = 100.0 * train_correct / train_total

            # Validate
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for emb, pat, labels_batch in val_loader:
                    emb = emb.to(self.device)
                    pat = pat.to(self.device)
                    labels_batch = labels_batch.to(self.device)

                    outputs = model(emb, pat)
                    loss = criterion(outputs, labels_batch)

                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    val_total += labels_batch.size(0)
                    val_correct += predicted.eq(labels_batch).sum().item()

            val_acc = 100.0 * val_correct / val_total

            # Scheduler step
            scheduler.step(val_loss)

            # Calculate average losses
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)

            # Early stopping check (based on validation loss)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_val_acc = val_acc
                best_epoch = epoch + 1
                self.best_model_state = model.state_dict()
                patience_counter = 0
                logger.info(f"  Epoch {epoch+1:3d}/{epochs}: "
                           f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
                           f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}% <- NEW BEST")
            else:
                patience_counter += 1
                # Log progress every 5 epochs or when patience increases
                if (epoch + 1) % 5 == 0:
                    logger.info(f"  Epoch {epoch+1:3d}/{epochs}: "
                               f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
                               f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}% (patience: {patience_counter}/{patience})")

            # Early stopping
            if patience_counter >= patience:
                logger.info(f"\n  [WARN] Early stopping triggered at epoch {epoch + 1}")
                logger.info(f"  Best model was at epoch {best_epoch} with val_loss={best_val_loss:.4f}, val_acc={best_val_acc:.2f}%")
                break

        # Store training metadata
        self.trained_epochs = epoch + 1  # Actual epochs trained
        self.best_epoch = best_epoch
        self.best_val_acc = best_val_acc
        self.early_stopped = (epoch + 1) < epochs

        logger.info(f"\n  Training Summary:")
        logger.info(f"    Epochs trained: {self.trained_epochs}/{epochs}")
        logger.info(f"    Best epoch: {best_epoch}")
        logger.info(f"    Best val loss: {best_val_loss:.4f}")
        logger.info(f"    Best val accuracy: {best_val_acc:.2f}%")
        if self.early_stopped:
            logger.info(f"    Early stopped: Yes (patience reached)")
        else:
            logger.info(f"    Early stopped: No (max epochs reached)")

        # Load best model
        model.load_state_dict(self.best_model_state)
        return model

    def save_model(self, model, output_dir, fingerprint: str | None = None):
        """Save unified model and metadata with E5 prefix configuration"""
        logger.info("\nSaving unified model...")

        output_dir.mkdir(parents=True, exist_ok=True)

        # Save model
        model_file = output_dir / "unified_tag_classifier.pth"
        torch.save({
            'model_state_dict': model.state_dict(),
            'tag_encoder_classes': self.tag_encoder.classes_.tolist(),
            'pattern_mean': self.pattern_mean.tolist(),
            'pattern_std': self.pattern_std.tolist(),
            'embedding_model': self.embedding_model_name,
            'num_tags': len(self.tag_encoder.classes_),
            # Training info
            'trained_epochs': self.trained_epochs,
            'best_epoch': self.best_epoch,
            'best_val_acc': self.best_val_acc,
            'early_stopped': self.early_stopped,
            # E5 prefix info
            **E5PrefixConfig.get_metadata()
        }, model_file)

        file_size_mb = model_file.stat().st_size / (1024 * 1024)
        logger.info(f"  Model saved: {model_file.name} ({file_size_mb:.2f} MB)")

        # Compute dependency fingerprints for smart caching
        dataset_fp = "unknown"
        ngrams_fp = "unknown"
        pattern_dim = len(self.tag_encoder.classes_) * 5

        try:
            import sys
            # Add e5 directory to path (script is in e5/training/)
            script_dir = Path(__file__).resolve().parent
            e5_dir = script_dir.parent  # e5/training -> e5
            sys.path.insert(0, str(e5_dir))
            from fingerprint_utils import compute_dataset_fingerprint, compute_ngram_fingerprint

            # Get dataset fingerprint (use project root, not output_dir)
            project_root = e5_dir.parent  # e5 -> ec-additional-about-to-go
            dataset_path = project_root / "full_dataset" / "question_tag.csv"
            if dataset_path.exists():
                dataset_info = compute_dataset_fingerprint(dataset_path)
                dataset_fp = dataset_info.get("fingerprint", "unknown")

            # Get n-grams fingerprint
            ngrams_path = project_root / "full_dataset" / "features" / "manual_ngrams.json"
            if ngrams_path.exists():
                ngrams_info = compute_ngram_fingerprint(ngrams_path)
                ngrams_fp = ngrams_info.get("fingerprint", "unknown")
                pattern_dim = ngrams_info.get("pattern_dim", pattern_dim)
        except Exception as e:
            logger.warning(f"Could not compute dependency fingerprints: {e}")

        # Save metadata
        metadata = {
            'model_type': 'unified_tag_classifier',
            'embedding_model': self.embedding_model_name,
            'num_tags': len(self.tag_encoder.classes_),
            'pattern_dim': pattern_dim,
            'tags': self.tag_encoder.classes_.tolist(),
            # Training info
            'trained_epochs': self.trained_epochs,
            'best_epoch': self.best_epoch,
            'best_val_acc': float(self.best_val_acc),
            'early_stopped': self.early_stopped,
            'created_at': datetime.now().isoformat(),
            'fingerprint': fingerprint,
            # Dependency tracking for smart caching
            'dependencies': {
                'dataset': {
                    'fingerprint_when_trained': dataset_fp,
                    'num_tags': len(self.tag_encoder.classes_)
                },
                'ngrams': {
                    'fingerprint_when_trained': ngrams_fp,
                    'pattern_dim': pattern_dim
                }
            },
            # E5 prefix info
            **E5PrefixConfig.get_metadata()
        }

        metadata_file = output_dir / "unified_tag_classifier_metadata.json"
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        logger.info(f"  Metadata saved: {metadata_file.name}")
        logger.info(f"\n  All artifacts saved to: {output_dir}")


def parse_args():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        description="Train unified tag classifier for all tags in the dataset"
    )
    parser.add_argument(
        "--models",
        default="full_dataset/models/tag_classifier",
        help="Output directory for checkpoints"
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help="SentenceTransformer backbone"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Max epochs (trainer uses early stopping)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Training batch size"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Early-stopping patience"
    )
    parser.add_argument(
        "--ngram-mode",
        choices=("manual", "auto"),
        default="manual",
        help="Which featurizer output to consume"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore cache and retrain"
    )
    return parser.parse_args()


def main():
    """CLI entry point for unified classifier training"""
    args = parse_args()

    print("=" * 80)
    print("UNIFIED TAG CLASSIFIER TRAINING (E5 Integration)")
    print("=" * 80)

    # Resolve models directory
    ROOT_DIR = Path(__file__).resolve().parents[2]
    models_dir = Path(args.models)
    if not models_dir.is_absolute():
        models_dir = ROOT_DIR / models_dir
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nOutput directory: {models_dir.resolve()}")
    print(f"Embedding model: {args.embedding_model}")
    print(f"Using {args.ngram_mode} n-gram features")
    print()

    try:
        # Initialize trainer
        logger.info("Initializing trainer...")
        trainer = UnifiedTagClassifierTrainer(
            embedding_model=args.embedding_model,
            ngram_mode=args.ngram_mode
        )

        # Load data (no eval split)
        df_train = trainer.load_data()

        # Calculate dimensions dynamically
        num_unique_tags = df_train['tag'].nunique()
        pattern_dim = num_unique_tags * 5

        logger.info(f"\n  Dataset summary:")
        logger.info(f"    Training questions: {len(df_train)}")
        logger.info(f"    Unique tags: {num_unique_tags}")

        print(f"\nThis trains a unified model for all {num_unique_tags} tags.")
        print(f"Architecture: Embedding + Pattern ({pattern_dim}-dim) -> Tag prediction")
        print(f"  Pattern features: 5 × {num_unique_tags} tags = {pattern_dim}-dim per-tag n-gram matching")
        print()

        # Compute fingerprint for caching
        project_root = Path(__file__).resolve().parents[2]
        datasets_dir = project_root / "full_dataset" / "training_data"
        features_file = project_root / "full_dataset" / "features" / f"{args.ngram_mode}_ngrams.json"
        metadata_file = models_dir / "unified_tag_classifier_metadata.json"
        model_file = models_dir / "unified_tag_classifier.pth"

        cache_inputs = [
            project_root / "full_dataset" / "question_tag.csv",
            features_file,
        ]
        cache_extra = json.dumps({
            'embedding_model': args.embedding_model,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'lr': args.lr,
            'patience': args.patience,
            'ngram_mode': args.ngram_mode,
            'e5_prefix_config': E5PrefixConfig.get_cache_key()
        }, sort_keys=True)
        fingerprint = compute_fingerprint(cache_inputs, cache_extra)

        # Check cache
        if not args.force and metadata_file.exists() and model_file.exists():
            try:
                with metadata_file.open('r', encoding='utf-8') as handle:
                    existing = json.load(handle)
            except json.JSONDecodeError:
                existing = {}
            if existing.get('fingerprint') == fingerprint:
                logger.info("\n  No input changes detected; reusing cached classifier.")
                logger.info("  Use --force to retrain.")
                print("\n" + "=" * 80)
                print("TRAINING SKIPPED - Using cached model")
                print("=" * 80)
                print(f"\nCached model: {model_file}")
                print(f"Training was completed at: {existing.get('created_at', 'unknown')}")
                print(f"Trained epochs: {existing.get('trained_epochs', 'unknown')}/{args.epochs}")
                print(f"Best epoch: {existing.get('best_epoch', 'unknown')}")
                print(f"Best val accuracy: {existing.get('best_val_acc', 'unknown'):.2f}%")
                print(f"\nTo retrain, run: python e5/training/train_tag_classifier.py --force")
                print("=" * 80)
                return

        # Train unified model with early stopping
        logger.info(f"Training rows: {len(df_train)} | Tags: {df_train['tag'].nunique()}")
        start_time = time.time()
        
        # Use embedding cache for incremental updates
        embedding_cache_dir = models_dir / "embedding_cache"
        model = trainer.train(
            df_train,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            embedding_cache_dir=embedding_cache_dir
        )
        train_time = time.time() - start_time
        training_minutes = train_time / 60

        # Save model
        trainer.save_model(model, models_dir, fingerprint=fingerprint)

        # Summary
        logger.info(f"Training finished in {training_minutes:.2f} minutes")
        print("\n" + "=" * 80)
        print("TRAINING COMPLETE - UNIFIED MODEL SUMMARY")
        print("=" * 80)
        print(f"\nModel: unified_tag_classifier.pth")
        print(f"Training time: {train_time:.1f}s ({training_minutes:.1f} minutes)")
        print(f"\nTraining Details:")
        print(f"  Epochs trained: {trainer.trained_epochs}/{args.epochs}")
        print(f"  Best epoch: {trainer.best_epoch}")
        print(f"  Best val accuracy: {trainer.best_val_acc:.2f}%")
        print(f"  Early stopped: {'Yes' if trainer.early_stopped else 'No'}")
        print(f"\nModel saved to: {models_dir / 'unified_tag_classifier.pth'}")
        print("\n" + "=" * 80)

    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        raise


if __name__ == '__main__':
    main()
