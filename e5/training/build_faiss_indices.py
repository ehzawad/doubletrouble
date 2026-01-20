# -*- coding: utf-8 -*-
"""
STS Training Script - Build FAISS Indices and Embeddings

Generates embeddings for all questions in the corpus and creates FAISS indices
for fast similarity search (global index only).

Features:
- Shared model cache to avoid redundant model loading
- Incremental embedding updates: only embeds new/changed questions
- Per-tag embedding cache for efficient updates

Usage:
    # Full rebuild (default)
    python build_faiss_indices.py
    
    # Incremental update (only embed new questions)
    python build_faiss_indices.py --incremental
    
    # Force full rebuild ignoring cache
    python build_faiss_indices.py --force
"""

import argparse
import os
import torch
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

import sys
import re
from bnunicodenormalizer import Normalizer

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from e5.dataset_validation import (
    DatasetValidationError,
    validate_question_tag_csv,
)
from e5.dual_signal_config import E5PrefixConfig, DEFAULT_EMBEDDING_MODEL
from e5.fingerprint_utils import compute_dataset_fingerprint
from e5.training.embedding_cache import (
    EmbeddingCache,
    EmbeddingCacheConfig,
    IncrementalEmbeddingUpdater,
    CacheStats,
)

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


# ============================================================================
# Content-Hash-Based FAISS ID Encoding for True Incremental Updates
# ============================================================================
# 
# Previous approach: (tag_hash << 16) + question_idx
#   Problem: IDs shift when questions are deleted from a tag
#
# New approach: Hash(question + tag) -> int64
#   Benefit: IDs are stable - same question always has same ID
#   This enables true incremental add/remove operations
# ============================================================================

import hashlib


def compute_faiss_id(question: str, tag: str) -> int:
    """
    Compute stable FAISS ID from content hash (64-bit signed int).
    
    Uses SHA256 hash of normalized question+tag, truncated to 63 bits
    to ensure positive int64 (FAISS requires int64 IDs).
    
    With 60k questions, collision probability is ~0.00000002% (negligible).
    
    Args:
        question: Normalized question text
        tag: Tag name
        
    Returns:
        Positive int64 FAISS ID
    """
    content = f"{question.strip()}||{tag.strip()}"
    hash_hex = hashlib.sha256(content.encode('utf-8')).hexdigest()
    # Use first 16 hex chars (64 bits), mask to 63 bits for positive int64
    return int(hash_hex[:16], 16) & 0x7FFFFFFFFFFFFFFF


def compute_question_hash(question: str, tag: str) -> str:
    """
    Compute string hash for question-tag pair (for cache index).
    
    This is the same hash used in embedding_cache.py for consistency.
    """
    content = f"{question.strip()}||{tag.strip()}"
    return hashlib.sha256(content.encode('utf-8')).hexdigest()[:32]


# ============================================================================
# DEPRECATED: Old tag-based ID encoding (kept for backward compatibility)
# ============================================================================

def tag_to_base_id(tag: str) -> int:
    """
    DEPRECATED: Use compute_faiss_id() instead.
    
    Convert tag name to int64 base ID for FAISS IndexIDMap2.
    Uses first 44 bits of SHA256 hash, leaving 16 bits for question offset.
    """
    hash_hex = hashlib.sha256(tag.encode('utf-8')).hexdigest()
    return int(hash_hex[:11], 16)


def tag_question_to_id(tag: str, question_idx: int) -> int:
    """
    DEPRECATED: Use compute_faiss_id() instead.
    
    Generate unique FAISS ID for a question within a tag.
    ID structure: (tag_base_id << 16) + question_idx
    """
    base_id = tag_to_base_id(tag)
    return (base_id << 16) + question_idx


def id_to_tag_base(faiss_id: int) -> int:
    """DEPRECATED: Extract tag base ID from old-style FAISS ID."""
    return faiss_id >> 16


def id_to_question_idx(faiss_id: int) -> int:
    """DEPRECATED: Extract question index within tag from old-style FAISS ID."""
    return faiss_id & 0xFFFF


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
_FAISS = None

if TYPE_CHECKING:  # pragma: no cover
    import faiss  # type: ignore


class STSTrainer:
    """
    STS Trainer - Build FAISS indices for semantic similarity search
    """

    def __init__(
        self,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        normalize_embeddings: bool = True
    ):
        """
        Initialize STS trainer

        Args:
            embedding_model: Sentence transformer model name
            normalize_embeddings: Whether to normalize embeddings for cosine similarity
        """
        self.embedding_model_name = embedding_model
        self.normalize_embeddings = normalize_embeddings
        self.embedding_model = None
        self.embedding_dim: int | None = None  # Will be set after encoding

    def load_data(self, train_file: Path):
        """
        Load training data and answers.
        
        Answers are loaded from tag_answer.json (single source of truth).

        Args:
            train_file: Path to question_tag.csv

        Returns:
            DataFrame with questions and tags
        """
        logger.info("Loading training data...")

        # Load questions and tags
        try:
            validation, df = validate_question_tag_csv(
                train_file, return_df=True
            )
        except DatasetValidationError as exc:
            raise RuntimeError(
                f"Training CSV failed validation: {exc}"
            ) from exc

        logger.info(f"  Loaded {validation.num_rows} questions from {train_file.name}")
        logger.info(f"  Unique tags: {validation.num_tags}")

        # Apply e5_main.py preprocessing: normalized_text(clean_text(question))
        logger.info("  Applying e5_main.py preprocessing (clean_text + normalized_text)...")
        df['question'] = df['question'].apply(
            lambda q: normalized_text(clean_text(str(q)))
        )
        logger.info("  [OK] Preprocessing complete")

        # Load answers from JSON (single source of truth)
        json_path = ROOT_DIR / "full_dataset" / "tag_answer.json"
        if not json_path.exists():
            raise FileNotFoundError(f"tag_answer.json not found at {json_path}")
        with open(json_path, 'r', encoding='utf-8') as f:
            self.tag_to_answer = json.load(f)
        logger.info(f"  Loaded {len(self.tag_to_answer)} answers from {json_path}")

        logger.info("\n  Sample tag distribution:")
        tag_counts = df['tag'].value_counts().head(10)
        for tag, count in tag_counts.items():
            logger.info(f"    {tag:40s}: {count:5d} questions")

        return df

    def _load_model(self):
        """Load the embedding model with appropriate device selection."""
        if self.embedding_model is not None:
            return self.embedding_model
            
        from sentence_transformers import SentenceTransformer

        # Device selection: CUDA -> MPS -> CPU
        if torch.cuda.is_available():
            device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'

        logger.info(f"  Device: {device}")
        if device == 'cuda':
            logger.info(f"  GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"  CUDA Version: {torch.version.cuda}")

        logger.info(f"  Loading model on {device}...")
        self.embedding_model = SentenceTransformer(self.embedding_model_name, device=device)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        logger.info(f"  [OK] Model loaded successfully on {device}")
        
        return self.embedding_model

    def generate_embeddings(self, questions):
        """
        Generate embeddings for all questions using shared model cache

        Args:
            questions: List of question strings

        Returns:
            numpy array of embeddings (n_questions, embedding_dim)
        """
        logger.info("\nGenerating embeddings...")
        logger.info(f"  Model: {self.embedding_model_name}")
        logger.info(f"  Questions: {len(questions)}")
        logger.info(f"  Normalize: {self.normalize_embeddings}")
        logger.info(f"  E5 prefixes enabled: {E5PrefixConfig.USE_PREFIXES}")
        if E5PrefixConfig.USE_PREFIXES:
            logger.info(f"  Passage prefix: '{E5PrefixConfig.STS_PASSAGE_PREFIX}'")
        
        # Apply E5-instruct passage prefix
        questions_to_encode = E5PrefixConfig.format_sts_passages_batch(questions)

        # Load model
        self._load_model()

        # Generate embeddings
        # Use larger batch size for GPU
        device = str(self.embedding_model.device)
        batch_size = 128 if 'cuda' in device else 32
        logger.info(f"  Encoding questions (this may take several minutes)...")
        logger.info(f"  Batch size: {batch_size}")

        embeddings = self.embedding_model.encode(
            questions_to_encode,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=True,
            batch_size=batch_size
        )

        # Persist the actual embedding dimension to avoid mismatches when changing
        # encoder backbones.
        self.embedding_dim = embeddings.shape[1]
        logger.info(f"  [OK] Generated embeddings: shape={embeddings.shape}, dtype={embeddings.dtype}")

        return embeddings

    def generate_embeddings_incremental(
        self,
        df: pd.DataFrame,
        cache_dir: Path,
    ) -> tuple[np.ndarray, CacheStats]:
        """
        Generate embeddings incrementally, only embedding new/changed questions.

        Args:
            df: DataFrame with 'question' and 'tag' columns (preprocessed)
            cache_dir: Directory to store embedding cache

        Returns:
            Tuple of (embeddings array, cache statistics)
        """
        logger.info("\nGenerating embeddings (incremental mode)...")
        logger.info(f"  Model: {self.embedding_model_name}")
        logger.info(f"  Total questions: {len(df)}")
        logger.info(f"  Cache directory: {cache_dir}")
        logger.info(f"  Normalize: {self.normalize_embeddings}")
        logger.info(f"  E5 prefixes enabled: {E5PrefixConfig.USE_PREFIXES}")
        
        # Load model
        self._load_model()
        
        # Configure cache
        cache_config = EmbeddingCacheConfig(
            cache_dir=cache_dir,
            embedding_model=self.embedding_model_name,
            embedding_dim=self.embedding_dim,
            normalize_embeddings=self.normalize_embeddings,
        )
        
        cache = EmbeddingCache(cache_config)
        
        # Use larger batch size for GPU
        device = str(self.embedding_model.device)
        batch_size = 128 if 'cuda' in device else 32
        
        # Create incremental updater
        updater = IncrementalEmbeddingUpdater(
            cache=cache,
            embedding_model=self.embedding_model,
            batch_size=batch_size,
            show_progress=True,
        )
        
        # Preprocessing function (clean + normalize)
        def preprocess(q):
            return normalized_text(clean_text(str(q)))
        
        # Update cache with new/changed questions
        # Note: Questions in df should already be preprocessed
        stats = updater.update(
            df,
            question_col='question',
            tag_col='tag',
            preprocess_fn=None,  # Already preprocessed
        )
        
        logger.info(f"\n  Cache update summary:")
        logger.info(f"    Total questions: {stats.total_questions}")
        logger.info(f"    Cached (reused): {stats.cached_questions}")
        logger.info(f"    New (embedded):  {stats.new_questions}")
        logger.info(f"    Deleted:         {stats.deleted_questions}")
        logger.info(f"    Tags updated:    {len(stats.tags_updated)}")
        if stats.embedding_time_saved_estimate > 0:
            logger.info(f"    Est. time saved: {stats.embedding_time_saved_estimate:.1f}s")
        
        # Assemble final embeddings in dataframe order
        logger.info("  Assembling embeddings from cache...")
        embeddings = updater.get_final_embeddings(df, question_col='question', tag_col='tag')
        
        logger.info(f"  [OK] Generated embeddings: shape={embeddings.shape}, dtype={embeddings.dtype}")
        
        return embeddings, stats

    def _lazy_import_faiss(self):
        global _FAISS
        if _FAISS is None:
            import faiss as _faiss_mod  # type: ignore
            _FAISS = _faiss_mod
        return _FAISS

    def build_faiss_indices(self, embeddings, df, indices_to_build='global'):
        """
        Build FAISS indices with IndexIDMap2 using content-hash-based stable IDs.

        Uses content-hash ID encoding: each question gets a unique ID based on
        hash(question + tag). This enables true incremental add/remove operations
        since IDs are stable across dataset changes.

        Args:
            embeddings: numpy array of embeddings (n_questions, embedding_dim)
            df: DataFrame with 'question' and 'tag' columns (same order as embeddings)
            indices_to_build: retained for CLI compatibility (global only)

        Returns:
            Tuple of (indices_dict, faiss_id_lookup)
            - indices_dict: {'global': IndexIDMap2}
            - faiss_id_lookup: {
                'id_to_entry': {faiss_id_hex: {'question': str, 'tag': str}},
                'tag_to_ids': {tag: [faiss_id_hex, ...]},
                'hash_to_id': {question_hash: faiss_id_int}
              }
        """
        logger.info("\nBuilding FAISS indices (with content-hash-based stable IDs)...")
        if self.embedding_dim is None:
            raise ValueError("embedding_dim not set; generate embeddings before building indices.")
        embeddings_f32 = embeddings.astype('float32')

        if indices_to_build not in ('all', 'global', None):
            logger.warning("Class-specific indices are no longer supported; building global index only.")

        logger.info("  Building global index with content-hash IDs...")
        logger.info(f"    Embedding shape: {embeddings_f32.shape}")

        start_time = time.time()
        faiss_mod = self._lazy_import_faiss()

        # Create IndexIDMap2 wrapper for stable IDs with add/remove support
        base_index = faiss_mod.IndexFlatIP(self.embedding_dim)
        index_global = faiss_mod.IndexIDMap2(base_index)

        # Generate content-hash-based IDs for each embedding
        questions = df['question'].tolist()
        tags = df['tag'].tolist()
        
        # Build lookup structures
        faiss_id_lookup = {
            'id_to_entry': {},      # faiss_id_hex -> {question, tag}
            'tag_to_ids': {},       # tag -> [faiss_id_hex, ...]
            'hash_to_id': {},       # question_hash -> faiss_id (int)
        }

        ids = np.zeros(len(embeddings_f32), dtype=np.int64)
        for i, (question, tag) in enumerate(zip(questions, tags)):
            # Compute stable content-hash-based ID
            faiss_id = compute_faiss_id(question, tag)
            question_hash = compute_question_hash(question, tag)
            faiss_id_hex = format(faiss_id, 'x')  # Hex string for JSON serialization
            
            ids[i] = faiss_id
            
            # Store in lookup
            faiss_id_lookup['id_to_entry'][faiss_id_hex] = {
                'question': question,
                'tag': tag,
                'hash': question_hash,
            }
            faiss_id_lookup['hash_to_id'][question_hash] = faiss_id
            
            if tag not in faiss_id_lookup['tag_to_ids']:
                faiss_id_lookup['tag_to_ids'][tag] = []
            faiss_id_lookup['tag_to_ids'][tag].append(faiss_id_hex)

        # Add embeddings with IDs
        index_global.add_with_ids(embeddings_f32, ids)
        build_time = time.time() - start_time

        logger.info(f"  [OK] Global index built: {index_global.ntotal:,} vectors in {build_time:.2f}s")
        logger.info(f"       Tags indexed: {len(faiss_id_lookup['tag_to_ids'])}")

        return {'global': index_global}, faiss_id_lookup
    
    def update_faiss_index_incremental(
        self,
        existing_index_path: Path,
        existing_lookup_path: Path,
        new_embeddings: np.ndarray,
        new_questions: List[str],
        new_tags: List[str],
        deleted_hashes: Set[str],
    ) -> Tuple[dict, dict, dict]:
        """
        Incrementally update FAISS index by adding new and removing deleted entries.
        
        This is the KEY function for true incremental updates - avoids rebuilding
        the entire index when only a few questions change.
        
        Args:
            existing_index_path: Path to existing FAISS index file
            existing_lookup_path: Path to existing faiss_id_lookup.json
            new_embeddings: Embeddings for new questions (n_new, embedding_dim)
            new_questions: List of new question texts (normalized)
            new_tags: List of tags for new questions
            deleted_hashes: Set of question_hashes to remove from index
            
        Returns:
            Tuple of (indices_dict, updated_lookup, update_stats)
        """
        logger.info("\n[INCREMENTAL] Updating FAISS index...")
        faiss_mod = self._lazy_import_faiss()
        
        # Load existing index
        logger.info(f"  Loading existing index from {existing_index_path}...")
        index = faiss_mod.read_index(str(existing_index_path))
        initial_count = index.ntotal
        logger.info(f"  Existing index has {initial_count:,} vectors")
        
        # Load existing lookup
        with open(existing_lookup_path, 'r', encoding='utf-8') as f:
            faiss_id_lookup = json.load(f)
        
        # Track stats for logging
        update_stats = {
            'initial_count': initial_count,
            'deleted_count': 0,
            'added_count': 0,
            'final_count': 0,
            'tags_with_additions': {},
            'tags_with_deletions': {},
        }
        
        # Step 1: Remove deleted entries
        if deleted_hashes:
            logger.info(f"  Removing {len(deleted_hashes)} deleted entries...")
            
            # Get FAISS IDs for deleted hashes
            deleted_ids = []
            for q_hash in deleted_hashes:
                if q_hash in faiss_id_lookup['hash_to_id']:
                    faiss_id = faiss_id_lookup['hash_to_id'][q_hash]
                    deleted_ids.append(faiss_id)
                    
                    # Track tag for logging
                    faiss_id_hex = format(faiss_id, 'x')
                    if faiss_id_hex in faiss_id_lookup['id_to_entry']:
                        tag = faiss_id_lookup['id_to_entry'][faiss_id_hex]['tag']
                        update_stats['tags_with_deletions'][tag] = \
                            update_stats['tags_with_deletions'].get(tag, 0) + 1
                        
                        # Remove from lookup
                        del faiss_id_lookup['id_to_entry'][faiss_id_hex]
                        del faiss_id_lookup['hash_to_id'][q_hash]
                        if tag in faiss_id_lookup['tag_to_ids']:
                            faiss_id_lookup['tag_to_ids'][tag] = [
                                id_hex for id_hex in faiss_id_lookup['tag_to_ids'][tag]
                                if id_hex != faiss_id_hex
                            ]
            
            if deleted_ids:
                # FAISS remove_ids expects int64 array
                deleted_ids_arr = np.array(deleted_ids, dtype=np.int64)
                removed_count = index.remove_ids(deleted_ids_arr)
                update_stats['deleted_count'] = removed_count
                logger.info(f"  [OK] Removed {removed_count} vectors from index")
        
        # Step 2: Add new entries
        if len(new_embeddings) > 0:
            logger.info(f"  Adding {len(new_embeddings)} new entries...")
            
            new_embeddings_f32 = new_embeddings.astype('float32')
            new_ids = np.zeros(len(new_embeddings), dtype=np.int64)
            
            for i, (question, tag) in enumerate(zip(new_questions, new_tags)):
                faiss_id = compute_faiss_id(question, tag)
                question_hash = compute_question_hash(question, tag)
                faiss_id_hex = format(faiss_id, 'x')
                
                new_ids[i] = faiss_id
                
                # Add to lookup
                faiss_id_lookup['id_to_entry'][faiss_id_hex] = {
                    'question': question,
                    'tag': tag,
                    'hash': question_hash,
                }
                faiss_id_lookup['hash_to_id'][question_hash] = faiss_id
                
                if tag not in faiss_id_lookup['tag_to_ids']:
                    faiss_id_lookup['tag_to_ids'][tag] = []
                faiss_id_lookup['tag_to_ids'][tag].append(faiss_id_hex)
                
                # Track tag for logging
                update_stats['tags_with_additions'][tag] = \
                    update_stats['tags_with_additions'].get(tag, 0) + 1
            
            index.add_with_ids(new_embeddings_f32, new_ids)
            update_stats['added_count'] = len(new_embeddings)
            logger.info(f"  [OK] Added {len(new_embeddings)} vectors to index")
        
        update_stats['final_count'] = index.ntotal
        
        # Log tag impact summary
        self._log_tag_impact(update_stats)
        
        return {'global': index}, faiss_id_lookup, update_stats
    
    def _log_tag_impact(self, update_stats: dict):
        """Log detailed tag impact summary."""
        logger.info("\n[INCREMENTAL UPDATE] Tag impact summary:")
        
        tags_added = update_stats['tags_with_additions']
        tags_deleted = update_stats['tags_with_deletions']
        
        if tags_added:
            logger.info(f"  Tags with additions ({len(tags_added)}):")
            for tag, count in sorted(tags_added.items(), key=lambda x: -x[1])[:10]:
                logger.info(f"    - {tag}: +{count} questions")
            if len(tags_added) > 10:
                logger.info(f"    ... and {len(tags_added) - 10} more tags")
        
        if tags_deleted:
            logger.info(f"  Tags with deletions ({len(tags_deleted)}):")
            for tag, count in sorted(tags_deleted.items(), key=lambda x: -x[1])[:10]:
                logger.info(f"    - {tag}: -{count} questions")
            if len(tags_deleted) > 10:
                logger.info(f"    ... and {len(tags_deleted) - 10} more tags")
        
        logger.info(f"  Total: {update_stats['added_count']} added, "
                   f"{update_stats['deleted_count']} deleted, "
                   f"index size: {update_stats['initial_count']:,} -> {update_stats['final_count']:,}")

    def save_artifacts(self, indices, embeddings, df, output_dir: Path, fingerprint: str | None = None,
                       question_tag_csv_path: Path | None = None, faiss_id_lookup: dict | None = None):
        """
        Save all artifacts to disk

        Args:
            indices: Dict of FAISS indices
            embeddings: numpy array of embeddings
            df: DataFrame with questions + tags
            output_dir: Directory to save artifacts
            fingerprint: Dataset fingerprint
            question_tag_csv_path: Path to source CSV (for checksum generation)
            faiss_id_lookup: FAISS ID lookup dict with id_to_entry, tag_to_ids, hash_to_id
        """
        logger.info("\nSaving artifacts...")
        faiss_mod = self._lazy_import_faiss()

        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Save FAISS indices (save as both names for compatibility)
        logger.info("  Saving FAISS indices...")
        for name, index in indices.items():
            # Save with standard name
            index_file = output_dir / f"faiss_index_{name}.index"
            faiss_mod.write_index(index, str(index_file))
            file_size_mb = index_file.stat().st_size / (1024 * 1024)
            logger.info(f"    [OK] {name:25s}: {index_file.name} ({file_size_mb:.2f} MB)")
            
            # Also save as ec_faiss_index.bin for RAGSystem compatibility
            if name == 'global':
                compat_index_file = output_dir / "ec_faiss_index.bin"
                faiss_mod.write_index(index, str(compat_index_file))
                logger.info(f"    [OK] {'(compat)':25s}: {compat_index_file.name} ({file_size_mb:.2f} MB)")
                
                # Write checksum file for RAGSystem compatibility
                # Use content-based fingerprint (same as e5_main.py uses)
                if fingerprint:
                    checksum_file = output_dir / "ec_faiss_index.bin.checksum"
                    with open(checksum_file, 'w') as f:
                        f.write(fingerprint)
                    logger.info(f"    [OK] {'(checksum)':25s}: {checksum_file.name} ({fingerprint})")

        # 2. Save embeddings
        embeddings_file = output_dir / "sts_embeddings.npy"
        np.save(embeddings_file, embeddings)
        file_size_mb = embeddings_file.stat().st_size / (1024 * 1024)
        logger.info(f"  [OK] Embeddings: {embeddings_file.name} ({file_size_mb:.2f} MB)")

        # 3. Save FAISS ID lookup (replaces question_mapping.csv for incremental updates)
        if faiss_id_lookup:
            lookup_file = output_dir / "faiss_id_lookup.json"
            with open(lookup_file, 'w', encoding='utf-8') as f:
                json.dump(faiss_id_lookup, f, ensure_ascii=False)
            file_size_mb = lookup_file.stat().st_size / (1024 * 1024)
            logger.info(f"  [OK] FAISS ID lookup: {lookup_file.name} ({file_size_mb:.2f} MB)")
            logger.info(f"       Entries: {len(faiss_id_lookup['id_to_entry']):,}")
        
        # 3b. Also save question_mapping.csv for backward compatibility
        mapping_file = output_dir / "question_mapping.csv"
        df[['question', 'tag']].to_csv(mapping_file, index=False, encoding='utf-8')
        logger.info(f"  [OK] Question mapping (compat): {mapping_file.name}")

        # 4. Save metadata
        metadata = {
            'model': self.embedding_model_name,
            'embedding_dim': self.embedding_dim,
            'normalize_embeddings': self.normalize_embeddings,
            'num_questions': len(df),
            'num_tags': int(df['tag'].nunique()),
            'num_classes': 0,
            'classes': [],
            'class_sizes': {},
            'created_at': datetime.now().isoformat(),
            'indices': {
                'global': indices['global'].ntotal,
            },
            'fingerprint': fingerprint,
            'index_type': 'IndexIDMap2_ContentHash',  # Mark new content-hash-based ID scheme
            'id_scheme': 'content_hash',  # Explicit marker for new scheme
            **E5PrefixConfig.get_metadata()
        }

        # 5. Add tag summary to metadata (for quick tag lookup at inference)
        if faiss_id_lookup and 'tag_to_ids' in faiss_id_lookup:
            tag_question_counts = {
                tag: len(ids) for tag, ids in faiss_id_lookup['tag_to_ids'].items()
            }
            metadata['tag_question_counts'] = tag_question_counts
            logger.info(f"  [OK] Tag counts: {len(tag_question_counts)} tags")

        metadata_file = output_dir / "sts_metadata.json"
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        logger.info(f"  [OK] Metadata: {metadata_file.name}")

        logger.info(f"\n  All artifacts saved to: {output_dir}")

        return metadata


def train_sts(indices_to_build='all', force: bool = False, incremental: bool = False):
    """
    Main training function

    Args:
        indices_to_build: 'all', 'global', or list of specific indices to build
        force: Force rebuild ignoring all caches
        incremental: Use incremental embedding updates (only embed new/changed questions)
    """
    print("=" * 80)
    if incremental:
        print("STS TRAINING - INCREMENTAL FAISS UPDATE (E5 Integration)")
    else:
        print("STS TRAINING - BUILD FAISS INDICES (E5 Integration)")
    print("=" * 80)

    # Paths (full_dataset integration)
    project_root = Path(__file__).parent.parent.parent
    datasets_dir = project_root / "full_dataset" / "training_data"
    models_dir = project_root / "full_dataset" / "models" / "semantic"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Embedding cache directory
    embedding_cache_dir = models_dir / "embedding_cache"

    train_file = datasets_dir.parent / "question_tag.csv"

    # Initialize trainer
    trainer = STSTrainer(
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        normalize_embeddings=True
    )

    metadata_file = models_dir / "sts_metadata.json"
    
    # Use CONTENT-BASED fingerprint (same as preflight check)
    # This ensures preflight and FAISS builder use identical fingerprints
    dataset_info = compute_dataset_fingerprint(train_file)
    fingerprint = dataset_info["fingerprint"]

    # Check if we can skip entirely (no changes and not forced)
    if not force and not incremental and metadata_file.exists():
        try:
            with metadata_file.open('r', encoding='utf-8') as handle:
                existing = json.load(handle)
        except json.JSONDecodeError:
            existing = {}

        required_files = [
            models_dir / "faiss_index_global.index",
            models_dir / "sts_embeddings.npy",
            models_dir / "question_mapping.csv",
        ]
        if existing.get('fingerprint') == fingerprint and all(path.exists() for path in required_files):
            print("No changes detected; reusing cached FAISS artifacts. Use --force to rebuild.")
            return existing

    # Load data
    df = trainer.load_data(train_file)

    # Check if we can do true incremental FAISS update
    faiss_index_path = models_dir / "faiss_index_global.index"
    faiss_lookup_path = models_dir / "faiss_id_lookup.json"
    can_do_incremental_faiss = (
        incremental and 
        not force and 
        faiss_index_path.exists() and 
        faiss_lookup_path.exists()
    )

    # Generate embeddings
    cache_stats = None
    update_stats = None
    
    if incremental and not force:
        # Incremental mode: only embed new/changed questions
        print("\n📦 INCREMENTAL MODE: Only embedding new/changed questions")
        embeddings, cache_stats = trainer.generate_embeddings_incremental(df, embedding_cache_dir)
    else:
        # Full rebuild mode
        if force and embedding_cache_dir.exists():
            print("\n🗑️  Force mode: Clearing embedding cache...")
            import shutil
            shutil.rmtree(embedding_cache_dir)
        embeddings = trainer.generate_embeddings(df['question'].tolist())

    # Build or update FAISS indices
    if can_do_incremental_faiss and cache_stats and (cache_stats.new_questions > 0 or cache_stats.deleted_questions > 0):
        # TRUE INCREMENTAL UPDATE: Only add/remove changed vectors
        print("\n🚀 TRUE INCREMENTAL FAISS UPDATE: Only modifying changed vectors")
        print(f"   New questions: {cache_stats.new_questions}")
        print(f"   Deleted questions: {cache_stats.deleted_questions}")
        
        # Use the new/deleted info captured during embedding update
        # (CacheStats now stores this info so we don't need to call find_changes again)
        new_questions = cache_stats.new_questions_list
        new_tags = cache_stats.new_tags_list
        deleted_hashes = cache_stats.deleted_hashes
        
        # Get embeddings for new questions from the full embeddings array
        # The embeddings array is in dataframe order, so we need to find which indices are new
        if new_questions:
            from e5.training.embedding_cache import EmbeddingCache, EmbeddingCacheConfig
            
            cache_config = EmbeddingCacheConfig(
                cache_dir=embedding_cache_dir,
                embedding_model=trainer.embedding_model_name,
                embedding_dim=trainer.embedding_dim,
                normalize_embeddings=trainer.normalize_embeddings,
            )
            cache = EmbeddingCache(cache_config)
            cache.load()
            
            # Get embeddings for new questions from the cache
            new_embeddings_list = []
            for question, tag in zip(new_questions, new_tags):
                cached = cache.load_tag_embeddings(tag)
                if cached:
                    tag_embeddings, tag_questions = cached
                    if question in tag_questions:
                        emb_idx = tag_questions.index(question)
                        new_embeddings_list.append(tag_embeddings[emb_idx])
            
            new_embeddings = np.stack(new_embeddings_list) if new_embeddings_list else np.array([])
        else:
            new_embeddings = np.array([])
        
        # Perform incremental update
        indices, faiss_id_lookup, update_stats = trainer.update_faiss_index_incremental(
            existing_index_path=faiss_index_path,
            existing_lookup_path=faiss_lookup_path,
            new_embeddings=new_embeddings,
            new_questions=new_questions,
            new_tags=new_tags,
            deleted_hashes=deleted_hashes,
        )
    else:
        # Full rebuild: Build FAISS indices with content-hash IDs
        indices, faiss_id_lookup = trainer.build_faiss_indices(
            embeddings,
            df=df,
            indices_to_build=indices_to_build
        )

    # Save everything (including RAGSystem-compatible files and FAISS ID lookup)
    metadata = trainer.save_artifacts(
        indices, embeddings, df, models_dir,
        fingerprint=fingerprint,
        question_tag_csv_path=train_file,
        faiss_id_lookup=faiss_id_lookup
    )
    
    # Add incremental mode info to metadata
    if cache_stats:
        metadata['incremental_update'] = {
            'cached_questions': cache_stats.cached_questions,
            'new_questions': cache_stats.new_questions,
            'deleted_questions': cache_stats.deleted_questions,
            'tags_updated': list(cache_stats.tags_updated),
            'embedding_time_saved_estimate': cache_stats.embedding_time_saved_estimate,
        }
    
    if update_stats:
        metadata['faiss_incremental_update'] = {
            'initial_index_size': update_stats['initial_count'],
            'final_index_size': update_stats['final_count'],
            'vectors_added': update_stats['added_count'],
            'vectors_removed': update_stats['deleted_count'],
            'tags_with_additions': update_stats['tags_with_additions'],
            'tags_with_deletions': update_stats['tags_with_deletions'],
        }
    
    # Re-save metadata with incremental info
    if cache_stats or update_stats:
        with open(models_dir / "sts_metadata.json", 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

    # Summary
    print("\n" + "=" * 80)
    print("[OK] STS TRAINING COMPLETE!")
    print("=" * 80)
    print(f"\nModels saved to: {models_dir}")
    print(f"\nStatistics:")
    print(f"  Questions:        {metadata['num_questions']:,}")
    print(f"  Tags:             {metadata['num_tags']}")
    print(f"  Embedding dim:    {metadata['embedding_dim']}")
    print(f"  Indices created:  {len(indices)}")
    
    if cache_stats:
        print(f"\nIncremental Update:")
        print(f"  Cached (reused):  {cache_stats.cached_questions:,}")
        print(f"  New (embedded):   {cache_stats.new_questions:,}")
        print(f"  Deleted:          {cache_stats.deleted_questions:,}")
        if cache_stats.embedding_time_saved_estimate > 0:
            mins_saved = cache_stats.embedding_time_saved_estimate / 60
            print(f"  Est. time saved:  {mins_saved:.1f} minutes")

    print(f"\nIndices built:")
    for name, size in metadata['indices'].items():
        print(f"  {name:25s}: {size:,} vectors")

    print("\n" + "=" * 80)
    
    return metadata


if __name__ == '__main__':
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Build FAISS indices for STS component',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Build all indices (default - full rebuild)
  python build_faiss_indices.py --all

  # Incremental update (only embed new/changed questions)
  python build_faiss_indices.py --incremental

  # Force full rebuild ignoring all caches
  python build_faiss_indices.py --force

  # Build only global index
  python build_faiss_indices.py --global

Performance Tips:
  - Use --incremental for daily dataset updates (fastest)
  - Use --force when changing embedding model or config
  - Cache is stored in full_dataset/models/semantic/embedding_cache/
        """
    )

    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        '--all',
        action='store_true',
        help='Build the global index (default)'
    )
    group.add_argument(
        '--global',
        action='store_true',
        dest='global_only',
        help='Alias for --all (global index only)'
    )
    group.add_argument(
        '--indices',
        nargs='+',
        metavar='INDEX',
        help='Compatibility flag; only "global" is supported'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Ignore ALL caches and rebuild from scratch (clears embedding cache)'
    )
    parser.add_argument(
        '--incremental',
        action='store_true',
        help='Incremental update: only embed new/changed questions (fastest for dataset updates)'
    )

    args = parser.parse_args()

    # Determine which indices to build
    if args.global_only:
        indices_to_build = 'global'
    elif args.indices:
        indices_to_build = args.indices
    else:
        # Default: build all
        indices_to_build = 'all'

    train_sts(
        indices_to_build=indices_to_build,
        force=args.force,
        incremental=args.incremental,
    )
