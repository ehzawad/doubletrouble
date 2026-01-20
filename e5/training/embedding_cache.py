# -*- coding: utf-8 -*-
"""
Incremental Embedding Cache System

Caches embeddings per-tag to enable incremental updates.
When the dataset changes, only new/modified questions are re-embedded.

Cache Structure:
    full_dataset/models/semantic/embedding_cache/
        ├── cache_index.json          # Master index: question_hash -> (tag, row_idx)
        ├── embeddings/
        │   ├── account_locked.npz    # Per-tag embeddings
        │   ├── card_issue.npz
        │   └── ...
        └── metadata.json             # Model config, embedding dim, etc.
"""

import hashlib
import json
import logging
import os
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_question_hash(question: str, tag: str) -> str:
    """
    Compute a stable hash for a question-tag pair.
    
    Uses SHA256 truncated to 32 chars for strong collision resistance
    while keeping the hash reasonably compact.
    """
    content = f"{question.strip()}||{tag.strip()}"
    return hashlib.sha256(content.encode('utf-8')).hexdigest()[:32]


@dataclass
class CacheStats:
    """Statistics about cache update operation."""
    total_questions: int = 0
    cached_questions: int = 0
    new_questions: int = 0
    modified_questions: int = 0
    deleted_questions: int = 0
    tags_updated: Set[str] = field(default_factory=set)
    tags_deleted: Dict[str, int] = field(default_factory=dict)  # tag -> deleted count
    embedding_time_saved_estimate: float = 0.0  # seconds
    # For incremental FAISS updates - stores the actual deleted hashes and new question info
    deleted_hashes: Set[str] = field(default_factory=set)  # question hashes that were deleted
    new_questions_list: List[str] = field(default_factory=list)  # new question texts
    new_tags_list: List[str] = field(default_factory=list)  # tags for new questions


@dataclass
class EmbeddingCacheConfig:
    """Configuration for embedding cache."""
    cache_dir: Path
    embedding_model: str
    embedding_dim: int
    normalize_embeddings: bool = True
    
    @property
    def embeddings_dir(self) -> Path:
        return self.cache_dir / "embeddings"
    
    @property
    def cache_index_path(self) -> Path:
        return self.cache_dir / "cache_index.json"
    
    @property
    def metadata_path(self) -> Path:
        return self.cache_dir / "metadata.json"


class EmbeddingCache:
    """
    Manages cached embeddings for incremental FAISS index updates.
    
    Key features:
    - Per-tag embedding storage for granular updates
    - Content-based hashing to detect changes
    - Automatic cache invalidation on model/config changes
    """
    
    def __init__(self, config: EmbeddingCacheConfig):
        self.config = config
        self._cache_index: Dict[str, Dict] = {}  # question_hash -> {tag, idx, question}
        self._tag_embeddings: Dict[str, np.ndarray] = {}  # tag -> embeddings array
        self._tag_questions: Dict[str, List[str]] = {}  # tag -> list of questions
        self._loaded = False
        
    def _ensure_dirs(self):
        """Create cache directories if they don't exist."""
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)
        self.config.embeddings_dir.mkdir(parents=True, exist_ok=True)
        
    def load(self) -> bool:
        """
        Load cache from disk.
        
        Returns:
            True if cache was loaded successfully, False if cache is invalid/missing.
        """
        if self._loaded:
            return True
            
        self._ensure_dirs()
        
        # Check if cache exists
        if not self.config.cache_index_path.exists() or not self.config.metadata_path.exists():
            logger.info("No existing cache found, will create new cache")
            return False
            
        # Load and validate metadata
        try:
            with open(self.config.metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
                
            # Check if model/config matches
            if metadata.get('embedding_model') != self.config.embedding_model:
                logger.warning(
                    f"Cache model mismatch: cached={metadata.get('embedding_model')}, "
                    f"current={self.config.embedding_model}. Invalidating cache."
                )
                return False
                
            if metadata.get('embedding_dim') != self.config.embedding_dim:
                logger.warning(
                    f"Cache embedding dim mismatch: cached={metadata.get('embedding_dim')}, "
                    f"current={self.config.embedding_dim}. Invalidating cache."
                )
                return False
                
            if metadata.get('normalize_embeddings') != self.config.normalize_embeddings:
                logger.warning(
                    f"Cache normalization mismatch. Invalidating cache."
                )
                return False
                
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Failed to read cache metadata: {e}")
            return False
            
        # Load cache index
        try:
            with open(self.config.cache_index_path, 'r', encoding='utf-8') as f:
                self._cache_index = json.load(f)
            logger.info(f"Loaded cache index with {len(self._cache_index)} entries")
        except (json.JSONDecodeError, FileNotFoundError) as e:
            logger.warning(f"Failed to load cache index: {e}")
            return False
            
        self._loaded = True
        return True
        
    def save(self):
        """Save cache index and metadata to disk."""
        self._ensure_dirs()
        
        # Save metadata
        metadata = {
            'embedding_model': self.config.embedding_model,
            'embedding_dim': self.config.embedding_dim,
            'normalize_embeddings': self.config.normalize_embeddings,
            'num_cached_questions': len(self._cache_index),
            'num_tags': len(set(v['tag'] for v in self._cache_index.values())),
            'last_updated': datetime.now().isoformat(),
        }
        
        with open(self.config.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
            
        # Save cache index
        with open(self.config.cache_index_path, 'w', encoding='utf-8') as f:
            json.dump(self._cache_index, f, indent=2, ensure_ascii=False)
            
        logger.info(f"Saved cache: {len(self._cache_index)} questions across {metadata['num_tags']} tags")
        
    def save_tag_embeddings(self, tag: str, embeddings: np.ndarray, questions: List[str]):
        """
        Save embeddings for a specific tag.
        
        Args:
            tag: The tag name
            embeddings: Numpy array of embeddings (n_questions, embedding_dim)
            questions: List of question strings corresponding to embeddings
        """
        self._ensure_dirs()
        
        # Save embeddings as compressed numpy file
        tag_file = self.config.embeddings_dir / f"{self._sanitize_filename(tag)}.npz"
        np.savez_compressed(tag_file, embeddings=embeddings)
        
        # Update in-memory cache
        self._tag_embeddings[tag] = embeddings
        self._tag_questions[tag] = questions
        
        # Update cache index
        for idx, question in enumerate(questions):
            q_hash = compute_question_hash(question, tag)
            self._cache_index[q_hash] = {
                'tag': tag,
                'idx': idx,
                'question': question,  # Store FULL question for hash verification
            }
            
        logger.debug(f"Saved {len(questions)} embeddings for tag '{tag}'")
        
    def load_tag_embeddings(self, tag: str) -> Optional[Tuple[np.ndarray, List[str]]]:
        """
        Load embeddings for a specific tag.
        
        Returns:
            Tuple of (embeddings array, questions list) or None if not found.
        """
        if tag in self._tag_embeddings:
            return self._tag_embeddings[tag], self._tag_questions[tag]
            
        tag_file = self.config.embeddings_dir / f"{self._sanitize_filename(tag)}.npz"
        if not tag_file.exists():
            return None
            
        try:
            data = np.load(tag_file)
            embeddings = data['embeddings']
            
            # Reconstruct questions list from cache index
            questions = []
            tag_entries = [(h, v) for h, v in self._cache_index.items() if v['tag'] == tag]
            tag_entries.sort(key=lambda x: x[1]['idx'])
            questions = [v['question'] for _, v in tag_entries]
            
            self._tag_embeddings[tag] = embeddings
            self._tag_questions[tag] = questions
            
            return embeddings, questions
        except Exception as e:
            logger.warning(f"Failed to load embeddings for tag '{tag}': {e}")
            return None
            
    def get_cached_question_hashes(self) -> Set[str]:
        """Get all cached question hashes."""
        return set(self._cache_index.keys())
        
    def find_changes(
        self, 
        df: pd.DataFrame,
        question_col: str = 'question',
        tag_col: str = 'tag'
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Set[str]]:
        """
        Compare dataset with cache to find new, modified, and deleted questions.
        
        Args:
            df: DataFrame with questions and tags
            question_col: Column name for questions
            tag_col: Column name for tags
            
        Returns:
            Tuple of (new_questions_df, modified_questions_df, deleted_hashes_set)
        """
        if not self._loaded:
            self.load()
            
        # Compute hashes for all current questions
        current_hashes = {}
        for idx, row in df.iterrows():
            q_hash = compute_question_hash(row[question_col], row[tag_col])
            current_hashes[q_hash] = idx
            
        cached_hashes = self.get_cached_question_hashes()
        
        # Find new questions (in current but not in cache)
        new_hashes = set(current_hashes.keys()) - cached_hashes
        new_indices = [current_hashes[h] for h in new_hashes]
        new_df = df.loc[new_indices] if new_indices else pd.DataFrame(columns=df.columns)
        
        # Find deleted questions (in cache but not in current)
        deleted_hashes = cached_hashes - set(current_hashes.keys())
        
        # For now, we don't track "modified" separately since we use content hashing
        # If a question changes, its hash changes, so it appears as new (and old version as deleted)
        modified_df = pd.DataFrame(columns=df.columns)
        
        return new_df, modified_df, deleted_hashes
        
    def remove_deleted_entries(self, deleted_hashes: Set[str]):
        """Remove deleted entries from cache index."""
        for h in deleted_hashes:
            if h in self._cache_index:
                del self._cache_index[h]
    
    def get_deleted_tags_breakdown(self, deleted_hashes: Set[str]) -> Dict[str, int]:
        """Get count of deleted questions per tag (call BEFORE remove_deleted_entries)."""
        from collections import Counter
        tags = []
        for h in deleted_hashes:
            if h in self._cache_index:
                tags.append(self._cache_index[h]['tag'])
        return dict(Counter(tags))
                
    def get_all_embeddings_ordered(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        """
        Get all embeddings in the order matching the dataframe.
        
        This combines cached embeddings with newly computed ones.
        
        Args:
            df: DataFrame with 'question' and 'tag' columns
            
        Returns:
            Tuple of (embeddings array, tags list) in dataframe order
        """
        all_embeddings = []
        all_tags = []
        
        # Group by tag for efficient lookup
        for tag in df['tag'].unique():
            cached = self.load_tag_embeddings(tag)
            if cached is not None:
                embeddings, _ = cached
                # Find rows in df with this tag
                tag_mask = df['tag'] == tag
                tag_indices = df[tag_mask].index.tolist()
                
                for idx in tag_indices:
                    # Find this question in cache
                    question = df.loc[idx, 'question']
                    q_hash = compute_question_hash(question, tag)
                    
                    if q_hash in self._cache_index:
                        cache_entry = self._cache_index[q_hash]
                        emb_idx = cache_entry['idx']
                        all_embeddings.append(embeddings[emb_idx])
                        all_tags.append(tag)
                        
        if all_embeddings:
            return np.stack(all_embeddings), all_tags
        else:
            return np.array([]), []
            
    @staticmethod
    def _sanitize_filename(tag: str) -> str:
        """Sanitize tag name for use as filename."""
        # Replace problematic characters
        safe = tag.replace('/', '_').replace('\\', '_').replace(':', '_')
        safe = safe.replace('<', '_').replace('>', '_').replace('|', '_')
        safe = safe.replace('"', '_').replace('?', '_').replace('*', '_')
        return safe
        
    def clear(self):
        """Clear all cached data."""
        import shutil
        
        if self.config.embeddings_dir.exists():
            shutil.rmtree(self.config.embeddings_dir)
            
        if self.config.cache_index_path.exists():
            self.config.cache_index_path.unlink()
            
        if self.config.metadata_path.exists():
            self.config.metadata_path.unlink()
            
        self._cache_index = {}
        self._tag_embeddings = {}
        self._tag_questions = {}
        self._loaded = False
        
        logger.info("Cache cleared")
        

class IncrementalEmbeddingUpdater:
    """
    Orchestrates incremental embedding updates.
    
    Usage:
        updater = IncrementalEmbeddingUpdater(cache_config, embedding_model)
        stats = updater.update(df)  # Only embeds new/changed questions
        all_embeddings = updater.get_final_embeddings(df)
    """
    
    def __init__(
        self,
        cache: EmbeddingCache,
        embedding_model,  # SentenceTransformer model
        batch_size: int = 128,
        show_progress: bool = True,
        prefix_fn=None,  # Optional function to format questions before embedding
    ):
        self.cache = cache
        self.model = embedding_model
        self.batch_size = batch_size
        self.show_progress = show_progress
        self._new_embeddings: Dict[str, np.ndarray] = {}
        # Default to STS passage prefix for backward compatibility
        from e5.dual_signal_config import E5PrefixConfig
        self.prefix_fn = prefix_fn or E5PrefixConfig.format_sts_passages_batch
        
    def update(
        self,
        df: pd.DataFrame,
        question_col: str = 'question',
        tag_col: str = 'tag',
        preprocess_fn=None,
    ) -> CacheStats:
        """
        Update cache with new/modified questions.
        
        Args:
            df: DataFrame with questions and tags
            question_col: Column name for questions
            tag_col: Column name for tags
            preprocess_fn: Optional function to preprocess questions before embedding
            
        Returns:
            CacheStats with update statistics
        """
        stats = CacheStats(total_questions=len(df))
        
        # Load existing cache
        cache_valid = self.cache.load()
        
        if not cache_valid:
            logger.info("Cache invalid or missing, will embed all questions")
            new_df = df
            deleted_hashes = set()
            stats.new_questions = len(df)
        else:
            # Find changes
            new_df, _, deleted_hashes = self.cache.find_changes(df, question_col, tag_col)
            stats.new_questions = len(new_df)
            stats.deleted_questions = len(deleted_hashes)
            stats.cached_questions = len(df) - len(new_df)
            
            # Estimate time saved (rough: ~0.01s per question on GPU)
            stats.embedding_time_saved_estimate = stats.cached_questions * 0.01
            
        # Get per-tag deletion breakdown BEFORE removing entries
        if deleted_hashes:
            stats.tags_deleted = self.cache.get_deleted_tags_breakdown(deleted_hashes)
        
        # Store deleted hashes for incremental FAISS updates
        stats.deleted_hashes = deleted_hashes
        
        # Store new questions info for incremental FAISS updates
        if len(new_df) > 0:
            stats.new_questions_list = new_df[question_col].tolist()
            stats.new_tags_list = new_df[tag_col].tolist()
        
        logger.info(
            f"Cache analysis: {stats.cached_questions} cached, "
            f"{stats.new_questions} new, {stats.deleted_questions} deleted"
        )
        
        # Log per-tag deletions summary (not every tag - too verbose!)
        if stats.tags_deleted:
            top_deleted = sorted(stats.tags_deleted.items(), key=lambda x: -x[1])[:5]
            top_summary = ", ".join(f"{t}:{c}" for t, c in top_deleted)
            logger.info(f"  Top deleted tags: {top_summary}" + 
                       (f" (+{len(stats.tags_deleted)-5} more)" if len(stats.tags_deleted) > 5 else ""))
        
        # Remove deleted entries from cache
        if deleted_hashes:
            self.cache.remove_deleted_entries(deleted_hashes)
            
        # Generate embeddings for new questions
        if len(new_df) > 0:
            self._embed_new_questions(new_df, question_col, tag_col, preprocess_fn, stats)
            
        # Save updated cache
        self.cache.save()
        
        return stats
        
    def _embed_new_questions(
        self,
        new_df: pd.DataFrame,
        question_col: str,
        tag_col: str,
        preprocess_fn,
        stats: CacheStats,
    ):
        """Generate embeddings for new questions and update cache.
        
        Optimized to batch ALL questions in ONE GPU call, then split by tag for storage.
        This is much more efficient than embedding per-tag (avoids ~460 separate GPU calls).
        """
        logger.info(f"Generating embeddings for {len(new_df)} new questions...")
        
        # Step 1: Prepare ALL questions at once
        # IMPORTANT: Keep ORIGINAL questions for hashing, PREPROCESSED for embedding
        original_questions = new_df[question_col].tolist()
        tags = new_df[tag_col].tolist()
        
        # Apply preprocessing if provided (only for embedding, NOT for hashing!)
        if preprocess_fn:
            questions_for_embedding = [preprocess_fn(q) for q in original_questions]
        else:
            questions_for_embedding = original_questions
        
        # Apply E5 prefix (configurable - defaults to STS passage, can be classifier query)
        questions_formatted = self.prefix_fn(questions_for_embedding)
        
        # Step 2: Embed ALL questions in ONE batch (efficient!)
        logger.info(f"  Encoding {len(questions_formatted)} questions in single batch...")
        all_embeddings = self.model.encode(
            questions_formatted,
            normalize_embeddings=self.cache.config.normalize_embeddings,
            show_progress_bar=self.show_progress,
            batch_size=self.batch_size,
        )
        
        # Step 3: Split by tag and save to per-tag cache files
        # Build index mapping: tag -> list of (idx, ORIGINAL_question) pairs
        # CRITICAL: Use ORIGINAL questions for hashing consistency with find_changes()
        tag_to_indices = {}
        for idx, (question, tag) in enumerate(zip(original_questions, tags)):
            if tag not in tag_to_indices:
                tag_to_indices[tag] = []
            tag_to_indices[tag].append((idx, question))
        
        # Save embeddings per-tag
        logger.info(f"  Saving embeddings to {len(tag_to_indices)} tag cache files...")
        for tag, idx_question_pairs in tag_to_indices.items():
            stats.tags_updated.add(tag)
            
            indices = [pair[0] for pair in idx_question_pairs]
            tag_questions = [pair[1] for pair in idx_question_pairs]
            tag_embeddings = all_embeddings[indices]
            
            # Load existing embeddings for this tag (if any)
            existing = self.cache.load_tag_embeddings(tag)
            
            if existing is not None:
                existing_embeddings, existing_questions = existing
                # Merge new with existing
                final_embeddings = np.vstack([existing_embeddings, tag_embeddings])
                final_questions = existing_questions + tag_questions
            else:
                final_embeddings = tag_embeddings
                final_questions = tag_questions
            
            # Save merged embeddings
            self.cache.save_tag_embeddings(tag, final_embeddings, final_questions)
            
            logger.debug(f"Updated tag '{tag}': {len(tag_embeddings)} new, {len(final_embeddings)} total")
            
    def get_final_embeddings(
        self,
        df: pd.DataFrame,
        question_col: str = 'question',
        tag_col: str = 'tag',
    ) -> np.ndarray:
        """
        Get all embeddings in dataframe order.
        
        This assembles cached embeddings in the correct order for FAISS indexing.
        
        Args:
            df: DataFrame with questions and tags
            
        Returns:
            Numpy array of embeddings (n_questions, embedding_dim)
        """
        embeddings_list = []
        
        for idx, row in df.iterrows():
            question = row[question_col]
            tag = row[tag_col]
            q_hash = compute_question_hash(question, tag)
            
            # Look up in cache
            if q_hash not in self.cache._cache_index:
                raise ValueError(f"Question not in cache: {question[:50]}...")
                
            cache_entry = self.cache._cache_index[q_hash]
            
            # Load tag embeddings if not already loaded
            cached = self.cache.load_tag_embeddings(tag)
            if cached is None:
                raise ValueError(f"Tag embeddings not found: {tag}")
                
            tag_embeddings, _ = cached
            emb_idx = cache_entry['idx']
            embeddings_list.append(tag_embeddings[emb_idx])
            
        return np.stack(embeddings_list)

