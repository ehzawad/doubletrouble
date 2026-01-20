# -*- coding: utf-8 -*-
"""
Test fixtures and helpers for incremental embedding tests.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import pytest


@dataclass
class BuildStats:
    """Statistics from incremental build output."""
    cached_questions: int = 0
    new_questions: int = 0
    deleted_questions: int = 0
    tags_updated: int = 0
    success: bool = False
    stdout: str = ""
    stderr: str = ""


class IncrementalTestHelper:
    """Helper for incremental embedding tests."""

    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.csv_path = project_root / "full_dataset" / "question_tag.csv"
        self.cache_dir = project_root / "full_dataset" / "models" / "semantic" / "embedding_cache"
        self.models_dir = project_root / "full_dataset" / "models" / "semantic"
        self.backups: List[Path] = []
        self._original_df: Optional[pd.DataFrame] = None

    def backup_csv(self) -> Path:
        """Create timestamped backup of question_tag.csv."""
        backup = self.csv_path.with_suffix(f".csv.bak.{time.time()}")
        shutil.copy(self.csv_path, backup)
        self.backups.append(backup)

        # Store original data for verification
        if self._original_df is None:
            self._original_df = pd.read_csv(self.csv_path, encoding='utf-8')

        return backup

    def restore_csv(self):
        """Restore most recent backup."""
        if self.backups:
            backup = self.backups.pop()
            shutil.copy(backup, self.csv_path)
            # Clean up backup file
            if backup.exists():
                backup.unlink()

    def cleanup_all_backups(self):
        """Remove all backup files."""
        for backup in self.backups:
            if backup.exists():
                backup.unlink()
        self.backups.clear()

    def add_rows(self, rows: List[Dict[str, str]]):
        """
        Add rows to CSV.

        Args:
            rows: List of dicts with 'question' and 'tag' keys
        """
        df = pd.read_csv(self.csv_path, encoding='utf-8')
        new_df = pd.DataFrame(rows)
        combined = pd.concat([df, new_df], ignore_index=True)
        combined.to_csv(self.csv_path, index=False, encoding='utf-8')

    def remove_rows(self, condition: Callable[[pd.Series], bool]):
        """
        Remove rows matching condition.

        Args:
            condition: Lambda function taking a row and returning True to remove
        """
        df = pd.read_csv(self.csv_path, encoding='utf-8')
        df = df[~df.apply(condition, axis=1)]
        df.to_csv(self.csv_path, index=False, encoding='utf-8')

    def remove_rows_by_tag(self, tag: str):
        """Remove all rows with the given tag."""
        self.remove_rows(lambda row: row['tag'] == tag)

    def edit_row(self, old_question: str, new_question: str):
        """Edit question text (keeping same tag)."""
        df = pd.read_csv(self.csv_path, encoding='utf-8')
        mask = df['question'] == old_question
        if not mask.any():
            raise ValueError(f"Question not found: {old_question[:50]}...")
        df.loc[mask, 'question'] = new_question
        df.to_csv(self.csv_path, index=False, encoding='utf-8')

    def change_tag(self, question: str, new_tag: str):
        """Move a question to a different tag."""
        df = pd.read_csv(self.csv_path, encoding='utf-8')
        mask = df['question'] == question
        if not mask.any():
            raise ValueError(f"Question not found: {question[:50]}...")
        df.loc[mask, 'tag'] = new_tag
        df.to_csv(self.csv_path, index=False, encoding='utf-8')

    def get_csv_row_count(self) -> int:
        """Get current row count in CSV."""
        df = pd.read_csv(self.csv_path, encoding='utf-8')
        return len(df)

    def get_tag_count(self) -> int:
        """Get unique tag count in CSV."""
        df = pd.read_csv(self.csv_path, encoding='utf-8')
        return df['tag'].nunique()

    def get_questions_for_tag(self, tag: str) -> List[str]:
        """Get all questions for a specific tag."""
        df = pd.read_csv(self.csv_path, encoding='utf-8')
        return df[df['tag'] == tag]['question'].tolist()

    def run_incremental_build(self, timeout: int = 600) -> BuildStats:
        """
        Run incremental build and return stats.

        Args:
            timeout: Timeout in seconds (default 10 minutes)

        Returns:
            BuildStats with parsed output
        """
        cmd = [
            sys.executable,
            str(self.project_root / "e5" / "training" / "build_faiss_indices.py"),
            "--incremental"
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(self.project_root),
            timeout=timeout
        )

        return self._parse_build_output(result)

    def _parse_build_output(self, result: subprocess.CompletedProcess) -> BuildStats:
        """Parse build script output for statistics."""
        stats = BuildStats(
            success=result.returncode == 0,
            stdout=result.stdout,
            stderr=result.stderr
        )

        output = result.stdout + result.stderr

        # Parse incremental stats from output
        # Example: "Cache analysis: 59643 cached, 1 new, 0 deleted"
        import re

        cache_match = re.search(r'(\d+)\s+cached', output)
        if cache_match:
            stats.cached_questions = int(cache_match.group(1))

        new_match = re.search(r'(\d+)\s+new', output)
        if new_match:
            stats.new_questions = int(new_match.group(1))

        deleted_match = re.search(r'(\d+)\s+deleted', output)
        if deleted_match:
            stats.deleted_questions = int(deleted_match.group(1))

        tags_match = re.search(r'Tags\s+updated:\s*(\d+)', output)
        if tags_match:
            stats.tags_updated = int(tags_match.group(1))

        return stats

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get current cache statistics."""
        result = {
            "num_questions": 0,
            "num_tags": 0,
            "cache_entries": 0,
            "npz_files": 0,
            "npz_file_list": []
        }

        metadata_path = self.cache_dir / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            result["num_questions"] = metadata.get("num_cached_questions", 0)
            result["num_tags"] = metadata.get("num_tags", 0)

        cache_index_path = self.cache_dir / "cache_index.json"
        if cache_index_path.exists():
            with open(cache_index_path, 'r', encoding='utf-8') as f:
                cache_index = json.load(f)
            result["cache_entries"] = len(cache_index)

        embeddings_dir = self.cache_dir / "embeddings"
        if embeddings_dir.exists():
            npz_files = list(embeddings_dir.glob("*.npz"))
            result["npz_files"] = len(npz_files)
            result["npz_file_list"] = [f.stem for f in npz_files]

        return result

    def get_npz_shape(self, tag: str) -> Optional[tuple]:
        """Get shape of embeddings for a tag."""
        npz_path = self.cache_dir / "embeddings" / f"{self._sanitize_filename(tag)}.npz"
        if not npz_path.exists():
            return None
        data = np.load(npz_path)
        return data['embeddings'].shape

    def get_faiss_ntotal(self) -> int:
        """Get total vectors in FAISS index."""
        try:
            import faiss
            index_path = self.models_dir / "faiss_index_global.index"
            if not index_path.exists():
                return 0
            index = faiss.read_index(str(index_path))
            return index.ntotal
        except Exception:
            return -1

    def get_metadata(self) -> Dict[str, Any]:
        """Get FAISS metadata."""
        metadata_path = self.models_dir / "sts_metadata.json"
        if not metadata_path.exists():
            return {}
        with open(metadata_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def get_faiss_id_lookup(self) -> Dict[str, Any]:
        """Get FAISS ID lookup (content-hash based)."""
        lookup_path = self.models_dir / "faiss_id_lookup.json"
        if not lookup_path.exists():
            return {}
        with open(lookup_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def verify_faiss_consistency(self) -> bool:
        """Verify FAISS index matches metadata."""
        try:
            metadata = self.get_metadata()
            faiss_total = self.get_faiss_ntotal()

            if faiss_total < 0:
                return False

            return faiss_total == metadata.get("num_questions", -1)
        except Exception:
            return False

    def verify_cache_consistency(self) -> Dict[str, Any]:
        """
        Verify cache_index.json matches per-tag .npz files.

        Returns dict with verification results.
        """
        result = {
            "consistent": True,
            "issues": [],
            "tag_counts": {}
        }

        cache_index_path = self.cache_dir / "cache_index.json"
        if not cache_index_path.exists():
            result["consistent"] = False
            result["issues"].append("cache_index.json not found")
            return result

        with open(cache_index_path, 'r', encoding='utf-8') as f:
            cache_index = json.load(f)

        # Count entries per tag
        tag_counts = {}
        for entry in cache_index.values():
            tag = entry.get('tag')
            if tag:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1

        result["tag_counts"] = tag_counts

        # Verify each tag's npz file
        embeddings_dir = self.cache_dir / "embeddings"
        for tag, count in tag_counts.items():
            npz_path = embeddings_dir / f"{self._sanitize_filename(tag)}.npz"

            if not npz_path.exists():
                result["consistent"] = False
                result["issues"].append(f"Missing npz file for tag '{tag}'")
                continue

            try:
                data = np.load(npz_path)
                npz_count = data['embeddings'].shape[0]

                if npz_count != count:
                    result["consistent"] = False
                    result["issues"].append(
                        f"Tag '{tag}': cache_index has {count} entries, "
                        f"npz has {npz_count} embeddings"
                    )
            except Exception as e:
                result["consistent"] = False
                result["issues"].append(f"Error loading npz for tag '{tag}': {e}")

        # Check for orphaned npz files
        if embeddings_dir.exists():
            for npz_file in embeddings_dir.glob("*.npz"):
                tag_name = npz_file.stem
                # Try to find this tag in tag_counts
                found = False
                for tag in tag_counts:
                    if self._sanitize_filename(tag) == tag_name:
                        found = True
                        break
                if not found:
                    result["issues"].append(f"Orphaned npz file: {npz_file.name}")

        return result

    @staticmethod
    def _sanitize_filename(tag: str) -> str:
        """Sanitize tag name for use as filename (matches embedding_cache.py)."""
        safe = tag.replace('/', '_').replace('\\', '_').replace(':', '_')
        safe = safe.replace('<', '_').replace('>', '_').replace('|', '_')
        safe = safe.replace('"', '_').replace('?', '_').replace('*', '_')
        return safe


@pytest.fixture
def helper():
    """Create test helper instance."""
    project_root = Path(__file__).resolve().parents[2]
    return IncrementalTestHelper(project_root)


@pytest.fixture
def backup_csv(helper):
    """
    Fixture that backs up CSV before test and restores after.

    Usage:
        def test_something(backup_csv, helper):
            helper.add_rows([...])
            # test stuff
            # CSV is automatically restored after test
    """
    helper.backup_csv()
    yield helper
    helper.restore_csv()
    helper.cleanup_all_backups()


# Test data constants
TEST_TAG = "incremental_test_tag"
TEST_QUESTIONS = [
    "এটি একটি পরীক্ষামূলক প্রশ্ন ১",
    "এটি একটি পরীক্ষামূলক প্রশ্ন ২",
    "এটি একটি পরীক্ষামূলক প্রশ্ন ৩",
]
