# -*- coding: utf-8 -*-
"""
End-to-end tests for incremental embedding system.

These tests verify the full cycle:
- Add questions, search, delete questions
- Server startup after changes
"""

import subprocess
import sys
import time
import pytest
from pathlib import Path
from .conftest import TEST_TAG, TEST_QUESTIONS


class TestEndToEnd:
    """End-to-end test cases."""

    @pytest.mark.slow
    def test_full_cycle_add_search_delete(self, backup_csv, helper):
        """
        Test full cycle: add questions, verify index, delete questions.

        1. Add test questions with unique tag
        2. Run incremental build
        3. Verify FAISS index updated
        4. Delete all test tag rows
        5. Run incremental build
        6. Verify FAISS index updated
        """
        # Phase 1: Add questions
        initial_faiss = helper.get_faiss_ntotal()

        new_questions = [
            {"question": q, "tag": TEST_TAG}
            for q in TEST_QUESTIONS
        ]
        helper.add_rows(new_questions)

        # Build after add
        stats = helper.run_incremental_build()
        assert stats.success, f"Add build failed: {stats.stderr}"
        assert stats.new_questions == len(TEST_QUESTIONS)

        # Verify FAISS updated
        after_add_faiss = helper.get_faiss_ntotal()
        assert after_add_faiss == initial_faiss + len(TEST_QUESTIONS), (
            f"After add: expected {initial_faiss + len(TEST_QUESTIONS)}, got {after_add_faiss}"
        )

        # Phase 2: Delete questions
        helper.remove_rows_by_tag(TEST_TAG)

        # Build after delete
        stats = helper.run_incremental_build()
        assert stats.success, f"Delete build failed: {stats.stderr}"
        assert stats.deleted_questions == len(TEST_QUESTIONS)

        # Verify FAISS back to original
        final_faiss = helper.get_faiss_ntotal()
        assert final_faiss == initial_faiss, (
            f"After delete: expected {initial_faiss}, got {final_faiss}"
        )

    @pytest.mark.slow
    def test_server_startup_with_valid_index(self, helper):
        """
        Test that server starts successfully when index is valid.

        Verifies:
        - Preflight check passes
        - No "index stale" error
        """
        # First ensure the index is up-to-date
        stats = helper.run_incremental_build()
        if not stats.success:
            pytest.skip("Could not build index for test")

        # Try starting the server briefly
        project_root = helper.project_root

        cmd = [
            sys.executable,
            "-c",
            """
import sys
sys.path.insert(0, '.')

# Import just enough to trigger preflight check
from e5.preflight_check import PreflightChecker
from pathlib import Path

checker = PreflightChecker(Path('.'))
exit_code = checker.run()
print(f"PREFLIGHT_RESULT: {exit_code}")
sys.exit(exit_code)
"""
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(project_root),
            timeout=120
        )

        # Check preflight passed
        assert "PREFLIGHT_RESULT: 0" in result.stdout, (
            f"Preflight failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"
        )

    @pytest.mark.slow
    def test_index_stale_detection(self, backup_csv, helper):
        """
        Test that stale index is detected correctly.

        Verifies:
        - Adding a question without rebuild causes checksum mismatch
        - System detects the mismatch
        """
        # Add a question without rebuilding
        helper.add_rows([{"question": "প্রশ্ন যা ইন্ডেক্সে নেই", "tag": "account_locked"}])

        # Try to verify checksum (this simulates what RAGSystem does)
        project_root = helper.project_root

        cmd = [
            sys.executable,
            "-c",
            """
import sys
sys.path.insert(0, '.')

from pathlib import Path
from e5.fingerprint_utils import compute_dataset_fingerprint

# Compute current fingerprint
csv_path = Path('full_dataset/question_tag.csv')
current = compute_dataset_fingerprint(csv_path)['fingerprint']

# Read saved checksum
checksum_path = Path('full_dataset/models/semantic/ec_faiss_index.bin.checksum')
if checksum_path.exists():
    saved = checksum_path.read_text().strip()
    if saved == current:
        print("CHECKSUM_MATCH: True")
    else:
        print("CHECKSUM_MATCH: False")
        print(f"SAVED: {saved}")
        print(f"CURRENT: {current}")
else:
    print("CHECKSUM_FILE_MISSING")
"""
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(project_root),
            timeout=60
        )

        # Should detect mismatch
        assert "CHECKSUM_MATCH: False" in result.stdout, (
            f"Should detect checksum mismatch:\n{result.stdout}"
        )


class TestPerformance:
    """Performance-related tests."""

    @pytest.mark.slow
    def test_incremental_faster_than_full(self, backup_csv, helper):
        """
        Test that incremental build is faster than full rebuild.

        This test adds a small number of questions and verifies
        that incremental build completes quickly.
        """
        # Add a few test questions
        new_questions = [
            {"question": f"দ্রুততা পরীক্ষা প্রশ্ন {i}", "tag": TEST_TAG}
            for i in range(5)
        ]
        helper.add_rows(new_questions)

        # Time the incremental build
        start = time.time()
        stats = helper.run_incremental_build()
        elapsed = time.time() - start

        assert stats.success, f"Build failed: {stats.stderr}"

        # Incremental build for 5 questions should be fast
        # (much less than a full rebuild which takes 30+ minutes)
        assert elapsed < 120, (  # 2 minutes max for incremental
            f"Incremental build took {elapsed:.1f}s - too slow for 5 questions"
        )

        # Verify mostly cached
        total = stats.cached_questions + stats.new_questions
        cache_ratio = stats.cached_questions / total if total > 0 else 0
        assert cache_ratio > 0.99, (  # Should be >99% cached
            f"Only {cache_ratio*100:.1f}% cached - expected >99%"
        )
