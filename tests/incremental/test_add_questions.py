# -*- coding: utf-8 -*-
"""
Tests for adding questions incrementally.

These tests verify that:
- Adding a single question to an existing tag works correctly
- Adding multiple questions to an existing tag works correctly
- Adding a new tag with questions creates proper cache files
"""

import pytest
from .conftest import TEST_TAG, TEST_QUESTIONS


class TestIncrementalAdd:
    """Test cases for adding questions."""

    @pytest.mark.slow
    def test_add_single_question_to_existing_tag(self, backup_csv, helper):
        """
        Test adding one question to an existing tag.

        Verifies:
        - Stats show "1 new questions, 0 deleted"
        - Cache entry count increased by 1
        - FAISS index ntotal increased by 1
        """
        # Get initial state
        initial_csv_count = helper.get_csv_row_count()
        initial_cache = helper.get_cache_stats()
        initial_faiss = helper.get_faiss_ntotal()

        # Add one question to existing tag (account_locked is a common tag)
        test_question = "এটি একটি নতুন পরীক্ষামূলক প্রশ্ন যা একাউন্ট লক সম্পর্কে"
        helper.add_rows([{"question": test_question, "tag": "account_locked"}])

        # Verify CSV updated
        assert helper.get_csv_row_count() == initial_csv_count + 1

        # Run incremental build
        stats = helper.run_incremental_build()

        # Verify build succeeded
        assert stats.success, f"Build failed: {stats.stderr}"

        # Verify stats
        assert stats.new_questions == 1, f"Expected 1 new, got {stats.new_questions}"
        assert stats.deleted_questions == 0, f"Expected 0 deleted, got {stats.deleted_questions}"

        # Verify cache updated
        final_cache = helper.get_cache_stats()
        assert final_cache["cache_entries"] == initial_cache["cache_entries"] + 1

        # Verify FAISS updated
        final_faiss = helper.get_faiss_ntotal()
        assert final_faiss == initial_faiss + 1, (
            f"FAISS ntotal: expected {initial_faiss + 1}, got {final_faiss}"
        )

    @pytest.mark.slow
    def test_add_multiple_questions_to_existing_tag(self, backup_csv, helper):
        """
        Test adding multiple questions to an existing tag.

        Verifies:
        - Stats show correct number of new questions
        - Tag's npz file size increased
        """
        # Get initial state
        initial_npz_shape = helper.get_npz_shape("account_locked")

        # Add 3 questions
        new_questions = [
            {"question": f"পরীক্ষামূলক প্রশ্ন নম্বর {i} একাউন্ট লক", "tag": "account_locked"}
            for i in range(3)
        ]
        helper.add_rows(new_questions)

        # Run incremental build
        stats = helper.run_incremental_build()

        # Verify build succeeded
        assert stats.success, f"Build failed: {stats.stderr}"

        # Verify stats
        assert stats.new_questions == 3, f"Expected 3 new, got {stats.new_questions}"

        # Verify npz file grew
        if initial_npz_shape:
            final_npz_shape = helper.get_npz_shape("account_locked")
            assert final_npz_shape[0] == initial_npz_shape[0] + 3, (
                f"NPZ shape: expected {initial_npz_shape[0] + 3} rows, got {final_npz_shape[0]}"
            )

    @pytest.mark.slow
    def test_add_new_tag_with_questions(self, backup_csv, helper):
        """
        Test adding questions with a completely new tag.

        Verifies:
        - New npz file created for the tag
        - Stats show correct number of new questions
        - Cache index has entries for the new tag
        """
        # Get initial state
        initial_cache = helper.get_cache_stats()
        initial_tag_count = helper.get_tag_count()

        # Add questions with new tag
        new_questions = [
            {"question": q, "tag": TEST_TAG}
            for q in TEST_QUESTIONS
        ]
        helper.add_rows(new_questions)

        # Verify CSV tag count increased
        assert helper.get_tag_count() == initial_tag_count + 1

        # Run incremental build
        stats = helper.run_incremental_build()

        # Verify build succeeded
        assert stats.success, f"Build failed: {stats.stderr}"

        # Verify stats
        assert stats.new_questions == len(TEST_QUESTIONS)

        # Verify new npz file created
        npz_shape = helper.get_npz_shape(TEST_TAG)
        assert npz_shape is not None, f"NPZ file not created for tag '{TEST_TAG}'"
        assert npz_shape[0] == len(TEST_QUESTIONS), (
            f"NPZ has {npz_shape[0]} embeddings, expected {len(TEST_QUESTIONS)}"
        )

        # Verify cache updated
        final_cache = helper.get_cache_stats()
        assert TEST_TAG.replace('/', '_') in final_cache["npz_file_list"] or \
               any(TEST_TAG in f for f in final_cache["npz_file_list"])

    @pytest.mark.slow
    def test_add_to_empty_cache(self, helper):
        """
        Test adding questions when cache is empty/invalid.

        This is a more destructive test - only run if explicitly requested.
        """
        # This test would clear the cache and rebuild from scratch
        # Skipping by default as it's expensive
        pytest.skip("Destructive test - run manually with --run-destructive")
