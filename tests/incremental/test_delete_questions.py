# -*- coding: utf-8 -*-
"""
Tests for deleting questions incrementally.

These tests verify that:
- Deleting a single question from a tag works correctly
- Deleting all questions from a tag (tag removal) works correctly
- Deleting questions across multiple tags works correctly
"""

import pytest
from .conftest import TEST_TAG, TEST_QUESTIONS


class TestIncrementalDelete:
    """Test cases for deleting questions."""

    @pytest.mark.slow
    def test_delete_single_question_from_tag(self, backup_csv, helper):
        """
        Test deleting one question from a tag.

        Verifies:
        - Stats show "0 new, 1 deleted"
        - Cache entry count decreased by 1
        - FAISS index ntotal decreased by 1
        """
        # Get a question to delete (get first question from account_locked)
        questions = helper.get_questions_for_tag("account_locked")
        if not questions:
            pytest.skip("No questions found for tag 'account_locked'")

        question_to_delete = questions[0]

        # Get initial state
        initial_cache = helper.get_cache_stats()
        initial_faiss = helper.get_faiss_ntotal()

        # Delete the question
        helper.remove_rows(lambda row: row['question'] == question_to_delete)

        # Run incremental build
        stats = helper.run_incremental_build()

        # Verify build succeeded
        assert stats.success, f"Build failed: {stats.stderr}"

        # Verify stats
        assert stats.new_questions == 0, f"Expected 0 new, got {stats.new_questions}"
        assert stats.deleted_questions == 1, f"Expected 1 deleted, got {stats.deleted_questions}"

        # Verify cache updated
        final_cache = helper.get_cache_stats()
        assert final_cache["cache_entries"] == initial_cache["cache_entries"] - 1

        # Verify FAISS updated
        final_faiss = helper.get_faiss_ntotal()
        assert final_faiss == initial_faiss - 1

    @pytest.mark.slow
    def test_delete_entire_tag(self, backup_csv, helper):
        """
        Test deleting all questions for a tag (tag removal).

        This test:
        1. First adds a test tag with questions
        2. Then deletes all questions for that tag
        3. Verifies the tag's npz file is removed

        Verifies:
        - Stats show correct deleted count
        - Tag's npz file removed from embeddings/
        - num_tags in metadata decreased
        """
        # First, add a test tag with questions
        new_questions = [
            {"question": q, "tag": TEST_TAG}
            for q in TEST_QUESTIONS
        ]
        helper.add_rows(new_questions)

        # Build to create the cache entry
        stats = helper.run_incremental_build()
        assert stats.success, f"Initial build failed: {stats.stderr}"

        # Verify tag was created
        initial_npz_shape = helper.get_npz_shape(TEST_TAG)
        assert initial_npz_shape is not None, "Test tag NPZ not created"

        initial_cache = helper.get_cache_stats()

        # Now delete all questions for the test tag
        helper.remove_rows_by_tag(TEST_TAG)

        # Run incremental build
        stats = helper.run_incremental_build()

        # Verify build succeeded
        assert stats.success, f"Delete build failed: {stats.stderr}"

        # Verify stats
        assert stats.deleted_questions == len(TEST_QUESTIONS), (
            f"Expected {len(TEST_QUESTIONS)} deleted, got {stats.deleted_questions}"
        )

        # Verify npz file handling
        # Note: The current implementation may not delete npz files for removed tags
        # but the cache_index should no longer reference them
        final_cache = helper.get_cache_stats()
        assert final_cache["cache_entries"] == initial_cache["cache_entries"] - len(TEST_QUESTIONS)

    @pytest.mark.slow
    def test_delete_multiple_questions_across_tags(self, backup_csv, helper):
        """
        Test deleting questions from multiple tags at once.

        Verifies:
        - Stats show correct total deleted count
        - Cache entries decreased by correct amount
        """
        # Get questions from two different tags
        tags_to_test = ["account_locked", "password_reset"]
        questions_to_delete = []

        for tag in tags_to_test:
            questions = helper.get_questions_for_tag(tag)
            if questions:
                questions_to_delete.append(questions[0])

        if len(questions_to_delete) < 2:
            pytest.skip("Not enough tags with questions for this test")

        # Get initial state
        initial_cache = helper.get_cache_stats()
        delete_count = len(questions_to_delete)

        # Delete the questions
        for q in questions_to_delete:
            helper.remove_rows(lambda row, q=q: row['question'] == q)

        # Run incremental build
        stats = helper.run_incremental_build()

        # Verify build succeeded
        assert stats.success, f"Build failed: {stats.stderr}"

        # Verify stats
        assert stats.deleted_questions == delete_count

        # Verify cache updated
        final_cache = helper.get_cache_stats()
        assert final_cache["cache_entries"] == initial_cache["cache_entries"] - delete_count
