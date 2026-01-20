# -*- coding: utf-8 -*-
"""
Tests for editing questions incrementally.

These tests verify that:
- Editing question text (same tag) is detected as delete+add
- Moving a question to a different tag works correctly
"""

import pytest


class TestIncrementalEdit:
    """Test cases for editing questions."""

    @pytest.mark.slow
    def test_edit_question_text(self, backup_csv, helper):
        """
        Test editing question text while keeping same tag.

        An edit is detected as delete old + add new (since hash changes).

        Verifies:
        - Stats show "1 new, 1 deleted" (edit = delete + add)
        - FAISS ntotal unchanged (1 removed, 1 added)
        """
        # Get a question to edit
        questions = helper.get_questions_for_tag("account_locked")
        if not questions:
            pytest.skip("No questions found for tag 'account_locked'")

        old_question = questions[0]
        new_question = old_question + " (সম্পাদিত)"

        # Get initial state
        initial_faiss = helper.get_faiss_ntotal()
        initial_cache = helper.get_cache_stats()

        # Edit the question
        helper.edit_row(old_question, new_question)

        # Run incremental build
        stats = helper.run_incremental_build()

        # Verify build succeeded
        assert stats.success, f"Build failed: {stats.stderr}"

        # Verify stats (edit = 1 delete + 1 add)
        assert stats.new_questions == 1, f"Expected 1 new, got {stats.new_questions}"
        assert stats.deleted_questions == 1, f"Expected 1 deleted, got {stats.deleted_questions}"

        # Verify FAISS ntotal unchanged
        final_faiss = helper.get_faiss_ntotal()
        assert final_faiss == initial_faiss, (
            f"FAISS ntotal changed: was {initial_faiss}, now {final_faiss}"
        )

        # Verify cache entries unchanged (net zero)
        final_cache = helper.get_cache_stats()
        assert final_cache["cache_entries"] == initial_cache["cache_entries"]

    @pytest.mark.slow
    def test_move_question_to_different_tag(self, backup_csv, helper):
        """
        Test moving a question from one tag to another.

        Verifies:
        - Stats show "1 new, 1 deleted"
        - Source tag's npz decreased by 1
        - Destination tag's npz increased by 1
        """
        # Get a question from account_locked
        source_tag = "account_locked"
        dest_tag = "password_reset"

        questions = helper.get_questions_for_tag(source_tag)
        if not questions:
            pytest.skip(f"No questions found for tag '{source_tag}'")

        question_to_move = questions[0]

        # Get initial npz shapes
        initial_source_shape = helper.get_npz_shape(source_tag)
        initial_dest_shape = helper.get_npz_shape(dest_tag)

        if initial_source_shape is None or initial_dest_shape is None:
            pytest.skip("Required tag NPZ files not found")

        # Move the question
        helper.change_tag(question_to_move, dest_tag)

        # Run incremental build
        stats = helper.run_incremental_build()

        # Verify build succeeded
        assert stats.success, f"Build failed: {stats.stderr}"

        # Verify stats
        assert stats.new_questions == 1
        assert stats.deleted_questions == 1

        # Verify npz file changes
        # Note: The current implementation re-embeds entire tags when changed
        # so we just verify the final counts are correct
        final_source_shape = helper.get_npz_shape(source_tag)
        final_dest_shape = helper.get_npz_shape(dest_tag)

        assert final_source_shape[0] == initial_source_shape[0] - 1, (
            f"Source tag should have 1 fewer embedding"
        )
        assert final_dest_shape[0] == initial_dest_shape[0] + 1, (
            f"Dest tag should have 1 more embedding"
        )

    @pytest.mark.slow
    def test_edit_multiple_questions(self, backup_csv, helper):
        """
        Test editing multiple questions at once.

        Verifies:
        - Stats show correct counts (N new, N deleted for N edits)
        """
        # Get multiple questions to edit
        questions = helper.get_questions_for_tag("account_locked")[:3]
        if len(questions) < 3:
            pytest.skip("Not enough questions for this test")

        edit_count = len(questions)

        # Edit all questions
        for q in questions:
            helper.edit_row(q, q + " (সম্পাদিত)")

        # Run incremental build
        stats = helper.run_incremental_build()

        # Verify build succeeded
        assert stats.success, f"Build failed: {stats.stderr}"

        # Verify stats
        assert stats.new_questions == edit_count
        assert stats.deleted_questions == edit_count
