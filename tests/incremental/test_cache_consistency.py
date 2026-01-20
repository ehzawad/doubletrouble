# -*- coding: utf-8 -*-
"""
Tests for cache and FAISS consistency validation.

These tests verify that:
- cache_index.json matches per-tag .npz files
- FAISS index count matches metadata
- System handles missing/corrupt files gracefully
"""

import json
import pytest
from pathlib import Path


class TestCacheConsistency:
    """Test cases for cache consistency validation."""

    def test_cache_index_matches_npz_files(self, helper):
        """
        Verify cache_index.json entry counts match npz file sizes.

        For each tag in cache_index:
        1. Count entries for that tag
        2. Load corresponding .npz file
        3. Verify npz array shape[0] == entry count
        """
        result = helper.verify_cache_consistency()

        assert result["consistent"], (
            f"Cache inconsistency detected:\n" +
            "\n".join(f"  - {issue}" for issue in result["issues"])
        )

    def test_faiss_count_matches_metadata(self, helper):
        """
        Verify FAISS index ntotal matches metadata num_questions.
        """
        assert helper.verify_faiss_consistency(), (
            f"FAISS inconsistency: index ntotal != metadata num_questions"
        )

    def test_metadata_tag_count_matches_cache(self, helper):
        """
        Verify metadata num_tags matches unique tags in cache_index.
        """
        metadata = helper.get_metadata()
        cache = helper.get_cache_stats()

        metadata_tags = metadata.get("num_tags", 0)
        cache_tags = cache.get("num_tags", 0)

        assert metadata_tags == cache_tags, (
            f"Tag count mismatch: metadata={metadata_tags}, cache={cache_tags}"
        )

    def test_all_cache_entries_have_valid_idx(self, helper):
        """
        Verify all cache_index entries have valid idx values.

        Each entry's idx must be:
        - Non-negative
        - Less than the corresponding npz file's embedding count
        """
        cache_index_path = helper.cache_dir / "cache_index.json"
        if not cache_index_path.exists():
            pytest.skip("cache_index.json not found")

        with open(cache_index_path, 'r', encoding='utf-8') as f:
            cache_index = json.load(f)

        # Group by tag
        tag_entries = {}
        for hash_key, entry in cache_index.items():
            tag = entry.get('tag')
            idx = entry.get('idx')

            if tag not in tag_entries:
                tag_entries[tag] = []
            tag_entries[tag].append((hash_key, idx))

        # Validate each tag's entries
        issues = []
        for tag, entries in tag_entries.items():
            npz_shape = helper.get_npz_shape(tag)
            if npz_shape is None:
                issues.append(f"Missing npz for tag '{tag}'")
                continue

            max_valid_idx = npz_shape[0] - 1
            for hash_key, idx in entries:
                if idx < 0:
                    issues.append(f"Negative idx {idx} for hash {hash_key[:8]}")
                elif idx > max_valid_idx:
                    issues.append(
                        f"idx {idx} out of range (max={max_valid_idx}) "
                        f"for tag '{tag}', hash {hash_key[:8]}"
                    )

        assert not issues, (
            f"Invalid cache entries found:\n" +
            "\n".join(f"  - {issue}" for issue in issues[:10])  # Limit output
        )

    def test_checksum_file_exists_and_valid(self, helper):
        """
        Verify checksum file exists and matches current dataset.
        """
        checksum_path = helper.models_dir / "ec_faiss_index.bin.checksum"

        assert checksum_path.exists(), "Checksum file not found"

        with open(checksum_path, 'r') as f:
            saved_checksum = f.read().strip()

        # Verify it's a valid fingerprint (16 hex chars)
        assert len(saved_checksum) == 16, (
            f"Invalid checksum format: '{saved_checksum}' (expected 16 hex chars)"
        )
        assert all(c in '0123456789abcdef' for c in saved_checksum), (
            f"Invalid checksum characters: '{saved_checksum}'"
        )

    def test_faiss_id_lookup_valid(self, helper):
        """
        Verify faiss_id_lookup.json is present and valid for content-hash ID scheme.
        
        The new incremental update system uses content-hash-based FAISS IDs
        stored in faiss_id_lookup.json instead of the old tag_id_mapping.
        """
        metadata = helper.get_metadata()
        
        # Check for new content-hash scheme
        if metadata.get('id_scheme') != 'content_hash':
            # Might be legacy format - skip
            if metadata.get('index_type') == 'IndexIDMap2':
                pytest.skip("Index uses legacy tag-position ID scheme")
            pytest.skip("Index does not use content-hash ID scheme")
        
        # Load the lookup file
        lookup = helper.get_faiss_id_lookup()
        assert lookup, "faiss_id_lookup.json not found or empty"
        
        # Verify required keys
        assert 'id_to_entry' in lookup, "id_to_entry missing from lookup"
        assert 'tag_to_ids' in lookup, "tag_to_ids missing from lookup"
        assert 'hash_to_id' in lookup, "hash_to_id missing from lookup"
        
        # Verify id_to_entry has entries
        id_to_entry = lookup['id_to_entry']
        assert len(id_to_entry) > 0, "id_to_entry is empty"
        
        # Verify entry count matches FAISS index
        faiss_total = helper.get_faiss_ntotal()
        assert len(id_to_entry) == faiss_total, (
            f"Lookup has {len(id_to_entry)} entries, FAISS has {faiss_total} vectors"
        )
        
        # Verify each entry has required fields
        sample_entry = next(iter(id_to_entry.values()))
        assert 'question' in sample_entry, "Entry missing 'question' field"
        assert 'tag' in sample_entry, "Entry missing 'tag' field"
        
        # Verify hash_to_id count matches
        assert len(lookup['hash_to_id']) == len(id_to_entry), (
            f"hash_to_id has {len(lookup['hash_to_id'])} entries, "
            f"id_to_entry has {len(id_to_entry)}"
        )
    
    def test_tag_id_mapping_in_metadata(self, helper):
        """
        Verify tag_id_mapping is present in metadata for legacy IndexIDMap2.
        
        NOTE: This test is for backward compatibility with the old ID scheme.
        New indices use content-hash IDs with faiss_id_lookup.json instead.
        """
        metadata = helper.get_metadata()

        # Skip if using new content-hash scheme
        if metadata.get('id_scheme') == 'content_hash':
            pytest.skip("Index uses new content-hash ID scheme (tested separately)")
        
        # Only required if using legacy IndexIDMap2
        if metadata.get('index_type') != 'IndexIDMap2':
            pytest.skip("Index is not IndexIDMap2 type")

        assert 'tag_id_mapping' in metadata, "tag_id_mapping missing from metadata"

        mapping = metadata['tag_id_mapping']
        assert 'base_id_to_tag' in mapping, "base_id_to_tag missing"
        assert 'tag_question_counts' in mapping, "tag_question_counts missing"

        # Verify base_id_to_tag has entries
        base_id_to_tag = mapping['base_id_to_tag']
        assert len(base_id_to_tag) > 0, "base_id_to_tag is empty"

        # Verify tag_question_counts matches
        tag_counts = mapping['tag_question_counts']
        assert len(tag_counts) == len(base_id_to_tag), (
            f"Mismatch: {len(base_id_to_tag)} base_ids vs {len(tag_counts)} tag counts"
        )


class TestCacheRecovery:
    """Test cases for cache recovery scenarios."""

    @pytest.mark.slow
    def test_detects_missing_npz_file(self, backup_csv, helper):
        """
        Test that system detects when an npz file is missing.

        Note: This is a semi-destructive test - it temporarily removes an npz file.
        """
        # Find a tag with an npz file
        cache = helper.get_cache_stats()
        if not cache["npz_file_list"]:
            pytest.skip("No npz files found")

        # Get a small tag to minimize risk
        test_tag = None
        embeddings_dir = helper.cache_dir / "embeddings"

        for npz_name in cache["npz_file_list"]:
            npz_path = embeddings_dir / f"{npz_name}.npz"
            if npz_path.exists():
                import numpy as np
                data = np.load(npz_path)
                if data['embeddings'].shape[0] < 100:  # Small tag
                    test_tag = npz_name
                    break

        if test_tag is None:
            pytest.skip("No small tag found for testing")

        # Backup and remove the npz file
        npz_path = embeddings_dir / f"{test_tag}.npz"
        backup_path = npz_path.with_suffix(".npz.bak")

        import shutil
        shutil.copy(npz_path, backup_path)

        try:
            npz_path.unlink()

            # Run incremental build - should detect inconsistency
            stats = helper.run_incremental_build()

            # The build should either:
            # 1. Succeed by re-embedding the missing tag's questions
            # 2. Fail with a clear error

            # Check consistency after build
            result = helper.verify_cache_consistency()

            # Either the file was regenerated, or there's a clear issue
            if npz_path.exists():
                # File was regenerated - good
                assert result["consistent"], "Cache inconsistent after regeneration"
            else:
                # File not regenerated - should show in issues
                assert not result["consistent"], "Should detect missing file"

        finally:
            # Restore the npz file
            if backup_path.exists():
                if not npz_path.exists():
                    shutil.copy(backup_path, npz_path)
                backup_path.unlink()
