#!/usr/bin/env python3
"""
Preflight validation and auto-rebuild script for EC Bot production pipeline.

SIMPLE PHILOSOPHY:
  - question_tag.csv is the SINGLE SOURCE OF TRUTH
  - One dataset fingerprint controls everything
  - If dataset changes -> force rebuild ALL downstream artifacts
  - FAISS index is built INCREMENTALLY (only new/changed questions)

Usage:
    python e5/preflight_check.py

Exit codes:
    0 - All artifacts valid, safe to start server
    1 - Unrecoverable failure (auto-training attempted but failed)
"""

import sys
import json
import subprocess
from pathlib import Path
from typing import Dict, Any
import logging
import hashlib

# Add parent directory to path to import fingerprint_utils
sys.path.insert(0, str(Path(__file__).parent))

from fingerprint_utils import (
    compute_dataset_fingerprint,
    compute_ngram_fingerprint,
    compute_classifier_fingerprint,
    validate_artifact_consistency
)
from dataset_validation import (
    DatasetValidationError,
    validate_all_csv_files,
    validate_question_tag_csv,
)
from dual_signal_config import RankerConfig

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s'
)
logger = logging.getLogger(__name__)


class PreflightChecker:
    """
    Validates and auto-rebuilds pipeline artifacts before server startup.
    
    SINGLE SOURCE OF TRUTH: question_tag.csv
    - If dataset fingerprint changes, EVERYTHING gets rebuilt
    - No complex multi-fingerprint tracking
    """

    def __init__(self, project_root: Path = None, pipeline_mode: str = "both"):
        if project_root is None:
            # Assume script is in e5/ directory
            project_root = Path(__file__).parent.parent

        self.project_root = project_root
        self.pipeline_mode = pipeline_mode.lower()
        self.dataset_dir = project_root / "full_dataset"
        
        # THE ONE FILE - no symlinks, no bullshit
        self.dataset_path = self.dataset_dir / "question_tag.csv"
        self.tag_answer_path = self.dataset_dir / "tag_answer.csv"
        
        # Derived artifacts
        self.ngrams_path = self.dataset_dir / "features" / "manual_ngrams.json"
        self.classifier_path = self.dataset_dir / "models" / "tag_classifier" / "unified_tag_classifier.pth"
        self.classifier_metadata_path = self.dataset_dir / "models" / "tag_classifier" / "unified_tag_classifier_metadata.json"
        self.e5_dir = project_root / "e5"
        
        # FAISS index paths
        self.faiss_index_path = self.dataset_dir / "models" / "semantic" / "faiss_index_global.index"
        self.faiss_embeddings_path = self.dataset_dir / "models" / "semantic" / "sts_embeddings.npy"
        self.faiss_metadata_path = self.dataset_dir / "models" / "semantic" / "sts_metadata.json"
        self.faiss_question_mapping_path = self.dataset_dir / "models" / "semantic" / "question_mapping.csv"
        self.embedding_cache_dir = self.dataset_dir / "models" / "semantic" / "embedding_cache"
        
        # Consulate classifier paths
        self.consulate_classifier_path = self.dataset_dir / "models" / "consulate" / "consulate_classifier.pkl"
        self.consulate_threshold_path = self.dataset_dir / "models" / "consulate" / "consulate_classifier_threshold.json"
        self.consulate_training_data_path = self.dataset_dir / "training_data" / "consulate_address_query_train.csv"

        # Tag answers (single source of truth for answers)
        self.tag_answer_path = self.dataset_dir / "tag_answer.json"

    def print_header(self):
        """Print fancy header"""
        logger.info("=" * 80)
        logger.info(" " * 20 + "EC BOT PREFLIGHT CHECK")
        logger.info("=" * 80)
        logger.info("")

    def print_section(self, title: str):
        """Print section header"""
        logger.info("")
        logger.info(f"{'─' * 80}")
        logger.info(f"  {title}")
        logger.info(f"{'─' * 80}")

    def check_dataset(self) -> Dict[str, Any]:
        """Check the ONE dataset file"""
        self.print_section("Checking Dataset")

        if not self.dataset_path.exists():
            logger.error(f"[ERROR] Dataset not found: {self.dataset_path}")
            return None

        try:
            validation = validate_question_tag_csv(self.dataset_path)
            logger.info(
                f"[OK] Dataset parseable ({validation.num_rows:,} rows, {validation.num_tags} tags)"
            )
        except DatasetValidationError as exc:
            logger.error(f"[ERROR] Dataset validation failed: {exc}")
            logger.error("   Fix malformed rows in the dataset.")
            return None

        dataset_info = compute_dataset_fingerprint(self.dataset_path)

        logger.info(f"[OK] Dataset found")
        logger.info(f"   Path: {dataset_info['path']}")
        logger.info(f"   Questions: {dataset_info['num_questions']:,}")
        logger.info(f"   Tags: {dataset_info['num_tags']}")
        logger.info(f"   Fingerprint: {dataset_info['fingerprint']} <- MASTER KEY")

        return dataset_info

    def check_tag_answers(self) -> bool:
        """Validate tag_answer.json exists and is valid JSON."""
        self.print_section("Checking Tag Answers")

        if not self.tag_answer_path.exists():
            logger.error(f"[ERROR] tag_answer.json not found: {self.tag_answer_path}")
            return False

        try:
            with open(self.tag_answer_path, 'r', encoding='utf-8') as f:
                answers = json.load(f)
            logger.info(f"[OK] tag_answer.json valid ({len(answers)} tags)")
            return True
        except json.JSONDecodeError as e:
            logger.error(f"[ERROR] tag_answer.json is not valid JSON: {e}")
            return False

    def check_all_csvs(self) -> Dict[str, Any]:
        """Validate all CSV files in the project to catch malformed rows early."""
        self.print_section("Checking All CSV Files")

        try:
            results = validate_all_csv_files(
                self.project_root,
                exclude={"evaluation_logs", "logs", "e5/models"},  # skip generated logs/models if present
            )
        except DatasetValidationError as exc:
            logger.error(f"[ERROR] CSV validation failed: {exc}")
            return None

        logger.info(f"[OK] Validated {len(results)} CSV files")
        for res in results:
            try:
                rel_path = res.path.relative_to(self.project_root)
            except ValueError:
                rel_path = res.path
            logger.info(
                f"   {rel_path}: {res.num_rows:,} rows, {res.num_columns} columns"
            )

        return {"count": len(results)}

    def check_ngrams(self, dataset_info: Dict[str, Any]) -> Dict[str, Any]:
        """Check n-gram features - regenerate if missing or dataset changed"""
        self.print_section("Checking N-gram Features")

        ngrams_info = compute_ngram_fingerprint(self.ngrams_path)
        current_dataset_fp = dataset_info["fingerprint"]

        # Case 1: N-grams don't exist
        if not ngrams_info["exists"]:
            logger.warning(f"[WARN] N-gram features not found -> will generate")
            return self.regenerate_ngrams(dataset_info)

        # Case 2: Dataset fingerprint changed -> FORCE regenerate
        ngrams_dataset_fp = ngrams_info.get("dataset_fingerprint", "unknown")
        if ngrams_dataset_fp != current_dataset_fp:
            logger.warning(f"[WARN] Dataset changed -> forcing n-gram regeneration")
            logger.info(f"   Built for: {ngrams_dataset_fp[:8] if ngrams_dataset_fp != 'unknown' else 'unknown'}...")
            logger.info(f"   Current:   {current_dataset_fp[:8]}...")
            return self.regenerate_ngrams(dataset_info)

        # Valid - fingerprints match
        logger.info(f"[OK] N-gram features valid (matches dataset {current_dataset_fp[:8]}...)")
        logger.info(f"   Tags: {ngrams_info['num_tags']}")
        logger.info(f"   Pattern dimension: {ngrams_info['pattern_dim']}")

        return ngrams_info

    def regenerate_ngrams(self, dataset_info: Dict[str, Any]) -> Dict[str, Any]:
        """Auto-regenerate n-gram features"""
        logger.info("")
        logger.info("Auto-regenerating n-gram features...")
        logger.info(f"   This will take 2-3 minutes...")
        logger.info("")

        cmd = [
            sys.executable,
            str(self.e5_dir / "featurizer" / "generate_features.py"),
            "--top-k", "20",
            "--auto-clean",
            "--force-overwrite"
        ]

        try:
            result = subprocess.run(
                cmd,
                cwd=str(self.e5_dir),
                capture_output=True,
                text=True,
                check=True
            )

            logger.info("[OK] N-gram features regenerated successfully")

            # Re-compute fingerprint
            ngrams_info = compute_ngram_fingerprint(self.ngrams_path)
            logger.info(f"   Tags: {ngrams_info['num_tags']}")
            logger.info(f"   Pattern dimension: {ngrams_info['pattern_dim']}")
            logger.info(f"   Fingerprint: {ngrams_info['fingerprint']}")

            return ngrams_info

        except subprocess.CalledProcessError as e:
            logger.error(f"[ERROR] N-gram generation failed!")
            logger.error(f"   Error: {e.stderr}")
            logger.error(f"\n   Try manually:")
            logger.error(f"   cd e5")
            logger.error(f"   python featurizer/generate_features.py --top-k 20 --auto-clean --force-overwrite")
            return None

    def check_classifier(
        self,
        dataset_info: Dict[str, Any],
        ngrams_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Check classifier - retrain if missing or dataset changed"""
        self.print_section("Checking Tag Classifier")

        classifier_info = compute_classifier_fingerprint(self.classifier_metadata_path)
        current_dataset_fp = dataset_info["fingerprint"]

        # Case 1: Classifier doesn't exist
        if not classifier_info["exists"]:
            logger.warning(f"[WARN] Classifier not found -> will train")
            return self.train_tag_classifier(dataset_info, ngrams_info)

        # Case 2: Dataset fingerprint changed -> FORCE retrain
        # This is the ONLY check needed - dataset is the master key
        trained_dataset_fp = classifier_info.get("dataset_fingerprint_when_trained", "unknown")
        if trained_dataset_fp != current_dataset_fp:
            logger.warning(f"[WARN] Dataset changed -> forcing classifier retraining")
            logger.info(f"   Trained for: {trained_dataset_fp[:8] if trained_dataset_fp != 'unknown' else 'unknown'}...")
            logger.info(f"   Current:     {current_dataset_fp[:8]}...")
            return self.train_tag_classifier(dataset_info, ngrams_info)

        # Valid - fingerprints match
        logger.info(f"[OK] Classifier valid (matches dataset {current_dataset_fp[:8]}...)")
        logger.info(f"   Tags: {classifier_info['num_tags']}")
        logger.info(f"   Validation accuracy: {classifier_info['best_val_acc']:.2f}%")

        return classifier_info

    def train_tag_classifier(
        self,
        dataset_info: Dict[str, Any],
        ngrams_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Auto-train tag classifier"""
        logger.info("")
        logger.info("Auto-training tag classifier...")
        logger.info(f"   This will take 30-40 minutes on CPU, 5-10 minutes on GPU...")
        logger.info("")

        cmd = [
            sys.executable,
            str(self.e5_dir / "training" / "train_tag_classifier.py"),
            "--models", str(self.dataset_dir / "models" / "tag_classifier"),
            "--ngram-mode", "manual",
            "--force"
        ]

        try:
            result = subprocess.run(
                cmd,
                cwd=str(self.project_root),
                capture_output=False,  # Show training progress in real-time
                text=True,
                check=True
            )

            logger.info("[OK] Tag classifier trained successfully")

            # Re-compute fingerprint
            classifier_info = compute_classifier_fingerprint(self.classifier_metadata_path)
            logger.info(f"   Tags: {classifier_info['num_tags']}")
            logger.info(f"   Pattern dimension: {classifier_info['pattern_dim']}")
            logger.info(f"   Validation accuracy: {classifier_info['best_val_acc']:.2f}%")
            logger.info(f"   Fingerprint: {classifier_info['fingerprint']}")

            return classifier_info

        except subprocess.CalledProcessError as e:
            logger.error(f"[ERROR] Tag classifier training failed!")
            logger.error(f"   Exit code: {e.returncode}")
            logger.error(f"\n   Try manually:")
            logger.error(f"   python e5/training/train_tag_classifier.py --force")
            return None

    def check_consulate_classifier(self) -> Dict[str, Any]:
        """Check consulate binary classifier and auto-train if needed"""
        self.print_section("Checking Consulate Classifier")

        if not self.consulate_classifier_path.exists() or not self.consulate_threshold_path.exists():
            logger.warning(f"[WARN] Consulate classifier not found")
            
            # Check if training data exists
            if not self.consulate_training_data_path.exists():
                logger.error(f"[ERROR] Consulate training data not found: {self.consulate_training_data_path}")
                logger.error(f"   Cannot auto-train without training data")
                return {"exists": False, "can_train": False}
            
            logger.info(f"   Training data found, will auto-train...")
            return self.train_consulate_classifier()

        # Load threshold info
        try:
            with open(self.consulate_threshold_path, 'r', encoding='utf-8') as f:
                threshold_data = json.load(f)
            
            logger.info(f"[OK] Consulate classifier found")
            logger.info(f"   Threshold: {threshold_data.get('threshold', 'unknown'):.3f}")
            logger.info(f"   F1 Score: {threshold_data.get('f1', 'unknown'):.3f}")
            logger.info(f"   Training samples: {threshold_data.get('training_samples', 'unknown')}")
            
            return {
                "exists": True,
                "threshold": threshold_data.get('threshold'),
                "f1": threshold_data.get('f1'),
                "training_samples": threshold_data.get('training_samples')
            }
        except Exception as e:
            logger.warning(f"[WARN] Could not read consulate classifier config: {e}")
            return {"exists": True, "error": str(e)}

    def train_consulate_classifier(self) -> Dict[str, Any]:
        """Auto-train consulate classifier"""
        logger.info("")
        logger.info("Auto-training consulate classifier...")
        logger.info(f"   This will take 2-5 minutes...")
        logger.info("")

        cmd = [
            sys.executable,
            str(self.e5_dir / "training" / "train_consulate_classifier.py")
        ]

        try:
            result = subprocess.run(
                cmd,
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
                check=True
            )

            logger.info("[OK] Consulate classifier trained successfully")

            # Read threshold info
            with open(self.consulate_threshold_path, 'r', encoding='utf-8') as f:
                threshold_data = json.load(f)
            
            logger.info(f"   Threshold: {threshold_data.get('threshold', 'unknown'):.3f}")
            logger.info(f"   F1 Score: {threshold_data.get('f1', 'unknown'):.3f}")

            return {
                "exists": True,
                "threshold": threshold_data.get('threshold'),
                "f1": threshold_data.get('f1'),
                "training_samples": threshold_data.get('training_samples')
            }

        except subprocess.CalledProcessError as e:
            logger.error(f"[ERROR] Consulate classifier training failed!")
            logger.error(f"   Error: {e.stderr[:500] if e.stderr else 'No error output'}")
            logger.error(f"\n   Try manually:")
            logger.error(f"   python e5/training/train_consulate_classifier.py")
            return {"exists": False, "error": str(e)}

    def check_faiss_index(self, dataset_info: Dict[str, Any]) -> Dict[str, Any]:
        """Check FAISS index and incrementally update if dataset changed"""
        self.print_section("Checking FAISS Index (Incremental)")

        current_dataset_fp = dataset_info["fingerprint"]
        
        # Check if FAISS index exists
        if not self.faiss_index_path.exists() or not self.faiss_metadata_path.exists():
            logger.warning(f"[WARN] FAISS index not found -> will build (incremental)")
            return self.build_faiss_index_incremental(dataset_info)

        # Check if dataset fingerprint changed
        try:
            with open(self.faiss_metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            
            stored_fingerprint = metadata.get("fingerprint", "unknown")
            num_questions = metadata.get("num_questions", 0)
            num_tags = metadata.get("num_tags", 0)
            
            # Check if fingerprint matches
            if stored_fingerprint != current_dataset_fp:
                logger.warning(f"[WARN] Dataset changed -> updating FAISS index incrementally")
                logger.info(f"   Index built for: {stored_fingerprint[:8] if stored_fingerprint != 'unknown' else 'unknown'}...")
                logger.info(f"   Current dataset: {current_dataset_fp[:8]}...")
                return self.build_faiss_index_incremental(dataset_info)

            # Valid - fingerprints match
            logger.info(f"[OK] FAISS index valid (matches dataset {current_dataset_fp[:8]}...)")
            logger.info(f"   Questions: {num_questions:,}")
            logger.info(f"   Tags: {num_tags}")
            logger.info(f"   Index file: {self.faiss_index_path.name}")

            return {
                "exists": True,
                "num_questions": num_questions,
                "num_tags": num_tags,
                "fingerprint": stored_fingerprint,
                "embedding_dim": metadata.get("embedding_dim", 0)
            }

        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"[WARN] Could not read FAISS metadata: {e}")
            logger.info(f"   Rebuilding FAISS index...")
            return self.build_faiss_index_incremental(dataset_info)

    def build_faiss_index_incremental(self, dataset_info: Dict[str, Any]) -> Dict[str, Any]:
        """Build or incrementally update FAISS index"""
        logger.info("")
        logger.info("Building FAISS index (incremental mode)...")
        logger.info(f"   This will only embed NEW/CHANGED questions")
        logger.info(f"   Cached embeddings will be reused for speed")
        logger.info("")

        cmd = [
            sys.executable,
            str(self.e5_dir / "training" / "build_faiss_indices.py"),
            "--incremental"
        ]

        try:
            result = subprocess.run(
                cmd,
                cwd=str(self.project_root),
                capture_output=False,  # Show progress in real-time
                text=True,
                check=True
            )

            logger.info("[OK] FAISS index updated successfully")

            # Read metadata
            if self.faiss_metadata_path.exists():
                with open(self.faiss_metadata_path, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                
                logger.info(f"   Questions: {metadata.get('num_questions', 0):,}")
                logger.info(f"   Tags: {metadata.get('num_tags', 0)}")
                
                # Show incremental update stats if available
                inc_stats = metadata.get("incremental_update", {})
                if inc_stats:
                    logger.info(f"   Cached (reused): {inc_stats.get('cached_questions', 0):,}")
                    logger.info(f"   New (embedded):  {inc_stats.get('new_questions', 0):,}")
                    time_saved = inc_stats.get('embedding_time_saved_estimate', 0)
                    if time_saved > 60:
                        logger.info(f"   Time saved: ~{time_saved/60:.1f} minutes")

                return {
                    "exists": True,
                    "num_questions": metadata.get("num_questions", 0),
                    "num_tags": metadata.get("num_tags", 0),
                    "fingerprint": metadata.get("fingerprint"),
                    "embedding_dim": metadata.get("embedding_dim", 0),
                    "incremental_update": inc_stats
                }
            
            return {"exists": True}

        except subprocess.CalledProcessError as e:
            logger.error(f"[ERROR] FAISS index build failed!")
            logger.error(f"   Exit code: {e.returncode}")
            logger.error(f"\n   Try manually:")
            logger.error(f"   python e5/training/build_faiss_indices.py --incremental")
            return None

    def run(self) -> int:
        """
        Run preflight check with full auto-training support.

        Returns:
            0 if all valid (including after auto-training), 1 if unrecoverable failure
        """
        self.print_header()
        logger.info(f"Pipeline mode: {self.pipeline_mode}")

        # Step 1: Check dataset (always needed)
        dataset_info = self.check_dataset()
        if dataset_info is None:
            return 1

        # Step 1b: Check tag answers JSON (single source of truth for answers)
        if not self.check_tag_answers():
            return 1

        # Step 1c: Validate all CSV files (catch malformed rows anywhere)
        if self.check_all_csvs() is None:
            return 1

        # Step 2: Check FAISS index (needed for STS and BOTH modes)
        # This is INCREMENTAL - only embeds new/changed questions
        if self.pipeline_mode != "classification":
            faiss_info = self.check_faiss_index(dataset_info)
            if faiss_info is None:
                logger.error("[ERROR] FAISS index build failed - cannot proceed")
                logger.error("   Please check error messages above and try manual build:")
                logger.error(f"   python e5/training/build_faiss_indices.py --incremental")
                return 1

        # Step 3 & 4: N-grams and classifier only needed when classifier weight > 0
        ranker_config = RankerConfig()
        if ranker_config.classifier_enabled():
            # Check n-grams (auto-regenerate if needed)
            ngrams_info = self.check_ngrams(dataset_info)
            if ngrams_info is None:
                return 1

            # Check classifier (auto-train if missing or stale)
            classifier_info = self.check_classifier(dataset_info, ngrams_info)
            if classifier_info is None:
                logger.error("[ERROR] Tag classifier training failed - cannot proceed")
                logger.error("   Please check error messages above and try manual training:")
                logger.error(f"   python e5/training/train_tag_classifier.py --force")
                return 1

            # Check consulate classifier (auto-train if needed)
            consulate_info = self.check_consulate_classifier()
            if not consulate_info.get("exists") and not consulate_info.get("can_train", True):
                logger.warning("[WARN] Consulate classifier unavailable - will use RAG fallback")
        else:
            self.print_section("Classifier Skipped")
            logger.info("Skipping classifier training (classifier weight=0)")

        # All valid!
        self.print_section("[OK] PREFLIGHT CHECK PASSED")
        logger.info("")
        logger.info("All artifacts are valid and consistent.")
        logger.info("Safe to start the server:")
        logger.info("")
        logger.info("  uvicorn main:app --host 0.0.0.0 --port 8000")
        logger.info("")
        logger.info("=" * 80)
        logger.info("")

        return 0


def main():
    """Main entry point"""
    checker = PreflightChecker()
    exit_code = checker.run()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
