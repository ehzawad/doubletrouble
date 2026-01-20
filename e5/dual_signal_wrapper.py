"""
Dual-Signal Prediction Wrapper for E5 Integration

Combines FAISS semantic search (from e5_main.py) with neural tag classifier,
using weighted fusion to select the best answer.

This wrapper is designed to integrate seamlessly with e5_main.py's existing
FAISS infrastructure, avoiding code duplication.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional
from pathlib import Path

from .dual_signal_config import IdeaConfig, TagClassifierConfig, RankerConfig
from .inference.tag_classifier_matcher import TagClassifierMatcher
from .ranker import DualSignalRanker, RankerConfig as RankerRuntimeConfig

logger = logging.getLogger(__name__)


class DualSignalPredictor:
    """
    Dual-signal prediction system that combines:
    1. FAISS semantic search results (from e5_main.py)
    2. Neural tag classifier predictions (with n-gram features)
    3. Weighted fusion ranker

    Usage in e5_main.py:
        # Initialize once at startup
        dual_signal = DualSignalPredictor()
        dual_signal.initialize()

        # In prediction flow, pass existing FAISS results
        result = dual_signal.predict(
            question=query,
            faiss_results=existing_faiss_results,  # From e5_main.py's FAISS
            fusion_top_k=10
        )
        answer = result["answer"]
        tag = result["primary_tag"]
    """

    def __init__(self, config: Optional[IdeaConfig | Dict[str, Any]] = None):
        """
        Initialize dual-signal predictor

        Args:
            config: Optional IdeaConfig or dict. If None, uses default config
                   from dual_signal_config.py
        """
        if isinstance(config, IdeaConfig):
            self.config = config
        elif isinstance(config, dict):
            self.config = IdeaConfig.from_dict(config)
        else:
            self.config = IdeaConfig()

        # Check if classifier is enabled based on weight
        self._classifier_enabled = self.config.ranker.classifier_enabled()

        # Only initialize classifier if enabled (weight > 0)
        if self._classifier_enabled:
            self.classifier = TagClassifierMatcher(self.config.classifier)
        else:
            self.classifier = None
            logger.info("Classifier disabled (weight=0), running in STS-only mode")

        # Initialize ranker with per-query min-max normalization
        self.ranker = DualSignalRanker(
            RankerRuntimeConfig(
                weights=self.config.ranker.weights,
                min_score=self.config.ranker.min_score,
                min_sts_similarity=self.config.ranker.min_sts_similarity,
                min_classifier_confidence=self.config.ranker.min_classifier_confidence,
                abstain_answer=self.config.ranker.abstain_answer,
                abstain_on_low_signals=self.config.ranker.abstain_on_low_signals,
            )
        )

        self._initialized = False

    @property
    def classifier_matcher(self) -> TagClassifierMatcher:
        """Alias for classifier for backward compatibility"""
        return self.classifier

    def initialize(self):
        """
        Initialize the classifier component.

        Note: FAISS initialization is NOT needed here - e5_main.py handles it.
        """
        if self._initialized:
            logger.info("DualSignalPredictor already initialized")
            return

        logger.info("Initializing DualSignalPredictor...")
        if self._classifier_enabled:
            self.classifier.initialize()
        self._initialized = True
        logger.info("[OK] DualSignalPredictor ready")
        if self._classifier_enabled:
            logger.info(f"  Ranker weights: STS={self.config.ranker.weights['sts']:.2f}, "
                       f"Classifier={self.config.ranker.weights['classifier']:.2f}")
        else:
            logger.info("  Mode: STS-only (classifier weight=0)")
        logger.info(f"  Min score threshold: {self.config.ranker.min_score}")

    def predict(
        self,
        question: str,
        faiss_results: List[Dict[str, Any]],
        fusion_top_k: Optional[int] = None,
        precomputed_embedding: Optional[Any] = None
    ) -> Dict[str, Any]:
        """
        Run dual-signal prediction using existing FAISS results + classifier

        Args:
            question: User query (preprocessed with normalized_text(clean_text(q)))
            faiss_results: FAISS results from e5_main.py's existing search
                          Expected format: [{"tag": str, "answer": str, "similarity": float, ...}, ...]
            fusion_top_k: How many fused candidates to keep (default: from config)
            precomputed_embedding: Optional pre-computed embedding to avoid re-encoding

        Returns:
            Dict with:
                - answer: Best answer string
                - primary_tag: Best tag
                - confidence: Final score
                - candidates: Top-k ranked candidates
                - dropped_candidates: Candidates filtered out
                - signals: Debug info for both FAISS and classifier
                - telemetry: Ranker statistics
        """
        if not self._initialized:
            raise RuntimeError("DualSignalPredictor not initialized. Call initialize() first.")

        fusion_top_k = fusion_top_k or self.config.fusion_top_k
        start_time = time.time()

        # Leg 1: FAISS results (already computed by e5_main.py)
        # Convert to ranker format if needed (ensure 'score' or 'similarity' key exists)
        sts_results = self._format_faiss_results(faiss_results)

        # Leg 2: Tag classifier predictions (if enabled)
        if self._classifier_enabled:
            clf_response = self.classifier.predict(
                question,
                top_k=self.config.classifier.top_k,
                precomputed_embedding=precomputed_embedding
            )
            clf_predictions = clf_response['results']
            clf_metadata = clf_response['metadata']
        else:
            clf_predictions = []
            clf_metadata = None

        # Ranker: Fuse signals with per-query min-max normalization
        ranked, telemetry, dropped_candidates = self.ranker.rank(
            sts_results,
            clf_predictions,
            top_k=fusion_top_k
        )

        # Extract best answer
        best = ranked[0] if ranked else None
        primary_answer = (
            (best or {}).get("answer")
            or (clf_predictions[0]["answer"] if clf_predictions else None)
            or (sts_results[0]["answer"] if sts_results else None)
            or "Answer not found"
        )

        # Apply abstain logic if all candidates dropped
        if telemetry.abstained and self.config.ranker.abstain_answer:
            primary_answer = self.config.ranker.abstain_answer

        total_time = (time.time() - start_time) * 1000

        # Extract score breakdown from best candidate for easy access
        score_breakdown = None
        if best:
            score_breakdown = {
                "final_score": best.get("final_score", 0.0),
                "source": best.get("source", "none"),
            }
            if best.get("signals", {}).get("sts"):
                sts = best["signals"]["sts"]
                score_breakdown["sts"] = {
                    "raw": sts.get("raw_score", 0.0),
                    "normalized": sts.get("normalized_score", 0.0)
                }
            if best.get("signals", {}).get("classifier"):
                clf = best["signals"]["classifier"]
                score_breakdown["classifier"] = {
                    "raw": clf.get("raw_confidence", 0.0),
                    "normalized": clf.get("normalized_confidence", 0.0)
                }

        return {
            "question": question,
            "answer": primary_answer,
            "primary_tag": (best or {}).get("tag"),
            "confidence": (best or {}).get("final_score", 0.0),
            "candidates": ranked,
            "dropped_candidates": dropped_candidates,
            "signals": {
                "sts": {
                    "results": sts_results,
                    "metadata": {"count": len(sts_results)}
                },
                "classifier": {
                    "results": clf_predictions,
                    "metadata": clf_metadata
                } if self._classifier_enabled else None
            },
            "telemetry": {
                "ranker": telemetry.__dict__,
                "latency_ms": round(total_time, 2),
                "fusion_top_k": fusion_top_k,
            },
            "score_breakdown": score_breakdown
        }

    def _format_faiss_results(self, faiss_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Ensure FAISS results have consistent format for ranker.

        Ranker expects either 'score' or 'similarity' key.
        E5_main.py FAISS may use different key names.

        Args:
            faiss_results: Raw FAISS results from e5_main.py

        Returns:
            Formatted results with 'similarity' key
        """
        formatted = []
        for item in faiss_results:
            formatted_item = dict(item)  # Copy to avoid mutating original

            # Ensure similarity score exists
            if "similarity" not in formatted_item and "score" not in formatted_item:
                # Try to infer from common alternatives
                if "distance" in formatted_item:
                    # Convert distance to similarity (assuming higher = better)
                    formatted_item["similarity"] = 1.0 / (1.0 + formatted_item["distance"])
                else:
                    # Default to low similarity if no score found
                    formatted_item["similarity"] = 0.0

            formatted.append(formatted_item)

        return formatted


# Convenience function for quick testing
def create_default_predictor() -> DualSignalPredictor:
    """
    Create a DualSignalPredictor with default configuration.

    Returns:
        Initialized DualSignalPredictor instance
    """
    predictor = DualSignalPredictor()
    predictor.initialize()
    return predictor
