# -*- coding: utf-8 -*-
"""
Binary Domain Classifier - Gatekeeper for NID/EC queries

Two-branch architecture (embedding + domain keywords) for binary classification:
- In-domain (1): NID/Election Commission related queries
- Out-of-domain (0): General/unrelated queries

This classifier runs FIRST in the pipeline to reject irrelevant queries
before the more expensive dual-signal RAG system.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class DomainClassifier(nn.Module):
    """
    Binary domain classifier using two-branch architecture.

    Architecture:
    - Embedding branch: E5 embedding (1024) -> 512 -> 256
    - Pattern branch: Domain keywords (12) -> 32 -> 16
    - Fusion: Concat (272) -> 64 -> 1 (sigmoid)

    Unlike the 408-tag classifier, this is binary so we use
    BCEWithLogitsLoss for training and sigmoid for inference.
    """

    def __init__(
        self,
        embedding_dim: int = 1024,
        pattern_dim: int = 12,
        dropout: float = 0.3
    ):
        super().__init__()

        # Embedding branch (semantic understanding)
        self.emb_fc1 = nn.Linear(embedding_dim, 512)
        self.emb_bn1 = nn.BatchNorm1d(512)
        self.emb_fc2 = nn.Linear(512, 256)
        self.emb_bn2 = nn.BatchNorm1d(256)

        # Pattern branch (domain keyword matching)
        # Smaller than tag classifier since we have fewer features
        self.pattern_fc1 = nn.Linear(pattern_dim, 32)
        self.pattern_bn1 = nn.BatchNorm1d(32)
        self.pattern_fc2 = nn.Linear(32, 16)
        self.pattern_bn2 = nn.BatchNorm1d(16)

        # Fusion -> Binary output
        fusion_dim = 256 + 16  # 272
        self.fusion_fc1 = nn.Linear(fusion_dim, 64)
        self.fusion_bn1 = nn.BatchNorm1d(64)
        self.output = nn.Linear(64, 1)  # Binary!

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        embeddings: torch.Tensor,
        patterns: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            embeddings: (batch, 1024) E5 embeddings
            patterns: (batch, 12) domain keyword features

        Returns:
            (batch, 1) raw logits (apply sigmoid for probability)
        """
        # Embedding branch
        emb = F.relu(self.emb_bn1(self.emb_fc1(embeddings)))
        emb = self.dropout(emb)
        emb = F.relu(self.emb_bn2(self.emb_fc2(emb)))
        emb = self.dropout(emb)

        # Pattern branch
        pat = F.relu(self.pattern_bn1(self.pattern_fc1(patterns)))
        pat = self.dropout(pat)
        pat = F.relu(self.pattern_bn2(self.pattern_fc2(pat)))
        pat = self.dropout(pat)

        # Fusion
        combined = torch.cat([emb, pat], dim=1)
        fused = F.relu(self.fusion_bn1(self.fusion_fc1(combined)))
        fused = self.dropout(fused)

        return self.output(fused)


class DomainPatternExtractor:
    """
    Extract domain keyword features from text.

    Loads domain_keywords.json and creates binary/weighted features
    for each keyword category.
    """

    def __init__(self, keywords_path: Optional[Path] = None):
        """
        Initialize pattern extractor.

        Args:
            keywords_path: Path to domain_keywords.json
        """
        if keywords_path is None:
            keywords_path = (
                Path(__file__).parent.parent.parent /
                "full_dataset" / "features" / "domain_keywords.json"
            )

        if not keywords_path.exists():
            raise FileNotFoundError(f"Domain keywords not found: {keywords_path}")

        with open(keywords_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.categories = data['categories']
        self.category_order = list(self.categories.keys())
        self.pattern_dim = len(self.category_order)

        # Pre-compile regex patterns for each category
        self._patterns: Dict[str, re.Pattern] = {}
        for cat_name, cat_data in self.categories.items():
            keywords = cat_data['keywords']
            # Escape special chars and join with OR
            pattern = '|'.join(re.escape(kw.lower()) for kw in keywords)
            self._patterns[cat_name] = re.compile(pattern, re.IGNORECASE)

        logger.debug(f"DomainPatternExtractor loaded {self.pattern_dim} categories")

    def extract(self, text: str) -> np.ndarray:
        """
        Extract domain keyword features from text.

        Args:
            text: Input text (already preprocessed)

        Returns:
            (pattern_dim,) numpy array of weighted binary features
        """
        text_lower = text.lower()
        features = np.zeros(self.pattern_dim, dtype=np.float32)

        for i, cat_name in enumerate(self.category_order):
            pattern = self._patterns[cat_name]
            weight = self.categories[cat_name].get('weight', 1.0)

            if pattern.search(text_lower):
                features[i] = weight

        return features

    def extract_batch(self, texts: List[str]) -> np.ndarray:
        """
        Extract features for a batch of texts.

        Args:
            texts: List of input texts

        Returns:
            (len(texts), pattern_dim) numpy array
        """
        return np.array([self.extract(text) for text in texts], dtype=np.float32)


class DomainClassifierMatcher:
    """
    High-level interface for domain classification.

    Combines E5 embeddings with domain pattern features for inference.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        metadata_path: Optional[Path] = None,
        keywords_path: Optional[Path] = None,
        threshold: float = 0.5,
        device: Optional[str] = None
    ):
        """
        Initialize the domain classifier matcher.

        Args:
            model_path: Path to domain_classifier.pth
            metadata_path: Path to domain_classifier_metadata.json
            keywords_path: Path to domain_keywords.json
            threshold: Classification threshold (P > threshold = in-domain)
            device: Device to run on (auto-detect if None)
        """
        # Resolve paths
        models_dir = (
            Path(__file__).parent.parent.parent /
            "full_dataset" / "models" / "domain"
        )

        self.model_path = model_path or (models_dir / "domain_classifier.pth")
        self.metadata_path = metadata_path or (models_dir / "domain_classifier_metadata.json")

        # Load metadata
        if self.metadata_path.exists():
            with open(self.metadata_path, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
            self.threshold = self.metadata.get('threshold', threshold)
        else:
            self.metadata = {}
            self.threshold = threshold

        # Device selection
        if device is None:
            if torch.cuda.is_available():
                device = 'cuda'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'
        self.device = device

        # Initialize pattern extractor
        self.pattern_extractor = DomainPatternExtractor(keywords_path)

        # Load model
        self.model: Optional[DomainClassifier] = None
        self.embedding_model: Optional['SentenceTransformer'] = None
        self._loaded = False

    def _lazy_load(self):
        """Lazy load model and embeddings."""
        if self._loaded:
            return

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Domain classifier model not found: {self.model_path}\n"
                "Run: python e5/training/train_domain_classifier.py"
            )

        # Load classifier model
        logger.info(f"Loading domain classifier from {self.model_path}")

        embedding_dim = self.metadata.get('embedding_dim', 1024)
        pattern_dim = self.metadata.get('pattern_dim', 12)
        dropout = self.metadata.get('dropout', 0.3)

        self.model = DomainClassifier(
            embedding_dim=embedding_dim,
            pattern_dim=pattern_dim,
            dropout=dropout
        )
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

        # Load embedding model (shared cache if available)
        try:
            from e5.utils.model_cache import get_shared_embedding_model
            self.embedding_model = get_shared_embedding_model()
        except ImportError:
            from sentence_transformers import SentenceTransformer
            from e5.dual_signal_config import DEFAULT_EMBEDDING_MODEL
            self.embedding_model = SentenceTransformer(
                DEFAULT_EMBEDDING_MODEL, device=self.device
            )

        self._loaded = True
        logger.info(f"Domain classifier loaded (threshold={self.threshold})")

    def predict(self, text: str) -> Tuple[bool, float]:
        """
        Predict if a query is in-domain (NID-related).

        Args:
            text: Input query text

        Returns:
            Tuple of (is_in_domain: bool, probability: float)
        """
        self._lazy_load()

        # Get embedding
        embedding = self.embedding_model.encode(
            text,
            normalize_embeddings=True
        )

        # Get pattern features
        patterns = self.pattern_extractor.extract(text)

        # Prepare tensors
        emb_tensor = torch.FloatTensor(embedding).unsqueeze(0).to(self.device)
        pat_tensor = torch.FloatTensor(patterns).unsqueeze(0).to(self.device)

        # Inference
        with torch.no_grad():
            logits = self.model(emb_tensor, pat_tensor)
            prob = torch.sigmoid(logits).item()

        is_in_domain = prob >= self.threshold

        return is_in_domain, prob

    def predict_batch(
        self,
        texts: List[str],
        batch_size: int = 64
    ) -> List[Tuple[bool, float]]:
        """
        Batch prediction for multiple queries.

        Args:
            texts: List of input queries
            batch_size: Batch size for embedding

        Returns:
            List of (is_in_domain, probability) tuples
        """
        self._lazy_load()

        # Get embeddings
        embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=False
        )

        # Get pattern features
        patterns = self.pattern_extractor.extract_batch(texts)

        # Prepare tensors
        emb_tensor = torch.FloatTensor(embeddings).to(self.device)
        pat_tensor = torch.FloatTensor(patterns).to(self.device)

        # Inference
        with torch.no_grad():
            logits = self.model(emb_tensor, pat_tensor)
            probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()

        results = []
        for prob in probs:
            is_in_domain = prob >= self.threshold
            results.append((is_in_domain, float(prob)))

        return results

    def get_rejection_response(self) -> Dict:
        """
        Get the standard rejection response for out-of-domain queries.

        Returns:
            Dict with response, tag, and probability
        """
        return {
            "response": (
                "দুঃখিত, আমি শুধুমাত্র জাতীয় পরিচয়পত্র ও নির্বাচন কমিশন "
                "সংক্রান্ত প্রশ্নের উত্তর দিতে পারি। আপনার প্রশ্নটি এই বিষয়ের "
                "বাইরে মনে হচ্ছে। অনুগ্রহ করে জাতীয় পরিচয়পত্র সম্পর্কিত প্রশ্ন করুন।"
            ),
            "response_tag": "out_of_domain",
            "probability": 1.0,
            "prediction_source": "domain_classifier"
        }
