from fastapi import FastAPI
from pydantic import BaseModel
from bnunicodenormalizer import Normalizer
from filelock import FileLock
import pandas as pd
import re
import time
import torch
from loguru import logger
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Tuple
import faiss
import os
import random
import json
from pathlib import Path
import csv
import hashlib
import sys
import subprocess
from pprint import pformat

try:
    from .multi_turn_state import (
        process_multi_turn_query,
        should_append_followup,
        get_form_state,
        get_form_group,
        detect_country,
        detect_any_country,
        format_consulate_info,
        country_to_tag_suffix,
    )
    from .context_detection import LEVEL
    from .dual_signal_wrapper import DualSignalPredictor
    from .utils.model_cache import get_shared_embedding_model
    from .llm_tag_router import LLMTagRouter
except ImportError:
    from multi_turn_state import (
        process_multi_turn_query,
        should_append_followup,
        get_form_state,
        get_form_group,
        detect_country,
        detect_any_country,
        format_consulate_info,
        country_to_tag_suffix,
    )
    from context_detection import LEVEL
    from dual_signal_wrapper import DualSignalPredictor
    from utils.model_cache import get_shared_embedding_model
    from llm_tag_router import LLMTagRouter

# Import yes/no detection from flag.py
try:
    from flag import is_yes, is_no
except ImportError:
    # Fallback if flag.py is in parent directory
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from flag import is_yes, is_no

try:
    from .dual_signal_config import RankerConfig, E5PrefixConfig
except ImportError:
    from dual_signal_config import RankerConfig, E5PrefixConfig


# ═══════════════════════════════════════════════════════════════════════════════
# CONTEXT DETECTION HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def debug_trace(title: str, payload=None, *, separator_len: int = 70) -> None:
    """Print and log verbose trace information for debugging the context pipeline."""
    separator = "-" * separator_len
    print(f"\n{separator}\n[TRACE] {title}\n{separator}")
    if payload is not None:
        formatted_payload = pformat(payload, width=120, compact=False)
        print(formatted_payload)
    logger.info(f"[TRACE] {title} | Payload Snapshot: {payload}")


def summarize_history(history):
    """Return conversation history with mapper-level annotations for tracing."""
    annotated = []
    for entry in history:
        annotated.append(
            {
                "role": entry.get("role"),
                "content": entry.get("content"),
                "tag": entry.get("tag"),
                "level": LEVEL.get(entry.get("tag")) if entry.get("tag") else None,
            }
        )
    return annotated


def previous_tag(history):
    """Extract the most recent assistant tag from conversation history."""
    assistant_messages = [msg["tag"].lower() for msg in history if msg["role"] == "assistant"]
    debug_trace(
        "Inspecting previous assistant tags",
        {
            "assistant_tags": assistant_messages,
            "selected_previous_tag": assistant_messages[-1] if assistant_messages else None,
        },
    )
    return assistant_messages[-1]


def previous_user_query(history):
    """Extract the previous user query (before the current one) for context augmentation."""
    user_messages = [msg["content"] for msg in history if msg["role"] == "user"]
    # Return the second-to-last user message (the one before the current query)
    # Current query is messages[-1], so previous is messages[-2] if it exists
    if len(user_messages) >= 2:
        prev_query = user_messages[-2]
        debug_trace(
            "Extracting previous user query for augmentation",
            {
                "user_message_count": len(user_messages),
                "previous_user_query": prev_query,
            },
        )
        return prev_query
    else:
        debug_trace(
            "No previous user query found",
            {"user_message_count": len(user_messages)},
        )
        return None


# Print LEVEL mapper stats on startup
print("\n" + "🔧" * 40)
print("CONTEXT DETECTION SYSTEM INITIALIZED")
print("🔧" * 40)
print(f"✅ LEVEL mapper loaded with {len(LEVEL)} tag mappings")
print(f"✅ Unique categories: {len(set(LEVEL.values()))}")
print("Sample mappings:")
for idx, (tag, category) in enumerate(list(LEVEL.items())[:5]):
    print(f"   {tag} → {category}")
print(f"   ... and {len(LEVEL) - 5} more")
print("🔧" * 40 + "\n")

# ═══════════════════════════════════════════════════════════════════════════════


# Binary classifier instruction for consulate address query detection
# This is DIFFERENT from RAG instruction - primes E5 for classification task
CONSULATE_CLASSIFICATION_INSTRUCTION = (
    "Determine if the user wants to know the PHYSICAL LOCATION "
    "(address/ঠিকানা) of a Bangladesh diplomatic mission "
    "(consulate/কনস্যুলেট, embassy/দূতাবাস, mission/মিশন) "
    "in a FOREIGN COUNTRY for obtaining overseas NID or voter services. "
    "Focus: Is this asking 'WHERE is the consulate?' "
    "NOT 'HOW to register?' or 'WHAT documents needed?'"
)

CONSULATE_ADDRESS_KEYWORDS = [
    "ঠিকানা",
    "কোথায়",
    "অবস্থান",
    "address",
    "where",
    "location",
    "দূতাবাস",
    "এম্বাসি",
    "embassy",
    "consulate",
    "কনস্যুলেট",
    "যোগাযোগ",
    "contact",
    "অফিস কোথায়",
    "office",
    "এলাকা",
    "শহর",
    "জায়গা",
    "কোন এলাকা",
    "কোথায় থেকে",
    "থেকে",
]

LLM_OOD_KEYWORDS = [
    "cinema",
    "movie",
    "film",
    "song",
    "music",
    "sports",
    "football",
    "cricket",
    "weather",
    "hotel",
    "restaurant",
    "travel",
    "ticket",
    "shopping",
    "education",
    "exam",
    "health",
    "finance",
    "bank",
    "loan",
    "সিনেমা",
    "মুভি",
    "ফিল্ম",
    "গান",
    "খেলা",
    "ক্রিকেট",
    "ফুটবল",
    "আবহাওয়া",
    "হোটেল",
    "রেস্টুরেন্ট",
    "ট্রাভেল",
    "টিকিট",
    "কেনাকাটা",
    "শিক্ষা",
    "পরীক্ষা",
    "স্বাস্থ্য",
    "ব্যাংক",
    "ঋণ",
]

# logger configuration
logger.add(
    "logs/bigTest_{time:YYYY-MM-DD}.log",
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level="INFO",
)

# Initialize FastAPI app
app = FastAPI()

# Define the Pydantic model for the incoming request
class Question(BaseModel):
    question: str

bnorm = Normalizer(allow_english=True)

cleaning_pattern = re.compile(r"[-=+,#/\:^.@*\"※~ㆍ!』'|\(\)\[\]`'…》\"\"\'·।?]")




def clean_csv(
    input_csv: str,
    columns_to_clean: List[str] | None = None,
    write_back: bool = True
) -> pd.DataFrame:
    if columns_to_clean is None:
        columns_to_clean = ["question", "answer", "tag"]

    df = pd.read_csv(input_csv, encoding='utf-8', on_bad_lines='skip')
    original_count = len(df)

    # Remove completely empty rows
    df.dropna(how='all', inplace=True)

    # CRITICAL FIX: Remove rows with NaN in any critical column
    # This MUST happen BEFORE astype(str) to prevent NaN→"nan" conversion
    critical_columns = [col for col in columns_to_clean if col in df.columns]
    if critical_columns:
        before_nan = len(df)
        df = df.dropna(subset=critical_columns)
        removed = before_nan - len(df)
        if removed > 0:
            logger.warning(f"Removed {removed} rows with NaN in {critical_columns}")

    # Now safe to convert to string (no NaN values remain)
    for col in columns_to_clean:
        if col in df.columns:
            df[col] = df[col].astype(str).apply(lambda x: re.sub(r'\s+', ' ', x.strip()))
            df = df[df[col] != ""]

    cleaned_count = len(df)
    logger.info(f"Cleaned CSV: {original_count - cleaned_count} rows removed. Final row count: {cleaned_count}")

    # Save for inspection when explicitly requested
    if write_back:
        df.to_csv(input_csv, index=False, encoding='utf-8')

    return df


def is_valid_answer(answer) -> bool:
    """
    Validate that an answer is not NaN, empty, or invalid.

    Args:
        answer: Answer to validate (any type)

    Returns:
        True if answer is valid, False otherwise
    """
    # Check for None
    if answer is None:
        return False

    # Check for pandas/numpy NaN (before string conversion)
    try:
        if pd.isna(answer):
            return False
    except:
        pass

    # Convert to string and check for invalid values
    answer_str = str(answer).strip()
    invalid_values = {'nan', 'none', 'null', '', 'na', 'n/a'}

    return answer_str.lower() not in invalid_values



def normalized_text(sentence):
    normalized_txt = []
    words = sentence.split(" ")
    for word in words:
        result = bnorm(word)
        # Handle None values by using original word
        normalized_word = result["normalized"] if result["normalized"] is not None else word
        normalized_txt.append(normalized_word)
    return " ".join(normalized_txt)

# Check if GPU is available and initialize the FAISS index for GPU
def initialize_faiss_gpu(index_cpu):
    """
    Try to move FAISS index to accelerator with priority: CUDA → MPS → CPU

    Args:
        index_cpu: CPU-based FAISS index

    Returns:
        Accelerated index (GPU/MPS) if available, otherwise CPU index
    """
    # Try CUDA first (NVIDIA GPU)
    if hasattr(faiss, 'StandardGpuResources'):
        try:
            import torch
            if torch.cuda.is_available():
                res = faiss.StandardGpuResources()
                index_gpu = faiss.index_cpu_to_gpu(res, 0, index_cpu)
                logger.success("✓ FAISS index moved to CUDA GPU")
                return index_gpu
        except Exception as e:
            logger.warning(f"CUDA available but FAISS GPU failed: {e}")

    # Try MPS (Apple Silicon GPU)
    try:
        import torch
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            logger.info("MPS available, but FAISS doesn't support MPS directly - using CPU")
    except Exception:
        pass

    # Fall back to CPU
    logger.info("Using CPU-based FAISS index")
    return index_cpu
        

def clean_text(sentence: str) -> str:
    sentence = cleaning_pattern.sub("", sentence)
    return " ".join(sentence.split()).lower()


def collect_candidate_tags(
    dual_signal_result: dict | None,
    faiss_results: list | None,
    max_candidates: int
) -> list:
    tags = []
    if dual_signal_result:
        for candidate in dual_signal_result.get("candidates", []):
            tag = candidate.get("tag")
            if tag:
                tags.append(tag)

    if faiss_results:
        for item in faiss_results:
            tag = item.get("tag")
            if tag:
                tags.append(tag)

    seen = set()
    ordered = []
    for tag in tags:
        if tag not in seen:
            ordered.append(tag)
            seen.add(tag)

    if max_candidates and len(ordered) > max_candidates:
        ordered = ordered[:max_candidates]

    return ordered


# class for RAG system
class RAGSystem:

    def __init__(
        self,
        question_tag_csv_path: str,
        tag_answer_csv_path: str | None = None,  # Deprecated - answers loaded from JSON
        index_path: str = None,  # REQUIRED - must point to pre-built IndexIDMap2 index
        model_name: str = "intfloat/multilingual-e5-large-instruct"
    ):
        """
        Initialize the RAG system with question/tag dataset.
        
        Answers are loaded from tag_answer.json (single source of truth).
        
        IMPORTANT: index_path is REQUIRED. RAGSystem no longer supports on-the-fly
        index generation. This ensures we always use IndexIDMap2 which supports
        incremental updates (add/remove/modify questions).

        Args:
            question_tag_csv_path: Path to CSV file containing questions mapped to tags
            tag_answer_csv_path: DEPRECATED - ignored, answers come from tag_answer.json
            index_path: REQUIRED - Path to pre-built FAISS IndexIDMap2 index
            model_name: Name of the embedding model to use
            
        Raises:
            ValueError: If index_path is None
            RuntimeError: If index file doesn't exist or checksum mismatch
        """
        logger.info(f"Initializing RAG System with model: {model_name}")
        self.model = get_shared_embedding_model(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

        print(f"Model Name: {model_name}, Embedding Dimension: {self.embedding_dim}")

        # Load CSV data
        if not os.path.exists(question_tag_csv_path):
            logger.error(f"Question/Tag CSV file not found: {question_tag_csv_path}")
            raise FileNotFoundError(f"CSV file not found at {question_tag_csv_path}")

        self.question_tag_csv_path = question_tag_csv_path
        self.tag_answer_csv_path = tag_answer_csv_path  # Deprecated, kept for compatibility

        # Load answers from JSON (single source of truth)
        self.tag_answer_map = load_tag_answers()

        # Load questions/tags from CSV
        temp_df = pd.read_csv(question_tag_csv_path, encoding='utf-8')
        columns_to_clean = ["question", "tag"]
        if 'answer' in temp_df.columns:
            columns_to_clean.append("answer")  # Clean if present, but don't use for tag_answer_map

        self.df = clean_csv(
            question_tag_csv_path,
            columns_to_clean=columns_to_clean,
            write_back=False
        )
        logger.success(f"Loaded {len(self.df)} rows from {question_tag_csv_path}")

        self.index = None
        self.base_id_to_tag = None  # For legacy IndexIDMap2: tag base ID → tag lookup
        self.faiss_id_lookup = None  # For new content-hash IDs: FAISS ID → (question, tag) lookup
        self.use_id_mapping = False  # Whether index uses custom IDs
        self.id_scheme = 'positional'  # 'positional', 'tag_position', or 'content_hash'
        
        # index_path is REQUIRED - no fallback to on-the-fly embedding generation
        # This ensures we always use IndexIDMap2 with proper incremental update support
        if not index_path:
            logger.error("index_path is required. No fallback embedding generation allowed.")
            logger.error("Run: python e5/training/build_faiss_indices.py --incremental")
            raise ValueError(
                "index_path is required. RAGSystem no longer supports on-the-fly index generation. "
                "Run: python e5/training/build_faiss_indices.py --incremental"
            )
        
        if index_path:
            checksum_path = index_path + ".checksum"
            current_checksum = self._calculate_csv_checksum()

            if os.path.exists(index_path) and os.path.exists(checksum_path):
                with open(checksum_path, 'r') as f:
                    saved_checksum = f.read().strip()

                if saved_checksum == current_checksum:
                    self.load_index(index_path)
                    logger.success(f"Loaded cached index (checksum valid: {current_checksum})")
                else:
                    # Fail fast instead of silent 30-min regeneration
                    logger.error(f"FAISS index stale! Checksum mismatch:")
                    logger.error(f"  Saved:   {saved_checksum}")
                    logger.error(f"  Current: {current_checksum}")
                    logger.error(f"Run: python e5/training/build_faiss_indices.py --incremental")
                    raise RuntimeError(
                        f"FAISS index stale (checksum mismatch). "
                        f"Run: python e5/training/build_faiss_indices.py --incremental"
                    )
            else:
                # Fail fast - require explicit index build
                logger.error(f"FAISS index not found at {index_path}")
                logger.error(f"Run: python e5/training/build_faiss_indices.py --incremental")
                raise RuntimeError(
                    f"FAISS index not found. "
                    f"Run: python e5/training/build_faiss_indices.py --incremental"
                )

    def _calculate_csv_checksum(self) -> str:
        """
        Calculate content-based fingerprint for cache invalidation.
        
        NOTE: Uses the same fingerprint method as preflight_check.py to ensure
        consistency. Only hashes question+tag content, NOT the raw file bytes
        (which can differ due to line endings, whitespace, etc.)
        """
        from fingerprint_utils import compute_dataset_fingerprint
        from pathlib import Path
        
        dataset_info = compute_dataset_fingerprint(Path(self.question_tag_csv_path))
        return dataset_info.get("fingerprint", "unknown")

    def _merge_question_answer(self, question_df: pd.DataFrame, tag_answer_df: pd.DataFrame) -> pd.DataFrame:
        merged_df = question_df.merge(tag_answer_df, on="tag", how="left")
        missing_answers = merged_df['answer'].isna().sum()
        if missing_answers:
            logger.warning(
                f"{missing_answers} question rows do not have a matching answer tag; dropping those rows"
            )
        merged_df = merged_df.dropna(subset=["answer"]).reset_index(drop=True)
        if merged_df.empty:
            raise ValueError("No valid question-answer pairs found after merging datasets")
        return merged_df
            
    def save_index(self, index_path: str):
        """Save FAISS index to disk"""
        if self.index is None:
            logger.error("No index to save")
            raise ValueError("No index to save. Initialize embeddings first.")

        try:
            logger.info(f"Saving index to {index_path}")
            # Move index back to CPU for saving (if it's a GPU index)
            if hasattr(faiss, 'index_gpu_to_cpu'):
                try:
                    index_cpu = faiss.index_gpu_to_cpu(self.index)
                    logger.info("Converted GPU index to CPU for saving")
                except Exception:
                    # Index might already be CPU-based
                    index_cpu = self.index
            else:
                # CPU-only FAISS installation
                index_cpu = self.index

            faiss.write_index(index_cpu, index_path)
            logger.success(f"Successfully saved index to {index_path}")
        except Exception as e:
            logger.exception(f"Failed to save index: {str(e)}")
            raise

    def load_index(self, index_path: str):
        """Load FAISS index from disk and move to GPU"""
        if not os.path.exists(index_path):
            logger.error(f"Index file not found: {index_path}")
            raise FileNotFoundError(f"Index file not found at {index_path}")

        try:
            logger.info(f"Loading index from {index_path}")
            index_cpu = faiss.read_index(index_path)
            self.index = initialize_faiss_gpu(index_cpu)
            logger.success(f"Successfully loaded index from {index_path} to GPU")

            # Load FAISS ID lookup (supports both new content-hash and legacy formats)
            index_dir = os.path.dirname(index_path)
            
            # Try new format first: faiss_id_lookup.json
            lookup_path = os.path.join(index_dir, "faiss_id_lookup.json")
            metadata_path = os.path.join(index_dir, "sts_metadata.json")
            
            if os.path.exists(lookup_path):
                # New content-hash-based ID format
                with open(lookup_path, 'r', encoding='utf-8') as f:
                    self.faiss_id_lookup = json.load(f)
                self.use_id_mapping = True
                self.id_scheme = 'content_hash'
                logger.info(f"  Loaded FAISS ID lookup: {len(self.faiss_id_lookup['id_to_entry']):,} entries (content-hash mode)")
            elif os.path.exists(metadata_path):
                # Legacy format: base_id_to_tag in metadata
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)

                if metadata.get('index_type') == 'IndexIDMap2' and 'tag_id_mapping' in metadata:
                    # Convert string keys back to int for lookup
                    self.base_id_to_tag = {
                        int(k): v for k, v in metadata['tag_id_mapping']['base_id_to_tag'].items()
                    }
                    self.use_id_mapping = True
                    self.id_scheme = 'tag_position'
                    logger.info(f"  Loaded tag ID mapping: {len(self.base_id_to_tag)} tags (legacy IndexIDMap2 mode)")
                else:
                    self.id_scheme = 'positional'
                    logger.info("  Index uses positional IDs (legacy mode)")
            else:
                self.id_scheme = 'positional'
                logger.info("  No ID mapping found, using positional IDs")
        except Exception as e:
            logger.exception(f"Failed to load index: {str(e)}")
            raise

        
    def search(self, query: str, k: int = 3) -> List[Tuple[str, str, float, str]]:
        """
        Search for most similar questions and return their answers using FAISS.
        
        Args:
            query: User query
            k: Number of results to return
            
        Returns:
            List of tuples containing (question, answer, similarity_score, tag)
        """
        if self.index is None:
            logger.error("Index not initialized")
            raise ValueError("Index not initialized. Please initialize embeddings first.")
            
        try:
            logger.debug(f"Processing search query: {query}")
            # Format query for E5 model using centralized prefix config
            # IMPORTANT: Must match the prefix used during indexing (E5PrefixConfig.format_sts_passage)
            query_formatted = E5PrefixConfig.format_sts_query(query)
            
            # Generate query embedding
            query_embedding = self.model.encode(
                query_formatted,
                convert_to_numpy=True,
                normalize_embeddings=True
            ).reshape(1, -1)

            print(f"Query Embedding Shape: {query_embedding.shape}")

            # Search using FAISS
            scores, indices = self.index.search(query_embedding, k)

            # Format results
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx == -1:  # FAISS returns -1 for empty results
                    continue

                # Decode tag from FAISS ID based on ID scheme
                if self.id_scheme == 'content_hash' and self.faiss_id_lookup:
                    # New content-hash mode: lookup by FAISS ID hex
                    faiss_id_hex = format(idx, 'x')
                    entry = self.faiss_id_lookup['id_to_entry'].get(faiss_id_hex)
                    if entry is None:
                        logger.warning(f"Unknown FAISS ID {faiss_id_hex} in content-hash lookup")
                        continue
                    question = entry['question']
                    tag = entry['tag']
                elif self.id_scheme == 'tag_position' and self.base_id_to_tag:
                    # Legacy IndexIDMap2 mode: decode tag from custom ID
                    base_id = idx >> 16  # Extract tag base ID
                    question_idx = idx & 0xFFFF  # Extract question index within tag
                    tag = self.base_id_to_tag.get(base_id)
                    if tag is None:
                        logger.warning(f"Unknown base_id {base_id} for FAISS ID {idx}")
                        continue
                    # Get question from df by tag and position (for display purposes)
                    tag_rows = self.df[self.df['tag'] == tag]
                    if question_idx < len(tag_rows):
                        question = tag_rows['question'].iloc[question_idx]
                    else:
                        # Fallback: use first question with this tag
                        question = tag_rows['question'].iloc[0] if len(tag_rows) > 0 else "Unknown"
                else:
                    # Positional mode: use positional index
                    if idx >= len(self.df):
                        continue
                    tag = self.df['tag'].iloc[idx]
                    question = self.df['question'].iloc[idx]

                # Get answer from tag_answer_map
                answer = self.tag_answer_map.get(tag)
                if answer is None:
                    # Fallback to CSV 'answer' column if it exists (backward compatibility)
                    if 'answer' in self.df.columns and not self.use_id_mapping:
                        answer = self.df['answer'].iloc[idx]
                    else:
                        # No answer available - tag will still be returned with answer=None
                        answer = None

                # Log warning for missing answers but don't skip - tag is still useful
                if not is_valid_answer(answer):
                    logger.debug(f"Search result has no answer (tag={tag}), returning with answer=None")

                results.append((
                    question,
                    answer,
                    float(score),
                    tag
                ))
            
            logger.debug(f"Found {len(results)} results for query")
            return results
            
        except Exception as e:
            logger.exception(f"Search operation failed: {str(e)}")
            raise


    

            
    def get_context(self, query: str, k: int = 100) -> str:
        """
        Generate a context string from top k similar questions and answers.
        
        Args:
            query: User query
            k: Number of results to include in context
            
        Returns:
            Formatted context string
        """
        try:
            logger.debug(f"Generating context for query: {query}")
            results = self.search(query, k=k)
            context = []
            
            for i, (question, answer, score, tag) in enumerate(results, k):
                context.append(
                    {
                        "question":question,
                        "answer":answer,
                        "tag":tag,
                        "score":score
                    }
                )
            
            logger.debug(f"Generated context with {len(results)} references")
            return context
            
        except Exception as e:
            logger.exception(f"Context generation failed: {str(e)}")
            raise


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = (BASE_DIR.parent / "full_dataset").resolve()


def load_tag_answers() -> dict:
    """Load tag->answer mapping from JSON (single source of truth)."""
    json_path = DATASET_DIR / "tag_answer.json"
    if not json_path.exists():
        raise FileNotFoundError(f"tag_answer.json not found at {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        tag_answers = json.load(f)
    logger.info(f"Loaded {len(tag_answers)} tag->answer mappings from {json_path}")
    return tag_answers


# ═══════════════════════════════════════════════════════════════════════════════
# PREFLIGHT CHECK - Auto-train missing/stale components before server starts
# ═══════════════════════════════════════════════════════════════════════════════
def _run_preflight():
    """
    Run preflight check with full auto-training support.
    
    This will automatically:
    - Regenerate n-gram features if missing or stale
    - Retrain tag classifier if missing or trained on different dataset/n-grams
    - Retrain consulate classifier if missing
    
    Only raises RuntimeError if auto-training fails.
    """
    from .preflight_check import PreflightChecker
    
    logger.info("🔍 Running preflight check...")
    checker = PreflightChecker(BASE_DIR.parent)
    
    # Run complete preflight check with auto-training
    exit_code = checker.run()
    
    if exit_code != 0:
        raise RuntimeError(
            "Preflight check failed. See error messages above.\n"
            "The system attempted auto-training but failed.\n"
            "Please check disk space, permissions, and try manual training."
        )
    
    logger.success("✅ Preflight check passed - all artifacts ready")

# Run preflight on module load
_run_preflight()


def _resolve_dataset_path(default_filename: str, env_var: str) -> str:
    env_override = os.getenv(env_var)
    if env_override:
        candidate = Path(env_override).expanduser()
        if not candidate.is_absolute():
            candidate = (BASE_DIR.parent / candidate).resolve()
        else:
            candidate = candidate.resolve()
        return str(candidate)
    return str((DATASET_DIR / default_filename).resolve())


QUESTION_TAG_CSV_PATH = _resolve_dataset_path("question_tag.csv", "QUESTION_TAG_CSV_PATH")
TAG_ANSWER_CSV_PATH = None  # Not needed - answers come from tag_answer.json

# FAISS index cache path - automatically regenerates when CSV files change
FAISS_INDEX_PATH = str((DATASET_DIR / "models" / "semantic" / "ec_faiss_index.bin").resolve())

# Log file paths - relative to project root for consistency
PROJECT_ROOT = BASE_DIR.parent
MAPPED_QUERIES_LOG = "mapped_queries.csv"
IRRELEVANT_QUERIES_LOG = "irrelevant_questions.csv"

rag = RAGSystem(QUESTION_TAG_CSV_PATH, TAG_ANSWER_CSV_PATH, FAISS_INDEX_PATH)

logger.info(f"RAG System initialized: {len(rag.df)} questions, {len(rag.tag_answer_map)} tags")
logger.success(f"Ready: E5 model (dim={rag.embedding_dim}), deterministic country detection")

# ═══════════════════════════════════════════════════════════════════════════════
# DUAL-SIGNAL PREDICTION SYSTEM (MANDATORY)
# ═══════════════════════════════════════════════════════════════════════════════
# Dual-signal prediction combines FAISS semantic search with neural tag classifier
# When classifier weight=0, runs in STS-only mode

logger.info("🚀 Initializing Dual-Signal Prediction System...")

# Check if classifier is enabled based on weight
_ranker_config = RankerConfig()
_classifier_enabled = _ranker_config.classifier_enabled()

# Validate required files exist before initialization (only if classifier enabled)
if _classifier_enabled:
    required_files = {
        "n-gram features": DATASET_DIR / "features" / "manual_ngrams.json",
        "tag classifier model": DATASET_DIR / "models" / "tag_classifier" / "unified_tag_classifier.pth"
    }

    missing_files = []
    for name, path in required_files.items():
        if not path.exists():
            missing_files.append(f"  - {name}: {path}")

    if missing_files:
        error_msg = (
            "CRITICAL: Dual-signal system dependencies missing:\n" +
            "\n".join(missing_files) +
            "\n\nThe system cannot start without these files."
            "\nPlease run the training scripts to generate missing artifacts."
        )
        logger.critical(error_msg)
        raise FileNotFoundError(error_msg)
else:
    logger.info("Classifier weight=0, running in STS-only mode (skipping classifier file checks)")

# Initialize dual-signal predictor (fail-fast on errors)
try:
    dual_signal_predictor = DualSignalPredictor()
    dual_signal_predictor.initialize()
    if _classifier_enabled:
        num_tags = dual_signal_predictor.classifier_matcher.num_tags
        val_acc = getattr(dual_signal_predictor.classifier_matcher, 'val_acc', 0.0)
        logger.success(f"✓ Dual-Signal ready: {num_tags}-tag classifier ({val_acc:.2f}% val acc) + FAISS fusion")
        logger.info(f"  Ranker weights: STS={dual_signal_predictor.config.ranker.weights['sts']:.2f}, "
                   f"Classifier={dual_signal_predictor.config.ranker.weights['classifier']:.2f}")
    else:
        logger.success("✓ STS-only mode ready (classifier disabled)")
except Exception as e:
    error_msg = (
        f"FATAL: Failed to initialize dual-signal system: {e}\n"
        f"The system cannot start without the dual-signal predictor.\n"
        f"Please check file permissions and model integrity."
    )
    logger.critical(error_msg)
    raise

# ═══════════════════════════════════════════════════════════════════════════════
# OPTIONAL LLM TAG ROUTER (GPT-5.2) - DISABLED BY DEFAULT
# ═══════════════════════════════════════════════════════════════════════════════

_llm_tagger_env = os.getenv("LLM_TAGGER_ENABLED")
if _llm_tagger_env is None:
    LLM_TAGGER_ENABLED = True
else:
    LLM_TAGGER_ENABLED = _llm_tagger_env == "1"
LLM_TAGGER_MODEL = os.getenv("LLM_TAGGER_MODEL", "gpt-5.2")
LLM_TAGGER_REASONING_EFFORT = os.getenv("LLM_TAGGER_REASONING_EFFORT", "low")
LLM_TAGGER_MAX_CANDIDATES = int(os.getenv("LLM_TAGGER_MAX_CANDIDATES", "30"))
LLM_TAGGER_MAX_TAGS = int(os.getenv("LLM_TAGGER_MAX_TAGS", "0"))
LLM_TAGGER_MIN_CONFIDENCE = float(os.getenv("LLM_TAGGER_MIN_CONFIDENCE", "0"))
LLM_TAGGER_MAX_QUESTION_CHARS = int(os.getenv("LLM_TAGGER_MAX_QUESTION_CHARS", "0"))
LLM_TAGGER_USE_FULL_PROMPT = os.getenv("LLM_TAGGER_USE_FULL_PROMPT", "1") == "1"
LLM_TAGGER_EXAMPLES_PATH = DATASET_DIR / "config" / "canonical_tag_examples.json"
LLM_TAGGER_STRUCTURED_OUTPUT = os.getenv("LLM_TAGGER_STRUCTURED_OUTPUT", "1") == "1"

llm_tagger = None
if LLM_TAGGER_ENABLED:
    if not os.getenv("OPENAI_API_KEY"):
        logger.warning("LLM tagger enabled but OPENAI_API_KEY is missing; disabling LLM tagger.")
    else:
        try:
            llm_tagger = LLMTagRouter(
                model=LLM_TAGGER_MODEL,
                examples_path=LLM_TAGGER_EXAMPLES_PATH,
                question_tag_csv_path=Path(QUESTION_TAG_CSV_PATH),
                reasoning_effort=LLM_TAGGER_REASONING_EFFORT,
                max_candidate_tags=LLM_TAGGER_MAX_CANDIDATES,
                max_prompt_tags=LLM_TAGGER_MAX_TAGS,
                max_question_chars=LLM_TAGGER_MAX_QUESTION_CHARS,
                use_structured_output=LLM_TAGGER_STRUCTURED_OUTPUT,
            )
            logger.success(
                f"LLM tagger enabled: model={LLM_TAGGER_MODEL}, "
                f"max_candidates={LLM_TAGGER_MAX_CANDIDATES}, max_tags={LLM_TAGGER_MAX_TAGS}"
            )
        except Exception as e:
            logger.warning(f"LLM tagger failed to initialize: {e}")
            llm_tagger = None
else:
    logger.info("LLM tagger disabled (set LLM_TAGGER_ENABLED=1 to enable)")

# Load consulate address binary classifier (for direct query detection)
logger.info("Loading consulate address classifier...")
CONSULATE_CLASSIFIER_PATH = Path(DATASET_DIR / "models" / "consulate" / "consulate_classifier.pkl")
CONSULATE_THRESHOLD_PATH = Path(DATASET_DIR / "models" / "consulate" / "consulate_classifier_threshold.json")
CONSULATE_TRAINING_DATA_PATH = Path(DATASET_DIR / "training_data" / "consulate_address_query_train.csv")

def _load_consulate_classifier():
    """Load consulate classifier, retrain if corrupt/incompatible"""
    import pickle
    
    try:
        with open(CONSULATE_CLASSIFIER_PATH, 'rb') as f:
            clf = pickle.load(f)
        with open(CONSULATE_THRESHOLD_PATH, 'r', encoding='utf-8') as f:
            threshold_data = json.load(f)
        return clf, threshold_data['threshold'], threshold_data.get('f1', 0.0)
    except Exception as e:
        logger.warning(f"Consulate classifier load failed: {e}")
        
        # Check if we can retrain
        if not CONSULATE_TRAINING_DATA_PATH.exists():
            logger.warning("No training data available for consulate classifier")
            return None, 0.75, 0.0
        
        # Delete corrupt files and retrain
        logger.info("🔄 Retraining consulate classifier...")
        try:
            if CONSULATE_CLASSIFIER_PATH.exists():
                CONSULATE_CLASSIFIER_PATH.unlink()
            if CONSULATE_THRESHOLD_PATH.exists():
                CONSULATE_THRESHOLD_PATH.unlink()
        except:
            pass
        
        # Run training
        import subprocess
        cmd = [
            sys.executable,
            str(BASE_DIR / "training" / "train_consulate_classifier.py")
        ]
        try:
            result = subprocess.run(
                cmd,
                cwd=str(BASE_DIR.parent),
                capture_output=True,
                text=True,
                timeout=600  # 10 minute timeout
            )
            if result.returncode == 0:
                # Try loading again
                with open(CONSULATE_CLASSIFIER_PATH, 'rb') as f:
                    clf = pickle.load(f)
                with open(CONSULATE_THRESHOLD_PATH, 'r', encoding='utf-8') as f:
                    threshold_data = json.load(f)
                logger.success("Consulate classifier retrained and loaded")
                return clf, threshold_data['threshold'], threshold_data.get('f1', 0.0)
            else:
                logger.error(f"Consulate training failed: {result.stderr[:300]}")
                return None, 0.75, 0.0
        except Exception as train_err:
            logger.error(f"Consulate training error: {train_err}")
            return None, 0.75, 0.0

consulate_classifier, CONSULATE_THRESHOLD, CONSULATE_F1 = _load_consulate_classifier()
if consulate_classifier is not None:
    logger.success(f"Consulate classifier loaded: threshold={CONSULATE_THRESHOLD:.3f}, F1={CONSULATE_F1:.3f}")
else:
    logger.warning("Consulate classifier unavailable, using RAG fallback only")

# Define the Pydantic model for the incoming request
class RequestBody(BaseModel):
    question: str
    messages: str
    chat_id: str

PROBABILITY_THRESHOLD = 0.6

RANDOM_RESPONSES = [
    "আপনার প্রশ্নের জন্য ধন্যবাদ, দয়া করে আরও তথ্য জানতে আবার জিজ্ঞাসা করুন।",
    "আপনার প্রশ্নের জন্য ধন্যবাদ, দয়া করে আবার বলবেন।",
    "আপনার প্রশ্নটি পরিষ্কার নয়, দয়া করে আবার জিজ্ঞাসা করুন।",
    "প্রশ্নটি বোঝা যাচ্ছে না, আরও নির্দিষ্টভাবে জিজ্ঞাসা করলে ভালো হবে।",
    "আপনার প্রশ্নের জন্য ধন্যবাদ, বিস্তারিতভাবে পুনরায় জিজ্ঞাসা করবেন কি?",
    "প্রশ্নটি একটু পরিষ্কার করে আবার বলবেন।",
    "দয়া করে আরও বিস্তারিতভাবে আপনার প্রশ্নটি করবেন।",
    "আপনার প্রশ্নটি বুঝতে কিছুটা অসুবিধা হচ্ছে, দয়া করে আরেকবার জিজ্ঞাসা করুন।",
    "অনুগ্রহ করে প্রশ্নটি পুনরায় ব্যাখ্যা করবেন, আমি সাহায্য করতে প্রস্তুত।",
    "প্রশ্নটি স্পষ্ট নয়, দয়া করে আরেকবার জিজ্ঞাসা করুন।",
    "আমি আপনার প্রশ্নটি পুরোপুরি বুঝতে পারছি না, অনুগ্রহ করে আবার বলবেন।",
    "আপনার প্রশ্নের উত্তর দিতে একটু অসুবিধা হচ্ছে, দয়া করে পরিষ্কারভাবে জিজ্ঞাসা করুন।",
    "আপনার প্রশ্ন বুঝতে অসুবিধা হচ্ছে, দয়া করে আরও স্পষ্টভাবে জিজ্ঞাসা করবেন।",
    "আপনার প্রশ্নটি পরিষ্কার নয়, দয়া করে আরও পরিষ্কারভাবে পুনরায় বলুন।",
    "আমি আপনার প্রশ্নটি ঠিকমতো বুঝতে পারিনি, দয়া করে আরেকবার বলবেন।",
    "আপনার প্রশ্নটি ঠিকমতো বুঝতে পারছি না, দয়া করে আরেকবার চেষ্টা করুন।",
    "আপনার প্রশ্নটি অস্পষ্ট, অনুগ্রহ করে আবার জিজ্ঞাসা করবেন।",
    "প্রশ্নটি ভালোভাবে বোঝা যাচ্ছে না, অনুগ্রহ করে স্পষ্ট করে আবার বলুন।",
]

# OLD RESPONSE_EXTENSIONS - Commented out (replaced with single fixed answer per Scenario 03 spec)
# RESPONSE_EXTENSIONS = [
#     "আপনার সুবিধার জন্য আর কিছু করতে পারি কি?",
#     "আপনার যদি আরও কোনো তথ্যের প্রয়োজন হয়, অনুগ্রহ করে জানাবেন।",
#     "আপনার কোনো বিষয়ে জানার থাকলে, আমি সহায়তার জন্য আছি।",
#     "আপনি কি আর কিছু জানতে চান?", 
#     "আপনার প্রশ্নের সমাধানে কি আরও কিছু সহায়তা প্রয়োজন?",
#     "আপনার সমস্যাটি সমাধানে আমি কি আর কিছু করতে পারি?",
#     "আপনার সুবিধার্থে যদি আরও কোনো তথ্য বা নির্দেশনা দরকার হয়, অনুগ্রহ করে বলবেন।",
#     "আপনাকে আর কীভাবে সাহায্য করতে পারি জানান।",
#     "আপনি যদি আরও কোনো দিক জানতে চান, আমাকে জানান।",
#     "আপনি আর কিছু জানতে চান কি?", 
#     "আপনার যদি আরেকটি প্রশ্ন থাকে, অনুগ্রহ করে জানান।"
# ]

# Fixed response extension per Scenario 03 spec (DOCX)
RESPONSE_EXTENSION = "\n\nআপনার সমস্যাটি সমাধানে আর কোনো তথ্যের প্রয়োজন রয়েছে কি?"


# List of related card issue tags (exception for category mismatch penalty)
ISSUE_LST = [
    "card_damaged_how_to_get_new_card",
    "voter_card_damaged",
    "reissue_supporting_document",
    "reissue_apply_why_pending_and_urgent_reissue_seven_days_over",
    "old_card_lost_process_to_avail_new_smart_card",
    "card_reissue_fees",
    "voter_slip_lost_how_to_get_new_card",
    "smart_card_lost_reissue_model",
    "lost_card_and_correction_same_time",
    "lost_card_correction",
    "card_lost_no_info_how_to_get_new_model",
    "receipt_lost_how_to_get_new_card",
    "new_card_got_old_card_found_what_to_do_model",
    "reissue_related_gd",
    "smart_card_lost_how_to_get_new_one_again"
]



def log_irrelevant_query(question: str, filepath=None):
        if filepath is None:
            filepath = str(PROJECT_ROOT / IRRELEVANT_QUERIES_LOG)
        lock_path = filepath + ".lock"
        with FileLock(lock_path):
            if os.path.exists(filepath):
                df = pd.read_csv(filepath, encoding='utf-8')
                if question not in df["question"].values:
                    df = pd.concat([df, pd.DataFrame([{"question": question}])], ignore_index=True)
                    df.to_csv(filepath, index=False, encoding='utf-8')
            else:
                df = pd.DataFrame([{"question": question}])
                df.to_csv(filepath, index=False, encoding='utf-8')


def log_mapped_query(user_input: str, matched_question: str, tag: str, answer: str, score: float, filepath=None):
    if filepath is None:
        filepath = str(PROJECT_ROOT / MAPPED_QUERIES_LOG)
    lock_path = filepath + ".lock"
    with FileLock(lock_path):
        file_exists = os.path.exists(filepath)

        with open(filepath, mode='a', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=["user_input", "matched_question", "tag", "answer", "score"])

            # Write header only once if file doesn't exist
            if not file_exists:
                writer.writeheader()

            writer.writerow({
                "user_input": user_input,
                "matched_question": matched_question,
                "tag": tag,
                "answer": answer,
                "score": score
            })


@app.get("/")
def read_root():
    return {"message": "Welcome to EC Bot API!"}

@app.post("/ec_bert_bot/")
async def get_response2(body: RequestBody):
    return await get_response(body)

@app.post("/ec_bot/")
async def get_response(body: RequestBody, _skip_fraction_handling: bool = False):
    start_time = time.time()
    try:

        # User actial input
        user_actual_input, messages, chatid = body.question, body.messages, body.chat_id


        logger.success(f"Actual Input: {user_actual_input}")
        # append user input to the mesaages
        try:
            messages = json.loads(messages)
        except Exception as e:
            logger.error(f"Failed to parse messages JSON: {str(e)}")
            messages = []

        
        # append user input to the mesaages
        messages.append({"role": "user", "content": user_actual_input})
        logger.success(f"Messsages: {messages}")

        # Clean and prepare user input
        user_input = clean_text(user_actual_input)
        logger.success(f"Cleaned Text: {user_input}")

        # CRITICAL: Must normalize to match training embeddings
        # Training uses: normalized_text(clean_text(q))
        # Query MUST use same pipeline!
        user_input = normalized_text(user_input)
        logger.success(f"Normalized Text: {user_input}")

        # ═══════════════════════════════════════════════════════════════════════════════
        # PRE-RAG BINARY CLASSIFIER FOR DIRECT CONSULATE ADDRESS QUERIES
        # ═══════════════════════════════════════════════════════════════════════════════
        # Check if user is asking for consulate ADDRESS (not process/documents)
        # Only runs on NEW conversations (not during active form flow)
        # Uses trained binary classifier with classification-specific instruction

        # Fixed response extension (no randomness) - per Scenario 03 spec
        response_extension = ' ' + RESPONSE_EXTENSION

        # ═══════════════════════════════════════════════════════════════════════════════
        # LLM OUT-OF-DOMAIN GATE (RUNS FIRST)
        # ═══════════════════════════════════════════════════════════════════════════════
        # LLM tagger only knows tags from question_tag.csv, so skip when:
        # - follow-up yes/no handling is active
        # - form is active (country input)
        # - consulate address intent likely (handled by classifier)

        follow_up_asked = False
        last_assistant_content = ""
        if len(messages) >= 2:
            last_assistant_msgs = [m for m in messages[:-1] if m.get("role") == "assistant"]
            if last_assistant_msgs:
                last_assistant_content = last_assistant_msgs[-1].get("content", "")
                follow_up_asked = (
                    "আপনার সমস্যাটি সমাধানে আর কোনো তথ্যের প্রয়োজন রয়েছে কি" in last_assistant_content or
                    "অনুগ্রহপূবর্ক কি তথ্য দিয়ে সাহায্য করতে পারি" in last_assistant_content
                )

        form_state_check, _, _, _ = get_form_state(messages[:-1])
        has_consulate_keyword = any(kw in user_input.lower() for kw in CONSULATE_ADDRESS_KEYWORDS)
        has_ood_keyword = any(kw in user_input.lower() for kw in LLM_OOD_KEYWORDS)

        llm_gate_ran = False
        if has_ood_keyword and not follow_up_asked and form_state_check == "none" and not has_consulate_keyword:
            response_tag = "unable_to_answer"
            response = rag.tag_answer_map.get(
                "unable_to_answer",
                "দুঃখিত, আমি এই প্রশ্নের উত্তর দিতে পারছি না।"
            )
            response = response + response_extension
            end_time = time.time()

            assistant_message = {"role": "assistant", "content": response, "tag": response_tag}
            messages.append(assistant_message)

            if len(messages) >= 8:
                messages = messages[-6:]

            messages_str = json.dumps(messages, ensure_ascii=False)

            logger.info("[LLM GATE] OOD keyword detected, returning unable_to_answer")
            return {
                "id": 0,
                "response": response,
                "response_tag": response_tag,
                "time_taken": end_time - start_time,
                "messages": messages_str,
                "is_repeat_again": False,
                "is_conversation_finished": False,
                "is_agent_calling": False,
                "probability": 1.0,
                "prediction_source": "llm_out_of_domain_keyword",
                "user_input": f'User Input: {user_input}\nLLM Gate: ood_keyword',
                "is_relevant": False,
            }

        if llm_tagger is not None and not follow_up_asked and form_state_check == "none" and not has_consulate_keyword:
            llm_gate_ran = True
            llm_gate_tag = None
            try:
                llm_gate_tag = llm_tagger.classify(user_actual_input)
            except Exception as e:
                logger.warning(f"[LLM GATE] Failed to classify: {e}")
                llm_gate_tag = None
            logger.info(f"[LLM GATE] Tag={llm_gate_tag}")
            if llm_gate_tag == "unable_to_answer":
                response_tag = "unable_to_answer"
                response = rag.tag_answer_map.get(
                    "unable_to_answer",
                    "দুঃখিত, আমি এই প্রশ্নের উত্তর দিতে পারছি না।"
                )
                response = response + response_extension
                end_time = time.time()

                assistant_message = {"role": "assistant", "content": response, "tag": response_tag}
                messages.append(assistant_message)

                if len(messages) >= 8:
                    messages = messages[-6:]

                messages_str = json.dumps(messages, ensure_ascii=False)

                return {
                    "id": 0,
                    "response": response,
                    "response_tag": response_tag,
                    "time_taken": end_time - start_time,
                    "messages": messages_str,
                    "is_repeat_again": False,
                    "is_conversation_finished": False,
                    "is_agent_calling": False,
                    "probability": 1.0,
                    "prediction_source": "llm_out_of_domain",
                    "user_input": f'User Input: {user_input}\nLLM Gate: unable_to_answer',
                    "is_relevant": False,
                }

        # ═══════════════════════════════════════════════════════════════════════════════
        # YES/NO DETECTION FOR FOLLOW-UP QUESTION
        # ═══════════════════════════════════════════════════════════════════════════════
        # Check if previous message asked "আপনার সমস্যাটি সমাধানে..." or "অনুগ্রহপূবর্ক কি তথ্য..."
        # Handle yes/no responses with spam protection (max 3 consecutive)
        
        def count_consecutive_yesno(msgs):
            """Count consecutive yes/no handler responses"""
            count = 0
            for msg in reversed(msgs):
                if msg.get("role") == "assistant":
                    tag = msg.get("tag", "")
                    if tag == "need_more_help":
                        count += 1
                    else:
                        break  # Non-yesno response found, stop counting
            return count
        
        if follow_up_asked:
            logger.info(f"[YES/NO] Previous message asked follow-up question")
                    
            # Check for yes/no in user input
            if is_yes(user_actual_input):
                # Count consecutive yes responses (already in history)
                yesno_count = count_consecutive_yesno(messages[:-1])
                logger.info(f"[YES/NO] User said YES, consecutive count in history: {yesno_count}")
                        
                # Count >= 2 means this is the 3rd YES (2 already in history + current)
                if yesno_count >= 2:
                    # SPAM DETECTED - 3rd consecutive yes without asking question
                    logger.warning(f"[YES/NO] SPAM DETECTED - {yesno_count + 1} consecutive yes, ending conversation")
                            
                    response_tag = "goodbye"
                    response = "বাংলাদেশ নির্বাচন কমিশনের তথ্য সার্ভিসের পক্ষ থেকে আপনাকে ধন্যবাদ।"
                    end_time = time.time()
                            
                    assistant_message = {"role": "assistant", "content": response, "tag": response_tag}
                    messages.append(assistant_message)
                            
                    if len(messages) >= 8:
                        messages = messages[-6:]
                            
                    messages_str = json.dumps(messages, ensure_ascii=False)
                            
                    return {
                        "id": 0,
                        "response": response,
                        "response_tag": response_tag,
                        "time_taken": end_time - start_time,
                        "messages": messages_str,
                        "is_repeat_again": False,
                        "is_conversation_finished": True,
                        "is_agent_calling": False,
                        "probability": 1.0,
                        "prediction_source": "yesno_spam_handler",
                        "user_input": f'User Input: {user_input}\nDetected: YES (spam)',
                        "is_relevant": True,
                    }
                else:
                    # Normal YES - ask what help they need (no extension)
                    logger.success(f"[YES/NO] User needs more help, asking what they need")
                            
                    response_tag = "need_more_help"
                    response = "অনুগ্রহপূবর্ক কি তথ্য দিয়ে সাহায্য করতে পারি?"
                    end_time = time.time()
                            
                    assistant_message = {"role": "assistant", "content": response, "tag": response_tag}
                    messages.append(assistant_message)
                            
                    if len(messages) >= 8:
                        messages = messages[-6:]
                            
                    messages_str = json.dumps(messages, ensure_ascii=False)
                            
                    return {
                        "id": 0,
                        "response": response,
                        "response_tag": response_tag,
                        "time_taken": end_time - start_time,
                        "messages": messages_str,
                        "is_repeat_again": False,
                        "is_conversation_finished": False,
                        "is_agent_calling": False,
                        "probability": 1.0,
                        "prediction_source": "yesno_handler",
                        "user_input": f'User Input: {user_input}\nDetected: YES',
                        "is_relevant": True,
                    }

            elif is_no(user_actual_input):
                # User said NO - end conversation with thanks
                logger.success(f"[YES/NO] User said NO, ending conversation with thanks")
                        
                response_tag = "goodbye"
                response = "বাংলাদেশ নির্বাচন কমিশনের তথ্য সার্ভিসের পক্ষ থেকে আপনাকে ধন্যবাদ।"
                end_time = time.time()
                        
                assistant_message = {"role": "assistant", "content": response, "tag": response_tag}
                messages.append(assistant_message)
                        
                if len(messages) >= 8:
                    messages = messages[-6:]
                        
                messages_str = json.dumps(messages, ensure_ascii=False)
                        
                return {
                    "id": 0,
                    "response": response,
                    "response_tag": response_tag,
                    "time_taken": end_time - start_time,
                    "messages": messages_str,
                    "is_repeat_again": False,
                    "is_conversation_finished": True,
                    "is_agent_calling": False,
                    "probability": 1.0,
                    "prediction_source": "yesno_handler",
                    "user_input": f'User Input: {user_input}\nDetected: NO',
                    "is_relevant": True,
                }
            else:
                # Not yes/no - continue to normal pipeline
                logger.info(f"[YES/NO] Not yes/no response, continuing to normal pipeline")

        logger.info(f"[CONSULATE CLASSIFIER] Form state check: '{form_state_check}' (messages count: {len(messages)-1})")

        if form_state_check == "none" and consulate_classifier is not None:
            logger.info(f"[CONSULATE CLASSIFIER] Running binary intent classification (form_state='none')...")

            # Generate embedding with CLASSIFICATION instruction (different from RAG!)
            prefix = f"Instruct: {CONSULATE_CLASSIFICATION_INSTRUCTION}\nQuery: "
            query_formatted = f"{prefix}{user_input}"

            query_embedding = rag.model.encode(
                query_formatted,
                convert_to_numpy=True,
                normalize_embeddings=True
            ).reshape(1, -1)

            # Get probability for "asking for address" class
            consulate_prob = consulate_classifier.predict_proba(query_embedding)[0][1]
            logger.info(f"[CONSULATE CLASSIFIER] P(address_query)={consulate_prob:.3f}, threshold={CONSULATE_THRESHOLD:.3f}")

            # For borderline cases (probability < 0.7), require address-related keywords
            # This prevents false positives like "কুয়েতে এনআইডি নিবন্ধনের সুযোগ কেমন?"
            # (asking about opportunity, not address)
            has_address_keyword = any(kw in user_input.lower() for kw in CONSULATE_ADDRESS_KEYWORDS)
            
            # Higher confidence threshold if no address keywords present
            effective_threshold = CONSULATE_THRESHOLD if has_address_keyword else max(0.70, CONSULATE_THRESHOLD)
            
            if consulate_prob >= effective_threshold:
                logger.success(f"[CONSULATE CLASSIFIER] Detected consulate address query intent (has_keyword={has_address_keyword})")

                # Extract country from user input
                detected_country = detect_country(user_input)

                if detected_country:
                    # APPROVED COUNTRY - Return consulate info directly
                    logger.success(f"[CONSULATE CLASSIFIER] Approved country: {detected_country}")

                    consulate_info = format_consulate_info(detected_country)

                    # Generate country-specific tag for IVR system
                    country_tag_suffix = country_to_tag_suffix(detected_country)
                    response_tag = f"foreign_resident_consulate_info_{country_tag_suffix}"

                    # Create response with country-specific tag
                    final_output = {
                        "question": f"প্রবাসী নিবন্ধন - {detected_country} (Classifier)",
                        "answer": consulate_info,
                        "tag": response_tag,
                        "score": consulate_prob,
                        "form_completed": True,
                        "direct_detection": True
                    }

                    log_mapped_query(
                        user_input=user_input,
                        matched_question=final_output['question'],
                        tag=final_output['tag'],
                        answer=final_output['answer'],
                        score=final_output['score']
                    )

                    response_tag = final_output['tag']
                    response = final_output['answer']
                    end_time = time.time()
                    is_relevant, score = True, consulate_prob

                    # Form completion = no extension
                    # response_extension = ""
                    # CONSULATE
                    
                    
                    response = response + response_extension

                    # Create assistant message (IVR only needs tag)
                    assistant_message = {
                        "role": "assistant",
                        "content": response,
                        "tag": response_tag
                    }
                    messages.append(assistant_message)

                    # No special tags
                    isRepeatAgain = False
                    isConversationFinished = False
                    isAgentCalling = False

                    # Truncate if needed
                    if len(messages) >= 8:
                        messages = messages[-6:]

                    messages_str = json.dumps(messages, ensure_ascii=False)

                    logger.success(f"[CONSULATE CLASSIFIER] Bypassed RAG, returned consulate info directly")

                    return {
                        "id": 0,
                        "response": response,
                        "response_tag": response_tag,
                        "time_taken": end_time - start_time,
                        "messages": messages_str,
                        "is_repeat_again": isRepeatAgain,
                        "is_conversation_finished": isConversationFinished,
                        "is_agent_calling": isAgentCalling,
                        "probability": final_output['score'],
                        "prediction_source": "consulate_classifier",
                        "user_input": f'User Input: {user_input}\nClassifier Detection: {detected_country}',
                        "is_relevant": is_relevant,
                    }

                elif detect_any_country(user_input):
                    # UNAPPROVED COUNTRY - Return "no consulate" message
                    logger.info(f"[CONSULATE CLASSIFIER] × Unapproved country detected")

                    final_output = {
                        "question": "প্রবাসী নিবন্ধন - অসমর্থিত দেশ (Classifier)",
                        "answer": "আপনি যে দেশে বসবাস করছেন, সেখানে কনস্যুলেট অফিস নেই।",
                        "tag": "foreign_resident_no_consulate",  # Reuse existing tag
                        "score": consulate_prob,
                        "form_completed": True,
                        "direct_detection": True
                    }

                    log_mapped_query(
                        user_input=user_input,
                        matched_question=final_output['question'],
                        tag=final_output['tag'],
                        answer=final_output['answer'],
                        score=final_output['score']
                    )

                    response_tag = final_output['tag']
                    response = final_output['answer']
                    end_time = time.time()
                    is_relevant, score = True, consulate_prob

                    # apner ki ar question ase
                    # response_extension = ""
                    response = response + response_extension

                    assistant_message = {
                        "role": "assistant",
                        "content": response,
                        "tag": response_tag,
                        "form_completed": True
                    }
                    messages.append(assistant_message)

                    isRepeatAgain = False
                    isConversationFinished = False
                    isAgentCalling = False

                    if len(messages) >= 8:
                        messages = messages[-6:]

                    messages_str = json.dumps(messages, ensure_ascii=False)

                    logger.success(f"[CONSULATE CLASSIFIER] Returned 'no consulate' message")

                    return {
                        "id": 0,
                        "response": response,
                        "response_tag": response_tag,
                        "time_taken": end_time - start_time,
                        "messages": messages_str,
                        "is_repeat_again": isRepeatAgain,
                        "is_conversation_finished": isConversationFinished,
                        "is_agent_calling": isAgentCalling,
                        "probability": final_output['score'],
                        "prediction_source": "consulate_classifier",
                        "user_input": f'User Input: {user_input}\nClassifier Detection: Unapproved Country',
                        "is_relevant": is_relevant,
                    }

                else:
                    # NO COUNTRY FOUND - Fall back to RAG
                    logger.info(f"[CONSULATE CLASSIFIER] No country detected, falling back to RAG")
                    # Continue to RAG pipeline below

            else:
                logger.info(f"[CONSULATE CLASSIFIER] Below threshold, continuing to RAG")
                # Continue to RAG pipeline below
        else:
            if consulate_classifier is not None:
                logger.info(f"[CONSULATE CLASSIFIER] Skipped - active form detected (state='{form_state_check}')")
            else:
                logger.debug(f"[CONSULATE CLASSIFIER] Skipped - classifier not loaded")

        # ═══════════════════════════════════════════════════════════════════════════════
        # MULTI-TURN STATE HANDLING - DUAL RAG ARCHITECTURE
        # Check if we're in a multi-turn conversation (form-like dialogue)
        # IMPROVED Flow:
        #   1. Check form state BEFORE any RAG calls
        #   2. If INTERRUPTED → Handle resume/cancel (no RAG needed)
        #   3. If ACTIVE or no form → ALWAYS run Main RAG FIRST
        #   4. Pass RAG result to form handler to check:
        #      - Is it foreign_resident_country_input? → Use country detector
        #      - Is it same tag as original? → User is repeating/clarifying
        #      - Is it different? → Interruption
        logger.info(f"[PIPELINE] Checking multi-turn state (history size: {len(messages)-1})")

        # Check current form state
        form_state, form_group, form_tag, original_question = get_form_state(messages[:-1])
        logger.info(f"[PIPELINE] Form state: {form_state}, group: {form_group}, tag: {form_tag}")

        dual_signal_result = None
        faiss_results = None
        llm_candidates = None

        if form_state in ("form_just_got_active", "first_interruption"):
            # FORM ACTIVE: ALL input is treated as country input attempts
            # Use deterministic country detection (no RAG needed)
            logger.info(f"[PIPELINE] Form active (state={form_state}), using deterministic country detection")

            # Create a dummy result for form handler - actual detection happens in multi_turn_state.py
            # The form handler will use detect_country() and detect_any_country() directly
            most_relevant_output_first_stage = [{
                "question": "Country Input Detection (Deterministic)",
                "answer": "Country input",
                "tag": "foreign_resident_country_input",
                "score": 1.0  # Dummy score, not used
            }]

            # Pass result to form handler for retry logic
            rag_result = most_relevant_output_first_stage[0]
            logger.info(f"[PIPELINE] Using deterministic country detection")

            multi_turn_response_v2 = process_multi_turn_query(
                user_input,
                messages[:-1],
                current_rag_result=rag_result,  # Pass dummy result
                country_detector=None  # Not needed - using detect_country() directly
            )

            if multi_turn_response_v2:
                # Form handler provided response (country processed or retry/cancel)
                logger.info(f"[PIPELINE]  Form handler response: tag={multi_turn_response_v2['tag']}")
                most_relevant_output_first_stage = [multi_turn_response_v2]
                
        else:
            # ACTIVE (form_just_got_active) or no form → ALWAYS run Main RAG FIRST
            # This is CRITICAL for detecting:
            # - User repeating the same question
            # - User asking different question (interruption)
            # - User providing country input (foreign_resident_country_input tag)
            logger.info(f"[PIPELINE] Form state is {form_state}, running Main RAG FIRST")

            # DUAL-SIGNAL PREDICTION (FAISS + Classifier + Ranker)
            logger.info(f"[DUAL-SIGNAL] Running dual-signal prediction (FAISS + Classifier + Ranker)")

            # Get FAISS results from RAG
            # k=100 provides good tag diversity (~150-200 unique tags) for fusion while being more efficient than k=640
            faiss_results = rag.get_context(user_input, k=100)

            # Run dual-signal fusion
            dual_signal_result = dual_signal_predictor.predict(
                question=user_input,
                faiss_results=faiss_results,
                fusion_top_k=10
            )

            # Convert dual-signal format to e5_main.py format
            # Extract the matched question and prediction source from the best candidate
            # Question is nested in signals.sts.question
            best_candidate = dual_signal_result['candidates'][0] if dual_signal_result['candidates'] else {}
            sts_signal = best_candidate.get('signals', {}).get('sts', {}) if isinstance(best_candidate, dict) else {}
            matched_question = sts_signal.get('question', user_input) if isinstance(sts_signal, dict) else user_input
            prediction_source = best_candidate.get('source', 'unknown') if isinstance(best_candidate, dict) else 'unknown'

            most_relevant_output_first_stage = [{
                'tag': dual_signal_result['primary_tag'],
                'answer': dual_signal_result['answer'],
                'score': dual_signal_result['confidence'],
                'question': matched_question,
                'prediction_source': prediction_source,
                'dual_signal_telemetry': dual_signal_result['telemetry'],
                'dual_signal_candidates': dual_signal_result['candidates'],
                'score_breakdown': dual_signal_result.get('score_breakdown'),
            }]
            if llm_tagger is not None:
                llm_candidates = collect_candidate_tags(
                    dual_signal_result,
                    faiss_results,
                    LLM_TAGGER_MAX_CANDIDATES
                )
            logger.info(f"[DUAL-SIGNAL] Best result: tag={dual_signal_result['primary_tag']}, "
                       f"confidence={dual_signal_result['confidence']:.3f}")

            # SECOND PASS: Check if main RAG result triggers form handling
            rag_result = most_relevant_output_first_stage[0]
            logger.info(f"[PIPELINE] Main RAG result: tag={rag_result['tag']}, score={rag_result.get('score') or 0:.3f}")

            multi_turn_response_v2 = process_multi_turn_query(
                user_input,
                messages[:-1],
                current_rag_result=rag_result,  # Pass main RAG result
                country_detector=None  # Not needed - using detect_country() directly
            )

            if multi_turn_response_v2:
                # Form handler provided override (country detected or form handling)
                logger.info(f"[PIPELINE]  Form handler override after RAG: tag={multi_turn_response_v2['tag']}")
                most_relevant_output_first_stage = [multi_turn_response_v2]

        # ═══════════════════════════════════════════════════════════════════════════════
        # CONTEXT DETECTION FOR FRACTIONS (Previous-Context-Capture Feature)
        # ═══════════════════════════════════════════════════════════════════════════════
        # Handle ambiguous follow-up questions by using previous conversation context
        # Only runs if result is NOT from form/consulate handlers AND not in recursive call

        final_output = most_relevant_output_first_stage[0]

        # Optional LLM tag router override (uses canonical examples)
        if llm_tagger is not None and llm_candidates is not None and not llm_gate_ran:
            llm_skip = (
                final_output.get('form_completed')
                or final_output.get('form_cancelled')
                or final_output.get('form_retry')
                or final_output.get('form_resumed')
                or final_output.get('direct_detection')
            )
            llm_confidence_ok = (
                dual_signal_result is None
                or dual_signal_result.get("confidence", 0.0) >= LLM_TAGGER_MIN_CONFIDENCE
            )
            if not llm_skip and llm_confidence_ok:
                llm_tag = None
                prompt_candidates = None if LLM_TAGGER_USE_FULL_PROMPT else llm_candidates
                try:
                    llm_tag = llm_tagger.classify(user_actual_input, prompt_candidates)
                except Exception as e:
                    logger.warning(f"[LLM TAGGER] Failed to classify: {e}")

                if llm_tag:
                    llm_question = llm_tagger.get_canonical_question(llm_tag) or final_output.get("question", user_input)
                    llm_answer = rag.tag_answer_map.get(llm_tag)
                    if not is_valid_answer(llm_answer):
                        llm_tag = "unable_to_answer"
                        llm_answer = rag.tag_answer_map.get(
                            "unable_to_answer",
                            "দুঃখিত, আমি এই প্রশ্নের উত্তর দিতে পারছি না।"
                        )
                    final_output = {
                        "question": llm_question,
                        "answer": llm_answer,
                        "tag": llm_tag,
                        "score": 1.0,
                        "prediction_source": "llm_tagger",
                        "llm_override": True,
                        "llm_candidates": llm_candidates,
                    }
                    logger.info(f"[LLM TAGGER] Override tag={llm_tag}")

        # Skip fraction detection if:
        # 1. From form/consulate handler
        # 2. Already handling fraction recursion (_skip_fraction_handling flag)
        if (not final_output.get('form_completed') and
            not final_output.get('direct_detection') and
            not _skip_fraction_handling and
            not final_output.get('llm_override')):
            if 'fraction' == final_output.get('tag'):
                print("\n" + "🔍" * 40)
                print("⚠️  FRACTION TAG DETECTED - CONTEXT DETECTION TRIGGERED")
                print("🔍" * 40)
                logger.info(f"[CONTEXT DETECTION] Fraction tag detected, attempting context augmentation")

                try:
                    last_tag = previous_tag(messages)
                    print(f"[DEBUG] First stage hit 'fraction'. Using previous assistant tag: {last_tag}")
                    print(f"[DEBUG] LEVEL lookup for previous tag -> {LEVEL.get(last_tag)}")
                    print(f"\n🎯 CONTEXT AUGMENTATION PIPELINE:")
                    print(f"   Step 1: Extract previous assistant tag")
                    print(f"           ↳ Previous tag: '{last_tag}'")
                    print(f"   Step 2: Lookup category in LEVEL mapper")
                    print(f"           ↳ Category: '{LEVEL.get(last_tag)}'")

                    if LEVEL.get(last_tag) is not None:
                        original_query = user_input
                        user_input_augmented = user_input + ' ' + str(LEVEL.get(last_tag))
                        print(f"   Step 3: Augment query with category context")
                        print(f"           ↳ BEFORE: '{original_query}'")
                        print(f"           ↳ AFTER:  '{user_input_augmented}'")
                        print(f"   Step 4: Re-run FULL PIPELINE with augmented query")
                        print(f"           ↳ Recursively calling get_response() with augmented query")
                        print("🔍" * 40 + "\n")
                        logger.info(f"[CONTEXT DETECTION] Augmented query: {user_input_augmented}")
                        logger.info(f"[CONTEXT DETECTION] Re-running full pipeline with augmented query")

                        # RECURSIVE PIPELINE CALL with augmented query
                        # Remove the current user message from history (get_response will append it)
                        messages_without_current = messages[:-1]

                        # Create new request body with augmented query
                        augmented_body = RequestBody(
                            question=user_input_augmented,  # Use raw augmented query (will be cleaned/normalized in recursive call)
                            messages=json.dumps(messages_without_current),
                            chat_id=chatid
                        )

                        # Recursive call with fraction handling disabled to prevent infinite loop
                        logger.info(f"[CONTEXT DETECTION] Calling get_response recursively (fraction handling disabled)")
                        recursive_result = await get_response(augmented_body, _skip_fraction_handling=True)

                        print(f"\n✅ RECURSIVE PIPELINE COMPLETE")
                        print(f"   Returned tag: '{recursive_result.get('response_tag')}'")
                        print(f"   Returned score: {recursive_result.get('probability') or 0:.4f}")
                        print(f"   Returning result directly to user")
                        logger.success(f"[CONTEXT DETECTION] Recursive call complete, returning result")

                        # Return the recursive result directly (it's already a complete response)
                        return recursive_result
                    else:
                        # LEVEL lookup failed
                        print(f"\n❌ LEVEL MAPPER LOOKUP FAILED")
                        print(f"   Previous tag '{last_tag}' not found in parent_mapper.json")
                        print(f"   Falling back to scanning first-stage candidate list...")
                        logger.warning(f"[CONTEXT DETECTION] LEVEL lookup failed for tag: {last_tag}")

                        print(f"   Scanning for non-fraction candidates (max 620 candidates)...")
                        final_output = None
                        for i, candidate in enumerate(most_relevant_output_first_stage[:620]):
                            if candidate.get('tag') != 'fraction':
                                final_output = candidate
                                print(f"   ✅ Found non-fraction at index {i}: tag='{candidate['tag']}'")
                                logger.info(f"[CONTEXT DETECTION] Found non-fraction fallback at index {i}")
                                break
                        
                        if final_output is None:
                            # All candidates are fractions, use first one with low score
                            final_output = most_relevant_output_first_stage[0].copy()
                            final_output['score'] = 0.1
                            print(f"   ❌ Only fraction candidates found - forcing low score (0.1)")
                            logger.warning(f"[CONTEXT DETECTION] All candidates are fractions, forced score=0.1")

                        most_relevant_output_first_stage = [final_output]
                        
                except Exception as e:
                    logger.error(f"[CONTEXT DETECTION] Exception: {e}")
                    print(f"[DEBUG] Exception while handling fraction fallback: {e}")
                    
                    # Final safety fallback - scan for any non-fraction
                    logger.info(f"[CONTEXT DETECTION] Exception caught, attempting global fraction scan")
                    if final_output is None or final_output.get('tag') == 'fraction':
                        found_non_fraction = False
                        for i, candidate in enumerate(most_relevant_output_first_stage[:620]):
                            if candidate.get('tag') != 'fraction':
                                final_output = candidate
                                found_non_fraction = True
                                break
                        
                        if not found_non_fraction:
                            final_output = most_relevant_output_first_stage[0].copy() if most_relevant_output_first_stage else {'tag': 'error', 'score': 0.0, 'answer': 'No candidates found'}
                            final_output['score'] = 0.1
                            logger.warning(f"[CONTEXT DETECTION] Global scan failed, forced score=0.1")
                        
                        most_relevant_output_first_stage = [final_output]
                
                # Re-assign final_output after context detection
                final_output = most_relevant_output_first_stage[0]
                logger.success(f"[CONTEXT DETECTION] Complete. Final tag: {final_output['tag']}, score: {final_output.get('score') or 0:.3f}")
        
        # ═══════════════════════════════════════════════════════════════════════════════
        
        # Saving the output to a file named "model_limitations.text"
        # with open("model_limitations.txt", "w", encoding="utf-8") as f:
        #     f.write(f"User Input: {user_input}\n")
        #     for q, a, s, t in most_relevant_output_first_stage[0]:
        #         f.write(f"Mapped Question: {q}\nAnswer: {a}\nTag: {t}\n Score: {s:.4f}\n\n")
        #     f.write("-"*80 + "\n")
        
        # Log mapped query (final_output already assigned above)
        log_mapped_query(
            user_input=user_input,
            matched_question=final_output['question'],
            tag=final_output['tag'],
            answer=final_output['answer'],
            score=final_output['score']
        )



        response_tag  = final_output['tag']

        # Check raw STS score threshold - if below threshold, use unable_to_answer
        score_breakdown = final_output.get('score_breakdown', {})
        sts_info = score_breakdown.get('sts', {})
        raw_sts = sts_info.get('raw', 0.0)
        raw_sts_threshold = _ranker_config.min_raw_sts_threshold

        if final_output.get('llm_override'):
            raw_sts = final_output.get('score') or 1.0
        elif raw_sts < raw_sts_threshold:
            logger.info(f"[PIPELINE] Raw STS score {raw_sts:.4f} < threshold {raw_sts_threshold}, using unable_to_answer")
            response_tag = "unable_to_answer"
            final_output['tag'] = "unable_to_answer"
            # Get response from tag_answer.json via rag.tag_answer_map
            final_output['answer'] = rag.tag_answer_map.get("unable_to_answer", "দুঃখিত, আমি এই প্রশ্নের উত্তর দিতে পারছি না।")

        # Initialize followup_metadata before if/else to avoid scope issues
        followup_metadata = {}

        if (not final_output.get('llm_override') and
            (final_output.get('score') or 0) <= PROBABILITY_THRESHOLD):
            # Log to irrelevant dataset
            logger.warning(f"[PIPELINE] Low confidence score: {final_output.get('score') or 0:.3f} <= {PROBABILITY_THRESHOLD}")
            log_irrelevant_query(user_actual_input)

            response = random.choice(RANDOM_RESPONSES)
            if response_tag not in ['agent_calling', 'goodbye', 'greetings']:
                response_tag = "out_of_the_box"

            # response_tag = "agent_call_request"
        else:
            logger.info(f"[PIPELINE] Using RAG answer for tag: {response_tag}, score: {final_output.get('score') or 0:.3f}")
            # response_extension = random.choice(RESPONSE_EXTENSIONS)
            response = final_output['answer']

            # Final validation before returning to user
            if not is_valid_answer(response):
                logger.error(f"CRITICAL: Invalid answer detected before response (tag={response_tag}, answer={str(response)[:50]})")
                # Force fallback to irrelevant response
                response = random.choice(RANDOM_RESPONSES)
                response_tag = "out_of_the_box"
                final_output['score'] = 0.0
                log_irrelevant_query(user_actual_input)

            # CHECK IF RESPONSE CAME FROM FORM HANDLER
            # Form handler already includes proper follow-up/country questions
            came_from_form_handler = (final_output.get('form_resumed', False) or
                                     final_output.get('form_completed', False) or
                                     final_output.get('form_cancelled', False) or
                                     final_output.get('form_retry', False))
            
            # APPEND FOLLOW-UP QUESTION FOR MULTI-TURN FORMS
            # Some tags should append a follow-up question to start conversation
            # Only append if NOT already in this form group AND not from form handler
            if not came_from_form_handler:
                followup_text, followup_metadata = should_append_followup(response_tag, messages[:-1])

                # FIX: Check if user already mentioned country in initial query
                # If so, extract country and provide consulate info directly (skip form)
                if followup_text and followup_metadata.get('country_question_asked'):
                    # Try normalized input first (matches RAG pipeline behavior)
                    detected_country_preemptive = detect_country(user_input)

                    # FALLBACK: If fails, try original input (better Unicode preservation)
                    if not detected_country_preemptive:
                        detected_country_preemptive = detect_country(user_actual_input)
                        if detected_country_preemptive:
                            logger.info(f"[PIPELINE] Country found in ORIGINAL input (fallback): {detected_country_preemptive}")

                    if detected_country_preemptive:
                        # User already mentioned country - provide consulate info directly
                        logger.info(f"[PIPELINE] Country detected in initial query: {detected_country_preemptive}")
                        logger.info(f"[PIPELINE] Skipping form, providing consulate info directly")

                        consulate_info = format_consulate_info(detected_country_preemptive)

                        # Generate country-specific tag for IVR system
                        country_tag_suffix = country_to_tag_suffix(detected_country_preemptive)
                        response_tag = f"foreign_resident_consulate_info_{country_tag_suffix}"

                        # Replace response with consulate info
                        response = consulate_info

                        # Mark form as completed (no form actually started)
                        final_output['form_completed'] = True
                        final_output['tag'] = response_tag

                        # Clear followup metadata (don't start form)
                        followup_text = None
                        followup_metadata = {}

                        logger.success(f"[PIPELINE] Extracted country from initial query, bypassed form with tag: {response_tag}")

                if followup_text:
                    logger.info(f"[PIPELINE] Appending follow-up question to response for tag: {response_tag}")
                    response = response + followup_text

            # CHECK FOR FORM INTERRUPTION
            # If user was in a form and asked a different question, ask if they want to resume
            # Skip if response came from form handler

        end_time = time.time()

        _score = final_output.get('score') or 0
        is_relevant, score = _score > PROBABILITY_THRESHOLD, _score 

        # response_extension = " আপনার কি আর কোন প্রশ্ন আছে?"
        # response_extension = ""
        # response_extension = random.choice(RESPONSE_EXTENSIONS)


        # Check if this is a form-related tag (form tags have their own follow-up question)
        is_form_tag = get_form_group(response_tag) is not None

        # Check if form completed (consulate info, no consulate, or cancelled tags)
        is_form_completion = response_tag in ['foreign_resident_consulate_info', 'foreign_resident_no_consulate', 'foreign_resident_form_cancelled']

        # Check if form was cancelled (already has "আপনার কি আর কোন প্রশ্ন আছে?" in answer)
        is_form_cancelled = final_output.get('form_cancelled', False)

        # Check if this is a form retry (already has country question)
        is_form_retry = final_output.get('form_retry', False)

        # no need to add extension for these tags:
        # - greetings, goodbye, repeat_again, agent_calling (special tags)
        # - form tags (they have their own follow-up question "আপনি কোন দেশ থেকে...")
        # - form completion tags (conversation flow is complete)
        # - form cancelled (already has the question in answer)
        # - interruption question was appended (user needs to answer yes/no first)
        # - form retry (already has country question "আপনি কোন দেশ থেকে... সেটা বলেন।")
        # if response_tag=='greetings':
        #     response = "অনুগ্রহপূবর্ক কি তথ্য দিয়ে সাহায্য করতে পারি?"

        # if response_tag=='ask_if_any_other_questions':
        #     response = 'দুঃখিত, আপনার প্রশ্নটি পরিষ্কার নয়। অনুগ্রহপূর্বক পুনরায় প্রশ্নটি করুন।'

        if (response_tag == 'greeting_and_request_for_question' or response_tag=='greetings' or response_tag=='goodbye' or
            response_tag=='repeat_again' or response_tag=='agent_calling' or
            is_form_tag or is_form_completion or is_form_cancelled or is_form_retry):
            response_extension = ""
            # response_extension = random.choice(RESPONSE_EXTENSIONS)

        if response != "key_pad_needed":
            response = response

        response = response + response_extension

        # APPEND BOT RESPONSE (IVR ONLY NEEDS TAG)
        # Form state is tracked by checking the last assistant tag
        # No metadata needed in message history
        assistant_message = {"role": "assistant", "content": response, "tag": response_tag}

        # Note: followup_metadata and form_completed are used INTERNALLY for logging
        # but are NOT sent to the client in the message history
        # IVR system determines which audio to play based solely on the tag

        messages.append(assistant_message)
        
        # Handle special tags based on response_tag
        if response_tag == "repeat_again":

            messages.pop()
            # Get the last assistant's CONTENT (not tag) for repeating
            assistant_messages = [msg for msg in messages if msg["role"] == "assistant"]

            if assistant_messages:
                last_assistant_content = assistant_messages[-1].get("content", "")
                last_assistant_tag = assistant_messages[-1].get("tag", "repeat_again")

                # PREVENT repeat after conversation-ending tags (prevents double-pop bug)
                if last_assistant_tag in ["goodbye", "closing_statement"]:
                    # Re-show goodbye/closing message WITHOUT repeat wrapper, WITHOUT setting conversation end flags
                    isRepeatAgain = False
                    response = last_assistant_content
                    response_tag = last_assistant_tag
                else:
                    # Normal repeat logic
                    isRepeatAgain = True
                    # if there is a repeat again of repeat again response, then replace it
                    response = "জি ধন্যবাদ। আমি উত্তরটি আবার বলছি। "+last_assistant_content.replace("জি ধন্যবাদ। আমি উত্তরটি আবার বলছি। ","")
                    response_tag = last_assistant_tag  # Use the actual tag from last response
            else:
                # No previous message to repeat - ask user to clarify
                isRepeatAgain = False
                response = "দুঃখিত, আগে কোনো উত্তর দেওয়া হয়নি যা পুনরায় বলা যায়। অনুগ্রহ করে আপনার প্রশ্নটি আবার বলুন।"
                response_tag = "request_for_clear_pronunciation"

            messages.append({"role": "assistant", "content": response, "tag": response_tag})
        else:
            isRepeatAgain = False


        if response_tag == "request_for_feedback_or_suggestions":
            # After feedback request, conversation should end
            response_tag = "closing_statement"

        # Only process goodbye/closing_statement if NOT already handled by repeat_again block
        if not isRepeatAgain and response_tag == "goodbye":

            messages.pop()
            isConversationFinished=True
            response = "বিদায়! আপনার দিনটা সুন্দর কাটুক। আপনি কি সিস্টেমটি পছন্দ করেছেন?"
            messages.append({"role": "assistant", "content": response, "tag": response_tag})

        elif not isRepeatAgain and response_tag == "closing_statement":
            messages.pop()
            isConversationFinished=True
            response = "বিদায়! আপনার দিনটা সুন্দর কাটুক। আপনি কি সিস্টেমটি পছন্দ করেছেন?"
            messages.append({"role": "assistant", "content": response, "tag": response_tag})
        else:
            isConversationFinished=False

        # Only process agent_calling if NOT already handled by repeat_again block
        if not isRepeatAgain and response_tag == "agent_calling":

            messages.pop()
            isAgentCalling=True

            response = "আপনার কলটি একজন লাইভ এজেন্ট এর কাছে ট্রান্সফার করা হচ্ছে।"
            response_tag = "agent_calling"

            messages.append({"role": "assistant", "content": response, "tag": response_tag})
        else:
            isAgentCalling=False
        


        logger.info(f"Len of Messages: {len(messages)}")

        # Intelligent message truncation: preserve form state
        if len(messages) >= 8:
            # Check if we have an active or interrupted form
            state, form_group, form_tag, original_question = get_form_state(messages)

            if state in ("form_just_got_active", "form_in_progress"):
                # Find the MOST RECENT message that started the form and keep from there
                # Search BACKWARDS to match get_form_state logic
                logger.warning(f"[TRUNCATE] Form active, preserving form messages (state={state})")
                form_start_idx = None
                for i in range(len(messages) - 1, -1, -1):
                    msg = messages[i]
                    if msg.get("role") == "assistant" and msg.get("tag") == form_tag:
                        # Skip completed forms (to match get_form_state logic)
                        if not msg.get("form_completed"):
                            form_start_idx = max(0, i - 1)  # Include user question before form
                            break

                if form_start_idx is not None:
                    messages = messages[form_start_idx:]
                    logger.info(f"[TRUNCATE] Kept {len(messages)} messages from form start")
                else:
                    # Fallback: keep last 6 messages
                    messages = messages[-6:]
                    logger.info(f"[TRUNCATE] Form state unclear, kept last 6 messages")
            else:
                # No active form, safe to truncate normally
                messages = messages[-6:]
                logger.info(f"[TRUNCATE] No active form, kept last 6 messages")

        # convert messages to string
        messages = json.dumps(messages, ensure_ascii=False)
    
        # logger.info(
        #     f"""
        #     ID: {0},
        #     Response: {response},
        #     Response Tag: {response_tag},
        #     Time Taken: {end_time - start_time:.2f}s,
        #     Messages: {messages},
        #     isRepeatAgain: {isRepeatAgain},
        #     isConversationFinished: {isConversationFinished},
        #     isAgentCalling: {isAgentCalling},
        #     Probability: {final_output['score']:.2f},
        #     User Input: {user_input+'|'+final_output['question']},
        #     Is Relevant: {is_relevant},
        #     Is Relevant Score: {score}"""
        # )

        log_string = f"""
        ID: {0},
        Response: {response},
        Response Tag: {response_tag},
        Time Taken: {end_time - start_time:.2f}s,
        Messages: {messages},
        isRepeatAgain: {isRepeatAgain},
        isConversationFinished: {isConversationFinished},
        isAgentCalling: {isAgentCalling},
        Probability: {raw_sts:.4f},
        User Input: {user_input+'|'+final_output['question']},
        Is Relevant: {is_relevant},
        Is Relevant Score: {score}"""
        # )

        logger.info(log_string)

        # Optional debug logging to file (set DEBUG_FILE_LOGGING=1 to enable)
        # WARNING: This impacts performance under load
        if os.getenv("DEBUG_FILE_LOGGING") == "1":
            with open("model_limitations.txt", "a", encoding="utf-8") as log_file:
                log_file.write(log_string + "\n" + "-"*80 + "\n")

        

        return {
            "id": 0,
            "response": response,
            "response_tag": response_tag,
            "time_taken": end_time - start_time,
            "messages": messages,
            "is_repeat_again": isRepeatAgain,
            "is_conversation_finished": isConversationFinished,
            "is_agent_calling": isAgentCalling,
            "probability": raw_sts,
            "prediction_source": final_output.get('prediction_source', 'unknown'),
            "user_input": 'User Input: '+user_input+'\nSimilar Question: '+final_output['question'],
            "is_relevant": is_relevant,
            "score_breakdown": final_output.get('score_breakdown'),
        }
    except Exception as e:
        import traceback
        logger.error(f"Exception in get_response endpoint: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        end_time = time.time()
        return {
            "error": str(e),
            "response": f"দুঃখিত, একটি ত্রুটি ঘটেছে",
            "response_tag": "error",
            "time_taken": end_time - start_time,
            "messages": body.messages,
            "is_repeat_again": False,
            "probability": 0.0,
            "prediction_source": "error",
            "user_input": body.question,
            "is_relevant": False,
        }
