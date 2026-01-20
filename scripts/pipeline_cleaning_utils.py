# -*- coding: utf-8 -*-
"""
Pipeline Cleaning Utilities

Helper functions for the data cleaning agent:
- Backup/restore data and models
- Load training and eval data with context
- GPT-5.2 prompt generation
- Ripple effect detection
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from langsmith import traceable
from langsmith.wrappers import wrap_openai

# Load .env file
load_dotenv(Path(__file__).parent.parent / ".env")

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "full_dataset"
MODELS_DIR = DATASETS_DIR / "models"
EVAL_DIR = DATASETS_DIR / "evaluation"
EVAL_LOGS_DIR = PROJECT_ROOT / "evaluation_logs"

# Data files
TRAIN_CSV = DATASETS_DIR / "question_tag.csv"
EVAL_CSV = EVAL_DIR / "sts_eval_updated.csv"
TAG_ANSWER_CSV = DATASETS_DIR / "tag_answer.csv"

# Model directories
FAISS_DIR = MODELS_DIR / "semantic"
TAG_CLASSIFIER_DIR = MODELS_DIR / "tag_classifier"

# OpenAI client - lazy initialization
_client = None

def get_openai_client():
    """Get or create the OpenAI client (lazy initialization)."""
    global _client
    if _client is None:
        _client = wrap_openai(OpenAI())
    return _client


# ═══════════════════════════════════════════════════════════════════════════════
# BACKUP & RESTORE
# ═══════════════════════════════════════════════════════════════════════════════

def create_backup(backup_name: str = None) -> Dict[str, Path]:
    """
    Create full backup of training data, eval data, and models.
    Returns dict of backup paths.
    """
    if backup_name is None:
        backup_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    backup_dir = PROJECT_ROOT / "backups" / backup_name
    backup_dir.mkdir(parents=True, exist_ok=True)
    
    backup_paths = {}
    
    # Backup training data
    if TRAIN_CSV.exists():
        backup_paths["train"] = backup_dir / "question_tag.csv"
        shutil.copy2(TRAIN_CSV, backup_paths["train"])
    
    # Backup eval data
    if EVAL_CSV.exists():
        backup_paths["eval"] = backup_dir / "sts_eval_updated.csv"
        shutil.copy2(EVAL_CSV, backup_paths["eval"])
    
    # Backup FAISS index
    if FAISS_DIR.exists():
        backup_paths["faiss"] = backup_dir / "semantic"
        shutil.copytree(FAISS_DIR, backup_paths["faiss"], dirs_exist_ok=True)
    
    # Backup tag classifier
    if TAG_CLASSIFIER_DIR.exists():
        backup_paths["tag_classifier"] = backup_dir / "tag_classifier"
        shutil.copytree(TAG_CLASSIFIER_DIR, backup_paths["tag_classifier"], dirs_exist_ok=True)
    
    # Save backup manifest
    manifest = {
        "timestamp": backup_name,
        "paths": {k: str(v) for k, v in backup_paths.items()}
    }
    with open(backup_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    
    print(f"✅ Backup created: {backup_dir}")
    return backup_paths


def restore_backup(backup_paths: Dict[str, Path]) -> bool:
    """
    Restore all data and models from backup.
    """
    try:
        if "train" in backup_paths and Path(backup_paths["train"]).exists():
            shutil.copy2(backup_paths["train"], TRAIN_CSV)
            print(f"  Restored: {TRAIN_CSV}")
        
        if "eval" in backup_paths and Path(backup_paths["eval"]).exists():
            shutil.copy2(backup_paths["eval"], EVAL_CSV)
            print(f"  Restored: {EVAL_CSV}")
        
        if "faiss" in backup_paths and Path(backup_paths["faiss"]).exists():
            if FAISS_DIR.exists():
                shutil.rmtree(FAISS_DIR)
            shutil.copytree(backup_paths["faiss"], FAISS_DIR)
            print(f"  Restored: {FAISS_DIR}")
        
        if "tag_classifier" in backup_paths and Path(backup_paths["tag_classifier"]).exists():
            if TAG_CLASSIFIER_DIR.exists():
                shutil.rmtree(TAG_CLASSIFIER_DIR)
            shutil.copytree(backup_paths["tag_classifier"], TAG_CLASSIFIER_DIR)
            print(f"  Restored: {TAG_CLASSIFIER_DIR}")
        
        print("✅ Backup restored successfully")
        return True
    except Exception as e:
        print(f"❌ Restore failed: {e}")
        return False


# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

def load_training_data() -> pd.DataFrame:
    """Load question_tag.csv training data."""
    return pd.read_csv(TRAIN_CSV, encoding="utf-8")


def load_eval_data() -> pd.DataFrame:
    """Load sts_eval_updated.csv evaluation data."""
    return pd.read_csv(EVAL_CSV, encoding="utf-8")


def load_tag_answers() -> Dict[str, str]:
    """Load tag -> answer mapping."""
    df = pd.read_csv(TAG_ANSWER_CSV, encoding="utf-8")
    return dict(zip(df["tag"], df["answer"]))


def get_training_examples_for_tag(tag: str, limit: int = 150) -> List[str]:
    """Get training questions for a specific tag."""
    df = load_training_data()
    examples = df[df["tag"] == tag]["question"].tolist()
    return examples[:limit]


def get_eval_examples_for_tag(tag: str, limit: int = 50) -> List[str]:
    """Get eval questions for a specific tag."""
    df = load_eval_data()
    examples = df[df["tag"] == tag]["question"].tolist()
    return examples[:limit]


def get_tag_counts(dataset: str = "train") -> Dict[str, int]:
    """Get count of examples per tag."""
    if dataset == "train":
        df = load_training_data()
    else:
        df = load_eval_data()
    return df["tag"].value_counts().to_dict()


def question_hash(question: str) -> str:
    """Generate consistent hash for a question."""
    return hashlib.md5(question.strip().encode("utf-8")).hexdigest()[:12]


# ═══════════════════════════════════════════════════════════════════════════════
# ERROR LOADING & RIPPLE DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

def load_latest_wrong_csv() -> Tuple[pd.DataFrame, Path]:
    """
    Find and load the most recent eval_WRONG_*.csv file.
    Returns (dataframe, path).
    """
    wrong_files = sorted(EVAL_LOGS_DIR.glob("eval_WRONG_*.csv"), reverse=True)
    if not wrong_files:
        raise FileNotFoundError("No eval_WRONG_*.csv files found. Run evaluation first.")
    
    latest = wrong_files[0]
    df = pd.read_csv(latest, encoding="utf-8-sig")
    return df, latest


def get_error_set(wrong_df: pd.DataFrame) -> Set[str]:
    """
    Get set of question hashes from wrong predictions.
    Used for ripple effect detection across iterations.
    """
    return {question_hash(q) for q in wrong_df["question"].tolist()}


def check_ripple_effect(prev_errors: Set[str], curr_errors: Set[str]) -> Dict:
    """
    Compare error sets between iterations to detect ripple effects.
    
    Returns:
        - fixed: errors that disappeared (good)
        - new: errors that appeared (bad - ripple effect)
        - net_improvement: fixed - new (positive = good)
    """
    fixed = prev_errors - curr_errors
    new = curr_errors - prev_errors
    
    return {
        "fixed_count": len(fixed),
        "fixed_hashes": fixed,
        "new_errors_count": len(new),
        "new_hashes": new,
        "net_improvement": len(fixed) - len(new),
        "should_continue": len(fixed) > len(new)
    }


# ═══════════════════════════════════════════════════════════════════════════════
# GPT-5.2 ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

GPT_ANALYSIS_TEXT_FORMAT = {
    "format": {
        "type": "json_schema",
        "name": "error_analysis",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "REMOVE_FROM_TRAIN_EXPECTED",
                        "REMOVE_FROM_TRAIN_PREDICTED",
                        "REMOVE_FROM_TRAIN_BOTH",
                        "REMOVE_FROM_EVAL",
                    ],
                },
                "detailed_reasoning": {"type": "string"},
                "targets_expected": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "targets_predicted": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": [
                "action",
                "detailed_reasoning",
                "targets_expected",
                "targets_predicted",
            ],
            "additionalProperties": False,
        },
    }
}


def build_analysis_prompt(
    failed_question: str,
    expected_tag: str,
    predicted_tag: str,
    matched_question: str,
    train_examples_expected: List[str],
    train_examples_predicted: List[str],
    eval_examples: List[str]
) -> str:
    """Build the GPT-5.2 analysis prompt for a single error.
    
    Shows ALL examples (not truncated) for precise analysis of nuanced Bengali questions.
    """
    
    # Format ALL training examples - no truncation for better context
    train_expected_str = "\n".join(
        f"{i+1}. {q}" for i, q in enumerate(train_examples_expected)
    )
    if not train_expected_str:
        train_expected_str = "(No training examples found for this tag)"
    
    train_predicted_str = "\n".join(
        f"{i+1}. {q}" for i, q in enumerate(train_examples_predicted)
    )
    if not train_predicted_str:
        train_predicted_str = "(No training examples found for this tag)"
    
    # Format ALL eval examples
    eval_str = "\n".join(
        f"{i+1}. {q}" for i, q in enumerate(eval_examples)
    )
    if not eval_str:
        eval_str = "(No other eval examples found for this tag)"
    
    prompt = f"""You are a data quality expert for a Bengali NID (National ID) chatbot.

A question was INCORRECTLY predicted. You MUST fix this by REMOVING problematic data. 
DO NOT SKIP - every misprediction has a root cause that must be fixed by removal.

═══════════════════════════════════════════════════════════════════════════
FAILED QUESTION (from Eval set)
═══════════════════════════════════════════════════════════════════════════
Question: "{failed_question}"
Expected Tag: {expected_tag}
Predicted Tag: {predicted_tag}
FAISS Matched Question: "{matched_question}"

═══════════════════════════════════════════════════════════════════════════
TRAINING EXAMPLES FOR EXPECTED TAG ({expected_tag}) - {len(train_examples_expected)} examples
═══════════════════════════════════════════════════════════════════════════
{train_expected_str}

═══════════════════════════════════════════════════════════════════════════
TRAINING EXAMPLES FOR PREDICTED TAG ({predicted_tag}) - {len(train_examples_predicted)} examples
═══════════════════════════════════════════════════════════════════════════
{train_predicted_str}

═══════════════════════════════════════════════════════════════════════════
EVAL EXAMPLES WITH EXPECTED TAG ({expected_tag}) - {len(eval_examples)} examples
═══════════════════════════════════════════════════════════════════════════
{eval_str}

═══════════════════════════════════════════════════════════════════════════
ANALYSIS - Find the root cause and REMOVE it
═══════════════════════════════════════════════════════════════════════════

1. What is the failed question actually asking?
2. Which tag's training examples does it semantically match better?
3. Is there overlap/ambiguity between the two tags' training data?
4. Is the eval question itself mislabeled or ambiguous?

═══════════════════════════════════════════════════════════════════════════
ACTIONS - Pick ONE (NO SKIPPING ALLOWED)
═══════════════════════════════════════════════════════════════════════════

1. **REMOVE_FROM_TRAIN_EXPECTED** - Remove confusing examples from EXPECTED tag's training
   - Use when the expected tag has examples that don't fit or cause confusion
   - List EXACT question strings from the expected tag's training examples above

2. **REMOVE_FROM_TRAIN_PREDICTED** - Remove confusing examples from PREDICTED tag's training
   - Use when predicted tag has examples that are "stealing" questions from expected tag
   - List EXACT question strings from the predicted tag's training examples above

3. **REMOVE_FROM_TRAIN_BOTH** - Remove from BOTH tags' training (for ambiguous overlap)
   - Use when both tags have overlapping/confusing examples
   - This is the RIGHT choice for genuinely ambiguous cases
   - List questions from BOTH tags to remove

4. **REMOVE_FROM_EVAL** - Remove the eval question itself
   - Use when the eval question is mislabeled, ambiguous, or doesn't belong
   - The failed question will be removed from eval data

═══════════════════════════════════════════════════════════════════════════
RESPONSE FORMAT - Return ONLY valid JSON
═══════════════════════════════════════════════════════════════════════════

{{
    "action": "REMOVE_FROM_TRAIN_EXPECTED" | "REMOVE_FROM_TRAIN_PREDICTED" | "REMOVE_FROM_TRAIN_BOTH" | "REMOVE_FROM_EVAL",
    "detailed_reasoning": "Brief explanation of root cause and why removal fixes it",
    "targets_expected": ["exact question strings from expected tag to remove"],
    "targets_predicted": ["exact question strings from predicted tag to remove"]
}}

NOTES:
- For REMOVE_FROM_TRAIN_EXPECTED: fill targets_expected, leave targets_predicted empty []
- For REMOVE_FROM_TRAIN_PREDICTED: fill targets_predicted, leave targets_expected empty []
- For REMOVE_FROM_TRAIN_BOTH: fill BOTH targets_expected AND targets_predicted
- For REMOVE_FROM_EVAL: leave both empty [] (the failed question itself is removed)
- ALWAYS pick an action - NO SKIPPING
"""
    return prompt


@traceable(run_type="llm", name="GPT-5.2 Error Analysis")
def analyze_error_with_gpt(
    failed_question: str,
    expected_tag: str,
    predicted_tag: str,
    matched_question: str = "",
    verbose: bool = True
) -> Dict:
    """
    Use GPT-5.2 to analyze a prediction error and decide action.
    Wrapped with LangSmith tracing.
    
    Args:
        failed_question: The question that was incorrectly predicted
        expected_tag: The correct tag from eval data
        predicted_tag: What the model predicted
        matched_question: The question FAISS matched to
        verbose: If True, print detailed analysis output
    """
    # Get FULL context from training and eval data (no limit for thorough analysis)
    train_expected = get_training_examples_for_tag(expected_tag, limit=200)
    train_predicted = get_training_examples_for_tag(predicted_tag, limit=200)
    eval_examples = get_eval_examples_for_tag(expected_tag, limit=100)
    
    if verbose:
        print(f"\n  📋 Context loaded:")
        print(f"     Training examples (expected tag '{expected_tag}'): {len(train_expected)}")
        print(f"     Training examples (predicted tag '{predicted_tag}'): {len(train_predicted)}")
        print(f"     Eval examples (same tag): {len(eval_examples)}")
    
    prompt = build_analysis_prompt(
        failed_question=failed_question,
        expected_tag=expected_tag,
        predicted_tag=predicted_tag,
        matched_question=matched_question,
        train_examples_expected=train_expected,
        train_examples_predicted=train_predicted,
        eval_examples=eval_examples
    )
    
    try:
        if verbose:
            print(f"  🤖 Calling GPT-5.2 (Responses API)...")
        
        client = get_openai_client()
        response = client.responses.create(
            model="gpt-5.2",
            input=[
                {
                    "role": "system",
                    "content": (
                        "You are a data quality expert for Bengali NID questions. "
                        "Analyze carefully and respond with valid JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            text=GPT_ANALYSIS_TEXT_FORMAT,
        )
        
        result_text = response.output_text.strip()
        
        # Parse JSON response (handle markdown code blocks)
        if result_text.startswith("```"):
            # Extract content between ``` markers
            parts = result_text.split("```")
            if len(parts) >= 2:
                result_text = parts[1]
                if result_text.startswith("json"):
                    result_text = result_text[4:]
        
        result = json.loads(result_text.strip())
        result["question"] = failed_question
        result["expected_tag"] = expected_tag
        result["predicted_tag"] = predicted_tag
        
        # Print verbose analysis
        if verbose:
            action = result.get("action", "REMOVE_FROM_EVAL")
            reasoning = result.get("detailed_reasoning", result.get("reason", "No reasoning provided"))
            targets_expected = result.get("targets_expected", [])
            targets_predicted = result.get("targets_predicted", [])
            
            # Action emoji
            action_emoji = {
                "REMOVE_FROM_TRAIN_EXPECTED": "🗑️ TRAIN(expected)",
                "REMOVE_FROM_TRAIN_PREDICTED": "🗑️ TRAIN(predicted)",
                "REMOVE_FROM_TRAIN_BOTH": "🗑️ TRAIN(BOTH)",
                "REMOVE_FROM_EVAL": "🗑️ EVAL",
            }.get(action, f"❓ {action}")
            
            print(f"\n  ┌{'─'*68}")
            print(f"  │ DECISION: {action_emoji}")
            print(f"  ├{'─'*68}")
            print(f"  │ Question: {failed_question[:60]}...")
            print(f"  │ Expected: {expected_tag} → Predicted: {predicted_tag}")
            print(f"  ├{'─'*68}")
            # Print reasoning (wrapped)
            print(f"  │ Reasoning:")
            for line in reasoning.split('. '):
                if line.strip():
                    print(f"  │   {line.strip()[:65]}")
            
            # Show targets from expected tag
            if targets_expected:
                print(f"  ├{'─'*68}")
                print(f"  │ Remove from '{expected_tag}': {len(targets_expected)} item(s)")
                for t in targets_expected[:3]:
                    print(f"  │   - {str(t)[:55]}...")
            
            # Show targets from predicted tag
            if targets_predicted:
                print(f"  ├{'─'*68}")
                print(f"  │ Remove from '{predicted_tag}': {len(targets_predicted)} item(s)")
                for t in targets_predicted[:3]:
                    print(f"  │   - {str(t)[:55]}...")
            
            if action == "REMOVE_FROM_EVAL":
                print(f"  ├{'─'*68}")
                print(f"  │ Remove from EVAL: {failed_question[:55]}...")
            
            print(f"  └{'─'*68}")
        
        return result
        
    except json.JSONDecodeError as e:
        error_msg = f"Failed to parse GPT response: {e}"
        if verbose:
            print(f"  ❌ {error_msg}")
            print(f"     Raw response: {result_text[:200]}...")
        # On parse error, default to removing eval question
        return {
            "action": "REMOVE_FROM_EVAL",
            "reason": error_msg,
            "detailed_reasoning": error_msg,
            "targets_expected": [],
            "targets_predicted": [],
            "question": failed_question,
            "expected_tag": expected_tag,
            "predicted_tag": predicted_tag,
            "error": str(e)
        }
    except Exception as e:
        error_msg = f"GPT API error: {e}"
        if verbose:
            print(f"  ❌ {error_msg}")
        # On API error, default to removing eval question
        return {
            "action": "REMOVE_FROM_EVAL",
            "reason": error_msg,
            "detailed_reasoning": error_msg,
            "targets_expected": [],
            "targets_predicted": [],
            "question": failed_question,
            "expected_tag": expected_tag,
            "predicted_tag": predicted_tag,
            "error": str(e)
        }


# ═══════════════════════════════════════════════════════════════════════════════
# DATA MODIFICATION
# ═══════════════════════════════════════════════════════════════════════════════

def can_remove_from_train(tag: str, count_to_remove: int = 1, min_threshold: int = 30) -> bool:
    """Check if we can safely remove examples from training without going below threshold."""
    counts = get_tag_counts("train")
    current_count = counts.get(tag, 0)
    return (current_count - count_to_remove) >= min_threshold


def can_remove_from_eval(tag: str, count_to_remove: int = 1, min_threshold: int = 10) -> bool:
    """Check if we can safely remove examples from eval without going below threshold."""
    counts = get_tag_counts("eval")
    current_count = counts.get(tag, 0)
    return (current_count - count_to_remove) >= min_threshold


def remove_from_training(questions_to_remove: List[str]) -> int:
    """
    Remove specific questions from training data.
    Returns count of actually removed rows.
    """
    df = load_training_data()
    initial_count = len(df)
    
    # Check thresholds before removal
    for q in questions_to_remove:
        row = df[df["question"] == q]
        if not row.empty:
            tag = row.iloc[0]["tag"]
            if not can_remove_from_train(tag):
                print(f"  ⚠️ Skipping removal (would go below 30): {q[:50]}...")
                questions_to_remove.remove(q)
    
    df = df[~df["question"].isin(questions_to_remove)]
    df.to_csv(TRAIN_CSV, index=False, encoding="utf-8")
    
    removed = initial_count - len(df)
    print(f"  Removed {removed} questions from training data")
    return removed


def remove_from_eval(questions_to_remove: List[str]) -> int:
    """
    Remove specific questions from eval data.
    Returns count of actually removed rows.
    """
    df = load_eval_data()
    initial_count = len(df)
    
    # Check thresholds before removal
    for q in questions_to_remove:
        row = df[df["question"] == q]
        if not row.empty:
            tag = row.iloc[0]["tag"]
            if not can_remove_from_eval(tag):
                print(f"  ⚠️ Skipping removal (would go below 10): {q[:50]}...")
                questions_to_remove.remove(q)
    
    df = df[~df["question"].isin(questions_to_remove)]
    df.to_csv(EVAL_CSV, index=False, encoding="utf-8")
    
    removed = initial_count - len(df)
    print(f"  Removed {removed} questions from eval data")
    return removed


def relabel_in_training(relabels: List[Dict]) -> int:
    """
    Relabel questions in training data.
    Each item: {"question": "...", "new_tag": "..."}
    """
    df = load_training_data()
    count = 0
    
    for item in relabels:
        mask = df["question"] == item["question"]
        if mask.any():
            df.loc[mask, "tag"] = item["new_tag"]
            count += 1
    
    df.to_csv(TRAIN_CSV, index=False, encoding="utf-8")
    print(f"  Relabeled {count} questions in training data")
    return count


def relabel_in_eval(relabels: List[Dict]) -> int:
    """
    Relabel questions in eval data.
    Each item: {"question": "...", "new_tag": "..."}
    """
    df = load_eval_data()
    count = 0
    
    for item in relabels:
        mask = df["question"] == item["question"]
        if mask.any():
            df.loc[mask, "tag"] = item["new_tag"]
            count += 1
    
    df.to_csv(EVAL_CSV, index=False, encoding="utf-8")
    print(f"  Relabeled {count} questions in eval data")
    return count


# ═══════════════════════════════════════════════════════════════════════════════
# RETRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def retrain_faiss_index(verbose: bool = True) -> bool:
    """Rebuild FAISS index from updated training data."""
    print("🔄 Rebuilding FAISS index...")
    script_path = PROJECT_ROOT / "e5" / "training" / "build_faiss_indices.py"
    print(f"   Script: {script_path}")
    
    try:
        if verbose:
            process = subprocess.Popen(
                [sys.executable, str(script_path)],
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            for line in process.stdout:
                # Print key progress lines
                if any(kw in line.lower() for kw in ['loading', 'encoding', 'building', 'saving', 'done', 'error', '%']):
                    print(f"   {line.rstrip()[:100]}")
            
            process.wait()
            if process.returncode != 0:
                print(f"❌ FAISS rebuild failed (exit code: {process.returncode})")
                return False
        else:
            result = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                timeout=600
            )
            if result.returncode != 0:
                print(f"❌ FAISS rebuild failed: {result.stderr[:500]}")
                return False
        
        print("✅ FAISS index rebuilt")
        return True
    except subprocess.TimeoutExpired:
        print("❌ FAISS rebuild timed out (10 min limit)")
        return False
    except Exception as e:
        print(f"❌ FAISS rebuild error: {e}")
        return False


def retrain_tag_classifier(verbose: bool = True) -> bool:
    """Retrain the tag classifier from updated training data."""
    print("🔄 Retraining tag classifier...")
    script_path = PROJECT_ROOT / "e5" / "training" / "train_tag_classifier.py"
    print(f"   Script: {script_path}")
    
    try:
        if verbose:
            process = subprocess.Popen(
                [sys.executable, str(script_path)],
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            for line in process.stdout:
                # Print key progress lines
                if any(kw in line.lower() for kw in ['epoch', 'loss', 'accuracy', 'loading', 'training', 'saving', 'error', '%']):
                    print(f"   {line.rstrip()[:100]}")
            
            process.wait()
            if process.returncode != 0:
                print(f"❌ Tag classifier training failed (exit code: {process.returncode})")
                return False
        else:
            result = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                timeout=1800
            )
            if result.returncode != 0:
                print(f"❌ Tag classifier training failed: {result.stderr[:500]}")
                return False
        
        print("✅ Tag classifier retrained")
        return True
    except subprocess.TimeoutExpired:
        print("❌ Tag classifier training timed out (30 min limit)")
        return False
    except Exception as e:
        print(f"❌ Tag classifier training error: {e}")
        return False


def retrain_all() -> bool:
    """Retrain both FAISS and tag classifier."""
    faiss_ok = retrain_faiss_index()
    if not faiss_ok:
        return False
    
    classifier_ok = retrain_tag_classifier()
    return classifier_ok


# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

def run_evaluation(verbose: bool = True) -> Tuple[float, int, int]:
    """
    Run the full pipeline evaluation.
    Returns (accuracy, correct_count, wrong_count).
    
    Note: Requires server to be running on localhost:8000
    """
    print("🔄 Running full pipeline evaluation...")
    print(f"   Script: {PROJECT_ROOT / 'scripts' / 'evaluation_script.py'}")
    
    try:
        if verbose:
            # Stream output in real-time
            import re
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "evaluation_script.py")
                ],
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            output_lines = []
            accuracy = 0.0
            correct = 0
            wrong = 0
            
            # Stream output line by line
            for line in process.stdout:
                output_lines.append(line)
                # Print progress lines (compact)
                if "[OK]" in line or "[X]" in line:
                    print(f"   {line.rstrip()[:80]}")
                elif "Tag Accuracy" in line:
                    print(f"\n   {line.rstrip()}")
                elif "EVALUATION SUMMARY" in line or "=" * 20 in line:
                    print(f"   {line.rstrip()}")
                elif "Correct Predictions" in line or "Wrong Predictions" in line:
                    print(f"   {line.rstrip()}")
            
            process.wait()
            output = "".join(output_lines)
            
            # Parse results
            match = re.search(r"Tag Accuracy:\s*([\d.]+)%", output)
            if match:
                accuracy = float(match.group(1))
            
            correct_match = re.search(r"\[OK\] Correct Predictions:\s*(\d+)", output)
            wrong_match = re.search(r"\[X\] Wrong Predictions:\s*(\d+)", output)
            
            correct = int(correct_match.group(1)) if correct_match else 0
            wrong = int(wrong_match.group(1)) if wrong_match else 0
            
        else:
            # Silent mode - capture all output
            result = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "evaluation_script.py")
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                timeout=3600
            )
            
            output = result.stdout + result.stderr
            
            import re
            match = re.search(r"Tag Accuracy:\s*([\d.]+)%", output)
            accuracy = float(match.group(1)) if match else 0.0
            
            correct_match = re.search(r"\[OK\] Correct Predictions:\s*(\d+)", output)
            wrong_match = re.search(r"\[X\] Wrong Predictions:\s*(\d+)", output)
            
            correct = int(correct_match.group(1)) if correct_match else 0
            wrong = int(wrong_match.group(1)) if wrong_match else 0
        
        print(f"\n✅ Evaluation complete: {accuracy:.2f}% accuracy ({correct} correct, {wrong} wrong)")
        return accuracy, correct, wrong
        
    except subprocess.TimeoutExpired:
        print("❌ Evaluation timed out (1 hour limit)")
        return 0.0, 0, 0
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return 0.0, 0, 0


def get_latest_accuracy() -> float:
    """Get accuracy from most recent evaluation without re-running."""
    try:
        wrong_df, _ = load_latest_wrong_csv()
        
        # Find corresponding CORRECT file
        correct_files = sorted(EVAL_LOGS_DIR.glob("eval_CORRECT_*.csv"), reverse=True)
        if correct_files:
            correct_df = pd.read_csv(correct_files[0])
            correct = len(correct_df)
        else:
            correct = 0
        
        wrong = len(wrong_df)
        total = correct + wrong
        
        if total > 0:
            return (correct / total) * 100
        return 0.0
    except:
        return 0.0
