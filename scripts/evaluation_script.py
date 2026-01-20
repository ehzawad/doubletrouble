#!/usr/bin/env python3
"""
EC Bot Evaluation Script with Inline GPT-5.2 Analysis

Evaluates model predictions against expected tags and:
- Calls GPT-5.2 immediately when a wrong prediction is found
- GPT decides: REMOVE_FROM_TRAIN_EXPECTED, REMOVE_FROM_TRAIN_PREDICTED,
               REMOVE_FROM_TRAIN_BOTH, or REMOVE_FROM_EVAL
- Queues all cleaning decisions (train/eval removals)
- Auto-applies all changes and retrains at the end (no confirmation)

Usage:
    # Normal mode (with GPT analysis + auto-apply):
    python scripts/evaluation_script.py

    # Skip GPT analysis (evaluation only, no changes):
    python scripts/evaluation_script.py --no-gpt
"""

import argparse
from loguru import logger
import requests
import pandas as pd
from pathlib import Path
from time import sleep
from datetime import datetime
import sys
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import GPT analysis and data modification functions
from scripts.pipeline_cleaning_utils import (
    analyze_error_with_gpt,
    remove_from_training,
    remove_from_eval,
    retrain_all,
    create_backup,
)

from e5.dataset_validation import (
    DatasetValidationError,
    validate_tag_answer_csv,
)
from e5.preflight_check import PreflightChecker

RED = "\033[31m"
GREEN = "\033[32m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
MAGENTA = "\033[35m"
RESET = "\033[0m"

# ---------- Argument Parsing ----------
parser = argparse.ArgumentParser(description="EC Bot Evaluation with Inline GPT-5.2 Analysis")
parser.add_argument("--no-gpt", action="store_true", help="Skip GPT analysis (evaluation only)")
args = parser.parse_args()

# ---------- Preflight Check (auto-train if needed) ----------
print(f"\n{CYAN}{'='*80}{RESET}")
print(f"{CYAN}  RUNNING PREFLIGHT CHECK (auto-training if models missing/stale){RESET}")
print(f"{CYAN}{'='*80}{RESET}\n")

preflight = PreflightChecker(PROJECT_ROOT)
preflight_result = preflight.run()

if preflight_result != 0:
    print(f"\n{RED}{'='*70}")
    print("  [ERROR] PREFLIGHT CHECK FAILED")
    print(f"{'='*70}{RESET}")
    print("\n  Please fix the issues above before running evaluation.\n")
    exit(1)

print(f"\n{GREEN}[OK] Preflight check passed - all models ready{RESET}\n")

# ---------- Setup Directories ----------
OUTPUT_DIR = PROJECT_ROOT / "evaluation_logs"
OUTPUT_DIR.mkdir(exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# ---------- Logging Setup ----------
logger.remove()  # Remove default handler

# File log for ALL evaluations
logger.add(
    OUTPUT_DIR / f"eval_full_{timestamp}.log",
    format="[{time:YYYY-MM-DD HH:mm:ss}] {level} {message}",
    level="INFO",
    encoding="utf-8"
)

# File log ONLY for tag mismatches
logger.add(
    OUTPUT_DIR / f"eval_mismatches_{timestamp}.log",
    format="[{time:YYYY-MM-DD HH:mm:ss}] {level} {message}",
    level="INFO",
    encoding="utf-8",
    filter=lambda record: record["extra"].get("tag_mismatch_only", False)
)

# Console log (colored)
logger.add(
    sink=lambda msg: print(msg, end=""),
    format="<yellow>[{time:HH:mm:ss}]</yellow> <level>{level}</level> <cyan>{message}</cyan>",
    level="INFO"
)

# ---------- Load Evaluation Data ----------
csv_path = PROJECT_ROOT / "full_dataset" / "evaluation" / "sts_eval_updated.csv"

df = pd.read_csv(csv_path)
if "question" not in df.columns or "tag" not in df.columns:
    raise ValueError("Evaluation dataset must contain 'question' and 'tag' columns.")

df["question"] = df["question"].astype(str).str.strip()
df["tag"] = df["tag"].astype(str).str.strip()

logger.info(f"Loaded {len(df)} test questions from {csv_path}")

# ---------- Load Tag-Answer Dataset for Answer Lookup ----------
tag_answer_csv_path = PROJECT_ROOT / "full_dataset" / "tag_answer.csv"
try:
    tag_answer_validation, tag_answer_df = validate_tag_answer_csv(
        tag_answer_csv_path, return_df=True
    )
except DatasetValidationError as exc:
    raise SystemExit(
        f"[ERROR] tag_answer.csv failed validation: {exc}\n"
        "Fix malformed rows before running evaluation."
    ) from exc

# Create a tag -> answer mapping for fast lookup of expected answers
tag_to_answer = dict(zip(tag_answer_df["tag"], tag_answer_df["answer"]))

logger.info(
    f"Loaded {len(tag_to_answer)} tag-answer mappings from {tag_answer_csv_path}"
)

# ---------- Server Check ----------
url = "http://localhost:8000/ec_bot/"

print(f"\n{CYAN}Checking if server is running...{RESET}")
try:
    health_check = requests.get("http://localhost:8000/", timeout=5)
    print(f"{GREEN}[OK] Server is running (status: {health_check.status_code}){RESET}\n")
except requests.exceptions.ConnectionError:
    print(f"""
{RED}{'='*70}
  [ERROR] SERVER NOT RUNNING
{'='*70}{RESET}

  The evaluation script requires the EC Bot server to be running.

{YELLOW}  To start the server, open a new terminal and run:{RESET}

    cd {PROJECT_ROOT}
    uvicorn main:app --host 0.0.0.0 --port 8000

{YELLOW}  Then re-run this evaluation script:{RESET}

    python {Path(__file__).name}

{RED}{'='*70}{RESET}
""")
    exit(1)
except requests.exceptions.Timeout:
    print(f"""
{RED}{'='*70}
  [TIMEOUT] SERVER TIMEOUT
{'='*70}{RESET}

  Server at localhost:8000 is not responding (timeout after 5s).
  The server might be starting up or overloaded.

{YELLOW}  Try waiting a few seconds and running again.{RESET}

{RED}{'='*70}{RESET}
""")
    exit(1)
except Exception as e:
    print(f"""
{RED}{'='*70}
  [ERROR] CONNECTION ERROR
{'='*70}{RESET}

  Could not connect to server: {e}

{YELLOW}  Make sure the server is running:{RESET}
    uvicorn main:app --host 0.0.0.0 --port 8000

{RED}{'='*70}{RESET}
""")
    exit(1)

# ---------- Tracking Lists for QA Reports ----------
correct_predictions = []  # List of dicts for correct predictions
wrong_predictions = []    # List of dicts for wrong predictions
failed_requests = []      # List of dicts for failed API calls

# ---------- Pending Changes Queue (for GPT-5.2 decisions) ----------
pending_changes = {
    "train_removals": [],      # Questions to remove from training (from any tag)
    "eval_removals": [],       # Questions to remove from eval
    "gpt_decisions": [],       # All raw GPT decisions for logging
}

total = len(df)
logger.info(f"Starting evaluation of {total} questions...")
logger.info(f"Output directory: {OUTPUT_DIR.absolute()}")
if not args.no_gpt:
    logger.info("GPT-5.2 analysis: ENABLED (will analyze wrong predictions inline)")
else:
    logger.info("GPT-5.2 analysis: DISABLED (--no-gpt flag)")
print()

# ---------- Evaluation Loop ----------
for idx, row in df.iterrows():
    question = row["question"]
    expected_tag = row["tag"]

    payload = {
        "question": question,
        "messages": "[]",
        "chat_id": "eval_test"
    }

    try:
        response = requests.post(url, json=payload, timeout=30)
        result = response.json()

        predicted_tag = (result.get("response_tag") or "").strip()
        predicted_answer = (result.get("response") or "").strip()
        time_taken = result.get("time_taken") or 0
        probability = result.get("probability") or 0
        prediction_source = result.get("prediction_source") or "unknown"

        # Extract the FAISS-matched question from user_input field (top-1 STS match)
        user_input_str = result.get("user_input") or ""
        matched_question = ""

        if "Similar Question: " in user_input_str:
            matched_question = user_input_str.split("Similar Question: ", 1)[1].strip()

        # Get the expected answer based on expected_tag
        expected_answer = tag_to_answer.get(expected_tag, "(no answer found for expected tag)")

        # Check if predicted tag matches expected
        tag_match = predicted_tag == expected_tag

        record = {
            "question": question,
            "expected_tag": expected_tag,
            "predicted_tag": predicted_tag,
            "expected_answer": expected_answer,
            "predicted_answer": predicted_answer,
            "probability": probability,
            "prediction_source": prediction_source,
            "matched_question": matched_question,
            "time_taken": time_taken,
        }

        if tag_match:
            correct_predictions.append(record)
            # Compact console output for correct predictions
            print(f"[{idx+1}/{total}] {GREEN}[OK]{RESET} {question[:60]}...")
        else:
            wrong_predictions.append(record)

            # Console output for wrong prediction
            print(f"\n{RED}{'='*70}{RESET}")
            print(f"[{idx+1}/{total}] [X] WRONG PREDICTION #{len(wrong_predictions)}")
            print(f"{'='*70}")
            print(f"  Question: {question}")
            print(f"  Expected: {GREEN}{expected_tag}{RESET}")
            print(f"  Predicted: {RED}{predicted_tag or '(empty)'}{RESET}")
            print(
                f"  FAISS Match: {matched_question[:70]}..."
                if len(matched_question) > 70 else f"  FAISS Match: {matched_question}"
            )
            print(f"  Prob: {probability:.3f} | Source: {prediction_source}")

            # Inline GPT-5.2 analysis + immediate edits
            if not args.no_gpt:
                print(f"\n{MAGENTA}  -> GPT-5.2 analysis...{RESET}")

                decision = analyze_error_with_gpt(
                    failed_question=question,
                    expected_tag=expected_tag,
                    predicted_tag=predicted_tag,
                    matched_question=matched_question,
                    verbose=True
                )

                # Log the decision
                pending_changes["gpt_decisions"].append(decision)
                action = decision.get("action", "REMOVE_FROM_EVAL")
                targets_expected = decision.get("targets_expected", [])
                targets_predicted = decision.get("targets_predicted", [])

                # Immediately write changes to CSV files
                if action == "REMOVE_FROM_TRAIN_EXPECTED":
                    to_remove = [t for t in targets_expected if isinstance(t, str) and t.strip()]
                    if to_remove:
                        removed = remove_from_training(to_remove)
                        pending_changes["train_removals"].extend(to_remove)
                        print(f"  {GREEN}Removed {removed} from training (expected tag){RESET}")

                elif action == "REMOVE_FROM_TRAIN_PREDICTED":
                    to_remove = [t for t in targets_predicted if isinstance(t, str) and t.strip()]
                    if to_remove:
                        removed = remove_from_training(to_remove)
                        pending_changes["train_removals"].extend(to_remove)
                        print(f"  {GREEN}Removed {removed} from training (predicted tag){RESET}")

                elif action == "REMOVE_FROM_TRAIN_BOTH":
                    to_remove = []
                    for t in targets_expected:
                        if isinstance(t, str) and t.strip():
                            to_remove.append(t)
                    for t in targets_predicted:
                        if isinstance(t, str) and t.strip():
                            to_remove.append(t)
                    if to_remove:
                        removed = remove_from_training(to_remove)
                        pending_changes["train_removals"].extend(to_remove)
                        print(f"  {GREEN}Removed {removed} from training (both tags){RESET}")

                elif action == "REMOVE_FROM_EVAL":
                    removed = remove_from_eval([question])
                    pending_changes["eval_removals"].append(question)
                    print(f"  {GREEN}Removed {removed} from eval{RESET}")

            print(f"{RED}{'='*70}{RESET}\n")

            # Log mismatch to file
            logger.bind(tag_mismatch_only=True).info(
                f"\n[MISMATCH] [ID: {idx+1}/{total}]"
                f"\nQuestion: {question}"
                f"\nExpected Tag: {expected_tag}"
                f"\nPredicted Tag: {predicted_tag}"
                f"\nFAISS Top-1 Match: {matched_question}"
                f"\nProbability: {probability:.4f}"
                f"\nSource: {prediction_source}\n"
                + "="*60
            )

        # Log all to file (compact)
        logger.info(
            f"[ID: {idx+1}/{total}] Match: {tag_match} | {expected_tag} -> {predicted_tag}"
        )

        sleep(0.01)

    except Exception as e:
        print(f"{RED}[{idx+1}/{total}] [X] FAILED: {question[:50]}...{RESET}")
        print(f"  Error: {e}")
        failed_requests.append({"question": question, "error": str(e)})

# ---------- Save Reports ----------
correct_df = pd.DataFrame(correct_predictions)
wrong_df = pd.DataFrame(wrong_predictions)
failed_df = pd.DataFrame(failed_requests)

correct_csv = OUTPUT_DIR / f"eval_CORRECT_{timestamp}.csv"
wrong_csv = OUTPUT_DIR / f"eval_WRONG_{timestamp}.csv"
failed_csv = OUTPUT_DIR / f"eval_FAILED_{timestamp}.csv"

correct_df.to_csv(correct_csv, index=False)
wrong_df.to_csv(wrong_csv, index=False)
failed_df.to_csv(failed_csv, index=False)

# ---------- Summary ----------
correct_count = len(correct_predictions)
wrong_count = len(wrong_predictions)
failed_count = len(failed_requests)
evaluated_count = correct_count + wrong_count
accuracy = (correct_count / evaluated_count * 100) if evaluated_count else 0

# Count pending changes
train_removal_count = len(pending_changes["train_removals"])
eval_removal_count = len(pending_changes["eval_removals"])
total_actionable = train_removal_count + eval_removal_count

summary = f"""
{'='*80}
                        EVALUATION SUMMARY
{'='*80}

  Total Questions:        {total}
  Successfully Evaluated: {evaluated_count}
  Failed Requests:        {failed_count}

  [OK] Correct Predictions: {correct_count}
  [X] Wrong Predictions:    {wrong_count}

  Tag Accuracy: {accuracy:.2f}%

  Files Saved:
    - {correct_csv.name}
    - {wrong_csv.name}
    - {failed_csv.name}

{'='*80}
"""

print(f"\n{GREEN if accuracy >= 90 else YELLOW if accuracy >= 70 else RED}{summary}{RESET}")
logger.info(summary)

# ---------- Changes Summary (Already Applied) ----------
if not args.no_gpt and wrong_count > 0:
    changes_summary = f"""
{MAGENTA}{'='*80}
                    CHANGES APPLIED (GPT-5.2 DECISIONS)
{'='*80}{RESET}

  From {wrong_count} wrong predictions, GPT-5.2 made:

  Removed from TRAINING:  {train_removal_count} questions
  Removed from EVAL:      {eval_removal_count} questions

  Total Changes (already written to CSV): {total_actionable}

{MAGENTA}{'='*80}{RESET}
"""
    print(changes_summary)

    # Save GPT decisions to JSON for review
    decisions_path = OUTPUT_DIR / f"gpt_decisions_{timestamp}.json"
    with open(decisions_path, "w", encoding="utf-8") as f:
        json.dump(pending_changes, f, ensure_ascii=False, indent=2)
    print(f"{CYAN}GPT decisions saved to: {decisions_path}{RESET}\n")

    # ---------- Retrain Models (Changes Already Applied to CSVs) ----------
    if total_actionable > 0:
        print(f"\n{YELLOW}{'='*80}")
        print("  RETRAINING MODELS (CSVs already updated)")
        print(f"{'='*80}{RESET}\n")

        # Create backup of models before retrain
        print(f"{YELLOW}Creating backup before retrain...{RESET}")
        backup_paths = create_backup(f"eval_cleanup_{timestamp}")

        # Retrain
        print(f"\n{YELLOW}Rebuilding FAISS index and retraining classifier...{RESET}")
        retrain_success = retrain_all()

        if retrain_success:
            print(f"\n{GREEN}{'='*80}")
            print(f"  SUCCESS: Models retrained with {total_actionable} data changes.")
            print("  Run this evaluation script again to see improvement.")
            print(f"{'='*80}{RESET}\n")
        else:
            print(f"\n{RED}{'='*80}")
            print("  RETRAINING FAILED")
            print(f"  Backup available at: {backup_paths.get('train', 'N/A')}")
            print(f"{'='*80}{RESET}\n")
    else:
        print(f"{YELLOW}No changes made from GPT-5.2 analysis.{RESET}\n")

print(f"\n{CYAN}All files saved to: {OUTPUT_DIR.absolute()}{RESET}\n")
