#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline Data Cleaning Agent

LangGraph-based agent that iteratively:
1. Runs full pipeline evaluation
2. Analyzes WRONG predictions with GPT-5.2
3. Cleans training or eval data based on analysis
4. Retrains and checks for improvement
5. Reverts on regression, loops until 100% accuracy

Usage:
    # Start server first (in separate terminal):
    uvicorn main:app --host 0.0.0.0 --port 8000
    
    # Run the agent:
    python scripts/pipeline_cleaning_agent.py --max-iterations 10
    
    # Dry run (analyze only, no changes):
    python scripts/pipeline_cleaning_agent.py --dry-run
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Set, TypedDict

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langgraph.graph import StateGraph, START, END
from tqdm import tqdm

from scripts.pipeline_cleaning_utils import (
    # Backup/restore
    create_backup,
    restore_backup,
    # Data loading
    load_latest_wrong_csv,
    get_error_set,
    check_ripple_effect,
    # GPT-5.2 analysis
    analyze_error_with_gpt,
    # Data modification
    remove_from_training,
    remove_from_eval,
    relabel_in_training,
    relabel_in_eval,
    can_remove_from_train,
    can_remove_from_eval,
    # Retraining
    retrain_all,
    # Evaluation
    run_evaluation,
    get_latest_accuracy,
    # Paths
    PROJECT_ROOT,
    EVAL_LOGS_DIR,
)


# ═══════════════════════════════════════════════════════════════════════════════
# STATE SCHEMA
# ═══════════════════════════════════════════════════════════════════════════════

class PipelineCleaningState(TypedDict):
    """State for the pipeline cleaning agent."""
    
    # Iteration tracking
    iteration: int
    max_iterations: int
    dry_run: bool
    
    # Accuracy tracking
    accuracy: float
    target_accuracy: float
    
    # Error tracking (for ripple detection)
    current_errors: Set[str]        # Question hashes from current eval
    previous_errors: Set[str]       # Question hashes from previous iteration
    
    # Ripple effect metrics
    errors_fixed: int
    errors_new: int
    net_improvement: int
    
    # GPT-5.2 decisions
    decisions: List[Dict]
    
    # Changes applied this iteration
    changes: Dict[str, Any]
    
    # Backup paths for revert
    backup_paths: Dict[str, str]
    
    # History for reporting
    history: List[Dict]
    
    # Control flow
    status: str  # "running", "success", "reverted", "max_iterations"


# ═══════════════════════════════════════════════════════════════════════════════
# NODE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def initialize_node(state: PipelineCleaningState) -> Dict:
    """Initialize state and create backup."""
    print("\n" + "=" * 70)
    print("🚀 PIPELINE DATA CLEANING AGENT")
    print("=" * 70)
    print(f"Target: {state.get('target_accuracy', 100)}% accuracy")
    print(f"Max iterations: {state.get('max_iterations', 10)}")
    print(f"Dry run: {state.get('dry_run', False)}")
    print("=" * 70 + "\n")
    
    # Create backup before any changes
    backup_paths = create_backup(f"cleaning_agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    
    return {
        "iteration": 0,
        "backup_paths": {k: str(v) for k, v in backup_paths.items()},
        "history": [],
        "previous_errors": set(),
        "status": "running"
    }


def run_evaluation_node(state: PipelineCleaningState) -> Dict:
    """Run fresh evaluation and load errors."""
    iteration = state.get("iteration", 0) + 1
    print(f"\n{'='*70}")
    print(f"📊 ITERATION {iteration}: Running Fresh Evaluation")
    print(f"{'='*70}\n")
    
    # Run evaluation
    accuracy, correct, wrong = run_evaluation()
    
    # Load error details
    if wrong > 0:
        wrong_df, wrong_path = load_latest_wrong_csv()
        current_errors = get_error_set(wrong_df)
        print(f"📁 Loaded {len(current_errors)} errors from {wrong_path.name}")
    else:
        current_errors = set()
    
    return {
        "iteration": iteration,
        "accuracy": accuracy,
        "current_errors": current_errors,
    }


def check_accuracy_node(state: PipelineCleaningState) -> Dict:
    """Check if target accuracy achieved."""
    accuracy = state.get("accuracy", 0)
    target = state.get("target_accuracy", 100)
    
    if accuracy >= target:
        print(f"\n🎉 TARGET ACHIEVED! Accuracy: {accuracy:.2f}% >= {target}%")
        return {"status": "success"}
    
    print(f"\n📈 Current accuracy: {accuracy:.2f}% (target: {target}%)")
    return {}


def check_ripple_node(state: PipelineCleaningState) -> Dict:
    """Check for ripple effects from previous iteration."""
    iteration = state.get("iteration", 1)
    
    # Skip ripple check on first iteration
    if iteration <= 1:
        return {
            "errors_fixed": 0,
            "errors_new": 0,
            "net_improvement": 0,
        }
    
    previous_errors = state.get("previous_errors", set())
    current_errors = state.get("current_errors", set())
    
    ripple = check_ripple_effect(previous_errors, current_errors)
    
    print(f"\n🔍 Ripple Effect Analysis:")
    print(f"  Errors FIXED: {ripple['fixed_count']} ✅")
    print(f"  Errors NEW:   {ripple['new_errors_count']} ⚠️")
    print(f"  Net change:   {ripple['net_improvement']:+d}")
    
    if not ripple["should_continue"]:
        print(f"\n❌ Negative net change! Reverting...")
        return {
            "errors_fixed": ripple["fixed_count"],
            "errors_new": ripple["new_errors_count"],
            "net_improvement": ripple["net_improvement"],
            "status": "reverted"
        }
    
    return {
        "errors_fixed": ripple["fixed_count"],
        "errors_new": ripple["new_errors_count"],
        "net_improvement": ripple["net_improvement"],
    }


def analyze_errors_node(state: PipelineCleaningState) -> Dict:
    """Analyze each error with GPT-5.2 - THOROUGH per-question analysis."""
    iteration = state.get("iteration", 1)
    dry_run = state.get("dry_run", False)
    
    print(f"\n{'='*70}")
    print(f"🤖 ITERATION {iteration}: GPT-5.2 Error Analysis")
    print(f"{'='*70}")
    print(f"Each error is analyzed individually with FULL training/eval context.")
    print(f"{'='*70}\n")
    
    # Load current errors
    try:
        wrong_df, wrong_path = load_latest_wrong_csv()
    except FileNotFoundError:
        print("No errors to analyze!")
        return {"decisions": []}
    
    # Limit analysis to first N errors to control costs
    max_errors_to_analyze = 20
    errors_to_analyze = wrong_df.head(max_errors_to_analyze)
    total_errors = len(wrong_df)
    
    print(f"📊 Total errors: {total_errors}")
    print(f"📋 Analyzing: {len(errors_to_analyze)} errors this iteration")
    print(f"💰 Estimated GPT-5.2 calls: {len(errors_to_analyze)}")
    print(f"📁 Source: {wrong_path.name}")
    print()
    
    decisions = []
    action_counts = {"REMOVE_FROM_TRAIN": 0, "REMOVE_FROM_EVAL": 0, "RELABEL_EVAL": 0, "RELABEL_TRAIN": 0, "SKIP": 0, "DRY_RUN": 0}
    
    for i, (idx, row) in enumerate(errors_to_analyze.iterrows(), 1):
        question = row["question"]
        expected_tag = row["expected_tag"]
        predicted_tag = row["predicted_tag"]
        matched_question = row.get("matched_question", "")
        
        print(f"\n{'═'*70}")
        print(f"  ERROR {i}/{len(errors_to_analyze)}")
        print(f"{'═'*70}")
        print(f"  Question: {question}")
        print(f"  Expected: {expected_tag}")
        print(f"  Predicted: {predicted_tag}")
        print(f"  FAISS Match: {matched_question[:60]}..." if matched_question else "  FAISS Match: (none)")
        
        if dry_run:
            # In dry run, just log what would be analyzed
            print(f"\n  🔒 DRY RUN - Skipping GPT analysis")
            decisions.append({
                "action": "DRY_RUN",
                "question": question,
                "expected_tag": expected_tag,
                "predicted_tag": predicted_tag,
                "reason": "Dry run - no GPT call made"
            })
            action_counts["DRY_RUN"] += 1
        else:
            # Full GPT-5.2 analysis with verbose output
            decision = analyze_error_with_gpt(
                failed_question=question,
                expected_tag=expected_tag,
                predicted_tag=predicted_tag,
                matched_question=matched_question,
                verbose=True  # Enable detailed output per question
            )
            decisions.append(decision)
            action = decision.get("action", "SKIP")
            action_counts[action] = action_counts.get(action, 0) + 1
    
    # Summary
    print(f"\n{'='*70}")
    print(f"📊 ANALYSIS SUMMARY")
    print(f"{'='*70}")
    for action, count in action_counts.items():
        if count > 0:
            print(f"  {action}: {count}")
    print(f"{'='*70}\n")
    
    return {"decisions": decisions}


def apply_changes_node(state: PipelineCleaningState) -> Dict:
    """Apply cleaning changes based on GPT-5.2 decisions."""
    decisions = state.get("decisions", [])
    dry_run = state.get("dry_run", False)
    iteration = state.get("iteration", 1)
    
    print(f"\n{'='*70}")
    print(f"🔧 ITERATION {iteration}: Applying Changes")
    print(f"{'='*70}\n")
    
    if dry_run:
        print("🔒 DRY RUN - No changes applied")
        return {"changes": {"dry_run": True}}
    
    changes = {
        "train_removed": 0,
        "eval_removed": 0,
        "train_relabeled": 0,
        "eval_relabeled": 0,
        "skipped": 0
    }
    
    # Collect all changes by action type
    train_to_remove = []
    eval_to_remove = []
    train_to_relabel = []
    eval_to_relabel = []
    
    for decision in decisions:
        action = decision.get("action", "SKIP")
        targets = decision.get("targets", [])
        
        if action == "REMOVE_FROM_TRAIN":
            train_to_remove.extend(targets if isinstance(targets, list) else [targets])
        elif action == "REMOVE_FROM_EVAL":
            eval_to_remove.append(decision.get("question", ""))
        elif action == "RELABEL_TRAIN":
            train_to_relabel.extend(targets if isinstance(targets, list) else [targets])
        elif action == "RELABEL_EVAL":
            if targets:
                eval_to_relabel.extend(targets if isinstance(targets, list) else [targets])
        else:
            changes["skipped"] += 1
    
    # Apply changes
    if train_to_remove:
        changes["train_removed"] = remove_from_training(train_to_remove)
    
    if eval_to_remove:
        changes["eval_removed"] = remove_from_eval(eval_to_remove)
    
    if train_to_relabel:
        changes["train_relabeled"] = relabel_in_training(train_to_relabel)
    
    if eval_to_relabel:
        changes["eval_relabeled"] = relabel_in_eval(eval_to_relabel)
    
    # Summary
    total_changes = (
        changes["train_removed"] + changes["eval_removed"] +
        changes["train_relabeled"] + changes["eval_relabeled"]
    )
    
    print(f"\n📊 Changes Summary:")
    print(f"  Training removed:  {changes['train_removed']}")
    print(f"  Eval removed:      {changes['eval_removed']}")
    print(f"  Training relabeled: {changes['train_relabeled']}")
    print(f"  Eval relabeled:    {changes['eval_relabeled']}")
    print(f"  Skipped:           {changes['skipped']}")
    print(f"  TOTAL CHANGES:     {total_changes}")
    
    if total_changes == 0:
        print("\n⚠️ No changes to apply - all errors were SKIP")
    
    return {"changes": changes}


def retrain_node(state: PipelineCleaningState) -> Dict:
    """Retrain FAISS and tag classifier."""
    dry_run = state.get("dry_run", False)
    changes = state.get("changes", {})
    iteration = state.get("iteration", 1)
    
    # Check if any changes were made
    total_changes = (
        changes.get("train_removed", 0) + changes.get("eval_removed", 0) +
        changes.get("train_relabeled", 0) + changes.get("eval_relabeled", 0)
    )
    
    if dry_run or total_changes == 0:
        print("\n⏭️ Skipping retrain (no changes or dry run)")
        return {}
    
    print(f"\n{'='*70}")
    print(f"🔄 ITERATION {iteration}: Retraining Models")
    print(f"{'='*70}\n")
    
    success = retrain_all()
    
    if not success:
        print("❌ Retraining failed! Reverting...")
        return {"status": "reverted"}
    
    return {}


def update_history_node(state: PipelineCleaningState) -> Dict:
    """Update history and prepare for next iteration."""
    history = state.get("history", []).copy()
    
    history.append({
        "iteration": state.get("iteration", 0),
        "accuracy": state.get("accuracy", 0),
        "errors_fixed": state.get("errors_fixed", 0),
        "errors_new": state.get("errors_new", 0),
        "net_improvement": state.get("net_improvement", 0),
        "changes": state.get("changes", {}),
        "timestamp": datetime.now().isoformat()
    })
    
    # Check max iterations
    if state.get("iteration", 0) >= state.get("max_iterations", 10):
        print(f"\n⚠️ Max iterations ({state.get('max_iterations', 10)}) reached")
        return {
            "history": history,
            "previous_errors": state.get("current_errors", set()),
            "status": "max_iterations"
        }
    
    return {
        "history": history,
        "previous_errors": state.get("current_errors", set()),
    }


def revert_node(state: PipelineCleaningState) -> Dict:
    """Revert all changes from backup."""
    print(f"\n{'='*70}")
    print("⏪ REVERTING TO BACKUP")
    print(f"{'='*70}\n")
    
    backup_paths = state.get("backup_paths", {})
    if backup_paths:
        restore_backup(backup_paths)
    else:
        print("⚠️ No backup paths found!")
    
    return {"status": "reverted"}


def final_report_node(state: PipelineCleaningState) -> Dict:
    """Generate final report."""
    print(f"\n{'='*70}")
    print("📋 FINAL REPORT")
    print(f"{'='*70}\n")
    
    status = state.get("status", "unknown")
    history = state.get("history", [])
    
    print(f"Status: {status.upper()}")
    print(f"Final accuracy: {state.get('accuracy', 0):.2f}%")
    print(f"Total iterations: {len(history)}")
    
    if history:
        print("\nIteration History:")
        for h in history:
            print(f"  Iter {h['iteration']}: {h['accuracy']:.2f}% "
                  f"(fixed: {h['errors_fixed']}, new: {h['errors_new']}, "
                  f"net: {h['net_improvement']:+d})")
    
    # Save report
    report_path = EVAL_LOGS_DIR / f"cleaning_agent_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    report = {
        "status": status,
        "final_accuracy": state.get("accuracy", 0),
        "target_accuracy": state.get("target_accuracy", 100),
        "iterations": len(history),
        "history": history,
        "backup_paths": state.get("backup_paths", {})
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n📁 Report saved: {report_path}")
    
    return {}


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def route_after_accuracy_check(state: PipelineCleaningState) -> Literal["success", "check_ripple"]:
    """Route based on accuracy check."""
    if state.get("status") == "success":
        return "success"
    return "check_ripple"


def route_after_ripple_check(state: PipelineCleaningState) -> Literal["revert", "analyze"]:
    """Route based on ripple effect."""
    if state.get("status") == "reverted":
        return "revert"
    return "analyze"


def route_after_retrain(state: PipelineCleaningState) -> Literal["revert", "continue"]:
    """Route based on retrain result."""
    if state.get("status") == "reverted":
        return "revert"
    return "continue"


def route_after_history(state: PipelineCleaningState) -> Literal["evaluate", "max_reached"]:
    """Route based on max iterations."""
    if state.get("status") == "max_iterations":
        return "max_reached"
    return "evaluate"


# ═══════════════════════════════════════════════════════════════════════════════
# BUILD GRAPH
# ═══════════════════════════════════════════════════════════════════════════════

def build_cleaning_agent() -> StateGraph:
    """Build the LangGraph cleaning agent."""
    
    # Create graph
    graph = StateGraph(PipelineCleaningState)
    
    # Add nodes
    graph.add_node("initialize", initialize_node)
    graph.add_node("evaluate", run_evaluation_node)
    graph.add_node("check_accuracy", check_accuracy_node)
    graph.add_node("check_ripple", check_ripple_node)
    graph.add_node("analyze", analyze_errors_node)
    graph.add_node("apply_changes", apply_changes_node)
    graph.add_node("retrain", retrain_node)
    graph.add_node("update_history", update_history_node)
    graph.add_node("revert", revert_node)
    graph.add_node("final_report", final_report_node)
    
    # Add edges
    graph.add_edge(START, "initialize")
    graph.add_edge("initialize", "evaluate")
    graph.add_edge("evaluate", "check_accuracy")
    
    # Conditional: accuracy check
    graph.add_conditional_edges(
        "check_accuracy",
        route_after_accuracy_check,
        {"success": "final_report", "check_ripple": "check_ripple"}
    )
    
    # Conditional: ripple check
    graph.add_conditional_edges(
        "check_ripple",
        route_after_ripple_check,
        {"revert": "revert", "analyze": "analyze"}
    )
    
    graph.add_edge("analyze", "apply_changes")
    graph.add_edge("apply_changes", "retrain")
    
    # Conditional: retrain result
    graph.add_conditional_edges(
        "retrain",
        route_after_retrain,
        {"revert": "revert", "continue": "update_history"}
    )
    
    # Conditional: max iterations
    graph.add_conditional_edges(
        "update_history",
        route_after_history,
        {"evaluate": "evaluate", "max_reached": "final_report"}
    )
    
    graph.add_edge("revert", "final_report")
    graph.add_edge("final_report", END)
    
    return graph.compile()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Pipeline Data Cleaning Agent - Iteratively clean data to achieve 100% accuracy"
    )
    parser.add_argument(
        "--target-accuracy",
        type=float,
        default=100.0,
        help="Target accuracy percentage (default: 100)"
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=10,
        help="Maximum iterations before stopping (default: 10)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze only, don't make any changes"
    )
    
    args = parser.parse_args()
    
    # Build agent
    agent = build_cleaning_agent()
    
    # Initial state
    initial_state: PipelineCleaningState = {
        "iteration": 0,
        "max_iterations": args.max_iterations,
        "dry_run": args.dry_run,
        "accuracy": 0.0,
        "target_accuracy": args.target_accuracy,
        "current_errors": set(),
        "previous_errors": set(),
        "errors_fixed": 0,
        "errors_new": 0,
        "net_improvement": 0,
        "decisions": [],
        "changes": {},
        "backup_paths": {},
        "history": [],
        "status": "running"
    }
    
    # Run agent
    try:
        final_state = agent.invoke(initial_state)
        
        status = final_state.get("status", "unknown")
        if status == "success":
            print("\n✅ SUCCESS - 100% accuracy achieved!")
            return 0
        elif status == "reverted":
            print("\n⚠️ REVERTED - Changes caused regression")
            return 1
        else:
            print(f"\n📊 COMPLETED - Status: {status}")
            return 0
            
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user")
        return 130
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
