#!/usr/bin/env python3
"""
Batch EC Bot runner.

Reads questions from a text file (one per line) and writes responses to a text file.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import requests

DEFAULT_EC_URL = os.environ.get("EC_BOT_URL", "http://localhost:8002/ec_bot/")
DEFAULT_INPUT = Path(__file__).resolve().parent / "input.txt"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "output.txt"
DEFAULT_CHAT_ID = "batch_test"


def load_questions(path: Path) -> List[str]:
    if not path.exists():
        raise SystemExit(f"[ERROR] Input file not found: {path}")

    questions: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                questions.append(line)

    if not questions:
        raise SystemExit(f"[ERROR] Input file has no questions: {path}")

    return questions


def extract_messages(raw_messages: Any) -> List[Dict[str, Any]]:
    if isinstance(raw_messages, list):
        return raw_messages
    if isinstance(raw_messages, str):
        try:
            return json.loads(raw_messages)
        except json.JSONDecodeError:
            return []
    return []


def fetch_response(
    ec_url: str,
    question: str,
    messages: List[Dict[str, Any]],
    chat_id: str,
    timeout: float,
) -> Dict[str, Any]:
    payload = {
        "question": question,
        "messages": json.dumps(messages, ensure_ascii=False),
        "chat_id": chat_id,
    }
    response = requests.post(
        ec_url,
        params={"_skip_fraction_handling": "false"},
        json=payload,
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def write_results(path: Path, results: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for idx, result in enumerate(results, 1):
            handle.write(f"{idx}. Q: {result['question']}\n")
            if result.get("error"):
                handle.write(f"   ERROR: {result['error']}\n")
                handle.write("\n")
                continue

            response = result.get("response") or ""
            tag = result.get("response_tag") or ""
            probability = result.get("probability")
            time_taken = result.get("time_taken")
            source = result.get("prediction_source") or ""

            handle.write(f"   A: {response}\n")
            handle.write(f"   Tag: {tag}\n")
            handle.write(f"   Probability: {probability}\n")
            handle.write(f"   Time: {time_taken}\n")
            handle.write(f"   Source: {source}\n\n")


def run_batch(
    questions: List[str],
    ec_url: str,
    chat_id: str,
    timeout: float,
    stateful: bool,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    messages: List[Dict[str, Any]] = []

    total = len(questions)
    for idx, question in enumerate(questions, 1):
        try:
            payload_messages = messages if stateful else []
            data = fetch_response(ec_url, question, payload_messages, chat_id, timeout)

            if stateful:
                messages = extract_messages(data.get("messages"))

            results.append(
                {
                    "question": question,
                    "response": data.get("response"),
                    "response_tag": data.get("response_tag"),
                    "probability": data.get("probability"),
                    "time_taken": data.get("time_taken"),
                    "prediction_source": data.get("prediction_source"),
                }
            )
            print(f"[OK] {idx}/{total}")
        except Exception as exc:
            results.append({"question": question, "error": str(exc)})
            print(f"[ERROR] {idx}/{total}: {exc}")
            if stateful:
                messages = []

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch EC Bot runner")
    parser.add_argument(
        "-i",
        "--input",
        default=str(DEFAULT_INPUT),
        help=f"Input text file (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=str(DEFAULT_OUTPUT),
        help=f"Output text file (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--ec-url",
        default=DEFAULT_EC_URL,
        help=f"EC Bot endpoint (default: {DEFAULT_EC_URL})",
    )
    parser.add_argument(
        "--chat-id",
        default=DEFAULT_CHAT_ID,
        help=f"Chat ID to use for requests (default: {DEFAULT_CHAT_ID})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Request timeout in seconds (default: 30)",
    )
    parser.add_argument(
        "--stateful",
        action="store_true",
        help="Keep conversation history across lines",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    questions = load_questions(input_path)
    results = run_batch(
        questions,
        ec_url=args.ec_url,
        chat_id=args.chat_id,
        timeout=args.timeout,
        stateful=args.stateful,
    )
    write_results(output_path, results)
    print(f"[OK] Wrote {len(results)} responses to {output_path}")


if __name__ == "__main__":
    main()
