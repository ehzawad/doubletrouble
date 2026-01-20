#!/usr/bin/env python3
"""
Dataset validation helpers for CSV files.

Primary goal: ensure `question_tag.csv` (and any other CSVs in the
project) are parseable before we start expensive work like training, evaluation,
or feature generation. Designed to catch malformed rows (e.g., missing closing
quotes causing column shifts) early with clear errors.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import pandas as pd


class DatasetValidationError(Exception):
    """Raised when the training CSV fails validation."""


@dataclass
class DatasetValidationResult:
    """Lightweight summary of the validated CSV."""

    num_rows: int
    num_tags: int
    columns: List[str]


@dataclass
class TagAnswerValidationResult:
    """Lightweight summary of the validated tag_answer.csv."""

    num_tags: int
    columns: List[str]


@dataclass
class CSVValidationResult:
    """Summary of a validated CSV file."""

    path: Path
    num_rows: int
    num_columns: int
    columns: List[str]


def _expected_length_from_columns(
    expected_columns: Sequence[str] | None,
    header_columns: List[str],
) -> int:
    """
    Determine the expected column count for the CSV scan.
    """
    if expected_columns:
        return len(expected_columns)
    return len(header_columns)


def _scan_for_malformed_rows(
    csv_path: Path,
    expected_len: int,
    max_bad_rows: int,
) -> List[Tuple[int, int, List[str]]]:
    """
    Scan the CSV with the standard library reader to catch column count issues.

    Returns:
        List of tuples containing (line_number, column_count, row_preview)
    """
    malformed: List[Tuple[int, int, List[str]]] = []
    reader = None

    try:
        with csv_path.open(encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)  # header

            for line_no, row in enumerate(reader, start=2):
                if len(row) != expected_len:
                    malformed.append((line_no, len(row), row[:expected_len + 2]))
                    if len(malformed) >= max_bad_rows:
                        break

    except csv.Error as exc:  # pragma: no cover - defensive
        line_no = getattr(reader, "line_num", "?") if reader is not None else "?"
        raise DatasetValidationError(
            f"CSV parse error at line {line_no}: {exc}"
        ) from exc

    return malformed


def validate_question_tag_csv(
    csv_path: Path,
    expected_columns: Sequence[str] | None = None,
    max_bad_rows: int = 3,
    return_df: bool = False,
) -> DatasetValidationResult | Tuple[DatasetValidationResult, pd.DataFrame]:
    """
    Validate that question_tag.csv is parseable and well-formed.

    - Ensures the file exists
    - Ensures pandas can parse it without falling back to column re-alignment
    - Ensures expected columns are present
    - Ensures every row has the same column count (catches missing quotes)

    Args:
        csv_path: Path to the training CSV
        expected_columns: Optional override for expected columns
        max_bad_rows: Number of malformed rows to report before stopping
        return_df: If True, also return the loaded DataFrame
    """
    if expected_columns is None:
        expected_columns = ("question", "tag")

    if not csv_path.exists():
        raise DatasetValidationError(f"Dataset not found: {csv_path}")

    try:
        df = pd.read_csv(csv_path, encoding="utf-8", on_bad_lines="error")
    except Exception as exc:  # pragma: no cover - defensive
        raise DatasetValidationError(
            f"Pandas could not parse {csv_path}: {exc}"
        ) from exc

    missing = [col for col in expected_columns if col not in df.columns]
    if missing:
        raise DatasetValidationError(
            f"Dataset missing required columns {missing} at {csv_path}"
        )

    malformed = _scan_for_malformed_rows(
        csv_path=csv_path,
        expected_len=len(expected_columns),
        max_bad_rows=max_bad_rows,
    )
    if malformed:
        details = "; ".join(
            f"line {line_no}: {cols} columns (expected {len(expected_columns)})"
            for line_no, cols, _ in malformed
        )
        raise DatasetValidationError(
            f"Malformed rows detected in {csv_path}: {details}. "
            "Close any missing quotes so each row stays in the question, tag columns."
        )

    result = DatasetValidationResult(
        num_rows=len(df),
        num_tags=df["tag"].nunique(),
        columns=list(df.columns),
    )

    if return_df:
        return result, df
    return result


def validate_tag_answer_csv(
    csv_path: Path,
    max_bad_rows: int = 3,
    return_df: bool = False,
) -> TagAnswerValidationResult | Tuple[TagAnswerValidationResult, pd.DataFrame]:
    """
    Validate tag_answer.csv (tag, answer columns).

    Args:
        csv_path: Path to tag_answer.csv
        max_bad_rows: Number of malformed rows to report before stopping
        return_df: If True, also return the loaded DataFrame
    """
    expected_columns = ("tag", "answer")

    if not csv_path.exists():
        raise DatasetValidationError(f"tag_answer.csv not found: {csv_path}")

    try:
        df = pd.read_csv(csv_path, encoding="utf-8", on_bad_lines="error")
    except Exception as exc:  # pragma: no cover - defensive
        raise DatasetValidationError(
            f"Pandas could not parse {csv_path}: {exc}"
        ) from exc

    missing = [col for col in expected_columns if col not in df.columns]
    if missing:
        raise DatasetValidationError(
            f"tag_answer.csv missing required columns {missing} at {csv_path}"
        )

    malformed = _scan_for_malformed_rows(
        csv_path=csv_path,
        expected_len=len(expected_columns),
        max_bad_rows=max_bad_rows,
    )
    if malformed:
        details = "; ".join(
            f"line {line_no}: {cols} columns (expected {len(expected_columns)})"
            for line_no, cols, _ in malformed
        )
        raise DatasetValidationError(
            f"Malformed rows detected in {csv_path}: {details}. "
            "Close any missing quotes so each row stays in the tag, answer columns."
        )

    result = TagAnswerValidationResult(
        num_tags=df["tag"].nunique(),
        columns=list(df.columns),
    )

    if return_df:
        return result, df
    return result


def validate_csv_file(
    csv_path: Path,
    expected_columns: Sequence[str] | None = None,
    max_bad_rows: int = 3,
    return_df: bool = False,
) -> CSVValidationResult | Tuple[CSVValidationResult, pd.DataFrame]:
    """
    Generic CSV validator that checks:
    - File existence
    - Pandas parseability
    - Consistent column count per row
    - Expected columns (optional)

    Args mirror `validate_question_tag_csv`, but apply to any CSV.
    """
    if not csv_path.exists():
        raise DatasetValidationError(f"CSV not found: {csv_path}")

    try:
        df = pd.read_csv(csv_path, encoding="utf-8", on_bad_lines="error")
    except Exception as exc:  # pragma: no cover - defensive
        raise DatasetValidationError(f"Pandas could not parse {csv_path}: {exc}") from exc

    header_columns = list(df.columns)
    if expected_columns:
        missing = [col for col in expected_columns if col not in header_columns]
        if missing:
            raise DatasetValidationError(
                f"{csv_path} missing required columns {missing}"
            )

    expected_len = _expected_length_from_columns(expected_columns, header_columns)
    malformed = _scan_for_malformed_rows(
        csv_path=csv_path,
        expected_len=expected_len,
        max_bad_rows=max_bad_rows,
    )
    if malformed:
        details = "; ".join(
            f"line {line_no}: {cols} columns (expected {expected_len})"
            for line_no, cols, _ in malformed
        )
        raise DatasetValidationError(
            f"Malformed rows detected in {csv_path}: {details}. "
            "Close any missing quotes so each row stays within the header-defined columns."
        )

    result = CSVValidationResult(
        path=csv_path,
        num_rows=len(df),
        num_columns=len(header_columns),
        columns=header_columns,
    )
    if return_df:
        return result, df
    return result


def validate_all_csv_files(
    project_root: Path,
    exclude: Iterable[str] | None = None,
    max_bad_rows: int = 3,
) -> List[CSVValidationResult]:
    """
    Validate all CSV files under the project.

    Args:
        project_root: Root directory to scan (recursive)
        exclude: Iterable of path substrings to skip
        max_bad_rows: Number of malformed rows to report per file before stopping
    """
    exclude = set(exclude or [])
    csv_files = sorted(project_root.rglob("*.csv"))
    results: List[CSVValidationResult] = []

    for csv_path in csv_files:
        if any(token in str(csv_path) for token in exclude):
            continue
        result = validate_csv_file(
            csv_path,
            expected_columns=None,
            max_bad_rows=max_bad_rows,
            return_df=False,
        )
        results.append(result)

    return results
