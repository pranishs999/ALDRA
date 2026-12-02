# ============================================================
# ALDRA dataset loading and validation
# Raw source files are JSONL batches in data/raw/.
# ============================================================

import json
from pathlib import Path

import pandas as pd

from config import (
    DATASET_COLUMNS,
    DOMAINS,
    RAW_DATA_DIR,
    RAW_DATA_GLOB,
    VALID_DIFFICULTIES,
)


def load_dataset() -> pd.DataFrame:
    """Load and combine all raw JSONL batch files."""

    batch_files = sorted(RAW_DATA_DIR.glob(RAW_DATA_GLOB))

    if not batch_files:
        raise FileNotFoundError(
            f"No files matching {RAW_DATA_GLOB!r} were found in "
            f"{RAW_DATA_DIR}. Add the Qwen JSONL batches first."
        )

    records = []

    for file_path in batch_files:
        with file_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON in {file_path}, line {line_number}: "
                        f"{error.msg}"
                    ) from error

                if not isinstance(record, dict):
                    raise ValueError(
                        f"Expected one JSON object in {file_path}, "
                        f"line {line_number}."
                    )

                records.append(record)

    if not records:
        raise ValueError("The JSONL batch files contain no records.")

    return pd.DataFrame(records)


def validate_dataset(dataset: pd.DataFrame) -> pd.DataFrame:
    """Validate required fields, labels, IDs, and duplicate queries."""

    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("dataset must be a pandas DataFrame.")

    if dataset.empty:
        raise ValueError("Dataset contains no records.")

    missing_columns = [
        column for column in DATASET_COLUMNS
        if column not in dataset.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Missing required dataset columns: {missing_columns}"
        )

    dataset = dataset[DATASET_COLUMNS].copy()

    if dataset.isnull().any().any():
        missing_values = dataset.isnull().sum()
        missing_values = missing_values[missing_values > 0]
        raise ValueError(
            f"Dataset contains missing values:\n{missing_values}"
        )

    for column in DATASET_COLUMNS:
        dataset[column] = (
            dataset[column].astype("string").str.strip()
        )

    empty_values = (dataset == "").sum()
    empty_values = empty_values[empty_values > 0]
    if not empty_values.empty:
        raise ValueError(
            f"Dataset contains empty values:\n{empty_values}"
        )

    duplicate_ids = dataset.loc[
        dataset["sample_id"].duplicated(keep=False), "sample_id"
    ].tolist()
    if duplicate_ids:
        raise ValueError(
            f"Duplicate sample IDs detected: {duplicate_ids[:20]}"
        )

    normalized_queries = dataset["query"].str.casefold()
    duplicate_query_mask = normalized_queries.duplicated(keep=False)
    if duplicate_query_mask.any():
        duplicate_queries = dataset.loc[
            duplicate_query_mask, "query"
        ].tolist()
        raise ValueError(
            "Duplicate queries detected (case-insensitive). "
            f"Examples: {duplicate_queries[:10]}"
        )

    invalid_domains = set(dataset["domain"].unique()) - set(DOMAINS)
    if invalid_domains:
        raise ValueError(f"Invalid domain labels: {invalid_domains}")

    invalid_difficulties = (
        set(dataset["difficulty"].unique()) - VALID_DIFFICULTIES
    )
    if invalid_difficulties:
        raise ValueError(
            f"Invalid difficulty values: {invalid_difficulties}"
        )

    return dataset.reset_index(drop=True)
