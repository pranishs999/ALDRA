# ============================================================
# ALDRA text preprocessing
# ============================================================

import re
import unicodedata

import pandas as pd

from config import (
    UNICODE_NORMALIZATION,
    LOWERCASE_TEXT,
    NORMALIZE_WHITESPACE,
    PRESERVE_MATH_AND_PROGRAMMING_SYMBOLS,
)


def preprocess_text(text: str) -> str:
    """Normalize one query while preserving useful math/code symbols."""

    if not isinstance(text, str):
        raise TypeError("Input query must be a string.")

    if UNICODE_NORMALIZATION:
        text = unicodedata.normalize(UNICODE_NORMALIZATION, text)

    if LOWERCASE_TEXT:
        text = text.lower()

    if not PRESERVE_MATH_AND_PROGRAMMING_SYMBOLS:
        text = re.sub(r"[^\w\s]", "", text)

    if NORMALIZE_WHITESPACE:
        # Replace whitespace runs with ONE space; do not join words.
        text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_dataset(dataset: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of a dataset with its query column normalized."""

    if not isinstance(dataset, pd.DataFrame):
        raise TypeError("dataset must be a pandas DataFrame.")

    if "query" not in dataset.columns:
        raise KeyError("Dataset must contain a 'query' column.")

    processed_dataset = dataset.copy()
    processed_dataset["query"] = (
        processed_dataset["query"].map(preprocess_text)
    )

    if (processed_dataset["query"].str.len() == 0).any():
        raise ValueError("Preprocessing produced an empty query.")

    return processed_dataset
