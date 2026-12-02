# ALDRA Preprocessing Module
# Placeholder for text preprocessing functions


import re
import unicodedata
import pandas as pd

from config import (
    UNICODE_NORMALIZATION,
    LOWERCASE_TEXT,
    NORMALIZE_WHITESPACE,
    PRESERVE_MATH_AND_PROGRAMMING_SYMBOLS
)


# ------------------------------------------------------------
# 1. PREPROCESS INDIVIDUAL TEXT
# ------------------------------------------------------------

def preprocess_text(TEXT: str)-> str:
    
    if not isinstance(TEXT, str):
        raise TypeError("Input must be a string.")

    # Unicode normalization 
    if UNICODE_NORMALIZATION:
        TEXT= unicodedata.normalize(
            UNICODE_NORMALIZATION,
            TEXT
        )
    
    # Convert text to lowercase 
    if LOWERCASE_TEXT:
        TEXT=TEXT.lower()
    
    # Preserve or remove punctuation and special symbols
    if not PRESERVE_MATH_AND_PROGRAMMING_SYMBOLS:
        TEXT=re.sub(r"[^\w\s]","",TEXT)

    # Normalize whitespace
    if NORMALIZE_WHITESPACE:
        TEXT=re.sub(r"\s+", "", TEXT).strip()
    
    return TEXT


    # ------------------------------------------------------------
# 2. PREPROCESS COMPLETE DATASET
# ------------------------------------------------------------

def preprocess_dataset(DATASET: pd.DataFrame) -> pd.DataFrame:

    if "query" not in DATASET.columns:
        raise KeyError("Dataset must contain a 'query' column.")

    PROCESSED_DATASET=DATASET.copy()

    PROCESSED_DATASET["query"]=(
        PROCESSED_DATASET["query"].map(preprocess_text)
    )

    return PROCESSED_DATASET